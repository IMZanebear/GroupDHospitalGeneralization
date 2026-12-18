from pathlib import Path
import shutil
import os
import SimpleITK as sitk

RAW = Path(os.environ["nnUNet_raw"])
SOURCE = RAW / "Dataset001_SAMLRUNMC"
OUTPUT = RAW / "Dataset002_SAMLRUNMC_N4"
SITES = ["BMC", "HCRUDB", "UCL", "BIDMC", "HK"]
IMAGE_FOLDERS = ["imagesTr"] + [f"imagesTs_{site}" for site in SITES]
LABEL_FOLDERS = ["labelsTr"] + [f"labelsTs_{site}" for site in SITES]


def correct_bias_field(input_path, output_path):
    """ A SimpleITK usage that  applies N4BiasFieldImageFilter to an image. """
    
    inputImage = sitk.ReadImage(str(input_path), sitk.sitkFloat32)
    image = inputImage
    
    # Do NOT use ground-truth prostate segmentation masks.
    # Construct a foreground mask from image intensities.
    maskImage = sitk.OtsuThreshold(image, 0, 1, 200)
    maskImage = sitk.Cast(mask, sitk.sitkUInt8)

    # Reduce computation during bias field estimation
    shrinkTotal = [2 if size >= 32 else 1 for size in image.GetSize()]

    image = sitk.Shrink(inputImage, shrinkTotal)
    maskImage_shrunk = sitk.Shrink(maskImage, shrinkTotal)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()

    # Grid resolution: Upper limits for to stabilize and meet the convergence
    # threshold, goes from course -> fine
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])

    # For severe, steep intensity gradients that may be present in RUNMC
    # surface coil imaging
    corrector.SetConvergenceThreshold(1e-6)
    
    # Estimate bias field at reduced resolution
    corrected_image = corrector.Execute(image, maskImage_shrunk)

    # Recover the field at the original resolution
    log_bias_field = corrector.GetLogBiasFieldAsImage(inputImage)

    corrected_image_full_resolution = inputImage / sitk.Exp(log_bias_field)

    # apply the compression for no loss: compress the output to save disk space
    sitk.WriteImage(corrected_image_full_resolution, str(output_path), True)

OUTPUT.mkdir(parents=True, exist_ok=True)

# Preserve dataset metadata
shutil.copy2(SOURCE / "dataset.json", OUTPUT / "dataset.json")

# Copy unchanged segmentation labels
for folder in LABEL_FOLDERS:
    shutil.copytree(SOURCE / folder, OUTPUT / folder, dirs_exist_ok=True)

# Correct all training and external images
for folder in IMAGE_FOLDERS:

    destination = OUTPUT / folder
    destination.mkdir(exist_ok=True)
    
    files = sorted((SOURCE / folder).glob("*.nii.gz"))
    if not files:
        raise RuntimeError(f"No images in {folder}")

    for path in files:

        out = destination / path.name
        if out.exists():
            print("Skipping existing:", out)
            continue

        print("N4 correction:", folder, path.name)
        correct_bias_field(path, out)

print("Completed N4 dataset:", OUTPUT)
