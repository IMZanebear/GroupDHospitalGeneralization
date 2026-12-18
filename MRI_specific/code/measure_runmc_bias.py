import os
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


RAW = Path(os.environ["nnUNet_raw"])
PREPROCESSED = Path(os.environ["nnUNet_preprocessed"])

DATASET = "Dataset001_SAMLRUNMC"

SOURCE = RAW / DATASET / "imagesTr"

OUT = Path.home() / "BDD_mri_specific" / "measurements"
OUT.mkdir(parents=True, exist_ok=True)

# Use only the training patients from fold 0.
# Do not use the six validation patients to calibrate
# augmentation strength.

with open(
    PREPROCESSED / DATASET / "splits_final.json"
) as f:
    splits = json.load(f)

training_cases = set(splits[0]["train"])

rows = []

for path in sorted(SOURCE.glob("*_0000.nii.gz")):

    case = path.name.replace("_0000.nii.gz", "")

    if case not in training_cases:
        continue

    print("Measuring:", case, flush=True)

    image = sitk.ReadImage(
        str(path), sitk.sitkFloat32
    )

    # Estimate foreground without using prostate labels.
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    mask = sitk.Cast(mask, sitk.sitkUInt8)

    shrink = [
        2 if size >= 32 else 1
        for size in image.GetSize()
    ]

    small_image = sitk.Shrink(image, shrink)
    small_mask = sitk.Shrink(mask, shrink)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()

    corrector.SetMaximumNumberOfIterations(
        [50, 50, 30, 20]
    )

    corrector.SetConvergenceThreshold(1e-6)

    corrector.Execute(small_image, small_mask)

    # Estimated log-bias field at original resolution
    log_bias = corrector.GetLogBiasFieldAsImage(image)

    field = sitk.GetArrayFromImage(log_bias)
    foreground = sitk.GetArrayFromImage(mask) > 0

    values = field[foreground]

    p5, p50, p95 = np.percentile(
        values, [5, 50, 95]
    )

    amplitude = (p95 - p5) / 2

    rows.append({
        "case": case,
        "log_bias_p5": float(p5),
        "log_bias_median": float(p50),
        "log_bias_p95": float(p95),
        "log_bias_sd": float(np.std(values)),
        "bias_amplitude": float(amplitude),
        "bias_p95_to_p5_ratio": float(
            np.exp(p95 - p5)
        )

    })

if len(rows) != len(training_cases):
    raise RuntimeError(
        f"Expected {len(training_cases)} training cases, "
        f"measured {len(rows)}"
    )

# Save individual patient measurements
with open(OUT / "runmc_bias_per_case.csv", "w") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

amplitudes = np.array([
    row["bias_amplitude"] for row in rows
])

summary = {
    "fold": 0,
    "n_training_cases": len(rows),
    "mean": float(np.mean(amplitudes)),
    "sd": float(np.std(amplitudes, ddof=1)),
    "mild": float(np.percentile(amplitudes, 50)),
    "moderate": float(np.percentile(amplitudes, 75)),
    "strong": float(np.percentile(amplitudes, 95))
}

with open(OUT / "runmc_bias_strengths.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("Results saved to:", OUT)
