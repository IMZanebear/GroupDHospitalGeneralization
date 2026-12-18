import torch

from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_RUNMC_Aug_strong_off import (
    nnUNetTrainer_RUNMC_Aug_strong_off
)

from nnunetv2.training.nnUNetTrainer.variants.training_length.bias_field import (
    RandomBiasFieldTransform
)

from nnunetv2.training.nnUNetTrainer.variants.training_length.rician_noise import (
    RicianNoiseTransform
)

from batchgeneratorsv2.transforms.intensity.gaussian_noise import (
    GaussianNoiseTransform
)

from batchgeneratorsv2.transforms.utils.random import (
    RandomTransform
)

def build_mri_transforms(
    *args,
    bias_strength=0.0,
    use_rician=False,
    **kwargs
):

    # Preserve the existing strong_strong pipeline
    pipeline = (
        nnUNetTrainer_RUNMC_Aug_strong_off
        .get_training_transforms(*args, **kwargs)
    )

    transforms = pipeline.transforms

    # Locate the existing Gaussian noise transformation
    noise_indices = [
        i for i, transform in enumerate(transforms)
        if isinstance(transform, RandomTransform)
        and isinstance(
            transform.transform,
            GaussianNoiseTransform
        )
    ]

    if len(noise_indices) != 1:
        raise RuntimeError(
            f"Expected one Gaussian noise transform, "
            f"found {len(noise_indices)}"
        )

    noise_index = noise_indices[0]

    # Replace Gaussian noise with Rician noise
    # Preserve the original application probability
    if use_rician:

        transforms[noise_index].transform = (
            RicianNoiseTransform(
                noise_std=(0.0, 0.1),
                p_per_channel=1.0
            )
        )

    # Insert bias field after spatial augmentation
    # and before noise/intensity augmentation
    if bias_strength > 0:

        transforms.insert(
            noise_index,
            RandomTransform(
                RandomBiasFieldTransform(
                    strength=bias_strength
                ),
                apply_probability=0.30
            )
        )

    return pipeline

# ========================================
# R21: Matched control
# ========================================

class nnUNetTrainer_RUNMC_MRI_Control(
    nnUNetTrainer_RUNMC_Aug_strong_off
):

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda")
    ):

        super().__init__(
            plans=plans,
            configuration=configuration,
            fold=fold,
            dataset_json=dataset_json,
            device=device
        )

        self.initial_lr = 0.01
        self.weight_decay = 0.0003
        self.num_epochs = 250

# ========================================
# R22: N4 correction
# ========================================

class nnUNetTrainer_RUNMC_MRI_N4(
    nnUNetTrainer_RUNMC_MRI_Control
):
    # N4 is performed on the dataset before
    # nnU-Net preprocessing, not in the trainer.
    pass

# ========================================
# R23: Mild bias field
# ========================================

class nnUNetTrainer_RUNMC_MRI_BiasMild(
    nnUNetTrainer_RUNMC_MRI_Control
):

    @staticmethod
    def get_training_transforms(*args, **kwargs):

        return build_mri_transforms(
            *args,
            bias_strength=0.317909,
            **kwargs
        )

# ========================================
# R24: Strong bias field
# ========================================

class nnUNetTrainer_RUNMC_MRI_BiasStrong(
    nnUNetTrainer_RUNMC_MRI_Control
):

    @staticmethod
    def get_training_transforms(*args, **kwargs):

        return build_mri_transforms(
            *args,
            bias_strength=0.384898,
            **kwargs
        )


# ========================================
# R25: N4 + mild bias field
# ========================================

class nnUNetTrainer_RUNMC_MRI_N4BiasMild(
    nnUNetTrainer_RUNMC_MRI_BiasMild
):
    pass


# ========================================
# R26: Rician noise
# ========================================

class nnUNetTrainer_RUNMC_MRI_Rician(
    nnUNetTrainer_RUNMC_MRI_Control
):

    @staticmethod
    def get_training_transforms(*args, **kwargs):

        return build_mri_transforms(
            *args,
            use_rician=True,
            **kwargs
        )
