import torch

from batchgeneratorsv2.transforms.base.basic_transform import (
    ImageOnlyTransform
)

class RandomBiasFieldTransform(ImageOnlyTransform):

    def __init__(self, strength=0.25):
        super().__init__()
        self.strength = strength

    def get_parameters(self, **data_dict):

        img = data_dict["image"]

        if img.ndim != 3:
            raise ValueError(
                "Expected a 2D image with shape (C, H, W)"
            )

        height, width = img.shape[-2:]

        y = torch.linspace(
            -1, 1, height, device=img.device
        )

        x = torch.linspace(
            -1, 1, width, device=img.device
        )

        yy, xx = torch.meshgrid(
            y, x, indexing="ij"
        )

        # Random polynomial coefficients
        coefficients = (
            torch.rand(5, device=img.device) * 2 - 1
        )

        # Smooth spatially varying field
        field = (
            coefficients[0] * xx
            + coefficients[1] * yy
            + coefficients[2] * xx.square()
            + coefficients[3] * yy.square()
            + coefficients[4] * xx * yy
        )

        # Remove constant global offset
        field = field - field.mean()

        # Match the robust log-bias amplitude statistic
        # measured from the RUNMC training patients.

        p5 = torch.quantile(field.flatten(), 0.05)
        p95 = torch.quantile(field.flatten(), 0.95)

        robust_amplitude = (p95 - p5) / 2
        field = field / robust_amplitude.clamp_min(1e-6)
        # measurements are obtained from 3D foreground regions,
        # while the augmentation operates on 2D training patches

        # Random strength up to the specified maximum
        amplitude = (
            torch.rand(1, device=img.device)
            * self.strength
        )

        field = torch.exp(amplitude * field)

        return {"field": field}

    def _apply_to_image(self, img, **params):

        field = params["field"].to(dtype=img.dtype)

        # Shift normalized intensities to nonnegative values
        offset = img.amin(
            dim=(-2, -1), keepdim=True
        )

        magnitude = img - offset

        # Apply spatially varying multiplicative field
        augmented = magnitude * field

        return augmented + offset
