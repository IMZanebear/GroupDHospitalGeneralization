from itertools import product  # Generate combinations of augmentation levels
from pathlib import Path  # Handle file paths
import csv  # Write experiment configurations to CSV

# Save the grid-search configurations in the current directory
OUT = Path("augmentation_grid.csv")

# Augmentation strengths:
# off    = no additional perturbation
# mild   = small changes to image appearance/resolution
# strong = larger changes to image appearance/resolution
#
# Brightness: multiplicative scaling of image intensities
# Contrast: multiplicative adjustment of intensity differences
# Gamma: nonlinear adjustment of image intensities
# Lowres: downsampling scale before upsampling (smaller = blurrier)

LEVELS = {
    "off": {
        "brightness": (1.0, 1.0),
        "contrast": (1.0, 1.0),
        "gamma": (1.0, 1.0),
        "lowres": (1.0, 1.0),
    },
    "mild": {
        "brightness": (0.90, 1.10),
        "contrast": (0.85, 1.15),
        "gamma": (0.85, 1.15),
        "lowres": (0.75, 1.0),
    },
    "strong": {
        "brightness": (0.80, 1.20),
        "contrast": (0.70, 1.30),
        "gamma": (0.70, 1.50),
        "lowres": (0.50, 1.0),
    },
}

# Fixed application probabilities across mild and strong
PROBABILITIES = {
    "brightness": 0.15,
    "contrast": 0.15,
    "gamma": 0.15,
    "lowres": 0.25,
}

rows = []  # Store all grid-search configurations

# Generate 3 intensity levels × 3 resolution levels = 9 configurations
for intensity, resolution in product(LEVELS, repeat=2):

    # Intensity controls brightness, contrast, and gamma
    # Resolution controls low-resolution simulation
    i = LEVELS[intensity]
    r = LEVELS[resolution]

    rows.append({
        "trainer": f"nnUNetTrainer_RUNMC_Aug_{intensity}_{resolution}",
        "intensity": intensity,
        "resolution": resolution,

        "brightness_min": i["brightness"][0],
        "brightness_max": i["brightness"][1],
        "brightness_p": (
            0.0 if intensity == "off" else PROBABILITIES["brightness"]
        ),

        "contrast_min": i["contrast"][0],
        "contrast_max": i["contrast"][1],
        "contrast_p": (
            0.0 if intensity == "off" else PROBABILITIES["contrast"]
        ),

        "gamma_min": i["gamma"][0],
        "gamma_max": i["gamma"][1],
        "gamma_p": (
            0.0 if intensity == "off" else PROBABILITIES["gamma"]
        ),

        "lowres_min": r["lowres"][0],
        "lowres_max": r["lowres"][1],
        "lowres_p": (
            0.0 if resolution == "off" else PROBABILITIES["lowres"]
        ),
    })

# Write configurations to CSV
with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Display generated trainer names
print(f"Wrote {len(rows)} configurations to {OUT}")
for row in rows:
    print(row["trainer"])
