import json
from pathlib import Path
import numpy as np

# Directory containing nnU-Net training results
root = Path("/expanse/lustre/scratch/esun3/temp_project/nnUNet_results/Dataset001_S\
AMLRUNMC")

results = {}

# Compare validation Dice across learning rates
for trainer, lr in [
    ("nnUNetTrainer_RUNMC_LR001", 0.01),
    ("nnUNetTrainer_RUNMC_LR0005", 0.005),
    ("nnUNetTrainer_RUNMC_LR0001", 0.001),
]:
    scores = []

    # Collect validation Dice from all 5 folds
    for fold in range(5):
        path = root / f"{trainer}__nnUNetPlans__2d" / f"fold_{fold}" / "validation"\
 / "summary.json"

        if not path.exists():
            print(f"MISSING: {path}")
            continue

        with open(path) as f:
            data = json.load(f)

        # Mean Dice for prostate (foreground label 1)
        dice = data["foreground_mean"]["Dice"]
        scores.append(dice)
        print(f"LR={lr}, fold={fold}, Dice={dice:.4f}")

    # Calculate mean and sample SD only if all 5 folds are available
    if len(scores) == 5:
        results[lr] = (np.mean(scores), np.std(scores, ddof=1))

# Display learning-rate comparison
print("\nLearning-rate comparison")
for lr, (mean, std) in results.items():
    print(f"LR={lr}: Mean Dice={mean:.4f}, SD={std:.4f}")
