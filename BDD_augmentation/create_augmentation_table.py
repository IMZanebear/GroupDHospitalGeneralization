
from pathlib import Path
import os
import csv
import json
import math

RESULTS = Path(os.environ["RESULTS"])
HOME = Path.home()
OUT = HOME / "BDD_augmentation" / "augmentation_table.md"
CSV_OUT = HOME / "BDD_augmentation" / "augmentation_table.csv"

BASELINE_DICE = 55.93

SITES = ["BMC", "HCRUDB", "UCL", "BIDMC", "HK"]
CONFIGS = ["off", "mild", "strong"]

COLUMNS = [
    "Run ID",
    "Date",
    "Status",
    "Trainer (-tr)",
    "What changed vs R01",
    "Why / hypothesis",
    "Folds",
    "Trained on",
    "Epochs",
    "Iterations / epoch",
    "Augmentation",
    "Normalization",
    "Site A CV Dice",
    "B BMC Dice",
    "C HCRUDB Dice",
    "D UCL Dice",
    "E BIDMC Dice",
    "F HK Dice",
    "Unseen avg Dice (B–F)",
    "Δ vs R01 (pts)",
    "Unseen avg ASD (mm)",
    "Failures, Dice <50% (of 86)",
    "Results folder",
    "Notes",
]


def load_json(path):
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def fmt(value, digits=2):
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def get_validation_dice(fold_dir):
    """Read foreground Dice from final nnU-Net validation."""
    summary = load_json(fold_dir / "validation" / "summary.json")

    if summary is None:
        return None

    foreground = summary.get("foreground_mean", {})
    dice = foreground.get("Dice")

    if dice is None:
        return None

    return 100 * float(dice)


def get_external_metrics(config):
    """
    Read an optional external evaluation summary.
    Missing external evaluation is not treated as zero.
    """
    path = (
        HOME / "BDD_augmentation"
        / "evaluation"
        / config
        / "summary.json"
    )

    data = load_json(path)

    if data is None:
        return {}

    return data


def find_site_dice(data, site):
    """
    Supports site-keyed dictionaries.
    Returns None when the schema does not match.
    """
    candidates = [
        data.get(site),
        data.get("sites", {}).get(site)
        if isinstance(data.get("sites"), dict) else None,
    ]

    for item in candidates:
        if isinstance(item, dict):
            for key in ("mean_dice", "dice_mean", "Dice"):
                if key in item:
                    value = float(item[key])
                    return value * 100 if value <= 1 else value

    return None


rows = []

for intensity in CONFIGS:
    for resolution in CONFIGS:
        config = f"{intensity}_{resolution}"
        run_id = f"R{9 + len(rows):02d}"
        trainer = f"nnUNetTrainer_RUNMC_Aug_{config}"

        model_dir = RESULTS / (
            f"{trainer}__nnUNetPlans__2d"
        )
        fold_dir = model_dir / "fold_0"

        checkpoint = fold_dir / "checkpoint_final.pth"
        validation = fold_dir / "validation" / "summary.json"

        if checkpoint.exists() and validation.exists():
            status = "Done"
        elif checkpoint.exists():
            status = "Trained; validation unverified"
        else:
            status = "Check outputs"

        cv_dice = get_validation_dice(fold_dir)
        external = get_external_metrics(config)

        site_dice = {
            site: find_site_dice(external, site)
            for site in SITES
        }

        # Only compute macro Dice when all 5 sites are available.
        if all(v is not None for v in site_dice.values()):
            macro = sum(site_dice.values()) / len(SITES)
            delta = macro - BASELINE_DICE
        else:
            macro = None
            delta = None

        row = {
            "Run ID": run_id,
            "Date": "Nov 17–18, 2026",
            "Status": status,
            "Trainer (-tr)": trainer,
            "What changed vs R01":
                f"250 epochs; LR=0.01; WD=3e-5; "
                f"intensity={intensity}; resolution={resolution}",
            "Why / hypothesis":
                "RUNMC source-only intensity x resolution "
                "augmentation grid search",
            "Folds": "0",
            "Trained on": "Expanse (SDSC)",
            "Epochs": "250",
            "Iterations / epoch": "250",
            "Augmentation":
                f"Intensity {intensity}; simulated low resolution "
                f"{resolution}; other default nnU-Net transforms retained",
            "Normalization": "Z-score per case, no clipping",
            "Site A CV Dice": fmt(cv_dice),
            "B BMC Dice": fmt(site_dice["BMC"]),
            "C HCRUDB Dice": fmt(site_dice["HCRUDB"]),
            "D UCL Dice": fmt(site_dice["UCL"]),
            "E BIDMC Dice": fmt(site_dice["BIDMC"]),
            "F HK Dice": fmt(site_dice["HK"]),
            "Unseen avg Dice (B–F)": fmt(macro),
            "Δ vs R01 (pts)": fmt(delta),
            "Unseen avg ASD (mm)": "",
            "Failures, Dice <50% (of 86)": "",
            "Results folder": str(model_dir),
            "Notes":
                "Fold 0 only (6 validation cases); "
                "single model, not directly comparable with "
                "5-fold ensemble results.",
        }

        rows.append(row)


# Write CSV
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)

with CSV_OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)


# Write Markdown
def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


with OUT.open("w") as f:
    f.write("| " + " | ".join(COLUMNS) + " |\n")
    f.write("| " + " | ".join(["---"] * len(COLUMNS)) + " |\n")

    for row in rows:
        f.write(
            "| " + " | ".join(
                escape(row[column]) for column in COLUMNS
            ) + " |\n"
        )


print(f"Saved Markdown: {OUT}")
print(f"Saved CSV: {CSV_OUT}")

print("\nRUNMC validation results:")
for row in rows:
    print(
        row["Run ID"],
        row["Trainer (-tr)"].replace(
            "nnUNetTrainer_RUNMC_Aug_", ""
        ),
        row["Status"],
        row["Site A CV Dice"],
    )
