from pathlib import Path
import ast
import copy
import csv

# Project directories
PROJECT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT / "code" / "augmentation_grid.csv"

TRAINER_DIR = (
    PROJECT / "env/nnunet/lib/python3.10/site-packages"
    / "nnunetv2/training/nnUNetTrainer"
)
BASE_FILE = TRAINER_DIR / "nnUNetTrainer.py"
OUT_DIR = TRAINER_DIR / "variants/training_length"

# Read the original nnU-Net training-transform method
source_tree = ast.parse(BASE_FILE.read_text())
base_class = next(
    n for n in source_tree.body
    if isinstance(n, ast.ClassDef) and n.name == "nnUNetTrainer"
)
original_method = next(
    n for n in base_class.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "get_training_transforms"
)

def get_keyword(call, name):
    """Find a named argument in a function call."""
    return next(
        k for k in call.keywords if k.arg == name
    )

def expression(text):
    """Convert Python expression text into an AST node."""
    return ast.parse(text, mode="eval").body

def create_method(row):
    """Copy the original method and replace selected settings."""
    method = copy.deepcopy(original_method)
    gamma_index = 0
    counts = {
        "brightness": 0,
        "contrast": 0,
        "gamma": 0,
        "lowres": 0,
    }

    for node in ast.walk(method):
        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Name):
            continue

        if node.func.id != "RandomTransform" or not node.args:
            continue

        transform = node.args[0]
        if not isinstance(transform, ast.Call):
            continue
        if not isinstance(transform.func, ast.Name):
            continue

        name = transform.func.id

        if name == "MultiplicativeBrightnessTransform":
            kind = "brightness"
            range_arg = "multiplier_range"

        elif name == "ContrastTransform":
            kind = "contrast"
            range_arg = "contrast_range"

        elif name == "GammaTransform":
            kind = "gamma"
            range_arg = "gamma"

        elif name == "SimulateLowResolutionTransform":
            kind = "lowres"
            range_arg = "scale"

        else:
            continue  # Preserve all unrelated transforms

        counts[kind] += 1

        lo = float(row[f"{kind}_min"])
        hi = float(row[f"{kind}_max"])
        p = float(row[f"{kind}_p"])

        # Split gamma_p between the two gamma transforms in
        # their original 1:3 ratio
        if kind == "gamma":
            weights = (0.25, 0.75)
            p *= weights[gamma_index]
            gamma_index += 1

        # Replace the transform's numerical range
        if kind == "lowres":
            new_range = expression(f"({lo}, {hi})")
        else:
            new_range = expression(f"BGContrast(({lo}, {hi}))")

        get_keyword(transform, range_arg).value = new_range

        # Disable transforms when the CSV probability is zero
        get_keyword(node, "apply_probability").value = (
            ast.Constant(value=p)
        )

    # Fail if nnU-Net's transform structure differs from expected
    assert counts == {
        "brightness": 1,
        "contrast": 1,
        "gamma": 2,
        "lowres": 1,
    }, f"Unexpected transform counts: {counts}"

    ast.fix_missing_locations(method)
    return ast.unparse(method)

# Generate one trainer class per CSV row
with CSV_PATH.open(newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 9, "Expected 9 configurations"

OUT_DIR.mkdir(parents=True, exist_ok=True)

for row in rows:
    trainer = row["trainer"]

    # Only allow expected Python class names
    assert trainer.isidentifier()
    assert trainer.startswith("nnUNetTrainer_RUNMC_Aug_")

    method_code = create_method(row)
    header = f'''# Auto-generated from augmentation_grid.csv
# Intensity: {row["intensity"]}; resolution: {row["resolution"]}
# Do not edit manually; regenerate from the CSV.

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import *


class {trainer}(nnUNetTrainer):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(
            plans=plans,
            configuration=configuration,
            fold=fold,
            dataset_json=dataset_json,
            device=device,
        )
        self.num_epochs = 250
        self.initial_lr = 0.01
        self.weight_decay = 3e-5

'''
    
    # Indent the copied method inside the class
    indented_method = "\n".join(
        "    " + line if line else ""
        for line in method_code.splitlines()
    )

    output = OUT_DIR / f"{trainer}.py"

    # Do not overwrite existing trainers without review
    if output.exists():
        raise FileExistsError(f"Trainer already exists: {output}")

    output.write_text(
        header + indented_method + "\n"
    )
    print(f"Created: {output.name}")
print(f"\nGenerated {len(rows)} augmentation trainers.")
