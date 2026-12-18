#!/bin/bash
#SBATCH --job-name=MRI_N4_prep
#SBATCH --account=jhu159
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/BDD_mri_specific/logs/n4_%j.out
#SBATCH --error=/home/%u/BDD_mri_specific/logs/n4_%j.err

set -euo pipefail

module load singularitypro/4.1.2

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"

export CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=8

# N4 correction
singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/python" \
    "$PROJECT/code/mri_specific/prepare_n4_dataset.py"

# Extract corrected training dataset fingerprint
singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/nnUNetv2_extract_fingerprint" \
    -d 2

# Reuse original architecture and preprocessing plans
singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/nnUNetv2_move_plans_between_datasets" \
    -s 1 -t 2 \
    -sp nnUNetPlans \
    -tp nnUNetPlans

cp \
    "$nnUNet_raw/Dataset002_SAMLRUNMC_N4/dataset.json" \
    "$nnUNet_preprocessed/Dataset002_SAMLRUNMC_N4/dataset.json"

# Preserve exactly the same training/validation splits
cp "$nnUNet_preprocessed/Dataset001_SAMLRUNMC/splits_final.json" \
   "$nnUNet_preprocessed/Dataset002_SAMLRUNMC_N4/splits_final.json"

# Preprocess corrected training images
singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/nnUNetv2_preprocess" \
    -d 2 \
    -plans_name nnUNetPlans \
    -c 2d \
    -np 4

echo "N4 preprocessing complete"
