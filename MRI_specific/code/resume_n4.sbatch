#!/bin/bash
#SBATCH --job-name=N4_resume
#SBATCH --account=jhu159
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=N4_resume_%j.out
#SBATCH --error=N4_resume_%j.err

set -euo pipefail

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"

export CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

module load singularitypro/4.1.2

RAW_N4="$nnUNet_raw/Dataset002_SAMLRUNMC_N4"
PREP_N4="$nnUNet_preprocessed/Dataset002_SAMLRUNMC_N4"

# Copy required dataset metadata
cp "$RAW_N4/dataset.json" "$PREP_N4/dataset.json"

# Preserve the original RUNMC patient splits
cp "$nnUNet_preprocessed/Dataset001_SAMLRUNMC/splits_final.json" \
    "$PREP_N4/splits_final.json"

# Resume preprocessing using the existing plans
singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/nnUNetv2_preprocess" \
    -d 2 \
    -plans_name nnUNetPlans \
    -c 2d \
    -np 4

echo "N4 preprocessing completed successfully"