#!/bin/bash
# Slurm job configuration
#SBATCH --job-name=nnunet_external
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/expanse/lustre/projects/jhu159/esun3/BDD/logs/%x_%j.out

# Exit on errors, undefined variables, or failed pipelines
set -euo pipefail

# Project, scratch, input, and output directories
PROJECT=/expanse/lustre/projects/jhu159/esun3/BDD
SCRATCH=/expanse/lustre/scratch/esun3/temp_project
RAW="$PROJECT/nnUNet_raw/Dataset001_SAMLRUNMC"
OUT="$SCRATCH/external_predictions"

# nnU-Net directories and disabled PyTorch compilation
export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"
export nnUNet_compile=f

# Create output and log directories if needed
mkdir -p "$OUT" "$PROJECT/logs"

# Load Singularity for container execution
module load singularitypro/4.1.2

# Predict prostate masks for each external hospital
for site in BMC HCRUDB UCL BIDMC HK; do
    echo "Predicting $site"

    # Run GPU inference using the five best fold checkpoints
    singularity exec --nv \
        --bind "$PROJECT:$PROJECT,$SCRATCH:$SCRATCH" \
        /expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_\
2405.sif \
        "$PROJECT/env/nnunet/bin/nnUNetv2_predict" \
        -i "$RAW/imagesTs_$site" \
        -o "$OUT/$site" \
        -d 1 \
        -c 2d \
        -tr nnUNetTrainer_RUNMC_LR001 \
        -f 0 1 2 3 4 \
        -chk checkpoint_best.pth \
        -npp 4 \
        -nps 4
done

echo "External inference completed."
