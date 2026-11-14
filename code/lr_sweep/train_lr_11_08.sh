#!/bin/bash
#SBATCH --job-name=runmc_lr
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=/expanse/lustre/projects/jhu159/esun3/BDD/logs/%x_%j.out

set -euo pipefail

export PROJECT=/expanse/lustre/projects/jhu159/$USER/BDD
export SCRATCH=/expanse/lustre/scratch/$USER/temp_project

# nnU-Net data locations
export nnUNet_raw="$SCRATCH/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"

# Number of parallel data augmentation processes
export nnUNet_n_proc_DA=8

# Instructor's read-only PyTorch container
export CONTAINER=/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers\
/pytorch_2405.sif

# Your writable nnU-Net virtual environment
export NNUNET_ENV="$PROJECT/env/nnunet"

# Trainer and fold supplied through sbatch --export
: "${TRAINER:?TRAINER must be specified}"
: "${FOLD:?FOLD must be specified}"

# Load Singularity
module load singularitypro/4.1.2

# Make CUDA driver libraries discoverable by Triton
export LD_LIBRARY_PATH="/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}"

# Ensure output directories exist
mkdir -p "$nnUNet_results" "$PROJECT/logs"

cd "$PROJECT"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Trainer: $TRAINER"
echo "Fold: $FOLD"
echo "Start: $(date)"

# Train using your nnU-Net environment inside the container
singularity exec --nv \
    --bind "$PROJECT:$PROJECT,$SCRATCH:$SCRATCH" \
    --env nnUNet_raw="$nnUNet_raw",nnUNet_preprocessed="$nnUNet_preprocessed",nnUNe\
t_results="$nnUNet_results",nnUNet_n_proc_DA="$nnUNet_n_proc_DA",nnUNet_compile=f \
    "$CONTAINER" \
    "$NNUNET_ENV/bin/nnUNetv2_train" \
    1 2d "$FOLD" -tr "$TRAINER"

echo "Finished: $(date)"
