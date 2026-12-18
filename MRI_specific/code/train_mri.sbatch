#!/bin/bash
#SBATCH --job-name=MRI_aug
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --array=0-5%3
#SBATCH --output=/home/%u/BDD_mri_specific/logs/train_%A_%a.out
#SBATCH --error=/home/%u/BDD_mri_specific/logs/train_%A_%a.err

set -euo pipefail

module load singularitypro/4.1.2

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"
export nnUNet_compile=f

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export nnUNet_n_proc_DA=4
export PYTHONUNBUFFERED=1

CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

CONFIGS=(
    Control
    N4
    BiasMild
    BiasStrong
    N4BiasMild
    Rician
)

DATASETS=(1 2 1 1 2 1)

INDEX="$SLURM_ARRAY_TASK_ID"
CONFIG="${CONFIGS[$INDEX]}"
DATASET="${DATASETS[$INDEX]}"
RUN="R$((21 + INDEX))"

TRAINER="nnUNetTrainer_RUNMC_MRI_${CONFIG}"

echo "Run: $RUN"
echo "Trainer: $TRAINER"
echo "Dataset: $DATASET"
echo "Fold: 0"
echo "Epochs: 250"
echo "Learning rate: 0.01"
echo "Weight decay: 0.0003"

singularity exec --nv \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/nnUNetv2_train" \
    "$DATASET" 2d 0 \
    -tr "$TRAINER"

echo "$RUN COMPLETE"