#!/bin/bash
#SBATCH --job-name=MRI_predict
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --output=/home/%u/BDD_mri_specific/logs/predict_%A_%a.out
#SBATCH --error=/home/%u/BDD_mri_specific/logs/predict_%A_%a.err

set -euo pipefail

module load singularitypro/4.1.2

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"
export nnUNet_compile=f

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
TRAINER="nnUNetTrainer_RUNMC_MRI_${CONFIG}"

if [ "$DATASET" -eq 2 ]; then
    RAW="$nnUNet_raw/Dataset002_SAMLRUNMC_N4"
else
    RAW="$nnUNet_raw/Dataset001_SAMLRUNMC"
fi

PRED_ROOT="$SCRATCH/external_predictions/$TRAINER"

for SITE in BMC HCRUDB UCL BIDMC HK; do

    mkdir -p "$PRED_ROOT/$SITE"

    singularity exec --nv \
        --bind "$PROJECT,$SCRATCH,$HOME" \
        "$CONTAINER" \
        "$PROJECT/env/nnunet/bin/nnUNetv2_predict" \
        -i "$RAW/imagesTs_$SITE" \
        -o "$PRED_ROOT/$SITE" \
        -d "$DATASET" \
        -c 2d \
        -tr "$TRAINER" \
        -f 0 \
        -chk checkpoint_final.pth \
        --continue_prediction

done

echo "$CONFIG inference complete"