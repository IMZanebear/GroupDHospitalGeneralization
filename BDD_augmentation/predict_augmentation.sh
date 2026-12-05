#!/bin/bash
#SBATCH --job-name=aug_predict
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/home/%u/BDD_augmentation/logs/predict_%A_%a.out
#SBATCH --error=/home/%u/BDD_augmentation/logs/predict_%A_%a.err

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
    off_off
    off_mild
    off_strong
    mild_off
    mild_mild
    mild_strong
    strong_off
    strong_mild
    strong_strong
)

CONFIG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
TRAINER="nnUNetTrainer_RUNMC_Aug_${CONFIG}"

RAW="$nnUNet_raw/Dataset001_SAMLRUNMC"
PRED_ROOT="$SCRATCH/external_predictions/$TRAINER"

CHECKPOINT="$nnUNet_results/Dataset001_SAMLRUNMC/${TRAINER}__nnUNetPlans__2d/fold_0/checkpoint_final.pth"

test -f "$CHECKPOINT"

echo "Configuration: $CONFIG"
echo "Trainer: $TRAINER"

for SITE in BMC HCRUDB UCL BIDMC HK; do

    INPUT="$RAW/imagesTs_$SITE"
    OUTPUT="$PRED_ROOT/$SITE"

    test -d "$INPUT"
    mkdir -p "$OUTPUT"

    echo "Predicting $SITE using $CONFIG"

    singularity exec --nv \
        --bind "$PROJECT,$SCRATCH,$HOME" \
        "$CONTAINER" \
        "$PROJECT/env/nnunet/bin/nnUNetv2_predict" \
        -i "$INPUT" \
        -o "$OUTPUT" \
        -d 1 \
        -c 2d \
        -tr "$TRAINER" \
        -f 0 \
        -chk checkpoint_final.pth \
        --continue_prediction

    echo "Completed $CONFIG : $SITE"

done

echo "All five external hospitals completed: $CONFIG"
