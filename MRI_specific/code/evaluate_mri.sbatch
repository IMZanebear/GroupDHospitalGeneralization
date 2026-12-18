#!/bin/bash
#SBATCH --job-name=MRI_eval
#SBATCH --account=jhu159
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/BDD_mri_specific/logs/eval_%j.out
#SBATCH --error=/home/%u/BDD_mri_specific/logs/eval_%j.err

set -euo pipefail

module load singularitypro/4.1.2

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

RAW="$PROJECT/nnUNet_raw/Dataset001_SAMLRUNMC"

for CONFIG in Control N4 BiasMild BiasStrong N4BiasMild Rician; do

    TRAINER="nnUNetTrainer_RUNMC_MRI_${CONFIG}"

    PRED="$SCRATCH/external_predictions/$TRAINER"

    OUT="$HOME/BDD_mri_specific/evaluation/$CONFIG"

    mkdir -p "$OUT"

    singularity exec \
        --bind "$PROJECT,$SCRATCH,$HOME" \
        "$CONTAINER" \
        "$PROJECT/env/nnunet/bin/python" \
        "$PROJECT/code/evaluate_sites.py" \
        --pair "BMC:$PRED/BMC:$RAW/labelsTs_BMC" \
        --pair "HCRUDB:$PRED/HCRUDB:$RAW/labelsTs_HCRUDB" \
        --pair "UCL:$PRED/UCL:$RAW/labelsTs_UCL" \
        --pair "BIDMC:$PRED/BIDMC:$RAW/labelsTs_BIDMC" \
        --pair "HK:$PRED/HK:$RAW/labelsTs_HK" \
        --out_dir "$OUT"

done

echo "MRI-specific evaluation complete"