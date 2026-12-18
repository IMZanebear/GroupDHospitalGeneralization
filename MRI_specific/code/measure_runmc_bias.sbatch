#!/bin/bash
#SBATCH --job-name=RUNMC_bias
#SBATCH --account=jhu159
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/BDD_mri_specific/logs/measure_%j.out

set -euo pipefail

module load singularitypro/4.1.2

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"

export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=8

CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/python" \
    "$PROJECT/code/mri_specific/measure_runmc_bias.py"