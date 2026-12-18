#!/bin/bash
#SBATCH --job-name=mri_import
#SBATCH --account=jhu159
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=mri_import_%j.out
#SBATCH --error=mri_import_%j.err

export PROJECT="/expanse/lustre/projects/jhu159/$USER/BDD"
export SCRATCH="/expanse/lustre/scratch/$USER/temp_project"

export nnUNet_raw="$PROJECT/nnUNet_raw"
export nnUNet_preprocessed="$SCRATCH/nnUNet_preprocessed"
export nnUNet_results="$SCRATCH/nnUNet_results"
export nnUNet_compile=f

export CONTAINER="/expanse/lustre/projects/jhu159/canc/02_mednistGPU_demo/containers/pytorch_2405.sif"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

module load singularitypro/4.1.2

singularity exec \
    --bind "$PROJECT,$SCRATCH,$HOME" \
    "$CONTAINER" \
    "$PROJECT/env/nnunet/bin/python" \
    -c "from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_RUNMC_MRI import *; print('MRI trainer imports successful')" 

