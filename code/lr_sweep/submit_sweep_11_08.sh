#!/bin/bash                                                                     
set -euo pipefail

PROJECT=/expanse/lustre/projects/jhu159/$USER/BDD
cd "$PROJECT"

TRAINERS=(
    nnUNetTrainer_RUNMC_LR001
    nnUNetTrainer_RUNMC_LR0005
    nnUNetTrainer_RUNMC_LR0001
)

for TRAINER in "${TRAINERS[@]}"; do
    for FOLD in 0 1 2 3 4; do
        echo "Submitting $TRAINER fold $FOLD"

        # Inherit environment; set trainer and fold                             
        sbatch --export=ALL,TRAINER="$TRAINER",FOLD="$FOLD" \
               code/train_lr.sh
    done
done
