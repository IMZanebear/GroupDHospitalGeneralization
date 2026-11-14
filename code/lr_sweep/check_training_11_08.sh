#!/bin/bash

PROJECT=/expanse/lustre/projects/jhu159/$USER/BDD
RESULTS=/expanse/lustre/scratch/$USER/temp_project/nnUNet_results

echo "========== SLURM JOBS =========="
squeue -u "$USER"

echo
echo "========== RECENT LOGS =========="
ls -lt "$PROJECT/logs" | head -15

echo
echo "========== TRAINING CHECKPOINTS =========="
find "$RESULTS" -name 'checkpoint_*.pth' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/\
null | sort -r | head -20

echo
echo "========== TRAINING LOG FILES =========="
find "$RESULTS" -name 'training_log_*.txt' -print 2>/dev/null
