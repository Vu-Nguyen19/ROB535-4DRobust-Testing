#!/usr/bin/env bash
#SBATCH --job-name=vggt4d-pilot-rerun
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/gpfs/accounts/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/rob535_team36/ylhunter/Results/vggt4d_pilot_reruns/slurm/pilot_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh

nvidia-smi --query-gpu=name,memory.total --format=csv
"$VGGT4D_ENV/bin/python" -c \
  'import torch; assert torch.cuda.is_available(), "CUDA is not available"; print("CUDA device:", torch.cuda.get_device_name(0))'
"$VGGT4D_ENV/bin/python" eval/run_vggt4d_pilot_tree.py \
  --phase "${PILOT_PHASE:?Set PILOT_PHASE to MainShortSequences or remaining}" \
  --task-id "$SLURM_ARRAY_TASK_ID"
