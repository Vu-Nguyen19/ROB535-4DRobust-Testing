#!/usr/bin/env bash
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
"$VGGT4D_ENV/bin/python" -c \
  'import torch; assert torch.cuda.is_available(), "CUDA is not available"; print("CUDA device:", torch.cuda.get_device_name(0))'
exec "$VGGT4D_ENV/bin/python" -B eval/run_paired_models.py \
  "${PAIRED_MODEL:?Missing model}" --plan "${PAIRED_PLAN:?Missing plan}" \
  --task-id "$SLURM_ARRAY_TASK_ID"
