#!/bin/bash
#SBATCH --job-name=eval_models
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from the repo root (mkdir -p logs first):
#   sbatch --export=ALL,MODELS="vggt4d ttt3r",CONDS="original fog_* snow_* rain_*" slurm/eval_models.sbatch
# Resumable; chain more jobs with --dependency=afterany:<id> until everything is done.
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
timeout --signal=KILL 7h45m bash eval/eval_models.sh "${MODELS:?}" "${CONDS:-*}" ${DATASETS:-}
