#!/usr/bin/env bash
#SBATCH --job-name=vggt4d-pilot-eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/accounts/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/rob535_team36/ylhunter/Results/vggt4d_pilot_reruns/slurm/evaluate_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh

"$VGGT4D_ENV/bin/python" eval/evaluate_vggt4d_pilot.py
