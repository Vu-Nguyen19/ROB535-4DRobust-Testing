#!/bin/bash
#SBATCH --job-name=augment
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Regenerate the augmented datasets on CPU (only needed to change them; they are already in $AUG_DATA).
#   sbatch slurm/augment.sbatch            (submit from the repo root, after mkdir -p logs)
cd "$SLURM_SUBMIT_DIR"; source env.sh
cd augment
"$AUG_PY" physics_weather.py --jobs 16
"$AUG_PY" corrupt_images.py --jobs 16
