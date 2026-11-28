#!/bin/bash
# Submit N chained eval_models.sbatch jobs. Runs resume, so each job picks up where the previous one stopped.
#   MODELS="ttt3r cut3r" CONDS="*" bash slurm/chain_eval.sh 3 --partition=gpu,spgpu
#   env MODELS (required), CONDS (default *), DATASETS, ONLY: passed to eval_models.sh
#   env AFTER=<jobid>: the first job waits for that job to succeed (e.g. a pipeline test)
# Extra arguments go to sbatch and override the #SBATCH lines (partition, time, ...).
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:?number of chained jobs}; shift
mkdir -p logs
dep=${AFTER:+--dependency=afterok:$AFTER}
for i in $(seq 1 "$N"); do
  id=$(sbatch --parsable $dep "$@" \
    --export=ALL,MODELS="${MODELS:?}",CONDS="${CONDS:-*}",DATASETS="${DATASETS:-}",ONLY="${ONLY:-}" \
    slurm/eval_models.sbatch)
  echo "job $i/$N: $id"
  dep=--dependency=afterany:$id
done
