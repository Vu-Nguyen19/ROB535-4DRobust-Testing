#!/bin/bash
#SBATCH --job-name=e3r_worker
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G          # Easi3R needs ~30-60G host RAM
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Easi3R on the team's augmented data, via Vu's eval/run_model.sh. Pass account/partition on the CLI:
#   mkdir -p logs; sbatch -A <account> -p <partition> slurm/easi3r_worker.sbatch      (from the repo root)
# Many workers share one queue of (condition, dataset) units through lock dirs in $OUT/locks:
#   <unit>.lock/  being run by the job id inside; stale locks (job gone) are taken over
#   <unit>.done   one full pass finished (sequences that still failed are listed in <unit>.missing)
# >=80 GB GPUs (Blackwell) run Bonn first (it OOMs on 48 GB), then help with Sintel/TUM.
# Re-submitting is safe: run_model.sh skips sequences that already have pred_traj.txt.
set -uo pipefail

module load cuda/12.8.1 >/dev/null 2>&1   # libcudart for the cu128 curope build
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env.sh
LK=$OUT/locks; LOGS=$OUT/unit_logs; mkdir -p "$LK" "$LOGS"
DEADLINE=$(( $(date +%s) + ${BUDGET:-27600} ))   # 7h40m of the 8 h wall
GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "$GMEM" -gt 80000 ]; then DSETS=${DSETS:-"bonn sintel tum"}; else DSETS=${DSETS:-"sintel tum"}; fi

# original, then every level 3, then 2, then 1
CONDS="original"
for l in 3 2 1; do for c in fog snow rain lowres mask corrupt drop noise blur; do CONDS="$CONDS ${c}_$l"; done; done

seq_count() {  # ds cond -> number of sequences in the eval root
  local r=$OUT/eval_roots/$2/data
  case $1 in
    sintel) ls "$r/sintel/training/final" | wc -l ;;
    bonn)   ls "$r/bonn/rgbd_bonn_dataset" | wc -l ;;
    tum)    ls "$r/tum" | wc -l ;;
  esac
}

for ds in $DSETS; do
  for c in $CONDS; do
    u=${c}__${ds}
    [ -e "$LK/$u.done" ] && continue
    if ! mkdir "$LK/$u.lock" 2>/dev/null; then
      owner=$(cat "$LK/$u.lock/job" 2>/dev/null)
      if [ -n "$owner" ] && squeue -h -j "$owner" 2>/dev/null | grep -q .; then continue; fi
      echo "taking over stale lock $u (job $owner)"
    fi
    echo "$SLURM_JOB_ID" > "$LK/$u.lock/job"
    left=$(( DEADLINE - $(date +%s) ))
    if [ "$left" -lt 1200 ]; then rm -rf "$LK/$u.lock"; echo "out of time"; exit 0; fi
    echo "$(date -Is) start $u (${left}s left)"
    timeout -k 60 "$left" bash eval/run_model.sh easi3r "$c" "$ds" >> "$LOGS/$u.log" 2>&1
    rc=$?
    res=$OUT/results/models/easi3r/$c/$ds
    n_ok=$(ls "$res"/*/pred_traj.txt 2>/dev/null | wc -l)
    n_all=$(seq_count "$ds" "$c")
    echo "$(date -Is) end $u rc=$rc preds=$n_ok/$n_all"
    if [ "$rc" -ne 124 ] && [ "$rc" -ne 137 ] && [ "$n_ok" -gt 0 ]; then
      [ "$n_ok" -lt "$n_all" ] && echo "$n_ok/$n_all on $(hostname) ${GMEM}MiB job $SLURM_JOB_ID" > "$LK/$u.missing"
      touch "$LK/$u.done"
    fi
    rm -rf "$LK/$u.lock"
  done
done
echo "no work left for this worker"
