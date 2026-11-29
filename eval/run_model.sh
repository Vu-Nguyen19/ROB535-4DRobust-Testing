#!/bin/bash
# Run one model on one condition and score it with the team's eval scripts (identical for every model).
#   bash run_model.sh MODEL COND [DATASET ...]        MODEL = vggt4d | easi3r | ttt3r | cut3r
#   env ONLY="alley_2 crowd3"   restrict to these sequences (default: every scene present in the condition)
#   env SCORE_ONLY=1            skip inference, re-score what exists
# Input : $OUT/eval_roots/<COND>/data/...   (python make_eval_roots.py)
# Output: $OUT/results/models/<MODEL>/<COND>/<ds>/<seq>/{frame_%04d.npy, pred_traj.txt} + pose_metrics.json,
#         video_depth_{scale_shift,scale}.json (Sintel/Bonn only; TUM has no depth protocol here)
# A sequence with pred_traj.txt is skipped, so re-running resumes.
set -uo pipefail
WA_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$WA_DIR/../env.sh"
MODEL=${1:?model}; COND=${2:?condition}; shift 2
DSETS=("$@"); [ ${#DSETS[@]} -gt 0 ] || DSETS=(sintel bonn tum)
ROOT=$OUT/eval_roots/$COND
[ -d "$ROOT/data" ] || { echo "no eval root $ROOT (run make_eval_roots.py)"; exit 1; }
EASI3R_TEAM=$TEAM/manan/Easi3R
EVAL=$TEAM/manan/manan_easi3r/eval
EPY=$TEAM/manan/envs/easi3r/bin/python      # scoring env (cu118 torch, run on CPU)
MODELS=$MODELS_DIR

img_dir() {  # dataset seq -> image dir inside the eval root
  case $1 in
    sintel) echo "$ROOT/data/sintel/training/final/$2" ;;
    bonn)   echo "$ROOT/data/bonn/rgbd_bonn_dataset/rgbd_bonn_$2/rgb_110" ;;
    tum)    echo "$ROOT/data/tum/$2/rgb_all_stride30" ;;
  esac
}
seqs_in_root() {
  case $1 in
    sintel) ls "$ROOT/data/sintel/training/final" 2>/dev/null ;;
    bonn)   ls "$ROOT/data/bonn/rgbd_bonn_dataset" 2>/dev/null | sed 's/^rgbd_bonn_//' ;;
    tum)    ls "$ROOT/data/tum" 2>/dev/null ;;
  esac
}

infer_vggt4d() {  # ds out seqs...
  local ds=$1 out=$2; shift 2
  local stage=/tmp/$USER/stage_vggt4d/$COND/$ds
  rm -rf "$stage"; mkdir -p "$stage"
  for s in "$@"; do ln -s "$(readlink -f "$(img_dir "$ds" "$s")")" "$stage/$s"; done
  (cd "$TEAM/manan/VGGT4D" && "$VGGT4D_ENV/bin/python" demo_vggt4d.py --input_dir "$stage" --output_dir "$out") \
    2>&1 | tee -a "$out/run.log"
}

infer_easi3r() {  # Easi3R (DUSt3R backbone, team protocol: --no_crop for depth datasets, crop for TUM pose)
  local ds=$1 out=$2; shift 2
  local extra=""; [ "$ds" != tum ] && extra="--no_crop"
  (cd "$MODELS/Easi3R" && EASI3R_DATA_ROOT=$ROOT/data OPENBLAS_NUM_THREADS=1 \
    "$ENVROOT/easi3r_cu128/bin/torchrun" --nproc_per_node=1 --master_port=$((29500 + RANDOM % 500)) launch.py \
      --mode=eval_pose --use_atten_mask --pretrained=checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth \
      --eval_dataset="$ds" --output_dir="$out" --seq_list "$@" $extra) 2>&1 | tee -a "$out/run.log"
  # keep only what scoring needs (Easi3R also dumps ~120 attention/mask images per sequence)
  for s in "$@"; do
    find "$out/$s" -maxdepth 1 \( -name '*_fused*' -o -name 'dynamic_mask_*' -o -name 'init_conf_*' \
      -o -name 'conf_*' -o -name '*.glb' \) -exec rm -rf {} + 2>/dev/null
  done
}

run_cut3r_family() {  # $1 = state update rule (ttt3r | cut3r), then ds out seqs...
  # TTT3R's repo runs both: same CUT3R checkpoint, only --model_update_type differs (cut3r = the baseline).
  # The repo's eval code reads data/<...> relative to the repo, so data/ is pointed at this condition's root.
  # Runs are serial, so swapping the symlink is safe.
  local upd=$1 ds=$2 out=$3; shift 3
  local repo=$MODELS/TTT3R py=${TTT3R_PY:-$ENVROOT/ttt3r/bin/python}
  ln -sfn "$ROOT/data" "$repo/data"
  (cd "$repo" && "$py" eval/relpose/launch.py --weights src/cut3r_512_dpt_4_64.pth --output_dir "$out" \
      --eval_dataset "$ds" --size 512 --model_update_type "$upd" --seq_list "$@") 2>&1 | tee -a "$out/run.log"
  if [ "$ds" != tum ]; then
    (cd "$repo" && "$py" eval/video_depth/launch.py --weights src/cut3r_512_dpt_4_64.pth --output_dir "$out/_depth" \
        --eval_dataset "$ds" --size 512 --model_update_type "$upd" --seq_list "$@") 2>&1 | tee -a "$out/run.log"
  fi
  # normalise per-frame depth to frame_%04d.npy next to pred_traj.txt (count must equal the input frames)
  "$AUG_PY" "$WA_DIR/normalize_preds.py" --pred "$out" --depth "$out/_depth" --model "$upd" \
    --root "$ROOT" --dataset "$ds" --seqs "$@"
}
infer_ttt3r() { run_cut3r_family ttt3r "$@"; }
infer_cut3r() { run_cut3r_family cut3r "$@"; }

score() {  # ds out
  local ds=$1 out=$2
  (cd "$ROOT" && env -u EASI3R_DATA_ROOT CUDA_VISIBLE_DEVICES="" "$EPY" "$EVAL/rescore_pose.py" \
      --results "$out" --dataset "$ds" --repo .) 2>&1 | tail -n 2
  if [ "$ds" != tum ]; then
    # Both alignments in one process (eval/score_depth.py, same protocol as $EVAL/video_depth_eval.py). Use the GPU
    # only if the scoring env's cu118 torch supports it (compute capability < 10, i.e. not the Blackwell nodes).
    local cc hide=1
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1)
    [[ "$cc" =~ ^[0-9]+$ ]] && [ "$cc" -lt 10 ] && hide=
    ${hide:+env CUDA_VISIBLE_DEVICES=} "$EPY" "$WA_DIR/score_depth.py" --pred_root "$out" --dataset "$ds" \
      --data_root "$ROOT/data" --easi3r_repo "$EASI3R_TEAM" --team_eval "$EVAL" 2>&1 | grep -E "seqs\):|^\[" | tail -n 4
  fi
}

for ds in "${DSETS[@]}"; do
  out=$OUT/results/models/$MODEL/$COND/$ds
  mkdir -p "$out"
  todo=()
  for s in $(seqs_in_root "$ds"); do
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $s "* ]]; then continue; fi
    # done = pose saved, plus depth for Sintel/Bonn. TTT3R/CUT3R write all poses before any depth, so a job
    # killed in between would otherwise leave sequences that resume skips and that never get depth.
    if [ ! -s "$out/$s/pred_traj.txt" ] || { [ "$ds" != tum ] && [ ! -s "$out/$s/frame_0000.npy" ]; }; then
      todo+=("$s")
    fi
  done
  if [ -z "${SCORE_ONLY:-}" ] && [ ${#todo[@]} -gt 0 ]; then
    echo "== $MODEL $COND/$ds: ${#todo[@]} sequences"
    START=$(date +%s)
    # Peak GPU memory: sample nvidia-smi every 0.5 s while the model runs (the job's single GPU, whole-device
    # use, so it includes the CUDA context and PyTorch's cached blocks). Model-agnostic; NA without a GPU.
    mem_log=$(mktemp)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem_log" 2>/dev/null &
    smi_pid=$!
    "infer_$MODEL" "$ds" "$out" "${todo[@]}"
    kill "$smi_pid" 2>/dev/null; wait "$smi_pid" 2>/dev/null
    peak=$(sort -n "$mem_log" | tail -n 1); rm -f "$mem_log"
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr ' ' _)
    echo "$(date -Is) $MODEL $COND $ds n=${#todo[@]} wall=$(( $(date +%s) - START ))s" \
      "peak_gpu_mem_MiB=${peak:-NA} gpu=${gpu:-NA}" >> "$out/runtime.txt"
  fi
  ls "$out"/*/pred_traj.txt >/dev/null 2>&1 && { echo "== score $MODEL $COND/$ds"; score "$ds" "$out"; }
done
