#!/bin/bash
# Evaluate models on many conditions, then summarise.
#   bash eval_models.sh "vggt4d ttt3r easi3r" "original fog_* snow_3" [DATASET ...]
#   env ONLY="alley_2 crowd3 rgbd_dataset_freiburg3_walking_halfsphere"   restrict scenes (smoke tests)
# Condition patterns are globbed against $OUT/eval_roots/. Resumable: finished sequences are skipped.
set -uo pipefail
WA_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$WA_DIR/../env.sh"
MODELS_=${1:?models}; PATS=${2:-"*"}; shift 2 || true
[ -d "$OUT/eval_roots" ] || "$AUG_PY" "$WA_DIR/make_eval_roots.py"
conds=()
set -f; pats=($PATS); set +f   # split the patterns without globbing them against the current directory
for p in "${pats[@]}"; do for d in "$OUT"/eval_roots/$p; do [ -d "$d" ] && conds+=("$(basename "$d")"); done; done
[ ${#conds[@]} -gt 0 ] || { echo "no eval roots match '$PATS' in $OUT/eval_roots"; exit 1; }
# original first so ratios are available as soon as possible
mapfile -t conds < <(printf '%s\n' "${conds[@]}" | sort -u | awk '$0=="original"{print "0 "$0; next}{print "1 "$0}' | sort | cut -d" " -f2)
echo "models: $MODELS_ | ${#conds[@]} conditions: ${conds[*]}"
for m in $MODELS_; do
  for c in "${conds[@]}"; do
    bash "$WA_DIR/run_model.sh" "$m" "$c" "$@"
  done
done
"$AUG_PY" "$WA_DIR/summarize_models.py" | tail -n 3
