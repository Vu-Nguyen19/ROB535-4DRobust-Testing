#!/bin/bash
# CPU env for augment/*.py and the eval helpers (make_eval_roots, normalize_preds, summarize_models).
# imageio[ffmpeg] ships its own ffmpeg, so the mp4 previews work without a system ffmpeg.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
E=$(dirname "$(dirname "$AUG_PY")")
[ -x "$AUG_PY" ] || uv venv --python 3.11 "$E"
uv pip install --python "$AUG_PY" -r "$(dirname "$0")/requirements-augment.txt"
"$AUG_PY" -c "import cv2, scipy, imageio_ffmpeg; print('augment env ok', cv2.__version__)"
