#!/bin/bash
# Install Easi3R and TTT3R for Blackwell (torch 2.7.1 + cu128), code under $MODELS_DIR, envs under $ENVROOT.
#   bash setup_models.sh [easi3r] [ttt3r]
# Easi3R: copy of the teammate's patched repo (manan/Easi3R, code only; data/ and checkpoints/ are symlinks),
#         so their tree and cu118 env stay untouched.
# TTT3R : fresh clone of github.com/Inception3D/TTT3R + CUT3R checkpoint cut3r_512_dpt_4_64.pth.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/env.sh"
module load cuda/12.8.1 >/dev/null 2>&1 || true
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0;12.0"
M=$MODELS_DIR
mkdir -p "$M"
targets=("$@"); [ ${#targets[@]} -gt 0 ] || targets=(easi3r ttt3r)

make_env() {  # $1 env dir, $2 requirements file
  # managed CPython: the system python3.11 on Great Lakes has no Python.h, so curope would not build
  [ -x "$1/bin/python" ] || uv venv --python 3.11 --python-preference only-managed "$1"
  uv pip install --python "$1/bin/python" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$1/bin/python" -r "$2" "numpy<2" evo setuptools wheel ninja \
    --constraint <(printf 'torch==2.7.1\ntorchvision==0.22.1\nnumpy<2\n')
}

build_curope() {  # $1 python, $2 curope dir
  # torch >= 2.6 dropped Tensor.type() inside AT_DISPATCH; scalar_type() works on old and new torch
  sed -i 's/tokens\.type()/tokens.scalar_type()/' "$2/kernels.cu"
  (cd "$2" && rm -rf build ./*.so && "$1" setup.py build_ext --inplace) \
    && echo "curope built in $2" || echo "WARNING: curope build failed in $2 (falls back to slow pytorch RoPE)"
}

for t in "${targets[@]}"; do
  case $t in
  easi3r)
    SRC=$TEAM/manan/Easi3R
    rsync -a --delete --exclude data --exclude checkpoints --exclude build --exclude '*.so' --exclude __pycache__ \
      "$SRC/" "$M/Easi3R/"
    ln -sfn "$SRC/data" "$M/Easi3R/data"
    ln -sfn "$SRC/checkpoints" "$M/Easi3R/checkpoints"
    make_env "$ENVROOT/easi3r_cu128" "$M/Easi3R/requirements.txt"
    # Pin everything else to the versions of the team's working cu121 env (tested end to end with torch 2.7.1:
    # same TUM ATE as the cu121 env). Unpinned installs break Easi3R: matplotlib>=3.11 removed cm.get_cmap,
    # newer evo dropped ape(est_name=...). launch.py also imports sam2 and viser.
    SAM2_BUILD_CUDA=0 uv pip install --python "$ENVROOT/easi3r_cu128/bin/python" \
      --constraint <(printf 'torch==2.7.1\ntorchvision==0.22.1\n') -r "$REPO/setup/easi3r_cu128_lock.txt" \
      -e "$M/Easi3R/viser" -e "$M/Easi3R/third_party/sam2"
    # OpenCV >= 4.9 SQPnP throws an assertion on degenerate points (corrupted frames) instead of returning
    # success=False, which kills the whole sequence. Treat it as a failed PnP attempt (DUSt3R then falls back).
    "$ENVROOT/easi3r_cu128/bin/python" - "$M/Easi3R/dust3r/cloud_opt/init_im_poses.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = """        success, R, T, inliers = cv2.solvePnPRansac(pts3d[msk], pixels[msk], K, None,
                                                    iterationsCount=niter_PnP, reprojectionError=5, flags=cv2.SOLVEPNP_SQPNP)
"""
new = """        try:  # OpenCV>=4.9 SQPnP asserts on degenerate points (corrupted frames); treat as a failed attempt
            success, R, T, inliers = cv2.solvePnPRansac(pts3d[msk], pixels[msk], K, None,
                                                        iterationsCount=niter_PnP, reprojectionError=5, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            success = False
"""
if old in s:
    open(p, "w").write(s.replace(old, new)); print("patched fast_pnp")
else:
    print("fast_pnp already patched" if "except cv2.error" in s else "WARNING: fast_pnp not found, not patched")
PY
    build_curope "$ENVROOT/easi3r_cu128/bin/python" "$M/Easi3R/croco/models/curope"
    "$ENVROOT/easi3r_cu128/bin/python" -c "import torch, dust3r; print('easi3r env ok', torch.__version__)" \
      2>/dev/null || (cd "$M/Easi3R" && "$ENVROOT/easi3r_cu128/bin/python" -c "import torch; import dust3r.model; print('easi3r env ok', torch.__version__)")
    ;;
  ttt3r)
    [ -d "$M/TTT3R/.git" ] || git clone https://github.com/Inception3D/TTT3R.git "$M/TTT3R"
    make_env "$ENVROOT/ttt3r" "$M/TTT3R/requirements.txt"
    uv pip install --python "$ENVROOT/ttt3r/bin/python" gdown
    build_curope "$ENVROOT/ttt3r/bin/python" "$M/TTT3R/src/croco/models/curope"
    [ -s "$M/TTT3R/src/cut3r_512_dpt_4_64.pth" ] || (cd "$M/TTT3R/src" && "$ENVROOT/ttt3r/bin/gdown" --fuzzy \
      "https://drive.google.com/file/d/1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD/view?usp=drive_link" -O cut3r_512_dpt_4_64.pth)
    ls -la "$M/TTT3R/src/cut3r_512_dpt_4_64.pth"
    ;;
  esac
done
echo "setup_models done"
