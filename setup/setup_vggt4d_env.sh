#!/bin/bash
# VGGT4D env for Blackwell (torch 2.7.1+cu128; the team's cu118 env can't run on sm_120).
# numpy<2: open3d 0.18 segfaults in Vector3dVector under numpy 2 (VGGT4D stage 3). open3d 0.19 needs glibc 2.31.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
rm -rf "$VGGT4D_ENV"
uv venv --python 3.11 "$VGGT4D_ENV"
export VIRTUAL_ENV=$VGGT4D_ENV
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r "$TEAM/manan/VGGT4D/requirements.txt" "open3d==0.18.0" -c "$(dirname "$0")/vggt4d_constraints.txt"
"$VGGT4D_ENV/bin/python" -c "
import numpy as np, open3d as o3d, torch
o3d.utility.Vector3dVector(np.random.rand(100,3).astype(np.float32))
x=torch.randn(256,256,device='cuda'); print('torch', torch.__version__, 'numpy', np.__version__, torch.cuda.get_device_name(), (x@x).sum().item())"
# corrupted (black/noise) frames crash VGGT4D's mask refinement; idempotent fix, see patch_vggt4d.py
"$VGGT4D_ENV/bin/python" "$(dirname "$0")/patch_vggt4d.py" "$TEAM/manan/VGGT4D"
echo VGGT4D_ENV_DONE
