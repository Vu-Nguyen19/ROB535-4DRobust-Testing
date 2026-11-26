# Shared settings for every script in this repo. Source it, don't execute it.
# Override any value by exporting it first, or put the exports in env.local.sh (git-ignored, sourced here).
_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_REPO/env.local.sh" ] && source "$_REPO/env.local.sh"

# Team shared dir. Clean images + GT are read from $TEAM/manan/Easi3R/data (team's Easi3R layout);
# VGGT4D code from $TEAM/manan/VGGT4D; the scoring scripts from $TEAM/manan/manan_easi3r/eval.
export TEAM=${TEAM:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/rob535_team36}
# Augmented datasets: physics/, corrupt/, corrupt_gt/ (already generated, shared with the team).
export AUG_DATA=${AUG_DATA:-$TEAM/augment_data}
# Your working dir for evaluation: eval_roots/ (symlink trees) and results/ (predictions + metrics).
export OUT=${OUT:-$TEAM/$USER/4drobust}
# Python envs and model repos (setup/*.sh install here; shared so the team builds them once).
export ENVROOT=${ENVROOT:-$TEAM/envs_4drobust}
export MODELS_DIR=${MODELS_DIR:-$TEAM/models_4drobust}
export VGGT4D_ENV=${VGGT4D_ENV:-$ENVROOT/vggt4d}
export AUG_PY=${AUG_PY:-$ENVROOT/augment/bin/python}

export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/$USER/uv-cache}
export UV_LINK_MODE=copy
export PATH=$HOME/.local/bin:$PATH
module load ffmpeg/7.1.0 >/dev/null 2>&1 || true
