#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f env.sh || ! -f eval/run_paired_models.py ]]; then
    echo "Run this command from the repository root." >&2
    exit 2
fi
export TEAM="${TEAM:-$(cd ../.. && pwd)}"
export OUT="${OUT:-$PWD/../Results}"
source env.sh
if [[ $# -ne 1 || ( "$1" != "vggt4d" && "$1" != "vggt" ) ]]; then
    echo "Usage: bash eval/submit_paired_models.sh {vggt4d|vggt}" >&2
    exit 2
fi
exec "$VGGT4D_ENV/bin/python" -B eval/run_paired_models.py "$1" --submit
