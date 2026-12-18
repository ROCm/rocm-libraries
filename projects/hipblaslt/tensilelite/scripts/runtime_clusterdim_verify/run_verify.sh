#!/bin/bash
# The whole GPU verification under one exclusive gpu-guard profiling run on one
# GPU: the run waits for its turn (no queue jumping) and nobody else launches on
# the GPU while it lasts. The full sweep starts only if the four-way cross-check
# passes.
#
#   ./run_verify.sh GPU
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${1:?usage: run_verify.sh GPU}
[[ $GPU != 0 ]] || { echo "GPU 0 is excluded"; exit 1; }

source "$HERE/common.sh"
build_host
echo "$GPU" > "$GPU_FILE"

exec gpu-guard run --profile "runtime ClusterDim multicast mask GPU verify ($USER)" --gpu "$GPU" -- \
    env RCD_IN_GUARD="$GPU" RCD_WORKDIR="$OUT" DEVELOP_TL="$DEVELOP_TL" bash -c '
        set -o pipefail
        cd "'"$HERE"'"
        echo "== four-way cross-check  $(date)"
        ./run_xval.sh || { echo "cross-check FAILED: full sweep not started"; exit 1; }
        echo "== full sweep  $(date)"
        ./run_all.sh
        echo "== finished  $(date)"'
