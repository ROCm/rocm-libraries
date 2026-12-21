#!/bin/bash
# The AID remap GPU verification under one exclusive gpu-guard profiling run on
# one GPU, like run_verify.sh: run_aid_xval.sh first, run_aid.sh and the post-remap
# multicast mask sweep run_aid_mask.sh only if it passes.
#
#   ./run_aid_verify.sh GPU
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${1:?usage: run_aid_verify.sh GPU}
[[ $GPU != 0 ]] || { echo "GPU 0 is excluded"; exit 1; }

source "$HERE/common.sh"
build_host
"$HERE/run_aid.sh" --cpu-only
"$HERE/run_aid_mask.sh" --cpu-only
echo "$GPU" > "$GPU_FILE"

exec gpu-guard run --profile "runtime ClusterDim AID remap GPU verify ($USER)" --gpu "$GPU" -- \
    env RCD_IN_GUARD="$GPU" RCD_WORKDIR="$OUT" DEVELOP_TL="$DEVELOP_TL" bash -c '
        cd "'"$HERE"'"
        set -o pipefail
        echo "== AID remap verify  $(date)"
        echo "== four-way cross-check"
        ./run_aid_xval.sh || { echo "cross-check failed, full sweep not started"; exit 1; }
        grep -q "^RESULT: PASS" "'"$OUT"'"/aid_xval/mt256x256_f8/report.md \
            || { echo "cross-check failed, full sweep not started"; exit 1; }
        echo "== full sweep"
        ./run_aid.sh || exit 1
        echo "== multicast masks after the remap"
        ./run_aid_mask.sh
        echo "== finished  $(date)"'
