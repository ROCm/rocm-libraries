#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Stage V on the GPU: runtime selection (no tuning) of every held-out graph, once with the native
# descriptor tree and once with the model tree (both from stagev_prep.py), logging each slot's
# selected kernel. Two rounds per tree; stagev_analyze.py reads the result.
#
# usage: stagev.sh <arch> <stage V dir>      env: HIPDNN_BUILD (required), EXTRA_LD_LIBRARY_PATH
set -uo pipefail
ARCH=${1:?arch}
OUT=${2:?stage V dir (stagev_prep.py output)}
: "${HIPDNN_BUILD:?set HIPDNN_BUILD to the hipDNN build tree}"
B=$HIPDNN_BUILD
J=${SLURM_JOB_ID:-local}
export TMPDIR=${TMPDIR:-/tmp}/stagev_$J
export LD_LIBRARY_PATH=${EXTRA_LD_LIBRARY_PATH:+$EXTRA_LD_LIBRARY_PATH:}${LD_LIBRARY_PATH:-}
mkdir -p "$TMPDIR"
echo "host $(hostname) arch $ARCH start $(date -Is)"
cd "$B/bin" || exit 1
for round in 1 2; do
    for tree in native model; do
        export HIPDNN_DESCRIPTOR_DIR="$OUT/$tree"
        export HIPDNN_CACHE_DIR="$TMPDIR/cache_${tree}_$round"
        mkdir -p "$HIPDNN_CACHE_DIR"
        HIPDNN_LOG_LEVEL=info timeout 5400 ./hipdnn_bench --graph-list "$OUT/graphs.txt" \
            --engine-name hipkernel:AttentionGeneralBwd --plugin-dir "$B/lib/hipdnn_plugins/engines" \
            --collect-immediate --ranking-metric time \
            > "$OUT/${tree}_$round.jsonl" 2> "$OUT/${tree}_$round.log"
        echo "$tree round $round rc=$? lines=$(wc -l < "$OUT/${tree}_$round.jsonl") $(date -Is)"
        grep -c "model is not used\|degrades to static_order\|cannot be brought up" "$OUT/${tree}_$round.log"
    done
done
echo "done $(date -Is)"
