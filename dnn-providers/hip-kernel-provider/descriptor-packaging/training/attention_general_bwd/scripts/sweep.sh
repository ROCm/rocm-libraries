#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Time every main-slot candidate of every graph of a set with `hipdnn_bench --sweep`, on the GPU
# of this host. The set is either generated (hipdnn_corpus_gen, sdpa_bwd, filtered to what the
# engine serves on this GPU) or reused (a corpus directory holding graphs/*.fb).
#
# usage: sweep.sh <arch> <out dir> --count N --seed S [--exclude-corpus DIR]
#        sweep.sh <arch> <out dir> --corpus DIR
# env:   HIPDNN_BUILD          hipDNN build tree (bin/hipdnn_bench, bin/hipdnn_corpus_gen,
#                              bin/hipdnn_list_engines, lib/hipdnn_plugins/engines); required
#        EXTRA_LD_LIBRARY_PATH prepended to LD_LIBRARY_PATH (ROCm system libraries, kpack)
#
# Writes <out dir>/corpus (when generated), <out dir>/sweep_<graph>.csv and .err per graph.
# Heavy: 2000 graphs take hours. Run it through a GPU scheduler, not on a login node.
set -uo pipefail

ARCH=${1:?arch}
OUT=${2:?out dir}
shift 2
COUNT="" SEED="" EXCLUDE="" REUSE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --count) COUNT=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --exclude-corpus) EXCLUDE=$2; shift 2 ;;
        --corpus) REUSE=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
: "${HIPDNN_BUILD:?set HIPDNN_BUILD to the hipDNN build tree}"
if [ -z "$REUSE" ] && { [ -z "$COUNT" ] || [ -z "$SEED" ]; }; then
    echo "give --corpus DIR, or --count N and --seed S" >&2
    exit 2
fi

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)
B=$HIPDNN_BUILD
P=$B/lib/hipdnn_plugins/engines
ENGINE=hipkernel:AttentionGeneralBwd
J=${SLURM_JOB_ID:-local}
export TMPDIR=${TMPDIR:-/tmp}/sweep_$J
export LD_LIBRARY_PATH=${EXTRA_LD_LIBRARY_PATH:+$EXTRA_LD_LIBRARY_PATH:}${LD_LIBRARY_PATH:-}
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname) arch $ARCH start $(date -Is)"
rocminfo | grep -m2 -o "gfx9[0-9a-f]*" || true
cd "$B/bin" || exit 1
./hipdnn_list_engines --plugin-dir "$P" 2>&1 | grep -A1 "AttentionGeneralBwd"

CORPUS="$OUT/corpus"
if [ -n "$REUSE" ]; then
    CORPUS="$REUSE"
    echo "reusing corpus $CORPUS"
else
    HIPDNN_LOG_LEVEL=info ./hipdnn_corpus_gen \
        --operations "$REPO/projects/hipdnn/tools/corpus_gen/operations" \
        --operation sdpa_bwd --engine-name "$ENGINE" --plugin-dir "$P" \
        --output "$OUT/corpus" --count "$COUNT" --seed "$SEED" \
        --bench-path "$B/bin/hipdnn_bench" ${EXCLUDE:+--exclude-corpus "$EXCLUDE"} \
        > "$OUT/corpus_gen.log" 2>&1
    echo "corpus_gen rc=$? $(date -Is)"
    tail -8 "$OUT/corpus_gen.log"
fi

n=0
for g in "$CORPUS"/graphs/*.fb; do
    [ -f "$g" ] || continue
    n=$((n + 1))
    name=$(basename "$g")
    HIPDNN_LOG_LEVEL=info timeout 300 ./hipdnn_bench --graph "$g" --engine-name "$ENGINE" \
        --plugin-dir "$P" --sweep --problem-id "$name" \
        > "$OUT/sweep_$name.csv" 2> "$OUT/sweep_$name.err"
    rc=$?
    rows=$(($(wc -l < "$OUT/sweep_$name.csv") - 1))
    echo "sweep $n $name rc=$rc candidate_rows=$rows"
    [ $rc -ne 0 ] && tail -3 "$OUT/sweep_$name.err"
done
echo "graphs swept: $n"
echo "done $(date -Is)"
