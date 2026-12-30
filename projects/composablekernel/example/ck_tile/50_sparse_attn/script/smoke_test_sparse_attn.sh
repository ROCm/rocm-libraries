#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Smoke test for all sparse attention variants.
# Usage: bash smoke_test_sparse_attn.sh                     (auto-find exe)
#        bash smoke_test_sparse_attn.sh /path/to/build      (search in build dir)
#        EXE=/path/to/exe bash smoke_test_sparse_attn.sh    (explicit exe path)

set -euo pipefail

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE[0]}") && pwd)
EXE_NAME=tile_example_sparse_attn_fwd

if [ -z "${EXE:-}" ]; then
    SEARCH_DIR="${1:-.}"
    EXE="$(find "$SEARCH_DIR" -name $EXE_NAME -type f 2>/dev/null | head -n 1)"
fi

if [ -z "$EXE" ] || [ ! -x "$EXE" ]; then
    echo "ERROR: Cannot find executable '$EXE_NAME'"
    echo "  Run from CK root or build directory, or pass build dir as argument:"
    echo "    bash smoke_test_sparse_attn.sh /path/to/build"
    exit 1
fi

GPU_arch=${GPU_arch:-}
if [ -z "$GPU_arch" ] ; then
    GPU_arch=$(rocminfo | grep -E 'Name:\s+gfx' | head -n1 | awk '{print $2}')
fi

CURR_FAILS_FILE=${CURR_FAILS_FILE:-"sparse_attn_fwd_fails_$GPU_arch.txt"}
rm -f $CURR_FAILS_FILE
touch $CURR_FAILS_FILE
KNOWN_FAILS_FILE=${KNOWN_FAILS_FILE:-"$SCRIPT_DIR/sparse_attn_fwd_known_fails_$GPU_arch.txt"}

COMMON_ARGS='-v=1 -warmup=0 -repeat=1'

# Every run validates against a single-threaded CPU reference whose cost grows with seqlen^2, so
# the defaults are a subset sized for CI (about 150 runs at seqlen 1024). The full matrix is
#   PERMS="0 1" SL=4096 PRECS="fp16 bf16" QSCALES="perwarp perblock perthread pertensor" \
#   SAGE_QKDTYPES="int8 fp8" SAGE_GROUP_QSCALES="perwarp pertensor"
# and takes hours when run serially.
#   PERMS    : iperm/operm directions to sweep (default: 1)
#   SL       : seqlen of the validated cases (default: 1024)
#   PRECS    : precisions swept by every case (default: bf16; fp16 then gets a short sanity pass)
#   QSCALES  : sage qscale modes, batch (default: perwarp)
#   SAGE_GROUP_QSCALES : sage qscale modes, group (default: perwarp)
#   SAGE_QKDTYPES : sage Q/K quant dtypes (default: int8; fp8 then gets a short sanity pass)
#   VARIANTS : APIs to test (default all); tokens: jenga vsa sparge sparge_sage
#   SAGE_QBLKS : sage Q routing block sizes to sweep (K block is always 64)
PERMS="${PERMS:-1}"
SL="${SL:-1024}"
PRECS="${PRECS:-bf16}"
QSCALES="${QSCALES:-perwarp}"
SAGE_GROUP_QSCALES="${SAGE_GROUP_QSCALES:-perwarp}"
SAGE_QKDTYPES="${SAGE_QKDTYPES:-int8}"
# sparge_sage needs gfx950 (transpose-load plus FP8/INT8 MFMA), so it is off by default elsewhere.
case "$GPU_arch" in
    gfx950*) DEFAULT_VARIANTS="jenga vsa sparge sparge_sage" ;;
    *)       DEFAULT_VARIANTS="jenga vsa sparge" ;;
esac
VARIANTS="${VARIANTS:-$DEFAULT_VARIANTS}"
SAGE_QBLKS="${SAGE_QBLKS:-128 256}"

# sage_geom <q_block_size> : routing-geometry flags. 256-token Q blocks need the similarity gate
# off (their means are merged from 128-token means); 128 keeps the default gate.
sage_geom() {
    if [ "$1" = 256 ] ; then echo "-q_block_size=256 -k_block_size=64 -simthreshold=0"
    else echo "-q_block_size=$1 -k_block_size=64" ; fi
}

# want <token> : true if the variant is in the selected set.
want() { case " $VARIANTS " in *" $1 "*) return 0;; *) return 1;; esac; }

run_exe() {
    # Skip if this invocation's -api=<x> is not in VARIANTS.
    local a api=""
    for a in "$@"; do case "$a" in -api=*) api="${a#-api=}";; esac; done
    if [ -n "$api" ] && ! want "$api"; then return 0; fi
    set +e
    echo ">>> $EXE $*"
    "$EXE" "$@"
    local ret=$?
    if [ $ret -ne 0 ] ; then
        echo "FAILED: $EXE_NAME $*"
        echo "$EXE_NAME $*" >> $CURR_FAILS_FILE
    fi
    set -e
}

echo "============================================================"
echo "Smoke Test: Sparse Attention"
echo "============================================================"
echo "Executable: $EXE"
echo ""

# ============================================================================
# Jenga tests
# ============================================================================
echo ""
echo "=== Jenga Sparse Attention ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    run_exe $COMMON_ARGS -api=jenga -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=jenga -prec=$prec -b=2 -h=4 -d=128 -s=$SL  -sparsity=0.3 -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=jenga -prec=$prec -b=1 -h=8 -h_k=2 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    # jenga batch ignores -mask; use sparge/vsa for masked workloads.
    # Elementwise bias (rank 0/1, batch + mask=0 only).
    run_exe $COMMON_ARGS -api=jenga -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=jenga -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -iperm=$perm -operm=$perm
done
done

# ============================================================================
# Jenga group tests
# ============================================================================
echo ""
echo "=== Jenga group ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=4 -h=4 -d=128 -s=1024 -sparsity=0.3 -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=2 -h=8 -h_k=2 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    # group + elementwise bias (rank 0/1/2). alibi excluded: known mask-drift under bias amplification.
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=jenga -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:2 -iperm=$perm -operm=$perm
done
done

# ============================================================================
# VSA tests
# ============================================================================
echo ""
echo "=== VSA Sparse Attention ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL  -sparsity=0.3 -iperm=$perm -operm=$perm
    # Top-left causal
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # Bottom-right causal
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=b -iperm=$perm -operm=$perm
    # SWA / generic window (t:l,r / b:l,r / g:y,x / xt:N), same syntax as 01_fmha.
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t:-1,0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t:128,32 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=b:0,32 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=g:128,32 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=xt:256 -iperm=$perm -operm=$perm
    # bias: elementwise rank 0/1 + alibi rank 0/1 (batch only).
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=b -iperm=$perm -operm=$perm
    # elementwise rank=2 (full b*h*sq*sk, no broadcast).
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:2 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:2 -mask=t -iperm=$perm -operm=$perm
done
done

# ============================================================================
# VSA group tests
# ============================================================================
echo ""
echo "=== VSA group ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    # mask=0 (regression guard for the NoMask dispatch fix)
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=b -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=8 -h_k=2 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # group + alibi (rank 0/1, requires causal mask).
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=b -iperm=$perm -operm=$perm
    # group + elementwise rank 0/1/2.
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:2 -iperm=$perm -operm=$perm
done
done

# ============================================================================
# SpargeAttention tests
# ============================================================================
echo ""
echo "=== SpargeAttention ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    # CDF mode, no mask
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    # Top-left causal
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # Bottom-right causal
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=b -iperm=$perm -operm=$perm
    # SWA / generic window — same expressivity as 01_fmha (mask.hpp parses all 4 forms).
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t:128,32 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=g:128,32 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=xt:256 -iperm=$perm -operm=$perm
    # Attention sink
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -sink=1 -iperm=$perm -operm=$perm
    # CDF mode, passed explicitly (it is also the default -sparge_mode)
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -sparge_mode=cdf -iperm=$perm -operm=$perm
    # Stage 2 P*V skip threshold. Clustered Q/K: on uniform noise no block is ever skipped.
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.3 -pvthreshd=12 -data=clustered -mask=t -iperm=$perm -operm=$perm
    # ragged length: the rows past the end of the last Q tile must not take part in the decision
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=1000 -sparsity=0.3 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.3 -pvthreshd=12 -data=clustered -bias=e:1 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.3 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    # K smoothing off
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -smooth_k=0 -iperm=$perm -operm=$perm
    # Sim threshold (K-sim/Q-sim union)
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -simthreshold=0.5 -data=clustered -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -simthreshold=0.5 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    # Print sparsity (FLOP/byte rescale path)
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -print_sparsity=1 -iperm=$perm -operm=$perm
    # bias: elementwise rank 0/1 (batch only)
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -mask=t -iperm=$perm -operm=$perm
    # bias: alibi rank 0/1 (requires causal mask)
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a   -mask=b -iperm=$perm -operm=$perm
    # elementwise rank=2 (full b*h*sq*sk, no broadcast).
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:2 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:2 -mask=t -iperm=$perm -operm=$perm
done
done

# ============================================================================
# Sparge group tests (s=1024 keeps CPU mask reference tractable per sub-batch)
# ============================================================================
echo ""
echo "=== Sparge group ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    # CDF mode, no mask
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    # Top-left causal
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=8 -h_k=2 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    # group + alibi (rank 0/1, requires causal mask).
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=a   -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=a:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=a   -mask=b -iperm=$perm -operm=$perm
    # group + elementwise rank 0/1/2 (padded [B,h_or_1,max_sq,max_sk]; kernel reads per-batch sub-region).
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:1 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -bias=e:2 -iperm=$perm -operm=$perm
done
done

# ============================================================================
# SpargeAttention-Sage (quantized) tests
# sparge block selection + SageAttention quantization (INT8/FP8 QK + per-channel
# FP8 V). bf16 ONLY here; fp16 input needs -vdtype=float (see below). Requires gfx950/MI350.
# ============================================================================
echo ""
echo "=== SpargeAttention-Sage (quantized) ==="
for qblk in $SAGE_QBLKS ; do
geom="$(sage_geom $qblk)"
for qkdtype in $SAGE_QKDTYPES ; do
for qscale in $QSCALES ; do
for perm in $PERMS ; do
    # no mask
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    # Top-left causal
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=1 -h=8 -h_k=2 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    # Elementwise bias rank=1
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -iperm=$perm -operm=$perm
    # ALIBI, with and without a causal mask
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a -iperm=$perm -operm=$perm
    # Top-k selection with the similarity gate off (the gate selects every block on random data),
    # ragged lengths: a short last K block, and a last Q block of one 128-token tile.
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -sparge_mode=topk -b=1 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -sparge_mode=topk -b=2 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -mask=t -sink=1 -iperm=$perm -operm=$perm
    # CDF selection with the gate off, sliding window
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t:700,0 -iperm=$perm -operm=$perm
    # Stage 2 P*V skip threshold on clustered Q/K (decided per 128-row Q tile)
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -sparge_mode=topk -b=1 -h=4 -d=128 -s=$SL -sparsity=0.3 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
done
done
done
done

# ============================================================================
# Sparge-Sage group tests (s=1024 keeps CPU mask reference tractable per sub-batch)
# bf16 ONLY; requires gfx950/MI350.
# ============================================================================
echo ""
echo "=== Sparge-Sage group ==="
for qblk in $SAGE_QBLKS ; do
geom="$(sage_geom $qblk)"
for qkdtype in $SAGE_QKDTYPES ; do
for qscale in $SAGE_GROUP_QSCALES ; do
for perm in $PERMS ; do
    # no mask
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    # Top-left causal
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    # GQA
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -b=2 -h=8 -h_k=2 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    # Top-k selection with the similarity gate off, ragged per-sequence lengths
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -sparge_mode=topk -b=3 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=$qkdtype -qscale=$qscale $geom -simthreshold=0 -sparge_mode=topk -b=3 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
done
done
done
done

# ============================================================================
# Sparge-Sage with unquantized V (-vdtype=float): INT8 Q/K, V stays bf16 / fp16.
# PERWARP only; batch + group. Requires gfx950/MI350.
# ============================================================================
echo ""
echo "=== Sparge-Sage, float V ==="
for qblk in $SAGE_QBLKS ; do
geom="$(sage_geom $qblk)"
for prec in $PRECS ; do
for perm in $PERMS ; do
    sage_fv="-api=sparge_sage -prec=$prec -qkdtype=int8 -qscale=perwarp -vdtype=float $geom"
    run_exe $COMMON_ARGS $sage_fv -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -b=1 -h=8 -h_k=2 -d=128 -s=$SL -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=e:1 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -b=2 -h=4 -d=128 -s=$SL -sparsity=0.5 -bias=a -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -simthreshold=0 -sparge_mode=topk -b=1 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -simthreshold=0 -sparge_mode=topk -b=1 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -simthreshold=0 -sparge_mode=topk -b=1 -h=4 -d=128 -s=$SL -sparsity=0.3 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -mode=1 -simthreshold=0 -sparge_mode=topk -b=2 -h=4 -d=128 -s=1024 -sparsity=0.3 -pvthreshd=12 -data=clustered -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -mode=1 -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -mode=1 -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS $sage_fv -mode=1 -simthreshold=0 -sparge_mode=topk -b=3 -h=4 -d=128 -s=1600 -s_k=1500 -sparsity=0.5 -iperm=$perm -operm=$perm
done
done
done

# ============================================================================
# Logits soft cap (Gemma-style; NO_BIAS only). batch + group, all 3 APIs.
# ============================================================================
echo "=== Logits soft cap ==="
for prec in $PRECS ; do
for perm in $PERMS ; do
    # Batch mode + cap=8 (Gemma-2 / Gemma-3 style)
    run_exe $COMMON_ARGS -api=jenga  -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=0          -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa    -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t          -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -prec=$prec -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t          -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
    # Group mode
    run_exe $COMMON_ARGS -api=jenga  -mode=1 -prec=$prec -b=4 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=0  -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=vsa    -mode=1 -prec=$prec -b=4 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t  -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=$prec -b=4 -h=4 -d=128 -s=1024 -sparsity=0.5 -mask=t  -logits_soft_cap=8.0 -iperm=$perm -operm=$perm
done
done

# ============================================================================
# Sanity pass for the precision / quant dtype the sweeps above left out.
# ============================================================================
case " $PRECS " in *" fp16 "*) ;; *)
    echo "=== fp16 sanity ==="
    run_exe $COMMON_ARGS -api=jenga  -prec=fp16 -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5
    run_exe $COMMON_ARGS -api=vsa    -prec=fp16 -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t
    run_exe $COMMON_ARGS -api=sparge -prec=fp16 -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t
    run_exe $COMMON_ARGS -api=sparge -prec=fp16 -b=1 -h=4 -d=128 -s=$SL -sparsity=0.6 -pvthreshd=12 -data=clustered
    run_exe $COMMON_ARGS -api=sparge -mode=1 -prec=fp16 -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5
    run_exe $COMMON_ARGS -api=sparge_sage -prec=fp16 -qkdtype=int8 -qscale=perwarp -vdtype=float $(sage_geom 128) -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5
    run_exe $COMMON_ARGS -api=sparge_sage -prec=fp16 -qkdtype=int8 -qscale=perwarp -vdtype=float $(sage_geom 256) -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t
    ;;
esac
case " $SAGE_QKDTYPES " in *" fp8 "*) ;; *)
    echo "=== sage fp8 Q/K sanity ==="
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=fp8 -qscale=perwarp $(sage_geom 128) -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5
    run_exe $COMMON_ARGS -api=sparge_sage -prec=bf16 -qkdtype=fp8 -qscale=perwarp $(sage_geom 256) -b=1 -h=4 -d=128 -s=$SL -sparsity=0.5 -mask=t
    run_exe $COMMON_ARGS -api=sparge_sage -mode=1 -prec=bf16 -qkdtype=fp8 -qscale=perwarp $(sage_geom 128) -b=2 -h=4 -d=128 -s=1024 -sparsity=0.5
    ;;
esac

echo ""
echo "============================================================"

new_fails_count=0
known_fails_count=0
if [ -f $KNOWN_FAILS_FILE ] ; then
    echo "Comparing current fails ($CURR_FAILS_FILE) against known fails ($KNOWN_FAILS_FILE):"
    while IFS= read -r line; do
        if grep -Fxq "$line" $KNOWN_FAILS_FILE; then
            echo "Known fail: $line"
            known_fails_count=$(($known_fails_count + 1))
        else
            echo "New fail: $line"
            new_fails_count=$(($new_fails_count + 1))
        fi
    done < $CURR_FAILS_FILE
else
    new_fails_count=$(wc -l < $CURR_FAILS_FILE)
    echo "No known fails file, all fails ($new_fails_count) are new:"
    cat $CURR_FAILS_FILE
fi
echo "New fails count: $new_fails_count; Known fails count: $known_fails_count"
echo "============================================================"
exit $(($new_fails_count != 0))
