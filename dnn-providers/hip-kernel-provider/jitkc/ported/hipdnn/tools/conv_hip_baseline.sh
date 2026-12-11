#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Builds the HIP originals of the ported conv kernels for the bench (jitkc_bench_conv_vs_hip), one code
# object per config line, with the same tile as the jitkc knobs.
#   CONV_HIP_REPO=<rocm-libraries checkout> CONV_HIP_BRANCH=<branch> \
#     ported/hipdnn/tools/conv_hip_baseline.sh <igemm|dw> <cfg_file> <dtype f16|bf16|f32> <out_dir> [arch]
# Sources: the HIP conv kernels (descriptors/conv/{igemm,depthwise_valu}/kernels) on CONV_HIP_BRANCH of the
# rocm-libraries checkout CONV_HIP_REPO (read-only, via git show).
set -e
mode=$1 cfg=$2 dt=$3 out=$4 arch=${5:-gfx1151}
REPO=${CONV_HIP_REPO:?set CONV_HIP_REPO to a rocm-libraries checkout}
BR=${CONV_HIP_BRANCH:?set CONV_HIP_BRANCH to the branch holding the HIP conv kernels}
D=dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/conv
inc=$out/inc
mkdir -p "$inc"
for f in $(git -C "$REPO" ls-tree --name-only "$BR" $D/igemm/kernels/ $D/depthwise_valu/kernels/); do
  git -C "$REPO" show "$BR:$f" > "$inc/$(basename $f)"
done
case $dt in f16) T=_Float16; ATOM=K1AtomWmma11F16;; bf16) T=k1_bf16; ATOM=K1AtomWmma11Bf16;; f32) T=float;; esac
[ "$mode" = dw ] && [ "$dt" = bf16 ] && T=__bf16
grep -v '^#' "$cfg" | while read -r tag rest; do
  [ -z "$tag" ] && continue
  declare -A k=(); for kv in $rest; do k[${kv%%=*}]=${kv#*=}; done
  if [ "$mode" = dw ]; then
    defs="-DCONV_DW_TYPE=$T -DCONV_DW_VARIANT=6 -DCONV_DW_LAYOUT=0 -DCONV_DW_KH=${k[R]} -DCONV_DW_KW=${k[S]} -DCONV_DW_TH=${k[th]} -DCONV_DW_TW=${k[tw]} -DCONV_DW_VEC=${k[vec]} -DCONV_DW_STRIDE=${k[stride]}"
    src=$inc/ConvDepthwiseValu.cpp
  else
    defs="-DCONV_IGEMM_T=$T -DCONV_IGEMM_FMA=0 -DCONV_IGEMM_ATOM=$ATOM -DCONV_IGEMM_MATH=0 -DCONV_IGEMM_BM=${k[bm]} -DCONV_IGEMM_BN=${k[bn]} -DCONV_IGEMM_BK=${k[bk]} -DCONV_IGEMM_WM=${k[waves_m]} -DCONV_IGEMM_WN=${k[waves_n]} -DCONV_IGEMM_THREADS=0 -DCONV_IGEMM_VEC=${k[vec]} -DCONV_IGEMM_STAGES=1 -DCONV_IGEMM_DIR=0 -DCONV_IGEMM_SWZ=${k[swz]}"
    [ "${k[wpe]:-0}" != 0 ] && defs="$defs -DCONV_IGEMM_WAVES_MIN=${k[wpe]} -DCONV_IGEMM_WAVES_MAX=${k[wpe]}"
    src=$inc/ConvIgemm.cpp
  fi
  o=$out/${mode}_${dt}_${tag}.co
  [ -f "$o" ] || ${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang++ -x hip --offload-arch=$arch --cuda-device-only \
      --no-gpu-bundle-output -O3 -include hip/hip_runtime.h -I"$inc" $defs "$src" -o "$o"
  unset k
done
ls "$out"/${mode}_${dt}_*.co | wc -l
