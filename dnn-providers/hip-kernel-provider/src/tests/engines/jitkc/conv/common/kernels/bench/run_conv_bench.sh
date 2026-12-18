#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Runs jitkc_bench_conv_vs_hip over the real-model shapes, one locked run per shape.
#   src/tests/engines/jitkc/conv/common/kernels/bench/run_conv_bench.sh <build_dir> <hip_co_dir> <igemm|dw> <dtype> [shape-substring]
# HIP code objects first: src/tests/engines/jitkc/conv/common/kernels/tools/conv_hip_baseline.sh <mode> src/engines/jitkc/conv/tests/bench/conv_<...>.cfg <dtype> <hip_co_dir>
set -e
build=$1 co=$2 mode=$3 dt=$4 filt=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PORTS=$(cd "$HERE/../.." && pwd)  # src/engines/jitkc/conv: the kernels
if [ "$mode" = igemm ]; then
  cfg=$HERE/conv_igemm_fwd_wmma.cfg
  # label N H W C K R S stride pad [G [D T]]
  shapes="rn50_3x3_c64_56:16,56,56,64,64,3,3,1,1
rn50_1x1_c256k64_56:16,56,56,256,64,1,1,1,0
rn50_1x1_c64k256_56:16,56,56,64,256,1,1,1,0
rn50_3x3s2_c128_56:16,56,56,128,128,3,3,2,1
rn50_3x3_c128_28:16,28,28,128,128,3,3,1,1
rn50_3x3_c256_14:16,14,14,256,256,3,3,1,1
rn50_1x1_c1024k256_14:16,14,14,1024,256,1,1,1,0
rn50_3x3_c512_7:16,7,7,512,512,3,3,1,1
unet_3x3_c320_64:2,64,64,320,320,3,3,1,1
unet_3x3_c640_32:2,32,32,640,640,3,3,1,1
unet_3x3_c1280_16:2,16,16,1280,1280,3,3,1,1
rnx50_g32_3x3_c256_28:16,28,28,256,256,3,3,1,1,32
rnx50_g32_3x3_c512_14:16,14,14,512,512,3,3,1,1,32
r3d_3x3x3_c64_28x8:4,28,28,64,64,3,3,1,1,1,8,3
vae3d_3x3x3_c128_32x8:1,32,32,128,128,3,3,1,1,1,8,3"
else
  cfg=$HERE/conv_dw_rowtile.cfg
  shapes="mbv2_3x3_c144_56:16,56,56,144,144,3,3,1,1
mbv2_3x3_c384_14:16,14,14,384,384,3,3,1,1
mbv2_3x3s2_c144_56:16,56,56,144,144,3,3,2,1
effb0_5x5_c240_28:16,28,28,240,240,5,5,1,2
effb0_5x5s2_c672_14:16,14,14,672,672,5,5,2,2
convnext_7x7_c96_56:16,56,56,96,96,7,7,1,3
convnext_7x7_c384_14:16,14,14,384,384,7,7,1,3"
fi
for s in $shapes; do
  label=${s%%:*}; args=${s#*:}
  [ -n "$filt" ] && [[ $label != *$filt* ]] && continue
  echo "== $label"
  flock /tmp/jitkc-gpu.lock "$build/jitkc_bench_conv_vs_hip" "$PORTS" "$mode" "$co" "$cfg" "$dt" ${args//,/ }
done
