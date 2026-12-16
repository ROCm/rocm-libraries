#!/bin/bash
# Build the capture shim against the selected private prefix: shim/build.sh -> shim/libasmlab_shim.so
set -eu
cd "$(dirname "$0")"
${ROCM_PATH:?}/llvm/bin/clang++ -O2 -std=c++17 -fPIC -shared -Wno-unused-value -Wno-unused-result -fno-color-diagnostics -D__HIP_PLATFORM_AMD__ -I${ROCM_PATH:?}/include \
  -Wl,--version-script=asmlab_shim.map asmlab_shim.cpp -o libasmlab_shim.so -L${ROCM_PATH:?}/lib -lamdhip64 -ldl
echo built $(sha256sum libasmlab_shim.so)
