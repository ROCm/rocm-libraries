#!/bin/bash
set -eu
task_root="$HOME/aiter-custom-hipblaslt-image/round8/hostlaunch"
gpu=$1;case=$2;row=0;mode=1;order=$3;phase=$4
prefix="/dev/shm/rkayaith-m13env-20261215/shared/develop-rocm"
overlay="$task_root/overlays/$case"
export MXOPT_HOST_OVERLAY="$overlay"
export ROCM_PATH="$prefix" HIP_PATH="$prefix" ROCM_HOME="$prefix" ROCR_VISIBLE_DEVICES="$gpu" HIP_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$overlay/lib:$prefix/lib:$prefix/lib/rocm_sysdeps/lib:$prefix/llvm/lib:$prefix/lib/host-math/lib"
export PATH="$task_root/runtime-venv/bin:$prefix/bin:$prefix/llvm/bin:$PATH"
export PYTHONPATH="$task_root/runtime-tools:/dev/shm/rkayaith-m13env-20261215/shared/env/sources/aiter"
export TMPDIR="$task_root/tmp" AITER_JIT_DIR="$task_root/aiter-cache" FLYDSL_RUNTIME_CACHE_DIR="$task_root/flydsl-cache" TRITON_CACHE_DIR="$task_root/triton-cache" AMD_COMGR_CACHE_DIR="$task_root/comgr-cache"
unset CPATH CPLUS_INCLUDE_PATH AITER_HIPBLASLT_PATH HIPBLASLT_TENSILE_LIBPATH
IFS=- read -r m n k _ <<< "$case"
m=${m#m}; n=${n#n}; k=${k#k}
export ASMLAB_T="$n" ASMLAB_H1="$k" ASMLAB_H2="$m"
export ASMLAB_DIR="$task_root/validation/$case/row$(printf '%02d' "$row")-p$mode" ASMLAB_RE='Cijk_' ASMLAB_MAX=1 ASMLAB_MAXBUF=0 ASMLAB_LOGARGS=1
export MXOPT_KERNARG_PRELOAD_LOADS_HOST=1 MXOPT_LAST_ARRIVAL_SPLITK_HOST=1 MXOPT_SPLITK_XCD_COLOCATION_HOST=1 MXOPT_WEIGHT_SHARING_XCD_MAP_HOST=1 MXOPT_FIVE_WAY_SPLIT_K_HOST=1 MXOPT_XCD_GROUPING_HOST=1 MXOPT_HOSTLAUNCH_CODE_OBJECTS=1
export LD_PRELOAD="$task_root/runtime-tools/shim/libasmlab_shim.so"
exec "$task_root/runtime-venv/bin/python" "$task_root/run_timing.py" "$task_root" "$case" "$order" "$phase"
