#!/bin/bash
# Capture one production GEMM-only launch.
# Usage: capture.sh OUTDIR {hipbmm,flydsl} [ENV=val ...] -- [capture.py args]
#   ASMLAB_LIB=prod|closest|reduce selects the hipBLASLt build (see env.sh).
set -u
out=$1 backend=$2; shift 2
envs=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
[ $# -gt 0 ] && shift
cd /workspace
for e in "${envs[@]}"; do export "$e"; done
source asmlab/scripts/env.sh
rm -rf "$out"; mkdir -p "$out"
case $backend in
  hipbmm) re='^Cijk_' ;;
  flydsl) re='mxscale|flydsl' ;;
esac
env ASMLAB_DIR="$out" ASMLAB_RE="${ASMLAB_RE:-$re}" LD_PRELOAD=/workspace/asmlab/shim/libasmlab_shim.so \
  python3 asmlab/scripts/capture.py "$out" "$backend" "$@" 2>&1 | grep -v -i warning | tee "$out/capture.log"
ls "$out/caps"
