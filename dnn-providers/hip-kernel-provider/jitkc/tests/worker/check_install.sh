#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# An installed jitkc compiles a kernel in an environment with no library search path: jitkc and
# jitkc-worker find the SDK's libLLVM (and comgr) through their RUNPATH, never LD_LIBRARY_PATH.
#   check_install.sh <build dir> <test kernels dir> <scratch dir>
set -u
BUILD=$1
KERNELS=$2
SCRATCH=$3
fail=0
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH"
cmake --install "$BUILD" --prefix "$SCRATCH/prefix" > "$SCRATCH/install.log" 2>&1 || { cat "$SCRATCH/install.log"; echo "FAIL: install"; exit 1; }
JITKC=$(find "$SCRATCH/prefix" -path '*/bin/jitkc' | head -1)
WORKER=$(find "$SCRATCH/prefix" -name jitkc-worker | head -1)
for f in "$JITKC" "$WORKER"; do
  [ -n "$f" ] || { echo "FAIL: jitkc or jitkc-worker not installed"; exit 1; }
  rp=$(readelf -d "$f" | grep -E 'RUNPATH|RPATH')
  echo "$(basename "$f"): $rp"
  echo "$rp" | grep -q RUNPATH || { echo "FAIL: $f has no RUNPATH"; fail=1; }
  # Every DT_NEEDED resolves without a search path from the environment.
  if env -i PATH=/usr/bin:/bin ldd "$f" | grep -q 'not found'; then
    env -i PATH=/usr/bin:/bin ldd "$f" | grep 'not found'
    echo "FAIL: $f has unresolved libraries"
    fail=1
  fi
done
out=$(env -i PATH=/usr/bin:/bin HOME="$SCRATCH" "$JITKC" compile "$KERNELS/vadd/vadd.jitkcd.json" --target gfx1151 -o "$SCRATCH/vadd" 2>&1)
echo "$out" | head -5
if [ -s "$SCRATCH/vadd.co" ] && echo "$out" | grep -q '"ok": true'; then
  echo "installed jitkc compiled vadd: $(stat -c %s "$SCRATCH/vadd.co") bytes, no LD_LIBRARY_PATH"
else
  echo "FAIL: the installed jitkc could not compile"
  fail=1
fi
[ $fail = 0 ] && echo PASS
exit $fail
