#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# An installed jitkc names no path of the build machine and compiles a kernel in an environment with no library
# search path:
# - the installed jitkc, jitkc-worker and libjitkc carry RUNPATH entries relative to $ORIGIN only (no absolute
#   directory: the build machine's SDK, build tree or home);
# - installed into an SDK's prefix (here: a scratch prefix that links the SDK's libLLVM and comgr where the SDK
#   puts them, <prefix>/lib/llvm/lib and <prefix>/lib), jitkc and jitkc-worker find them through that RUNPATH,
#   never LD_LIBRARY_PATH, and compile.
#   check_install.sh <build dir> <test kernels dir> <scratch dir> <SDK libLLVM dir> <SDK comgr dir>
set -u
BUILD=$1
KERNELS=$2
SCRATCH=$3
LLVM_LIBDIR=$4
COMGR_LIBDIR=$5
fail=0
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH"
PREFIX="$SCRATCH/prefix"
cmake --install "$BUILD" --prefix "$PREFIX" > "$SCRATCH/install.log" 2>&1 || { cat "$SCRATCH/install.log"; echo "FAIL: install"; exit 1; }
JITKC=$(find "$PREFIX" -path '*/bin/jitkc' | head -1)
WORKER=$(find "$PREFIX" -name jitkc-worker | head -1)
LIB=$(find "$PREFIX" -name 'libjitkc.so*' -type f | head -1)
[ -n "$JITKC" ] && [ -n "$WORKER" ] && [ -n "$LIB" ] || { echo "FAIL: jitkc, jitkc-worker or libjitkc not installed"; exit 1; }

# RUNPATH: $ORIGIN-relative entries only, in every installed binary.
for f in "$JITKC" "$WORKER" "$LIB"; do
  rp=$(readelf -d "$f" | grep -E 'RUNPATH|RPATH' | sed -n 's/.*\[\(.*\)\]/\1/p')
  echo "$(basename "$f"): RUNPATH [$rp]"
  IFS=: read -ra entries <<< "$rp"
  for e in "${entries[@]}"; do
    case "$e" in
      '$ORIGIN'|'$ORIGIN/'*) ;;
      *) echo "FAIL: $f carries a RUNPATH entry that is not \$ORIGIN-relative: $e"; fail=1 ;;
    esac
  done
done
for f in "$JITKC" "$WORKER"; do
  readelf -d "$f" | grep -q RUNPATH || { echo "FAIL: $f has no RUNPATH"; fail=1; }
done

# The prefix as an SDK prefix: the SDK's code generator libraries where the SDK keeps them.
mkdir -p "$PREFIX/lib/llvm/lib"
for so in "$LLVM_LIBDIR"/libLLVM*.so*; do
  [ -e "$PREFIX/lib/llvm/lib/$(basename "$so")" ] || ln -s "$so" "$PREFIX/lib/llvm/lib/"
done
# Everything else of the SDK's library directory too (comgr, and what the SDK's libraries load through their own
# RUNPATH, such as lib/rocm_sysdeps), unless jitkc installed an entry of that name.
for entry in "$COMGR_LIBDIR"/*; do
  [ -e "$PREFIX/lib/$(basename "$entry")" ] || ln -s "$entry" "$PREFIX/lib/"
done

for f in "$JITKC" "$WORKER"; do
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
