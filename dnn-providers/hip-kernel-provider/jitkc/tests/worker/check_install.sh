#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# An installed jitkc names no path of the build machine and compiles a kernel in an environment with no library
# search path:
# - the installed jitkc, jitkc-worker and libjitkc carry RUNPATH entries relative to $ORIGIN only (no absolute
#   directory: the build machine's SDK, build tree or home);
# - installed into an SDK's prefix (here: a scratch prefix that links the SDK's libLLVM and comgr where the SDK
#   puts them, <prefix>/lib/llvm/lib and <prefix>/lib), jitkc and jitkc-worker find them through that RUNPATH,
#   never LD_LIBRARY_PATH, and compile;
# - with the CMake package installed (JITKC_INSTALL_PACKAGE, <package> 1), the knowledge base is installed with it
#   (every file of kb/, no Python bytecode cache) and find_package(jitkc) against the prefix sets JITKC_KB_DIR to
#   that copy; without the package (<package> 0), neither the package nor the knowledge base is installed.
#   check_install.sh <build dir> <test kernels dir> <scratch dir> <SDK libLLVM dir> <SDK comgr dir> <package 0|1>
set -u
BUILD=$1
KERNELS=$2
SCRATCH=$3
LLVM_LIBDIR=$4
COMGR_LIBDIR=$5
PACKAGE=$6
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

# The knowledge base, installed with the package and named by it.
SOURCE_KB=$(cd "$KERNELS/../../kb" && pwd)
CONFIG=$(find "$PREFIX" -name jitkcConfig.cmake | head -1)
if [ "$PACKAGE" = 1 ]; then
  if [ -z "$CONFIG" ]; then
    echo "FAIL: the CMake package is not installed (no jitkcConfig.cmake under $PREFIX)"
    fail=1
  else
    PROBE="$SCRATCH/kb_probe"
    mkdir -p "$PROBE"
    cat > "$PROBE/CMakeLists.txt" <<'PROBE_EOF'
cmake_minimum_required(VERSION 3.25)
project(jitkc_kb_probe LANGUAGES NONE)
find_package(jitkc REQUIRED)
file(WRITE "${CMAKE_BINARY_DIR}/kb_dir.txt" "${JITKC_KB_DIR}")
PROBE_EOF
    if ! cmake -S "$PROBE" -B "$PROBE/build" -Djitkc_DIR="$(dirname "$CONFIG")" > "$SCRATCH/kb_probe.log" 2>&1; then
      cat "$SCRATCH/kb_probe.log"
      echo "FAIL: find_package(jitkc) against the installed prefix failed"
      fail=1
    else
      KB=$(cat "$PROBE/build/kb_dir.txt")
      echo "JITKC_KB_DIR: $KB"
      case "$KB" in
        "$PREFIX"/*) ;;
        *) echo "FAIL: JITKC_KB_DIR ($KB) is not inside the install prefix $PREFIX"; fail=1 ;;
      esac
      missing=0
      while IFS= read -r f; do
        rel=${f#"$SOURCE_KB"/}
        if ! cmp -s "$f" "$KB/$rel"; then
          echo "FAIL: kb/$rel is not installed under JITKC_KB_DIR (or differs)"
          missing=1
        fi
      done < <(find "$SOURCE_KB" -type f ! -path '*/__pycache__/*' ! -name '*.pyc')
      [ $missing = 0 ] || fail=1
      if [ -n "$(find "$KB" -name __pycache__ -o -name '*.pyc' 2>/dev/null)" ]; then
        echo "FAIL: the installed knowledge base carries Python bytecode caches"
        fail=1
      fi
      [ $missing = 0 ] && echo "knowledge base installed at JITKC_KB_DIR: $(find "$KB" -type f | wc -l) files"
    fi
  fi
else
  if [ -n "$CONFIG" ] || [ -d "$PREFIX/share/jitkc/kb" ]; then
    echo "FAIL: JITKC_INSTALL_PACKAGE is off, but the package or the knowledge base was installed"
    fail=1
  else
    echo "JITKC_INSTALL_PACKAGE is off: no package and no knowledge base installed, as expected"
  fi
fi
[ $fail = 0 ] && echo PASS
exit $fail
