#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# build-lane.sh <lane-dir> <install-prefix> <build-dir>
#
# Builds one harness lane into <build-dir>/<lane-id>/, where <lane-id> is the basename of
# <lane-dir>. A lane with a CMakeLists.txt is configured against the hipDNN install at
# <install-prefix> with ROCm clang and built (its CMakeLists.txt builds `drafts/*.cpp`); a lane
# without one (a Python-only lane) has nothing built. Either way the lane's *.py files, and those
# in its `drafts/`, are staged into <build-dir>/<lane-id>/, so test_*.py files end up beside the
# lane's binaries for run-tests.sh.
#
# Environment (all optional):
#   ROCM_PATH                 ROCm prefix (default /opt/rocm)
#   CMAKE_PREFIX_PATH         extra prefixes for find_package, for example one that holds GTest
#   CXXFLAGS, LDFLAGS         read by CMake at configure time; this script never overrides them
#   CMAKE_BUILD_PARALLEL_LEVEL, HARNESS_JOBS
#                             build parallelism (HARNESS_JOBS wins, then CMAKE_BUILD_PARALLEL_LEVEL; with neither, 4)
#
# The build log is <build-dir>/<lane-id>/build.log; its tail goes to stderr on failure.
# Exit: 0 built or staged, 2 bad usage, otherwise the failing step's status.
set -u

die() {
    echo "build-lane.sh: $*" >&2
    exit "${2:-1}"
}

[ $# -eq 3 ] || die "usage: build-lane.sh <lane-dir> <install-prefix> <build-dir>" 2
lane_dir=$1
install=$2
build_root=$3

[ -d "$lane_dir" ] || die "lane directory not found: $lane_dir"
lane_dir=$(cd "$lane_dir" && pwd)
lane_id=$(basename "$lane_dir")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

mkdir -p "$build_root" || die "cannot create $build_root"
build_root=$(cd "$build_root" && pwd)
out=$build_root/$lane_id
mkdir -p "$out" || die "cannot create $out"

shopt -s nullglob
stale_files=("$out"/*.py "$out"/bin/draft_*)
py_files=("$lane_dir"/*.py "$lane_dir"/drafts/*.py)
shopt -u nullglob
if [ ${#stale_files[@]} -gt 0 ]; then
    rm -f "${stale_files[@]}" || die "cannot clean stale files in $out"
fi
if [ ${#py_files[@]} -gt 0 ]; then
    cp "${py_files[@]}" "$out"/ || die "cannot stage Python files into $out"
fi

if [ ! -f "$lane_dir/CMakeLists.txt" ]; then
    [ ${#py_files[@]} -gt 0 ] || die "$lane_dir has neither CMakeLists.txt nor *.py files"
    echo "build-lane.sh: $lane_id staged ${#py_files[@]} Python file(s) in $out"
    exit 0
fi

[ -d "$install" ] || die "install prefix not found: $install"
install=$(cd "$install" && pwd)
rocm=${ROCM_PATH:-/opt/rocm}
log=$out/build.log

jobs_arg=()
if [ -n "${HARNESS_JOBS:-}" ]; then
    jobs_arg=(--parallel "$HARNESS_JOBS")
elif [ -z "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
    jobs_arg=(--parallel 4)
fi

{
    nice -n 19 cmake -S "$lane_dir" -B "$out" -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_CXX_COMPILER="$rocm/llvm/bin/clang++" \
        -DROCM_PATH="$rocm" \
        -DHIPDNN_INSTALL="$install" \
        -DHARNESS_COMMON="$here" &&
    nice -n 19 cmake --build "$out" "${jobs_arg[@]}"
} >"$log" 2>&1
status=$?

if [ $status -ne 0 ]; then
    echo "build-lane.sh: $lane_id failed (log: $log); last 100 lines:" >&2
    tail -100 "$log" >&2
    exit $status
fi
echo "build-lane.sh: $lane_id built in $out (log: $log)"
