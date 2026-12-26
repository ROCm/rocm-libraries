#!/usr/bin/env bash
# ########################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ########################################################################

set -euo pipefail

installer="$(cd "$(dirname "$0")/.." && pwd)/install.sh"
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT

# install.sh creates release-debug even if it drops the build type. Capture
# the actual arguments to cmake (cmake3 on RHEL and CentOS) without building.
cmake() { printf '%s\n' "$@" > "$cmake_args_file"; }
cmake3() { cmake "$@"; }
make() { :; }
export -f cmake cmake3 make

check_build_type() (
  local expected=$1
  shift
  # install.sh removes the previous build directory relative to its caller.
  cd "$workdir"
  export cmake_args_file="$PWD/cmake.args"
  : > "$cmake_args_file"
  bash "$installer" "$@"
  if [[ $(grep '^-DCMAKE_BUILD_TYPE=' "$cmake_args_file") != "-DCMAKE_BUILD_TYPE=$expected" ]]; then
    echo "Expected install.sh $* to select $expected. CMake received:" >&2
    cat "$cmake_args_file" >&2
    exit 1
  fi
)

check_build_type Release
check_build_type Debug -g
check_build_type RelWithDebInfo -k
check_build_type RelWithDebInfo --relwithdebinfo
