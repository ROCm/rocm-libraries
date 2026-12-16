#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# run-tests.sh <build-dir> <out-dir> --install <prefix> --arch A --variant V --head H
#              [--filter <lane>/<pattern>]... [--env K=V]... [--timeout S]
#
# Runs the tests that build-lane.sh left in <build-dir>/<lane>/ and appends one line per test to
# <out-dir>/outcomes.tsv (no header, tab-separated: test head arch variant outcome seconds log).
#
#   test      <lane>/<name>; <name> is `Suite.Name` for a gtest, the test function (with any
#             parameter id) for a pytest
#   outcome   PASS, FAIL, SKIP (the test skipped itself) or ERROR (timeout, no device, a pytest
#             usage or internal error, a fixture setup or teardown error, a listing or collection
#             that failed)
#   log       the test's full stdout and stderr, relative to <out-dir>
#
# Every subdirectory of <build-dir> is a lane. Its gtests are the executables in <lane>/bin/; its
# pytests are the <lane>/test_*.py files. Each test runs as one process with its own
# HIPDNN_CACHE_DIR, MIOPEN_USER_DB_PATH, MIOPEN_CUSTOM_CACHE_DIR and XDG_CACHE_HOME, under
# LD_LIBRARY_PATH=<prefix>/lib and PYTHONPATH=<prefix>/python.
#
# A listing failure is recorded as <lane>/<D>.listing for the executable draft_<D> and as
# <lane>/<exe>.listing for any other executable; a collection failure as <lane>/<file-stem>.collect.
#
# --filter <lane>/<pattern> narrows that lane to tests matching a gtest-style pattern
# (`a*:b*-c*`: colon-separated globs, then `-` and globs to exclude); repeat it to add patterns.
# A lane with no --filter runs every test. A pattern for a lane absent from <build-dir> is ignored.
# --env K=V is set for every test. --timeout S bounds each test (default 60); a test that exceeds
# it is recorded as ERROR and its log ends with `timeout after S s`.
#
# Environment (all optional): ROCM_PATH (default /opt/rocm), HARNESS_PYTHON (default python3),
# TMPDIR (cache and scratch root), AMD_COMGR_CACHE_DIR (default: a scratch directory shared by the
# run, so compilation results are cached on local disk).
#
# On a device arch (any --arch other than `host`) HARNESS_REQUIRE_DEVICE=1 is exported, so a test
# that cannot see a device fails instead of skipping.
# Exit: 0 when at least one test was recorded, 1 when none was selected, 2 on bad usage.
set -u

die() {
    echo "run-tests.sh: $*" >&2
    exit "${2:-1}"
}

usage() {
    die "usage: run-tests.sh <build-dir> <out-dir> --install <prefix> --arch A --variant V --head H [--filter <lane>/<pattern>]... [--env K=V]... [--timeout S]" 2
}

[ $# -ge 2 ] || usage
build_dir=$1
out_dir=$2
shift 2

install= arch= variant= head=
timeout_s=60
filter_lanes=() filter_pats=() env_args=()
while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || die "option $1 needs a value" 2
    case $1 in
        --install) install=$2 ;;
        --arch) arch=$2 ;;
        --variant) variant=$2 ;;
        --head) head=$2 ;;
        --timeout) timeout_s=$2 ;;
        --filter)
            case $2 in */*) ;; *) die "--filter wants <lane>/<pattern>, got '$2'" 2 ;; esac
            filter_lanes+=("${2%%/*}")
            filter_pats+=("${2#*/}")
            ;;
        --env)
            case $2 in *=*) ;; *) die "--env wants K=V, got '$2'" 2 ;; esac
            env_args+=("$2")
            ;;
        *) die "unknown option $1" 2 ;;
    esac
    shift 2
done
[ -n "$install" ] && [ -n "$arch" ] && [ -n "$variant" ] && [ -n "$head" ] || usage
case $timeout_s in '' | *[!0-9]*) die "--timeout wants whole seconds, got '$timeout_s'" 2 ;; esac
[ -d "$build_dir" ] || die "build directory not found: $build_dir" 2
[ -d "$install" ] || die "install prefix not found: $install" 2

mkdir -p "$out_dir" || die "cannot create $out_dir"
out_dir=$(cd "$out_dir" && pwd)
build_dir=$(cd "$build_dir" && pwd)
install=$(cd "$install" && pwd)
outcomes=$out_dir/outcomes.tsv
python=${HARNESS_PYTHON:-python3}
rocm=${ROCM_PATH:-/opt/rocm}

scratch=$(mktemp -d "${TMPDIR:-/tmp}/harness-tests.XXXXXX") || die "cannot create a scratch directory"
trap 'rm -rf "$scratch"' EXIT

export LD_LIBRARY_PATH="$install/lib:$rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$install/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export AMD_COMGR_CACHE_DIR=${AMD_COMGR_CACHE_DIR:-$scratch/comgr}
if [ "$arch" != host ]; then
    export HARNESS_REQUIRE_DEVICE=1
fi

# glob_any <name> <colon-separated globs>: success when the name matches one of them.
glob_any() {
    local name=$1 list=$2 pat
    local - IFS=:
    set -f # the patterns are globs for [[ ]], never for pathname expansion
    for pat in $list; do
        # shellcheck disable=SC2053 # the right side is a glob on purpose
        [[ $name == $pat ]] && return 0
    done
    return 1
}

# selected <lane> <name>: success when the lane has no filter or one of its filters matches.
selected() {
    local lane=$1 name=$2 i pat pos neg have=0
    for i in "${!filter_lanes[@]}"; do
        [ "${filter_lanes[$i]}" = "$lane" ] || continue
        have=1
        pat=${filter_pats[$i]}
        pos=${pat%%-*}
        neg=
        case $pat in *-*) neg=${pat#*-} ;; esac
        [ -n "$pos" ] || pos='*'
        if glob_any "$name" "$pos" && { [ -z "$neg" ] || ! glob_any "$name" "$neg"; }; then
            return 0
        fi
    done
    [ $have -eq 0 ]
}

recorded=0

# record <lane> <name> <outcome> <seconds> <log-relative-to-out-dir>
record() {
    printf '%s/%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$head" "$arch" "$variant" "$3" "$4" "$5" >>"$outcomes"
    recorded=$((recorded + 1))
}

# log_path <lane> <name>: a fresh log path (relative to out-dir) under logs/<lane>/.
log_path() {
    local safe n=1 rel
    safe=$(printf '%s' "$2" | tr -c 'A-Za-z0-9._-' '_')
    rel=logs/$1/$safe.log
    while [ -e "$out_dir/$rel" ]; do
        n=$((n + 1))
        rel=logs/$1/$safe.$n.log
    done
    mkdir -p "$out_dir/logs/$1"
    printf '%s' "$rel"
}

# run_test <lane> <name> <kind: gtest|pytest> <cwd> <command...>
# Runs one test as one process, classifies it and records it.
run_test() {
    local lane=$1 name=$2 kind=$3 cwd=$4
    shift 4
    local rel cache t0 t1 rc outcome ms
    rel=$(log_path "$lane" "$name")
    cache=$(mktemp -d "$scratch/cache.XXXXXX")
    mkdir -p "$cache/hipdnn" "$cache/miopen" "$cache/miopen-user" "$cache/xdg"
    t0=$(date +%s%N)
    (
        cd "$cwd" || exit 125
        exec env HIPDNN_CACHE_DIR="$cache/hipdnn" MIOPEN_CUSTOM_CACHE_DIR="$cache/miopen" \
            MIOPEN_USER_DB_PATH="$cache/miopen-user" XDG_CACHE_HOME="$cache/xdg" \
            "${env_args[@]}" timeout --kill-after=5 "$timeout_s" "$@"
    ) >"$out_dir/$rel" 2>&1
    rc=$?
    t1=$(date +%s%N)
    rm -rf "$cache"
    ms=$(((t1 - t0) / 1000000))

    local log=$out_dir/$rel
    if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
        outcome=ERROR
        echo "timeout after ${timeout_s}s" >>"$log"
    elif [ $rc -ne 0 ] && grep -qE 'no ROCm-capable device|no HIP device visible|No HIP GPUs are available|failed to open /dev/kfd|HIP driver version is insufficient|hipGetDeviceCount failed:|hipMalloc.*hipError(NoDevice|InsufficientDriver|InitializationError|NotInitialized)|HIP device access error' "$log"; then
        outcome=ERROR
    elif [ "$kind" = gtest ]; then
        if [ $rc -ne 0 ]; then
            outcome=FAIL
        elif grep -q '^\[  SKIPPED \]' "$log" && grep -q '^\[  PASSED  \] 0 tests' "$log"; then
            outcome=SKIP
        else
            outcome=PASS
        fi
    else
        if [ $rc -eq 0 ]; then
            if grep -Eq '[0-9]+ skipped' "$log" && ! grep -Eq '[0-9]+ passed' "$log"; then
                outcome=SKIP
            else
                outcome=PASS
            fi
        elif [ $rc -eq 2 ] || [ $rc -eq 3 ] || [ $rc -eq 4 ] || [ $rc -eq 5 ]; then
            outcome=ERROR
        elif ! grep -Eq '[0-9]+ failed' "$log" && grep -Eq '[0-9]+ errors?' "$log"; then
            outcome=ERROR # a fixture setup or teardown error, not a failed assertion
        else
            outcome=FAIL
        fi
    fi
    record "$lane" "$name" "$outcome" "$(printf '%d.%03d' $((ms / 1000)) $((ms % 1000)))" "$rel"
}

# record_error <lane> <name> <log-text-file>: a lane step that failed before any test ran.
record_error() {
    local rel
    rel=$(log_path "$1" "$2")
    cp "$3" "$out_dir/$rel"
    record "$1" "$2" ERROR 0.000 "$rel"
}

# Ask the filters about lanes that are not in the build directory.
for lane in "${filter_lanes[@]}"; do
    [ -d "$build_dir/$lane" ] || echo "run-tests.sh: --filter names lane '$lane', absent from $build_dir" >&2
done

for lane_path in "$build_dir"/*/; do
    [ -d "$lane_path" ] || continue
    lane_path=${lane_path%/}
    lane=$(basename "$lane_path")

    for bin in "$lane_path"/bin/*; do
        [ -f "$bin" ] && [ -x "$bin" ] || continue
        exe=$(basename "$bin")
        listing=$scratch/listing.txt
        if ! "$bin" --gtest_list_tests >"$listing" 2>&1; then
            case $exe in draft_*) lname=${exe#draft_} ;; *) lname=$exe ;; esac
            record_error "$lane" "$lname.listing" "$listing"
            continue
        fi
        while IFS= read -r name; do
            selected "$lane" "$name" || continue
            run_test "$lane" "$name" gtest "$lane_path" "$bin" --gtest_color=no --gtest_filter="$name"
        done < <(awk '
            /^[^ ]/ { suite = $1; next }
            /^  [^ ]/ { print suite $1 }
        ' "$listing")
    done

    for py in "$lane_path"/test_*.py; do
        [ -f "$py" ] || continue
        listing=$scratch/listing.txt
        if ! (cd "$lane_path" && "$python" -m pytest --collect-only -q -p no:cacheprovider "$py") >"$listing" 2>&1; then
            record_error "$lane" "$(basename "$py" .py).collect" "$listing"
            continue
        fi
        while IFS= read -r node; do
            name=${node#*::}
            selected "$lane" "$name" || continue
            run_test "$lane" "$name" pytest "$lane_path" "$python" -m pytest -q -p no:cacheprovider "$py::$name"
        done < <(grep '::' "$listing")
    done
done

[ $recorded -gt 0 ] || die "no test selected in $build_dir"
echo "run-tests.sh: recorded $recorded test(s) in $outcomes"
