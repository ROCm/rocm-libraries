#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Usage: run-tests.sh [tensilelite] [utility] [--fast|--slow|--timing] [--coverage] [-- PYTEST ARGS]
#
# With no selection, run each suite in three disjoint groups. A focused pytest invocation
# after -- runs once, as given. Keep time and memory budgets out of xdist and coverage.
# KINTSUGI_TEST_TIMEOUT bounds the total time per suite, across all selected groups.
# KINTSUGI_TEST_WORKERS=1 runs serially.

set -u
source "$(dirname "${BASH_SOURCE[0]}")/test-env.sh" || exit 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

suites=()
mode=full
trace=0
while (( $# )); do
    case "$1" in
        tensilelite | utility)
            if [[ " ${suites[*]} " == *" $1 "* ]]; then echo "duplicate suite: $1" >&2; exit 2; fi
            suites+=("$1") ;;
        --fast | --slow | --timing)
            if [[ $mode != full ]]; then echo "choose one workload" >&2; exit 2; fi
            mode=${1#--} ;;
        --coverage) trace=1 ;;
        --) shift; break ;;
        *) echo "unknown suite or option: $1 (pass pytest arguments after --)" >&2; exit 2 ;;
    esac
    shift
done
(( ${#suites[@]} )) || suites=(tensilelite utility)
if [[ $mode == full && $trace == 0 ]] && (( $# )); then mode=custom; fi
if (( trace )) && [[ $mode == timing ]]; then
    echo "timing and resource checks run without coverage" >&2
    exit 2
fi

# Intersect -m with the workload. Pytest otherwise honors only the last -m.
args=()
markers=''
while (( $# )); do
    case "$1" in
        -m)
            if (( $# < 2 )); then echo "-m needs an expression" >&2; exit 2; fi
            shift; markers=$1 ;;
        -m?*) markers=${1#-m} ;;
        *) args+=("$1") ;;
    esac
    shift
done

workers=${KINTSUGI_TEST_WORKERS:-}
if [[ -z $workers ]]; then
    workers=1
    if python3 -c 'import xdist' 2>/dev/null; then
        # nproc honors the thread limits set for libraries in each worker.
        cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
        if [[ ${SLURM_CPUS_PER_TASK:-} =~ ^[1-9][0-9]*$ ]] && (( SLURM_CPUS_PER_TASK < cpus )); then
            cpus=$SLURM_CPUS_PER_TASK
        fi
        workers=$(( cpus > 16 ? 8 : cpus > 1 ? cpus / 2 : 1 ))
    fi
fi
# The real library builds alone can take over 40 minutes on eight workers.
limit=$((trace ? 21600 : 7200))
if [[ $mode == custom || $mode == timing ]]; then limit=1800; fi
limit=${KINTSUGI_TEST_TIMEOUT:-$limit}
if [[ ! $workers =~ ^[1-9][0-9]*$ || ! $limit =~ ^[1-9][0-9]*$ ]]; then
    echo "KINTSUGI_TEST_WORKERS and KINTSUGI_TEST_TIMEOUT must be positive integers" >&2
    exit 2
fi
scratch=$(mktemp -d) || exit 2
trap 'rm -rf -- "$scratch"' EXIT
log=$scratch/pytest.log
utility=$kintsugi_hipblaslt/utilities/kintsugi
generator=$kintsugi_hipblaslt/tensilelite/tensilelite/Kintsugi
if (( trace )); then
    export COVERAGE_FILE=$scratch/.coverage
    export KINTSUGI_TEST_NO_SKIP=${KINTSUGI_TEST_NO_SKIP:-1}
    case "${KINTSUGI_COVERAGE_JSON:-}" in
        "" | /*) ;;
        *) export KINTSUGI_COVERAGE_JSON="$PWD/$KINTSUGI_COVERAGE_JSON" ;;
    esac
    case "${KINTSUGI_COVERAGE_XML:-}" in
        "" | /*) ;;
        *) export KINTSUGI_COVERAGE_XML="$PWD/$KINTSUGI_COVERAGE_XML" ;;
    esac
fi
# Cleared when a group leaves coverage data that a report cannot use.
measured=1

run_group() {
    local part=$1 selection=$markers remaining=$((deadline - SECONDS)) result summary cost
    local options=(-q -rfEs --strict-markers --color=no -p no:cacheprovider)
    case "$part" in
        collect) options+=(--collect-only) ;;
        timing) selection="(timing or resource)${markers:+ and ($markers)}" ;;
        fast | slow)
            cost=slow
            if [[ $part == fast ]]; then cost="not slow"; fi
            selection="not (timing or resource) and $cost${markers:+ and ($markers)}"
            if (( workers > 1 )); then
                options+=(-n "$workers")
                # Traced fast tests share a costly module fixture. Slow builds can run independently.
                if [[ $suite == utility && ( $trace == 0 || $part == slow ) ]]; then
                    options+=(--dist=load --maxschedchunk=1)
                else
                    options+=(--dist=loadfile)
                fi
            fi
            if (( trace )); then
                options+=(--cov="$utility" --cov="$generator" --cov-branch --cov-append
                          --cov-config="$utility/pyproject.toml" --cov-report=)
            fi ;;
    esac
    if [[ -n $selection ]]; then options+=(-m "$selection"); fi
    if (( remaining <= 0 )); then echo "$suite: timed out"; measured=0; return 1; fi
    (cd "$kintsugi_hipblaslt/$directory" &&
        timeout --kill-after=30 "$remaining" python3 -m pytest "${options[@]}" "$tests" "${args[@]}") >"$log" 2>&1
    result=$?
    if (( result )); then
        cat "$log"
        if (( result == 124 || result == 137 )); then echo "$suite: timed out"; fi
        echo "$suite ($part): pytest exited with $result"
        # Failed tests (exit 1) still ran to the end. Any other exit can leave the data short.
        if (( result != 1 )); then measured=0; fi
    fi
    # pytest-cov can discard an unreadable worker database and still exit successfully.
    if (( trace )) && grep -E "CoverageWarning: (Data file |Couldn't use data file )" "$log" >&2; then
        echo "$suite ($part): incomplete coverage data" >&2
        measured=0
        return 1
    fi
    if (( result )); then return 1; fi
    if [[ $part == collect ]]; then return 0; fi
    summary=$(grep -E '^(=+ )?([0-9]+ (passed|failed|skipped|deselected|errors?)|no tests ran)' "$log" | tail -1)
    echo "$suite ($part): ${summary:-no pytest summary}"
    sed -nE 's/^SKIPPED \[([0-9]+)\] [^ ]+: (.*)$/\1 \2/p' "$log" |
        sed -E 's/(requires the shipped logic file) .*/\1/' |
        awk '{ n = $1; $1 = ""; count[$0] += n } END { for (r in count) print "  skipped " count[r] ":" r }' |
        sort
}

status=0
for suite in "${suites[@]}"; do
    case "$suite" in
        tensilelite) directory=tensilelite tests=tensilelite/Kintsugi/tests ;;
        utility) directory=utilities tests=kintsugi/tests ;;
    esac
    deadline=$((SECONDS + limit))
    if [[ $mode == full ]]; then
        # A required marker must survive the entire selection, not every partition.
        if [[ -n ${KINTSUGI_TEST_REQUIRE:-} ]]; then run_group collect || status=1; fi
        for part in timing slow fast; do
            KINTSUGI_TEST_REQUIRE='' run_group "$part" || status=1
        done
    else
        run_group "$mode" || status=1
    fi
done
# Failed tests fail the run, and the report still shows what the run covered.
if (( trace && measured )); then
    if [[ $mode == full && ${#suites[@]} == 1 ]]; then mode=${suites[0]}; fi
    (cd "$kintsugi_hipblaslt" && python3 "$utility/tests/coverage_report.py" "$mode") || status=1
fi
exit "$status"
