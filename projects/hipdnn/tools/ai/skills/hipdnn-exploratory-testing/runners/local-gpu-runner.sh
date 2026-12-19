#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Local single-GPU (or host) runner implementing the xt_runner.py runner interface.
#
# Usage:
#   local-gpu-runner.sh --name <id> --state-dir <dir> [--device <N>] [--arch <gfx|host>]
#       [--install <prefix>] [--prepare-cmd <exe>] [--harness-common <dir>]
#       [--walltime <HH:MM:SS>] [--variants <csv>] <command> [args...]

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)

die() {
    echo "local-gpu-runner.sh: $*" >&2
    exit "${2:-1}"
}

usage() {
    die "usage: local-gpu-runner.sh --name <id> --state-dir <dir> [--device <N>] [--arch <gfx|host>] [--install <prefix>] [--prepare-cmd <exe>] [--harness-common <dir>] [--walltime <HH:MM:SS>] [--variants <csv>] <command> [args...]" 2
}

canonicalize_nonexistent_path() {
    local raw=$1
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "$raw" 2>/dev/null && return 0
    fi
    python3 -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "$raw"
}

detect_arch() {
    local dev=$1
    local rocminfo_bin=""
    if command -v rocminfo >/dev/null 2>&1; then
        rocminfo_bin=$(command -v rocminfo)
    elif [[ -x "${ROCM_PATH:-/opt/rocm}/bin/rocminfo" ]]; then
        rocminfo_bin="${ROCM_PATH:-/opt/rocm}/bin/rocminfo"
    fi
    [[ -n "$rocminfo_bin" ]] || die "rocminfo not found in PATH or \${ROCM_PATH:-/opt/rocm}/bin; pass --arch explicitly"

    local rocminfo_out detected
    if ! rocminfo_out=$(env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES="$dev" "$rocminfo_bin" 2>&1); then
        die "rocminfo failed for device $dev: $rocminfo_out"
    fi

    detected=$(printf '%s\n' "$rocminfo_out" | awk '
        /^Agent [0-9]+/ { agent_name="" }
        /^  Name:[[:space:]]+/ {
            sub(/^  Name:[[:space:]]+/, "")
            sub(/[[:space:]]+$/, "")
            agent_name=$0
        }
        /^  Device Type:[[:space:]]+GPU/ {
            if (agent_name != "") {
                sub(/:.*/, "", agent_name)
                sub(/[[:space:]]+$/, "", agent_name)
                print agent_name
                exit
            }
        }
    ')

    if [[ ! "$detected" =~ ^gfx[0-9a-z]+$ ]]; then
        die "no GPU detected by rocminfo for device $dev (got '${detected:-<none>}'); pass --arch explicitly if host-only"
    fi
    printf '%s\n' "$detected"
}

name=""
state_dir=""
device="0"
arch=""
install_prefix=""
prepare_cmd=""
harness_common=""
walltime="02:00:00"
variants="default"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            [[ $# -ge 2 ]] || usage
            name=$2
            shift 2
            ;;
        --state-dir)
            [[ $# -ge 2 ]] || usage
            state_dir=$2
            shift 2
            ;;
        --device)
            [[ $# -ge 2 ]] || usage
            device=$2
            shift 2
            ;;
        --arch)
            [[ $# -ge 2 ]] || usage
            arch=$2
            shift 2
            ;;
        --install)
            [[ $# -ge 2 ]] || usage
            install_prefix=$2
            shift 2
            ;;
        --prepare-cmd)
            [[ $# -ge 2 ]] || usage
            prepare_cmd=$2
            shift 2
            ;;
        --harness-common)
            [[ $# -ge 2 ]] || usage
            harness_common=$2
            shift 2
            ;;
        --walltime)
            [[ $# -ge 2 ]] || usage
            walltime=$2
            shift 2
            ;;
        --variants)
            [[ $# -ge 2 ]] || usage
            variants=$2
            shift 2
            ;;
        --)
            shift
            break
            ;;
        --*)
            die "unknown option: $1" 2
            ;;
        *)
            break
            ;;
    esac
done

[[ -n "$name" && -n "$state_dir" ]] || usage
[[ "$name" =~ ^[A-Za-z0-9._-]+$ && "$name" != "." && "$name" != ".." ]] || die "invalid --name '$name'" 2
[[ "$device" =~ ^[0-9]+$ ]] || die "invalid --device '$device'" 2
[[ $# -ge 1 ]] || usage

state_dir=$(canonicalize_nonexistent_path "$state_dir")

cmd=$1
shift

cmd_describe() {
    [[ $# -eq 0 ]] || die "describe takes no positional arguments" 2
    local resolved_arch="$arch"
    if [[ -z "$resolved_arch" ]]; then
        resolved_arch=$(detect_arch "$device")
    fi
    local resources_desc
    if [[ "$resolved_arch" == "host" ]]; then
        resources_desc="host CPU only (no GPU)"
    else
        resources_desc="1 local GPU (device $device), exclusive"
    fi
    printf 'arch: %s\n' "$resolved_arch"
    printf 'variants: %s\n' "$variants"
    printf 'approval: none\n'
    printf 'limits: jobs-at-once=1 walltime=%s\n' "$walltime"
    printf 'latency: async\n'
    printf 'gpu-sharing: exclusive\n'
    printf 'resources: %s\n' "$resources_desc"
}

cmd_prepare() {
    [[ $# -eq 2 ]] || die "usage: prepare <head> <variant>" 2
    local head=$1 variant=$2
    [[ -n "$head" && -n "$variant" ]] || die "prepare requires non-empty <head> and <variant>" 2

    local -a allowed=()
    local found=0 v
    IFS=',' read -r -a allowed <<< "$variants"
    for v in "${allowed[@]}"; do
        if [[ "$v" == "$variant" ]]; then
            found=1
            break
        fi
    done
    [[ $found -eq 1 ]] || die "variant '$variant' is not in --variants '$variants'"

    local head12=${head:0:12}
    local install_id="${head12}-${variant}"
    [[ "$install_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid install-id '$install_id'" 2

    local install_root="$state_dir/$name/installs"
    mkdir -p "$install_root"

    local resolved_prefix=""
    if [[ -n "$prepare_cmd" ]]; then
        local id_dir="$install_root/$install_id"
        if [[ ! -f "$id_dir/ready" ]]; then
            mkdir -p "$id_dir"
            local tmp_dir tmp_prefix
            tmp_dir=$(mktemp -d "$install_root/.tmp-${install_id}.XXXXXX")
            trap 'rm -rf "$tmp_dir"' EXIT
            trap 'rm -rf "$tmp_dir"; exit 130' INT
            trap 'rm -rf "$tmp_dir"; exit 143' TERM
            tmp_prefix="$tmp_dir/prefix"
            mkdir -p "$tmp_prefix"
            if ! "$prepare_cmd" "$head" "$variant" "$tmp_prefix" >&2; then
                rm -rf "$tmp_dir"
                trap - EXIT INT TERM
                die "prepare-cmd '$prepare_cmd' failed for $head $variant"
            fi
            rm -rf "$id_dir/prefix"
            mv "$tmp_prefix" "$id_dir/prefix"
            rm -rf "$tmp_dir"
            trap - EXIT INT TERM
            touch "$id_dir/ready"
        fi
        resolved_prefix=$(cd "$id_dir/prefix" && pwd -P)
    else
        [[ -n "$install_prefix" ]] || die "prepare requires --install <prefix> or --prepare-cmd <exe>" 2
        [[ -d "$install_prefix" ]] || die "install prefix not found: $install_prefix"
        resolved_prefix=$(cd "$install_prefix" && pwd -P)
        [[ -f "$resolved_prefix/lib/cmake/hipdnn_frontend/hipdnn_frontendConfig.cmake" ]] \
            || die "invalid install prefix '$resolved_prefix': missing lib/cmake/hipdnn_frontend/hipdnn_frontendConfig.cmake"
        [[ -f "$resolved_prefix/lib/cmake/hipdnn_test_sdk/hipdnn_test_sdkConfig.cmake" ]] \
            || die "invalid install prefix '$resolved_prefix': missing lib/cmake/hipdnn_test_sdk/hipdnn_test_sdkConfig.cmake"
        [[ -d "$resolved_prefix/lib/hipdnn_plugins/engines" ]] \
            || die "invalid install prefix '$resolved_prefix': missing lib/hipdnn_plugins/engines/"
        if [[ ! -d "$resolved_prefix/python/hipdnn_frontend" ]]; then
            echo "local-gpu-runner.sh: warning: $resolved_prefix/python/hipdnn_frontend missing; Python tests may fail" >&2
        fi
    fi

    local tmp_env
    tmp_env=$(mktemp "$install_root/.env.XXXXXX")
    {
        printf 'PREFIX=%q\n' "$resolved_prefix"
        printf 'HEAD=%q\n' "$head"
        printf 'VARIANT=%q\n' "$variant"
    } > "$tmp_env"
    mv "$tmp_env" "$install_root/$install_id.env"

    printf '%s\n' "$install_id"
}

run_worker() {
    local job_dir=$1
    set +e

    # shellcheck disable=SC1091
    source "$job_dir/job.env"

    local fd_path fd_num
    if [[ -d "/proc/$BASHPID/fd" ]]; then
        for fd_path in "/proc/$BASHPID/fd"/*; do
            fd_num=${fd_path##*/}
            if [[ "$fd_num" =~ ^[0-9]+$ ]] && (( fd_num > 2 )); then
                eval "exec ${fd_num}>&-" 2>/dev/null || true
            fi
        done
    fi

    local locks_dir="$state_dir/locks"
    mkdir -p "$locks_dir"
    local lock_file
    if [[ "$ARCH" == "host" ]]; then
        lock_file="$locks_dir/host.lock"
    else
        lock_file="$locks_dir/device-${device}.lock"
    fi
    exec 9>"$lock_file"
    flock 9

    printf 'running\n' > "$job_dir/state.tmp" && mv "$job_dir/state.tmp" "$job_dir/state"

    if [[ "$ARCH" != "host" ]]; then
        export ROCR_VISIBLE_DEVICES="$device"
        unset HIP_VISIBLE_DEVICES
    else
        export ROCR_VISIBLE_DEVICES=""
        export HIP_VISIBLE_DEVICES="-1"
    fi

    local staged_out="$job_dir/staged-out"
    local build_dir="$job_dir/build"
    mkdir -p "$staged_out" "$build_dir"

    local build_failed=0
    local -a built_lanes=()
    local lane_id t0 t1 ms sec

    for lane_id in "${LANE_IDS[@]}"; do
        t0=$(date +%s%N)
        "$COMMON_DIR/build-lane.sh" "$job_dir/lanes/$lane_id" "$PREFIX" "$build_dir" \
            >"$job_dir/build-${lane_id}.log" 2>&1 9>&-
        local b_rc=$?
        t1=$(date +%s%N)
        ms=$(( (t1 - t0) / 1000000 ))
        sec=$(printf '%d.%03d' $((ms / 1000)) $((ms % 1000)))
        if [[ $b_rc -eq 0 ]]; then
            built_lanes+=("$lane_id")
        else
            build_failed=1
            mkdir -p "$staged_out/logs/$lane_id"
            if [[ -f "$build_dir/$lane_id/build.log" ]]; then
                cp "$build_dir/$lane_id/build.log" "$staged_out/logs/$lane_id/build.log"
            else
                cp "$job_dir/build-${lane_id}.log" "$staged_out/logs/$lane_id/build.log"
            fi
            printf '%s/build\t%s\t%s\t%s\tERROR\t%s\tlogs/%s/build.log\n' \
                "$lane_id" "$HEAD" "$ARCH" "$VARIANT" "$sec" "$lane_id" >>"$staged_out/outcomes.tsv"
            rm -rf "$build_dir/$lane_id"
        fi
    done

    local run_rc=0
    if ((${#built_lanes[@]} > 0)); then
        local before_rows=0 after_rows=0
        if [[ -f "$staged_out/outcomes.tsv" ]]; then
            before_rows=$(wc -l < "$staged_out/outcomes.tsv")
        fi
        local -a run_args=("$build_dir" "$staged_out" --install "$PREFIX" --arch "$ARCH" --variant "$VARIANT" --head "$HEAD")
        local f a
        if ((${#FILTERS[@]})); then
            for f in "${FILTERS[@]}"; do
                run_args+=(--filter "$f")
            done
        fi
        if ((${#FORWARD_ARGS[@]})); then
            for a in "${FORWARD_ARGS[@]}"; do
                run_args+=("$a")
            done
        fi

        t0=$(date +%s%N)
        "$COMMON_DIR/run-tests.sh" "${run_args[@]}" >"$job_dir/run-tests.log" 2>&1 9>&-
        run_rc=$?
        t1=$(date +%s%N)
        ms=$(( (t1 - t0) / 1000000 ))
        sec=$(printf '%d.%03d' $((ms / 1000)) $((ms % 1000)))

        if [[ -f "$staged_out/outcomes.tsv" ]]; then
            after_rows=$(wc -l < "$staged_out/outcomes.tsv")
        fi
        if [[ $run_rc -ne 0 && $after_rows -eq $before_rows ]]; then
            local first_lane=${built_lanes[0]}
            mkdir -p "$staged_out/logs/$first_lane"
            cp "$job_dir/run-tests.log" "$staged_out/logs/$first_lane/run-tests.log"
            printf '%s/run-tests\t%s\t%s\t%s\tERROR\t%s\tlogs/%s/run-tests.log\n' \
                "$first_lane" "$HEAD" "$ARCH" "$VARIANT" "$sec" "$first_lane" >>"$staged_out/outcomes.tsv"
        fi
    fi

    local final_state="failed"
    if [[ $build_failed -eq 0 && $run_rc -eq 0 ]]; then
        final_state="done"
    fi
    printf '%s\n' "$final_state" >"$job_dir/state.tmp" && mv "$job_dir/state.tmp" "$job_dir/state"
    exec 9>&-
    return 0
}

cmd_submit() {
    [[ $# -ge 3 ]] || die "usage: submit <install-id> <out-dir> <lane-dir>[:<filter>]... [--env K=V]... [--timeout S]" 2
    local install_id=$1 raw_out_dir=$2
    shift 2

    [[ "$install_id" =~ ^[A-Za-z0-9._-]+$ && "$install_id" != "." && "$install_id" != ".." ]] \
        || die "invalid install-id '$install_id'" 2
    [[ -n "$raw_out_dir" ]] || die "out-dir must not be empty" 2

    local env_file="$state_dir/$name/installs/$install_id.env"
    [[ -f "$env_file" ]] || die "unknown install-id '$install_id'; run prepare first"

    local PREFIX="" HEAD="" VARIANT=""
    # shellcheck disable=SC1090
    source "$env_file"
    [[ -n "$PREFIX" && -n "$HEAD" && -n "$VARIANT" ]] || die "corrupt install env: $env_file"

    local out_dir
    out_dir=$(canonicalize_nonexistent_path "$raw_out_dir")
    if [[ -e "$out_dir/outcomes.tsv" || -e "$out_dir/lanes" ]]; then
        die "out-dir '$out_dir' already contains outcomes.tsv or lanes/"
    fi

    local -a lane_ids=() lane_paths=() filters=() forward_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --env|--timeout)
                break
                ;;
            --*)
                die "unknown submit option: $1" 2
                ;;
            *)
                local arg=$1
                shift
                local lane_raw=${arg%%:*}
                local filter=""
                if [[ "$arg" == *:* ]]; then
                    filter=${arg#*:}
                fi
                [[ -d "$lane_raw" ]] || die "lane directory not found: $lane_raw"
                local lane_abs lane_id
                lane_abs=$(cd "$lane_raw" && pwd -P)
                if [[ "$out_dir" == "/" || "$out_dir" == "$lane_abs" || "$out_dir" == "$lane_abs"/* || "$lane_abs" == "$out_dir"/* ]]; then
                    die "out-dir '$out_dir' must not overlap lane-dir '$lane_abs'"
                fi
                lane_id=$(basename "$lane_abs")

                local i seen=0
                for ((i = 0; i < ${#lane_ids[@]}; i++)); do
                    if [[ "${lane_ids[$i]}" == "$lane_id" ]]; then
                        if [[ "${lane_paths[$i]}" != "$lane_abs" ]]; then
                            die "duplicate lane basename '$lane_id' for distinct paths '${lane_paths[$i]}' and '$lane_abs'"
                        fi
                        seen=1
                        break
                    fi
                done
                if [[ $seen -eq 0 ]]; then
                    lane_ids+=("$lane_id")
                    lane_paths+=("$lane_abs")
                fi
                if [[ -n "$filter" ]]; then
                    filters+=("$lane_id/$filter")
                fi
                ;;
        esac
    done

    [[ ${#lane_ids[@]} -gt 0 ]] || die "submit requires at least one <lane-dir>" 2

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --env)
                [[ $# -ge 2 ]] || die "--env requires K=V" 2
                [[ "$2" == *=* ]] || die "--env requires K=V, got '$2'" 2
                forward_args+=(--env "$2")
                shift 2
                ;;
            --timeout)
                [[ $# -ge 2 ]] || die "--timeout requires seconds" 2
                [[ "$2" =~ ^[0-9]+$ ]] || die "--timeout wants whole seconds, got '$2'" 2
                forward_args+=(--timeout "$2")
                shift 2
                ;;
            *)
                die "unexpected argument after options: $1" 2
                ;;
        esac
    done

    local resolved_common=""
    if [[ -n "$harness_common" ]]; then
        [[ -d "$harness_common" ]] || die "--harness-common directory not found: $harness_common"
        resolved_common=$(cd "$harness_common" && pwd -P)
    elif [[ -d "$(dirname "${lane_paths[0]}")/../harness-common" ]]; then
        resolved_common=$(cd "$(dirname "${lane_paths[0]}")/../harness-common" && pwd -P)
    elif [[ -d "$SCRIPT_DIR/../harness/common" ]]; then
        resolved_common=$(cd "$SCRIPT_DIR/../harness/common" && pwd -P)
    else
        die "cannot locate harness-common directory"
    fi

    local resolved_arch="$arch"
    if [[ -z "$resolved_arch" ]]; then
        resolved_arch=$(detect_arch "$device")
    fi

    local jobs_root="$state_dir/$name/jobs"
    mkdir -p "$jobs_root"
    local xt_run_id="${XT_RUN_ID:-run}"
    [[ "$xt_run_id" =~ ^[A-Za-z0-9._-]+$ && "$xt_run_id" != "." && "$xt_run_id" != ".." ]] \
        || die "invalid XT_RUN_ID '$xt_run_id'" 2
    local ts seq=0 job_id job_dir
    ts=$(date -u +%Y%m%dT%H%M%SZ)
    while true; do
        job_id="${xt_run_id}.${name}.${ts}.$$.${seq}"
        job_dir="$jobs_root/$job_id"
        if mkdir "$job_dir" 2>/dev/null; then
            break
        fi
        [[ -e "$job_dir" ]] || die "cannot create job directory '$job_dir'"
        seq=$((seq + 1))
        (( seq < 10000 )) || die "exhausted job-id attempts in '$jobs_root'"
    done

    mkdir -p "$job_dir/lanes"
    local i
    for ((i = 0; i < ${#lane_ids[@]}; i++)); do
        cp -a "${lane_paths[$i]}" "$job_dir/lanes/${lane_ids[$i]}"
    done

    printf '%s\n' "$out_dir" > "$job_dir/out_dir"
    printf '%s\n' "$xt_run_id" > "$job_dir/xt_run_id"
    printf 'queued\n' > "$job_dir/state"

    {
        printf 'PREFIX=%q\n' "$PREFIX"
        printf 'HEAD=%q\n' "$HEAD"
        printf 'VARIANT=%q\n' "$VARIANT"
        printf 'ARCH=%q\n' "$resolved_arch"
        printf 'COMMON_DIR=%q\n' "$resolved_common"
        printf 'LANE_IDS=('
        for i in "${lane_ids[@]}"; do printf ' %q' "$i"; done
        printf ' )\n'
        printf 'FILTERS=('
        if ((${#filters[@]})); then
            for i in "${filters[@]}"; do printf ' %q' "$i"; done
        fi
        printf ' )\n'
        printf 'FORWARD_ARGS=('
        if ((${#forward_args[@]})); then
            for i in "${forward_args[@]}"; do printf ' %q' "$i"; done
        fi
        printf ' )\n'
    } > "$job_dir/job.env"

    run_worker "$job_dir" </dev/null >"$job_dir/worker.log" 2>&1 &
    printf '%s\n' "$job_id"
}

cmd_status() {
    [[ $# -eq 1 ]] || die "usage: status <job-id>" 2
    local job_id=$1
    [[ "$job_id" =~ ^[A-Za-z0-9._-]+$ && "$job_id" != "." && "$job_id" != ".." ]] \
        || die "invalid job-id '$job_id'" 2
    local state_file="$state_dir/$name/jobs/$job_id/state"
    [[ -f "$state_file" ]] || die "unknown job '$job_id'"
    cat "$state_file"
}

cmd_fetch() {
    [[ $# -eq 1 ]] || die "usage: fetch <job-id>" 2
    local job_id=$1
    [[ "$job_id" =~ ^[A-Za-z0-9._-]+$ && "$job_id" != "." && "$job_id" != ".." ]] \
        || die "invalid job-id '$job_id'" 2
    local job_dir="$state_dir/$name/jobs/$job_id"
    local state_file="$job_dir/state"
    [[ -f "$state_file" ]] || die "unknown job '$job_id'"

    local state
    state=$(cat "$state_file")
    if [[ "$state" != "done" && "$state" != "failed" ]]; then
        die "job '$job_id' is not finished (state: $state)"
    fi
    [[ -f "$job_dir/staged-out/outcomes.tsv" ]] \
        || die "job '$job_id' produced no staged outcomes.tsv"

    local out_dir
    out_dir=$(cat "$job_dir/out_dir")
    mkdir -p "$out_dir"
    cp "$job_dir/staged-out/outcomes.tsv" "$out_dir/outcomes.tsv"
    if [[ -d "$job_dir/staged-out/logs" ]]; then
        mkdir -p "$out_dir/logs"
        cp -a "$job_dir/staged-out/logs/." "$out_dir/logs/"
    fi
}

cmd_list() {
    [[ $# -eq 0 ]] || die "list takes no positional arguments" 2
    local jobs_root="$state_dir/$name/jobs"
    [[ -d "$jobs_root" ]] || return 0
    local want_run_id="${XT_RUN_ID:-}"
    local d job_id job_run_id
    local -a matches=()
    shopt -s nullglob
    for d in "$jobs_root"/*/; do
        [[ -d "$d" ]] || continue
        d=${d%/}
        job_id=$(basename "$d")
        if [[ -n "$want_run_id" ]]; then
            [[ -f "$d/xt_run_id" ]] || continue
            job_run_id=$(cat "$d/xt_run_id")
            [[ "$job_run_id" == "$want_run_id" ]] || continue
        fi
        matches+=("$job_id")
    done
    shopt -u nullglob
    if ((${#matches[@]})); then
        printf '%s\n' "${matches[@]}" | LC_ALL=C sort
    fi
}

case "$cmd" in
    describe) cmd_describe "$@" ;;
    prepare)  cmd_prepare "$@" ;;
    submit)   cmd_submit "$@" ;;
    status)   cmd_status "$@" ;;
    fetch)    cmd_fetch "$@" ;;
    list)     cmd_list "$@" ;;
    *)        die "unknown command: $cmd" 2 ;;
esac
