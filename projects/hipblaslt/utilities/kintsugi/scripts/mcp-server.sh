#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Usage: mcp-server.sh [--trace FILE] [--hide-device PATH]... [SERVER OPTIONS]
#
# Start the Kintsugi MCP server on stdin and stdout so that it reads no existing logic
# (--no-existing-logic), in the CPU-only environment of test-env.sh (this checkout on
# PYTHONPATH, no GPU shown to the runtimes). The server keeps the caller's working
# directory. SERVER OPTIONS go to `python3 -m kintsugi.mcp --no-existing-logic` unchanged,
# such as --work-dir DIR, --required-settings JSON and --coverage-cache DIR (see its --help).
#
#   --trace FILE        run the server under strace and write to FILE the trace that
#                       `python3 -m kintsugi.advisor.zeroshot.attest` reviews
#   --hide-device PATH  cover a GPU device node, or a directory of them, for the server
#                       and its workers, in a user and mount namespace (needs unshare
#                       from util-linux); repeatable; a PATH that does not exist is
#                       skipped
#
#   KINTSUGI_ROCISA      directory that holds a built rocisa package, when rocisa is not
#                        installed
#   KINTSUGI_SCORER      the origami-score executable (by default the one on PATH)
#   KINTSUGI_DENY_PATHS  more directories (:-separated) the build must never read, such
#                        as earlier output trees, installed libraries and evaluation data
#   OMP_NUM_THREADS      threads per process (default 1, because a build runs many processes)

set -u

usage() { sed -n '/^# Usage:/,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }

trace=
hidden=()
while [ $# -gt 0 ]; do
    case "$1" in
        --trace | --hide-device)
            [ $# -ge 2 ] || { echo "mcp-server.sh: $1 needs a value" >&2; exit 2; }
            option=$1 value=$2
            shift 2
            ;;
        --trace=* | --hide-device=*) option=${1%%=*} value=${1#*=}; shift ;;
        -h | --help) usage; exit 0 ;;
        --) shift; break ;;
        *) break ;;
    esac
    [ -n "$value" ] || { echo "mcp-server.sh: $option needs a value" >&2; exit 2; }
    # strace runs a -o value that starts with | or ! as a command, and mount reads one that
    # starts with - as an option. A value that starts with / or ./ is only ever a path.
    case "$value" in
        /*) ;;
        *) value=./$value ;;
    esac
    if [ "$option" = --trace ]; then trace=$value; else hidden+=("$value"); fi
done

source "$(dirname "${BASH_SOURCE[0]}")/test-env.sh" || exit 2
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

command=(python3)
# -P (Python 3.11) keeps a file in the working directory from shadowing a module.
python3 -P -c '' 2>/dev/null && command+=(-P)
command+=(-m kintsugi.mcp --no-existing-logic "$@")

if [ -n "$trace" ]; then
    # attest ties each worker to the server by the process events and resolves paths by
    # the descriptor paths of -y. Keep both, and do not quiet the trace.
    command=(strace -f -y -e trace=%file,%process,chdir,fchdir -o "$trace" "${command[@]}")
fi

if [ ${#hidden[@]} -gt 0 ]; then
    # shellcheck disable=SC2016
    cover='
count=$1
shift
while [ "$count" -gt 0 ]; do
    if [ -d "$1" ]; then
        mount -t tmpfs -o ro tmpfs "$1" || exit 2
    elif [ -e "$1" ]; then
        mount --bind /dev/null "$1" || exit 2
    fi
    shift
    count=$((count - 1))
done
exec "$@"'
    command=(unshare -rm bash -c "$cover" mcp-server.sh "${#hidden[@]}" "${hidden[@]}" "${command[@]}")
fi

exec "${command[@]}"
