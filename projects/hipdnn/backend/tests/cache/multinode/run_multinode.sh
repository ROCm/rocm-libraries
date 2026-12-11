#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
#
# Unified cache multi-node test (RFC 0026 §16.1, §16.2) on a Slurm allocation: every node runs
# cache processes with their own node-local L1, node 0 also hosts a PostgreSQL server in Docker,
# and a directory on the shared (NFS) file system is the file L2. See README.md.
#
#   run_multinode.sh <build-dir> [sbatch options...]
#
# Copies hipdnn_cache_multinode_test and the ROCm libraries it links to a directory on the
# shared file system (HIPDNN_MULTINODE_DIR, default ~/hipdnn-cache-multinode/<time>), submits
# itself with sbatch --wait, and exits 0 only if every case passed. The sbatch options choose the
# nodes, for example: -p <partition> -N 4 --constraint=<features>.
#
# Environment: TASKS_PER_NODE (default 4), KEYS (200), SOAK_SECONDS (60), NFS_SECONDS (30),
# POSTGRES_IMAGE (postgres:17-alpine), TIME_LIMIT (00:15:00).
#
# SUITE=latency measures store call latency instead of running the checks: get and put on the
# PostgreSQL and NFS stores from 1, N, 2N and 8N processes on N nodes, with deadlines no call
# reaches (LAT_SECONDS per measurement, default 15). It prints one row per measurement.

set -euo pipefail

if [[ "${1:-}" != "--run" ]]; then
    build=${1:?usage: run_multinode.sh <build-dir> [sbatch options...]}
    shift
    driver="$build/bin/hipdnn_cache_multinode_test"
    [[ -x "$driver" ]] || { echo "no $driver; build hipdnn_cache_multinode_test" >&2; exit 2; }
    bundle=${HIPDNN_MULTINODE_DIR:-$HOME/hipdnn-cache-multinode/$(date +%Y%m%d-%H%M%S)}
    mkdir -p "$bundle/lib" "$bundle/hipdnn_plugins/cache"
    cp "$driver" "$0" "$bundle/"
    if [[ -d "$build/lib/hipdnn_plugins/cache" ]]; then
        cp -L "$build/lib/hipdnn_plugins/cache/"*.so "$bundle/hipdnn_plugins/cache/" 2>/dev/null || true
    fi
    # Libraries outside the system directories, which compute nodes may not have.
    ldd "$driver" "$bundle/hipdnn_plugins/cache/"*.so 2>/dev/null \
        | awk '$3 ~ /^\// {print $3}' | grep -vE '^/(usr/)?lib(64)?/' | sort -u \
        | xargs -r -I{} cp -L {} "$bundle/lib/"
    echo "bundle: $bundle"
    cd "$bundle"
    sbatch --wait --job-name=hipdnn-cache-multinode --time="${TIME_LIMIT:-00:15:00}" --exclusive \
        --output="$bundle/job-%j.log" "$@" "$bundle/run_multinode.sh" --run "$bundle" || true
    cat "$bundle"/job-*.log
    grep -qE '^(ALL CASES PASSED|LATENCY DONE)$' "$bundle"/job-*.log
    exit
fi

bundle=$2
tasksPerNode=${TASKS_PER_NODE:-4}
keys=${KEYS:-200}
soakSeconds=${SOAK_SECONDS:-60}
nfsSeconds=${NFS_SECONDS:-30}
image=${POSTGRES_IMAGE:-postgres:17-alpine}
job=$SLURM_JOB_ID
nodes=$SLURM_JOB_NUM_NODES
tasks=$((nodes * tasksPerNode))
server=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
port=$((20000 + job % 20000))
container=hipdnn-cache-multinode-$job
pgUrl="postgresql://hipdnn:hipdnn@$server:$port/hipdnn_cache"
work=$bundle/work-$job
nfs=$work/nfs
mkdir -p "$work" "$nfs/staging"
failures=0

echo "job $job: $nodes nodes x $tasksPerNode tasks, PostgreSQL on $server:$port, NFS L2 under $nfs"
df -hT "$nfs" | tail -1

# One driver process per task. The first argument names the L1 ("phase"), so a later phase can
# start from an empty L1 on the same node.
cat > "$work/task.sh" <<'EOF'
#!/bin/bash
here=$(cd "$(dirname "$0")/.." && pwd)
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase=$1 role=$2
shift 2
exec "$here/hipdnn_cache_multinode_test" "$role" \
    --l1="/tmp/hipdnn-cache-multinode-$SLURM_JOB_ID-$phase-$SLURM_PROCID" --id="$SLURM_PROCID" "$@"
EOF
chmod +x "$work/task.sh"

everyTask() { # <output> <phase> <role> <args...>
    local out=$1
    shift
    srun --overlap -N "$nodes" --ntasks-per-node="$tasksPerNode" "$work/task.sh" "$@" >"$out"
}
oneTask() { # <output> <phase> <role> <args...>
    local out=$1
    shift
    srun --overlap -N 1 -n 1 -w "$server" "$work/task.sh" "$@" >"$out"
}
onServer() {
    srun --overlap -N 1 -n 1 -w "$server" "$@"
}
# Sum of key=value over the RESULT lines of a file.
total() { # <file> <key>
    awk -v key="$2" '/^RESULT/ { for (i = 1; i <= NF; i++) { split($i, kv, "="); if (kv[1] == key) s += kv[2] } }
        END { print s + 0 }' "$1"
}
largest() { # <file> <key>
    awk -v key="$2" '/^RESULT/ { for (i = 1; i <= NF; i++) { split($i, kv, "="); if (kv[1] == key && kv[2] > m) m = kv[2] } }
        END { print m + 0 }' "$1"
}
expect() { # <case> <description> <actual> <==|<|>> <expected>
    local holds
    holds=$(awk -v a="$3" -v op="$4" -v b="$5" \
        'BEGIN { print (op == "==" ? a == b : op == "<" ? a < b : a > b) }')
    if [[ "$holds" == 1 ]]; then
        echo "  ok    $2: $3"
    else
        echo "  FAIL  $2: $3, expected $4 $5"
        failures=$((failures + 1))
    fi
}

cleanup() {
    onServer docker rm -f "$container" >/dev/null 2>&1 || true
    srun --overlap -N "$nodes" --ntasks-per-node=1 bash -c "rm -rf /tmp/hipdnn-cache-multinode-$job-*" || true
}
trap cleanup EXIT

# Slurm kills what a step started when the step ends, a detached container included (it exits
# with 137), so the server runs attached, in a step that lasts until the container stops.
serverStep() { # docker run|start arguments
    srun --overlap -N 1 -n 1 -w "$server" docker "$@" >>"$work/postgres.log" 2>&1 &
}
waitForServer() {
    for _ in $(seq 120); do
        if onServer docker exec "$container" pg_isready -q -U hipdnn -d hipdnn_cache \
            >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "PostgreSQL did not start on $server; see $work/postgres.log"
    exit 1
}
onServer docker pull -q "$image" >/dev/null
serverStep run --name "$container" -e POSTGRES_USER=hipdnn -e POSTGRES_PASSWORD=hipdnn \
    -e POSTGRES_DB=hipdnn_cache -p "$port:5432" "$image" -c max_connections=1000
waitForServer

# Merges the LATENCY lines of one measurement and prints one row: percentiles from the 5%
# buckets (each value is its bucket's upper edge, so within 5% high), and the share of calls
# that took 100 ms or longer, the default read deadline of RFC 0026 C9.
latencyRow() { # <label> <file>
    awk -v label="$1" '/^LATENCY/ {
            for (i = 2; i <= NF; i++) {
                split($i, kv, "=")
                if (kv[1] == "calls") calls += kv[2]
                if (kv[1] == "failures") failures += kv[2]
                if (kv[1] == "maxUs" && kv[2] > maxUs) maxUs = kv[2]
                if (kv[1] == "buckets") {
                    n = split(kv[2], pairs, ",")
                    for (j = 1; j <= n; j++) { split(pairs[j], bc, ":"); count[bc[1] + 0] += bc[2] }
                }
            }
        }
        END {
            if (calls == 0) { printf "%-34s no calls\n", label; exit }
            nq = split("0.5 0.9 0.99 0.999", q, " ")
            seen = 0; k = 1; slow = 0
            for (b = 0; b <= 400; b++) {
                if (!(b in count)) continue
                seen += count[b]
                if (1.05 ^ b >= 100000) slow += count[b]
                while (k <= nq && seen >= q[k] * calls) { p[k] = 1.05 ^ (b + 1) / 1000; k++ }
            }
            printf "%-34s %9d %8d %9.2f %9.2f %9.2f %9.2f %9.2f %8.4f%%\n", label, calls, failures,
                p[1], p[2], p[3], p[4], maxUs / 1000, 100 * slow / calls
        }' "$2"
}

if [[ "${SUITE:-checks}" == latency ]]; then
    seconds=${LAT_SECONDS:-15}
    latKeys=2000
    for size in 65536 1024; do
        oneTask "$work/seed-pg-$size.out" s lat-seed --l2="$pgUrl" --keys=$latKeys --size=$size
        oneTask "$work/seed-nfs-$size.out" s lat-seed --l2="$nfs/latency" --keys=$latKeys --size=$size
    done
    printf "%-34s %9s %8s %9s %9s %9s %9s %9s %9s\n" measurement calls failures p50_ms p90_ms \
        p99_ms p99.9_ms max_ms ">=100ms"
    for store in pg nfs; do
        url=$pgUrl
        [[ $store == nfs ]] && url=$nfs/latency
        for level in "1 1" "$nodes 1" "$nodes 2" "$nodes 8"; do
            read -r levelNodes levelTasks <<<"$level"
            procs=$((levelNodes * levelTasks))
            for op in "get 65536" "get 1024" "put 65536"; do
                read -r name size <<<"$op"
                out="$work/lat-$store-$name-$size-$procs.out"
                srun --overlap -N "$levelNodes" --ntasks-per-node="$levelTasks" "$work/task.sh" l \
                    latency --l2="$url" --op="$name" --size="$size" --keys=$latKeys \
                    --seconds="$seconds" >"$out"
                latencyRow "$store $name $((size / 1024))KB x$procs" "$out"
            done
        done
    done
    echo "LATENCY DONE"
    exit 0
fi

echo "== case 1: entries written on one node are L2 hits on every other node, then L1 hits"
everyTask "$work/1-put.out" w put --l2="$pgUrl" --writer=this-process --tag='t{id}' --keys="$keys"
tags=$(seq -s, -f 't%g' 0 $((tasks - 1)))
everyTask "$work/1-get.out" r get --l2="$pgUrl" --tags="$tags" --keys="$keys"
everyTask "$work/1-again.out" r get --l2="$pgUrl" --tags="$tags" --keys="$keys"
expect 1 "entries not stored" "$(total "$work/1-put.out" notStored)" == 0
expect 1 "L2 writes" "$(total "$work/1-put.out" writesL2)" == $((tasks * keys))
expect 1 "L2 hits on fresh L1s" "$(total "$work/1-get.out" hitsL2)" == $((tasks * tasks * keys))
expect 1 "misses" "$(total "$work/1-get.out" misses)" == 0
expect 1 "wrong values" "$(total "$work/1-get.out" wrong)" == 0
expect 1 "L1 hits on the second read" "$(total "$work/1-again.out" hitsL1)" == $((tasks * tasks * keys))

echo "== case 2/3: every task writes the same keys at once (writer all)"
start=$((($(date +%s) + 10) * 1000))
everyTask "$work/2-race.out" race race --l2="$pgUrl" --writer=all --keys=20 --rounds=20 \
    --start-ms="$start"
oneTask "$work/2-check.out" check check-race --l2="$pgUrl" --keys=20
expect 2 "write-once puts not stored" "$(total "$work/2-race.out" notStored)" == 0
expect 2 "write-once L2 write errors (C2)" "$(total "$work/2-race.out" code_failuresL2)" == 0
expect 2 "keys holding one whole write-once value" "$(total "$work/2-check.out" codeOk)" == 20
expect 2 "damaged write-once values" "$(total "$work/2-check.out" codeBad)" == 0
expect 3 "keys holding the widest record" "$(total "$work/2-check.out" widest)" == 20
expect 3 "damaged records" "$(total "$work/2-check.out" recordBad)" == 0
echo "  info  record merges that failed in L2 (lock waits): $(total "$work/2-race.out" rec_failuresL2)"

echo "== case 4: the server stops for 15 s while every task keeps writing"
everyTask "$work/4-soak.out" soak soak --l2="$pgUrl" --writer=this-process --tag=soak \
    --seconds="$soakSeconds" &
soak=$!
sleep 15
onServer docker stop -t 1 "$container" >/dev/null
sleep 15
serverStep start -a "$container"
wait "$soak"
afterRestart=$(awk -v from=$((soakSeconds - 15)) '/^SOAK/ { split($2, s, "="); split($3, w, "=");
    if (s[2] >= from) n += w[2] } END { print n + 0 }' "$work/4-soak.out")
duringStop=$(awk '/^SOAK/ { split($2, s, "="); split($4, f, "="); if (s[2] >= 16 && s[2] < 30) n += f[2] }
    END { print n + 0 }' "$work/4-soak.out")
expect 4 "puts not stored in L1" "$(total "$work/4-soak.out" notStored)" == 0
expect 4 "slowest put (ms), bounded by C9" "$(largest "$work/4-soak.out" slowestMs)" "<" 3000
expect 4 "L2 write failures while stopped (the outage happened)" "$duringStop" ">" 0
expect 4 "L2 writes in the last 15 s (back-off recovered)" "$afterRestart" ">" 0

echo "== case 5: staging directories merged into one NFS L2, read while it is rewritten"
everyTask "$work/5-put.out" f put --keys="$keys" --tag='f{id}'
everyTask "$work/5-publish.out" f publish --dest="$nfs/staging/{id}"
oneTask "$work/5-merge.out" m merge --sources="$(seq -s';' -f "$nfs/staging/%g" 0 $((tasks - 1)))" \
    --dest="$nfs/l2"
ftags=$(seq -s, -f 'f%g' 0 $((tasks - 1)))
oneTask "$work/5-churn.out" c nfs-churn --l2="$nfs/l2" --writer=this-process --records=10 \
    --seconds="$nfsSeconds" &
churn=$!
everyTask "$work/5-read.out" x nfs-read --l2="$nfs/l2" --tags="$ftags" --keys="$keys" \
    --records=10 --seconds="$nfsSeconds"
wait "$churn"
oneTask "$work/5-republish.out" f publish --dest="$nfs/l2"
expect 5 "staged entries" "$(total "$work/5-publish.out" added)" == $((tasks * keys))
expect 5 "entries the merge wrote" "$(total "$work/5-merge.out" added)" == $((tasks * keys))
expect 5 "merge failures" "$(total "$work/5-merge.out" failed)" == 0
expect 5 "NFS L2 misses" "$(total "$work/5-read.out" codeMisses)" == 0
expect 5 "wrong values" "$(total "$work/5-read.out" wrong)" == 0
expect 5 "damaged reads (bad entries)" "$(total "$work/5-read.out" bad)" == 0
expect 5 "torn records" "$(total "$work/5-read.out" recordWrong)" == 0
expect 5 "records read while rewritten" "$(total "$work/5-read.out" recordHits)" ">" 0
expect 5 "record rewrites that failed" "$(total "$work/5-churn.out" failuresL2)" == 0
expect 5 "entries a second publish added" "$(total "$work/5-republish.out" added)" == 0

grep -h '^RESULT' "$work"/*.out >"$work/results.txt"
if ((failures == 0)); then
    echo "ALL CASES PASSED"
else
    echo "$failures CHECKS FAILED; per-process results in $work"
    exit 1
fi
