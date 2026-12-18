#!/usr/bin/env bash
# Runs inside gpu_hold_run (GPU0 claimed in PROFILE mode): replay orig x3 then tdmonly x3, PM log per run.
set -uo pipefail
GPU=0
OUTDIR=/home/briannwu/st-bench/benchmark-results/20261217-cd1x1-tdmonly
CLIENT=/home/briannwu/rocm-libraries/projects/hipblaslt/tensilelite/new_rel_build_mi450/tensilelite/client/tensilelite-client
AGT=/opt/amd-apps/agt_internal/agt_internal
STATE=/home/briannwu/st-bench/scripts/benchmark-jichang-state.py
TEST=mab-eps5000-mxf4_tn_mab_m256_useMaf_CD1x1_eps5000
HERE=/home/briannwu/tools/att_capture
. "$HERE/gpu_lib.sh"
GPU_ID=$(kfd_gpu_id $GPU)
for p in /sys/class/kfd/kfd/proc/*; do
  pid=${p##*/}
  [ "$(stat -c %U /proc/$pid 2>/dev/null)" = "$USER" ] && continue
  for q in "$p"/queues/*; do
    [ "$(cat "$q/gpuid" 2>/dev/null)" = "$GPU_ID" ] && { echo "other user's pid $pid on GPU$GPU"; exit 4; }
  done
done
if pgrep -x agt_internal >/dev/null; then echo "agt_internal already running"; pgrep -a -x agt_internal; exit 5; fi
echo "__START__ $(date -Is)"
export ROCR_VISIBLE_DEVICES=$GPU; unset HIP_VISIBLE_DEVICES

PM_PID=""
stop_pm() {
  [ -n "$PM_PID" ] || return 0
  sudo -n kill -TERM -- "-$PM_PID" 2>/dev/null || sudo -n kill -TERM "$PM_PID" 2>/dev/null || true
  for _ in $(seq 300); do
    sudo -n kill -0 -- "-$PM_PID" 2>/dev/null || sudo -n kill -0 "$PM_PID" 2>/dev/null || break
    sleep 0.1
  done
  wait "$PM_PID" 2>/dev/null || true
  PM_PID=""
}
trap stop_pm EXIT

run_one() {  # tag run ini
  local tag=$1 run=$2 ini=$3 base
  base=$OUTDIR/logs/$tag/$TEST.attempt-1$([ "$run" -gt 1 ] && echo ".run-$run")
  mkdir -p "$OUTDIR/logs/$tag"
  ( exec setsid --wait sudo -n "$AGT" -unilog=PM -unilogallgroups -unilogperiod=50 "-i=0" \
      "-unilogoutput=${base}_pm.csv" ) </dev/null >"$base.pm.log" 2>&1 &
  PM_PID=$!
  for _ in $(seq 300); do grep -Fq '[ ...START LOGGING... ]' "$base.pm.log" && break; sleep 0.1; done
  grep -Fq '[ ...START LOGGING... ]' "$base.pm.log" || { echo "PM logger failed to start"; stop_pm; return 1; }
  echo "[$(date +%T)] $tag run-$run: $(basename "$ini")"
  timeout 900 "$CLIENT" --config-file "$ini" > "$base.log" 2>&1
  local rc=$?
  stop_pm
  echo "[$(date +%T)] $tag run-$run rc=$rc  $(grep -A1 '^run,problem-progress' "$base.log" | tail -1 | cut -d, -f10-13)"
  python3 "$STATE" record-pm --output "$OUTDIR" --log "${base}_pm.csv" --gpu 0 --keep-log || true
  return $rc
}

run_one orig 1 "$OUTDIR/ini/orig_val.ini"
run_one orig 2 "$OUTDIR/ini/orig_noval.ini"
run_one orig 3 "$OUTDIR/ini/orig_noval.ini"
run_one tdmonly 1 "$OUTDIR/ini/tdmonly_noval.ini"
run_one tdmonly 2 "$OUTDIR/ini/tdmonly_noval.ini"
run_one tdmonly 3 "$OUTDIR/ini/tdmonly_noval.ini"
echo "__BENCH_DONE__ $(date -Is)"
