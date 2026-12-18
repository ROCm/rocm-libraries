#!/usr/bin/env bash
LOG=/home/briannwu/st-bench/logs/tdmonly_bench_console.log
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
while true; do
  echo "__QUEUED__ $(date -Is)"; timeout 20 gpu-guard status 0 2>/dev/null | sed -n '2,5p'
  GPU_GUARD_NOTTY=abort gpu-guard run --profile "benchmark mxf4 m256_useMaf_CD1x1 orig vs tdmonly x3 briannwu" --gpu 0 -- \
    /home/briannwu/tools/att_capture/gpu_hold_run bash /home/briannwu/st-bench/logs/tdmonly_bench_gpu0.sh
  rc=$?
  if [ $rc -eq 4 ] || [ $rc -eq 5 ] || ! grep -q '__START__' "$LOG"; then
    echo "[$(date +%T)] could not start on GPU0 (rc=$rc), queueing again"
    sleep 30
    continue
  fi
  break
done
echo "__WORK_DONE__ rc=$rc"
