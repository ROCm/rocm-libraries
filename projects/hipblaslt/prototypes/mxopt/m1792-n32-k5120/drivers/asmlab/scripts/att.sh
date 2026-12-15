#!/bin/bash
# Thread trace (rocprofv3 ATT, decoder 0.1.6) of ONE replay variant, asm's warm method:
# eager launches cycling over the rotating slots, trace kernel iteration ITER (default 4).
# Usage: att.sh LABEL VARIANT_SPEC [ITER]   -> /workspace/results/att/LABEL/{phases.txt,summary.txt}
# Phases (asm's decoder, per traced wave, ns): start -> first vmem->LDS issue (prologue),
# -> first MFMA (first data), MFMA span, last MFMA -> wave end (post-MFMA); medians + last wave end.
set -u
label=$1 spec=$2 iter=${3:-4}
cd /workspace; source asmlab/scripts/env.sh
out=/workspace/results/att/$label
rm -rf $out; mkdir -p $out
timeout -s KILL 300 rocprofv3 --att \
  --att-library-path /workspace/tools/rocprof-trace-decoder-manylinux-2.28-0.1.6-Linux/opt/rocm/lib \
  --att-shader-engine-mask 0xFFFFFFFF --att-buffer-size 0x40000000 --kernel-iteration-range "[$iter]" \
  --kernel-include-regex "${ASMLAB_ATT_RE:-Cijk_|mxscale}" \
  -d $out -o $label -- python3 asmlab/scripts/replay.py once "$spec" --slots 8 --iters $((iter + 2)) \
  > $out/run.log 2>&1
echo "rc=$?"
grep -E "PASS|FAIL" $out/run.log
ui=$(find $out -type d -name 'ui_output*' | head -1)
echo "ui: $ui"
python3 /workspace/scripts/att_timeline.py "$ui" > $out/timeline.txt
python3 /workspace/scripts/att_summary.py "$ui" > $out/summary.txt
grep -E "median phase|last wave end|shader clock" $out/timeline.txt
