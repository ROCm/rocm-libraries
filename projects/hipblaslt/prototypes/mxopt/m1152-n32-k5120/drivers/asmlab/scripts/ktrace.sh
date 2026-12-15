#!/bin/bash
# rocprofv3 kernel trace of replay.py `once` (eager launches cycling over the slots).
# Usage: ktrace.sh LABEL [replay.py once args...]   -> /workspace/results/ktrace/LABEL/
set -u
label=$1; shift
cd /workspace; source asmlab/scripts/env.sh
out=/workspace/results/ktrace/$label
rm -rf $out; mkdir -p $out
timeout -s KILL 300 rocprofv3 --kernel-trace -d $out -o kt --output-format csv -- \
  python3 asmlab/scripts/replay.py once "$@" > $out/run.log 2>&1
echo "rc=$?"
python3 - "$out" <<'EOF'
import csv, glob, statistics, sys, collections
rows = []
for f in glob.glob(f"{sys.argv[1]}/**/*kernel_trace.csv", recursive=True):
    rows += list(csv.DictReader(open(f)))
d = collections.defaultdict(list)
for r in rows:
    d[r["Kernel_Name"][:60]].append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1000)
for k, v in d.items():
    print(f"{k:60s} n={len(v):4d} median {statistics.median(v):8.2f} us  min {min(v):8.2f}")
EOF
