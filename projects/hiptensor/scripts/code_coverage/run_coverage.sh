#!/bin/bash
# SPDX-License-Identifier: MIT
#
# Runs the rtest.xml "codecoverage" set against a build configured with
# -DHIPTENSOR_CODE_COVERAGE=ON and generates the coverage reports.
#
# Usage:
#   scripts/code_coverage/run_coverage.sh <build_dir> [output_dir]
#
# Each test runs in its own process with its own profile and log. Outputs, in output_dir
# (default: <build_dir>/coverage):
#   results.tsv               test, verdict (PASS/FAIL/SKIP), exit code, seconds, command
#   logs/<test>.log           test output
#   coverage.profdata         merged profile
#   report/html/index.html    line-by-line report (llvm-cov show)
#   report/summary_by_file.txt, report/coverage.lcov, report/summary.json
#   report/dashboard.html     one-page summary
#
# Exit status: 0 when every test passed or was skipped, 1 when a test failed, 2 on usage errors.

set -o pipefail

if [ $# -lt 1 ] || [ ! -f "$1/CMakeCache.txt" ]; then
    echo "usage: $0 <build_dir> [output_dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
H=$(cd "$SCRIPT_DIR/../.." && pwd)
B=$(cd "$1" && pwd)
OUT=$(mkdir -p "${2:-$B/coverage}" && cd "${2:-$B/coverage}" && pwd)

if ! grep -q "^HIPTENSOR_CODE_COVERAGE:BOOL=ON" "$B/CMakeCache.txt"; then
    echo "error: $B was not configured with -DHIPTENSOR_CODE_COVERAGE=ON" >&2
    exit 2
fi

# llvm-profdata and llvm-cov must match the compiler that instrumented the build.
LLVM=$(dirname "$(readlink -f "$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$B/CMakeCache.txt")")")
for d in "$LLVM" /opt/rocm/llvm/bin; do
    if [ -x "$d/llvm-cov" ] && [ -x "$d/llvm-profdata" ]; then
        LLVM=$d
        break
    fi
done
if [ ! -x "$LLVM/llvm-cov" ]; then
    echo "error: llvm-cov not found next to the compiler or in /opt/rocm/llvm/bin" >&2
    exit 2
fi

# The binaries find libhiptensor.so through RUNPATH, which LD_LIBRARY_PATH overrides. Containers
# often put /opt/rocm/lib on LD_LIBRARY_PATH, which would load an uninstrumented libhiptensor.so.
export LD_LIBRARY_PATH="$B/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

P=$OUT/profraw
L=$OUT/logs
R=$OUT/report
rm -rf "$P" "$L" "$R" && mkdir -p "$P" "$L" "$R"

python3 - "$H/rtest.xml" > "$OUT/tests.txt" << 'EOF'
import sys, xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
var = {v.get("name"): v.text.strip() for v in root.iter("var")}
for e in root.iter("emulation"):
    if e.get("sets") != "codecoverage":
        continue
    for r in e.iter("run"):
        cmd = r.text.strip()
        for k, v in var.items():
            cmd = cmd.replace("{%s}" % k, v)
        print(r.get("name") + "\t" + cmd)
EOF

cd "$B" || exit 2
: > "$OUT/results.tsv"
failed=0
while IFS=$'\t' read -r name cmd; do
    start=$(date +%s)
    LLVM_PROFILE_FILE="$P/${name}-%p-%m.profraw" timeout 3600 bash -c "$cmd" > "$L/$name.log" 2>&1 < /dev/null
    rc=$?
    log=$L/$name.log
    if grep -qE '\[  FAILED  \]|terminate called|HIP runtime error|hipTensor error|Assertion .* failed' "$log"; then
        verdict=FAIL
    elif grep -qi 'unsupported host device' "$log"; then
        verdict=SKIP
    elif [ $rc -ne 0 ]; then
        verdict=FAIL
    else
        verdict=PASS
    fi
    [ $verdict = FAIL ] && failed=1
    printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$verdict" "$rc" "$(($(date +%s) - start))" "$cmd" \
        | tee -a "$OUT/results.tsv"
done < "$OUT/tests.txt"

shopt -s nullglob
profiles=("$P"/*.profraw)
if [ ${#profiles[@]} -eq 0 ]; then
    echo "error: no profiles were written" >&2
    exit 1
fi
"$LLVM/llvm-profdata" merge -sparse "${profiles[@]}" -o "$OUT/coverage.profdata" || exit 1

# Header code compiled into the test executables (for example
# hiptensor_element_wise_operation.hpp) is only counted when they are listed as objects too.
OBJS=(-object "$(readlink -f "$B/lib/libhiptensor.so")")
for f in "$B"/bin/*; do
    [ -f "$f" ] && [ -x "$f" ] && OBJS+=(-object "$f")
done
ARGS=("${OBJS[@]}" -instr-profile="$OUT/coverage.profdata" --sources "$H/library")

"$LLVM/llvm-cov" show "${ARGS[@]}" -format=html -output-dir="$R/html" \
    -show-line-counts-or-regions -project-title="hipTensor code coverage" 2> "$R/llvm-cov.log"
"$LLVM/llvm-cov" report "${ARGS[@]}" > "$R/summary_by_file.txt" 2>> "$R/llvm-cov.log"
"$LLVM/llvm-cov" export "${ARGS[@]}" -format=lcov > "$R/coverage.lcov" 2>> "$R/llvm-cov.log"
"$LLVM/llvm-cov" export "${ARGS[@]}" -summary-only > "$R/summary.json" 2>> "$R/llvm-cov.log"

python3 "$SCRIPT_DIR/coverage_dashboard.py" --json "$R/summary.json" --source-root "$H/library" \
    --logs "$L" --build-dir "$B" --html-report "$R/html" --out "$R/dashboard.html"

echo
tail -n 1 "$R/summary_by_file.txt"
echo "results: $OUT/results.tsv"
echo "report:  $R/dashboard.html"
exit $failed
