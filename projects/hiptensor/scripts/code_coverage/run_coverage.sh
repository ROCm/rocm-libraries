#!/bin/bash
# SPDX-License-Identifier: MIT
#
# Runs the rtest.xml "codecoverage" set against a build configured with
# -DHIPTENSOR_ENABLE_COVERAGE=ON and generates the coverage reports.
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
# Verdicts follow CTest: a test that exits on its own and prints one of its skip expressions
# (the SKIP_REGULAR_EXPRESSION that CTest registers for the executable) is skipped; otherwise
# the exit code decides. A timeout or a signal is a failure whatever the test printed.
#
# Exit status: 0 when every test passed or was skipped and the reports were generated, 1 when a
# test failed or a report could not be generated, 2 on usage errors.

set -o pipefail

if [ $# -lt 1 ] || [ ! -f "$1/CMakeCache.txt" ]; then
    echo "usage: $0 <build_dir> [output_dir]" >&2
    exit 2
fi

# The output directories are removed below: stop here rather than resolve one to "".
if ! SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) \
    || ! H=$(cd "$SCRIPT_DIR/../.." && pwd) || ! B=$(cd "$1" && pwd); then
    echo "error: cannot resolve the hipTensor source or build directory" >&2
    exit 2
fi
OUT=${2:-$B/coverage}
if ! mkdir -p "$OUT" || ! OUT=$(cd "$OUT" && pwd) || [ -z "$OUT" ]; then
    echo "error: cannot create or enter the output directory ${2:-$B/coverage}" >&2
    exit 2
fi

if ! grep -qE "^HIPTENSOR_(ENABLE|CODE)_COVERAGE:BOOL=ON" "$B/CMakeCache.txt"; then
    echo "error: $B was not configured with -DHIPTENSOR_ENABLE_COVERAGE=ON" >&2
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
if ! { rm -rf "$P" "$L" "$R" && mkdir -p "$P" "$L" "$R"; }; then
    echo "error: cannot reset the output directories in $OUT" >&2
    exit 2
fi

# One line per test of the codecoverage set: name, skip expression, command. The skip expression
# is the one CTest registers for the executable; the samples, which CTest does not register, get
# the expression of the tests.
if ! python3 - "$H/rtest.xml" "$B" > "$OUT/tests.txt" << 'EOF'; then
import json, os, subprocess, sys, xml.etree.ElementTree as ET

DEFAULT_SKIP = "HIPTENSOR_STATUS_ARCH_MISMATCH|unsupported host device"
skip = {}
try:
    listing = subprocess.run(["ctest", "--show-only=json-v1"], cwd=sys.argv[2],
                             capture_output=True, text=True, check=True).stdout
    for test in json.loads(listing)["tests"]:
        for prop in test.get("properties", []):
            if prop["name"] == "SKIP_REGULAR_EXPRESSION" and test.get("command"):
                skip[os.path.basename(test["command"][0])] = "|".join(prop["value"])
except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
    print("warning: no skip expressions from ctest, using the default", file=sys.stderr)

root = ET.parse(sys.argv[1]).getroot()
var = {v.get("name"): v.text.strip() for v in root.iter("var")}
for e in root.iter("emulation"):
    if e.get("sets") != "codecoverage":
        continue
    for r in e.iter("run"):
        cmd = r.text.strip()
        for k, v in var.items():
            cmd = cmd.replace("{%s}" % k, v)
        exe = os.path.basename(cmd.split()[0])
        print("\t".join((r.get("name"), skip.get(exe, DEFAULT_SKIP), cmd)))
EOF
    echo "error: cannot read the codecoverage set of $H/rtest.xml" >&2
    exit 2
fi

cd "$B" || exit 2
: > "$OUT/results.tsv"
failed=0
while IFS=$'\t' read -r name skip cmd; do
    start=$(date +%s)
    log=$L/$name.log
    LLVM_PROFILE_FILE="$P/${name}-%p-%m.profraw" timeout 3600 bash -c "$cmd" > "$log" 2>&1 < /dev/null
    rc=$?
    # 124 and above: timeout(1) could not run the test or stopped it, or a signal ended it.
    if [ $rc -lt 124 ] && grep -qE "$skip" "$log"; then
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

if ! {
    "$LLVM/llvm-cov" show "${ARGS[@]}" -format=html -output-dir="$R/html" \
        -show-line-counts-or-regions -project-title="hipTensor code coverage" \
        && "$LLVM/llvm-cov" report "${ARGS[@]}" > "$R/summary_by_file.txt" \
        && "$LLVM/llvm-cov" export "${ARGS[@]}" -format=lcov > "$R/coverage.lcov" \
        && "$LLVM/llvm-cov" export "${ARGS[@]}" -summary-only > "$R/summary.json"
} 2> "$R/llvm-cov.log"; then
    echo "error: llvm-cov failed, see $R/llvm-cov.log" >&2
    exit 1
fi

if ! python3 "$SCRIPT_DIR/coverage_dashboard.py" --json "$R/summary.json" \
    --source-root "$H/library" --logs "$L" --results "$OUT/results.tsv" --build-dir "$B" \
    --html-report "$R/html" --out "$R/dashboard.html"; then
    echo "error: the dashboard could not be generated" >&2
    exit 1
fi

echo
tail -n 1 "$R/summary_by_file.txt"
echo "results: $OUT/results.tsv"
echo "report:  $R/dashboard.html"
exit $failed
