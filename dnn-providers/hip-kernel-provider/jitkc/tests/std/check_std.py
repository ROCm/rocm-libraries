#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc-std CPU gate (no GPU): run from the jitkc root with a jitkc.

  python3 tests/std/check_std.py <jitkc>

1. Compile matrix: every std self-test (tests/std/selftest/*.jitkcd.json) and every kernel written on std
   blocks (tests/kernels: rows_bwd, gemm_blocks, gemm_sched, rows_quant) on 19 table targets (TARGETS): each must compile or
   decline cleanly (status "unsupported", a jitkc.require or constraint), never fail to generate / compile.
2. Negative tests (unsupported conversions and fail-closed rules): tests/std/negative/*.jitkc must fail at generation with the
   message named on its "Expected:" header line, on the header's "Target:" (default gfx1151).
3. kb/tools/std_index.py: the modules.md std index is current, headers carry Targets / Do-not-use, no
   pairs() iteration in std, std/VERSION == std/version.lua.
Exit 1 on any failure.
"""
import glob, json, os, re, subprocess, sys, tempfile

ROOT = os.getcwd()
OUT = os.path.join(
    tempfile.mkdtemp(prefix="jitkc-check-std-"), "k"
)  # compile outputs (overwritten per case)
TARGETS = [
    "gfx906",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx908",
    "gfx1030",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1200",
    "gfx1201",
    "gfx1250",
    "gfx11-generic",
    "gfx12-generic",
]
KERNELS = [
    "tests/std/selftest/*.jitkcd.json",
    "tests/kernels/rows_bwd/*.jitkcd.json",
    "tests/kernels/gemm_blocks/*.jitkcd.json",
    "tests/kernels/gemm_sched/*.jitkcd.json",
    "tests/kernels/rows_quant/*.jitkcd.json",
]


def compile_(jitkc, desc, t):
    r = subprocess.run(
        [jitkc, "compile", desc, "--target", t, "-o", OUT],
        capture_output=True,
        text=True,
    )
    try:
        j = json.loads(r.stdout)
    except Exception:
        return "error", r.stdout + r.stderr
    if j.get("ok"):
        return "ok", ""
    return j.get("status", "error"), j.get("diagnostic", "")


def main():
    jitkc = sys.argv[1]
    bad = 0
    descs = sorted(sum((glob.glob(p) for p in KERNELS), []))
    counts = {"ok": 0, "unsupported": 0}
    for d in descs:
        for t in TARGETS:
            st, diag = compile_(jitkc, d, t)
            if st == "ok":
                counts["ok"] += 1
            elif st == "unsupported":
                counts["unsupported"] += 1
            else:
                bad += 1
                print("FAIL %s on %s: %s: %s" % (d, t, st, diag[:300]))
    print(
        "compile matrix: %d descriptors x %d targets: %d compiled, %d declined cleanly, %d failed"
        % (len(descs), len(TARGETS), counts["ok"], counts["unsupported"], bad)
    )
    for d in sorted(glob.glob("tests/std/negative/*.jitkcd.json")):
        k = d.replace(".jitkcd.json", ".jitkc")
        m = re.search(r'Expected: "(.*)"', open(k).read())
        want = m.group(1).replace('\\"', '"') if m else None
        tm = re.search(r"Target: (\S+?)\.?\s", open(k).read())
        st, diag = compile_(jitkc, d, tm.group(1) if tm else "gfx1151")
        ok = st != "ok" and want and want in diag
        bad += not ok
        print(
            "%s negative %s: %s"
            % (
                "PASS" if ok else "FAIL",
                os.path.basename(k),
                diag.splitlines()[0][:160] if diag else st,
            )
        )
    r = subprocess.run(
        [sys.executable, "kb/tools/std_index.py"], capture_output=True, text=True
    )
    print(r.stdout.strip())
    bad += r.returncode != 0
    print("check_std: %s" % ("FAILED" if bad else "ALL PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
