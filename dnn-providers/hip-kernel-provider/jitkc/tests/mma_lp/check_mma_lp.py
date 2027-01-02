#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""std's low-precision matrix atoms, CPU only: every form of tests/mma_lp/mma_lp.jitkc (the forms
tests/test_mma_lp.cpp runs on the GPU) on every target class compiles exactly where std documents it and declines
cleanly (status "unsupported", naming the target) elsewhere, and a compiled form's code object holds the expected
instruction (llvm-objdump of the code object).

  python3 tests/mma_lp/check_mma_lp.py <build-dir>
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "mma_lp.jitkcd.json")
LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")
TARGETS = [
    "gfx908",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1030",
    "gfx1100",
    "gfx1151",
    "gfx11-generic",
    "gfx1201",
    "gfx12-generic",
    "gfx1250",
]
MFMA = {"gfx908", "gfx90a", "gfx942", "gfx950"}
G94 = {"gfx942", "gfx950"}
CDNA12 = {"gfx908", "gfx90a"}
R11 = {"gfx1100", "gfx1151", "gfx11-generic"}
R12 = {"gfx1201", "gfx12-generic"}
F8F6F4 = ["fp8", "bf8", "fp6", "bf6", "fp4"]


def forms():
    """(knobs, targets that have it, expected mnemonic prefix)."""
    out = []

    def mf(a, b, shape, tg, mnem, scaled=0, blgp=0, cbsz=0, abid=0):
        k = {
            "family": "mfma",
            "fa": a,
            "fb": b,
            "shape": shape,
            "scaled": scaled,
            "blgp": blgp,
            "cbsz": cbsz,
            "abid": abid,
        }
        out.append((k, tg, mnem))

    def wf(a, b, k, tg, mnem, scaled=0, block=32):
        out.append(
            (
                {
                    "family": "wmma",
                    "fa": a,
                    "fb": b,
                    "k": k,
                    "scaled": scaled,
                    "block": block,
                },
                tg,
                mnem,
            )
        )

    for sh in ("32x32x16", "16x16x32"):
        for a in ("fp8", "bf8"):
            for b in ("fp8", "bf8"):
                mf(a, b, sh, G94, "v_mfma_f32_%s_%s_%s" % (sh, a, b))
    for sh, tg, mn in (
        ("32x32x8", CDNA12, "v_mfma_i32_32x32x8i8"),
        ("16x16x16", CDNA12, "v_mfma_i32_16x16x16i8"),
        ("32x32x16", G94, "v_mfma_i32_32x32x16_i8"),
        ("16x16x32", G94, "v_mfma_i32_16x16x32_i8"),
        ("4x4x4", MFMA, "v_mfma_i32_4x4x4"),
        ("32x32x32", {"gfx950"}, "v_mfma_i32_32x32x32_i8"),
        ("16x16x64", {"gfx950"}, "v_mfma_i32_16x16x64_i8"),
    ):
        mf("i8", "i8", sh, tg, mn)
    for sh in ("32x32x64", "16x16x128"):
        for a in F8F6F4:
            for b in F8F6F4:
                mf(a, b, sh, {"gfx950"}, "v_mfma_scale_f32_%s_f8f6f4" % sh, scaled=1)
    mf("i8", "i8", "32x32x16", set(), "", blgp=3)  # blgp: gfx908 / gfx90a only
    mf("i8", "i8", "32x32x8", CDNA12, "v_mfma_i32_32x32x8i8", blgp=3)
    mf("i8", "i8", "4x4x4", MFMA, "v_mfma_i32_4x4x4", cbsz=2, abid=1)
    mf("i8", "i8", "4x4x4", MFMA, "v_mfma_i32_4x4x4", blgp=3)
    for a in ("fp8", "bf8"):
        for b in ("fp8", "bf8"):
            wf(a, b, 16, R12, "v_wmma_f32_16x16x16_%s_%s" % (a, b))
            wf(a, b, 64, {"gfx1250"}, "v_wmma_f32_16x16x64_%s_%s" % (a, b))
    wf("fp8", "fp8", 128, {"gfx1250"}, "v_wmma_f32_16x16x128_fp8_fp8")
    wf("bf8", "fp8", 128, set(), "")
    for a in ("i8", "u8"):
        for b in ("i8", "u8"):
            wf(a, b, 16, R11 | R12, "v_wmma_i32_16x16x16_iu8")
    for a in ("i4", "u4"):
        for b in ("i4", "u4"):
            wf(a, b, 16, R11 | R12, "v_wmma_i32_16x16x16_iu4")
            wf(a, b, 32, R12, "v_wmma_i32_16x16x32_iu4")
    for block in (32, 16):
        for a in F8F6F4:
            for b in F8F6F4:
                wf(
                    a,
                    b,
                    0,
                    {"gfx1250"},
                    "v_wmma_scale%s_f32_16x16x128_f8f6f4"
                    % ("" if block == 32 else "16"),
                    scaled=1,
                    block=block,
                )
    return out


def main():
    build = sys.argv[1]
    jitkc = jitkc_ctypes.jitkc_path(build)
    out = os.path.join(tempfile.mkdtemp(prefix="jitkc-mma-lp-"), "k")
    bad = 0
    counts = {"ok": 0, "unsupported": 0}
    for knobs, have, mnem in forms():
        for t in TARGETS:
            r = subprocess.run(
                [
                    jitkc,
                    "compile",
                    DESC,
                    "--target",
                    t,
                    "--knobs",
                    json.dumps(knobs),
                    "-o",
                    out,
                ],
                capture_output=True,
                text=True,
            )
            try:
                j = json.loads(r.stdout)
            except ValueError:
                j = {"status": "error", "diagnostic": r.stdout + r.stderr}
            st = "ok" if j.get("ok") else j.get("status", "error")
            want = "ok" if t in have else "unsupported"
            if st != want:
                bad += 1
                print(
                    "FAIL %s on %s: %s (want %s): %s"
                    % (
                        json.dumps(knobs),
                        t,
                        st,
                        want,
                        (j.get("diagnostic") or "")[:300],
                    )
                )
                continue
            counts[st] += 1
            if st == "unsupported" and t not in (j.get("diagnostic") or ""):
                bad += 1
                print(
                    "FAIL %s on %s: the decline does not name the target: %s"
                    % (json.dumps(knobs), t, j.get("diagnostic"))
                )
            if st == "ok":
                dis = subprocess.run(
                    [os.path.join(LLVM_BIN, "llvm-objdump"), "-d", out + ".co"],
                    capture_output=True,
                    text=True,
                ).stdout
                if mnem not in dis:
                    bad += 1
                    print(
                        "FAIL %s on %s: no %s in the code object"
                        % (json.dumps(knobs), t, mnem)
                    )
    print(
        "check_mma_lp: %d forms x %d targets: %d compiled, %d declined, %d failures"
        % (len(forms()), len(TARGETS), counts["ok"], counts["unsupported"], bad)
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
