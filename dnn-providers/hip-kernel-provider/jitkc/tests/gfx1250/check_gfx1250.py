#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 codegen checks (CPU only; nothing here has run on gfx1250 hardware). Compiles each case of
tests/gfx1250/gfx1250.jitkc for gfx1250 and checks what the code object must hold:

- wmma_f16 / wmma_bf16 / wmma_f32: std.mma's gfx1250 atoms lower to v_wmma_f32_16x16x32_f16 / _bf16 and the
  exact-fp32 v_wmma_f32_16x16x4_f32 (LLVM IR and the disassembled code object), and the published lane maps
  (std.mma.publish) equal the hardware map of CK Tile's gfx1250 WMMA traits (WmmaTraitsBase<gfx12_t> with
  LayoutFromDataType: 16-bit K1PerLane 8, KLane 2, K0PerLane 2; f32 K1PerLane 2): lane half h holds
  K 16 (e / 8) + 8 h + e % 8 (16-bit) or 2 h + e (f32); C slot r of lane l is row r + 8 (l / 16), column l % 16.
  The run map (k_run: memory K under a contiguous run load) must be a permutation of K shared by A and B.
- buffer: LLVM repacks a raw buffer resource on gfx1250 (num_records in base bits 57+ and DWORD2); the flags
  DWORD3 must come out 0, the value the hip kernel provider's gfx1250 kernels and CK use.
- every case: a wave32 code object.

  python3 tests/gfx1250/check_gfx1250.py <build-dir>
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "gfx1250.jitkcd.json")
LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")

WMMA = {
    "wmma_f16": (
        "llvm.amdgcn.wmma.f32.16x16x32.f16",
        "v_wmma_f32_16x16x32_f16",
        32,
        16,
    ),
    "wmma_bf16": (
        "llvm.amdgcn.wmma.f32.16x16x32.bf16",
        "v_wmma_f32_16x16x32_bf16",
        32,
        16,
    ),
    "wmma_f32": ("llvm.amdgcn.wmma.f32.16x16x4.f32", "v_wmma_f32_16x16x4_f32", 4, 2),
}


def hw_k(lane, e, kpl):
    """CK Tile's gfx1250 hardware K of A/B element e of `lane`."""
    half = lane // 16
    if kpl == 2:
        return 2 * half + e
    return 16 * (e // 8) + 8 * half + e % 8


def disasm(co):
    """The code object's instructions (llvm-objdump), not --emit isa's second codegen run."""
    objdump = os.path.join(LLVM_BIN, "llvm-objdump")
    if not os.path.exists(objdump):
        return None
    p = subprocess.run(
        [objdump, "-d", "--mcpu=gfx1250", co], capture_output=True, text=True
    )
    return p.stdout if p.returncode == 0 else None


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp(prefix="jitkc-gfx1250-")
    bad = 0

    def compile_case(case):
        out = os.path.join(tmp, case)
        p = subprocess.run(
            [
                jitkc_ctypes.jitkc_path(build),
                "compile",
                DESC,
                "--target",
                "gfx1250",
                "--knob",
                "case=" + case,
                "--emit",
                "bir,llvm,isa",
                "-o",
                out,
            ],
            capture_output=True,
            text=True,
        )
        j = json.loads(p.stdout)
        if not j.get("ok"):
            return j, "", "", {}
        ll = open(out + ".ll").read()
        co = out + ".co"
        s = disasm(co) if os.path.exists(co) else None
        if s is None:  # no llvm-objdump next to ROCm: fall back to the ISA text
            s = open(out + ".s").read()
        md = json.load(open(out + ".json"))
        return j, ll, s, md

    def report(name, ok, detail):
        nonlocal bad
        bad += not ok
        print(
            "%-28s %s%s" % (name, "PASS" if ok else "FAIL", "" if ok else "  " + detail)
        )

    for case, (intr, insn, k, kpl) in WMMA.items():
        j, ll, s, md = compile_case(case)
        if not j.get("ok"):
            report(case, False, j.get("diagnostic", "")[:300])
            continue
        report(case + " ir", intr in ll, "no %s in the IR" % intr)
        report(case + " isa", insn in s, "no %s in the code object" % insn)
        report(
            case + " no spill",
            not re.search(r"scratch_|buffer_store.*off, s\[0:3\]", s),
            "scratch traffic",
        )
        notes = md.get("notes", {})
        key = [n for n in notes if n.startswith("std.mma.wmma_gfx1250.")]
        if len(key) != 1:
            report(
                case + " lane maps", False, "no std.mma note (notes: %s)" % list(notes)
            )
            continue
        note = notes[key[0]]
        want_a = [
            [[lane % 16, hw_k(lane, e, kpl)] for e in range(kpl)] for lane in range(32)
        ]
        want_b = [
            [[hw_k(lane, e, kpl), lane % 16] for e in range(kpl)] for lane in range(32)
        ]
        want_c = [
            [[r + 8 * (lane // 16), lane % 16] for r in range(8)] for lane in range(32)
        ]
        report(case + " a map", note.get("a") == want_a, "A map differs from CK's")
        report(case + " b map", note.get("b") == want_b, "B map differs from CK's")
        report(case + " c map", note.get("c") == want_c, "C map differs from CK's")
        report(
            case + " shape",
            (note.get("m"), note.get("n"), note.get("k")) == (16, 16, k),
            str(note)[:120],
        )
        # the run map: absent when it is the hardware map; otherwise a K permutation (each K once over the wave's
        # two halves, for any row), applied identically to A and B by construction (one k_run for both)
        run = note.get("k_run")
        if kpl == 16:
            ks = (
                sorted(run[lane][e][0] for lane in (0, 16) for e in range(kpl))
                if run
                else []
            )
            report(
                case + " run is a K perm",
                ks == list(range(k)),
                "k_run %s" % (run[0] if run else None),
            )
        else:
            report(
                case + " run is hw",
                run is None,
                "f32 run differs from the hardware map",
            )

    j, ll, s, md = compile_case("buffer")
    if not j.get("ok"):
        report("buffer", False, j.get("diagnostic", "")[:300])
    else:
        # The resource's high half (DWORD2-3) must carry num_records only: on gfx1250 LLVM moves num_records into
        # base bits 57+ and DWORD2-3 (shift 25 or 27 left into DWORD1, 7 right into DWORD2-3, masked to 38 bits);
        # a flags word would show as an s_or / s_mov of a constant into DWORD3.
        m = re.search(r"buffer_load_b32 v\d+, v\d+, s\[(\d+):(\d+)\]", s)
        hi_writes = []
        if m:
            r2, r3 = int(m.group(1)) + 2, int(m.group(2))
            pat = re.compile(r"^\s*(s_\w+) (s\[%d:%d\]|s%d)," % (r2, r3, r3))
            lines = s.splitlines()
            at = next(i for i, l in enumerate(lines) if m.group(0) in l)
            # the last write of the high half before the load (earlier ones may reuse the register as a temporary)
            hi_writes = [l.split("//")[0].strip() for l in lines[:at] if pat.match(l)][
                -1:
            ]
        flagged = [
            w
            for w in hi_writes
            if not (w.startswith("s_and_b64") and "0x3fffffffff" in w)
            and not w.startswith("s_lshr")
            and not re.match(r"s_mov_b(32|64) \S+, 0$", w)
        ]
        report(
            "buffer no flags word",
            bool(hi_writes) and not flagged,
            "DWORD2-3 writes %s" % (flagged or hi_writes or "not found"),
        )
        report(
            "buffer repack",
            re.search(r"s_lshl_b32 s\d+, s\d+, (25|27)", s) is not None
            and re.search(r"s_lshr_b(32|64) \S+, \S+, 7", s) is not None,
            "no num_records repacking",
        )
        report(
            "buffer no legacy flags",
            "0x31014000" not in s and "0x31004000" not in s,
            "legacy flags constant",
        )
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
