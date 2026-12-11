#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The register-file target facts (vgpr_file, vgpr_granule, max_waves, agpr, sgpr_full_occupancy) against the
occupancy LLVM reports.

- recorded: the waves per SIMD that clang 23 (TheRock 10.3.0a20261121) reported for a kernel clobbering N VGPRs,
  and the .sgpr_count / waves for N clobbered SGPRs, per target family (inline-asm clobber probe, workgroup bound
  256); the facts' formula must reproduce every recorded point;
- live (when a clang is given or found beside the ROCm in the build's CMakeCache): the same probe on every table
  target at a few points, so a compiler that changes the model fails here.

  check_target_regfile.py BUILD [--clang PATH]
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
from jitkc_run import capi  # noqa: E402

FAILS = []


def check(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


V = [24, 32, 40, 64, 72, 80, 96, 104, 120, 128, 144, 160, 168, 192, 216, 240, 256]
RECORDED_V = {
    "gfx906": [10, 8, 6, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    "gfx90a": [8, 8, 8, 8, 7, 6, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2],
    "gfx1102": [16, 16, 16, 16, 12, 12, 10, 9, 8, 8, 7, 6, 5, 5, 4, 4, 4],
    "gfx1151": [16, 16, 16, 16, 16, 16, 16, 12, 12, 10, 10, 9, 9, 8, 7, 6, 5],
}
FAMILY = {
    "gfx906": "gfx906",
    "gfx908": "gfx906",
    "gfx90a": "gfx90a",
    "gfx942": "gfx90a",
    "gfx950": "gfx90a",
    "gfx9-4-generic": "gfx90a",
    "gfx1030": "gfx1102",
    "gfx1036": "gfx1102",
    "gfx1100": "gfx1151",
    "gfx1102": "gfx1102",
    "gfx1150": "gfx1102",
    "gfx1151": "gfx1151",
    "gfx1152": "gfx1102",
    "gfx1153": "gfx1102",
    "gfx1200": "gfx1151",
    "gfx12-generic": "gfx1151",
    "gfx11-generic": "gfx1102",
    "gfx1250": "gfx1102",
}
# (code-object .sgpr_count, waves) with VGPRs at the minimum
RECORDED_S = {
    "gfx906": [(64, 10), (66, 8), (80, 8), (82, 7), (96, 7), (98, 6)],
    "gfx942": [(80, 8), (82, 7), (96, 7), (98, 6), (106, 6)],
}


def waves(f, v):
    g = f["vgpr_granule"]
    return min(f["max_waves"], f["vgpr_file"] // (-(-v // g) * g))


def sgpr_waves(f, s):
    """The SGPR side as LLVM reports it here: max_waves up to sgpr_full_occupancy, then one step per 16."""
    if s <= f["sgpr_full_occupancy"]:
        return f["max_waves"]
    return None  # the reduced steps are recorded, not modelled


def probe(clang, target, kind, n):
    regs = ",".join("~{%s%d}" % (kind, i) for i in range(n))
    ir = (
        'define amdgpu_kernel void @k() #0 {\n  call void asm sideeffect "", "%s"()\n  ret void\n}\n'
        'attributes #0 = { "amdgpu-flat-work-group-size"="1,256" }\n' % regs
    )
    r = subprocess.run(
        [
            clang,
            "-x",
            "ir",
            "-target",
            "amdgcn-amd-amdhsa",
            "-mcpu=" + target,
            "-O1",
            "-S",
            "-o",
            "-",
            "-",
        ],
        input=ir,
        capture_output=True,
        text=True,
    )
    m = re.search(r"; Occupancy: (\d+)", r.stdout)
    c = re.search(r"\.sgpr_count:\s+(\d+)", r.stdout)
    return (int(m.group(1)) if m else None), (int(c.group(1)) if c else None)


def find_clang(build):
    cache = os.path.join(build, "CMakeCache.txt")
    if os.path.exists(cache):
        m = re.search(r"^ROCM_PATH:PATH=(.*)$", open(cache).read(), re.M)
        if m:
            p = os.path.join(m.group(1), "lib", "llvm", "bin", "clang")
            if os.path.exists(p):
                return p
    return None


def main():
    build = sys.argv[1]
    clang = (
        sys.argv[sys.argv.index("--clang") + 1]
        if "--clang" in sys.argv
        else find_clang(build)
    )
    api = capi.Api(build)
    try:
        for t, fam in sorted(FAMILY.items()):
            f = api.target_facts(t)
            got = [waves(f, v) for v in V]
            check(
                got == RECORDED_V[fam],
                "%s: VGPR occupancy from the facts matches LLVM's (%s)" % (t, fam),
            )
        for t, pts in RECORDED_S.items():
            f = api.target_facts(t)
            ok = all(
                (s <= f["sgpr_full_occupancy"]) == (w == f["max_waves"]) for s, w in pts
            )
            check(
                ok,
                "%s: sgpr_full_occupancy %d separates full and reduced occupancy"
                % (t, f["sgpr_full_occupancy"]),
            )
        f = api.target_facts("gfx908")
        check(
            f["agpr"] == "separate"
            and api.target_facts("gfx942")["agpr"] == "unified"
            and api.target_facts("gfx1151")["agpr"] == "none",
            "agpr: separate / unified / none",
        )
        # occupancy as a descriptor constraint: 200 registers give 2 waves on CDNA3, 7 on gfx1151
        desc = json.dumps(
            {
                "schema": "jitkc.descriptor/v0",
                "name": "occ",
                "params": [{"name": "out", "type": "ptr<i32,global>"}],
                "constraints": [
                    "target.vgpr_file / align_up(200, target.vgpr_granule) >= 4"
                ],
                "launch": {"workgroup": ["64"], "grid": ["1"]},
            }
        )
        k = api.load_text(desc, "kernel: occ\nlanguage: jkl\ncode:\n  out[0] = 1\n")
        verdict = {}
        for t in ("gfx942", "gfx1151"):
            try:
                k.check(k.knobs({}), t)
                verdict[t] = True
            except capi.JitkcError:
                verdict[t] = False
        check(
            verdict == {"gfx942": False, "gfx1151": True},
            "an occupancy constraint over the facts: %s" % verdict,
        )
        if clang is None:
            print("SKIP live LLVM probe (no clang found; pass --clang)")
        else:
            for t in sorted(FAMILY):
                f = api.target_facts(t)
                pts = [24, 72, 104, 168, 256]
                live = [probe(clang, t, "v", v)[0] for v in pts]
                check(
                    live == [waves(f, v) for v in pts],
                    "%s: live LLVM VGPR occupancy %s" % (t, live),
                )
                w, c = probe(clang, t, "s", 40)
                check(
                    w == f["max_waves"] and c <= f["sgpr_full_occupancy"],
                    "%s: few SGPRs (.sgpr_count %s) keep %d waves"
                    % (t, c, f["max_waves"]),
                )
    finally:
        api.close()
    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
