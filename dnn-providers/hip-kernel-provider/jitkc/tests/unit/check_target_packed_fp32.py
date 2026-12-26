#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""target.has_packed_fp32 against LLVM, on every table target.

LLVM's packed-fp32-ops subtarget feature decides whether an llvm.fma.v2f32 selects to one v_pk_fma_f32. A probe
kernel does exactly that (a vec<f32,2> jitkc.fma on loaded values), compiled through jitkc for every target;
its ISA listing (the shipped code) has v_pk_fma_f32 exactly where the fact is true. The fact is also checked
as a descriptor constraint and from kernel code (target.has_packed_fp32).

  check_target_packed_fp32.py BUILD gfx906,gfx908,...      (the table targets, JITKC_TARGETS)
"""
import json
import os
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


DESC = json.dumps(
    {
        "schema": "jitkc.descriptor/v0",
        "name": "pkprobe",
        "params": [
            {"name": "p", "type": "ptr<f32,global>", "noalias": True},
            {"name": "flag", "type": "ptr<i32,global>", "noalias": True},
        ],
        "launch": {"workgroup": ["64"], "grid": ["1"]},
    }
)
# one packed FMA of loaded values, and the fact as the kernel sees it
KERNEL = """kernel: pkprobe
language: jkl
code:
  local i = jitkc.global_id(0) * 6
  local a = p:load(i, "vec<f32,2>")
  local b = p:load(i + 2, "vec<f32,2>")
  local c = p:load(i + 4, "vec<f32,2>")
  local r = jitkc.fma(a, b, c)
  p[i] = r:extract(0)
  p[i + 1] = r:extract(1)
  flag[0] = target.has_packed_fp32 and 1 or 0
"""


def main():
    build, targets = sys.argv[1], [t for t in sys.argv[2].split(",") if t]
    api = capi.Api(build)
    k = api.load_text(DESC, KERNEL)
    seen = {}
    for t in targets:
        f = api.target_facts(t)
        fact = bool(f and f.get("has_packed_fp32"))
        try:
            art = k.compile(k.knobs({}), t, emit=("isa",))
        except capi.JitkcError as e:
            check(False, "%s: probe compiles (%s)" % (t, e))
            continue
        isa = art.text("isa")
        has = "v_pk_fma_f32" in isa
        seen[t] = has
        check(
            has == fact,
            "%s: has_packed_fp32 %s, LLVM selects v_pk_fma_f32: %s" % (t, fact, has),
        )
    check(
        any(seen.values()) and not all(seen.values()),
        "the probe separates the targets: %s" % seen,
    )
    # the fact in a descriptor constraint
    cdesc = json.loads(DESC)
    cdesc["constraints"] = ["target.has_packed_fp32"]
    kc = api.load_text(json.dumps(cdesc), KERNEL)
    verdict = {}
    for t in ("gfx90a", "gfx908", "gfx1250", "gfx1151"):
        try:
            kc.check(kc.knobs({}), t)
            verdict[t] = True
        except capi.JitkcError:
            verdict[t] = False
    check(
        verdict == {"gfx90a": True, "gfx908": False, "gfx1250": True, "gfx1151": False},
        "target.has_packed_fp32 as a constraint: %s" % verdict,
    )
    if FAILS:
        print("%d failure(s)" % len(FAILS))
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
