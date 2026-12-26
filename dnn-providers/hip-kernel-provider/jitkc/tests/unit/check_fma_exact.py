#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc.fma is exactly one rounding per call on every target: the backend never fuses two of them further.

A chain of jitkc.fma over f16-extended operands, fma(ext a.lo, ext b.lo, fma(ext a.hi, ext b.hi, c)), is the pattern
LLVM's AMDGPU fdot2 combine folds into v_dot2c_f32_f16 when the calls carry `contract` (gfx942 / gfx950, not gfx90a):
other bits per target family. jitkc emits llvm.fma without `contract`, outside any fast_math scope and inside a
"contract" one, so the listing (the shipped code) has no v_dot2 on any target; an explicit llvm.amdgcn.fdot2 still
gives one where the target has it.

  check_fma_exact.py BUILD
"""
import json
import os
import re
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
        "name": "fmachain",
        "params": [
            {"name": "a", "type": "ptr<i32,global>", "noalias": True, "readonly": True},
            {"name": "b", "type": "ptr<i32,global>", "noalias": True, "readonly": True},
            {"name": "out", "type": "ptr<f32,global>", "noalias": True},
        ],
        "knobs": [
            {
                "name": "scope",
                "type": "enum",
                "values": ["none", "contract", "dot2"],
                "default": "none",
            }
        ],
        "launch": {"workgroup": ["64"], "grid": ["1"]},
    }
)
# eight f16 pairs a lane, each accumulated as two FMAs of the extended halves (the fdot2 combine's pattern), or (dot2)
# one explicit llvm.amdgcn.fdot2 each
KERNEL = """kernel: fmachain
language: jkl
code:
  local i = jitkc.global_id(0)
  local function body()
    local c = jitkc.const("f32", 0.0)
    for q = 0, 7 do
      local x = a[i * 8 + q]:bitcast("vec<f16,2>")
      local y = b[i * 8 + q]:bitcast("vec<f16,2>")
      if knob.scope == "dot2" then
        c = jitkc.intrinsic("llvm.amdgcn.fdot2", "f32", x, y, c, false)
      else
        c = jitkc.fma(x:extract(1):cast("f32"), y:extract(1):cast("f32"), c)
        c = jitkc.fma(x:extract(0):cast("f32"), y:extract(0):cast("f32"), c)
      end
    end
    return c
  end
  local c
  if knob.scope == "contract" then c = jitkc.fast_math("contract", body) else c = body() end
  out[i] = c
"""
DOT2 = re.compile(r"\bv_dot2c?_f32_f16")
TARGETS = ("gfx90a", "gfx942", "gfx950", "gfx1151", "gfx1201")


def main():
    api = capi.Api(sys.argv[1])
    k = api.load_text(DESC, KERNEL)
    for t in TARGETS:
        for scope in ("none", "contract"):
            art = k.compile(k.knobs({"scope": scope}), t, emit=("isa", "llvm"))
            isa, ll = art.text("isa"), art.text("llvm")
            fmas = re.findall(r"call ([a-z ]*)float @llvm\.fma\.f32", ll)
            check(
                fmas and not any("contract" in f for f in fmas),
                "%s %s: %d llvm.fma calls, none with contract" % (t, scope, len(fmas)),
            )
            n = len(DOT2.findall(isa))
            check(
                n == 0, "%s %s: no v_dot2 from the FMA chain (found %d)" % (t, scope, n)
            )
    # an explicit fdot2 still selects the instruction where the target has it
    for t in ("gfx942", "gfx950"):
        isa = k.compile(k.knobs({"scope": "dot2"}), t, emit=("isa",)).text("isa")
        check(
            len(DOT2.findall(isa)) > 0,
            "%s dot2: an explicit llvm.amdgcn.fdot2 gives v_dot2" % t,
        )
    if FAILS:
        print("%d failure(s)" % len(FAILS))
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
