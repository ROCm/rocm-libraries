#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A kernel's scheduler strategy (jitkc.fn_attr("amdgpu-sched-strategy", s)) reaches the kernel and its noinline
device functions; without one, or with s = "max-occupancy" (LLVM's own default), no function carries the attribute,
so the code is what LLVM gives without it. Checked in the optimized LLVM module of a probe kernel on every table
target.

  check_sched_strategy_attr.py BUILD gfx906,gfx908,...      (the table targets, JITKC_TARGETS)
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
        "name": "schedprobe",
        "params": [
            {"name": "p", "type": "ptr<f32,global>", "noalias": True},
            {"name": "flag", "type": "ptr<i32,global>", "noalias": True},
        ],
        "launch": {"workgroup": ["64"], "grid": ["1"]},
    }
)


def kernel(attr):
    """The probe: a noinline device function and the kernel that calls it; @p attr a kernel strategy or None."""
    head = 'jitkc.fn_attr("amdgpu-sched-strategy", "%s")\n  ' % attr if attr else ""
    return (
        """kernel: schedprobe
language: jkl
code:
  %slocal twice = jitkc.func{name = "twice", params = {"f32"}, results = {"f32"}, inline = false,
    body = function(x) return x * 2.0 end}
  local i = jitkc.global_id(0)
  p[i] = twice(p[i]) + 1.0
  flag[0] = 1
"""
        % head
    )


def strategies(ll):
    """{function name: its amdgpu-sched-strategy or None} of the module's defined functions."""
    groups = dict(re.findall(r"^attributes #(\d+) = \{(.*)\}$", ll, re.M))
    out = {}
    for name, refs in re.findall(
        r"^define [^@]*@([\w.$]+)\([^)]*\)([^{]*)\{", ll, re.M
    ):
        val = None
        for g in re.findall(r"#(\d+)", refs):
            m = re.search(r'"amdgpu-sched-strategy"="([^"]*)"', groups.get(g, ""))
            if m:
                val = m.group(1)
        out[name] = val
    return out


def compiled(api, attr, target):
    k = api.load_text(DESC, kernel(attr))
    try:
        return strategies(k.compile(k.knobs({}), target, emit=("llvm",)).text("llvm"))
    except capi.JitkcError as e:
        check(False, "%s: probe (kernel strategy %s) compiles (%s)" % (target, attr, e))
        return None


def main():
    build, targets = sys.argv[1], [t for t in sys.argv[2].split(",") if t]
    api = capi.Api(build)
    for t in targets:
        for attr, want in (
            (None, None),
            ("max-occupancy", None),
            ("max-ilp", "max-ilp"),
            ("iterative-maxocc", "iterative-maxocc"),
        ):
            got = compiled(api, attr, t)
            if got is None:
                continue
            check(
                len(got) == 2 and all(v == want for v in got.values()),
                "%s: kernel strategy %s, functions carry %s" % (t, attr, got),
            )
    # an unknown strategy is a diagnostic
    try:
        k = api.load_text(DESC, kernel("banana"))
        k.compile(k.knobs({}), "gfx1151")
        check(False, "strategy 'banana' is refused")
    except capi.JitkcError as e:
        check(
            "not allowed" in str(e), "strategy 'banana' is refused (%s)" % str(e)[:120]
        )
    if FAILS:
        print("%d failure(s)" % len(FAILS))
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
