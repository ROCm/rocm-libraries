#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Device loop exits (jitkc.while_, jitkc.break_, jitkc.continue_): every construct of tests/ctl/ctl.jitkc compiled
with jitkc. Each positive case compiles on every target in the target table; selected cases assert the BIR, the
LLVM IR before O3 (block layout) and the ISA (scalar branches for uniform loops, exec masking for divergent ones);
each bad_* case must be refused with its diagnostic. CPU only.

  python3 tests/ctl/check_ctl.py <build-dir>
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "ctl.jitkcd.json")

# Cases that compile on every target.
POSITIVE = [
    "while_uniform",
    "while_divergent",
    "while_plain",
    "while_zero",
    "for_break",
    "for_continue",
    "nested",
    "if_exit",
    "persistent",
    "search",
    "func_loop",
    "order_default",
    "order_program",
    "barrier_uniform",
]

# (case, target, expected): {"bir": [...], "s": [...], "not_s": [...]} for a compile that must succeed, or
# {"diag": [...]} for one that must be refused with a diagnostic containing every string.
CASES = [
    (
        "while_uniform",
        "gfx1151",
        {
            "bir": ["while ", "continue ", "break "],
            "s": ["s_cbranch_scc"],
            "not_s": ["saveexec", "exec_lo, exec_lo"],
        },
    ),
    (
        "while_uniform",
        "gfx942",
        {"s": ["s_cbranch_scc"], "not_s": ["saveexec", "exec, exec"]},
    ),
    (
        "while_uniform",
        "gfx950",
        {"s": ["s_cbranch_scc"], "not_s": ["saveexec", "exec, exec"]},
    ),
    # a lane-dependent trip count: the loop runs under an exec mask and leaves when no lane is active
    (
        "while_divergent",
        "gfx1151",
        {"s": ["s_and_not1_b32 exec_lo, exec_lo", "s_cbranch_execnz"]},
    ),
    (
        "while_divergent",
        "gfx942",
        {"s": ["s_andn2_b64 exec, exec", "s_cbranch_execnz"]},
    ),
    (
        "while_divergent",
        "gfx950",
        {"s": ["s_andn2_b64 exec, exec", "s_cbranch_execnz"]},
    ),
    # a tile index broadcast through LDS and made uniform: the loop test is a scalar branch around the barriers
    (
        "barrier_uniform",
        "gfx1151",
        {"s": ["s_barrier", "v_readfirstlane_b32", "s_cbranch_scc"]},
    ),
    (
        "barrier_uniform",
        "gfx942",
        {"s": ["s_barrier", "v_readfirstlane_b32", "s_cbranch_scc"]},
    ),
    ("nested", "gfx942", {"bir": ["while ", "break ", "continue "]}),
    ("func_loop", "gfx1151", {"bir": ["func @first_ge", "break "]}),
    (
        "bad_break_outside",
        "gfx1151",
        {"diag": ["ctl.jitkc:", "jitkc.break_ outside a device loop"]},
    ),
    (
        "bad_continue_outside",
        "gfx1151",
        {"diag": ["jitkc.continue_ outside a device loop"]},
    ),
    (
        "bad_break_func",
        "gfx1151",
        {
            "diag": [
                "inside a jitkc.func body outside any loop of its own",
                "cannot leave a device function",
            ]
        },
    ),
    (
        "bad_break_repeat",
        "gfx1151",
        {"diag": ["inside a jitkc.repeat_until body", "use jitkc.while_"]},
    ),
    ("bad_break_cond", "gfx1151", {"diag": ["inside a jitkc.while_ condition"]}),
    (
        "bad_break_count",
        "gfx1151",
        {
            "diag": [
                "jitkc.break_ passes 1 value(s) but the for_ loop at ctl.jitkc:",
                "carries 2",
            ]
        },
    ),
    (
        "bad_continue_type",
        "gfx1151",
        {
            "diag": [
                "jitkc.continue_: value #1 is f32 (built at ctl.jitkc:",
                "the while_ loop at ctl.jitkc:",
                "carries i32",
            ]
        },
    ),
    (
        "bad_while_count",
        "gfx1151",
        {
            "diag": [
                "while: the body returns 1 value(s) but the loop carries 2",
                "(loop body: ctl.jitkc:",
            ]
        },
    ),
    (
        "bad_while_type",
        "gfx1151",
        {"diag": ["while: carried value #1 is i32", "the body returns f32"]},
    ),
    (
        "bad_cond_type",
        "gfx1151",
        {
            "diag": [
                "the condition must be an i1 device value, got i32",
                "(loop condition: ctl.jitkc:",
            ]
        },
    ),
    (
        "bad_cond_count",
        "gfx1151",
        {"diag": ["the condition must return exactly one value"]},
    ),
    (
        "bad_after_break",
        "gfx1151",
        {"diag": ["code after jitkc.break_ (at ctl.jitkc:", "is unreachable"]},
    ),
    (
        "bad_exit_returns",
        "gfx1151",
        {
            "diag": [
                "for: the body ends in jitkc.continue_ (at ctl.jitkc:",
                "returns nothing",
            ]
        },
    ),
    (
        "bad_if_exit_returns",
        "gfx1151",
        {"diag": ["jitkc.if_: the then body ends in jitkc.break_", "returns nothing"]},
    ),
    (
        "bad_while_args",
        "gfx1151",
        {"diag": ["jitkc.while_: expected (cond_fn, body_fn)"]},
    ),
    (
        "bad_break_value",
        "gfx1151",
        {"diag": ["jitkc.break_: value #1 is a string, not a device value"]},
    ),
    (
        "bad_if_exit_number",
        "gfx1151",
        {
            "diag": [
                "result #1 is a number, not a device value",
                "the other body ends in jitkc.break_",
            ]
        },
    ),
]

# Block layout (LLVM IR as jitkc emits it, before O3): the default layout creates a loop's latch and exit blocks
# before the body's blocks; jitkc.block_order("program") moves them after the body.
LAYOUT = [
    ("order_default", ["for.latch", "for.exit", "if.then"], ["while.exit", "if.then3"]),
    ("order_program", ["if.then", "for.latch", "for.exit"], ["if.then3", "while.exit"]),
]


def targets():
    text = open(os.path.join(ROOT, "src", "desc", "descriptor.cpp")).read()
    return sorted(set(re.findall(r"\{\.name=\"(gfx[^\"]+)\"", text)))


def labels(ll):
    return [m.group(1) for m in re.finditer(r"^([\w.]+):", ll, re.M)]


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp(prefix="jitkc-ctl-")
    bad = 0

    def compile_case(case, target, emit="bir,llvm,isa", pre_opt=False):
        out = os.path.join(tmp, "%s.%s%s" % (case, target, ".pre" if pre_opt else ""))
        env = dict(os.environ, JITKC_LLVM_PREOPT="1") if pre_opt else None
        p = subprocess.run(
            [
                jitkc_ctypes.jitkc_path(build),
                "compile",
                DESC,
                "--target",
                target,
                "--knob",
                "case=" + case,
                "--emit",
                emit,
                "-o",
                out,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        j = json.loads(p.stdout)
        read = lambda ext: (
            open(out + ext).read() if j.get("ok") and os.path.exists(out + ext) else ""
        )
        return j, read(".bir"), read(".ll"), read(".s")

    # Every positive case on every target.
    for case in POSITIVE:
        failed = []
        for t in targets():
            j, _, _, _ = compile_case(case, t, emit="isa")
            if not j.get("ok"):
                failed.append("%s: %s" % (t, j.get("diagnostic", "")[:200]))
        bad += bool(failed)
        print(
            "%-20s %-8s %s%s"
            % (
                case,
                "all",
                "PASS" if not failed else "FAIL",
                "" if not failed else "  " + "; ".join(failed[:3]),
            )
        )

    for case, target, exp in CASES:
        j, bir, _, s = compile_case(case, target)
        if "diag" in exp:
            d = j.get("diagnostic", "")
            ok = j.get("ok") is False and all(n in d for n in exp["diag"])
            detail = d[:300]
        else:
            miss = [n for n in exp.get("bir", []) if n not in bir] + [
                n for n in exp.get("s", []) if n not in s
            ]
            extra = [n for n in exp.get("not_s", []) if n in s]
            ok = j.get("ok") is True and not miss and not extra
            detail = (
                j.get("diagnostic", "")[:300]
                if not j.get("ok")
                else "missing %s; unexpected %s" % (miss, extra)
            )
        bad += not ok
        print(
            "%-20s %-8s %s%s"
            % (case, target, "PASS" if ok else "FAIL", "" if ok else "  " + detail)
        )

    for case, for_order, while_order in LAYOUT:
        j, _, ll, _ = compile_case(case, "gfx1151", emit="llvm", pre_opt=True)
        ls = labels(ll)
        ok = j.get("ok") is True
        for order in (for_order, while_order):
            ok = (
                ok
                and all(n in ls for n in order)
                and [ls.index(n) for n in order] == sorted(ls.index(n) for n in order)
            )
        bad += not ok
        print(
            "%-20s %-8s %s%s"
            % (
                "layout " + case,
                "gfx1151",
                "PASS" if ok else "FAIL",
                "" if ok else "  labels %s" % ls,
            )
        )
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
