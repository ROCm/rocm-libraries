#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Size limits on the inputs a host reads (src/core/input_limits.h). CPU only.

Each limit, lowered with JITKC_INPUT_LIMITS (or the CLI's --input-limits), refuses its input with an
"input limit:" diagnostic naming the input, its size and the limit: the descriptor and kernel files, the kernel's
modules (each file, their number, their total), a fusion request file, the knob JSON and a hipdnn catalog file;
through the C API the failure class is JITKC_FAILURE_INPUT_LIMIT, also for a kernel loaded from memory. A
malformed setting is refused; the defaults leave every input of the tree alone.

JSON nesting is bounded too: a descriptor, fusion request, artifact metadata or knob JSON nested deeper than
64 levels (but within its size limit) is a diagnostic, not a stack overflow in the host. Each deep input runs
in a child process, so a crash fails the check instead of ending the test.

  python3 tests/robust/input_limits.py <build-dir>
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import jitkc_ctypes  # noqa: E402

VADD = os.path.join(ROOT, "tests", "kernels", "vadd", "vadd.jitkcd.json")
MOD = os.path.join(ROOT, "tests", "diagnostics", "mod.jitkcd.json")
MATH = os.path.join(ROOT, "tests", "std", "selftest", "math.jitkcd.json")
FUSION = os.path.join(ROOT, "tests", "lang", "relu.fusion.json")
LANG = os.path.join(ROOT, "tests", "lang", "lang.jitkcd.json")
ROWNORM = os.path.join(ROOT, "tests", "kernels", "rownorm", "rownorm.jitkcd.json")
JITKC_FAILURE_INPUT_LIMIT = 9
DEEP = 500000  # levels: about 1 MB of brackets, within every size limit, far past the stack


def deep(prefix, suffix, depth=DEEP):
    return prefix + "[" * depth + "]" * depth + suffix


def deep_child(build, case):
    """One deep input through the C API; prints the status and diagnostic. A crash ends the process."""
    lib = jitkc_ctypes.load(build)
    p = ctypes.c_void_p
    ctx, k, kn, d = p(), p(), p(), p()
    lib.jitkcContextCreate(None, ctypes.byref(ctx))
    if case == "descriptor":
        text = deep('{"schema": "jitkc.descriptor/v0", "name": "x", "params": ', "}")
        kern = open(os.path.join(os.path.dirname(VADD), "vadd.jitkc"), "rb").read()
        st = lib.jitkcKernelLoad(
            ctx, text.encode(), kern, ctypes.byref(k), ctypes.byref(d)
        )
    elif case == "metadata":
        text = deep(
            '{"schema": "jitkc.artifact/v0", "kernarg_size": 0, "knobs": {"k": ', "}}"
        )
        co = ctypes.create_string_buffer(b"\x01\x02\x03\x04", 4)
        st = lib.jitkcArtifactLoad(
            co, 4, text.encode(), ctypes.byref(k), ctypes.byref(d)
        )
    else:
        st = lib.jitkcKernelLoadFile(
            ctx,
            (ROWNORM if case == "fusion" else VADD).encode(),
            ctypes.byref(k),
            ctypes.byref(d),
        )
        if st != 0:
            print("load failed:", lib.jitkcDiagMessage(d))
            return 3
        lib.jitkcKnobsCreate(k, ctypes.byref(kn))
        if case == "knobs":
            text = deep('{"dtype": ', "}", 200000)
            st = lib.jitkcKnobsSetJson(kn, text.encode(), ctypes.byref(d))
        else:
            text = deep(
                '{"schema": "jitkc.fusion/v0", "params": [{"name": "a", "x": ', "}]}"
            )
            opts = jitkc_ctypes.CompileOptions(
                ctypes.sizeof(jitkc_ctypes.CompileOptions), 0, text.encode(), 0
            )
            key = ctypes.create_string_buffer(64)
            f = lib.jitkcCompileKey
            f.restype = ctypes.c_int
            f.argtypes = [
                p,
                p,
                p,
                ctypes.c_char_p,
                p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                p,
            ]
            st = f(ctx, k, kn, b"gfx942", ctypes.byref(opts), key, 64, ctypes.byref(d))
    print("status %d: %s" % (st, lib.jitkcDiagMessage(d).decode() if d.value else "-"))
    return 0


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--deep":
        return deep_child(os.path.abspath(sys.argv[2]), sys.argv[3])
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    cli = jitkc_ctypes.jitkc_path(build)
    bad = 0

    def check(what, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(
            "%-60s %s%s"
            % (what, "PASS" if ok else "FAIL", "" if ok else "  " + str(detail)[:600])
        )

    def run(args, limits=None, flag=False):
        env = dict(os.environ)
        env.pop("JITKC_INPUT_LIMITS", None)
        if limits and not flag:
            env["JITKC_INPUT_LIMITS"] = limits
        extra = ["--input-limits", limits] if limits and flag else []
        p = subprocess.run(
            [cli] + args + extra, capture_output=True, text=True, timeout=300, env=env
        )
        try:
            return p.returncode, json.loads(p.stdout), p.stderr
        except ValueError:
            return p.returncode, {}, p.stdout + p.stderr

    def refused(label, args, limits, needles, flag=False):
        rc, j, err = run(args, limits, flag)
        d = j.get("diagnostic", "")
        check(
            label,
            rc != 0
            and j.get("ok") is False
            and "input limit: " in d
            and all(n in d for n in needles),
            (rc, j, err),
        )

    tmp = tempfile.mkdtemp(prefix="jitkc-limits-")
    try:
        refused(
            "descriptor file over its limit",
            ["check", VADD, "--target", "gfx942"],
            "descriptor=100",
            [
                "descriptor " + VADD,
                "more than the limit of 100 on descriptor",
                "JITKC_INPUT_LIMITS=descriptor=",
            ],
        )
        refused(
            "descriptor file over its limit (--input-limits)",
            ["check", VADD, "--target", "gfx942"],
            "descriptor=100",
            ["more than the limit of 100 on descriptor"],
            flag=True,
        )
        refused(
            "kernel file over its limit",
            ["check", VADD, "--target", "gfx942"],
            "kernel=100",
            ["kernel file ", "more than the limit of 100 on kernel"],
        )
        refused(
            "module file over its limit",
            ["key", MOD, "--target", "gfx942"],
            "module=10",
            ["module file ", "more than the limit of 10 on module"],
        )
        refused(
            "too many modules",
            ["key", MATH, "--target", "gfx942"],
            "module_count=1",
            ["the number of modules the kernel imports", "on module_count"],
        )
        refused(
            "modules over their total limit",
            ["key", MATH, "--target", "gfx942"],
            "modules=2K",
            ["the modules the kernel imports", "on modules"],
        )
        refused(
            "fusion request file over its limit",
            [
                "compile",
                LANG,
                "--target",
                "gfx942",
                "--fusion",
                FUSION,
                "-o",
                os.path.join(tmp, "f"),
            ],
            "fusion=4",
            ["fusion file " + FUSION, "on fusion"],
        )
        refused(
            "knob JSON over its limit",
            ["check", VADD, "--target", "gfx942", "--knobs", '{"dtype": "f32"}'],
            "knobs=8",
            ["the knob JSON", "on knobs"],
        )
        # A copy of vadd with a hipdnn section and a per-arch catalog file.
        cat = os.path.join(tmp, "cat")
        os.makedirs(cat)
        shutil.copy(os.path.join(os.path.dirname(VADD), "vadd.jitkc"), cat)
        d = json.load(open(VADD))
        d.pop("op", None)
        d["hipdnn"] = {
            "engine": "test:vadd",
            "symbols": {
                s: "test.vadd." + s
                for s in ("graph_match", "kernel_match", "score", "dispatch")
            },
        }
        d["catalog"] = "vadd.catalog.json"
        json.dump(d, open(os.path.join(cat, "vadd.jitkcd.json"), "w", newline="\n"))
        json.dump(
            {
                "archs": {
                    "gfx942": [
                        {
                            "name": "v",
                            "priority": 0,
                            "knobs": {"dtype": "f32", "block": 256},
                        }
                    ]
                }
            },
            open(os.path.join(cat, "vadd.catalog.json"), "w", newline="\n"),
        )
        refused(
            "hipdnn catalog file over its limit",
            [
                "hipdnn",
                os.path.join(cat, "vadd.jitkcd.json"),
                "-o",
                os.path.join(tmp, "h"),
                "--arch",
                "gfx942",
            ],
            "catalog=10",
            ["catalog file ", "on catalog"],
        )

        for spec in ("bogus=1", "kernel=12Q"):
            p = subprocess.run(
                [cli, "check", VADD, "--target", "gfx942"],
                capture_output=True,
                text=True,
                timeout=60,
                env=dict(os.environ, JITKC_INPUT_LIMITS=spec),
            )
            check(
                "malformed JITKC_INPUT_LIMITS '%s' refused" % spec,
                p.returncode == 2 and "JITKC_INPUT_LIMITS" in p.stderr,
                (p.returncode, p.stderr),
            )
        rc, j, err = run(["check", VADD, "--target", "gfx942"])
        check(
            "the defaults leave a normal input alone",
            rc == 0 and j.get("ok") is True,
            (rc, j, err),
        )

        # Deep JSON within the size limits: a diagnostic, not a host stack overflow.
        for case in ("descriptor", "fusion", "metadata", "knobs"):
            p = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--deep", build, case],
                capture_output=True,
                text=True,
                timeout=300,
            )
            check(
                "deep JSON nesting: %s is a diagnostic" % case,
                p.returncode == 0
                and p.stdout.startswith("status ")
                and not p.stdout.startswith("status 0")
                and "nests deeper than 64 levels" in p.stdout,
                (p.returncode, p.stdout, p.stderr),
            )

        # The C API: the failure class, from a file and from memory.
        os.environ["JITKC_INPUT_LIMITS"] = "descriptor=100"
        api = jitkc_ctypes.load(build)
        lib = api.lib if hasattr(api, "lib") else api
        lib.jitkcDiagFailure.restype = ctypes.c_int
        lib.jitkcDiagFailure.argtypes = [ctypes.c_void_p]
        ctx = ctypes.c_void_p()
        lib.jitkcContextCreate(None, ctypes.byref(ctx))
        k = ctypes.c_void_p()
        d = ctypes.c_void_p()
        st = lib.jitkcKernelLoadFile(
            ctx, VADD.encode(), ctypes.byref(k), ctypes.byref(d)
        )
        check(
            "C API: a file over its limit has failure class input-limit",
            st != 0 and lib.jitkcDiagFailure(d) == JITKC_FAILURE_INPUT_LIMIT,
            (st, lib.jitkcDiagFailure(d)),
        )
        lib.jitkcDiagDestroy(d)
        d = ctypes.c_void_p()
        text = open(VADD, "rb").read()
        kern = open(os.path.join(os.path.dirname(VADD), "vadd.jitkc"), "rb").read()
        st = lib.jitkcKernelLoad(ctx, text, kern, ctypes.byref(k), ctypes.byref(d))
        msg = lib.jitkcDiagMessage(d)
        check(
            "C API: a descriptor from memory over its limit",
            st != 0
            and lib.jitkcDiagFailure(d) == JITKC_FAILURE_INPUT_LIMIT
            and b"the descriptor JSON" in msg,
            (st, msg),
        )
        lib.jitkcDiagDestroy(d)
        lib.jitkcContextDestroy(ctx)
        del os.environ["JITKC_INPUT_LIMITS"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
