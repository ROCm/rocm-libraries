#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""comgr's environment is pinned in the compile worker (CPU only). comgr reads AMD_COMGR_* variables
that enable a disk cache, keep temporary files, add verbose log lines or time statistics, and redirect
its logs to stdout or a file. The worker's environment, built by the host (proc::workerEnvironment),
carries none of them from the host and sets AMD_COMGR_CACHE=0, so a host environment that sets them
changes nothing.

  python3 tests/robust/comgr_env.py <build-dir>

Compiles a few kernels through the C API and through jitkc, once in a plain environment and once with
every comgr variable set; the code objects must be byte-identical, every compile must succeed (an
intact protocol), and no cache, temporary, statistics or log file may appear.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)
import jitkc_ctypes  # noqa: E402

JOBS = [
    ("vadd/vadd.jitkcd.json", "gfx1151"),
    ("rownorm/rownorm.jitkcd.json", "gfx942"),
    ("rowsoftmax/rowsoftmax.jitkcd.json", "gfx11-generic"),
]

CHILD = r"""
import json, sys, hashlib
sys.path.insert(0, sys.argv[1])
import jitkc_ctypes as B
api = B.Api(sys.argv[2])
ctx = api.context()
out = []
for path, target in json.loads(sys.argv[3]):
    st, k, m = api.kernel_file(ctx, path)
    st, kn, m = api.knobs(k)
    api.lib.jitkcArtifactCacheClear()
    st, a, m = api.compile(ctx, k, kn, target)
    out.append([st, m, hashlib.sha256(api.code_object(a)).hexdigest() if st == 0 else None])
print("RESULT " + json.dumps(out))
"""


def compile_all(build, env, work):
    """[(status, diag, sha)] through the C API, then the same through jitkc."""
    jobs = [[os.path.join(ROOT, "tests", "kernels", p), t] for p, t in JOBS]
    r = subprocess.run(
        [sys.executable, "-I", "-c", CHILD, TOOLS, build, json.dumps(jobs)],
        env=env,
        cwd=work,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if r.returncode != 0 or not lines:
        return [
            [-1, "C API child failed: " + r.stdout[-500:] + r.stderr[-500:], None]
        ], r.stdout
    res = json.loads(lines[-1][len("RESULT ") :])
    for i, (path, target) in enumerate(jobs):
        o = os.path.join(work, "jitkc%d" % i)
        b = subprocess.run(
            [
                jitkc_ctypes.jitkc_path(build),
                "compile",
                path,
                "--target",
                target,
                "-o",
                o,
            ],
            env=env,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if b.returncode != 0:
            res.append(
                [b.returncode, "jitkc: " + b.stdout[-300:] + b.stderr[-300:], None]
            )
        else:
            res.append(
                [0, "", hashlib.sha256(open(o + ".co", "rb").read()).hexdigest()]
            )
    return res, r.stdout


def listing(d):
    out = []
    for root, dirs, files in os.walk(d):
        for f in dirs + files:
            out.append(os.path.relpath(os.path.join(root, f), d))
    return sorted(out)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    build = os.path.abspath(sys.argv[1])
    base = dict(os.environ)
    for k in list(base):
        if k.startswith("AMD_COMGR_") or k in ("LLVM_PATH", "JITKC_LLVM_ARGS"):
            del base[k]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="jitkc-comgr-env-") as top:
        clean_work, dirty_work = os.path.join(top, "clean"), os.path.join(top, "dirty")
        tmp, cache = os.path.join(top, "tmp"), os.path.join(top, "cache")
        for d in (clean_work, dirty_work, tmp, cache):
            os.makedirs(d)
        clean, _ = compile_all(build, base, clean_work)
        dirty_env = dict(base)
        dirty_env.update(
            {
                "AMD_COMGR_SAVE_TEMPS": "1",
                "AMD_COMGR_SAVE_LLVM_TEMPS": "1",
                "AMD_COMGR_EMIT_VERBOSE_LOGS": "1",
                "AMD_COMGR_REDIRECT_LOGS": "stdout",
                "AMD_COMGR_TIME_STATISTICS": "1",
                "AMD_COMGR_CACHE": "1",
                "AMD_COMGR_CACHE_DIR": cache,
                "AMD_COMGR_USE_VFS": "0",
                "LLVM_PATH": os.path.join(top, "no-such-llvm"),
                "TMPDIR": tmp,
            }
        )
        dirty, stdout = compile_all(build, dirty_env, dirty_work)
        labels = ["C API %s %s" % j for j in JOBS] + ["jitkc  %s %s" % j for j in JOBS]
        for label, c, d in zip(labels, clean, dirty):
            ok = c[0] == 0 and d[0] == 0 and c[2] == d[2]
            print(
                "%-50s %s"
                % (label, "identical" if ok else "FAIL clean=%s dirty=%s" % (c, d))
            )
            bad += not ok
        if len(dirty) != len(labels) or len(clean) != len(labels):
            print("FAIL: missing results: clean %s dirty %s" % (clean, dirty))
            bad += 1
        for what, d in (("comgr cache directory", cache), ("TMPDIR", tmp)):
            left = listing(d)
            print(
                "%-50s %s"
                % (
                    what + " after the compiles",
                    "empty" if not left else "FAIL: " + ", ".join(left[:8]),
                )
            )
            bad += bool(left)
        extra = [f for f in listing(dirty_work) if not f.startswith("jitkc")]
        print(
            "%-50s %s"
            % (
                "working directory",
                "no comgr files" if not extra else "FAIL: " + ", ".join(extra[:8]),
            )
        )
        bad += bool(extra)
        if "Compilation Args" in stdout or "Driver Job Args" in stdout:
            print("FAIL: comgr log lines reached the host's stdout")
            bad += 1
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
