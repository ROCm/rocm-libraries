#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LLVM option isolation (CPU only). LLVM's options are process-global and its C API cannot reset
them, so a compile worker exits after any compile that set options (jitkc.llvm_option, JITKC_LLVM_ARGS)
and the pool starts a fresh one. A compile must give the bytes it gives alone, whatever the worker
compiled before.

  python3 tests/robust/llvm_options.py <build-dir>

1. Control: kernel B alone, then B with A's options forced on (JITKC_LLVM_ARGS, in a separate
   process): the bytes must differ, so a leak of A's options into B would be visible. The content key
   must differ too (JITKC_LLVM_ARGS is part of the worker's toolchain identity).
2. In one pool of one worker: A (sets options), B, A, B, B. Every B must be byte-identical to B
   alone, every A to A alone; the pool must report a retired worker after each A and none after B.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(ROOT, "tools")

TARGET = "gfx11-generic"
# A: a test kernel that sets backend options (enable-post-misched=false, lsr-drop-solution=true,
# amdgpu-use-amdgpu-trackers=true on gfx11-generic).
A = ("llvm_opts/llvm_opts.jitkcd.json", '{"llvm_opts": "set"}')
A_ARGS = "-enable-post-misched=false -lsr-drop-solution=true -amdgpu-use-amdgpu-trackers=true"
# B: kernels that set no options and whose code those options change.
BS = [
    ("rownorm/rownorm.jitkcd.json", None),
    ("rowsoftmax/rowsoftmax.jitkcd.json", None),
]

CHILD = r"""
import json, sys, hashlib
sys.path.insert(0, sys.argv[1])
import jitkc_ctypes as B
api = B.Api(sys.argv[2])
ctx = api.context()
out = []
for path, knobs in json.loads(sys.argv[3]):
    st, k, m = api.kernel_file(ctx, path)
    assert st == 0, m
    st, kn, m = api.knobs(k, knobs)
    assert st == 0, m
    api.lib.jitkcArtifactCacheClear()
    st, a, m = api.compile(ctx, k, kn, sys.argv[4])
    out.append({"status": st, "diag": m, "sha": hashlib.sha256(api.code_object(a)).hexdigest() if st == 0 else None,
                "key": api.key(a) if st == 0 else None})
    stats = json.loads(api.lib.jitkcContextWorkerStatsJson(ctx).decode())
    out[-1]["retired"] = stats.get("retired")
    out[-1]["pids"] = stats.get("pids")
print(json.dumps(out))
"""


def run(build, jobs, extra_env=None):
    """Compiles jobs in order in a fresh process with one worker; returns one record per job."""
    env = dict(os.environ)
    env.pop("JITKC_LLVM_ARGS", None)
    env["JITKC_WORKER_POOL"] = "1"
    env.update(extra_env or {})
    jl = [[os.path.join(ROOT, "tests", "kernels", p), k] for p, k in jobs]
    r = subprocess.run(
        [sys.executable, "-I", "-c", CHILD, TOOLS, build, json.dumps(jl), TARGET],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    if r.returncode != 0:
        sys.exit("child failed:\n" + r.stdout + r.stderr)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    for (p, _), o in zip(jobs, out):
        if o["status"] != 0:
            sys.exit("%s on %s: status %d: %s" % (p, TARGET, o["status"], o["diag"]))
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    build = os.path.abspath(sys.argv[1])
    bad = 0
    alone = {}
    alone_key = {}
    for job in [A] + BS:
        o = run(build, [job])[0]
        alone[job] = o["sha"]
        alone_key[job] = o["key"]
    forced = run(build, BS, {"JITKC_LLVM_ARGS": A_ARGS})
    for job, o in zip(BS, forced):
        changed = o["sha"] != alone[job]
        print(
            "control  %-40s with A's options forced: %s"
            % (job[0], "bytes differ (a leak would show)" if changed else "SAME BYTES")
        )
        bad += not changed
        # The variable changes the bytes, so it must change the content key too (it is part of the
        # worker's toolchain identity): a key that claims default bytes would be served for them.
        key_changed = o["key"] != alone_key[job]
        print(
            "key      %-40s with JITKC_LLVM_ARGS: %s"
            % (job[0], "key differs" if key_changed else "SAME KEY  <-- FAIL")
        )
        bad += not key_changed

    seq = [A, BS[0], A, BS[1], BS[0], BS[1]]
    out = run(build, seq)
    retired_before = 0
    for i, (job, o) in enumerate(zip(seq, out)):
        same = o["sha"] == alone[job]
        retired = o["retired"] - retired_before
        retired_before = o["retired"]
        want_retired = 1 if job is A else 0
        ok = same and retired == want_retired
        print(
            "pool     %d %-40s %s, worker retired after it: %d%s"
            % (
                i,
                job[0] + (" " + job[1] if job[1] else ""),
                "identical to alone" if same else "DIFFERS from alone",
                retired,
                "" if ok else "  <-- FAIL",
            )
        )
        bad += not ok
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
