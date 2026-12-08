#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runs a command on an emulated GPU (rocjitsu, through TheRock's `mirage`), never on a real one.

  emu_run.py [--profile mi450x] [--threads N] [--mirage PATH] -- <command> [args...]

The command runs in a mirage session of the profile (mi450x: gfx1250, functional mode). Its HIP runtime talks to
rocjitsu's emulated KFD; results are labelled EMULATED, never hardware-verified. The exit code is the command's,
except that a race or wait-counter report from the emulator turns a passing run into exit 1. Exit 77 (skipped)
passes through.

Never the real GPU:
  - HSA_ENABLE_DXG_DETECTION=0, so ROCr does not take the WSL path to the host GPU (/dev/dxg);
  - ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES are removed (they would hide the emulated
    device too);
  - where a real GPU device node exists (/dev/kfd, /dev/dxg), the command runs in a private user and mount
    namespace with those nodes replaced by an empty file and /dev/dri by an empty directory. Without unshare(1)
    or user namespaces it refuses to run.
jitkc-tools run does not take the GPU lock (JITKC_GPU_LOCK_HELD): the emulated device is the run's own. The
command sees JITKC_EMULATED=<profile>.

Environment: JITKC_EMU_PROFILE, JITKC_EMU_THREADS (the emulator's CPU threads, default 2; 0 = all),
JITKC_EMU_ARGS (more `mirage run` options, e.g. "--wait-checking all --plugin race"), JITKC_MIRAGE (the mirage
program; else PATH, then $ROCM_PATH/bin). The emulator reserves large virtual ranges: cap memory with
`ulimit -d`, not `ulimit -v`.
"""
import argparse
import os
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading

REAL_NODES = ("/dev/kfd", "/dev/dxg")
# Emulator reports that fail a run whose command passed: race reports (--plugin race), wait-counter violations
# (wait checking, on by default; "--wait-checking all" adds gfx1250's XCNT) and emulator errors. The emulator is
# functional: a load's data is there at once, so a missing wait gives right results and only this report.
CHECK_REPORT = re.compile(r"^(RACE kernel=|\[rj warn\] memory-wait:|\[rj error\])")
# Known-benign emulator noise, not a check report.
BENIGN = re.compile(r"SET_EVENT_MISS")


def find_mirage(given):
    for cand in (given, os.environ.get("JITKC_MIRAGE")):
        if cand:
            return cand
    found = shutil.which("mirage")
    if found:
        return found
    rocm = os.environ.get("ROCM_PATH")
    if rocm and os.path.exists(os.path.join(rocm, "bin", "mirage")):
        return os.path.join(rocm, "bin", "mirage")
    sys.exit("emu_run.py: no mirage (set JITKC_MIRAGE, or put TheRock's bin on PATH)")


def guard_prefix():
    """The command prefix that hides real GPU device nodes, or [] when the machine has none."""
    present = [d for d in REAL_NODES if os.path.exists(d)]
    if not present:
        return []
    if not shutil.which("unshare"):
        sys.exit(
            "emu_run.py: %s present and no unshare(1) to hide it; refusing to run"
            % " ".join(present)
        )
    script = (
        'set -e; c=$(mktemp); for d in %s; do mount --bind "$c" "$d"; done; '
        '[ -d /dev/dri ] && mount -t tmpfs none /dev/dri; exec "$@"' % " ".join(present)
    )
    probe = subprocess.run(
        [
            "unshare",
            "-rm",
            "--propagation",
            "private",
            "sh",
            "-c",
            script,
            "guard",
            "true",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        sys.exit(
            "emu_run.py: %s present and it cannot be hidden (unshare: %s); refusing to run"
            % (" ".join(present), probe.stderr.strip()[-300:])
        )
    return ["unshare", "-rm", "--propagation", "private", "sh", "-c", script, "guard"]


def child_env(profile):
    env = dict(os.environ)
    for k in (
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        env.pop(k, None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["JITKC_EMULATED"] = profile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from jitkc_run import lock

    env["JITKC_GPU_LOCK_HELD"] = lock.DEFAULT
    rt = env.get("XDG_RUNTIME_DIR")
    if not rt or not os.access(rt, os.W_OK):
        # mirage keeps its session state there; batch jobs often have none.
        env["XDG_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="jitkc-emu-xdg-")
    return env


def pump(src, dst, reports):
    for line in iter(src.readline, b""):
        dst.buffer.write(line)
        dst.flush()
        text = line.decode("utf-8", "replace")
        if CHECK_REPORT.search(text) and not BENIGN.search(text):
            reports.append(text.rstrip())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", default=os.environ.get("JITKC_EMU_PROFILE", "mi450x"))
    ap.add_argument("--threads", default=os.environ.get("JITKC_EMU_THREADS", "2"))
    ap.add_argument("--mirage")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("no command")
    soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    if soft != resource.RLIM_INFINITY and soft < (1 << 40):
        print(
            "emu_run.py: warning: ulimit -v %d KiB; the emulated runtime's address-space reservations may fail "
            "(cap memory with ulimit -d)" % (soft // 1024),
            file=sys.stderr,
        )
    full = guard_prefix() + [
        find_mirage(a.mirage),
        "run",
        "--profile",
        a.profile,
        "--cpu-thread-budget",
        str(a.threads),
    ]
    full += shlex.split(os.environ.get("JITKC_EMU_ARGS", "")) + ["--"] + cmd
    sys.stdout.flush()
    env = child_env(a.profile)
    own_rt = env["XDG_RUNTIME_DIR"] != os.environ.get("XDG_RUNTIME_DIR")
    p = subprocess.Popen(full, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    reports = []
    threads = [
        threading.Thread(target=pump, args=(p.stdout, sys.stdout, reports)),
        threading.Thread(target=pump, args=(p.stderr, sys.stderr, reports)),
    ]
    for t in threads:
        t.start()
    rc = p.wait()
    for t in threads:
        t.join()
    if reports and rc == 0:
        print(
            "emu_run.py: FAIL: %d emulator check report(s), first: %s"
            % (len(reports), reports[0]),
            file=sys.stderr,
        )
        rc = 1
    if own_rt:
        shutil.rmtree(env["XDG_RUNTIME_DIR"], ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
