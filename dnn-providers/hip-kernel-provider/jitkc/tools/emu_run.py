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
  - where /dev/dxg exists (WSL), or /dev/kfd exists and this process can open it (a real GPU is reachable), the
    command runs in a private user and mount namespace with those nodes replaced by an empty file and /dev/dri by
    an empty directory; without unshare(1) or user namespaces it refuses to run;
  - where /dev/kfd exists but cannot be opened (a CPU-only Slurm allocation: the device cgroup denies it), no
    real GPU is reachable: it runs without hiding and logs the failed open as the evidence.
`emu_run.py --self-check gfx1250` checks, in a session, that HIP sees exactly one gfx1250 device and that it is
rocjitsu's (its device files are rocjitsu memfds, none is /dev/kfd, /dev/dri or /dev/dxg); exit 1 otherwise. Run it before trusting a machine.
jitkc-tools run does not take the GPU lock (JITKC_GPU_LOCK_HELD): the emulated device is the run's own. The
command sees JITKC_EMULATED=<profile> and JITKC_TEST_CASES=emu (unless set): the device tests' emulator case
selection, every config class and edge path on fewer configs; JITKC_TEST_CASES=all runs the full lists.

Environment: JITKC_EMU_PROFILE, JITKC_EMU_THREADS (the emulator's CPU threads, default 2; 0 = all),
JITKC_EMU_TIMELOG (a directory: each command's output lines with their times),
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
import time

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


def kfd_denied():
    """Why this process cannot open /dev/kfd (the evidence), or None when it can: a real GPU is reachable."""
    try:
        fd = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
    except OSError as e:
        return "open(/dev/kfd) failed: %s" % e
    os.close(fd)
    return None


def guard_prefix():
    """The command prefix that keeps the command off real GPUs, or [] when there is none it could reach.

    /dev/dxg (WSL's path to the host GPU): always hidden (with HSA_ENABLE_DXG_DETECTION=0 as well).
    /dev/kfd: if this process cannot open it (a CPU-only Slurm allocation, whose device cgroup denies it), the run
    needs no hiding and the evidence is logged; if it can, the node is hidden or the run refused.
    """
    present = [d for d in REAL_NODES if os.path.exists(d)]
    if "/dev/kfd" in present and "/dev/dxg" not in present:
        why = kfd_denied()
        if why is not None:
            print(
                "emu_run.py: /dev/kfd present but not usable by this process (%s): no real GPU reachable; "
                "running on the emulator's KFD" % why,
                file=sys.stderr,
            )
            return []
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
    env["PYTHONUNBUFFERED"] = "1"
    # The device tests' emulator case selection: every config class, edge, NaN / Inf and large-index path, on fewer
    # configs and small shapes (conv_common_test.h emuCases()). JITKC_TEST_CASES=all runs the full lists.
    env.setdefault("JITKC_TEST_CASES", "emu")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from jitkc_run import lock

    env["JITKC_GPU_LOCK_HELD"] = lock.DEFAULT
    rt = env.get("XDG_RUNTIME_DIR")
    if not rt or not os.access(rt, os.W_OK):
        # mirage keeps its session state there; batch jobs often have none.
        env["XDG_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="jitkc-emu-xdg-")
    return env


def probe(arch):
    """Runs inside the session (--self-check): exit 0 only if HIP sees exactly one device, of arch, served by
    rocjitsu's emulated KFD (its device files are rocjitsu memfds, none a real GPU node).
    """
    import ctypes

    lib = None
    for name in (
        "libamdhip64.so",
        os.path.join(os.environ.get("ROCM_PATH", ""), "lib", "libamdhip64.so"),
    ):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        print("emu_run.py self-check: FAIL: libamdhip64.so not found")
        return 1
    n = ctypes.c_int(0)
    rc = lib.hipGetDeviceCount(ctypes.byref(n))
    # hipDeviceProp_t's layout varies by HIP version; its gcnArchName is the one "gfx..." string in it.
    props = ctypes.create_string_buffer(16384)
    getp = (
        getattr(lib, "hipGetDevicePropertiesR0600", None) or lib.hipGetDeviceProperties
    )
    prc = getp(props, 0) if n.value > 0 else -1
    m = re.search(rb"gfx[0-9a-z]+", props.raw)
    got = m.group(0).decode() if m else None
    # The runtime maps the KFD once it allocates device memory.
    ptr = ctypes.c_void_p()
    if n.value > 0 and lib.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(1 << 20)) == 0:
        lib.hipFree(ptr)
    # The runtime's device files are rocjitsu's memfds (rocjitsu_drm, rocjitsu_alloc_renderD128, ...); on a real
    # GPU they would be /dev/kfd and /dev/dri/renderD*.
    fds = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            fds.append(os.readlink("/proc/self/fd/" + fd))
        except OSError:
            pass
    real = sorted(
        {x for x in fds if x.startswith(("/dev/kfd", "/dev/dri", "/dev/dxg"))}
    )
    emu = sorted({x.split()[0] for x in fds if x.startswith("/memfd:rocjitsu")})
    kfd = emu if not real else []
    ok = rc == 0 and n.value == 1 and prc == 0 and got == arch and bool(kfd)
    print(
        "emu_run.py self-check: %s: devices %d (rc %d), arch %s (want %s), rocjitsu device files %s, real GPU files %s, pid %d"
        % (
            "PASS" if ok else "FAIL",
            n.value,
            rc,
            got,
            arch,
            " ".join(emu) or "none",
            " ".join(real) or "none",
            os.getpid(),
        )
    )
    return 0 if ok else 1


def inner(cmd):
    """Runs inside the session, before the command: refuse unless this process is in a mirage session with
    rocjitsu preloaded and the WSL GPU path off; then mark that the command started (the outer side requires the
    mark, so a session that never ran the command fails) and exec it."""
    with open("/proc/self/maps", encoding="utf-8") as f:
        preloaded = any(l.rstrip().endswith("/librocjitsu.so") for l in f)
    bad = []
    if not os.environ.get("MIRAGE_SESSION"):
        bad.append("no MIRAGE_SESSION")
    if not preloaded:
        bad.append("librocjitsu.so not loaded")
    if os.environ.get("HSA_ENABLE_DXG_DETECTION") != "0":
        bad.append("HSA_ENABLE_DXG_DETECTION is not 0")
    if bad:
        print(
            "emu_run.py: FAIL: not on the emulator (%s)" % ", ".join(bad),
            file=sys.stderr,
        )
        return 1
    with open(os.environ["JITKC_EMU_MARK"], "w", encoding="utf-8", newline="\n") as f:
        f.write("%s %d\n" % (os.environ["MIRAGE_SESSION"], os.getpid()))
    sys.stdout.flush()
    # Line-buffered output (stdout is a pipe here): an emulated test runs for hours, and one stopped at its
    # timeout must still show how far it got.
    if shutil.which("stdbuf"):
        cmd = ["stdbuf", "-oL", "-eL"] + cmd
    os.execvp(cmd[0], cmd)


def pump(src, dst, reports, timelog=None, t0=0.0):
    for line in iter(src.readline, b""):
        dst.buffer.write(line)
        dst.flush()
        text = line.decode("utf-8", "replace")
        if timelog is not None:
            timelog.write("%8.1f %s" % (time.monotonic() - t0, text))
            timelog.flush()
        if CHECK_REPORT.search(text) and not BENIGN.search(text):
            reports.append(text.rstrip())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", default=os.environ.get("JITKC_EMU_PROFILE", "mi450x"))
    ap.add_argument("--threads", default=os.environ.get("JITKC_EMU_THREADS", "2"))
    ap.add_argument("--mirage")
    ap.add_argument(
        "--self-check",
        metavar="ARCH",
        help="instead of a command: check that a session's HIP sees one ARCH device on rocjitsu's KFD",
    )
    ap.add_argument("--probe", metavar="ARCH", help=argparse.SUPPRESS)
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.probe:
        return probe(a.probe)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if a.self_check:
        cmd = [sys.executable, os.path.abspath(__file__), "--probe", a.self_check]
    if not cmd:
        ap.error("no command")
    if a.inner:
        return inner(cmd)
    me = os.path.abspath(__file__)
    # JITKC_EMU_TIMELOG=<dir>: every output line also goes to <dir>/<program>.log with its time since the start,
    # so a slow test shows which case takes the time (the test's own output is unchanged).
    name = os.path.basename(
        cmd[1]
        if os.path.basename(cmd[0]).startswith("python") and len(cmd) > 1
        else cmd[0]
    )
    cmd = [sys.executable, me, "--inner", "--"] + cmd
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
    mark_fd, mark = tempfile.mkstemp(prefix="jitkc-emu-mark-")
    os.close(mark_fd)
    os.unlink(mark)
    env["JITKC_EMU_MARK"] = mark
    p = subprocess.Popen(full, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    reports = []
    timelog = None
    if os.environ.get("JITKC_EMU_TIMELOG"):
        os.makedirs(os.environ["JITKC_EMU_TIMELOG"], exist_ok=True)
        timelog = open(
            os.path.join(os.environ["JITKC_EMU_TIMELOG"], name + ".log"),
            "a",
            encoding="utf-8",
            newline="\n",
        )
    t0 = time.monotonic()
    threads = [
        threading.Thread(
            target=pump, args=(p.stdout, sys.stdout, reports, timelog, t0)
        ),
        threading.Thread(
            target=pump, args=(p.stderr, sys.stderr, reports, timelog, t0)
        ),
    ]
    for t in threads:
        t.start()
    rc = p.wait()
    for t in threads:
        t.join()
    if timelog is not None:
        timelog.close()
    if reports and rc in (0, 77):
        # a report fails the run, also when the command exits 77 (skipped): it must not show as Skipped
        print(
            "emu_run.py: FAIL: %d emulator check report(s), first: %s"
            % (len(reports), reports[0]),
            file=sys.stderr,
        )
        rc = 1
    if not os.path.exists(mark):
        print(
            "emu_run.py: FAIL: the command never started inside an emulator session (exit %d)"
            % rc,
            file=sys.stderr,
        )
        rc = rc or 1
    else:
        os.unlink(mark)
    if own_rt:
        shutil.rmtree(env["XDG_RUNTIME_DIR"], ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
