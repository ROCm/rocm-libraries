# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The shared GPU lock (/tmp/jitkc-gpu.lock, the same flock(2) lock `flock /tmp/jitkc-gpu.lock cmd` takes).

`jitkc-tools run` takes it itself, only after everything that can fail without a GPU has passed, and releases
it before comparing. If an ancestor process already holds it (someone ran `flock ... jitkc-tools run`), taking
it again would deadlock, so that case is detected through /proc/locks and the lock is treated as held.

Windows: the lock is <temp dir>/jitkc-gpu.lock, a byte-range lock on its first byte (msvcrt.locking), the lock
tools/gpu_lock.py takes; an ancestor holding it is recognised by gpu_lock.py's JITKC_GPU_LOCK_HELD.
"""
import os
import sys
import tempfile
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl

# JITKC_GPU_LOCK in the environment overrides the default path: jobs that each own a GPU on a shared node (a
# per-job workspace mounted beside other jobs' /tmp) give each job its own lock instead of one per machine.
DEFAULT = os.environ.get("JITKC_GPU_LOCK") or (
    "/tmp/jitkc-gpu.lock"
    if os.name != "nt"
    else os.path.join(tempfile.gettempdir(), "jitkc-gpu.lock")
)


def _ancestors():
    pids, pid = set(), os.getpid()
    while pid > 1:
        pids.add(pid)
        try:
            with open("/proc/%d/stat" % pid) as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


def held_by_ancestor(path):
    held = os.environ.get(
        "JITKC_GPU_LOCK_HELD"
    )  # set by tools/gpu_lock.py for its command
    if held and os.path.normcase(os.path.abspath(held)) == os.path.normcase(
        os.path.abspath(path)
    ):
        return True
    if os.name == "nt":
        return False
    try:
        st = os.stat(path)
        ino = "%02x:%02x:%d" % (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
        anc = _ancestors()
        with open("/proc/locks") as f:
            for line in f:
                p = line.split()
                # "1: FLOCK  ADVISORY  WRITE 1234 08:20:5678 0 EOF"
                if len(p) >= 6 and p[1] == "FLOCK" and p[5] == ino and int(p[4]) in anc:
                    return True
    except (OSError, ValueError):
        pass
    return False


class GpuLock:
    def __init__(self, path=DEFAULT, enabled=True, verbose=True):
        self.path, self.enabled, self.verbose = path, enabled, verbose
        self.fd, self.wait_s, self.mode = None, 0.0, "off" if not enabled else None

    def __enter__(self):
        if not self.enabled:
            return self
        if held_by_ancestor(self.path):
            self.mode = "inherited"
            return self
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        t0 = time.monotonic()
        if os.name == "nt":
            waited = False
            while True:
                try:
                    os.lseek(self.fd, 0, os.SEEK_SET)
                    msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if self.verbose and not waited:
                        print(
                            "jitkc-tools run: waiting for the GPU lock %s (validation and compile are done)"
                            % self.path,
                            file=sys.stderr,
                            flush=True,
                        )
                    waited = True
                    time.sleep(0.2)
        else:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if self.verbose:
                    print(
                        "jitkc-tools run: waiting for the GPU lock %s (validation and compile are done)"
                        % self.path,
                        file=sys.stderr,
                        flush=True,
                    )
                fcntl.flock(self.fd, fcntl.LOCK_EX)
        self.wait_s = time.monotonic() - t0
        self.mode = "taken"
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            if os.name == "nt":
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
        return False

    def as_dict(self):
        return {"path": self.path, "mode": self.mode, "wait_s": round(self.wait_s, 3)}
