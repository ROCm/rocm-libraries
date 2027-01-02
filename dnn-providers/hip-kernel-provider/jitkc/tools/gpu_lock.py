#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runs a command under the machine-wide GPU lock: `gpu_lock.py <lock file> <command> [args...]`.

The lock is an exclusive lock on <lock file>, held until the command exits. POSIX: flock(2), the same lock
`flock <lock file> <command>` takes (ctest uses flock(1) itself where it exists). Windows: a byte-range lock on the
file's first byte (msvcrt.locking), which every gpu_lock.py on the machine contends for. The command's exit code is
this script's.
"""
import os
import subprocess
import sys
import time


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    path, cmd = sys.argv[1], sys.argv[2:]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    f = open(path, "a+b")
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(
                    0.2
                )  # LK_LOCK gives up after 10 s; wait as long as the holder runs
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    sys.stdout.flush()
    # The lock file stays open (and locked) in this process only: the child does not inherit it. The child
    # learns that the lock is held for it (tools/jitkc_run/lock.py would otherwise wait for it: a deadlock).
    env = dict(os.environ, JITKC_GPU_LOCK_HELD=os.path.abspath(path))
    return subprocess.call(cmd, close_fds=True, env=env)


if __name__ == "__main__":
    sys.exit(main())
