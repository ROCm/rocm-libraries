#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The checking tools fail loudly when nothing is checked (ctest jitkc_tool_fault_<tool>).

A tool that passes when nothing compiled or nothing was found would turn a broken setup green. Each mode runs one
tool on such a fault and passes only when the tool exits nonzero with its diagnostic:

  check_tool_faults.py isa_listing   BUILD KERNELS   check_isa_listing.py with a worker that exits 1
  check_tool_faults.py kernel_tree   BUILD KERNELS   check_kernel_tree.py on an empty root
  check_tool_faults.py run_cases     BUILD KERNELS   run_cases.py --dry-run on an empty root
"""
import os
import subprocess
import sys
import tempfile

TOOLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "tools",
)


def run(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1200)
    return p.returncode, p.stdout + p.stderr


def failing_worker(tmp):
    """A program that exits 1 whatever it is asked: a compile worker that never answers."""
    if os.name == "nt":
        path = os.path.join(tmp, "failing-worker.cmd")
        with open(path, "w", encoding="utf-8") as f:
            f.write("@exit /b 1\n")
    else:
        path = os.path.join(tmp, "failing-worker")
        with open(path, "w", encoding="utf-8") as f:
            f.write("#!/bin/sh\nexit 1\n")
        os.chmod(path, 0o755)
    return path


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    mode, build, kernels = sys.argv[1:]
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="jitkc-tool-faults-") as tmp:
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        if mode == "isa_listing":
            env = dict(os.environ, JITKC_WORKER_PATH=failing_worker(tmp))
            rc, out = run(
                [py, os.path.join(TOOLS, "check_isa_listing.py"), build, kernels], env
            )
            expect = "FAIL compile"
        elif mode == "kernel_tree":
            rc, out = run([py, os.path.join(TOOLS, "check_kernel_tree.py"), empty])
            expect = "no descriptor"
        elif mode == "run_cases":
            rc, out = run(
                [py, os.path.join(TOOLS, "run_cases.py"), build, "--dry-run", empty]
            )
            expect = "no descriptor"
        else:
            print("unknown mode %r" % mode)
            return 2
    tail = "\n".join(out.strip().splitlines()[-5:])
    if rc == 0:
        print("FAIL %s: the tool passed on its fault (exit 0):\n%s" % (mode, tail))
        return 1
    if expect not in out:
        print("FAIL %s: the tool exited %d without %r:\n%s" % (mode, rc, expect, tail))
        return 1
    print("PASS %s: the tool fails on its fault (exit %d, %r)" % (mode, rc, expect))
    return 0


if __name__ == "__main__":
    sys.exit(main())
