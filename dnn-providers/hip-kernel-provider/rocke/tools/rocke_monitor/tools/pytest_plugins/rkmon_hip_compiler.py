# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The compiler rocKE compiles HIP with, and the probe that says whether a host's copy of it can compile HIP at all.

rocKE compiles HIP C++ with amdclang++ (rocke.helpers.compile.compile_kernel_via_hip) and finds it by that name on
PATH (rocke.tests.compiler_tools.require_hip_compiler). The monitor checks the same compiler, found the same way:
the review checks' pytest plugin (rkmon_env.py), rk doctor (rkmon_lib/doctor.py hip_check), the image's build
(docker/install_rocm.sh) and the remote GPU jobs' node probe (rkmon_lib/gpu.py) all take it from here.

This file is the monitor's one home for the name. The monitor cannot import rocKE's: rocKE spells the name inline
and exports no constant for it; rk doctor and the image's build run with no rocKE tree to import; the checks run the
plugin in trees of any age; and the node probe is a shell step. So the monitor keeps its own, here.

- COMPILER: the compiler's name. PROBE_SOURCE: `#include <hip/hip_runtime.h>` and a kernel.
- `find(search_path=None)`: the compiler's path on SEARCH_PATH (PATH's form; None: PATH), "" when it is not there.
- `probe_argv(compiler, target, source, output)`: the compiler's device-only HIP compile, in the form
  compile_kernel_via_hip runs it (`--offload-device-only -x hip`), without its optimisation flags or its mapping of
  the target, for TARGET (None: the compiler's default target).
- `compiles(compiler, target, folder, run=..., timeout=PROBE_TIMEOUT_S)`: whether COMPILER compiles PROBE_SOURCE for
  TARGET in FOLDER (it exits 0 and writes the object), and what it printed; RUN(argv, timeout=...) -> (exit code,
  output) runs it.
- `cannot_compile(compiler, target)`: the words that say COMPILER cannot compile the HIP header for TARGET.

As a script, for the shell steps:
  python3 -I rkmon_hip_compiler.py [--path SEARCH_PATH] TARGET...
finds COMPILER on SEARCH_PATH (default PATH) and compiles PROBE_SOURCE for each TARGET in a temporary folder.
- Exit 0: it compiles for each, and stdout is its path.
- EXIT_CANNOT_COMPILE (4): it cannot compile for one; stderr's first line is `cannot_compile`'s, then its output.
- EXIT_NOT_FOUND (3): there is none on SEARCH_PATH, which stderr says.
Any other exit is the probe's own failure (Python's 1 for an uncaught error, argparse's 2 for a bad command line), never
a fact about the compiler: a caller tells them apart.

Standard library only: the remote GPU jobs ship this file beside rkmon_env.py (rkmon_lib/gpu.py), and the image's
build runs it before the package is installed.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

COMPILER = "amdclang++"
PROBE_SOURCE = "#include <hip/hip_runtime.h>\n__global__ void rkmon_probe() {}\n"
PROBE_TIMEOUT_S = 300
DETAIL_CHARS = 300  # the end of a failed probe's output that `compiles` keeps
# Exit codes neither Python (1, an uncaught error) nor argparse (2, a bad command line) gives, so a caller never takes
# the probe's own failure for the compiler's.
EXIT_NOT_FOUND = 3
EXIT_CANNOT_COMPILE = 4


def find(search_path: str | None = None) -> str:
    """COMPILER's path on SEARCH_PATH (os.pathsep-separated, as PATH; None: PATH), or "" when it is not there."""
    return shutil.which(COMPILER, path=search_path) or ""


def probe_argv(
    compiler: str, target: str | None, source: str, output: str
) -> list[str]:
    """COMPILER's device-only HIP compile of SOURCE to OUTPUT, in compile_kernel_via_hip's form, for TARGET (None: no
    --offload-arch, the compiler's default target)."""
    arch = [f"--offload-arch={target}"] if target else []
    return [compiler, "--offload-device-only", "-x", "hip", *arch, source, "-o", output]


def cannot_compile(compiler: str, target: str) -> str:
    """The words that say COMPILER cannot compile the HIP header for TARGET."""
    return f"{compiler} cannot compile <hip/hip_runtime.h> for {target}"


def _run(argv: list[str], timeout: int) -> tuple[int, str]:
    """ARGV's exit code and its output; 127 when it cannot start, 124 when it runs past TIMEOUT. Never raises."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"
    except OSError as exc:
        return 127, str(exc)
    return p.returncode, (p.stdout + p.stderr).strip()


def compiles(
    compiler: str,
    target: str | None,
    folder: str,
    run: Callable[..., tuple[int, str]] = _run,
    timeout: int = PROBE_TIMEOUT_S,
) -> tuple[bool, str]:
    """Whether COMPILER compiles PROBE_SOURCE for TARGET in FOLDER within TIMEOUT seconds: it exits 0 and writes the
    object (a compiler that exits 0 and writes nothing compiled nothing). Also what it printed; on a failure, its exit
    code and the last DETAIL_CHARS of its output."""
    source = os.path.join(folder, "rkmon_probe.hip")
    # A target such as gfx942:xnack+ names the object too: only characters every file system takes.
    output = os.path.join(
        folder, f"rkmon_probe-{re.sub(r'[^0-9A-Za-z_-]', '_', target or 'default')}.co"
    )
    with open(source, "w", encoding="utf-8") as f:
        f.write(PROBE_SOURCE)
    rc, text = run(probe_argv(compiler, target, source, output), timeout=timeout)
    if rc == 0 and os.path.isfile(output):
        return True, text
    return False, (f"exit {rc}: {text[-DETAIL_CHARS:]}" if text else f"exit {rc}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "--path",
        default=None,
        help="where to look for the compiler, as PATH (default: PATH)",
    )
    ap.add_argument(
        "targets", nargs="+", metavar="TARGET", help="a GPU target, such as gfx942"
    )
    a = ap.parse_args(argv)
    if a.path == "":
        ap.error("--path is empty: give the folders to look in, as PATH")
    compiler = find(a.path)
    if not compiler:
        print(f"no {COMPILER} on {a.path or 'PATH'}", file=sys.stderr)
        return EXIT_NOT_FOUND
    with tempfile.TemporaryDirectory() as folder:
        for target in a.targets:
            ok, text = compiles(compiler, target, folder)
            if not ok:
                print(cannot_compile(compiler, target), file=sys.stderr)
                print(text, file=sys.stderr)
                return EXIT_CANNOT_COMPILE
    print(compiler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
