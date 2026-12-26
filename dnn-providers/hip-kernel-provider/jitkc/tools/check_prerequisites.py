#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The prerequisite tests of jitkc's test suite and of any kernel tree's (cmake/JitkcTesting.cmake).

Each is a CTest fixture setup that every test needing the prerequisite requires: when one fails, the tests that need
it are reported as not run (a failure), never as passed or skipped. Exit 0 when the prerequisite holds, 1 with one
line naming what is missing otherwise.

  check_prerequisites.py python
      Python 3.10 or newer, and the modules the tools import (numpy).
  check_prerequisites.py llvm-tools --rocm DIR [--suffix .exe]
      clang and llvm-objdump in DIR/lib/llvm/bin, with the executable suffix, and each one runs.
  check_prerequisites.py hip-runtime --library PATH
      the HIP runtime library configure found (empty: none was found) exists and loads; on Windows, where configure
      finds the import library, the runtime DLL beside the SDK's (runtime_library()).
  check_prerequisites.py worker --cli JITKC --kernel DESC.jitkcd.json --target T
      jitkc compiles DESC for T: the compile runs in jitkc-worker (JITKC_WORKER_PATH, else the one beside jitkc).
  check_prerequisites.py gpu --library PATH
      the HIP runtime reports at least one device.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import tempfile

MIN_PYTHON = (3, 10)
PYTHON_MODULES = ("numpy",)


def missing(what, consequence):
    print("missing %s: %s" % (what, consequence))
    return 1


def check_python(_args):
    if sys.version_info[:2] < MIN_PYTHON:
        return missing(
            "Python requirement",
            "Python %d.%d+ is needed, this is %d.%d; the jitKC test suite cannot run properly"
            % (MIN_PYTHON + sys.version_info[:2]),
        )
    absent = []
    for module in PYTHON_MODULES:
        try:
            __import__(module)
        except ImportError:
            absent.append(module)
    if absent:
        return missing(
            "Python requirement",
            "the module(s) %s cannot be imported by %s; the jitKC test suite cannot run properly"
            % (", ".join(absent), sys.executable),
        )
    print(
        "python %s at %s with %s"
        % (sys.version.split()[0], sys.executable, ", ".join(PYTHON_MODULES))
    )
    return 0


def check_llvm_tools(args):
    bindir = os.path.join(args.rocm, "lib", "llvm", "bin")
    for tool in ("clang", "llvm-objdump"):
        path = os.path.join(bindir, tool + args.suffix)
        if not os.path.isfile(path):
            return missing(
                "LLVM tool",
                "%s is not at the resolved ROCm path (%s); the jitKC test suite cannot run properly"
                % (tool, path),
            )
        try:
            run = subprocess.run(
                [path, "--version"], capture_output=True, text=True, timeout=60
            )
        except OSError as e:
            return missing(
                "LLVM tool",
                "%s does not run (%s); the jitKC test suite cannot run properly"
                % (path, e),
            )
        if run.returncode != 0:
            return missing(
                "LLVM tool",
                "%s --version exited %d; the jitKC test suite cannot run properly"
                % (path, run.returncode),
            )
        print("%s: ok" % path)
    return 0


def runtime_library(library, windows=os.name == "nt"):
    """The HIP runtime file to load for the library configure found, and why there is none.

    On Windows configure finds the import library (<sdk>/lib/amdhip64.lib), which links but does not load. The
    runtime is the DLL in <sdk>/bin (else beside the import library), by the names jitKC's loader tries
    (src/runtime/hip_runtime.h): amdhip64_<major>.dll, newest major first, then amdhip64.dll.
    """
    if not windows or not library.lower().endswith(".lib"):
        return library, ""
    libdir = os.path.dirname(library)
    dirs = [os.path.normpath(os.path.join(libdir, "..", "bin")), libdir]
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        majors = []
        plain = None
        for name in names:
            low = name.lower()
            if low == "amdhip64.dll":
                plain = name
            elif low.startswith("amdhip64_") and low.endswith(".dll"):
                major = low[len("amdhip64_") : -len(".dll")]
                if major.isdigit():
                    majors.append((int(major), name))
        if majors:
            return os.path.join(d, max(majors)[1]), ""
        if plain:
            return os.path.join(d, plain), ""
    return None, "%s is an import library and no amdhip64*.dll is in %s" % (
        library,
        " or ".join(dirs),
    )


def load_hip(library):
    if not library:
        return (
            None,
            "configure found no HIP runtime library (amdhip64) under the ROCm path",
        )
    if not os.path.isfile(library):
        return None, "%s does not exist" % library
    runtime, why = runtime_library(library)
    if runtime is None:
        return None, why
    try:
        return ctypes.CDLL(runtime), ""
    except OSError as e:
        return None, "%s does not load (%s)" % (runtime, e)


def check_hip_runtime(args):
    hip, why = load_hip(args.library)
    if hip is None:
        return missing("HIP runtime", why + "; the jitKC GPU tests cannot run properly")
    print("%s: loads" % hip._name)
    return 0


def check_worker(args):
    with tempfile.TemporaryDirectory(prefix="jitkc-prerequisite-") as tmp:
        out = os.path.join(tmp, "probe")  # jitkc writes probe.co and probe.json
        cmd = [args.cli, "compile", args.kernel, "--target", args.target, "-o", out]
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            return missing(
                "jitkc-worker",
                "%s did not run (%s); the jitKC tests cannot run properly"
                % (args.cli, e),
            )
        if run.returncode != 0 or not os.path.isfile(out + ".co"):
            detail = (run.stdout + run.stderr).strip().splitlines()
            return missing(
                "jitkc-worker",
                "a compile through the worker (JITKC_WORKER_PATH=%s) failed: %s; the jitKC tests cannot run properly"
                % (
                    os.environ.get("JITKC_WORKER_PATH", "<beside jitkc>"),
                    detail[-1] if detail else "no output",
                ),
            )
    print(
        "jitkc-worker compiles %s for %s" % (os.path.basename(args.kernel), args.target)
    )
    return 0


def check_gpu(args):
    hip, why = load_hip(args.library)
    if hip is None:
        return missing(
            "usable GPU", why + "; the gpu-labelled jitKC tests cannot run properly"
        )
    count = ctypes.c_int(0)
    status = hip.hipGetDeviceCount(ctypes.byref(count))
    if status != 0 or count.value < 1:
        return missing(
            "usable GPU",
            "hipGetDeviceCount returned %d with %d device(s); the gpu-labelled jitKC tests cannot run properly"
            % (status, count.value),
        )
    print("%d GPU(s)" % count.value)
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="check", required=True)
    sub.add_parser("python")
    p = sub.add_parser("llvm-tools")
    p.add_argument("--rocm", required=True)
    p.add_argument("--suffix", default="")
    p = sub.add_parser("hip-runtime")
    p.add_argument("--library", default="")
    p = sub.add_parser("worker")
    p.add_argument("--cli", required=True)
    p.add_argument("--kernel", required=True)
    p.add_argument("--target", required=True)
    p = sub.add_parser("gpu")
    p.add_argument("--library", default="")
    args = ap.parse_args()
    return {
        "python": check_python,
        "llvm-tools": check_llvm_tools,
        "hip-runtime": check_hip_runtime,
        "worker": check_worker,
        "gpu": check_gpu,
    }[args.check](args)


if __name__ == "__main__":
    sys.exit(main())
