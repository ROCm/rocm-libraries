#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The Windows path choices of the test tools, checked on any OS:

- tools/check_prerequisites.py runtime_library(): on Windows configure finds the HIP import library
  (<sdk>/lib/amdhip64.lib), which does not load; the prerequisite loads the runtime DLL in <sdk>/bin (newest
  amdhip64_<major>.dll, then amdhip64.dll), and names the import library and the directories when there is none.
  Elsewhere the library is loaded as configure found it.
- tests/std/check_std.py descriptors(): a "\\"-joined glob match is named by the "/"-separated path support.json uses.

  check_windows_paths.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
FAILS = []


def check(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()


def check_runtime_library(tmp):
    prereq = load(
        "check_prerequisites", os.path.join(B, "tools", "check_prerequisites.py")
    )
    sdk = os.path.join(tmp, "sdk")
    lib = os.path.join(sdk, "lib", "amdhip64.lib")
    touch(lib)

    got, why = prereq.runtime_library(lib, windows=True)
    check(
        got is None and lib in why and os.path.join(sdk, "bin") in why,
        "an import library without a runtime DLL names both (%s)" % why,
    )

    touch(os.path.join(sdk, "bin", "amdhip64.dll"))
    got, _ = prereq.runtime_library(lib, windows=True)
    check(
        got == os.path.join(sdk, "bin", "amdhip64.dll"),
        "the unversioned DLL in <sdk>/bin (%s)" % got,
    )

    for major in ("6", "7", "10", "x"):
        touch(os.path.join(sdk, "bin", "amdhip64_%s.dll" % major))
    touch(os.path.join(sdk, "bin", "amdhip64_7.lib"))
    got, _ = prereq.runtime_library(lib, windows=True)
    check(
        got == os.path.join(sdk, "bin", "amdhip64_10.dll"),
        "the newest major's DLL, numerically (%s)" % got,
    )

    beside = os.path.join(tmp, "flat", "amdhip64.lib")
    touch(beside)
    touch(os.path.join(tmp, "flat", "amdhip64_7.dll"))
    got, _ = prereq.runtime_library(beside, windows=True)
    check(
        got == os.path.join(tmp, "flat", "amdhip64_7.dll"),
        "without <sdk>/bin, the DLL beside the import library (%s)" % got,
    )

    so = os.path.join(sdk, "lib", "libamdhip64.so")
    check(
        prereq.runtime_library(so, windows=False) == (so, ""),
        "elsewhere the library configure found",
    )
    dll = os.path.join(sdk, "bin", "amdhip64_7.dll")
    check(
        prereq.runtime_library(dll, windows=True) == (dll, ""),
        "a DLL configure found is loaded as it is",
    )


def check_std_descriptors():
    module = load("check_std", os.path.join(B, "tests", "std", "check_std.py"))
    shutil.rmtree(os.path.dirname(module.OUT), ignore_errors=True)

    def windows_glob(pattern):
        directory, name = pattern.rsplit("/", 1)
        return [
            directory + "\\" + name.replace("*", "a"),
            directory + "\\" + name.replace("*", "b"),
        ]

    got = module.descriptors(windows_glob, "\\")
    check(
        got and all("\\" not in p for p in got) and got == sorted(got),
        "check_std names Windows glob matches by their '/' paths (%s)" % got[:2],
    )
    check(
        "tests/kernels/gemm_blocks/a.jitkcd.json" in got,
        "check_std's names match support.json's keys",
    )


def main():
    tmp = tempfile.mkdtemp(prefix="jitkc-windows-paths-")
    try:
        check_runtime_library(tmp)
        check_std_descriptors()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
