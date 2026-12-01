#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The launch API without a GPU runtime (ctest jitkc_launch_no_hip, CPU only):
- JITKC_API_VERSION is 5 and JITKC_ERROR_RUNTIME has its status string;
- a compile through the C API never loads the HIP runtime (libjitkc has no link-time dependency on it);
- with JITKC_HIP_RUNTIME naming a missing library, jitkc_launch and jitkc_artifact_prepare return JITKC_ERROR_RUNTIME
  with a diagnostic naming what was tried; invalid handles are JITKC_ERROR_INVALID_ARGUMENT.

check_launch_cpu.py <libjitkc.so | jitkc.dll> <test kernels dir>
"""
import ctypes, os, sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")
)
from jitkc_run.hip import loaded_modules  # noqa: E402

lib_path, kernels = sys.argv[1:3]
os.environ["JITKC_HIP_RUNTIME"] = (
    "/nonexistent/libamdhip64.so"  # read once, on the first launch
)
L = ctypes.CDLL(lib_path)
vp, cp = ctypes.c_void_p, ctypes.c_char_p
L.jitkc_status_string.restype = cp
L.jitkc_diag_message.restype = cp
L.jitkc_diag_message.argtypes = [vp]
for f in (
    "jitkc_context_create",
    "jitkc_kernel_load_file",
    "jitkc_knobs_create",
    "jitkc_compile",
    "jitkc_launch",
    "jitkc_artifact_prepare",
    "jitkc_args_create",
    "jitkc_args_set_ptr",
    "jitkc_args_set_int",
):
    getattr(L, f).restype = ctypes.c_int
fails = []


def check(name, ok, detail=""):
    print("%-56s %s %s" % (name, "PASS" if ok else "FAIL", "" if ok else detail))
    if not ok:
        fails.append(name)


check("JITKC_API_VERSION 5", L.jitkc_api_version() == 5, str(L.jitkc_api_version()))
check(
    "JITKC_ERROR_RUNTIME status string",
    L.jitkc_status_string(9) == b"GPU runtime error",
    L.jitkc_status_string(9),
)

ctx, k, kn, art, d = vp(), vp(), vp(), vp(), vp()
L.jitkc_context_create(None, ctypes.byref(ctx))
s = L.jitkc_kernel_load_file(
    ctx, (kernels + "/vadd/vadd.jitkcd.json").encode(), ctypes.byref(k), ctypes.byref(d)
)
L.jitkc_knobs_create(k, ctypes.byref(kn))


class Opts(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("emit", ctypes.c_uint32),
        ("fusion_json", cp),
    ]


o = Opts(ctypes.sizeof(Opts), 0, None)
s = L.jitkc_compile(
    ctx, k, kn, b"gfx1151", ctypes.byref(o), ctypes.byref(art), ctypes.byref(d)
)
check("compile through the worker", s == 0, L.jitkc_diag_message(d) if d else "")


def hip_loaded():
    return any("amdhip" in os.path.basename(m).lower() for m in loaded_modules())


check("compiling did not load the HIP runtime", not hip_loaded())

args = vp()
L.jitkc_args_create(ctypes.byref(args))
for nm in (b"a", b"b", b"c"):
    L.jitkc_args_set_ptr(args, nm, vp(0x1000))
L.jitkc_args_set_int(args, b"n", ctypes.c_int64(64))
d = vp()
s = L.jitkc_launch(art, args, None, ctypes.byref(d))
msg = (L.jitkc_diag_message(d) or b"").decode()
check(
    "launch without a HIP runtime: JITKC_ERROR_RUNTIME",
    s == 9 and "could not be loaded" in msg and "/nonexistent" in msg,
    "%d %s" % (s, msg),
)
d = vp()
s = L.jitkc_artifact_prepare(art, 0, ctypes.byref(d))
check("prepare without a HIP runtime: JITKC_ERROR_RUNTIME", s == 9, str(s))
check(
    "launch of a null artifact: invalid argument",
    L.jitkc_launch(None, args, None, None) == 1,
)
check(
    "prepare on device -1: invalid argument",
    L.jitkc_artifact_prepare(art, -1, None) == 1,
)
check("still no HIP runtime in the process", not hip_loaded())
print("%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
