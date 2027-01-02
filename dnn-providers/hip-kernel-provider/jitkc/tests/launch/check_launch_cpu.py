#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The launch API without a GPU runtime (ctest jitkc_launch_no_hip, CPU only):
- JITKC_API_VERSION is 9 and JITKC_STATUS_RUNTIME_ERROR has its status string;
- a compile through the C API never loads the HIP runtime (libjitkc has no link-time dependency on it);
- with JITKC_HIP_RUNTIME naming a missing library, jitkcLaunch and jitkcArtifactPrepare return JITKC_STATUS_RUNTIME_ERROR
  with a diagnostic naming what was tried; invalid handles are JITKC_STATUS_INVALID_ARGUMENT.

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
L.jitkcStatusString.restype = cp
L.jitkcDiagMessage.restype = cp
L.jitkcDiagMessage.argtypes = [vp]
for f in (
    "jitkcContextCreate",
    "jitkcKernelLoadFile",
    "jitkcKnobsCreate",
    "jitkcCompile",
    "jitkcLaunch",
    "jitkcArtifactPrepare",
    "jitkcArgsCreate",
    "jitkcArgsSetPtr",
    "jitkcArgsSetInt",
):
    getattr(L, f).restype = ctypes.c_int
fails = []


def check(name, ok, detail=""):
    print("%-56s %s %s" % (name, "PASS" if ok else "FAIL", "" if ok else detail))
    if not ok:
        fails.append(name)


check("JITKC_API_VERSION 9", L.jitkcApiVersion() == 9, str(L.jitkcApiVersion()))
check(
    "JITKC_STATUS_RUNTIME_ERROR status string",
    L.jitkcStatusString(9) == b"GPU runtime error",
    L.jitkcStatusString(9),
)

ctx, k, kn, art, d = vp(), vp(), vp(), vp(), vp()
L.jitkcContextCreate(None, ctypes.byref(ctx))
s = L.jitkcKernelLoadFile(
    ctx, (kernels + "/vadd/vadd.jitkcd.json").encode(), ctypes.byref(k), ctypes.byref(d)
)
L.jitkcKnobsCreate(k, ctypes.byref(kn))


class Opts(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("emit", ctypes.c_uint32),
        ("fusionJson", cp),
    ]


o = Opts(ctypes.sizeof(Opts), 0, None)
s = L.jitkcCompile(
    ctx, k, kn, b"gfx1151", ctypes.byref(o), ctypes.byref(art), ctypes.byref(d)
)
check("compile through the worker", s == 0, L.jitkcDiagMessage(d) if d else "")


def hip_loaded():
    return any("amdhip" in os.path.basename(m).lower() for m in loaded_modules())


check("compiling did not load the HIP runtime", not hip_loaded())

args = vp()
L.jitkcArgsCreate(ctypes.byref(args))
for nm in (b"a", b"b", b"c"):
    L.jitkcArgsSetPtr(args, nm, vp(0x1000))
L.jitkcArgsSetInt(args, b"n", ctypes.c_int64(64))
d = vp()
s = L.jitkcLaunch(art, args, None, ctypes.byref(d))
msg = (L.jitkcDiagMessage(d) or b"").decode()
check(
    "launch without a HIP runtime: JITKC_STATUS_RUNTIME_ERROR",
    s == 9 and "could not be loaded" in msg and "/nonexistent" in msg,
    "%d %s" % (s, msg),
)
d = vp()
s = L.jitkcArtifactPrepare(art, 0, ctypes.byref(d))
check("prepare without a HIP runtime: JITKC_STATUS_RUNTIME_ERROR", s == 9, str(s))
check(
    "launch of a null artifact: invalid argument",
    L.jitkcLaunch(None, args, None, None) == 1,
)
check(
    "prepare on device -1: invalid argument",
    L.jitkcArtifactPrepare(art, -1, None) == 1,
)
check("still no HIP runtime in the process", not hip_loaded())

# An integer that does not fit its param type (vadd's n is i32) would be cut to its low 32 bits in the
# kernarg segment, and one past the signed maximum would read as negative (kernel integers are signed): the
# argument check declines both and packing refuses them.
L.jitkcArtifactPackKernargs.argtypes = [vp, vp, vp, ctypes.c_size_t, vp, vp]
for value, fits in (
    (2**31 - 1, True),
    (-(2**31), True),
    (-1, True),
    (2**31, False),
    (2**32 - 1, False),
    (2**31 * 2, False),
    (-(2**31) - 1, False),
):
    L.jitkcArgsSetInt(args, b"n", ctypes.c_int64(value))
    d = vp()
    s = L.jitkcArtifactCheckArgs(art, args, ctypes.byref(d))
    msg = (L.jitkcDiagMessage(d) or b"").decode() if s else ""
    size = ctypes.c_size_t()
    buf = ctypes.create_string_buffer(256)
    p = L.jitkcArtifactPackKernargs(art, args, buf, 256, ctypes.byref(size), None)
    if fits:
        check(
            "i32 param takes %d" % value,
            p == 0 and s in (0, 3),
            "%d %d %s" % (s, p, msg),
        )
    else:
        check(
            "i32 param refuses %d (check unsupported, pack fails)" % value,
            s == 3 and "does not fit its type i32" in msg and p == 1,
            "%d %d %s" % (s, p, msg),
        )


# jitkcLaunch reuses the check and geometry of the last args that passed only for the same integer values:
# a changed integer is checked again (here it does not fit and is refused before any HIP call), and the
# passing values (new pointers included) reach the runtime again.
def launch_status(n, ptr):
    for nm in (b"a", b"b", b"c"):
        L.jitkcArgsSetPtr(args, nm, vp(ptr))
    L.jitkcArgsSetInt(args, b"n", ctypes.c_int64(n))
    d = vp()
    return (
        L.jitkcLaunch(art, args, None, ctypes.byref(d)),
        (L.jitkcDiagMessage(d) or b"").decode(),
    )


first = launch_status(64, 0x1000)
refused = launch_status(2**31 * 2, 0x1000)
again = launch_status(64, 0x2000)
check(
    "launch: passing args reach the runtime",
    first[0] == 9 and again[0] == 9,
    "%s %s" % (first, again),
)
check(
    "launch: a changed integer is checked again",
    refused[0] == 3 and "does not fit its type i32" in refused[1],
    str(refused),
)
print("%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
