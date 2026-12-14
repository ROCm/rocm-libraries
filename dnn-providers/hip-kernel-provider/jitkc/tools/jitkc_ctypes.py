# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Minimal ctypes binding of the jitkc C API (include/jitkc/jitkc.h), shared by the
robustness tests and the determinism tool. CPU only: nothing here touches a GPU.

`build_dir` is a build directory (libjitkc.so beside jitkc) or an install prefix (<prefix>/lib).
"""
import ctypes
import os

OK = 0
COMPILE_DEBUG_LINES = 1  # JITKC_COMPILE_DEBUG_LINES (jitkcCompileOptions_t.flags)
STATUS = {
    0: "ok",
    1: "invalid_argument",
    2: "parse",
    3: "unsupported",
    4: "generate",
    5: "compile",
    6: "io",
    7: "internal",
}

_p = ctypes.c_void_p
_s = ctypes.c_char_p


class CompileOptions(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("emit", ctypes.c_uint32),
        ("fusionJson", _s),
        ("flags", ctypes.c_uint32),
    ]


def library_path(build_dir):
    """The shared library: $JITKC_LIB, else in a build directory or an install prefix."""
    if os.environ.get("JITKC_LIB"):
        return os.environ["JITKC_LIB"]
    name = "jitkc.dll" if os.name == "nt" else "libjitkc.so"
    for sub in ("", "lib", "lib64", "bin"):
        p = os.path.join(build_dir, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(build_dir, name)


def jitkc_path(build_dir):
    """jitkc: $JITKC_CLI, else in a build directory or an install prefix."""
    if os.environ.get("JITKC_CLI"):
        return os.environ["JITKC_CLI"]
    name = "jitkc.exe" if os.name == "nt" else "jitkc"
    for sub in ("", "bin"):
        p = os.path.join(build_dir, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(build_dir, name)


def load(build_dir):
    lib = ctypes.CDLL(library_path(build_dir))
    sig = {
        "jitkcBuildId": (_s, []),
        "jitkcApiVersion": (ctypes.c_int, []),
        "jitkcDiagMessage": (_s, [_p]),
        "jitkcDiagDestroy": (None, [_p]),
        "jitkcContextCreate": (ctypes.c_int, [_p, ctypes.POINTER(_p)]),
        "jitkcContextDestroy": (None, [_p]),
        "jitkcContextWorkerStatsJson": (_s, [_p]),
        "jitkcContextJitAvailable": (
            ctypes.c_int,
            [_p, ctypes.POINTER(_s), ctypes.POINTER(_p)],
        ),
        "jitkcArtifactCacheClear": (None, []),
        "jitkcNegativeCacheClear": (None, []),
        "jitkcKernelLoad": (
            ctypes.c_int,
            [_p, _s, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkcKernelLoadFile": (
            ctypes.c_int,
            [_p, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkcKernelDestroy": (None, [_p]),
        "jitkcKernelSchemaJson": (_s, [_p]),
        "jitkcKnobsCreate": (ctypes.c_int, [_p, ctypes.POINTER(_p)]),
        "jitkcKnobsDestroy": (None, [_p]),
        "jitkcKnobsSetJson": (ctypes.c_int, [_p, _s, ctypes.POINTER(_p)]),
        "jitkcKnobsSetInt": (
            ctypes.c_int,
            [_p, _s, ctypes.c_int64, ctypes.POINTER(_p)],
        ),
        "jitkcKnobsSetEnum": (ctypes.c_int, [_p, _s, _s, ctypes.POINTER(_p)]),
        "jitkcCheck": (ctypes.c_int, [_p, _p, _s, ctypes.POINTER(_p)]),
        "jitkcCompile": (
            ctypes.c_int,
            [
                _p,
                _p,
                _p,
                _s,
                ctypes.POINTER(CompileOptions),
                ctypes.POINTER(_p),
                ctypes.POINTER(_p),
            ],
        ),
        "jitkcArtifactDestroy": (None, [_p]),
        "jitkcArtifactCodeObject": (
            ctypes.c_int,
            [_p, ctypes.POINTER(_p), ctypes.POINTER(ctypes.c_size_t)],
        ),
        "jitkcArtifactMetadataJson": (_s, [_p]),
        "jitkcArtifactText": (_s, [_p, _s]),
        "jitkcArtifactKey": (_s, [_p]),
        "jitkcArtifactSymbol": (_s, [_p]),
        "jitkcArtifactLoad": (
            ctypes.c_int,
            [_p, ctypes.c_size_t, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkcArgsCreate": (ctypes.c_int, [ctypes.POINTER(_p)]),
        "jitkcArgsDestroy": (None, [_p]),
        "jitkcArgsSetInt": (ctypes.c_int, [_p, _s, ctypes.c_int64]),
        "jitkcArgsSetPtr": (ctypes.c_int, [_p, _s, _p]),
        "jitkcArgsSetFloat": (ctypes.c_int, [_p, _s, ctypes.c_double]),
        "jitkcArtifactCheckArgs": (ctypes.c_int, [_p, _p, ctypes.POINTER(_p)]),
        "jitkcKernelCheckArgs": (ctypes.c_int, [_p, _p, _s, _p, ctypes.POINTER(_p)]),
        "jitkcArtifactPackKernargs": (
            ctypes.c_int,
            [
                _p,
                _p,
                _p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(_p),
            ],
        ),
        "jitkcArtifactLaunchDims": (
            ctypes.c_int,
            [
                _p,
                _p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(_p),
            ],
        ),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    return lib


def enc(s):
    return (
        None
        if s is None
        else (s if isinstance(s, bytes) else s.encode("utf-8", "surrogateescape"))
    )


class Api:
    """Thin helpers returning (status, diag_message) pairs; handles are raw c_void_p values."""

    def __init__(self, build_dir):
        self.lib = load(build_dir)

    def take_diag(self, d):
        if not d.value:
            return ""
        m = self.lib.jitkcDiagMessage(d).decode("utf-8", "replace")
        self.lib.jitkcDiagDestroy(d)
        d.value = None  # callers reuse the out-param
        return m

    def context(self):
        ctx = _p()
        st = self.lib.jitkcContextCreate(None, ctypes.byref(ctx))
        assert st == OK
        return ctx

    def kernel(self, ctx, desc_json, kernel_text):
        k, d = _p(), _p()
        st = self.lib.jitkcKernelLoad(
            ctx, enc(desc_json), enc(kernel_text), ctypes.byref(k), ctypes.byref(d)
        )
        return st, k, self.take_diag(d)

    def kernel_file(self, ctx, path):
        k, d = _p(), _p()
        st = self.lib.jitkcKernelLoadFile(
            ctx, enc(path), ctypes.byref(k), ctypes.byref(d)
        )
        return st, k, self.take_diag(d)

    def knobs(self, k, knobs_json=None):
        kn, d = _p(), _p()
        assert self.lib.jitkcKnobsCreate(k, ctypes.byref(kn)) == OK
        if knobs_json is None:
            return OK, kn, ""
        st = self.lib.jitkcKnobsSetJson(kn, enc(knobs_json), ctypes.byref(d))
        return st, kn, self.take_diag(d)

    def compile(self, ctx, k, kn, target, fusion_json=None, emit=0, flags=0):
        o = CompileOptions(ctypes.sizeof(CompileOptions), emit, enc(fusion_json), flags)
        a, d = _p(), _p()
        st = self.lib.jitkcCompile(
            ctx, k, kn, enc(target), ctypes.byref(o), ctypes.byref(a), ctypes.byref(d)
        )
        return st, a, self.take_diag(d)

    def code_object(self, a):
        p, n = _p(), ctypes.c_size_t()
        assert (
            self.lib.jitkcArtifactCodeObject(a, ctypes.byref(p), ctypes.byref(n)) == OK
        )
        return ctypes.string_at(p, n.value)

    def key(self, a):
        return self.lib.jitkcArtifactKey(a).decode()

    def metadata(self, a):
        return self.lib.jitkcArtifactMetadataJson(a).decode()
