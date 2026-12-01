# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Minimal ctypes binding of the jitkc C API (include/jitkc/jitkc.h), shared by the
robustness tests and the determinism tool. CPU only: nothing here touches a GPU.

`build_dir` is a build directory (libjitkc.so beside jitkc) or an install prefix (<prefix>/lib).
"""
import ctypes
import os

OK = 0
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
        ("struct_size", ctypes.c_size_t),
        ("emit", ctypes.c_uint32),
        ("fusion_json", _s),
    ]


def library_path(build_dir):
    """The shared library in a build directory or an install prefix."""
    name = "jitkc.dll" if os.name == "nt" else "libjitkc.so"
    for sub in ("", "lib", "lib64", "bin"):
        p = os.path.join(build_dir, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(build_dir, name)


def jitkc_path(build_dir):
    """jitkc in a build directory or an install prefix."""
    name = "jitkc.exe" if os.name == "nt" else "jitkc"
    for sub in ("", "bin"):
        p = os.path.join(build_dir, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(build_dir, name)


def load(build_dir):
    lib = ctypes.CDLL(library_path(build_dir))
    sig = {
        "jitkc_build_id": (_s, []),
        "jitkc_api_version": (ctypes.c_int, []),
        "jitkc_diag_message": (_s, [_p]),
        "jitkc_diag_destroy": (None, [_p]),
        "jitkc_context_create": (ctypes.c_int, [_p, ctypes.POINTER(_p)]),
        "jitkc_context_destroy": (None, [_p]),
        "jitkc_context_worker_stats_json": (_s, [_p]),
        "jitkc_artifact_cache_clear": (None, []),
        "jitkc_negative_cache_clear": (None, []),
        "jitkc_kernel_load": (
            ctypes.c_int,
            [_p, _s, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkc_kernel_load_file": (
            ctypes.c_int,
            [_p, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkc_kernel_destroy": (None, [_p]),
        "jitkc_kernel_schema_json": (_s, [_p]),
        "jitkc_knobs_create": (ctypes.c_int, [_p, ctypes.POINTER(_p)]),
        "jitkc_knobs_destroy": (None, [_p]),
        "jitkc_knobs_set_json": (ctypes.c_int, [_p, _s, ctypes.POINTER(_p)]),
        "jitkc_knobs_set_int": (
            ctypes.c_int,
            [_p, _s, ctypes.c_int64, ctypes.POINTER(_p)],
        ),
        "jitkc_knobs_set_enum": (ctypes.c_int, [_p, _s, _s, ctypes.POINTER(_p)]),
        "jitkc_check": (ctypes.c_int, [_p, _p, _s, ctypes.POINTER(_p)]),
        "jitkc_compile": (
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
        "jitkc_artifact_destroy": (None, [_p]),
        "jitkc_artifact_code_object": (
            ctypes.c_int,
            [_p, ctypes.POINTER(_p), ctypes.POINTER(ctypes.c_size_t)],
        ),
        "jitkc_artifact_metadata_json": (_s, [_p]),
        "jitkc_artifact_text": (_s, [_p, _s]),
        "jitkc_artifact_key": (_s, [_p]),
        "jitkc_artifact_symbol": (_s, [_p]),
        "jitkc_artifact_load": (
            ctypes.c_int,
            [_p, ctypes.c_size_t, _s, ctypes.POINTER(_p), ctypes.POINTER(_p)],
        ),
        "jitkc_args_create": (ctypes.c_int, [ctypes.POINTER(_p)]),
        "jitkc_args_destroy": (None, [_p]),
        "jitkc_args_set_int": (ctypes.c_int, [_p, _s, ctypes.c_int64]),
        "jitkc_args_set_ptr": (ctypes.c_int, [_p, _s, _p]),
        "jitkc_args_set_float": (ctypes.c_int, [_p, _s, ctypes.c_double]),
        "jitkc_artifact_check_args": (ctypes.c_int, [_p, _p, ctypes.POINTER(_p)]),
        "jitkc_kernel_check_args": (ctypes.c_int, [_p, _p, _s, _p, ctypes.POINTER(_p)]),
        "jitkc_artifact_pack_kernargs": (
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
        "jitkc_artifact_launch_dims": (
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
        m = self.lib.jitkc_diag_message(d).decode("utf-8", "replace")
        self.lib.jitkc_diag_destroy(d)
        d.value = None  # callers reuse the out-param
        return m

    def context(self):
        ctx = _p()
        st = self.lib.jitkc_context_create(None, ctypes.byref(ctx))
        assert st == OK
        return ctx

    def kernel(self, ctx, desc_json, kernel_text):
        k, d = _p(), _p()
        st = self.lib.jitkc_kernel_load(
            ctx, enc(desc_json), enc(kernel_text), ctypes.byref(k), ctypes.byref(d)
        )
        return st, k, self.take_diag(d)

    def kernel_file(self, ctx, path):
        k, d = _p(), _p()
        st = self.lib.jitkc_kernel_load_file(
            ctx, enc(path), ctypes.byref(k), ctypes.byref(d)
        )
        return st, k, self.take_diag(d)

    def knobs(self, k, knobs_json=None):
        kn, d = _p(), _p()
        assert self.lib.jitkc_knobs_create(k, ctypes.byref(kn)) == OK
        if knobs_json is None:
            return OK, kn, ""
        st = self.lib.jitkc_knobs_set_json(kn, enc(knobs_json), ctypes.byref(d))
        return st, kn, self.take_diag(d)

    def compile(self, ctx, k, kn, target, fusion_json=None, emit=0):
        o = CompileOptions(ctypes.sizeof(CompileOptions), emit, enc(fusion_json))
        a, d = _p(), _p()
        st = self.lib.jitkc_compile(
            ctx, k, kn, enc(target), ctypes.byref(o), ctypes.byref(a), ctypes.byref(d)
        )
        return st, a, self.take_diag(d)

    def code_object(self, a):
        p, n = _p(), ctypes.c_size_t()
        assert (
            self.lib.jitkc_artifact_code_object(a, ctypes.byref(p), ctypes.byref(n))
            == OK
        )
        return ctypes.string_at(p, n.value)

    def key(self, a):
        return self.lib.jitkc_artifact_key(a).decode()

    def metadata(self, a):
        return self.lib.jitkc_artifact_metadata_json(a).decode()
