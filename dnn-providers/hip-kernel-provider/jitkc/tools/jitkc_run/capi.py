# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ctypes binding of the jitkc C API (include/jitkc/jitkc.h), as much as `jitkc-tools run` needs.

No GPU here: load, knobs, check, check_args, compile, artifact metadata, kernarg packing and launch
dims. The library is libjitkc.so from the build dir (or $JITKC_LIB); it finds jitkc-worker beside
itself, so compiles run in the supervised worker by default (the host process never runs LLVM).
"""
import atexit
import ctypes
import json
import os

JITKC_OK = 0
STATUS = {
    0: "ok",
    1: "invalid_argument",
    2: "parse",
    3: "unsupported",
    4: "generate",
    5: "compile",
    6: "io",
    7: "internal",
    8: "worker",
    9: "runtime",
}
EMIT = {"bir": 1, "llvm": 2, "isa": 4}

vp, cp = ctypes.c_void_p, ctypes.c_char_p


class JitkcError(RuntimeError):
    """A failing C API call: `stage` (what jitkc-tools run was doing), C status name, diagnostic text."""

    def __init__(self, stage, status, message):
        self.stage, self.status, self.message = (
            stage,
            STATUS.get(status, str(status)),
            message,
        )
        super().__init__("%s: %s: %s" % (stage, self.status, message))


class _CtxOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("std_dir", cp),
        ("module_paths", ctypes.POINTER(cp)),
        ("module_path_count", ctypes.c_size_t),
        ("worker_pool_size", ctypes.c_uint32),
        ("worker_deadline_ms", ctypes.c_uint32),
        ("worker_memory_cap_bytes", ctypes.c_uint64),
        ("worker_path", cp),
    ]


class _CompileOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("emit", ctypes.c_uint32),
        ("fusion_json", cp),
    ]


_SIGS = [
    ("jitkc_build_id", [], cp),
    ("jitkc_target_facts_json", [cp], cp),
    ("jitkc_diag_message", [vp], cp),
    ("jitkc_diag_destroy", [vp], None),
    (
        "jitkc_context_create",
        [ctypes.POINTER(_CtxOptions), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    ("jitkc_context_destroy", [vp], None),
    (
        "jitkc_kernel_load_file",
        [vp, cp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    ("jitkc_kernel_destroy", [vp], None),
    ("jitkc_kernel_schema_json", [vp], cp),
    ("jitkc_knobs_create", [vp, ctypes.POINTER(vp)], ctypes.c_int),
    ("jitkc_knobs_destroy", [vp], None),
    ("jitkc_knobs_set_json", [vp, cp, ctypes.POINTER(vp)], ctypes.c_int),
    ("jitkc_check", [vp, vp, cp, ctypes.POINTER(vp)], ctypes.c_int),
    (
        "jitkc_compile",
        [
            vp,
            vp,
            vp,
            cp,
            ctypes.POINTER(_CompileOptions),
            ctypes.POINTER(vp),
            ctypes.POINTER(vp),
        ],
        ctypes.c_int,
    ),
    ("jitkc_artifact_destroy", [vp], None),
    (
        "jitkc_artifact_load",
        [vp, ctypes.c_size_t, cp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    (
        "jitkc_artifact_code_object",
        [vp, ctypes.POINTER(vp), ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    ),
    ("jitkc_artifact_symbol", [vp], cp),
    ("jitkc_artifact_metadata_json", [vp], cp),
    ("jitkc_artifact_key", [vp], cp),
    ("jitkc_artifact_text", [vp, cp], cp),
    ("jitkc_args_create", [ctypes.POINTER(vp)], ctypes.c_int),
    ("jitkc_args_destroy", [vp], None),
    ("jitkc_args_set_ptr", [vp, cp, vp], ctypes.c_int),
    ("jitkc_args_set_int", [vp, cp, ctypes.c_int64], ctypes.c_int),
    ("jitkc_args_set_float", [vp, cp, ctypes.c_double], ctypes.c_int),
    ("jitkc_kernel_check_args", [vp, vp, cp, vp, ctypes.POINTER(vp)], ctypes.c_int),
    (
        "jitkc_kernel_load",
        [vp, cp, cp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    (
        "jitkc_kernel_resolve_json",
        [vp, vp, cp, vp, ctypes.POINTER(cp), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    (
        "jitkc_kernel_bind_json",
        [vp, vp, cp, cp, ctypes.POINTER(cp), ctypes.POINTER(vp)],
        ctypes.c_int,
    ),
    ("jitkc_artifact_check_args", [vp, vp, ctypes.POINTER(vp)], ctypes.c_int),
    (
        "jitkc_artifact_pack_kernargs",
        [
            vp,
            vp,
            vp,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(vp),
        ],
        ctypes.c_int,
    ),
    (
        "jitkc_artifact_launch_dims",
        [
            vp,
            vp,
            ctypes.c_uint32 * 3,
            ctypes.c_uint32 * 3,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(vp),
        ],
        ctypes.c_int,
    ),
]


# The shared library's file name: libjitkc.so; Windows: jitkc.dll (MSVC / clang-cl), libjitkc.dll (MinGW).
LIB_NAMES = ("jitkc.dll", "libjitkc.dll") if os.name == "nt" else ("libjitkc.so",)


def library_in(build_dir):
    """<build_dir>/<the library> (a build directory), or <build_dir>/lib/<the library> (an install prefix), or None."""
    for sub in ("", "lib", "lib64", "bin"):
        for n in LIB_NAMES:
            if build_dir and os.path.exists(os.path.join(build_dir, sub, n)):
                return os.path.join(build_dir, sub, n)
    return None


def find_library(build_dir=None):
    """$JITKC_LIB, else <build_dir>/libjitkc.so, else $JITKC_BUILD/libjitkc.so (Windows: jitkc.dll)."""
    if os.environ.get("JITKC_LIB"):
        return os.environ["JITKC_LIB"]
    for d in (build_dir, os.environ.get("JITKC_BUILD")):
        if p := library_in(d):
            return p
    raise JitkcError(
        "setup",
        6,
        "%s not found: pass --build DIR or set JITKC_BUILD / JITKC_LIB" % LIB_NAMES[0],
    )


class Api:
    """One library handle and one compile context."""

    def __init__(self, build_dir=None):
        self.path = find_library(build_dir)
        L = self.lib = ctypes.CDLL(self.path)
        for name, args, res in _SIGS:
            fn = getattr(L, name)
            fn.argtypes, fn.restype = args, res
        o = _CtxOptions()
        o.struct_size = ctypes.sizeof(_CtxOptions)
        self.ctx = vp()
        self._ok(
            L.jitkc_context_create(ctypes.byref(o), ctypes.byref(self.ctx)),
            None,
            "context",
        )
        # Destroy the context (and so stop its compile workers) before the interpreter exits, so a tool that waits
        # for every child process of the run (a profiler, for example) is not left waiting on an idle worker.
        atexit.register(self.close)

    def close(self):
        if getattr(self, "ctx", None) is not None and self.ctx.value:
            self.lib.jitkc_context_destroy(self.ctx)
            self.ctx = vp()

    def _ok(self, st, diag, stage):
        if st != JITKC_OK:
            msg = ""
            if diag is not None and diag.value:
                msg = (self.lib.jitkc_diag_message(diag) or b"").decode()
                self.lib.jitkc_diag_destroy(diag)
            raise JitkcError(stage, st, msg)

    def build_id(self):
        return self.lib.jitkc_build_id().decode()

    def target_facts(self, target):
        s = self.lib.jitkc_target_facts_json(target.encode())
        return json.loads(s) if s else None

    def load(self, descriptor_path):
        k, d = vp(), vp()
        self._ok(
            self.lib.jitkc_kernel_load_file(
                self.ctx, descriptor_path.encode(), ctypes.byref(k), ctypes.byref(d)
            ),
            d,
            "load",
        )
        return Kernel(self, k)

    def load_text(self, descriptor_json, kernel_text):
        """A kernel from memory (jitkc_kernel_load); module_paths cannot be resolved."""
        k, d = vp(), vp()
        self._ok(
            self.lib.jitkc_kernel_load(
                self.ctx,
                descriptor_json.encode(),
                kernel_text.encode(),
                ctypes.byref(k),
                ctypes.byref(d),
            ),
            d,
            "load",
        )
        return Kernel(self, k)


class Kernel:
    def __init__(self, api, handle):
        self.api, self.h = api, handle
        self.schema = json.loads(api.lib.jitkc_kernel_schema_json(handle))

    def knobs(self, values):
        """jitkc_knobs from a dict: unknown names and out-of-domain values fail here (stage 'knobs')."""
        L, kn, d = self.api.lib, vp(), vp()
        self.api._ok(L.jitkc_knobs_create(self.h, ctypes.byref(kn)), None, "knobs")
        st = L.jitkc_knobs_set_json(
            kn, json.dumps(values or {}).encode(), ctypes.byref(d)
        )
        if st != JITKC_OK:
            L.jitkc_knobs_destroy(kn)
            self.api._ok(st, d, "knobs")
        return Knobs(self.api, kn)

    def check(self, knobs, target):
        """Knob domains and constraints for the target (stage 'constraints')."""
        d = vp()
        self.api._ok(
            self.api.lib.jitkc_check(self.h, knobs.h, target.encode(), ctypes.byref(d)),
            d,
            "constraints",
        )

    def check_args(self, knobs, target, scalars):
        """Param facts and applicability for these runtime values, before any compile (stage 'applicability')."""
        a = Args(
            self.api,
            scalars=scalars,
            types={p["name"]: p["type"] for p in self.schema["params"]},
        )
        try:
            d = vp()
            self.api._ok(
                self.api.lib.jitkc_kernel_check_args(
                    self.h, knobs.h, target.encode(), a.h, ctypes.byref(d)
                ),
                d,
                "applicability",
            )
        finally:
            a.close()

    def resolve(self, knobs, target, scalars):
        """The descriptor's lets and pointer params' tensors for these runtime values (jitkc_kernel_resolve_json):
        {"let": {name: value}, "tensors": {param: {"dims": [...], "strides": [...]}}}; null where a name is missing.
        """
        a = Args(
            self.api,
            scalars=scalars,
            types={p["name"]: p["type"] for p in self.schema["params"]},
        )
        try:
            out, d = cp(), vp()
            self.api._ok(
                self.api.lib.jitkc_kernel_resolve_json(
                    self.h,
                    knobs.h if knobs else None,
                    target.encode(),
                    a.h,
                    ctypes.byref(out),
                    ctypes.byref(d),
                ),
                d,
                "tensors",
            )
            return json.loads(out.value)
        finally:
            a.close()

    def bind_op(self, problem, knobs, target):
        """The kernel's runtime names for an operation problem (jitkc_kernel_bind_json): {kernel name: value}.
        knobs None: knob-dependent entries are null (a first pass that finds the knobs the problem sets).
        """
        out, d = cp(), vp()
        self.api._ok(
            self.api.lib.jitkc_kernel_bind_json(
                self.h,
                knobs.h if knobs else None,
                target.encode(),
                json.dumps(problem).encode(),
                ctypes.byref(out),
                ctypes.byref(d),
            ),
            d,
            "op",
        )
        return json.loads(out.value)["values"]

    def compile(self, knobs, target, fusion_json=None, emit=()):
        L, art, d = self.api.lib, vp(), vp()
        o = _CompileOptions(
            ctypes.sizeof(_CompileOptions),
            sum(EMIT[e] for e in emit),
            fusion_json.encode() if fusion_json else None,
        )
        self.api._ok(
            L.jitkc_compile(
                self.api.ctx,
                self.h,
                knobs.h,
                target.encode(),
                ctypes.byref(o),
                ctypes.byref(art),
                ctypes.byref(d),
            ),
            d,
            "compile",
        )
        return Artifact(self.api, art)


class Knobs:
    def __init__(self, api, h):
        self.api, self.h = api, h

    def close(self):
        if self.h:
            self.api.lib.jitkc_knobs_destroy(self.h)
            self.h = None


class Args:
    """jitkc_args by descriptor param name. scalars: name -> int|float (by the param's declared type)."""

    def __init__(self, api, ptrs=None, scalars=None, types=None):
        self.api, self.h = api, vp()
        L = api.lib
        L.jitkc_args_create(ctypes.byref(self.h))
        for n, p in (ptrs or {}).items():
            L.jitkc_args_set_ptr(self.h, n.encode(), vp(p))
        for n, v in (scalars or {}).items():
            t = (types or {}).get(n)
            if t in ("f32", "f64", "f16", "bf16") or (
                t is None and isinstance(v, float)
            ):
                L.jitkc_args_set_float(self.h, n.encode(), float(v))
            else:
                L.jitkc_args_set_int(self.h, n.encode(), int(v))

    def close(self):
        if self.h:
            self.api.lib.jitkc_args_destroy(self.h)
            self.h = None


class Artifact:
    def __init__(self, api, h):
        self.api, self.h = api, h
        L = api.lib
        self.meta = json.loads(L.jitkc_artifact_metadata_json(h))
        self.symbol = L.jitkc_artifact_symbol(h).decode()
        self.key = L.jitkc_artifact_key(h).decode()

    @staticmethod
    def from_files(api, prefix):
        """A previously written artifact: <prefix>.co + <prefix>.json (jitkc compile -o PREFIX)."""
        co = open(prefix + ".co", "rb").read()
        meta = open(prefix + ".json").read()
        h, d = vp(), vp()
        buf = ctypes.create_string_buffer(co, len(co))
        api._ok(
            api.lib.jitkc_artifact_load(
                buf, len(co), meta.encode(), ctypes.byref(h), ctypes.byref(d)
            ),
            d,
            "artifact_load",
        )
        return Artifact(api, h)

    def code_object(self):
        p, n = vp(), ctypes.c_size_t()
        self.api.lib.jitkc_artifact_code_object(
            self.h, ctypes.byref(p), ctypes.byref(n)
        )
        return ctypes.string_at(p, n.value)

    def text(self, what):
        s = self.api.lib.jitkc_artifact_text(self.h, what.encode())
        return s.decode() if s else None

    def bind(self, ptrs, scalars):
        """Checks facts/applicability, packs kernargs and evaluates launch dims. Returns (kernargs bytes, grid, block, lds)."""
        L = self.api.lib
        types = {p["name"]: p["type"] for p in self.meta["params"]}
        a = Args(self.api, ptrs, scalars, types)
        try:
            d = vp()
            self.api._ok(
                L.jitkc_artifact_check_args(self.h, a.h, ctypes.byref(d)),
                d,
                "applicability",
            )
            size = ctypes.c_size_t()
            d = vp()
            self.api._ok(
                L.jitkc_artifact_pack_kernargs(
                    self.h, a.h, None, 0, ctypes.byref(size), ctypes.byref(d)
                ),
                d,
                "kernargs",
            )
            buf = (ctypes.c_uint8 * max(1, size.value))()
            d = vp()
            self.api._ok(
                L.jitkc_artifact_pack_kernargs(
                    self.h, a.h, buf, size, ctypes.byref(size), ctypes.byref(d)
                ),
                d,
                "kernargs",
            )
            grid, block, lds = (
                (ctypes.c_uint32 * 3)(),
                (ctypes.c_uint32 * 3)(),
                ctypes.c_uint32(),
            )
            d = vp()
            self.api._ok(
                L.jitkc_artifact_launch_dims(
                    self.h, a.h, grid, block, ctypes.byref(lds), ctypes.byref(d)
                ),
                d,
                "launch_dims",
            )
            return bytes(buf)[: size.value], tuple(grid), tuple(block), lds.value
        finally:
            a.close()
