#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Leading dimensions of a plain GEMM problem (stride_A / stride_B / stride_C): an
operand whose rows are padded, or that is a view sliced out of a wider buffer.

Covers the path from a problems-file entry to the C ABI: GemmProblem carries the
leading dimensions, GpuGemmRunner lays each host buffer out at its own and reads C
back from its own, GemmDispatcherLib calls dispatcher_run_gemm_strided, and the
tile_engine sweep driver forwards them to its worker and records them in the CSV.
A problem without leading dimensions takes the same calls as before.

No GPU or compiler needed: the kernel library is replaced by one that follows the
C ABI's buffer contract in numpy.
Run: python3 -m pytest -q tests/test_gemm_leading_dim.py
"""

import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

DISPATCHER_DIR = Path(__file__).resolve().parent.parent
GEMM_TE_DIR = DISPATCHER_DIR.parent / "tile_engine" / "ops" / "gemm"
BINDINGS_DIR = DISPATCHER_DIR / "bindings" / "ctypes"
sys.path.insert(0, str(DISPATCHER_DIR / "python"))
sys.path.insert(0, str(GEMM_TE_DIR))
sys.path.insert(0, str(DISPATCHER_DIR / "codegen"))

import gemm_full_benchmark as drv  # noqa: E402
import gemm_utils as gu  # noqa: E402
import run_one_gemm_kernel as worker  # noqa: E402
from gemm_utils import (  # noqa: E402
    GEMM_STRIDE_KEYS,
    GemmDispatcherLib,
    GemmProblem,
    GpuGemmRunner,
    GpuMultiABDRunner,
    gemm_strides_from_dict,
)

M, N, K = 6, 10, 14


def _kernel_name(layout):
    return f"gemm_fp32_{layout}_compv3_cshuffle_intrawave"


def _packed(layout):
    """Packed leading dimensions of A, B, C for ``layout`` at (M, N, K)."""
    return (
        K if layout[0] == "r" else M,
        N if layout[1] == "r" else K,
        N if layout[2] == "r" else M,
    )


def _inputs():
    rng = np.random.RandomState(7)
    return (
        rng.randn(M, K).astype(np.float32),
        rng.randn(K, N).astype(np.float32),
    )


# ------------------------------------------------------------------ GemmProblem


def test_packed_problem_dict_is_unchanged():
    p = GemmProblem(M=4, N=5, K=6)
    assert p.strides == (None, None, None)
    assert p.to_dict() == {"M": 4, "N": 5, "K": 6}
    assert GemmProblem.from_dict({"M": 4, "N": 5, "K": 6}) == p


def test_problem_round_trips_its_strides():
    p = GemmProblem(M=4, N=5, K=6, stride_A=8, stride_C=16)
    assert p.strides == (8, None, 16)
    assert p.to_dict() == {"M": 4, "N": 5, "K": 6, "stride_A": 8, "stride_C": 16}
    assert GemmProblem.from_dict(p.to_dict()) == p
    assert p.flops == GemmProblem(M=4, N=5, K=6).flops


@pytest.mark.parametrize("packed", [0, None, "", "0"])
def test_zero_or_missing_stride_means_packed(packed):
    assert gemm_strides_from_dict({"stride_A": packed, "stride_B": 8}) == {
        "stride_B": 8
    }
    d = {"M": 4, "N": 5, "K": 6, "stride_B": packed}
    assert GemmProblem.from_dict(d) == GemmProblem(M=4, N=5, K=6)
    if packed in (0, None):
        assert GemmProblem(M=4, N=5, K=6, stride_B=packed) == GemmProblem(M=4, N=5, K=6)


def test_strides_from_dict_reads_json_values():
    assert gemm_strides_from_dict({"M": 4, "stride_A": "8", "stride_C": 16.0}) == {
        "stride_A": 8,
        "stride_C": 16,
    }
    assert gemm_strides_from_dict({"M": 4, "N": 5, "K": 6}) == {}


def test_negative_stride_is_rejected():
    with pytest.raises(ValueError, match="stride_B must not be negative"):
        GemmProblem(M=4, N=5, K=6, stride_B=-1)
    with pytest.raises(ValueError, match="stride_C must not be negative"):
        GemmProblem.from_dict({"M": 4, "N": 5, "K": 6, "stride_C": -8})


# ---------------------------------------------------------------- GpuGemmRunner


class _AbiLib:
    """GemmDispatcherLib.run stand-in following the C ABI's buffer contract.

    Reads A and B through their leading dimensions in the kernel's layouts,
    computes C = A @ B in fp32 and writes only the M x N elements of C. A call
    without leading dimensions must use the six positional arguments.
    """

    def __init__(self, layout, status=0):
        self.layout, self.status = layout, status
        self.calls = []

    @staticmethod
    def _index(buf, rows, cols, row_major, stride):
        outer, inner = (rows, cols) if row_major else (cols, rows)
        stride = stride or inner
        assert buf.flags.c_contiguous
        assert buf.size >= (outer - 1) * stride + inner, "host buffer too small"
        return np.arange(outer)[:, None] * stride + np.arange(inner)[None, :]

    def run(self, A_h, B_h, C_h, m, n, k, **strides):
        assert set(strides) in (set(), set(GEMM_STRIDE_KEYS))
        self.calls.append({"bufs": (A_h, B_h, C_h), "strides": strides})
        sa, sb, sc = (strides.get(key, 0) for key in GEMM_STRIDE_KEYS)
        ra, rb, rc = (ch == "r" for ch in self.layout)

        A = A_h.reshape(-1)[self._index(A_h, m, k, ra, sa)]
        B = B_h.reshape(-1)[self._index(B_h, k, n, rb, sb)]
        A = A if ra else A.T
        B = B if rb else B.T
        C = A.astype(np.float32) @ B.astype(np.float32)
        if self.status == 0:
            C_h.reshape(-1)[self._index(C_h, m, n, rc, sc)] = C if rc else C.T
        return self.status, 1.0


def _runner(layout, lib=None):
    r = GpuGemmRunner.__new__(GpuGemmRunner)
    r.lib = lib or _AbiLib(layout)
    r._kernel_name, r._use_ocp = _kernel_name(layout), None
    return r


class _PackedOnlyLib:
    """The six-argument run() every packed caller has always made."""

    def __init__(self):
        self.bufs = None

    def run(self, A_h, B_h, C_h, m, n, k):
        self.bufs = (A_h, B_h, C_h)
        C_h[...] = 1
        return 0, 1.0


@pytest.mark.parametrize("layout", ["rcr", "rrr", "crr", "ccr", "rcc"])
@pytest.mark.parametrize("explicit", [False, True])
def test_packed_problem_makes_the_packed_call(layout, explicit):
    # Leading dimensions given as the packed values are still a packed problem.
    strides = dict(zip(GEMM_STRIDE_KEYS, _packed(layout))) if explicit else {}
    r = _runner(layout, _PackedOnlyLib())
    A, B = _inputs()
    A_h, B_h = r.encode_inputs(A, B)

    res = r.run_encoded(A_h, B_h, GemmProblem(M=M, N=N, K=K, **strides))

    assert res.success and res.output.shape == (M, N)
    assert r.lib.bufs[0] is A_h and r.lib.bufs[1] is B_h
    assert r.lib.bufs[2].shape == ((M, N) if layout[2] == "r" else (N, M))


@pytest.mark.parametrize("layout", ["rcr", "rrr", "crr", "ccr", "rcc"])
@pytest.mark.parametrize(
    "pad",
    [(2, 0, 0), (0, 3, 0), (0, 0, 5), (2, 3, 5), (50, 36, 0)],
    ids=["A", "B", "C", "ABC", "wide-AB"],
)
def test_strided_problem_runs_through_its_leading_dimensions(layout, pad):
    packed = _packed(layout)
    want = tuple(p + extra for p, extra in zip(packed, pad))
    given = {k: s for k, s, extra in zip(GEMM_STRIDE_KEYS, want, pad) if extra}
    r = _runner(layout)
    A, B = _inputs()
    A_h, B_h = r.encode_inputs(A, B)

    res = r.run_encoded(A_h, B_h, GemmProblem(M=M, N=N, K=K, **given))

    assert res.success
    np.testing.assert_allclose(res.output, r.reference(A, B), rtol=1e-5, atol=1e-5)
    (call,) = r.lib.calls
    # Every leading dimension reaches the C ABI resolved, packed ones included.
    assert call["strides"] == dict(zip(GEMM_STRIDE_KEYS, want))

    A_s, B_s, C_s = call["bufs"]
    for buf, src, stride, extra in (
        (A_s, A_h, want[0], pad[0]),
        (B_s, B_h, want[1], pad[1]),
    ):
        outer, inner = src.shape
        if not extra:
            assert buf is src  # a packed operand is handed over as it is
            continue
        assert buf.shape == (outer, stride) and buf.dtype == src.dtype
        np.testing.assert_array_equal(buf[:, :inner], src)
        # Gaps are all-ones bytes, a NaN in fp32: reading one breaks the result.
        assert np.all(buf[:, inner:].view(np.uint8) == 0xFF)
        assert np.isnan(buf[:, inner:]).all()
    c_outer, c_inner = (M, N) if layout[2] == "r" else (N, M)
    assert C_s.shape == (c_outer, want[2])
    assert np.all(C_s[:, c_inner:].view(np.uint8) == 0xA5)  # gaps left in place


def test_strided_output_is_decoded_like_a_packed_one():
    # bf16 C comes back as uint16 and is decoded to fp32, with or without a stride.
    r = GpuGemmRunner.__new__(GpuGemmRunner)
    r._kernel_name, r._use_ocp = "gemm_bf16_rcr_compv3_cshuffle_intrawave", None
    seen = {}

    class _Lib:
        def run(self, A_h, B_h, C_h, m, n, k, **strides):
            seen.update(strides, c_dtype=C_h.dtype, c_shape=C_h.shape)
            C_h[:, :n] = 0x3F80  # 1.0 in bf16
            return 0, 2.0

    r.lib = _Lib()
    A, B = _inputs()
    res = r.run(A, B, GemmProblem(M=M, N=N, K=K, stride_A=K + 2, stride_C=N + 6))

    assert seen == {
        "stride_A": K + 2,
        "stride_B": K,
        "stride_C": N + 6,
        "c_dtype": np.uint16,
        "c_shape": (M, N + 6),
    }
    assert res.output.dtype == np.float32 and res.output.shape == (M, N)
    assert res.output.flags.c_contiguous
    np.testing.assert_array_equal(res.output, np.ones((M, N), np.float32))
    assert res.tflops == pytest.approx(2.0 * M * N * K / 2e-3 / 1e12)


def test_failed_strided_run_reports_its_status():
    r = _runner("rcr", _AbiLib("rcr", status=gu.STATUS_UNSUPPORTED))
    A, B = _inputs()
    res = r.run(A, B, GemmProblem(M=M, N=N, K=K, stride_B=K + 4))
    assert res.unsupported and not res.success
    assert not res.output.any()


def test_write_outside_c_is_an_error():
    class _Sloppy(_AbiLib):
        def run(self, A_h, B_h, C_h, m, n, k, **strides):
            C_h[...] = 0  # also clears the gaps
            return 0, 1.0

    r = _runner("rcr", _Sloppy("rcr"))
    A, B = _inputs()
    with pytest.raises(RuntimeError, match=r"wrote outside the 6x10 elements of C"):
        r.run(A, B, GemmProblem(M=M, N=N, K=K, stride_C=N + 2))


@pytest.mark.parametrize(
    "layout, strides, message",
    [
        ("rcr", {"stride_A": K - 1}, rf"stride_A={K - 1} is outside \[{K}, "),
        ("crr", {"stride_A": M - 1}, rf"stride_A={M - 1} is outside \[{M}, "),
        ("rcr", {"stride_B": K - 1}, rf"stride_B={K - 1} is outside \[{K}, "),
        ("rrr", {"stride_B": N - 1}, rf"stride_B={N - 1} is outside \[{N}, "),
        ("rcr", {"stride_C": N - 1}, rf"stride_C={N - 1} is outside \[{N}, "),
        ("rcr", {"stride_C": 2**31}, rf"stride_C={2**31} is outside \[{N}, "),
    ],
)
def test_stride_outside_the_valid_range_is_rejected(layout, strides, message):
    r = _runner(layout)
    A, B = _inputs()
    with pytest.raises(ValueError, match=message):
        r.run(A, B, GemmProblem(M=M, N=N, K=K, **strides))
    assert not r.lib.calls  # rejected before the kernel library is called


def test_largest_int32_stride_is_accepted():
    # Checked on the helper: a buffer that wide cannot be allocated here.
    assert gu._operand_stride(2**31 - 1, N, "C") == 2**31 - 1
    assert gu._operand_stride(N, N, "C") == N


def test_multi_abd_runner_rejects_leading_dimensions():
    r = GpuMultiABDRunner.__new__(GpuMultiABDRunner)
    with pytest.raises(ValueError, match="does not support leading dimensions"):
        r.run(GemmProblem(M=M, N=N, K=K, stride_A=K + 2))


# ------------------------------------------------------------ GemmDispatcherLib


class _CFunc:
    """A ctypes function stand-in: records its calls, returns ``status``."""

    def __init__(self, status=0):
        self.status, self.calls = status, []
        self.argtypes = self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return self.status


def _cdll(strided=True):
    names = [
        "dispatcher_initialize",
        "dispatcher_get_kernel_count",
        "dispatcher_get_kernel_name",
        "dispatcher_run_gemm",
        "dispatcher_cleanup",
    ] + (["dispatcher_run_gemm_strided"] if strided else [])
    return SimpleNamespace(**{n: _CFunc() for n in names})


def _lib(monkeypatch, strided=True):
    cdll = _cdll(strided)
    monkeypatch.setattr(gu.ctypes, "CDLL", lambda path: cdll)
    return GemmDispatcherLib(Path("libkernel.so")), cdll


def _buffers():
    return tuple(np.zeros(4, np.float32) for _ in range(3))


def test_lib_binds_the_strided_entry_point_when_the_library_has_it(monkeypatch):
    _, cdll = _lib(monkeypatch)
    i64, ptr = ctypes.c_int64, ctypes.c_void_p
    assert cdll.dispatcher_run_gemm_strided.argtypes == [
        ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, ctypes.POINTER(ctypes.c_float),
    ]  # fmt: skip
    assert cdll.dispatcher_run_gemm_strided.restype is ctypes.c_int
    # The packed entry point keeps its signature.
    assert cdll.dispatcher_run_gemm.argtypes == [
        ptr, ptr, ptr, i64, i64, i64, ctypes.POINTER(ctypes.c_float),
    ]  # fmt: skip


@pytest.mark.parametrize("strides", [{}, {"stride_A": 0, "stride_B": 0, "stride_C": 0}])
def test_lib_packed_run_calls_the_packed_entry_point(monkeypatch, strides):
    lib, cdll = _lib(monkeypatch)
    A, B, C = _buffers()
    assert lib.run(A, B, C, 2, 3, 4, **strides) == (0, 0.0)
    (args,) = cdll.dispatcher_run_gemm.calls
    assert [a.value for a in args[:3]] == [X.ctypes.data for X in (A, B, C)]
    assert args[3:6] == (2, 3, 4) and len(args) == 7
    assert not cdll.dispatcher_run_gemm_strided.calls


def test_lib_strided_run_calls_the_strided_entry_point(monkeypatch):
    lib, cdll = _lib(monkeypatch)
    A, B, C = _buffers()
    assert lib.run(A, B, C, 2, 3, 4, stride_A=8, stride_C=16) == (0, 0.0)
    (args,) = cdll.dispatcher_run_gemm_strided.calls
    assert [a.value for a in args[:3]] == [X.ctypes.data for X in (A, B, C)]
    assert args[3:9] == (2, 3, 4, 8, 0, 16) and len(args) == 10
    assert not cdll.dispatcher_run_gemm.calls


def test_lib_built_before_strides_runs_packed_and_names_what_is_missing(monkeypatch):
    lib, cdll = _lib(monkeypatch, strided=False)
    A, B, C = _buffers()
    assert lib.run(A, B, C, 2, 3, 4) == (0, 0.0)
    assert len(cdll.dispatcher_run_gemm.calls) == 1
    with pytest.raises(
        RuntimeError, match="does not expose dispatcher_run_gemm_strided"
    ):
        lib.run(A, B, C, 2, 3, 4, stride_B=8)
    assert len(cdll.dispatcher_run_gemm.calls) == 1  # nothing ran packed instead


# ------------------------------------------------------------- C ABI signature


def _c_params(source, function):
    """Parameter names of ``function``'s definition in C++ ``source``."""
    m = re.search(rf"\bint {function}\(([^)]*)\)\s*\{{", source)
    assert m, f"{function} is not defined"
    return [p.split()[-1].lstrip("*") for p in m.group(1).split(",")]


@pytest.mark.parametrize("name", ["gemm_ctypes_lib.cpp", "streamk_gemm_ctypes_lib.cpp"])
def test_bridges_export_the_strided_entry_point(name):
    src = (BINDINGS_DIR / name).read_text()
    # The order GemmDispatcherLib passes its arguments in.
    assert _c_params(src, "dispatcher_run_gemm_strided") == [
        "A", "B", "C", "M", "N", "K", "stride_A", "stride_B", "stride_C", "time_ms",
    ]  # fmt: skip
    assert _c_params(src, "dispatcher_run_gemm") == [
        "A", "B", "C", "M", "N", "K", "time_ms",
    ]  # fmt: skip
    # The packed entry point is the strided one with every operand packed.
    assert (
        "return dispatcher_run_gemm_strided(A, B, C, M, N, K, 0, 0, 0, time_ms);" in src
    )
    assert '#include "gemm_leading_dim.hpp"' in src
    for operand in ("a_span", "b_span", "c_span"):
        assert f"{operand}.bytes" in src
    # Only the elements of a strided C are copied back into the caller's buffer.
    assert "copy_gemm_operand(C_host, c_stage.get(), c_span, sizeof(CDataType));" in src


def test_preshuffle_kernel_reports_a_strided_b_as_unsupported():
    src = (BINDINGS_DIR / "gemm_ctypes_lib.cpp").read_text()
    body = src[src.index("int dispatcher_run_gemm_strided(") :]
    guard = body[body.index("if constexpr(SelectedKernel::Preshuffle)") :]
    # Decided before a kernel is selected or any buffer is allocated.
    assert guard.index("!b_span.packed()") < guard.index("select_kernel(problem)")
    assert guard.index("!b_span.packed()") < guard.index("hipMalloc")
    first_return = re.search(r"return\s+(-?\d+)\s*;", guard)
    assert int(first_return.group(1)) == gu.STATUS_UNSUPPORTED


def test_tile_kernel_instance_only_takes_packed_operands():
    # TileKernelInstance has no leading-dimension arguments to launch with, and
    # no stub kernel to instantiate it in a unit test, so its gate is pinned here.
    src = (
        DISPATCHER_DIR / "include/ck_tile/dispatcher/backends/tile_backend.hpp"
    ).read_text()
    supports = src[
        src.index("bool supports(const Problem& problem) const override") : src.index(
            "std::string get_name() const override"
        )
    ]
    gate = "if(!has_packed_gemm_strides(key_, problem))\n            return false;"
    # Decided before any tile or vector-width rule can accept the problem.
    assert gate in supports[: supports.index("Tile-divisibility gate")]


# ---------------------------------------------------------- sweep driver, worker


LEGACY_CSV_FIELDS = [
    "kernel", "problem_idx", "M", "N", "K", "device",
    "latency_ms", "tflops", "non_zero", "max_rel", "verified",
]  # fmt: skip
STRIDED = {"M": 64, "N": 32, "K": 16, "stride_A": 24, "stride_C": 48}
PACKED = {"M": 64, "N": 32, "K": 16}


def test_problem_dims_keeps_only_the_strides_that_are_set():
    entry = {**STRIDED, "stride_B": 0, "name": "padded", "calls": 12}
    assert drv.problem_dims(entry) == STRIDED
    assert drv.problem_dims({"M": "64", "N": 32.0, "K": 16, "stride_B": None}) == PACKED
    assert drv.problem_dims(entry, leading_dims=False) == PACKED
    with pytest.raises(ValueError, match="stride_A must not be negative"):
        drv.problem_dims({**PACKED, "stride_A": -1})


class _Popen:
    """subprocess.Popen stand-in: records each worker payload and reports every
    kernel of it as measured."""

    def __init__(self):
        self.payloads, self.returncode = [], 0

    def __call__(self, *args, **kwargs):
        return self

    def communicate(self, input=None, timeout=None):
        payload = json.loads(input)
        self.payloads.append(payload)
        out = [
            {"idx": i, "ok": True, "ms": 1.0, "tflops": 2.0, "non_zero": 5}
            for i in range(len(payload["items"]))
        ]
        return "\n".join(map(json.dumps, out)).encode(), b""

    def poll(self):
        return self.returncode


def _args():
    return drv.argparse.Namespace(
        verify=False, verify_tol=0.02, kernel_timeout=30, batch_size=20
    )


def _kernel(name="k0"):
    return SimpleNamespace(name=name, variant="standard"), f"/{name}.so"


def _benchmark(monkeypatch, tmp_path, problems, **kw):
    """Run ``problems`` on one stubbed kernel; returns (payloads, rows, csv lines)."""
    popen = _Popen()
    monkeypatch.setattr(subprocess, "Popen", popen)
    rows = []
    stats = drv.benchmark_on_devices(
        problems, [[0]] * len(problems), [_kernel()], ["0"], _args(), "w.py", {},
        tmp_path / "out.csv", measured=rows, title="test", **kw,
    )  # fmt: skip
    assert (stats["measurements"], stats["failures"]) == (len(problems), 0)
    return popen.payloads, rows, (tmp_path / "out.csv").read_text().splitlines()


def test_batch_forwards_the_strides_and_records_them(monkeypatch):
    popen = _Popen()
    monkeypatch.setattr(subprocess, "Popen", popen)
    cfg, lib = _kernel()
    rows, _, n_fail, n_skip = drv._run_batch_on_device(
        0, (3, drv.problem_dims(STRIDED), [(0, cfg, lib)]), _args(), "w.py", {}
    )
    assert (n_fail, n_skip) == (0, 0)
    (payload,) = popen.payloads
    assert payload["items"][0]["problem"] == STRIDED
    (row,) = rows
    assert {k: row[k] for k in STRIDED} == STRIDED
    assert "stride_B" not in row


def test_batch_row_of_a_packed_problem_is_unchanged(monkeypatch):
    popen = _Popen()
    monkeypatch.setattr(subprocess, "Popen", popen)
    cfg, lib = _kernel()
    rows, *_ = drv._run_batch_on_device(
        0, (3, drv.problem_dims(PACKED), [(0, cfg, lib)]), _args(), "w.py", {}
    )
    (payload,) = popen.payloads
    assert payload["items"][0]["problem"] == PACKED
    assert rows == [
        {
            "kernel": "k0",
            "problem_idx": 3,
            "M": 64,
            "N": 32,
            "K": 16,
            "device": 0,
            "latency_ms": 1.0,
            "tflops": 2.0,
            "non_zero": 5,
            "max_rel": "",
            "verified": "",
        }
    ]


def test_packed_run_writes_the_csv_it_always_did(monkeypatch, tmp_path):
    assert drv.CSV_FIELDS == LEGACY_CSV_FIELDS
    payloads, _, lines = _benchmark(monkeypatch, tmp_path, [PACKED, {**PACKED, "M": 8}])
    assert [p["items"][0]["problem"] for p in payloads] == [PACKED, {**PACKED, "M": 8}]
    assert lines[0] == ",".join(LEGACY_CSV_FIELDS)
    assert sorted(lines[1:]) == [
        "k0,0,64,32,16,0,1.0,2.0,5,,",
        "k0,1,8,32,16,0,1.0,2.0,5,,",
    ]


def test_strided_run_appends_the_stride_columns(monkeypatch, tmp_path):
    # One strided problem is enough: the columns then hold every problem's
    # leading dimensions, empty where an operand is packed.
    payloads, rows, lines = _benchmark(monkeypatch, tmp_path, [PACKED, STRIDED])
    assert [p["items"][0]["problem"] for p in payloads] == [PACKED, STRIDED]
    assert lines[0] == ",".join(LEGACY_CSV_FIELDS + list(GEMM_STRIDE_KEYS))
    assert sorted(lines[1:]) == [
        "k0,0,64,32,16,0,1.0,2.0,5,,,,,",
        "k0,1,64,32,16,0,1.0,2.0,5,,,24,,48",
    ]
    by_problem = {row["problem_idx"]: row for row in rows}
    assert not set(GEMM_STRIDE_KEYS) & set(by_problem[0])
    assert {k: by_problem[1][k] for k in ("stride_A", "stride_C")} == {
        "stride_A": 24,
        "stride_C": 48,
    }


def test_stride_columns_follow_a_drivers_own_columns(monkeypatch, tmp_path):
    _, _, lines = _benchmark(monkeypatch, tmp_path, [STRIDED], extra_fields=("run_k",))
    assert lines[0] == ",".join(LEGACY_CSV_FIELDS + ["run_k"] + list(GEMM_STRIDE_KEYS))
    assert lines[1] == "k0,0,64,32,16,0,1.0,2.0,5,,,,24,,48"


def test_worker_that_ignores_strides_is_not_sent_them(monkeypatch, tmp_path):
    # The MX driver's worker runs packed operands only: no row may report a
    # leading dimension that was not applied.
    payloads, rows, lines = _benchmark(
        monkeypatch, tmp_path, [STRIDED], leading_dims=False
    )
    assert payloads[0]["items"][0]["problem"] == PACKED
    assert lines == [",".join(LEGACY_CSV_FIELDS), "k0,0,64,32,16,0,1.0,2.0,5,,"]
    assert not set(GEMM_STRIDE_KEYS) & set(rows[0])


def test_mx_driver_opts_out_of_leading_dimensions():
    src = (GEMM_TE_DIR / "mx_gemm_full_benchmark.py").read_text()
    call = src[src.index("gfb.benchmark_on_devices(") :]
    assert "leading_dims=False" in call[: call.index("\n    )\n")]


# Problems the stub driver of test_gemm_search_cli.py pairs with its kernels.
RUN_PACKED = {"M": 512, "N": 512, "K": 512}
RUN_STRIDED = {"M": 1024, "N": 512, "K": 256, "stride_A": 320, "stride_C": 640}


def test_driver_run_carries_a_problems_file_strides_to_the_workers(
    monkeypatch, capsys, tmp_path
):
    import test_gemm_search_cli as cli

    rc, _, built, calls = cli._main(
        monkeypatch, capsys, tmp_path, problems=[RUN_PACKED, RUN_STRIDED]
    )
    assert rc == 0 and built
    assert {json.dumps(c["prob"], sort_keys=True) for c in calls} == {
        json.dumps(p, sort_keys=True) for p in (RUN_PACKED, RUN_STRIDED)
    }
    header, *lines = (tmp_path / "out.csv").read_text().splitlines()
    assert header == ",".join(LEGACY_CSV_FIELDS + list(GEMM_STRIDE_KEYS))
    tails = {line.split(",")[1]: line.split(",")[-3:] for line in lines}
    assert tails == {"0": ["", "", ""], "1": ["320", "", "640"]}


def test_search_mode_rejects_a_strided_problems_file(monkeypatch, capsys, tmp_path):
    # The search names and rebuilds a problem from M, N and K alone; it must not
    # search the packed problem in place of the one asked for.
    import test_gemm_search_cli as cli

    rc, out, built, calls, _ = cli._search(
        monkeypatch, capsys, tmp_path, problems=[RUN_PACKED, RUN_STRIDED]
    )
    assert rc == 1 and not built and not calls
    assert "search mode does not support leading dimensions" in out.out
    assert "1 problems set them: 1024x512x256" in out.out


@pytest.mark.parametrize("layout", ["rcr", "rrr"])
def test_worker_runs_and_verifies_a_strided_problem(monkeypatch, capsys, layout):
    lib = _AbiLib(layout)
    monkeypatch.setattr(
        worker, "GpuGemmRunner", lambda lib_path, arch=None: _runner(layout, lib)
    )
    packed = _packed(layout)
    prob = {
        "M": M,
        "N": N,
        "K": K,
        "stride_A": packed[0] + 4,
        "stride_B": packed[1] + 2,
    }

    worker._run_one(
        0, "/k.so", prob, _kernel_name(layout), verify=True, verify_tol=1e-5
    )

    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["verified"], result
    assert result["max_rel"] < 1e-6
    (call,) = lib.calls
    assert call["strides"] == {
        "stride_A": packed[0] + 4,
        "stride_B": packed[1] + 2,
        "stride_C": packed[2],
    }
