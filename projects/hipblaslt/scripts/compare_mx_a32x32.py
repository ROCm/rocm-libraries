#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare the 1x32 and 32x32 A scale modes of the gfx950 fp8 (E4M3) MX GEMM.

Both runs use identical A data, B data and B scales (HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
1001), and the same logical A scales: one e8m0 value per 32 (M) x 32 (K) block.

  before: scaleA mode 1001. The block scale is replicated over the existing rows of its 32-row
          group, padded and pre-swizzled with the gfx950 layout (the 1001 contract).
  after:  scaleA mode 1020 (HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT). The ceil(M/32) x Kbp
          byte matrix is passed with the 8 K blocks of every 8-byte group interleaved as
          S0,S4,S1,S5,S2,S6,S3,S7; M may be any positive value.

The script reports whether D is bitwise identical, the selected kernels (for information), the
time and TFLOPS, and the error of both runs against a numpy fp32 reference, which runs for every
size that fits --ref-max-flops.

Verdict, one per size and for the whole run (exit status in parentheses):
  * FAIL (1): a run raised an error; D of either run is all zero or not finite; the reference
    error is above --tolerance; or D is not bitwise equal although both runs picked the same
    kernel (after the MXAE8B32x32 -> MXAE8B32 name normalization).
  * UNVERIFIED (2): nothing failed, but nothing proves D right either: the reference was skipped
    (size over --ref-max-flops) and the kernels differ or a name is unavailable, so the summation
    order may legitimately differ and the bitwise comparison says nothing.
  * PASS (0): every size passed, which needs the reference within tolerance, or the same kernel
    and a bitwise equal D. A different kernel with a bitwise mismatch passes on the reference.
  The run's verdict is FAIL if any size fails, else UNVERIFIED if any size is unverified, else PASS.

Timing mirrors `hipblaslt-bench --rotating 512`: one hipEvent pair brackets --batch back-to-back
launches (the time per launch is reported, so host launch latency of the ctypes calls is not
timed one launch at a time), and the launches cycle through independent buffer sets whose total
footprint is --rotating-mb, so A, B, D and the scales miss the data caches (L2 and MALL). The
bench's --flush only flushes the instruction cache; rotation is what defeats the data caches. The
workspace limit (128 MB) and the single requested heuristic result match the bench defaults, so
the selected kernels match too. The comparison itself uses set 0; the other sets are copies.
Order: before, after, after, before, to cancel linear drift. Small sizes (roughly below 20 us per
launch) are bound by the host cost of issuing a launch through ctypes and hipBLASLt, not by the
kernel, so their times and TFLOPS say little about the kernels; compare the large sizes.

Usage (GPU 0 is used unless HIP_VISIBLE_DEVICES is already set):

  python3 compare_mx_a32x32.py [--sizes MxNxK,...] [--tolerance T] [--ref-max-flops F] [--seed N]
  python3 compare_mx_a32x32.py --self-test      # no GPU needed

Notes:
  * Libraries: --hipblaslt-lib / HIPBLASLT_LIB and --hip-lib / HIP_LIB override the defaults (the
    build tree's libhipblaslt.so and /opt/rocm/lib/libamdhip64.so). The build tree's libhipblaslt.so
    locates its own device library relative to itself, so HIPBLASLT_TENSILE_LIBPATH is not needed
    there; set it when the library lives elsewhere.
  * The C API has no kernel name query, so names come from hipblaslt_ext::getKernelNameFromAlgo
    (hipblaslt-ext.hpp), called through ctypes with the x86-64 hidden-return convention for the
    libstdc++ cxx11 std::string (the 32-byte object is read as pointer + size). The lookup is
    best effort: a missing symbol, another architecture, an implausible string or --no-kernel-names
    give the name "unavailable", which only matters to the verdict as described above.
  * K must be a multiple of 32 (K=100, for example, finds no algorithm); M may be any value.
"""

import argparse
import contextlib
import ctypes as C
import io
import os
import platform
import statistics
import sys
from dataclasses import dataclass

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import numpy as np  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HIPBLASLT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_HIPBLASLT_LIB = os.path.join(HIPBLASLT_ROOT, "build/release/library/libhipblaslt.so")
DEFAULT_HIP_LIB = "/opt/rocm/lib/libamdhip64.so"
# Partial M, several K blocks and two large-ish perf shapes (the last one is above the reference budget).
DEFAULT_SIZES = (
    "96x256x288,33x64x256,100x256x512,1000x512x1024,1024x1024x1024,4095x1024x2048,"
    "4096x1024x8192,2048x2048x32768"
)

# Enum values from hipblaslt.h, hipblas-common.h and hip/library_types.h.
OP_N, OP_T = 111, 112
COMPUTE_32F = 2
R_32F, R_16BF, R_8F_E4M3 = 0, 14, 28
DESC_TRANSA, DESC_TRANSB = 0, 1
DESC_A_SCALE_POINTER, DESC_B_SCALE_POINTER = 5, 6
DESC_A_SCALE_MODE, DESC_B_SCALE_MODE = 31, 32
PREF_MAX_WORKSPACE_BYTES = 1
SCALE_BLK32_32_8, SCALE_BLK32X32 = 1001, 1020
HIP_MEMCPY_H2D, HIP_MEMCPY_D2H, HIP_MEMCPY_D2D = 1, 2, 3
# hipblaslt-bench --workspace default.
WORKSPACE_BYTES = 128 << 20
# sizeof(hipblasLtMatmulHeuristicResult_t) and the offsets of workspaceSize and state in it.
HEURISTIC_RESULT_BYTES = 56
HEURISTIC_WORKSPACE_OFFSET = 24
HEURISTIC_STATE_OFFSET = 32
MAX_ROTATING_SETS = 512
# A std::string is 32 bytes (pointer, size, 16 bytes of capacity or inline buffer); a kernel name
# longer than this is taken as a misread object.
STD_STRING_BYTES = 32
MAX_KERNEL_NAME_BYTES = 1 << 14
UNAVAILABLE = "unavailable"
PASS, FAIL, UNVERIFIED = "PASS", "FAIL", "UNVERIFIED"
EXIT_CODES = {PASS: 0, FAIL: 1, UNVERIFIED: 2}
KERNEL_NAME_SYMBOL = "_ZN13hipblaslt_ext21getKernelNameFromAlgoB5cxx11EPvR22_hipblasLtMatmulAlgo_t"


def round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


# ---------------------------------------------------------------------------------------------
# Scale layouts.
# ---------------------------------------------------------------------------------------------
def swizzle_scales_gfx950(scales):
    """Port of DGen::preSwizzleScalesGFX950 for a [rows][kBlocks] uint8 matrix."""
    rows, cols = scales.shape
    padded_rows, padded_cols = round_up(rows, 32), round_up(cols, 8)
    padded = np.zeros((padded_rows, padded_cols), dtype=np.uint8)
    padded[:rows, :cols] = scales
    view = padded.reshape(padded_rows // 32, 2, 16, padded_cols // 8, 2, 4)
    return np.ascontiguousarray(view.transpose(0, 3, 5, 2, 4, 1)).reshape(-1)


def scale_buffer_size_1001(k, mn):
    """blockScaleBufferSize for BLK32_UE8M0_32_8 with K along the rows (dataRow=K, dataCol=MN)."""
    return round_up(ceil_div(k, 32), 8) * round_up(mn, 32)


def scale_buffer_size_1020(k, m):
    """blockScaleBufferSize for BLK32x32_UE8M0 with K along the rows (dataRow=K, dataCol=M)."""
    return ceil_div(m, 32) * round_up(ceil_div(k, 32), 8)


def swizzled_kb(kb):
    """Byte position of K block kb in the 32x32 A scale (C++: mxScale32x32SwizzledKb)."""
    return 8 * (kb // 8) + 2 * (kb % 4) + (kb % 8) // 4


def swizzle_a_scales_32x32(s2, k):
    """Layout of the 1020 mode: ceil(M/32) x Kbp bytes, pad bytes zero, with the 8 K blocks of
    every 8-byte group in the order S0,S4,S1,S5,S2,S6,S3,S7 (byte 2*(kb%4) + (kb%8)/4)."""
    k_blocks_padded = round_up(ceil_div(k, 32), 8)
    padded = np.zeros((s2.shape[0], k_blocks_padded), dtype=np.uint8)
    padded[:, : s2.shape[1]] = s2
    view = padded.reshape(s2.shape[0], k_blocks_padded // 8, 2, 4)
    return np.ascontiguousarray(view.transpose(0, 1, 3, 2)).reshape(-1)


# ---------------------------------------------------------------------------------------------
# Self test (no GPU).
# ---------------------------------------------------------------------------------------------
# (K, rows, expected bytes) from clients/tests/src/scale_buffer_size_gtest.cpp.
SIZE_CASES_1001 = [(32, 1, 256), (224, 1, 256), (255, 1, 256), (256, 1, 256), (256, 31, 256),
                   (256, 32, 256), (256, 33, 512), (257, 1, 512), (288, 1, 512), (288, 33, 1024)]  # fmt: skip
SIZE_CASES_1020 = [(288, 96, 48), (32, 32, 8), (256, 64, 16), (4128, 128, 544), (300, 96, 48)]
# (rows, K): rows off a multiple of 32, K blocks off a multiple of 8, and large K.
SELF_TEST_SHAPES = [(96, 288), (32, 32), (160, 1024), (224, 8192), (100, 416), (33, 40), (1, 32)]


def self_test_scale_sizes():
    failures = 0
    for name, func, cases in (
        ("1001", scale_buffer_size_1001, SIZE_CASES_1001),
        ("1020", scale_buffer_size_1020, SIZE_CASES_1020),
    ):
        for k, rows, expected in cases:
            ok = func(k, rows) == expected
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name} size K={k} rows={rows} bytes={func(k, rows)}")
    return failures


def self_test_layouts(rng):
    """The 1020 interleave against its documented order, and the 1001 swizzle as a permutation."""
    group_order = [0, 4, 1, 5, 2, 6, 3, 7]  # K block (mod 8) stored at each byte of a group.
    failures = 0
    for rows, k in SELF_TEST_SHAPES:
        k_blocks, k_blocks_padded = ceil_div(k, 32), round_up(ceil_div(k, 32), 8)
        s2 = rng.integers(1, 255, size=(ceil_div(rows, 32), k_blocks), dtype=np.uint8)
        got = swizzle_a_scales_32x32(s2, k)
        want = np.zeros((s2.shape[0], k_blocks_padded), dtype=np.uint8)
        for r in range(s2.shape[0]):
            for byte in range(k_blocks_padded):
                kb = byte // 8 * 8 + group_order[byte % 8]
                want[r, byte] = s2[r, kb] if kb < k_blocks else 0
        ok_1020 = got.size == scale_buffer_size_1020(k, rows) and np.array_equal(got, want.reshape(-1))
        scales = rng.integers(1, 255, size=(rows, k_blocks), dtype=np.uint8)
        swizzled = swizzle_scales_gfx950(scales)
        # The GPU run is the real check of the 1001 order; here only size and bytes are checked.
        ok_1001 = swizzled.size == scale_buffer_size_1001(k, rows) and np.array_equal(
            np.sort(swizzled[swizzled != 0]), np.sort(scales[scales != 0])
        )
        failures += not (ok_1020 and ok_1001)
        print(f"{'PASS' if ok_1020 and ok_1001 else 'FAIL'} layouts rows={rows} K={k} "
              f"1020={ok_1020} 1001={ok_1001}")  # fmt: skip
    return failures


# Golden values generated from mxScale32x32SwizzledKb (clients/common/include/mxDataGen.hpp) by a
# host-only C++ snippet compiled outside the repo: it printed the position of every kb in [0, 24)
# and the bytes of the packing loop of generateMXInputA32x32 (clients/common/src/mxDataGen.cpp) for
# M=33, K=416, whose scale of row group rg and K block kb is 1 + rg * 13 + kb. K=416 has 13 K
# blocks padded to Kbp=16 (the pad bytes stay 0) and M=33 has 2 row groups, the last one partial.
# clients/tests/unit/mxdatagen_a32x32_gtest.cpp (smoke_GoldenSwizzleMatchesThePythonScript) pins the
# same two tables to the C++ side; change them together.
GOLDEN_SWIZZLED_KB = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15,
                      16, 18, 20, 22, 17, 19, 21, 23]  # fmt: skip
GOLDEN_PACKED_M, GOLDEN_PACKED_K = 33, 416
GOLDEN_PACKED_BYTES = [1, 5, 2, 6, 3, 7, 4, 8, 9, 13, 10, 0, 11, 0, 12, 0,
                       14, 18, 15, 19, 16, 20, 17, 21, 22, 26, 23, 0, 24, 0, 25, 0]  # fmt: skip


def self_test_golden():
    failures = 0
    ok = [swizzled_kb(kb) for kb in range(len(GOLDEN_SWIZZLED_KB))] == GOLDEN_SWIZZLED_KB
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} golden swizzled K block positions")
    k_blocks = ceil_div(GOLDEN_PACKED_K, 32)
    s2 = np.array(
        [
            [1 + rg * k_blocks + kb for kb in range(k_blocks)]
            for rg in range(ceil_div(GOLDEN_PACKED_M, 32))
        ],
        dtype=np.uint8,
    )
    packed = swizzle_a_scales_32x32(s2, GOLDEN_PACKED_K)
    ok = packed.tolist() == GOLDEN_PACKED_BYTES
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} golden packed bytes M={GOLDEN_PACKED_M} K={GOLDEN_PACKED_K}")
    return failures


def self_test_verdicts():
    """The verdict is a pure function of its evidence, so every failure path is checked here."""
    good = dict(kernels_equal=True, d_defect="", bitwise_equal=True, ref_err=None)
    cases = [
        ("same kernel, bitwise equal, no reference", good, PASS),
        ("reference within tolerance", {**good, "ref_err": 1e-3}, PASS),
        ("different kernel, mismatch, reference within tolerance",
         {**good, "kernels_equal": False, "bitwise_equal": False, "ref_err": 1e-3}, PASS),
        ("unavailable names, mismatch, reference within tolerance",
         {**good, "kernels_equal": None, "bitwise_equal": False, "ref_err": 1e-3}, PASS),
        ("different kernel, reference skipped", {**good, "kernels_equal": False}, UNVERIFIED),
        ("different kernel, mismatch, reference skipped",
         {**good, "kernels_equal": False, "bitwise_equal": False}, UNVERIFIED),
        ("unavailable names, reference skipped", {**good, "kernels_equal": None}, UNVERIFIED),
        ("all zero D", {**good, "d_defect": "after D is all zero"}, FAIL),
        ("NaN D", {**good, "d_defect": "before D is not finite"}, FAIL),
        ("same kernel, bitwise mismatch", {**good, "bitwise_equal": False}, FAIL),
        ("same kernel, bitwise mismatch, reference within tolerance",
         {**good, "bitwise_equal": False, "ref_err": 1e-3}, FAIL),
        ("reference error above tolerance", {**good, "ref_err": 0.5}, FAIL),
        ("reference error NaN", {**good, "ref_err": float("nan")}, FAIL),
        ("run error", {**good, "run_error": "hipMalloc failed"}, FAIL),
    ]  # fmt: skip
    failures = 0
    for name, fields, want in cases:
        got, _ = judge(Evidence(**fields), 1e-2)
        failures += got != want
        print(f"{'PASS' if got == want else 'FAIL'} verdict: {name} -> {got}")
    combined = [(FAIL, UNVERIFIED, PASS), (UNVERIFIED, PASS, PASS), (PASS, PASS, PASS)]
    for states, want in zip(combined, (FAIL, UNVERIFIED, PASS)):
        got = combine_states(states)
        failures += got != want or (EXIT_CODES[got] == 0) != (want == PASS)
        print(f"{'PASS' if got == want else 'FAIL'} verdict: combine {states} -> {got}")
    return failures


def self_test_not_run_report():
    """A size that could not run is reported by its error, without kernel or D lines."""
    args = parse_args([])
    evidence = Evidence(None, "", False, None, run_error="no algorithm")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        print_report([SizeResult(size=(96, 256, 100), evidence=evidence)], args)
    text = out.getvalue()
    kernel_lines = text.split("Kernels")[1]
    ok = "not run, no algorithm" in text
    ok = ok and "D mismatch" not in text and "kernel" not in kernel_lines
    print(f"{'PASS' if ok else 'FAIL'} report of a size that did not run")
    return not ok


def self_test():
    failures = (
        self_test_scale_sizes()
        + self_test_layouts(np.random.default_rng(1))
        + self_test_golden()
        + self_test_verdicts()
        + self_test_not_run_report()
    )
    print("self-test:", "FAIL" if failures else "PASS")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------
# HIP and hipBLASLt bindings (only what this script uses). Resources are registered on an
# ExitStack so they are released on errors too.
# ---------------------------------------------------------------------------------------------
class Hip:
    def __init__(self, path):
        self.lib = C.CDLL(path, mode=C.RTLD_GLOBAL)
        p, sz = C.c_void_p, C.c_size_t
        self._declare("hipMalloc", [C.POINTER(p), sz])
        self._declare("hipFree", [p])
        self._declare("hipMemcpy", [p, p, sz, C.c_int])
        self._declare("hipMemset", [p, C.c_int, sz])
        self._declare("hipDeviceSynchronize", [])
        self._declare("hipEventCreate", [C.POINTER(p)])
        self._declare("hipEventDestroy", [p])
        self._declare("hipEventRecord", [p, p])
        self._declare("hipEventSynchronize", [p])
        self._declare("hipEventElapsedTime", [C.POINTER(C.c_float), p, p])

    def _declare(self, name, argtypes):
        fn = getattr(self.lib, name)
        fn.argtypes, fn.restype = argtypes, C.c_int
        setattr(self, name, self._checked(name, fn))

    @staticmethod
    def _checked(name, fn):
        def call(*args):
            status = fn(*args)
            if status != 0:
                raise RuntimeError(f"{name} failed with hipError_t {status}")

        return call

    def event(self, stack):
        ev = C.c_void_p()
        self.hipEventCreate(C.byref(ev))
        stack.callback(self.hipEventDestroy, ev)
        return ev

    def download(self, ptr, like):
        out = np.empty_like(like)
        self.hipMemcpy(out.ctypes.data_as(C.c_void_p), ptr, out.nbytes, HIP_MEMCPY_D2H)
        return out


class DeviceArena:
    """One device allocation carved into the buffers of a size, grown only when a size needs more.

    The rotating sets need thousands of buffers for small sizes, so allocating each one costs far
    more than the measurement; every size resets the arena and carves its buffers from it.
    """

    ALIGN = 256

    def __init__(self, hip, stack):
        self.hip = hip
        self.base, self.capacity, self.offset = None, 0, 0
        stack.callback(self._release)

    def _release(self):
        if self.base is not None:
            self.hip.hipFree(self.base)
            self.base, self.capacity = None, 0

    def reset(self, nbytes):
        self.offset = 0
        if nbytes <= self.capacity:
            return
        self._release()
        ptr = C.c_void_p()
        self.hip.hipMalloc(C.byref(ptr), nbytes)
        self.base, self.capacity = ptr, nbytes

    @classmethod
    def footprint(cls, nbytes):
        return round_up(nbytes, cls.ALIGN)

    def carve(self, nbytes):
        size = self.footprint(nbytes)
        assert self.offset + size <= self.capacity, "arena was reset with too small a footprint"
        ptr = C.c_void_p(self.base.value + self.offset)
        self.offset += size
        return ptr

    def upload(self, array):
        ptr = self.carve(array.nbytes)
        self.hip.hipMemcpy(ptr, array.ctypes.data_as(C.c_void_p), array.nbytes, HIP_MEMCPY_H2D)
        return ptr

    def copies(self, first, nbytes, count):
        """[first] plus count - 1 buffers holding the same bytes."""
        sets = [first]
        for _ in range(count - 1):
            ptr = self.carve(nbytes)
            self.hip.hipMemcpy(ptr, first, nbytes, HIP_MEMCPY_D2D)
            sets.append(ptr)
        return sets

    def zeroed(self, nbytes):
        ptr = self.carve(nbytes)
        self.hip.hipMemset(ptr, 0, nbytes)
        return ptr


class HipBlasLt:
    def __init__(self, path, use_kernel_names=True):
        self.lib = C.CDLL(path)
        p, sz = C.c_void_p, C.c_size_t
        pp = C.POINTER(p)
        decls = {
            "hipblasLtCreate": [pp],
            "hipblasLtDestroy": [p],
            "hipblasLtMatmulDescCreate": [pp, C.c_int, C.c_int],
            "hipblasLtMatmulDescDestroy": [p],
            "hipblasLtMatmulDescSetAttribute": [p, C.c_int, p, sz],
            "hipblasLtMatrixLayoutCreate": [pp, C.c_int, C.c_uint64, C.c_uint64, C.c_int64],
            "hipblasLtMatrixLayoutDestroy": [p],
            "hipblasLtMatmulPreferenceCreate": [pp],
            "hipblasLtMatmulPreferenceDestroy": [p],
            "hipblasLtMatmulPreferenceSetAttribute": [p, C.c_int, p, sz],
            "hipblasLtMatmulAlgoGetHeuristic": [p, p, p, p, p, p, p, C.c_int, p, C.POINTER(C.c_int)],
            "hipblasLtMatmul": [*([p] * 14), sz, p],
        }
        for name, argtypes in decls.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = argtypes, C.c_int
            setattr(self, name, self._checked(name, fn))
        self.kernel_name_fn = self._find_kernel_name_fn() if use_kernel_names else None

    @staticmethod
    def _checked(name, fn):
        def call(*args):
            status = fn(*args)
            if status != 0:
                raise RuntimeError(f"{name} failed with hipblasStatus_t {status}")

        return call

    def _find_kernel_name_fn(self):
        if platform.machine() != "x86_64":
            print("warning: kernel names need the x86-64 ABI; unavailable", file=sys.stderr)
            return None
        try:
            fn = getattr(self.lib, KERNEL_NAME_SYMBOL)
        except AttributeError:
            print(f"warning: {KERNEL_NAME_SYMBOL} not found; names unavailable", file=sys.stderr)
            return None
        fn.argtypes, fn.restype = [C.c_void_p, C.c_void_p, C.c_void_p], None
        return fn

    def kernel_name(self, handle, result):
        """The kernel name, or UNAVAILABLE; it never raises, as it only informs the verdict."""
        if self.kernel_name_fn is None:
            return UNAVAILABLE
        try:
            # The std::string is returned through a hidden pointer; it is leaked on purpose because
            # the heap buffer of a long name cannot be released safely from here.
            ret = (C.c_char * STD_STRING_BYTES)()
            self.kernel_name_fn(C.addressof(ret), handle, C.addressof(result))
            data_ptr, size = C.c_void_p.from_buffer(ret, 0), C.c_size_t.from_buffer(ret, 8)
            if not data_ptr.value or not 0 < size.value <= MAX_KERNEL_NAME_BYTES:
                return UNAVAILABLE
            return C.string_at(data_ptr.value, size.value).decode(errors="replace")
        except Exception:  # noqa: BLE001
            return UNAVAILABLE


# ---------------------------------------------------------------------------------------------
# One GEMM problem configured with a given A scale mode.
# ---------------------------------------------------------------------------------------------
class Gemm:
    """Layouts, preference and heuristic result of one problem, with one descriptor per buffer set
    (the descriptor holds the scale pointers) so a launch only passes that set's pointers."""

    def __init__(self, blt, handle, stack, m, n, k, a_mode, a_scales, b_scales):
        self.blt, self.handle = blt, handle
        self.layouts = [self._layout(stack, R_8F_E4M3, k, m, k), self._layout(stack, R_8F_E4M3, k, n, k)]
        self.layouts.append(self._layout(stack, R_16BF, m, n, m))
        self.pref = C.c_void_p()
        blt.hipblasLtMatmulPreferenceCreate(C.byref(self.pref))
        stack.callback(blt.hipblasLtMatmulPreferenceDestroy, self.pref)
        limit = C.c_uint64(WORKSPACE_BYTES)
        blt.hipblasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WORKSPACE_BYTES, C.byref(limit), 8)
        self.descs = [self._desc(stack, a_mode, sa, sb) for sa, sb in zip(a_scales, b_scales)]
        self.result = self._heuristic()
        self.workspace_bytes = C.c_size_t.from_buffer(self.result, HEURISTIC_WORKSPACE_OFFSET).value

    def _desc(self, stack, a_mode, a_scale, b_scale):
        desc = C.c_void_p()
        self.blt.hipblasLtMatmulDescCreate(C.byref(desc), COMPUTE_32F, R_32F)
        stack.callback(self.blt.hipblasLtMatmulDescDestroy, desc)
        for attr, value in ((DESC_TRANSA, OP_T), (DESC_TRANSB, OP_N)):
            v = C.c_int32(value)
            self.blt.hipblasLtMatmulDescSetAttribute(desc, attr, C.byref(v), 4)
        for attr, value in ((DESC_A_SCALE_MODE, a_mode), (DESC_B_SCALE_MODE, SCALE_BLK32_32_8)):
            v = C.c_uint32(value)
            self.blt.hipblasLtMatmulDescSetAttribute(desc, attr, C.byref(v), 4)
        for attr, ptr in ((DESC_A_SCALE_POINTER, a_scale), (DESC_B_SCALE_POINTER, b_scale)):
            v = C.c_void_p(ptr.value)
            self.blt.hipblasLtMatmulDescSetAttribute(desc, attr, C.byref(v), 8)
        return desc

    def _layout(self, stack, dtype, rows, cols, ld):
        layout = C.c_void_p()
        self.blt.hipblasLtMatrixLayoutCreate(C.byref(layout), dtype, rows, cols, ld)
        stack.callback(self.blt.hipblasLtMatrixLayoutDestroy, layout)
        return layout

    def _heuristic(self):
        """The top heuristic result, as the bench picks for its default algo method."""
        a, b, d = self.layouts
        result = (C.c_char * HEURISTIC_RESULT_BYTES)()
        count = C.c_int(0)
        self.blt.hipblasLtMatmulAlgoGetHeuristic(
            self.handle, self.descs[0], a, b, d, d, self.pref, 1, result, C.byref(count)
        )
        if count.value < 1:
            raise RuntimeError(
                "hipblasLtMatmulAlgoGetHeuristic returned no algorithm "
                "(K must be a supported size: a multiple of 32)"
            )
        state = C.c_int.from_buffer(result, HEURISTIC_STATE_OFFSET).value
        if state != 0:
            raise RuntimeError(f"heuristic result has hipblasStatus_t {state}")
        return result

    def kernel_name(self):
        return self.blt.kernel_name(self.handle, self.result)

    def run(self, index, a, b, d, workspace):
        la, lb, ld = self.layouts
        alpha, beta = C.c_float(1.0), C.c_float(0.0)
        self.blt.hipblasLtMatmul(
            self.handle, self.descs[index], C.byref(alpha), a, la, b, lb, C.byref(beta), d, ld, d, ld,
            C.addressof(self.result), workspace, self.workspace_bytes, None,
        )  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Data, reference and measurement.
# ---------------------------------------------------------------------------------------------
def random_fp8(rng, shape):
    data = rng.integers(0, 256, size=shape, dtype=np.uint8)
    data[(data & 0x7F) == 0x7F] -= 1  # E4M3 NaN encodings.
    return data


def random_scales(rng, shape):
    return rng.integers(120, 135, size=shape, dtype=np.uint8)


def fp8_e4m3_table():
    table = np.zeros(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exponent, mantissa = (byte >> 3) & 0xF, byte & 0x7
        if exponent == 0:
            table[byte] = sign * mantissa / 8.0 * 2.0**-6
        elif byte & 0x7F == 0x7F:
            table[byte] = np.nan
        else:
            table[byte] = sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
    return table


def dequantize(data, scales, block_rows):
    """data is (R, K) fp8 bytes; scales are [R/block_rows][kBlocks] e8m0 bytes."""
    rows, k = data.shape
    factor = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
    factor = np.repeat(np.repeat(factor, block_rows, axis=0), 32, axis=1)[:rows, :k]
    return fp8_e4m3_table()[data] * factor


def reference_gemm(a, sa, b, sb, chunk_rows=1024):
    """fp32 reference of D = A_deq * B_deq^T, chunked over rows of A, returned as (M, N)."""
    b_deq = dequantize(b, sb, 1)
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.float32)
    for start in range(0, a.shape[0], chunk_rows):
        rows = slice(start, start + chunk_rows)
        a_deq = dequantize(a[rows], sa[start // 32 : (start + chunk_rows) // 32], 32)
        out[rows] = a_deq @ b_deq.T
    return out


def bf16_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rotation_sets(bytes_per_set, args):
    """Buffer sets whose total footprint is --rotating-mb, at least one and at most 512."""
    if args.rotating_mb <= 0:
        return 1
    return min(MAX_ROTATING_SETS, max(1, ceil_div(args.rotating_mb << 20, bytes_per_set)))


def time_batch(hip, events, launch, first, batch, sets):
    """Microseconds per launch of batch back-to-back launches bracketed by one event pair."""
    start, stop = events
    hip.hipEventRecord(start, None)
    for i in range(batch):
        launch((first + i) % sets)
    hip.hipEventRecord(stop, None)
    hip.hipEventSynchronize(stop)
    ms = C.c_float()
    hip.hipEventElapsedTime(C.byref(ms), start, stop)
    return ms.value * 1000.0 / batch


def measure_us(hip, events, launches, sets, args):
    """(median, min) microseconds per launch for before and after; before, after, after, before."""
    for launch in launches.values():
        for i in range(args.warmup):
            launch(i % sets)
    hip.hipDeviceSynchronize()
    samples, first = {"before": [], "after": []}, 0
    for name in ("before", "after", "after", "before"):
        for _ in range(args.iters):
            samples[name].append(time_batch(hip, events, launches[name], first, args.batch, sets))
            first += args.batch
    return {name: (statistics.median(t), min(t)) for name, t in samples.items()}


# ---------------------------------------------------------------------------------------------
# Per-size comparison.
# ---------------------------------------------------------------------------------------------
@dataclass
class Evidence:
    """What the verdict of one size rests on."""

    kernels_equal: object  # True, False, or None when a kernel name is unavailable.
    d_defect: str  # Empty, or what is wrong with D of either run (all zero, not finite).
    bitwise_equal: bool
    ref_err: object  # None when the reference was skipped, else the relative error.
    run_error: str = ""  # Set when the size could not be run.


@dataclass
class SizeResult:
    size: tuple
    evidence: Evidence
    kernels: tuple = (UNAVAILABLE, UNAVAILABLE)
    diff: str = ""
    us: object = None  # {"before": (median, min), "after": (median, min)}, None if not run.
    sets: int = 0


def make_inputs(m, n, k, seed):
    rng = np.random.default_rng(seed)
    k_blocks = ceil_div(k, 32)
    inputs = {
        "a": random_fp8(rng, (m, k)),
        "b": random_fp8(rng, (n, k)),
        "s2": random_scales(rng, (ceil_div(m, 32), k_blocks)),
        "sb": random_scales(rng, (n, k_blocks)),
    }
    inputs["a_scale_before"] = swizzle_scales_gfx950(np.repeat(inputs["s2"], 32, axis=0)[:m])
    inputs["a_scale_after"] = swizzle_a_scales_32x32(inputs["s2"], k)
    inputs["b_scale"] = swizzle_scales_gfx950(inputs["sb"])
    return inputs


def d_defect(outputs):
    """Describe the first run whose D is all zero or not finite, else an empty string."""
    for name, bits in zip(("before", "after"), outputs):
        values = bf16_to_f32(bits)
        if not np.isfinite(values).all():
            return f"{name} D is not finite"
        if not values.any():
            return f"{name} D is all zero"
    return ""


def run_size(hip, blt, handle, arena, m, n, k, args):
    inputs = make_inputs(m, n, k, args.seed)
    assert inputs["a_scale_before"].size == scale_buffer_size_1001(k, m)
    assert inputs["a_scale_after"].size == scale_buffer_size_1020(k, m)
    assert inputs["b_scale"].size == scale_buffer_size_1001(k, n)
    sizes = {name: arr.nbytes for name, arr in inputs.items() if name not in ("s2", "sb")}
    d_bytes = m * n * 2
    sets = rotation_sets(sum(sizes.values()) + d_bytes, args)
    arena.reset(
        sets * sum(arena.footprint(nbytes) for nbytes in (*sizes.values(), d_bytes))
        + arena.footprint(WORKSPACE_BYTES)
    )
    with contextlib.ExitStack() as stack:
        buffers = {}
        for name, nbytes in sizes.items():
            buffers[name] = arena.copies(arena.upload(inputs[name]), nbytes, sets)
        d_sets = arena.copies(arena.zeroed(d_bytes), d_bytes, sets)
        workspace = arena.zeroed(WORKSPACE_BYTES)
        before = Gemm(blt, handle, stack, m, n, k, SCALE_BLK32_32_8,
                      buffers["a_scale_before"], buffers["b_scale"])  # fmt: skip
        after = Gemm(blt, handle, stack, m, n, k, SCALE_BLK32X32,
                     buffers["a_scale_after"], buffers["b_scale"])  # fmt: skip

        def launcher(gemm):
            return lambda i: gemm.run(i, buffers["a"][i], buffers["b"][i], d_sets[i], workspace)

        launches = {"before": launcher(before), "after": launcher(after)}
        outputs, like = [], np.empty((n, m), dtype=np.uint16)
        for name in ("before", "after"):
            hip.hipMemset(d_sets[0], 0, d_bytes)
            launches[name](0)
            hip.hipDeviceSynchronize()
            outputs.append(hip.download(d_sets[0], like))
        events = (hip.event(stack), hip.event(stack))
        kernels = (before.kernel_name(), after.kernel_name())
        evidence = Evidence(
            kernels_equal=kernels_known_equal(kernels),
            d_defect=d_defect(outputs),
            bitwise_equal=np.array_equal(outputs[0], outputs[1]),
            ref_err=reference_error(inputs, outputs, m, n, k, args),
        )
        return SizeResult(
            size=(m, n, k),
            evidence=evidence,
            kernels=kernels,
            diff=describe_diff(*outputs),
            us=measure_us(hip, events, launches, sets, args),
            sets=sets,
        )


def describe_diff(first, second):
    differing = first != second
    count = int(differing.sum())
    if count == 0:
        return "identical"
    x, y = bf16_to_f32(first[differing]), bf16_to_f32(second[differing])
    with np.errstate(invalid="ignore", divide="ignore"):
        abs_diff = np.abs(x - y)
        rel_diff = abs_diff / np.maximum(np.abs(x), np.abs(y))
    nan_count = int(np.isnan(abs_diff).sum())
    finite = ~np.isnan(abs_diff)
    stats = ""
    if finite.any():
        stats = f", max abs {abs_diff[finite].max():.3g}, max rel {np.nanmax(rel_diff):.3g}"
    nan_note = f", {nan_count} with NaN or inf-inf" if nan_count else ""
    return f"{count} differ{stats}{nan_note}, first index {np.argwhere(differing)[0].tolist()}"


def reference_error(inputs, outputs, m, n, k, args):
    """Relative error of both runs against the reference, or None if the size is over the budget."""
    if 2.0 * m * n * k > args.ref_max_flops:
        return None
    # D is column major, so its memory is (N, M).
    ref = reference_gemm(inputs["a"], inputs["s2"], inputs["b"], inputs["sb"]).T
    scale = float(np.max(np.abs(ref)))
    # np.max propagates NaN, so a NaN in D yields a NaN error, which the verdict rejects.
    errors = [float(np.max(np.abs(bf16_to_f32(o) - ref))) / scale for o in outputs]
    return float("nan") if any(np.isnan(errors)) else max(errors)


# ---------------------------------------------------------------------------------------------
# Reporting.
# ---------------------------------------------------------------------------------------------
def tflops(size, us):
    m, n, k = size
    return 2.0 * m * n * k / (us * 1e-6) / 1e12


def label_of(size):
    return "x".join(map(str, size))


def normalize_kernel_name(name):
    """Map the 1020 A-scale token to its 1001 spelling.

    MXAE8B32x32 is the only token that differs in the names of otherwise identical kernels, and it only
    records the scale format, so the tile configuration is the same when the rest of the name is.
    """
    return "_".join("MXAE8B32" if t == "MXAE8B32x32" else t for t in name.split("_"))


def kernels_known_equal(kernels):
    """True or False for two names, None if either is unavailable."""
    if UNAVAILABLE in kernels:
        return None
    return normalize_kernel_name(kernels[0]) == normalize_kernel_name(kernels[1])


def kernel_summary(kernels):
    """Name the kernel tokens that differ; the names are long underscore separated parameter lists."""
    before, after = kernels
    equal = kernels_known_equal(kernels)
    if equal is None:
        return "kernel names unavailable"
    if equal:
        return "same kernel (ignoring the A-scale token)"
    if len(before.split("_")) != len(after.split("_")):
        return "kernels differ (use --full-names)"
    changed = ", ".join(
        a + " -> " + b
        for a, b in zip(normalize_kernel_name(before).split("_"), normalize_kernel_name(after).split("_"))
        if a != b
    )
    return f"kernels differ, only in {changed} (before -> after)"


def judge(e, tolerance):
    """(state, reason) of one size: PASS, FAIL or UNVERIFIED, a pure function of its evidence."""
    if e.run_error:
        return FAIL, f"run error: {e.run_error}"
    if e.d_defect:
        return FAIL, e.d_defect
    if e.ref_err is not None and not e.ref_err <= tolerance:
        return FAIL, f"reference error {e.ref_err:.2e} not within {tolerance:g}"
    if e.kernels_equal and not e.bitwise_equal:
        return FAIL, "D is not bitwise equal with the same kernel"
    if e.ref_err is not None:
        return PASS, "reference"
    if e.kernels_equal:
        return PASS, "same kernel, bitwise equal"
    return UNVERIFIED, "reference skipped and the kernels differ or are unknown"


def combine_states(states):
    if FAIL in states:
        return FAIL
    return UNVERIFIED if UNVERIFIED in states else PASS


def print_report(results, args):
    print(
        "\nTFLOPS ratio = after (1020) / before (1001); time per launch, median/min of "
        f"{2 * args.iters} batches of {args.batch} launches per mode."
    )
    print("Times below roughly 20 us per launch are bound by the host cost of issuing a launch,")
    print("not by the kernel.")
    print(f"{'MxNxK':>18} {'result':>11} {'before us':>14} {'TFLOPS':>8} {'after us':>14} "
          f"{'TFLOPS':>8} {'ratio':>6} {'sets':>5} {'ref err':>9}")  # fmt: skip
    for r in results:
        state = judge(r.evidence, args.tolerance)[0]
        if r.us is None:
            print(f"{label_of(r.size):>18} {state:>11} not run")
            continue
        (b_med, b_min), (a_med, a_min) = r.us["before"], r.us["after"]
        err = r.evidence.ref_err
        ref_text = "skipped" if err is None else f"{err:.2e}"
        print(
            f"{label_of(r.size):>18} {state:>11} {f'{b_med:.1f}/{b_min:.1f}':>14} "
            f"{tflops(r.size, b_med):>8.1f} {f'{a_med:.1f}/{a_min:.1f}':>14} "
            f"{tflops(r.size, a_med):>8.1f} {b_med / a_med:>6.3f} {r.sets:>5} {ref_text:>9}"
        )
    print("\nKernels (for information):")
    for r in results:
        if r.us is None:
            print(f"  {label_of(r.size)}: not run, {r.evidence.run_error}")
            continue
        print(f"  {label_of(r.size)}: {kernel_summary(r.kernels)}")
        if args.full_names:
            print(f"    before: {r.kernels[0]}")
            print(f"    after:  {r.kernels[1]}")
        if not r.evidence.bitwise_equal:
            print(f"    D mismatch: {r.diff}")


def verdict(results, args):
    judged = [(r, *judge(r.evidence, args.tolerance)) for r in results]
    state = combine_states([s for _, s, _ in judged])
    details = [f"{label_of(r.size)}: {why}" for r, s, why in judged if s == state and state != PASS]
    print(f"\nVERDICT: {state}" + (" - " + "; ".join(details) if details else ""))
    return EXIT_CODES[state]


def parse_sizes(text):
    return [tuple(int(v) for v in item.lower().split("x")) for item in text.split(",") if item]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Verdict per size and for the run: FAIL (exit 1) on a run error, an all-zero or "
        "non-finite D, a reference error above --tolerance, or a bitwise mismatch with the same "
        "kernel; UNVERIFIED (exit 2) when the reference was skipped and the kernels differ or are "
        "unavailable; PASS (exit 0) otherwise.",
    )
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="comma separated MxNxK list")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20, help="warm-up launches per mode")
    parser.add_argument("--batch", type=int, default=20, help="launches per event pair")
    parser.add_argument("--iters", type=int, default=10, help="batches per mode and half of the order")
    parser.add_argument("--rotating-mb", type=int, default=512,
                        help="total footprint of the rotating buffer sets in MB (0: one set)")  # fmt: skip
    parser.add_argument("--tolerance", type=float, default=1e-2,
                        help="limit of max|D-ref|/max|ref| (the reference runs for every size "
                        "within --ref-max-flops)")  # fmt: skip
    parser.add_argument("--ref-max-flops", type=float, default=1e11,
                        help="skip the reference above this many flops (2*M*N*K); 0 skips it "
                        "always, leaving sizes with different kernels UNVERIFIED")  # fmt: skip
    parser.add_argument("--no-kernel-names", action="store_true",
                        help="do not look up the kernel names (they are unavailable)")  # fmt: skip
    parser.add_argument("--full-names", action="store_true", help="print the full kernel names")
    parser.add_argument("--self-test", action="store_true",
                        help="check layouts, golden tables, sizes, verdicts; no GPU")  # fmt: skip
    parser.add_argument("--hipblaslt-lib", default=os.environ.get("HIPBLASLT_LIB", DEFAULT_HIPBLASLT_LIB))
    parser.add_argument("--hip-lib", default=os.environ.get("HIP_LIB", DEFAULT_HIP_LIB))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    hip, blt = Hip(args.hip_lib), HipBlasLt(args.hipblaslt_lib, not args.no_kernel_names)
    results = []
    with contextlib.ExitStack() as stack:
        handle = C.c_void_p()
        blt.hipblasLtCreate(C.byref(handle))
        stack.callback(blt.hipblasLtDestroy, handle)
        arena = DeviceArena(hip, stack)
        for m, n, k in parse_sizes(args.sizes):
            print(f"running {m}x{n}x{k} ...", flush=True)
            try:
                results.append(run_size(hip, blt, handle, arena, m, n, k, args))
            except Exception as error:  # noqa: BLE001
                evidence = Evidence(None, "", False, None, run_error=str(error))
                results.append(SizeResult(size=(m, n, k), evidence=evidence))
    print_report(results, args)
    return verdict(results, args)


if __name__ == "__main__":
    sys.exit(main())
