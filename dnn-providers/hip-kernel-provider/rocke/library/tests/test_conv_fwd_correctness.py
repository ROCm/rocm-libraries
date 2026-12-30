# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Correctness tests for implicit-GEMM forward convolution across pipelines.

Runs a small sweep of conv shapes and pipeline/epilogue combinations, verifies
each kernel output against a float64 reference, and asserts no failures.

Coverage:
  - Pipelines: mem, compv3, compv4, basic (MFMA arches); mem, wavelet (WMMA/gfx1250)
  - Epilogues: default, cshuffle
  - Shapes: regular 3x3, pointwise 1x1, strided 2x2, dilated, padded, large channel
  - Dtypes: fp16, bf16; fp32 storage with fp32 or TF32 compute
    (``TestConvFwdFp32Tf32Correctness``, 2-D and 3-D)
  - Corner cases: single-element output, groups=2, groups=4 (cpg not div-by-8), asymmetric HW,
    grouped pointwise 1x1

Every output is checked against a float64 numpy reference of the exact stored
inputs (``rocke.numeric.conv``), so the file needs a ROCm GPU but not torch. Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_conv_fwd_correctness.py
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from builders.common.conv_reference import (
    conv_fwd_reference,
    tf32_reference_inputs,
    tf32_reference_tol,
)
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error, tolerance_excess
from rocke.numeric.tolerance import sum_of_products_tolerance
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.lanes import skip_needing_arch
from rocke.tests.sweep_guard import assert_case_ran

GPU_ARCH = get_device_arch(0)
_IS_WMMA = GPU_ARCH == "gfx1250"  # wave32 / WMMA target
_IS_MFMA = GPU_ARCH in ("gfx942", "gfx950")  # wave64 / MFMA targets


def _skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if not (_IS_WMMA or _IS_MFMA):
        return f"unsupported arch {GPU_ARCH} (need gfx942/gfx950/gfx1250)"
    return ""


_SKIP_REASON = _skip_reason()


# ---------------------------------------------------------------------------
# Small shape table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Shape:
    id: str
    N: int
    Hi: int
    Wi: int
    C: int
    K: int
    Y: int
    X: int
    sH: int = 1
    sW: int = 1
    pH: int = 0
    pW: int = 0
    dH: int = 1
    dW: int = 1
    groups: int = 1
    # 3-D only (NDHWC); ``None`` for a 2-D shape.
    Di: Optional[int] = None
    Z: Optional[int] = None
    sD: Optional[int] = None
    pD: Optional[int] = None
    dD: Optional[int] = None


# Shapes designed to stay small (fast compile + run) while exercising
# different code paths in the descriptor DAG.
_SHAPES: List[_Shape] = [
    # --- standard 3x3 conv with padding (the "bake-off" canonical shape, shrunk)
    _Shape("3x3_N2H14W14C32K32", N=2, Hi=14, Wi=14, C=32, K=32, Y=3, X=3, pH=1, pW=1),
    # --- pointwise 1x1 (no pad, no dilation — shortcut path in descriptor)
    _Shape("1x1_N2H14W14C32K32", N=2, Hi=14, Wi=14, C=32, K=32, Y=1, X=1),
    # --- stride-2 (output spatial halved)
    _Shape(
        "3x3_stride2_N2H8W8C16K16",
        N=2,
        Hi=8,
        Wi=8,
        C=16,
        K=16,
        Y=3,
        X=3,
        sH=2,
        sW=2,
        pH=1,
        pW=1,
    ),
    # --- dilation-2 (effective receptive field expands)
    _Shape(
        "3x3_dil2_N1H16W16C16K16",
        N=1,
        Hi=16,
        Wi=16,
        C=16,
        K=16,
        Y=3,
        X=3,
        dH=2,
        dW=2,
        pH=2,
        pW=2,
    ),
    # --- corner: output is 1×1 (minimum spatial extent)
    _Shape(
        "3x3_out1x1_N1H3W3C16K16", N=1, Hi=3, Wi=3, C=16, K=16, Y=3, X=3, pH=1, pW=1
    ),
    # --- larger channels to stress the K-loop (more K-tiles)
    _Shape("1x1_N1H8W8C64K64", N=1, Hi=8, Wi=8, C=64, K=64, Y=1, X=1),
    # --- asymmetric H≠W
    _Shape(
        "3x3_asym_N2H7W14C16K16", N=2, Hi=7, Wi=14, C=16, K=16, Y=3, X=3, pH=1, pW=1
    ),
    # --- grouped conv (groups=2): exercises the grid-per-group index and the
    # group-aware weight/output slicing; the reference tensor uses C//groups
    # per-group channels (kept here because the reference fix is what made
    # this shape correct to test — removing it hides grouped-conv regressions)
    _Shape(
        "3x3_g2_N2H8W8C32K32",
        N=2,
        Hi=8,
        Wi=8,
        C=32,
        K=32,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=2,
    ),
    # --- grouped conv where cpg/kpg is NOT a multiple of 8 even though C/K are.
    # C=16/32, K=16/32, groups=4 → cpg=kpg=4/8: default_vector_sizes must use cpg/kpg
    # (→ vec=4), not C/K (→ vec=8, which straddles group boundaries and corrupts
    # the load/store addressing). Regression guard for the cpg/kpg fix.
    _Shape(
        "3x3_g4_N2H8W8C16K16",
        N=2,
        Hi=8,
        Wi=8,
        C=32,
        K=16,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=4,
    ),
    _Shape(
        "3x3_g4_N2H8W8C16K16",
        N=2,
        Hi=8,
        Wi=8,
        C=16,
        K=32,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=4,
    ),
    # --- grouped pointwise 1x1: the pointwise fast path with groups > 1. A's
    # pixel row is all C channels, B is bounded by the within-group filter and
    # D's rows are all K channels; addressing any of them per group (cpg/kpg)
    # leaves (G-1)/G of the output unwritten and the rest computed from group
    # 0's weights.
    _Shape("1x1_g2_N1H8W8C32K32", N=1, Hi=8, Wi=8, C=32, K=32, Y=1, X=1, groups=2),
    _Shape("1x1_g4_N2H8W8C32K64", N=2, Hi=8, Wi=8, C=32, K=64, Y=1, X=1, groups=4),
]

# Tile config: (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn)
# Kept intentionally small to compile quickly.
_MFMA_TILE = (32, 32, 32, 2, 2, 16)  # warp_tile_k chosen by atom selection
_WMMA_TILE = (32, 32, 32, 1, 1, 16)  # wave32 — smaller warp grid

# Pipelines valid per arch
_MFMA_PIPELINES = ("mem", "compv3", "compv4", "basic")
_WMMA_PIPELINES = ("mem", "wavelet")

_EPILOGUES = ("default", "cshuffle")
_DTYPES = ("fp16", "bf16")

# fp32 storage. ``tf32`` is not a storage dtype: it builds
# ``ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")``.
_FP32_DTYPES = ("fp32", "tf32")
_STORAGE = {"fp16": "fp16", "bf16": "bf16", "fp32": "fp32", "tf32": "fp32"}


def _verdict(out, ref, magnitude, dtype: str, arch: str) -> tuple[bool, str]:
    """``(passed, metric)`` of an output against its float64 reference.

    Every dtype is checked against a float64 reference of the exact stored
    inputs. For fp16 and bf16 every element must be within the
    :func:`~rocke.numeric.tolerance.sum_of_products_tolerance` of the output
    type with fp32 partial sums and each output's ``magnitude``, which holds
    the store's rounding to the output type. fp32 and TF32
    keep their peak-relative bounds: the bf16x3 emulation is close to fp32, and
    the 1e-4 bound fails a single bf16 pass or a dropped cross term. gfx942
    hardware TF32 ignores the low 13 mantissa bits, so its reference is
    computed from inputs masked the same way
    (``conv_reference.tf32_reference_inputs``). That leaves only accumulation
    error, and the fp32 bound applies.
    """
    if dtype in ("fp16", "bf16"):
        excess = tolerance_excess(out, ref, sum_of_products_tolerance(dtype, magnitude))
        return excess <= 1.0, f"error/bound={excess:.2e}"
    tol = 1e-4 if dtype == "fp32" else tf32_reference_tol(arch)
    rel_err = peak_relative_error(out, ref, floor=1.0)
    return rel_err < tol, f"rel_err={rel_err:.2e} (tol {tol:.1e})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reference(problem, a_stored, b_stored, dtype: str, arch: str) -> np.ndarray:
    """float64 forward convolution of the values the kernel reads, unrounded:
    the bound holds the store's rounding, and a reference rounded the same
    way could differ from a correct kernel by a whole ulp.

    TF32 operands are masked as ``arch``'s MMA reads them."""
    storage_dtype = _STORAGE[dtype]
    a = tf32_reference_inputs(storage.decode(a_stored, storage_dtype), arch, dtype)
    b = tf32_reference_inputs(storage.decode(b_stored, storage_dtype), arch, dtype)
    return conv_fwd_reference(a, b, problem)


def _magnitude(problem, a_stored, b_stored, dtype: str) -> np.ndarray:
    """Per output, the sum of its products' absolute values: the forward
    convolution of the stored operands' absolute values."""
    storage_dtype = _STORAGE[dtype]
    return conv_fwd_reference(
        np.abs(storage.decode(a_stored, storage_dtype)),
        np.abs(storage.decode(b_stored, storage_dtype)),
        problem,
    )


def _select_warp_tile_k(arch: str, dtype: str, warp_tile_mn: int, tile_k: int) -> int:
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    family = "wmma" if target.wave_size == 32 else "mma"
    atom = target.mma.select_largest_k(
        family=family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        raise ValueError(
            f"No {family} atom for dtype={dtype} m=n={warp_tile_mn} tile_k={tile_k} on {arch}"
        )
    return atom.k


def _run_one(
    arch: str,
    shape: _Shape,
    dtype: str,
    pipeline: str,
    epilogue: str,
    group_merge: int = 1,
    **spec_extra,
) -> Tuple[bool, str]:
    """Build, compile, launch, and verify one conv kernel.

    ``spec_extra`` adds boolean K-loop knobs (``async_dma``, ``unroll_k``) to
    the spec; they are tagged into the test kernel's name.

    Returns ``(passed, reason)`` where ``reason`` is non-empty on skip or failure.

    ``group_merge`` folds ``Gm`` depthwise groups into one GEMM tile. It changes
    only the *launch geometry* and the emitted kernel -- the reference, the
    tensors, and the tolerance are untouched, because a merged kernel must
    produce bit-comparable output to the unmerged one. That is the entire claim
    this test exists to check.
    """
    from rocke import compile_kernel
    from rocke.core.arch import ArchTarget
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_implicit_gemm import (
        ConvDataSpec,
        ConvProblem,
        ImplicitGemmConvSpec,
        build_implicit_gemm_conv,
        is_valid_spec_for_problem,
    )
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import DeviceMem, KernelLauncher, LaunchConfig

    target = ArchTarget.from_gfx(arch)
    wave_size = target.wave_size

    tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn = (
        _WMMA_TILE if arch == "gfx1250" else _MFMA_TILE
    )

    try:
        warp_tile_k = _select_warp_tile_k(arch, dtype, warp_tile_mn, tile_k)
    except ValueError as e:
        return True, f"skip (no atom): {e}"

    problem = ConvProblem(
        N=shape.N,
        Hi=shape.Hi,
        Wi=shape.Wi,
        C=shape.C,
        K=shape.K,
        Y=shape.Y,
        X=shape.X,
        sH=shape.sH,
        sW=shape.sW,
        pH=shape.pH,
        pW=shape.pW,
        dH=shape.dH,
        dW=shape.dW,
        groups=shape.groups,
        Di=shape.Di,
        Z=shape.Z,
        sD=shape.sD,
        pD=shape.pD,
        dD=shape.dD,
    )
    storage_dtype = _STORAGE[dtype]

    # For wavelet on the small test tile (warp_m=warp_n=1, n_math_warps=1),
    # num_load_waves must be <= n_math_warps to avoid the over-provisioning warning.
    _num_load_waves = 1 if pipeline == "wavelet" else 4
    spec = ImplicitGemmConvSpec(
        problem=problem,
        name=(
            f"test_conv_fwd_{shape.id}_{dtype}_{pipeline}_{epilogue}"
            + "".join(f"_{k}" for k, v in sorted(spec_extra.items()) if v)
        ),
        data=ConvDataSpec(
            dtype_a=storage_dtype,
            dtype_b=storage_dtype,
            dtype_d=storage_dtype,
            mma_dtype="tf32" if dtype == "tf32" else None,
        ),
        tile_m=tile_m,
        tile_n=tile_n,
        # Force scalar stores for the default epilogue so the vec_c constraint
        # never blocks small-K shapes. cshuffle handles its own vectorization.
        vector_size_c=1 if epilogue == "default" else None,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=warp_tile_k,
        wave_size=wave_size,
        pipeline=pipeline,
        epilogue=epilogue,
        groups=shape.groups,
        num_load_waves=_num_load_waves,
        group_merge=group_merge,
        **spec_extra,
    )

    ok, reason = is_valid_spec_for_problem(spec, problem, arch)
    if not ok:
        return True, f"skip (invalid spec): {reason}"

    try:
        kernel = build_implicit_gemm_conv(spec, arch=arch)
    except ValueError as e:
        # The validator admitted this spec, so a build error is a bug, not a
        # configuration the arch lacks -- fail rather than skip.
        return False, f"build error for a spec the validator admitted: {e}"

    try:
        artifact = compile_kernel(kernel, arch=arch)
    except Exception as e:
        return False, f"compile failed: {e}"

    _depth = (problem.Di,) if problem.is_3d else ()
    _filt = (problem.Z,) if problem.is_3d else ()
    _out_depth = (problem.Do,) if problem.is_3d else ()
    rng = np.random.default_rng(0)
    a_host = storage.encode(
        rng.uniform(-1.0, 1.0, (problem.N, *_depth, problem.Hi, problem.Wi, problem.C)),
        storage_dtype,
    )
    b_host = storage.encode(
        rng.uniform(
            -1.0,
            1.0,
            (problem.K, *_filt, problem.Y, problem.X, problem.C // problem.groups),
        ),
        storage_dtype,
    )
    d_host = np.empty(
        (problem.N, *_out_depth, problem.Ho, problem.Wo, problem.K),
        dtype=a_host.dtype,
    )
    ref = _reference(problem, a_host, b_host, dtype, arch)

    rt = Runtime()
    a_dev = DeviceMem(a_host.nbytes)
    b_dev = DeviceMem(b_host.nbytes)
    d_dev = DeviceMem(d_host.nbytes)
    rt.memcpy_h2d(a_dev.ptr(), as_u8_buffer(a_host), a_host.nbytes)
    rt.memcpy_h2d(b_dev.ptr(), as_u8_buffer(b_host), b_host.nbytes)
    # NaN sentinel (0xFFFF is a NaN in fp16 and bf16): an output the kernel
    # never writes fails the comparison instead of passing as a zero.
    rt.memset(d_dev.ptr(), 0xFF, d_host.nbytes)

    sig = conv_args_signature(storage_dtype, is_3d=problem.is_3d)
    try:
        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=sig,
        )
    except HipError as e:
        return False, f"kernel load failed: {e}"

    # Launch over the MERGED dims. These are identical to the true dims at
    # ``group_merge == 1``, so this is not a behaviour change for the existing
    # cases -- but under merge the true ``N_gemm`` is 1 while the tile covers
    # ``Gm`` columns, and the true ``groups`` is ``Gm x`` the number of tiles
    # that exist. Launching off ``problem`` would under-cover N and over-launch
    # z, i.e. Gm-1 of every Gm outputs never written and Gm CTAs racing on the
    # ones that are. Host and device must agree here; see the same computation
    # in ``implicit_gemm_conv_grid``.
    gx = (spec.grid_N_gemm + tile_n - 1) // tile_n
    gy = (spec.grid_M + tile_m - 1) // tile_m
    grid = (gx, gy, spec.grid_groups)
    block = (spec.launch_block_size, 1, 1)

    values = ConvArgs.from_problem(
        problem, tile_m=spec.tile_m, tile_n=spec.tile_n
    ).to_launch_values(
        a_dev.ptr(),
        b_dev.ptr(),
        d_dev.ptr(),
        a_host.nbytes,
        b_host.nbytes,
        d_host.nbytes,
    )
    launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))

    rt.memcpy_d2h(as_u8_buffer(d_host), d_dev.ptr(), d_host.nbytes)
    out = storage.decode(d_host, storage_dtype).astype(np.float64)
    passed, metric = _verdict(
        out, ref, _magnitude(problem, a_host, b_host, dtype), dtype, arch
    )
    if not passed:
        return False, metric
    print(
        f"  PASS  {shape.id}  {dtype}  {pipeline}/{epilogue}  {metric}",
        flush=True,
    )
    return True, ""


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdCorrectness(unittest.TestCase):
    """Forward conv correctness: each pipeline × epilogue × shape × dtype."""

    def _check(self, shape: _Shape, dtype: str, pipeline: str, epilogue: str) -> None:
        arch = GPU_ARCH
        passed, reason = _run_one(arch, shape, dtype, pipeline, epilogue)
        if reason.startswith("skip"):
            self.skipTest(reason)
        self.assertTrue(
            passed,
            f"FAIL {shape.id} {dtype} {pipeline}/{epilogue} on {arch}: {reason}",
        )

    def _pipelines(self):
        return _WMMA_PIPELINES if _IS_WMMA else _MFMA_PIPELINES

    # ------------------------------------------------------------------
    # One test method per pipeline so failures are clearly attributed.
    # ------------------------------------------------------------------

    def _sweep_pipeline(self, pipeline: str) -> None:
        for dtype in _DTYPES:
            for shape in _SHAPES:
                for epilogue in _EPILOGUES:
                    with self.subTest(shape=shape.id, dtype=dtype, epilogue=epilogue):
                        self._check(shape, dtype, pipeline, epilogue)

    def test_pipeline_mem(self):
        self._sweep_pipeline("mem")

    def test_pipeline_basic(self):
        if _IS_MFMA:
            self._sweep_pipeline("basic")

    def test_pipeline_compv3(self):
        if _IS_WMMA:
            self.skipTest("compv3 is MFMA-only (not valid on gfx1250/WMMA)")
        self._sweep_pipeline("compv3")

    def test_pipeline_compv4(self):
        if _IS_WMMA:
            self.skipTest("compv4 is MFMA-only (not valid on gfx1250/WMMA)")
        self._sweep_pipeline("compv4")

    def test_pipeline_wavelet(self):
        if _IS_MFMA:
            skip_needing_arch(("gfx1250",), reason="wavelet is WMMA/gfx1250 only")
        self._sweep_pipeline("wavelet")


# 3-D shapes (NDHWC). Small, like ``_SHAPES``; they exercise the depth axis
# of the A descriptor and the 3-D launch ABI.
_SHAPES_3D: List[_Shape] = [
    _Shape(
        "3d_3x3x3_N1D4H6W6C32K32",
        N=1,
        Hi=6,
        Wi=6,
        C=32,
        K=32,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        Di=4,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    ),
    _Shape(
        "3d_3x3x3_s2_N1D6H8W8C16K16",
        N=1,
        Hi=8,
        Wi=8,
        C=16,
        K=16,
        Y=3,
        X=3,
        sH=2,
        sW=2,
        pH=1,
        pW=1,
        Di=6,
        Z=3,
        sD=2,
        pD=1,
        dD=1,
    ),
    _Shape(
        "3d_1x1x1_N2D3H5W5C32K32",
        N=2,
        Hi=5,
        Wi=5,
        C=32,
        K=32,
        Y=1,
        X=1,
        Di=3,
        Z=1,
        sD=1,
        pD=0,
        dD=1,
    ),
    _Shape(
        "3d_3x3x3_g2_N1D4H6W6C32K32",
        N=1,
        Hi=6,
        Wi=6,
        C=32,
        K=32,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=2,
        Di=4,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    ),
]


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdFp32Tf32Correctness(unittest.TestCase):
    """fp32 storage, fp32 or TF32 compute, 2-D and 3-D.

    TF32 runs only on MFMA targets with a TF32 atom (gfx942 native XF32, gfx950
    BF16x3). Elsewhere every TF32 case reports "skip (no atom)". On those
    targets a sweep that skipped every case fails rather than passing vacuously.
    """

    def _sweep(self, pipeline: str, shapes, **knobs) -> None:
        if not _IS_MFMA:
            self.skipTest("fp32/TF32 forward coverage is MFMA-only here")
        ran = 0
        for dtype in _FP32_DTYPES:
            for shape in shapes:
                for epilogue in _EPILOGUES:
                    with self.subTest(shape=shape.id, dtype=dtype, epilogue=epilogue):
                        ok, why = _run_one(
                            GPU_ARCH, shape, dtype, pipeline, epilogue, **knobs
                        )
                        label = f"{shape.id} {dtype} {pipeline}/{epilogue} {knobs}"
                        self.assertTrue(ok, f"FAIL {label} on {GPU_ARCH}: {why}")
                        # Every shape here builds for fp32 and TF32 on MFMA;
                        # a skip means the gate rejected something it must
                        # admit.
                        self.assertFalse(
                            why.startswith("skip"), f"{label} was skipped: {why}"
                        )
                        ran += 1
        self.assertGreater(ran, 0)

    def test_2d_mem(self):
        self._sweep("mem", _SHAPES)

    def test_2d_compv3(self):
        self._sweep("compv3", _SHAPES)

    def test_2d_compv4(self):
        self._sweep("compv4", _SHAPES)

    def test_2d_basic(self):
        self._sweep("basic", _SHAPES)

    def test_3d_mem(self):
        self._sweep("mem", _SHAPES_3D)

    def test_3d_compv4(self):
        self._sweep("compv4", _SHAPES_3D)

    def test_double_buffered_odd_tiles(self):
        for knob in ("async_dma", "unroll_k"):
            with self.subTest(knob=knob):
                self._sweep(
                    "mem", TestConvFwdDoubleBufferedOddTiles._CASES, **{knob: True}
                )


# Depthwise shapes for the merged-groups axis. ``groups == C == K`` is the case
# the whole feature exists for: the per-group channel count is 1, so unmerged
# loads and stores are both single-element.
_DW_SHAPES: List[_Shape] = [
    _Shape(
        "dw3x3_N2H14W14C64",
        N=2,
        Hi=14,
        Wi=14,
        C=64,
        K=64,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=64,
    ),
    # stride-2: Ho/Wo halved, so the M decode differs from the A-load's Hi/Wi.
    _Shape(
        "dw3x3_s2_N1H16W16C32",
        N=1,
        Hi=16,
        Wi=16,
        C=32,
        K=32,
        Y=3,
        X=3,
        sH=2,
        sW=2,
        pH=1,
        pW=1,
        groups=32,
    ),
    # Non-square filter with asymmetric pad: catches a (y, x) decode that was
    # only ever exercised on Y == X.
    _Shape(
        "dw5x3_N1H12W12C32",
        N=1,
        Hi=12,
        Wi=12,
        C=32,
        K=32,
        Y=5,
        X=3,
        pH=2,
        pW=1,
        groups=32,
    ),
]


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdGroupMergeNumerics(unittest.TestCase):
    """On-GPU numerics for ``group_merge`` -- the claim the host-side gate cannot make.

    Merging computes ``Gm x`` more MACs than it needs and relies on the diagonal
    mask on the B load to zero every redundant one. Nothing host-side proves
    that: the IR shows a wider load fired, not that the extra products cancel.
    Only comparing against the same reference the unmerged path uses does.
    """

    def _check(self, shape: _Shape, dtype: str, epilogue: str, gm: int) -> None:
        ok, why = _run_one(GPU_ARCH, shape, dtype, "mem", epilogue, group_merge=gm)
        assert_case_ran(self, ok, why)

    def test_merged_matches_reference(self):
        ran = 0
        for shape in _DW_SHAPES:
            for gm in (2, 4, 8, 16):
                if shape.groups % gm:
                    continue
                for dtype in _DTYPES:
                    with self.subTest(shape=shape.id, dtype=dtype, gm=gm):
                        self._check(shape, dtype, "cshuffle", gm)
                        ran += 1
        self.assertGreater(ran, 0, "no merged case ran -- the axis is vacuous")

    def test_unmerged_baseline_still_passes(self):
        # Pins the comparison: if the depthwise shapes themselves were broken,
        # the merged test above would be comparing two wrongs.
        for shape in _DW_SHAPES:
            with self.subTest(shape=shape.id):
                self._check(shape, _DTYPES[0], "cshuffle", 1)

    def test_merged_double_buffered_loops(self):
        # unroll_k steps the K loop two tiles at a time over the runtime
        # extent, which under merge is the in-kernel product K_gemm*Gm; an odd
        # merged tile count (Y*X*Gm = 9*Gm over tile_k = 32 at Gm = 2) leaves
        # the trailing phase past it, which must read zero.
        if not _IS_MFMA:
            self.skipTest("unroll_k is MFMA-only (WMMA conv rejects it)")
        shape = _DW_SHAPES[0]
        for gm in (2, 8):
            with self.subTest(gm=gm):
                ok, why = _run_one(
                    GPU_ARCH,
                    shape,
                    _DTYPES[0],
                    "mem",
                    "cshuffle",
                    group_merge=gm,
                    unroll_k=True,
                )
                assert_case_ran(self, ok, why)

    def test_merged_direct_epilogue(self):
        # Every case above stores through cshuffle, because merged kpg derives
        # vec_c > 1. _run_one pins vector_size_c=1 for the default epilogue,
        # which reaches the direct epilogue -- its store bound and group base
        # are merge-routed too.
        for shape in _DW_SHAPES:
            for gm in (4, 8):
                if shape.groups % gm:
                    continue
                with self.subTest(shape=shape.id, gm=gm):
                    ok, why = _run_one(
                        GPU_ARCH,
                        shape,
                        _DTYPES[0],
                        "mem",
                        "default",
                        group_merge=gm,
                    )
                    assert_case_ran(self, ok, why)

    def test_merged_wavelet(self):
        # The wavelet load waves fetch B through their own loader; it must
        # take the merged (diagonal-masked) B descriptor like the sync path.
        if not _IS_WMMA:
            skip_needing_arch(("gfx1250",), reason="wavelet is WMMA/gfx1250 only")
        for shape in _DW_SHAPES:
            for gm in (4, 16):
                if shape.groups % gm:
                    continue
                for epilogue in _EPILOGUES:
                    with self.subTest(shape=shape.id, gm=gm, epilogue=epilogue):
                        ok, why = _run_one(
                            GPU_ARCH,
                            shape,
                            _DTYPES[0],
                            "wavelet",
                            epilogue,
                            group_merge=gm,
                        )
                        assert_case_ran(self, ok, why)


@unittest.skipIf(_skip_reason(), _skip_reason())
class TestConvFwdDoubleBufferedOddTiles(unittest.TestCase):
    """async_dma / unroll_k with an odd K-tile count.

    Both loops compute two tiles per step over a runtime extent, so the last
    step's second tile lies past K_gemm and must read as zero. tile_k = 32:
    C=32 gives K_gemm = 3*3*32 = 288 = 9 full tiles; C=16 gives 144 = 5 tiles,
    the last one partial. The grouped pointwise case runs the flat fast path's
    per-group A/B addressing through both loaders (K_gemm = cpg = 8, one
    partial tile).
    """

    _CASES = (
        _Shape("odd9_N2H8W8C32K32", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1),
        _Shape("odd5_N2H8W8C16K32", N=2, Hi=8, Wi=8, C=16, K=32, Y=3, X=3, pH=1, pW=1),
        _Shape("1x1_g4_N2H8W8C32K64", N=2, Hi=8, Wi=8, C=32, K=64, Y=1, X=1, groups=4),
    )

    def _sweep(self, **knobs) -> None:
        # Both loops are MFMA-only (WMMA conv rejects async_dma and unroll_k).
        # On MFMA every case must build and run: a skip (an invalid spec)
        # is a failure, not a quiet pass.
        if not _IS_MFMA:
            self.skipTest(f"{knobs} fwd is MFMA-only; running on {GPU_ARCH}")
        for shape in self._CASES:
            if knobs.get("uniform_k_decode") and shape.Y * shape.X == 1:
                # The per-tile filter-tap decode has no pointwise form (the
                # spec rejects it): only the filtered cases run it.
                continue
            for dtype in _DTYPES:
                for epilogue in _EPILOGUES:
                    with self.subTest(shape=shape.id, dtype=dtype, epilogue=epilogue):
                        ok, why = _run_one(
                            GPU_ARCH, shape, dtype, "mem", epilogue, **knobs
                        )
                        label = f"{shape.id} {dtype} {epilogue}"
                        self.assertTrue(ok, f"{label}: {why}")
                        self.assertFalse(
                            why.startswith("skip"),
                            f"{label}: case was skipped rather than run: {why}",
                        )

    def test_async_dma_odd_tiles(self):
        self._sweep(async_dma=True)

    def test_unroll_k_odd_tiles(self):
        self._sweep(unroll_k=True)

    # The register-prefetch loops and the per-tile filter-tap decode. C=32
    # (cpg a multiple of tile_k) takes the uniform-tap loop, C=16 its plain
    # fallback; 9 and 5 tiles exercise the odd tail of the two-buffer loop.
    def test_reg_prefetch_one_buffer(self):
        self._sweep(reg_prefetch=1)

    def test_reg_prefetch_two_buffers(self):
        self._sweep(reg_prefetch=2)

    def test_uniform_k_decode(self):
        self._sweep(uniform_k_decode=True)

    def test_uniform_k_decode_reg_prefetch(self):
        self._sweep(uniform_k_decode=True, reg_prefetch=1)
        self._sweep(uniform_k_decode=True, reg_prefetch=2)

    def test_lds_xor(self):
        self._sweep(uniform_k_decode=True, reg_prefetch=1, lds_xor=True)
        self._sweep(reg_prefetch=2, lds_xor=True)

    def test_a_direct(self):
        # A straight into the MFMA registers; 9 tiles run the x2-unrolled
        # loop's odd tail, C=16 the plain fallback loop.
        self._sweep(uniform_k_decode=True, reg_prefetch=1, a_direct=True)
        self._sweep(uniform_k_decode=True, reg_prefetch=1, a_direct=True, lds_xor=True)

    def test_xcd_remap(self):
        self._sweep(xcd_remap=6)
        self._sweep(xcd_remap=8, uniform_k_decode=True, reg_prefetch=2)


@unittest.skipIf(_skip_reason(), _skip_reason())
class TestFwdPrefetchGlobalRegsNumerics(unittest.TestCase):
    """GPU numerics for ``prefetch_global_regs`` (the register-prefetch K loop).

    The flag replaces the synchronous K loop of every MFMA pipeline that shares
    it. Each iteration reads the next tile into registers, so the last one
    reads a tile past the reduction, which must never reach D; most shapes
    here also end on a partial K tile. Covers every pipeline and dtype with
    both epilogues, the 16-half LDS pad, and the merged depthwise B descriptor.
    """

    def _run(self, shape, dtype, pipeline, epilogue, **kw):
        if not _IS_MFMA:
            self.skipTest(f"prefetch_global_regs is MFMA-only; running on {GPU_ARCH}")
        ok, why = _run_one(
            GPU_ARCH, shape, dtype, pipeline, epilogue, prefetch_global_regs=True, **kw
        )
        assert_case_ran(self, ok, why)

    def test_pipelines(self):
        for pipeline in _MFMA_PIPELINES:
            for dtype in _DTYPES:
                for epilogue in _EPILOGUES:
                    shapes = _SHAPES if pipeline == "mem" else _SHAPES[:3]
                    for shape in shapes:
                        with self.subTest(
                            pipeline=pipeline,
                            dtype=dtype,
                            epilogue=epilogue,
                            shape=shape.id,
                        ):
                            self._run(shape, dtype, pipeline, epilogue)

    def test_lds_k_pad_16(self):
        for pipeline in ("mem", "compv3", "compv4"):
            for dtype in _DTYPES:
                for shape in _SHAPES[:3]:
                    with self.subTest(pipeline=pipeline, dtype=dtype, shape=shape.id):
                        self._run(shape, dtype, pipeline, "cshuffle", lds_k_pad=16)

    def test_group_merge(self):
        for shape in _DW_SHAPES:
            for gm in (4, 8):
                if shape.groups % gm:
                    continue
                with self.subTest(shape=shape.id, gm=gm):
                    self._run(shape, _DTYPES[0], "mem", "cshuffle", group_merge=gm)


if __name__ == "__main__":
    unittest.main(verbosity=2)
