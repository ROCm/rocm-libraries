# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Correctness tests for implicit-GEMM forward convolution across pipelines.

Runs a small sweep of conv shapes and pipeline/epilogue combinations, verifies
each kernel output against a float32 reference, and asserts no failures.

Coverage:
  - Pipelines: mem, compv3, compv4, basic (MFMA arches); mem, wavelet (WMMA/gfx1250)
  - Epilogues: default, cshuffle
  - Shapes: regular 3x3, pointwise 1x1, strided 2x2, dilated, padded, large channel
  - Dtypes: fp16, bf16; fp32 storage with fp32 or TF32 compute
    (``TestConvFwdFp32Tf32Correctness``, 2-D and 3-D)
  - Corner cases: single-element output, groups=2, groups=4 (cpg not div-by-8), asymmetric HW,
    grouped pointwise 1x1

Requires a ROCm GPU and torch. Run:
    PYTHONPATH=rocke/platform/python:rocke/library <torch-python> -m pytest \\
        rocke/library/tests/test_conv_fwd_correctness.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import unittest
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from rocke.runtime.hip_module import get_device_arch

_HAS_TORCH = importlib.util.find_spec("torch") is not None
if _HAS_TORCH:
    from builders.common.conv_reference import tf32_reference_inputs, tf32_reference_tol

if _HAS_TORCH:
    # Let torch claim the process HIP context before rocke's runtime binds it.
    # Whichever initialises first wins; rocke-first leaves torch raising
    # "No HIP GPUs are available" from the .cuda() calls in conv_reference.
    import torch

    torch.cuda.is_available()

GPU_ARCH = get_device_arch(0)
_IS_WMMA = GPU_ARCH == "gfx1250"  # wave32 / WMMA target
_IS_MFMA = GPU_ARCH in ("gfx942", "gfx950")  # wave64 / MFMA targets


def _skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if not _HAS_TORCH:
        return "torch not importable"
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

_TOL = {"fp16": 5e-2, "bf16": 5e-2}

# fp32 storage. ``tf32`` is not a storage dtype: it builds
# ``ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")``.
_FP32_DTYPES = ("fp32", "tf32")
_STORAGE = {"fp16": "fp16", "bf16": "bf16", "fp32": "fp32", "tf32": "fp32"}


def _tolerance(dtype: str, arch: str) -> float:
    """Peak-relative error bound for ``dtype`` on ``arch``.

    fp32 and gfx950 TF32 are checked against an fp64 reference of the exact
    inputs. The bf16x3 emulation is close to fp32, and the 1e-4 bound fails a
    single bf16 pass or a dropped cross term. gfx942 hardware TF32 ignores the
    low 13 mantissa bits, so its reference is computed from inputs masked the
    same way (``conv_reference.tf32_reference_inputs``). That leaves only accumulation error,
    and the fp32 bound applies.
    """
    if dtype == "fp32":
        return 1e-4
    if dtype == "tf32":
        return tf32_reference_tol(arch)
    return _TOL[dtype]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _u8(t):
    import torch  # noqa: F401 — only called when torch is available

    return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())


def _conv_reference_fp64(A, B, problem):
    """fp64 CPU reference (NHWC / NDHWC out).

    Deliberately not ``conv_reference``: that runs an fp32 convolution on the
    GPU, which torch may route through TF32 (``allow_tf32`` /
    ``conv.fp32_precision``), so the reference could share the error under
    test. An fp64 CPU convolution has no TF32 path at all.
    """
    import torch.nn.functional as F

    p = problem
    cpg = p.C // p.groups
    if not p.is_3d:
        out = F.conv2d(
            A.cpu().double().permute(0, 3, 1, 2),
            B.cpu().double()[..., :cpg].permute(0, 3, 1, 2),
            stride=(p.sH, p.sW),
            padding=(p.pH, p.pW),
            dilation=(p.dH, p.dW),
            groups=p.groups,
        )
        return out.permute(0, 2, 3, 1).contiguous()
    out = F.conv3d(
        A.cpu().double().permute(0, 4, 1, 2, 3),
        B.cpu().double()[..., :cpg].permute(0, 4, 1, 2, 3),
        stride=(p.sD, p.sH, p.sW),
        padding=(p.pD, p.pH, p.pW),
        dilation=(p.dD, p.dH, p.dW),
        groups=p.groups,
    )
    return out.permute(0, 2, 3, 4, 1).contiguous()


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
    tile: Optional[Tuple[int, int, int, int, int, int]] = None,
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

    ``tile`` overrides the arch's default ``(tile_m, tile_n, tile_k, warp_m,
    warp_n, warp_tile_mn)``; the atom's K is still chosen by atom selection.
    """
    import torch

    from rocke import compile_kernel
    from builders.common.conv_reference import conv_reference, conv_reference_gfx1250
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
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    target = ArchTarget.from_gfx(arch)
    wave_size = target.wave_size

    tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn = tile or (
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
    storage = _STORAGE[dtype]

    # For wavelet on the small test tile (warp_m=warp_n=1, n_math_warps=1),
    # num_load_waves must be <= n_math_warps to avoid the over-provisioning warning.
    _num_load_waves = 1 if pipeline == "wavelet" else 4
    spec = ImplicitGemmConvSpec(
        problem=problem,
        name=(
            f"test_conv_fwd_{shape.id}_{dtype}_{pipeline}_{epilogue}"
            + "".join(f"_{k}" for k, v in sorted(spec_extra.items()) if v)
            + ("_t" + "x".join(map(str, tile)) if tile else "")
        ),
        data=ConvDataSpec(
            dtype_a=storage,
            dtype_b=storage,
            dtype_d=storage,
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

    _torch_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[storage]
    _depth = (problem.Di,) if problem.is_3d else ()
    _filt = (problem.Z,) if problem.is_3d else ()
    _out_depth = (problem.Do,) if problem.is_3d else ()
    torch.manual_seed(0)
    A_t = (
        torch.empty(problem.N, *_depth, problem.Hi, problem.Wi, problem.C)
        .uniform_(-1.0, 1.0)
        .to(_torch_dtype)
    )
    B_t = (
        torch.empty(
            problem.K, *_filt, problem.Y, problem.X, problem.C // problem.groups
        )
        .uniform_(-1.0, 1.0)
        .to(_torch_dtype)
    )
    D_t = torch.empty(
        problem.N, *_out_depth, problem.Ho, problem.Wo, problem.K, dtype=_torch_dtype
    )

    # Reference
    if storage == "fp32":
        # fp64 on the CPU: an fp32 GPU reference may itself run as TF32.
        if dtype == "tf32":
            ref = _conv_reference_fp64(
                tf32_reference_inputs(A_t, arch),
                tf32_reference_inputs(B_t, arch),
                problem,
            )
        else:
            ref = _conv_reference_fp64(A_t, B_t, problem)
    elif arch == "gfx1250":
        ref = conv_reference_gfx1250(A_t, B_t, problem, out_dtype=_torch_dtype)
    else:
        ref = conv_reference(A_t, B_t, problem, out_dtype=_torch_dtype)

    rt = Runtime()
    A_dev = rt.alloc(A_t.nbytes)
    B_dev = rt.alloc(B_t.nbytes)
    D_dev = rt.alloc(D_t.nbytes)
    rt.memcpy_h2d(A_dev, _u8(A_t), A_t.nbytes)
    rt.memcpy_h2d(B_dev, _u8(B_t), B_t.nbytes)
    # NaN sentinel (0xFFFF is a NaN in fp16 and bf16): an output the kernel
    # never writes fails the comparison instead of passing as a zero.
    rt.memset(D_dev, 0xFF, D_t.nbytes)

    sig = conv_args_signature(storage, is_3d=problem.is_3d)
    try:
        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=sig,
        )
    except HipError as e:
        rt.free(A_dev)
        rt.free(B_dev)
        rt.free(D_dev)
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
        int(A_dev),
        int(B_dev),
        int(D_dev),
        A_t.nbytes,
        B_t.nbytes,
        D_t.nbytes,
    )
    launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))

    D_cpu = torch.empty_like(D_t)
    rt.memcpy_d2h(_u8(D_cpu), D_dev, D_t.nbytes)
    rt.free(A_dev)
    rt.free(B_dev)
    rt.free(D_dev)

    out_f32 = D_cpu.double() if storage == "fp32" else D_cpu.float()
    ref_f32 = ref.cpu().to(out_f32.dtype)
    abs_diff = (out_f32 - ref_f32).abs()
    ref_scale = ref_f32.abs().max().clamp(min=1.0)
    rel_err = float(abs_diff.max() / ref_scale)
    tol = _tolerance(dtype, arch)
    passed = rel_err < tol
    if not passed:
        return False, f"rel_err={rel_err:.3e} > tol={tol:.1e}"
    print(
        f"  PASS  {shape.id}  {dtype}  {pipeline}/{epilogue}  rel_err={rel_err:.2e}",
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
            self.skipTest("wavelet is WMMA/gfx1250 only")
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

    def test_3d_prefetch_global_regs(self):
        self._sweep("compv3", _SHAPES_3D, prefetch_global_regs=True)

    def test_double_buffered_odd_tiles(self):
        for knobs in (
            {"async_dma": True},
            {"unroll_k": True},
            {"prefetch_global_regs": True},
            {"prefetch_global_regs": True, "unroll_k": True},
        ):
            with self.subTest(knobs=knobs):
                self._sweep("mem", TestConvFwdDoubleBufferedOddTiles._CASES, **knobs)


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdUniformKDecode(unittest.TestCase):
    """``uniform_k_decode`` (the tile's filter tap decoded once from the
    uniform K offset) on every register-staged K loop, fp32 and TF32, against
    the fp64 reference. cpg is a multiple of tile_k = 32 (the launch rule):
    several channel chunks per tap, stride, dilation, a tall filter, groups, 3-D,
    padding and image edges, and an odd tile count for the two-tile loops."""

    _CASES = (
        _Shape(
            "ukd_3x3_N2H14W14C64K32",
            N=2,
            Hi=14,
            Wi=14,
            C=64,
            K=32,
            Y=3,
            X=3,
            pH=1,
            pW=1,
        ),
        _Shape(
            "ukd_3x3_s2_N2H9W11C32K32",
            N=2,
            Hi=9,
            Wi=11,
            C=32,
            K=32,
            Y=3,
            X=3,
            sH=2,
            sW=2,
            pH=1,
            pW=1,
        ),
        _Shape(
            "ukd_3x3_d2_N1H13W10C32K48",
            N=1,
            Hi=13,
            Wi=10,
            C=32,
            K=48,
            Y=3,
            X=3,
            pH=2,
            pW=2,
            dH=2,
            dW=2,
        ),
        _Shape(
            "ukd_5x1_g2_N2H8W8C64K64",
            N=2,
            Hi=8,
            Wi=8,
            C=64,
            K=64,
            Y=5,
            X=1,
            pH=2,
            groups=2,
        ),
        _Shape(
            "ukd_3d_N1D4H6W7C64K32",
            N=1,
            Hi=6,
            Wi=7,
            C=64,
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
            "ukd_odd9_N2H8W8C32K32", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1
        ),
    )

    def test_k_loops(self):
        if not _IS_MFMA:
            self.skipTest("fp32/TF32 forward coverage is MFMA-only here")
        ran = 0
        for pipeline, knobs in (
            ("mem", {}),
            ("compv4", {}),
            ("compv3", {"prefetch_global_regs": True}),
            ("mem", {"unroll_k": True}),
            ("compv4", {"prefetch_global_regs": True, "unroll_k": True}),
            ("mem", {"async_dma": True}),
        ):
            for dtype in _FP32_DTYPES:
                for shape in self._CASES:
                    for epilogue in _EPILOGUES:
                        label = f"{shape.id} {dtype} {pipeline}/{epilogue} {knobs}"
                        with self.subTest(label=label):
                            ok, why = _run_one(
                                GPU_ARCH,
                                shape,
                                dtype,
                                pipeline,
                                epilogue,
                                uniform_k_decode=True,
                                **knobs,
                            )
                            self.assertTrue(ok, f"FAIL {label} on {GPU_ARCH}: {why}")
                            if not why.startswith("skip"):
                                ran += 1
        self.assertGreater(ran, 0)


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdWHalo(unittest.TestCase):
    """The W-axis halo K loop of the 2-D and 3-D forward kernels (fwd_whalo_applies)
    against an fp64 reference: several channel chunks, an odd W and image
    and batch edges inside one M tile, depth / height dilation, a partial N
    tile, on the K-packed fp32 and the pre-split TF32 phases."""

    # (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn)
    _TILES = (
        (128, 32, 32, 4, 1, 16),
        (64, 64, 32, 2, 2, 16),
        (64, 32, 64, 2, 1, 32),
    )
    _CASES = (
        _Shape(
            "3d_N2D3H5W7C64K32",
            N=2,
            Hi=5,
            Wi=7,
            C=64,
            K=32,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            Di=3,
            Z=3,
            sD=1,
            pD=1,
            dD=1,
        ),
        _Shape(
            "3d_dil2_N1D5H6W5C64K16",
            N=1,
            Hi=6,
            Wi=5,
            C=64,
            K=16,
            Y=3,
            X=3,
            pH=2,
            pW=1,
            dH=2,
            Di=5,
            Z=3,
            sD=1,
            pD=2,
            dD=2,
        ),
        _Shape(
            "3d_Z1_N1D2H6W9C64K24",
            N=1,
            Hi=6,
            Wi=9,
            C=64,
            K=24,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            Di=2,
            Z=1,
            sD=1,
            pD=0,
            dD=1,
        ),
        _Shape("2d_N3H5W7C64K32", N=3, Hi=5, Wi=7, C=64, K=32, Y=3, X=3, pH=1, pW=1),
        _Shape(
            "2d_dil2_N2H6W5C64K16",
            N=2,
            Hi=6,
            Wi=5,
            C=64,
            K=16,
            Y=3,
            X=3,
            pH=2,
            pW=1,
            dH=2,
        ),
        _Shape(
            "2d_1x3_N2H4W9C128K24", N=2, Hi=4, Wi=9, C=128, K=24, Y=1, X=3, pH=0, pW=1
        ),
    )

    def test_whalo(self):
        if GPU_ARCH != "gfx950":
            self.skipTest("the W-halo loop is gfx950-only")
        from kernels.common.conv_implicit_gemm import (
            ConvDataSpec,
            ConvProblem,
            ImplicitGemmConvSpec,
            fwd_whalo_applies,
        )

        for tile in self._TILES:
            tile_m, tile_n, tile_k, warp_m, warp_n, wt = tile
            # The tile really carries the halo loop it is meant to cover.
            probe = ImplicitGemmConvSpec(
                problem=ConvProblem(
                    N=1,
                    Hi=6,
                    Wi=6,
                    C=64,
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
                data=ConvDataSpec("fp32", "fp32", "fp32"),
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=4 if wt == 16 else 2,
                pipeline="mem",
            )
            self.assertTrue(fwd_whalo_applies(probe, "gfx950"), tile)
            for dtype in _FP32_DTYPES:
                for shape in self._CASES:
                    for pipeline in ("mem", "compv4"):
                        with self.subTest(
                            tile=tile, dtype=dtype, shape=shape.id, pipeline=pipeline
                        ):
                            ok, why = _run_one(
                                GPU_ARCH, shape, dtype, pipeline, "cshuffle", tile=tile
                            )
                            self.assertTrue(ok, why)
                            self.assertFalse(why.startswith("skip"), why)

    def test_whalo_tf32_wide_n(self):
        """2-D TF32 takes the loop on wide N tiles and with several N tiles
        per group (_fwd_whalo_any_n): a 128-wide N tile over 160 and 256
        output channels."""
        if GPU_ARCH != "gfx950":
            self.skipTest("the W-halo loop is gfx950-only")
        from dataclasses import replace

        from kernels.common.conv_implicit_gemm import (
            ConvDataSpec,
            ConvProblem,
            ImplicitGemmConvSpec,
            fwd_whalo_applies,
        )

        probe = ImplicitGemmConvSpec(
            problem=ConvProblem(N=1, Hi=6, Wi=6, C=64, K=256, Y=3, X=3, pH=1, pW=1),
            data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
            tile_m=128,
            tile_n=128,
            tile_k=64,
            warp_m=2,
            warp_n=4,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            pipeline="compv4",
        )
        self.assertTrue(fwd_whalo_applies(probe, "gfx950"))
        # The register-prefetch kernel of the same geometry keeps its plain
        # loop, and so does fp32 on a wide N tile.
        self.assertFalse(
            fwd_whalo_applies(replace(probe, prefetch_global_regs=True), "gfx950")
        )
        self.assertFalse(
            fwd_whalo_applies(
                replace(
                    probe,
                    data=ConvDataSpec("fp32", "fp32", "fp32"),
                    warp_tile_k=2,
                ),
                "gfx950",
            )
        )
        shapes = (
            _Shape(
                "2d_N2H5W7C64K160", N=2, Hi=5, Wi=7, C=64, K=160, Y=3, X=3, pH=1, pW=1
            ),
            _Shape(
                "2d_N1H6W9C64K256", N=1, Hi=6, Wi=9, C=64, K=256, Y=3, X=3, pH=1, pW=1
            ),
        )
        for tile in ((64, 128, 32, 2, 2, 32), (128, 128, 64, 2, 4, 32)):
            for shape in shapes:
                for pipeline in ("mem", "compv4"):
                    with self.subTest(tile=tile, shape=shape.id, pipeline=pipeline):
                        ok, why = _run_one(
                            GPU_ARCH, shape, "tf32", pipeline, "cshuffle", tile=tile
                        )
                        self.assertTrue(ok, why)
                        self.assertFalse(why.startswith("skip"), why)


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdFp32KPack(unittest.TestCase):
    """The K-packed fp32 MFMA phase (``_fwd_f32_k_pack``) against an fp64
    reference: both fp32 atoms, a K step of four atoms and of two, the
    double-buffered and unrolled K loops, async loads and a K that is not a
    tile multiple (C=24 with 3x3 taps)."""

    # (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn) -> k_pack
    _TILES = (
        ((32, 32, 32, 2, 2, 16), 4),  # 16x16x4, 8 atoms per K tile
        ((32, 32, 8, 2, 2, 16), 2),  # 16x16x4, 2 atoms per K tile
        ((64, 64, 16, 2, 2, 32), 4),  # 32x32x2, 8 atoms per K tile
    )
    _CASES = (
        _Shape("3x3_N2H9W9C24K40", N=2, Hi=9, Wi=9, C=24, K=40, Y=3, X=3, pH=1, pW=1),
        _Shape("1x1_N2H14W14C64K32", N=2, Hi=14, Wi=14, C=64, K=32, Y=1, X=1),
    )

    def test_k_pack(self):
        if GPU_ARCH != "gfx950":
            self.skipTest("the K-packed fp32 phase is gfx950-only")
        from kernels.common.conv_implicit_gemm import (
            ConvDataSpec,
            ConvProblem,
            ImplicitGemmConvSpec,
            _fwd_f32_k_pack,
        )

        for tile, want in self._TILES:
            # The tile really runs the packed phase it is meant to cover.
            probe = ImplicitGemmConvSpec(
                problem=ConvProblem(N=1, Hi=8, Wi=8, C=32, K=32, Y=3, X=3),
                data=ConvDataSpec("fp32", "fp32", "fp32"),
                tile_m=tile[0],
                tile_n=tile[1],
                tile_k=tile[2],
                warp_m=tile[3],
                warp_n=tile[4],
                warp_tile_m=tile[5],
                warp_tile_n=tile[5],
                warp_tile_k=4 if tile[5] == 16 else 2,
            )
            self.assertEqual(_fwd_f32_k_pack(probe, GPU_ARCH), want, tile)
            for pipeline, knobs in (
                ("mem", {}),
                ("compv3", {}),
                ("compv4", {}),
                ("compv4", {"unroll_k": True}),
                ("mem", {"async_dma": True}),
                ("mem", {"prefetch_global_regs": True}),
                ("compv4", {"prefetch_global_regs": True}),
                ("compv4", {"prefetch_global_regs": True, "unroll_k": True}),
                ("compv3", {"nontemporal_store": True}),
            ):
                for shape in self._CASES:
                    for epilogue in _EPILOGUES:
                        with self.subTest(
                            tile=tile, pipeline=pipeline, knobs=knobs, shape=shape.id
                        ):
                            ok, why = _run_one(
                                GPU_ARCH,
                                shape,
                                "fp32",
                                pipeline,
                                epilogue,
                                tile=tile,
                                **knobs,
                            )
                            self.assertTrue(ok, why)


def _launch_fwd(spec, arch: str, A_t, B_t):
    """Build, compile and launch the forward ``spec`` on ``A_t`` / ``B_t``
    (fp32 NHWC / KYXC tensors); return the output tensor."""
    import torch

    from rocke import compile_kernel
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm import build_implicit_gemm_conv
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    problem = spec.problem
    artifact = compile_kernel(build_implicit_gemm_conv(spec, arch=arch), arch=arch)
    depth = (problem.Do,) if problem.is_3d else ()
    D_t = torch.empty(
        problem.N, *depth, problem.Ho, problem.Wo, problem.K, dtype=torch.float32
    )
    rt = Runtime()
    A_dev, B_dev, D_dev = (
        rt.alloc(A_t.nbytes),
        rt.alloc(B_t.nbytes),
        rt.alloc(D_t.nbytes),
    )
    rt.memcpy_h2d(A_dev, _u8(A_t), A_t.nbytes)
    rt.memcpy_h2d(B_dev, _u8(B_t), B_t.nbytes)
    rt.memset(D_dev, 0xFF, D_t.nbytes)
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=conv_args_signature("fp32", is_3d=problem.is_3d),
    )
    grid = (
        (spec.grid_N_gemm + spec.tile_n - 1) // spec.tile_n,
        (spec.grid_M + spec.tile_m - 1) // spec.tile_m,
        spec.grid_groups,
    )
    values = ConvArgs.from_problem(
        problem, tile_m=spec.tile_m, tile_n=spec.tile_n
    ).to_launch_values(
        int(A_dev), int(B_dev), int(D_dev), A_t.nbytes, B_t.nbytes, D_t.nbytes
    )
    launcher(
        values,
        config=LaunchConfig(
            grid=grid, block=(spec.launch_block_size, 1, 1), fence=True
        ),
    )
    D_cpu = torch.empty_like(D_t)
    rt.memcpy_d2h(_u8(D_cpu), D_dev, D_t.nbytes)
    for ptr in (A_dev, B_dev, D_dev):
        rt.free(ptr)
    return D_cpu


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdTf32PresplitBitExact(unittest.TestCase):
    """Pre-split TF32 tiles (``_tf32_presplit_applies``) give the emulated
    BF16x3 kernel's result bit for bit: the same kernel with a row pad of 4
    (row stride 36, which keeps the emulated path) is the reference. The inputs
    mix ordinary values with ones whose bf16 rounding overflows, to cover the
    split's saturation."""

    def test_bit_exact(self):
        if GPU_ARCH != "gfx950":
            self.skipTest("the pre-split TF32 tiles are gfx950-only")
        import torch

        from kernels.common.conv_implicit_gemm import (
            ConvDataSpec,
            ConvProblem,
            ImplicitGemmConvSpec,
        )

        problem = ConvProblem(N=2, Hi=9, Wi=9, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        torch.manual_seed(0)
        A_t = torch.empty(2, 9, 9, 64).uniform_(-1.0, 1.0)
        B_t = torch.empty(64, 3, 3, 64).uniform_(-1.0, 1.0)
        # Past the largest finite bf16 once rounded: the saturated big half.
        A_t.view(-1)[::97] = 3.3961e38
        A_t.view(-1)[1::97] = -3.3961e38
        B_t.view(-1)[::89] = 1.0e-30
        for m, k, pipeline, knobs in (
            (32, 16, "compv4", {}),
            (16, 32, "mem", {"unroll_k": True}),
            (32, 16, "compv3", {"prefetch_global_regs": True}),
            (32, 16, "compv4", {"prefetch_global_regs": True, "unroll_k": True}),
        ):
            with self.subTest(atom=(m, k), pipeline=pipeline, knobs=knobs):
                spec = ImplicitGemmConvSpec(
                    problem=problem,
                    data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                    tile_m=64,
                    tile_n=64,
                    tile_k=32,
                    warp_m=2,
                    warp_n=2,
                    warp_tile_m=m,
                    warp_tile_n=m,
                    warp_tile_k=k,
                    pipeline=pipeline,
                    epilogue="cshuffle",
                    **knobs,
                )
                got = _launch_fwd(spec, GPU_ARCH, A_t, B_t)
                want = _launch_fwd(
                    replace(spec, name="emulated", lds_k_pad=4), GPU_ARCH, A_t, B_t
                )
                self.assertTrue(
                    torch.equal(got.view(torch.int32), want.view(torch.int32)),
                    "pre-split result differs from the emulated one",
                )


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvFwdTf32GlobalPresplitBitExact(unittest.TestCase):
    """TF32 global pre-split operands (``tf32_global_presplit_a`` / ``_b``):
    the conv_tf32_presplit pre-pass writes each operand's image on the device,
    the kernel reads the images, and the result equals the in-kernel pre-split
    kernel's bit for bit -- on every register-staged loop, each operand alone
    and both, 1-, 2- and 4-wide loads, 2-D and 3-D (the halo loop)."""

    def _images(self, spec, A_t, B_t):
        import numpy as np
        import torch

        from kernels.common.conv_implicit_gemm import tf32_global_presplit_groups
        from kernels.common.conv_tf32_presplit import tf32_presplit_spec_for
        from tests.test_conv_tf32_presplit import run_presplit

        out = []
        for t, group in zip((A_t, B_t), tf32_global_presplit_groups(spec)):
            if group is None:
                out.append(t)
                continue
            img = run_presplit(t.numpy(), tf32_presplit_spec_for(t.numel(), group))
            out.append(torch.from_numpy(img.view(np.float32).copy()).reshape(t.shape))
        return out

    def test_bit_exact(self):
        if GPU_ARCH != "gfx950":
            self.skipTest("the TF32 global pre-split is gfx950-only")
        import torch

        from kernels.common.conv_implicit_gemm import (
            ConvDataSpec,
            ConvProblem,
            ImplicitGemmConvSpec,
        )

        problems = {
            "2d": ConvProblem(N=2, Hi=9, Wi=9, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            "3d": ConvProblem(
                **dict(N=1, Di=6, Hi=7, Wi=9, C=32, K=32, Z=3, Y=3, X=3),
                **dict(pD=1, pH=1, pW=1, sD=1, dD=1),
            ),
        }
        torch.manual_seed(0)
        for m, k, pipeline, knobs, ops, dims in (
            (32, 16, "compv4", {}, "ab", "2d"),
            (16, 32, "mem", {"unroll_k": True}, "a", "2d"),
            (32, 16, "compv3", {"prefetch_global_regs": True}, "b", "2d"),
            (
                32,
                16,
                "compv4",
                {"prefetch_global_regs": True, "unroll_k": True},
                "ab",
                "2d",
            ),
            (16, 32, "compv4", {"vector_size_a": 1, "vector_size_b": 1}, "ab", "2d"),
            (16, 32, "compv4", {"vector_size_a": 2, "vector_size_b": 2}, "ab", "2d"),
            (16, 32, "compv3", {"prefetch_global_regs": True}, "ab", "3d"),
        ):
            problem = problems[dims]
            di, z = ((problem.Di,), (problem.Z,)) if problem.is_3d else ((), ())
            A_t = torch.empty(problem.N, *di, problem.Hi, problem.Wi, problem.C)
            B_t = torch.empty(problem.K, *z, problem.Y, problem.X, problem.C)
            A_t.uniform_(-1.0, 1.0)
            B_t.uniform_(-1.0, 1.0)
            A_t.view(-1)[::97] = 3.3961e38
            A_t.view(-1)[1::97] = -3.3961e38
            B_t.view(-1)[::89] = 1.0e-30
            with self.subTest(atom=(m, k), pipeline=pipeline, knobs=knobs, ops=ops):
                spec = ImplicitGemmConvSpec(
                    problem=problem,
                    data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                    tile_m=64,
                    tile_n=32 if problem.is_3d else 64,
                    tile_k=32,
                    warp_m=2,
                    warp_n=1 if problem.is_3d else 2,
                    warp_tile_m=m,
                    warp_tile_n=m,
                    warp_tile_k=k,
                    pipeline=pipeline,
                    epilogue="cshuffle",
                    **knobs,
                )
                gps = replace(
                    spec,
                    tf32_global_presplit_a="a" in ops,
                    tf32_global_presplit_b="b" in ops,
                )
                got = _launch_fwd(gps, GPU_ARCH, *self._images(gps, A_t, B_t))
                want = _launch_fwd(spec, GPU_ARCH, A_t, B_t)
                self.assertTrue(
                    torch.equal(got.view(torch.int32), want.view(torch.int32)),
                    "global pre-split result differs from the in-kernel split",
                )


def _assert_case_ran(test, ok: bool, why: str) -> None:
    """Fail unless the case was actually built, launched and compared.

    ``_run_one`` reports an unbuildable spec as ``(True, "skip (...)")`` so a
    sweep can step past configs an arch does not support. A test that only
    asserts ``ok`` therefore passes when every one of its cases was skipped.
    The wgrad copy of this guard exists because the merged cases there silently
    skipped their entire ``group_merge > 1`` axis; the same trap is live here,
    since the gate rejects every merged spec on a ``groups == 1`` shape.
    """
    test.assertTrue(ok, why)
    test.assertFalse(why.startswith("skip"), f"case was skipped rather than run: {why}")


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
        _assert_case_ran(self, ok, why)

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
                _assert_case_ran(self, ok, why)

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
                    _assert_case_ran(self, ok, why)

    def test_merged_wavelet(self):
        # The wavelet load waves fetch B through their own loader; it must
        # take the merged (diagonal-masked) B descriptor like the sync path.
        if not _IS_WMMA:
            self.skipTest("wavelet is WMMA/gfx1250 only")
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
                        _assert_case_ran(self, ok, why)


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
