# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Attention kernel builder tests extracted from platform/tests/test_rocke.py.

Covers the full SDPA/MHA/FMHA library build surface:

  - ``TestAttentionHelpers``           : unified attention support gates,
                                          scalar/tiled compile smoke tests,
                                          dispatch matrix drift net, and
                                          spec-builder parity.
  - ``TestAttentionCdnaPrimitives``    : waves-per-EU attribute on the
                                          tiled 2D attention kernel.
  - ``TestEveryAttentionKernelUsesMfma``: gremlin — assert the FMHA MFMA
                                          kernel emits a real mfma intrinsic.
  - ``TestExtendedAttentionBuilds``    : varlen, appendKV, paged-prefill,
                                          splitKV, head-grouping, BWD, FP8.
  - ``TestSageAttentionBuilds``        : sage attention quantisation modes.
  - ``TestSparseAttentionBuilds``      : jenga and VSA sparse attention.
  - ``TestFmhaKernelBuilder``          : FmhaKernelBuilder boilerplate API.

All tests are pure codegen (no GPU, no subprocess).
"""

from __future__ import annotations

import importlib
import itertools
import unittest
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from rocke import lower_kernel_to_llvm
from rocke.core.ir import KernelDef
from rocke.tests.comgr import compile_kernel_or_skip, loaded_compiler_build
from rocke.tests.compiler_tools import require_hsaco_tools, require_tools_or_skip
from rocke.tests.lanes import TICKET, import_or_skip_until
from rocke.tests.pending_lanes import (
    measured_budget_kernels,
    measured_scratch_allowance,
)

from ._dense_paged_stand_ins import dense_arch_spec_class

from kernels import (
    UnifiedAttentionProblem,
    UnifiedAttention2DSpec,
    UnifiedAttention3DSpec,
    UnifiedAttentionReduceSpec,
    attention_3d_workspace_nbytes,
    build_unified_attention_2d,
    build_unified_attention_3d,
    build_unified_attention_reduce,
    supports_native_unified_attention,
)


def _patch_resolved_arch(arch: str):
    """Pin the resolved attention arch for a test, on the module that defines it.

    ``_resolve_attention_arch`` lives in ``kernels.common.attention_unified`` and
    ``builders.common.attention_spec_builder`` reaches it through that module
    handle, so this one patch steers the builder too. A bound import in the
    builder would freeze the reference at import time, leaving it on the real
    device arch and silently ignoring the test's requested arch on any host whose
    GPU differs (e.g. an ``arch='gfx950'`` case on a gfx942 box). That invariant
    is pinned by ``test_arch_binding_guard.py``; it is not re-asserted here.
    """
    from unittest import mock

    import kernels.common.attention_unified as _au

    return mock.patch.object(_au, "_resolve_attention_arch", return_value=arch)


# ---------------------------------------------------------------------
# comgr build + resource-budget smoke (no torch, no GPU launch)
# ---------------------------------------------------------------------
#
# The IR-text asserts elsewhere in this file stop at ``lower_kernel_to_llvm`` and
# never invoke comgr -- so a kernel that lowers to valid-looking IR but is
# rejected at codegen (e.g. LDS over the arch cap, register overflow, an ISA
# intrinsic invalid for the target) sails through. That is exactly the gap that
# let the fp16 D128 prefill LDS-overflow regression reach ``develop`` and 8 perf
# sweeps (81920 B > the gfx942 64 KB cap) before the dashboard caught it.
#
# ``compile_kernel`` runs the full comgr pipeline (IR -> BC -> relocatable ->
# HSACO) and needs NEITHER torch NOR a GPU, and can target any arch from any box
# via the ``arch=`` triple -- so it is CI-able on a plain comgr/LLVM host. The
# helpers below reach comgr and additionally assert the emitted kernel fits the
# arch resource budget (LDS today; the readelf-parsed HSACO also carries VGPR/
# SGPR for future soft-occupancy checks).


# Some shipped attention kernels are tuned for a wave count that pins VGPR at the
# ceiling it dictates. Spill is checked separately: every kernel's scratch budget is
# 0, except a measured, compiler-keyed allowance in
# rocke.tests.pending_lanes.MEASURED_BUDGETS (how much a kernel spills at its cap is
# a property of the toolchain, not of the kernel -- the figure moves between
# compiler releases while the kernel body does not). What this table adds is the
# occupancy floor: a change that pushes register or LDS pressure past the point
# where the tuned wave count still fits. The scratch bound cannot see that --
# spilling is exactly the mechanism that holds occupancy constant -- so it is a
# distinct signal. Occupancy is the static multi-limiter estimate
# (``benchmark.perf.occupancy.estimate_occupancy_detail``: min over VGPR / AGPR /
# LDS / workgroup / wave cap, no GPU). Its VGPR file matches the compiler; its
# AGPR, LDS and workgroup limiters are still PROVISIONAL pending rocprofv3
# calibration on real hardware, so treat it as a floor, not an exact oracle. The
# key is the exact kernel name, so if the shipped geometry changes (and with it the
# name) the floor evaporates; ``test_every_declared_budget_names_a_budget_case``
# turns that into a red test. A floor or measured allowance must therefore name a
# kernel of ``_BUDGET_CASE_SETS``: a kernel only another test of this file
# checks needs a budget case first.
_MIN_WAVES_PER_SIMD = {
    # gfx950 dense persistent prefill (runtime shape, so no hq/kv/sq/sk tokens): the
    # 512-thread (8-wave) workgroup pins VGPR at the 256 ceiling independent of
    # waves_per_eu, so the occupancy floor is the live constraint. Tuned for 2
    # waves/SIMD (512 VGPR/SIMD // 256). The LSE variant keeps the same limit.
    "rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist256_bthkvmin": 2,
    "rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_lse_persist256_bthkvmin": 2,
    # gfx942 fp16 D128 tiled-2d (shipped default geometry): 2 waves/EU caps VGPR at
    # 256.
    "rocke_uattn2d_tiled_d128_b64_g4_fp16_w4_wpe2_mw32_mfma32x8_stqk_s1_mask1_hoist_mlim_kvcpall_cfvst_ksring_rd2": 2,
    # gfx942 fp16 D128 paged prefill at the BN=64 tile (wpe2).
    "rocke_attention_dense_d128_hq32_kv8_bn64_fp16_sq8192_sk8192_causal_swa4096_pgd16_nb512_lazyrs_gfx942_b1_wpe2": 2,
    # gfx942 D128 paged prefill at the smaller BN=32 tile (wpe2, window skip).
    "rocke_attention_dense_d128_hq16_kv4_bn32_fp16_bm128_sq1024_sk1024_causal_swa256_pgd16_nb128_lazyrs_gfx942_b1_wpe2_wskip": 2,
    "rocke_attention_dense_d128_hq16_kv4_bn32_bf16_bm128_sq1024_sk1024_causal_swa256_pgd16_nb128_lazyrs_gfx942_b1_wpe2_wskip": 2,
}

# This file's path in rocke.tests.pending_lanes.MEASURED_BUDGETS.
_MEASURED_BUDGETS_PATH = "library/tests/test_attention_builds.py"


def _assert_resources_fit(art, *, arch: str, kernel_name: str = ""):
    """Assert the emitted HSACO fits ``arch``'s resource budget.

    Two distinct failure modes, because comgr treats them differently:

    - **LDS over the arch cap** -- comgr *hard-errors* at codegen (no fallback),
      so the bare compile already catches it; the explicit cap check here fires
      one step earlier with a readable diagnostic instead of a raw ComgrError,
      and catches the *soft* case (fits the hard cap but a change grew it toward
      the ceiling).
    - **Register (VGPR) over-subscription** -- the compiler does NOT fail; it
      *spills to scratch* and the kernel still compiles, then runs at reduced
      occupancy with scratch traffic. A pass/fail compile check is blind to this,
      so we assert ``scratch_bytes`` stays within its budget: 0, unless the
      kernel has a measured allowance on the loaded compiler in
      ``rocke.tests.pending_lanes.MEASURED_BUDGETS``.
    - **Occupancy drop** -- a change can push register/LDS pressure past the point
      where the kernel's tuned wave count still fits; the scratch bound cannot see
      this (spilling holds occupancy constant), so for kernels in
      ``_MIN_WAVES_PER_SIMD`` we also assert the static multi-limiter occupancy stays
      at or above that floor.

    Resource fields come from ``group_segment_fixed_size`` /
    ``private_segment_fixed_size`` in the code object, read via ``llvm-readelf``
    (present in any ROCm image; no GPU). Skips only if readelf is unavailable."""
    import tempfile
    from pathlib import Path

    from rocke.analysis.isa import analyze_hsaco
    from rocke.core.arch.target import ArchTarget

    cap = ArchTarget.from_gfx(arch).lds_capacity_bytes
    hsaco = bytes(art.hsaco)
    with tempfile.NamedTemporaryFile(suffix=".hsaco", delete=True) as fh:
        fh.write(hsaco)
        fh.flush()
        try:
            res = analyze_hsaco(Path(fh.name)).resources
        except (FileNotFoundError, RuntimeError) as e:  # pragma: no cover
            require_tools_or_skip(f"HSACO introspection tool unavailable: {e}")

    name = kernel_name or "kernel"
    lds = res.lds_bytes
    if lds is None:  # pragma: no cover - metadata shape drift
        pytest.skip("could not parse group_segment_fixed_size from HSACO")
    assert lds <= cap, (
        f"{name} LDS {lds} B exceeds {arch} cap {cap} B (over by {lds - cap} B) "
        f"-- comgr codegen rejection at larger tiles / seq"
    )
    # Register overflow does not fail the compile -- it spills. Scratch use above
    # the kernel's budget (0 unless it has a measured allowance on the loaded
    # compiler) is a register-budget regression, so treat it as a failure.
    scratch = res.scratch_bytes
    if scratch is not None:
        max_scratch = measured_scratch_allowance(
            _MEASURED_BUDGETS_PATH, kernel_name, loaded_compiler_build()
        )
        assert scratch <= max_scratch, (
            f"{name} spills {scratch} B to scratch on {arch} (VGPR {res.vgpr_count}), "
            f"over its {max_scratch} B budget -- register over-subscription; kernel "
            f"compiles but loses occupancy"
        )
    # Occupancy floor: for kernels tuned to a known wave count, assert the static
    # multi-limiter occupancy has not fallen below it. Complementary to the scratch
    # bound above -- catches an occupancy drop the byte count cannot see.
    min_waves = _MIN_WAVES_PER_SIMD.get(kernel_name)
    if min_waves is not None:
        from rocke.benchmark.perf.occupancy import estimate_occupancy_detail

        det = estimate_occupancy_detail(hsaco, arch)
        if not det:
            # A declared floor with no occupancy model for this arch is an author
            # error, not an environment condition -- the readelf-unavailable case
            # already pytest.skip'd above, so {} here means "arch not in _ARCH_CAPS"
            # (e.g. a gfx1250 budget). Skip loudly rather than pass the floor silently.
            pytest.skip(
                f"no occupancy model for {arch}; cannot enforce the "
                f"min_waves_per_simd floor for {name}"
            )
        occ = det["waves_per_simd"]
        assert occ >= min_waves, (
            f"{name} achieves {occ} waves/SIMD on {arch} "
            f"(limiter {det.get('limited_by')}, VGPR {res.vgpr_count}), below "
            f"its tuned floor of {min_waves} -- occupancy regression"
        )


# The shipped 2D-tiled attention geometries the provider dispatches, spanning the
# regressed axes: (arch x dtype x head_dim), at a prefill seq large enough to
# exercise the flash path that overflowed LDS in the fp16 D128 prefill regression.
#
# Specs are built via the REAL selector (``au._tiled_spec_from_problem``) from a
# ``UnifiedAttentionProblem`` -- the same path the provider ships -- so the test
# exercises the actual dispatch decision and picks up arch-correct spec fields
# instead of a hand-guessed geometry (each arch's spec class carries different
# fields). Kept curated, not a cartesian product: one compile per shipped variant.
def _budget_problem(
    *,
    head_size,
    num_query_heads,
    num_kv_heads,
    dtype,
    seq=2048,
    block_size=64,
    sliding_window=0,
):
    return UnifiedAttentionProblem(
        total_q=seq,
        num_seqs=1,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        dtype=dtype,
        sliding_window=sliding_window,
    )


_TILED_2D_BUDGET_GEOMETRIES = [
    # (label, arch, problem_kwargs)
    (
        "fp16_d128_gqa32x8",
        "gfx942",
        dict(head_size=128, num_query_heads=32, num_kv_heads=8, dtype="fp16"),
    ),
    (
        "bf16_d128_gqa32x8",
        "gfx942",
        dict(head_size=128, num_query_heads=32, num_kv_heads=8, dtype="bf16"),
    ),
    (
        "fp16_d128_gqa32x8",
        "gfx950",
        dict(head_size=128, num_query_heads=32, num_kv_heads=8, dtype="fp16"),
    ),
    (
        "bf16_d128_gqa32x8",
        "gfx950",
        dict(head_size=128, num_query_heads=32, num_kv_heads=8, dtype="bf16"),
    ),
    (
        "fp16_d64_gqa64x8",
        "gfx942",
        dict(head_size=64, num_query_heads=64, num_kv_heads=8, dtype="fp16"),
    ),
    # Both D64 dtypes ride the narrowed (width-16) ring, and bf16 reaches the
    # selector through the bf16-wide spec branch rather than the fp16 one, so the
    # fp16 row above does not cover it.
    (
        "bf16_d64_gqa64x8",
        "gfx942",
        dict(head_size=64, num_query_heads=64, num_kv_heads=8, dtype="bf16"),
    ),
    # Sliding-window D128 takes a SEPARATE non-ring geometry (the flash/ring
    # paths gate on ``sliding_window == 0``; SW picks its own tile), so LDS/reg
    # pressure changes there are not covered by the plain-causal rows above.
    (
        "fp16_d128_sw_gqa32x8",
        "gfx942",
        dict(
            head_size=128,
            num_query_heads=32,
            num_kv_heads=8,
            dtype="fp16",
            sliding_window=128,
        ),
    ),
    (
        "bf16_d128_sw_gqa32x8",
        "gfx942",
        dict(
            head_size=128,
            num_query_heads=32,
            num_kv_heads=8,
            dtype="bf16",
            sliding_window=128,
        ),
    ),
    # gfx950 D128 bs16 sliding-window single-batch combo (this PR): the
    # transposed-32x32 online-softmax path, now admitting bf16 alongside
    # fp16. Distinct geometry from the gfx942 SW rows above (block_size=16,
    # not the default 64), so those don't exercise this combo's LDS/scratch
    # budget.
    (
        "fp16_d128_bs16_sw_gqa32x8",
        "gfx950",
        dict(
            head_size=128,
            num_query_heads=32,
            num_kv_heads=8,
            dtype="fp16",
            block_size=16,
            sliding_window=128,
        ),
    ),
    (
        "bf16_d128_bs16_sw_gqa32x8",
        "gfx950",
        dict(
            head_size=128,
            num_query_heads=32,
            num_kv_heads=8,
            dtype="bf16",
            block_size=16,
            sliding_window=128,
        ),
    ),
    # gfx950 bf16 D64 bs32 GQA-8 prefill: the selector puts this cohort on the
    # transposed-32x32 combo stack (half-local PV, fast paged-KV descriptor), a
    # geometry none of the D128 rows above builds.
    (
        "bf16_d64_bs32_gqa64x8_combo",
        "gfx950",
        dict(
            head_size=64,
            num_query_heads=64,
            num_kv_heads=8,
            dtype="bf16",
            block_size=32,
        ),
    ),
    # gfx950 bf16 D64 short prefill (Sq <= 1024): the selector adds the V
    # double buffer, which doubles the V staging in LDS.
    (
        "bf16_d64_short_vdbuf_gqa64x8",
        "gfx950",
        dict(
            head_size=64,
            num_query_heads=64,
            num_kv_heads=8,
            dtype="bf16",
            seq=1024,
        ),
    ),
    # gfx950 bf16 D256 prefill: the D256 override set (Q held in registers,
    # softmax/MFMA interleave mode 2, single-buffered padded K) is the widest
    # register and LDS footprint the 2D path ships.
    (
        "bf16_d256_gqa16x2",
        "gfx950",
        dict(head_size=256, num_query_heads=16, num_kv_heads=2, dtype="bf16"),
    ),
]


@dataclass(frozen=True)
class _BudgetCase:
    """One kernel a budget test compiles and holds to ``_assert_resources_fit``:
    the subtest parameters it reports under, the arch it targets, and how to
    build it. Building is cheap (no compile), so the declared-budget check
    builds every case to learn the kernel names without compiling any."""

    params: dict[str, object]
    arch: str
    build: Callable[[], KernelDef]


def _tiled_2d_budget_cases() -> list[_BudgetCase]:
    """The shipped 2D-tiled geometries (``_TILED_2D_BUDGET_GEOMETRIES``), each
    spec chosen by the real selector with the resolved arch pinned."""
    import kernels.common.attention_unified as unified_attention
    from kernels import build_unified_attention_2d_tiled

    def build(arch, problem_kwargs):
        with _patch_resolved_arch(arch):
            problem = _budget_problem(**problem_kwargs)
            spec = unified_attention._tiled_spec_from_problem(problem, arch)
            return build_unified_attention_2d_tiled(spec, arch=arch)

    return [
        _BudgetCase(
            dict(geometry=label, arch=arch),
            arch,
            lambda arch=arch, problem_kwargs=problem_kwargs: build(
                arch, problem_kwargs
            ),
        )
        for label, arch, problem_kwargs in _TILED_2D_BUDGET_GEOMETRIES
    ]


def _gfx950_dense_prefill_budget_cases() -> list[_BudgetCase]:
    """The gfx950 dense prefill: default, persistent, and the LSE variants."""
    from kernels import AttentionDenseSpec, build_attention_dense
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

    base = AttentionDenseSpec(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )
    lse_base = Gfx950AttentionDenseSpec(
        batch=base.batch,
        seqlen_q=base.seqlen_q,
        seqlen_kv=base.seqlen_kv,
        num_query_heads=base.num_query_heads,
        num_kv_heads=base.num_kv_heads,
        head_size=base.head_size,
        causal=base.causal,
        dtype=base.dtype,
        emit_lse=True,
    )
    return [
        _BudgetCase(
            dict(variant=label),
            "gfx950",
            lambda spec=spec: build_attention_dense(spec, arch="gfx950"),
        )
        for label, spec in (
            ("default", base),
            ("persistent", replace(base, persistent=True)),
            ("lse_default", lse_base),
            ("lse_persistent", replace(lse_base, persistent=True)),
            ("lse_wide", replace(lse_base, persistent=True, wide_lds_dma=True)),
        )
    ]


def _gfx942_dispatched_dense_budget_cases() -> list[_BudgetCase]:
    """The gfx942 dense prefill specs the dispatch factory ships: D64 / D128 x
    fp16 / bf16 x bf16 / fp8 K/V, with and without LSE.

    The fp8 rows are not a variation on the bf16 ones. The sync-dequant loader
    holds a whole chunk of each tile live in registers where the bf16 DMA holds
    none (it moves HBM straight to LDS), so fp8 is the register-pressure
    direction of this kernel and the one that can start spilling without any
    of the bf16 rows moving. The fp8 specs also inherit their ``waves_per_eu``
    from the bf16 row of the same (head_size, dtype) -- see
    :func:`kernels.gfx942.attention_dense._tuned_waves_per_eu` -- so the budget
    the compiler is held to under fp8 was picked by a measurement that did not
    include fp8. These rows are what notices if that inheritance stops fitting.
    """
    from dispatch.attention import AttentionRequest, attention_tuning_spec
    from kernels.gfx942.attention_dense import build_attention_dense

    def build(head_size, dtype, emit_lse, use_fp8):
        request = AttentionRequest(
            batch=1,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=4096,
            seqlen_k=4096,
            hdim_q=head_size,
            hdim_v=head_size,
            arch="gfx942",
            mask_type=1,
            dtype=dtype,
            emit_lse=emit_lse,
            use_fp8=use_fp8,
            # gfx942 decodes FNUZ; the OCP spelling is refused on this arch.
            fp8_fnuz=use_fp8,
        )
        spec = attention_tuning_spec(request, "gfx942_dense").kernel_spec
        assert bool(spec.kv_storage_dtype) == use_fp8, spec.kernel_name()
        return build_attention_dense(spec, arch="gfx942")

    return [
        _BudgetCase(
            dict(head_size=head_size, dtype=dtype, emit_lse=emit_lse, use_fp8=use_fp8),
            "gfx942",
            lambda args=(head_size, dtype, emit_lse, use_fp8): build(*args),
        )
        for head_size, dtype, emit_lse, use_fp8 in itertools.product(
            (64, 128), ("fp16", "bf16"), (False, True), (False, True)
        )
    ]


def _dense_paged_prefill_budget_cases() -> list[_BudgetCase]:
    """The paged dense prefill (fp16/bf16 D128 sliding window, single
    sequence) on gfx942 and gfx950."""

    def build(arch, dtype):
        dense_module = importlib.import_module(f"kernels.{arch}.attention_dense")
        spec = dense_arch_spec_class(dense_module)(
            batch=1,
            seqlen_q=8192,
            seqlen_kv=8192,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype=dtype,
            sliding_window=4096,
            block_n=64,
            paged=True,
            block_size=16,
            num_kv_blocks=512,
        )
        assert "pgd16" in spec.kernel_name(), spec.kernel_name()
        return dense_module.build_attention_dense(spec, arch=arch)

    return [
        _BudgetCase(
            dict(arch=arch, dtype=dtype),
            arch,
            lambda arch=arch, dtype=dtype: build(arch, dtype),
        )
        for arch in ("gfx942", "gfx950")
        for dtype in ("fp16", "bf16")
    ]


def _dense_paged_smaller_tile_budget_cases() -> list[_BudgetCase]:
    """Paged K/V on the smaller dense tiles, each at its page limit. Each spec
    must be one the arch's dense predicate admits."""
    shape = dict(
        batch=1,
        seqlen_q=1024,
        seqlen_kv=1024,
        num_query_heads=16,
        num_kv_heads=4,
        causal=True,
        paged=True,
        num_kv_blocks=128,
    )
    tiles = [
        (
            "gfx942",
            dict(head_size=128, block_m=128, block_size=16),
            ("fp16", "bf16"),
        ),
        (
            "gfx942",
            dict(
                head_size=128,
                block_m=128,
                block_n=32,
                sliding_window=256,
                window_wave_skip=True,
                block_size=16,
            ),
            ("fp16", "bf16"),
        ),
        (
            "gfx942",
            dict(head_size=64, block_m=64, sliding_window=256, block_size=32),
            ("bf16",),
        ),
        (
            "gfx950",
            dict(head_size=128, block_m=128, sliding_window=256, block_size=16),
            ("fp16", "bf16"),
        ),
        (
            "gfx950",
            dict(head_size=64, block_m=128, sliding_window=256, block_size=16),
            ("fp16",),
        ),
    ]

    def spec_of(arch, tile, dtype):
        dense_module = importlib.import_module(f"kernels.{arch}.attention_dense")
        fields = dict(shape, dtype=dtype, **tile)
        if arch == "gfx942":
            fields["waves_per_eu"] = dense_module._tuned_waves_per_eu(
                fields["head_size"], dtype
            )
        return dense_module, dense_arch_spec_class(dense_module)(**fields)

    def build(arch, tile, dtype):
        dense_module, spec = spec_of(arch, tile, dtype)
        admitted, why = dense_module.supports_attention_dense(spec, arch=arch)
        assert admitted, f"{spec.kernel_name()} on {arch}: {why}"
        return dense_module.build_attention_dense(spec, arch=arch)

    return [
        _BudgetCase(
            dict(
                arch=arch, dtype=dtype, name=spec_of(arch, tile, dtype)[1].kernel_name()
            ),
            arch,
            lambda arch=arch, tile=tile, dtype=dtype: build(arch, tile, dtype),
        )
        for arch, tile, dtypes in tiles
        for dtype in dtypes
    ]


# Every set of budget cases. A floor or measured allowance must name a kernel
# one of them builds: see ``test_every_declared_budget_names_a_budget_case``.
_BUDGET_CASE_SETS = (
    _tiled_2d_budget_cases,
    _gfx950_dense_prefill_budget_cases,
    _gfx942_dispatched_dense_budget_cases,
    _dense_paged_prefill_budget_cases,
    _dense_paged_smaller_tile_budget_cases,
)


def _check_budget_cases(test_case: unittest.TestCase, cases: list[_BudgetCase]) -> None:
    """Compile each of ``cases`` through comgr, one subtest each, and hold its
    code object to ``_assert_resources_fit``. Every case analyzes a code object:
    without the tools, the test skips as a whole."""
    require_hsaco_tools()
    for case in cases:
        with test_case.subTest(**case.params):
            kernel = case.build()
            art = compile_kernel_or_skip(kernel, arch=case.arch)
            test_case.assertGreater(art.hsaco_bytes, 0)
            _assert_resources_fit(art, arch=case.arch, kernel_name=kernel.name)


# ---------------------------------------------------------------------
# Shared problem matrix
# ---------------------------------------------------------------------


def _attention_problem_matrix():
    """Curated ``(label, UnifiedAttentionProblem)`` list for the per-arch
    attention dispatch/spec drift net.

    The matrix is *curated*, not a full cartesian product: it spans dtype
    (fp16/bf16/fp8), head_size {64,128,256}, block_size {16,32,64},
    num_queries_per_kv {1,4,8,16}, the four regimes (decode / short prefill /
    long prefill / long-context decode), num_seqs {1, >=2} and the
    sliding-window / softcap / alibi / qq_bias / sinks toggles -- arranged so
    that BOTH the gfx942 fp16-flash branch (fp16 long-prefill D128 & D64, no
    SW/softcap, num_seqs>=2) and the bf16 transposed "combo" branch
    (bf16 / HD=64 / BS=32 / num_queries_per_kv=8 / long-prefill / multi-batch)
    of ``_tiled_spec_from_problem`` are reached, plus the decode path that
    routes to the 3D split-KV builder.

    Every config keeps ``num_query_heads % num_kv_heads == 0`` and a
    ``total_q`` / ``max_seqlen_q`` pairing consistent with its regime. The
    consumers below assert no *signature drift* (no ``TypeError`` from a
    per-arch impl whose kwargs/fields fell out of sync) -- they deliberately do
    NOT assert per-shape accept/reject verdicts, which legitimately differ by
    arch (e.g. HD=256 is unsupported on the gfx942 2D path, the gfx942 flash
    branch only fires on gfx942).
    """
    cfgs = []

    def add(label, **kw):
        base = dict(
            total_q=0,
            num_seqs=1,
            num_query_heads=8,
            num_kv_heads=1,
            head_size=128,
            block_size=16,
            max_seqlen_q=1,
            max_seqlen_k=2048,
            dtype="fp16",
        )
        base.update(kw)
        if base["total_q"] == 0:
            base["total_q"] = base["num_seqs"] * base["max_seqlen_q"]
        cfgs.append((label, UnifiedAttentionProblem(**base)))

    # --- decode (max_seqlen_q=1) -> routes to the 3D split-KV builder ---
    # GQA fan-outs 1/4/8/16, all head sizes, all block sizes, fp16/bf16.
    for hd in (64, 128, 256):
        for bs in (16, 32, 64):
            add(
                f"decode_fp16_d{hd}_b{bs}",
                head_size=hd,
                block_size=bs,
                dtype="fp16",
                max_seqlen_q=1,
                num_seqs=2,
                num_query_heads=8,
                num_kv_heads=1,
                max_seqlen_k=4096,
            )
    add(
        "decode_bf16_d128_mha",
        head_size=128,
        dtype="bf16",
        max_seqlen_q=1,
        num_seqs=4,
        num_query_heads=8,
        num_kv_heads=8,  # MHA: num_queries_per_kv == 1
        max_seqlen_k=4096,
    )
    add(
        "decode_bf16_d64_gqa4",
        head_size=64,
        block_size=16,
        dtype="bf16",
        max_seqlen_q=1,
        num_seqs=3,
        num_query_heads=16,
        num_kv_heads=4,  # num_queries_per_kv == 4
        max_seqlen_k=4096,
    )
    add(
        "decode_fp16_d128_gqa16",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=16,
        num_kv_heads=1,  # num_queries_per_kv == 16
        max_seqlen_k=4096,
    )
    # long-context decode (large KV, still q==1) -> stresses 3D segment count.
    add(
        "decode_longctx_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=8192,
    )
    add(
        "decode_longctx_bf16_d64",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=8192,
    )
    # decode toggles: sliding window / softcap / sinks.
    add(
        "decode_sw_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=4096,
        sliding_window=128,
    )
    add(
        "decode_softcap_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=4096,
        softcap=30.0,
    )
    add(
        "decode_sinks_bf16_d128",
        head_size=128,
        dtype="bf16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=4096,
        use_sinks=True,
    )
    # decode fp8 K/V cache (use_fp8 + q_dtype set; routes to 3D).
    add(
        "decode_fp8_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=4096,
        use_fp8=True,
        q_dtype="fp8e4m3",
    )
    add(
        "decode_fp8_d64_b32",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=1,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=4096,
        use_fp8=True,
        q_dtype="fp8e4m3",
    )
    add(
        "decode_n1_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=1,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )

    # --- short prefill (max_seqlen_q ~128) ---
    for hd in (64, 128):
        add(
            f"short_prefill_fp16_d{hd}",
            head_size=hd,
            dtype="fp16",
            max_seqlen_q=128,
            num_seqs=2,
            num_query_heads=8,
            num_kv_heads=1,
            max_seqlen_k=1024,
        )
    add(
        "short_prefill_bf16_d128_gqa4",
        head_size=128,
        dtype="bf16",
        max_seqlen_q=128,
        num_seqs=2,
        num_query_heads=16,
        num_kv_heads=4,
        max_seqlen_k=1024,
    )
    add(
        "short_prefill_sw_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=200,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=1024,
        sliding_window=128,
    )
    add(
        "short_prefill_bf16_d64_b32_gqa8",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=128,
        num_seqs=2,
        num_query_heads=64,
        num_kv_heads=8,
        max_seqlen_k=1024,
    )
    add(
        "short_prefill_fp16_d256_b64",
        head_size=256,
        block_size=64,
        dtype="fp16",
        max_seqlen_q=128,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=1024,
    )
    add(
        "short_prefill_n1_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=128,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=1024,
    )

    # --- long prefill (max_seqlen_q ~2048) ---
    # gfx942 fp16 flash branch: D128 (any BS) and D64 (BS=64), no SW/softcap,
    # num_seqs>=2. (On gfx950 these are the plain wide-K path -- still must
    # build cleanly via the default branch.)
    add(
        "long_prefill_flash_fp16_d128",
        head_size=128,
        block_size=16,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_flash_fp16_d128_b32",
        head_size=128,
        block_size=32,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_flash_fp16_d64_b64",
        head_size=64,
        block_size=64,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    # gfx942 D64 fp16 flash with a paged block_size of 16/32 (e.g. a vLLM-style
    # 16-token KV cache). The flash regime needs T in {64,128}; before the
    # _select_2d_tile_size fix these yielded T=block_size and the spec validator
    # rejected the build on the selected-2D path. Pin both (red->green).
    add(
        "long_prefill_flash_fp16_d64_b16",
        head_size=64,
        block_size=16,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_flash_fp16_d64_b32",
        head_size=64,
        block_size=32,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    # bf16 transposed "combo" branch cohort: HD=64, BS=32, NQH=64/NKV=8
    # (num_queries_per_kv=8), long prefill, multi-batch. With/without sinks.
    add(
        "long_prefill_combo_bf16",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=64,
        num_kv_heads=8,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_combo_bf16_sinks",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=64,
        num_kv_heads=8,
        max_seqlen_k=2048,
        use_sinks=True,
    )
    # combo cohort by GQA-8 *ratio* but NOT the 64/8 absolute head count, e.g.
    # a tensor-parallel-sharded GQA-8 model (16/2). _enable_combo_2d fires on
    # the ratio; the gfx950 use_fast_paged_kv_desc validator wants absolute
    # 64/8, so this shape used to crash the gfx950 selected-2D path until the
    # spec builder gated the fast descriptor to 64/8.
    add(
        "long_prefill_combo_bf16_tp_sharded_16x2",
        head_size=64,
        block_size=32,
        dtype="bf16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=16,
        num_kv_heads=2,
        max_seqlen_k=2048,
    )
    # plain default long prefill (single-seq and multi-batch), fp16/bf16.
    add(
        "long_prefill_default_fp16_d128_n1",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_default_bf16_d128_n4",
        head_size=128,
        dtype="bf16",
        max_seqlen_q=2048,
        num_seqs=4,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    add(
        "long_prefill_default_fp16_d256",
        head_size=256,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
    )
    # long-prefill toggles: sliding window, softcap, alibi, qq_bias.
    add(
        "long_prefill_sw_bf16_d128",
        head_size=128,
        dtype="bf16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        sliding_window=128,
    )
    add(
        "long_prefill_softcap_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        softcap=30.0,
    )
    add(
        "long_prefill_alibi_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        use_alibi=True,
    )
    add(
        "long_prefill_qqbias_fp16_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        use_qq_bias=True,
    )
    # fp8 K/V long prefill (multi-batch) -- exercises the fp8 plumbing on the
    # prefill side as well as decode.
    add(
        "long_prefill_fp8_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        use_fp8=True,
        q_dtype="fp8e4m3",
    )
    add(
        "long_prefill_fp8_sw_d128",
        head_size=128,
        dtype="fp16",
        max_seqlen_q=2048,
        num_seqs=2,
        num_query_heads=8,
        num_kv_heads=1,
        max_seqlen_k=2048,
        use_fp8=True,
        q_dtype="fp8e4m3",
        sliding_window=128,
    )

    return cfgs


# ---------------------------------------------------------------------
# Attention helpers (extracted from TestHelpers)
# ---------------------------------------------------------------------


class TestAttentionHelpers(unittest.TestCase):
    def test_unified_attention_support_gate_is_explicit(self):
        p = UnifiedAttentionProblem(
            total_q=128,
            num_seqs=3,
            num_query_heads=8,
            num_kv_heads=2,
            head_size=128,
            block_size=64,
            max_seqlen_q=129,
            max_seqlen_k=2011,
            dtype="fp16",
        )
        ok, reason = supports_native_unified_attention(p, "gfx950")
        self.assertTrue(ok)
        self.assertIn("supported", reason)

    def test_gfx950_d128_ksingle_buffer_geometry_guard(self):
        """gfx950 d128 single-seq prefill: ``_enable_k_single_buffer`` must
        derive ``block_m <= tile_size`` from the geometry selectors, not proxy
        it as ``block_size >= 32``.

        The stale proxy assumed num_warps=2; ``_enable_softmax_mfma_interleave``
        later widened this cohort to num_warps=4 (block_m=128), so block_size=32
        (T=64) tripped the ``block_m <= tile_size`` validator with an uncaught
        ValueError at spec build (no sliding window needed). block_size=64
        survived only by coincidence (T=128 == block_m). Pin: bs32 builds with
        K-single OFF; bs64 keeps K-single ON (golden parity case 53) -- both
        dtypes, no SW.
        """
        import kernels.common.attention_unified as au

        def _p(block_size, dtype):
            return UnifiedAttentionProblem(
                total_q=2048,
                num_seqs=1,
                num_query_heads=32,
                num_kv_heads=8,
                head_size=128,
                block_size=block_size,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype=dtype,
                sliding_window=0,
            )

        with _patch_resolved_arch("gfx950"):
            for dtype in ("fp16", "bf16"):
                # bs32 was an uncaught ValueError at spec build; must now build.
                p32 = _p(32, dtype)
                self.assertEqual(p32.select_path(), "2d")
                self.assertFalse(au._enable_k_single_buffer(p32, "gfx950"))
                spec32 = au._tiled_spec_from_problem(p32, "gfx950")  # must NOT raise
                self.assertFalse(spec32.use_k_single_buffer)
                # bs64 still satisfies block_m <= tile_size -> K-single stays on.
                p64 = _p(64, dtype)
                self.assertTrue(au._enable_k_single_buffer(p64, "gfx950"))
                spec64 = au._tiled_spec_from_problem(p64, "gfx950")
                self.assertTrue(spec64.use_k_single_buffer)

    def test_unified_attention_scalar_kernels_compile(self):
        """The scalar fallbacks lower on every arch we ship, not just one.

        These kernels carry no MFMA and no arch-gated memory op, so the claim
        is that the scalar path is portable -- which a single-arch run cannot
        make. Both wired targets are sub-tested so a regression names its arch.
        """
        p = UnifiedAttentionProblem(
            total_q=3,
            num_seqs=1,
            num_query_heads=4,
            num_kv_heads=4,
            head_size=128,
            block_size=16,
            max_seqlen_q=3,
            max_seqlen_k=16,
            dtype="fp16",
        )
        kernels = [
            build_unified_attention_2d(UnifiedAttention2DSpec(p)),
            build_unified_attention_3d(UnifiedAttention3DSpec(p, num_segments=8)),
            build_unified_attention_reduce(
                UnifiedAttentionReduceSpec(p, num_segments=8)
            ),
        ]
        for k in kernels:
            for arch in ("gfx942", "gfx950"):
                with self.subTest(kernel=k.name, arch=arch):
                    ll = lower_kernel_to_llvm(k, arch=arch)
                    self.assertIn("define amdgpu_kernel void", ll)
                    self.assertIn("@llvm.exp2.f32", ll)

    def test_unified_attention_2d_tiled_kernel_compiles(self):
        """The production tiled kernel emits async DMA + MFMA + ds_bpermute."""
        from kernels import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )

        spec = UnifiedAttention2DTiledSpec(
            head_size=128,
            block_size=16,
            num_query_heads=16,
            num_kv_heads=2,
            dtype="fp16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
        )
        k = build_unified_attention_2d_tiled(spec)
        ll = lower_kernel_to_llvm(k, arch="gfx950")
        # Async DMA for K/V should be emitted.
        self.assertIn("@llvm.amdgcn.raw.ptr.buffer.load.lds", ll)
        # MFMA atoms for QK (16x16x32) and PV (16x16x16 since T=16 < 32).
        self.assertIn("@llvm.amdgcn.mfma.f32.16x16x32.f16", ll)
        self.assertIn("@llvm.amdgcn.mfma.f32.16x16x16f16", ll)
        # Reach comgr: valid IR is not enough -- assert it actually codegens and
        # fits the LDS cap (the step the IR-text asserts above never exercise).
        art = compile_kernel_or_skip(k, arch="gfx950")
        self.assertGreater(art.hsaco_bytes, 0)
        _assert_resources_fit(art, arch="gfx950", kernel_name=k.name)
        # Cross-lane softmax reduction. The 16-lane intra-row-group
        # butterfly lowers to ``ds_swizzle`` SWAP mode rather than
        # ``ds_bpermute`` for the row-group masks ≤ 16. (Larger butterfly
        # stages — e.g. cross-half xor 32 in the 32x32 path — still use
        # bpermute, but they're not present in this default decode spec.)
        self.assertIn("@llvm.amdgcn.ds.swizzle", ll)
        # NaN-guard select on neg_inf row max.
        self.assertIn("0xFFF0000000000000", ll)
        # `qq_bias_stride0` is the very last kernel param.
        self.assertIn("i32 %qq_bias_stride0", ll)

    def test_gfx942_bf16_swa_decode_no_fp8_loader_assert(self):
        """Regression: bf16 windowed-decode must not trip the fp8-loader assert.

        gfx942 2D built the fp8 chunk-count assert unconditionally. A bf16
        SWA/decode small-tile config (T=16, HD=64, THREADS=256) gives
        fp8_total_chunks=128; 128 % 256 != 0 raised AssertionError.         The fp8
        loader is never used for bf16, so the guard (``if KV_FP8:``, matching
        the 3D builder) is load-bearing.

        gfx942 has since stopped accepting the fp8 K/V cache altogether -- its
        PV path needs ``ds_read_tr_b8``, a gfx950-only transpose read -- so the
        chunk-count assert is now unreachable here and the guarantee worth
        pinning is the stronger one: the spec refuses fp8 K/V up front rather
        than emitting IR comgr cannot select.
        """
        from kernels.gfx942.attention_tiled_2d import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )

        # Precondition that makes this a regression test, not a smoke test:
        # the config must be one the old unconditional assert rejected, i.e.
        # (T*HD)//8 not divisible by THREADS=num_warps*64. T=16,HD=64,nw=4 ->
        # 128 chunks, 256 threads -> 128 % 256 != 0.
        T, HD, THREADS = 16, 64, 4 * 64
        self.assertNotEqual(((T * HD) // 8) % THREADS, 0)

        spec = UnifiedAttention2DTiledSpec(
            head_size=64,
            block_size=16,
            num_query_heads=64,
            num_kv_heads=8,  # gpt-oss 64/8 GQA
            dtype="bf16",
            use_sinks=True,
            sliding_window=128,
            has_softcap=False,
            num_warps=4,
            tile_size=16,
            block_m_per_warp=16,
        )
        k = build_unified_attention_2d_tiled(spec, arch="gfx942")
        ll = lower_kernel_to_llvm(k, arch="gfx942")
        self.assertIn("define amdgpu_kernel void", ll)
        # The bf16 kernel must emit no fp8 dequant path.
        self.assertNotIn("@llvm.amdgcn.cvt.f32.fp8", ll)

        # Asking gfx942 for fp8 K/V is refused at construction, naming the
        # gfx950-only instruction that makes it impossible. Pinned because the
        # failure it replaces -- emitting IR that comgr then cannot select --
        # surfaces far from its cause.
        import dataclasses

        with self.assertRaisesRegex(ValueError, "fp8 K/V cache"):
            dataclasses.replace(spec, kv_storage_dtype="fp8e4m3")

    def test_unified_attention_2d_tiled_half_local_pv_compiles(self):
        """The R4 half-local PV variant emits 32x32 MFMA with its suffixes."""
        from kernels import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )

        spec = UnifiedAttention2DTiledSpec(
            head_size=64,
            block_size=32,
            num_query_heads=64,
            num_kv_heads=8,
            dtype="bf16",
            use_sinks=True,
            sliding_window=0,
            has_softcap=False,
            num_seqs=284,
            num_warps=4,
            waves_per_eu=2,
            tile_size=64,
            block_m_per_warp=32,
            use_mfma_32x32=True,
            use_transposed_qk_32x32=True,
            use_transposed_scalar_state=True,
            use_transposed_mask_once=True,
            use_transposed_half_local_pv=True,
        )
        k = build_unified_attention_2d_tiled(spec)
        ll = lower_kernel_to_llvm(k, arch="gfx950")
        self.assertIn("@llvm.amdgcn.raw.ptr.buffer.load.lds", ll)
        self.assertIn("@llvm.amdgcn.mfma.f32.32x32x16.bf16", ll)
        self.assertIn("_s1_", k.name)
        self.assertIn("_mask1_", k.name)
        self.assertIn("_hlpv", k.name)
        self.assertNotIn('"amdgpu-agpr-alloc"', ll)

        agpr_spec = UnifiedAttention2DTiledSpec(
            head_size=64,
            block_size=32,
            num_query_heads=64,
            num_kv_heads=8,
            dtype="bf16",
            use_sinks=True,
            sliding_window=0,
            has_softcap=False,
            num_seqs=284,
            num_warps=4,
            waves_per_eu=2,
            tile_size=64,
            block_m_per_warp=32,
            use_mfma_32x32=True,
            use_transposed_qk_32x32=True,
            use_transposed_scalar_state=True,
            use_transposed_mask_once=True,
            use_transposed_half_local_pv=True,
            use_agpr_alloc_zero=True,
        )
        agpr_k = build_unified_attention_2d_tiled(agpr_spec)
        agpr_ll = lower_kernel_to_llvm(agpr_k, arch="gfx950")
        self.assertIn("_agpr0", agpr_k.name)
        self.assertIn('"amdgpu-agpr-alloc"="0,0"', agpr_ll)

    def test_unified_attention_2d_tiled_alibi_qq_bias(self):
        """ALiBi/QQ-bias variants emit sitofp + masked global load with clamp."""
        from kernels import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )

        # Both ALiBi and QQ-bias on.
        spec = UnifiedAttention2DTiledSpec(
            head_size=128,
            block_size=16,
            num_query_heads=16,
            num_kv_heads=2,
            dtype="fp16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
            use_alibi=True,
            use_qq_bias=True,
        )
        k = build_unified_attention_2d_tiled(spec)
        ll = lower_kernel_to_llvm(k, arch="gfx950")
        # ALiBi adds a position->f32 conversion (sitofp), since col_abs and
        # context_len are i32 and slope * (col-ctx) needs f32 arithmetic.
        self.assertIn("sitofp i32", ll)
        # Both biases must use the OOB-safe `masked_global_load` clamp: a
        # `select` feeding into the GEP that selects the index, before the
        # actual `global_load_dword`. The lowered IR contains a `select i1`
        # picking between the real index and a 0 constant, then a `load
        # float, ptr ...` for the bias element.
        self.assertIn("select i1", ll)
        # QQ-bias kernel name suffix.
        self.assertIn("_qqb", ll)
        # ALiBi kernel name suffix.
        self.assertIn("_alibi", ll)

    def test_unified_attention_2d_tiled_additive_bias(self):
        """Additive-bias variant emits the correct ABI params and kernel name token."""
        from kernels import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )

        spec = UnifiedAttention2DTiledSpec(
            head_size=64,
            block_size=32,
            num_query_heads=32,
            num_kv_heads=32,
            dtype="bf16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
            use_additive_bias=True,
        )
        k = build_unified_attention_2d_tiled(spec)
        ll = lower_kernel_to_llvm(k, arch="gfx950")
        # Additive-bias ABI: f32 pointer (opaque ptr in LLVM IR) + 3 stride scalars.
        self.assertIn("%additive_bias_ptr", ll)
        self.assertIn("i32 %additive_bias_batch_stride", ll)
        self.assertIn("i32 %additive_bias_head_stride", ll)
        self.assertIn("i32 %additive_bias_sq_stride", ll)
        # OOB-safe masked load: select guards the GEP index.
        self.assertIn("select i1", ll)
        # Kernel name carries the "addb" token.
        self.assertIn("addb", k.name)

    def test_unified_attention_additive_bias_abi_matches_signature(self):
        """gfx950 kernel param order must equal the launcher signature order.

        KernelLauncher packs kernargs positionally from the signature, so any
        drift silently feeds the wrong pointer/stride. Also pins that the
        non-bias ABI carries no additive-bias params.
        """
        from kernels import (
            UnifiedAttention2DTiledSpec,
            UnifiedAttention3DTiledSpec,
            build_unified_attention_2d_tiled,
            build_unified_attention_3d_tiled,
        )
        from kernels.common.attention_unified import (
            tiled_2d_signature,
            tiled_3d_signatures,
        )

        common = dict(
            head_size=64,
            block_size=32,
            num_query_heads=32,
            num_kv_heads=32,
            dtype="bf16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
        )
        for use_ab in (False, True):
            with self.subTest(kind="2d", use_additive_bias=use_ab):
                k = build_unified_attention_2d_tiled(
                    UnifiedAttention2DTiledSpec(**common, use_additive_bias=use_ab)
                )
                sig = tiled_2d_signature("gfx950", "bf16", include_additive_bias=use_ab)
                self.assertEqual([p.name for p in k.params], [a["name"] for a in sig])
                self.assertEqual(
                    use_ab, any("additive_bias" in p.name for p in k.params)
                )
            with self.subTest(kind="3d", use_additive_bias=use_ab):
                seg = build_unified_attention_3d_tiled(
                    UnifiedAttention3DTiledSpec(
                        **common, num_segments=4, use_additive_bias=use_ab
                    )
                )
                sig, _ = tiled_3d_signatures(
                    "gfx950", "bf16", include_additive_bias=use_ab
                )
                self.assertEqual([p.name for p in seg.params], [a["name"] for a in sig])

    def test_unified_attention_additive_bias_must_be_bool(self):
        """The flag appends ABI params, so a truthy non-bool must not enable it."""
        from rocke.tests.bool_flags import bool_flag_refusal

        from kernels import (
            UnifiedAttention2DTiledSpec,
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionProblem,
        )

        common = dict(
            head_size=64,
            block_size=32,
            num_query_heads=32,
            num_kv_heads=32,
            dtype="bf16",
        )
        spec_common = dict(common, use_sinks=False, sliding_window=0, has_softcap=False)
        makers = {
            UnifiedAttention2DTiledSpec: lambda v: UnifiedAttention2DTiledSpec(
                **spec_common, use_additive_bias=v
            ),
            UnifiedAttention3DTiledSpec: lambda v: UnifiedAttention3DTiledSpec(
                **spec_common, num_segments=4, use_additive_bias=v
            ),
            UnifiedAttentionProblem: lambda v: UnifiedAttentionProblem(
                **common,
                total_q=64,
                num_seqs=1,
                max_seqlen_q=64,
                max_seqlen_k=64,
                use_additive_bias=v,
            ),
        }
        for kind, make in makers.items():
            for bad in ("false", 1, None):
                with self.subTest(kind=kind.__name__, value=bad):
                    with self.assertRaises(ValueError) as refusal:
                        make(bad)
                    self.assertEqual(
                        str(refusal.exception),
                        bool_flag_refusal("use_additive_bias", bad, what=kind.__name__),
                    )

    def test_unified_attention_2d_additive_bias_rejects_unrouted_paths(self):
        """Bias is emitted only on the 16x16 and plain transposed 32x32 paths,
        the ones the selectors route a bias problem to. Hand-built specs for the
        other 32x32 variants must be rejected rather than build untested IR."""
        from dataclasses import replace

        from kernels import UnifiedAttentionProblem
        from kernels.common.attention_unified import _tiled_spec_from_problem

        problem = UnifiedAttentionProblem(
            total_q=812,
            num_seqs=2,
            num_query_heads=8,
            num_kv_heads=2,
            head_size=128,
            block_size=16,
            max_seqlen_q=512,
            max_seqlen_k=512,
            dtype="bf16",
            use_additive_bias=True,
        )
        spec = _tiled_spec_from_problem(problem, "gfx950")
        self.assertTrue(spec.use_mfma_32x32 and spec.use_transposed_qk_32x32)
        variants = {
            "mask_once": dict(
                use_transposed_scalar_state=True, use_transposed_mask_once=True
            ),
            "invariant_hoist": dict(
                use_transposed_scalar_state=True, use_transposed_invariant_hoist=True
            ),
            "non_transposed_32x32": dict(
                use_transposed_qk_32x32=False,
                use_transposed_half_local_pv=False,
                use_transposed_scalar_state=False,
            ),
        }
        for name, knobs in variants.items():
            with self.subTest(variant=name):
                with self.assertRaisesRegex(
                    ValueError, "gfx950 tiled 2D additive bias failed"
                ):
                    replace(spec, **knobs)
                # The same variant without bias is still a valid spec.
                replace(spec, use_additive_bias=False, **knobs)

    def test_unified_attention_3d_tiled_kernel_compiles(self):
        from kernels import (
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionReduceTiledSpec,
            build_unified_attention_3d_tiled,
            build_unified_attention_reduce_tiled,
        )

        seg = build_unified_attention_3d_tiled(
            UnifiedAttention3DTiledSpec(
                head_size=128,
                block_size=16,
                num_query_heads=16,
                num_kv_heads=2,
                dtype="fp16",
                use_sinks=False,
                sliding_window=0,
                has_softcap=False,
                num_segments=128,
                num_seqs=4,
            )
        )
        seg_ll = lower_kernel_to_llvm(seg, arch="gfx950")
        # Segment kernel must use the async DMA + transpose-read PV operand
        # path and emit MFMA atoms.
        self.assertIn("@llvm.amdgcn.raw.ptr.buffer.load.lds", seg_ll)
        self.assertIn("@llvm.amdgcn.mfma.f32.16x16x32.f16", seg_ll)
        self.assertIn("@llvm.amdgcn.mfma.f32.16x16x16f16", seg_ll)
        # Workspace writes for per-segment m / l / acc.
        self.assertIn("segm_output_ptr", seg_ll)
        self.assertIn("segm_max_ptr", seg_ll)
        self.assertIn("segm_expsum_ptr", seg_ll)
        # LDS: Q [16,128] + K [2,16,128] + one V slot [1,16,128], fp16. V(i)
        # is loaded and consumed within iteration i, so a second V slot would
        # never be live; P stays in registers.
        lds_bytes = 2 * (16 * 128 + 2 * 16 * 128 + 16 * 128)
        self.assertIn(f"addrspace(3) global [{lds_bytes} x i8]", seg_ll)
        # Softmax exponents are <= 0, so p and alpha use the native exp2
        # (one v_exp_f32), not the range-reduced llvm.exp2.f32.
        self.assertIn("@llvm.amdgcn.exp2.f32", seg_ll)
        self.assertNotIn("@llvm.exp2.f32", seg_ll)
        red = build_unified_attention_reduce_tiled(
            UnifiedAttentionReduceTiledSpec(
                head_size=128,
                num_query_heads=16,
                num_kv_heads=2,
                dtype="fp16",
                num_segments=128,
            )
        )
        red_ll = lower_kernel_to_llvm(red, arch="gfx950")
        # Reduce must compute exp2-weighted segment combine (native exp2: the
        # exponent is seg_max - overall_max <= 0) and use NaN-safe factor
        # (`-inf - overall_max -> 0`).
        self.assertIn("@llvm.amdgcn.exp2.f32", red_ll)
        self.assertNotIn("@llvm.exp2.f32", red_ll)
        self.assertIn("fcmp ogt", red_ll)
        # Reach comgr for both the segment and reduce kernels + LDS budget.
        seg_art = compile_kernel_or_skip(seg, arch="gfx950")
        self.assertGreater(seg_art.hsaco_bytes, 0)
        _assert_resources_fit(seg_art, arch="gfx950", kernel_name=seg.name)
        red_art = compile_kernel_or_skip(red, arch="gfx950")
        self.assertGreater(red_art.hsaco_bytes, 0)
        _assert_resources_fit(red_art, arch="gfx950", kernel_name=red.name)

    def test_unified_attention_3d_tiled_alibi_qq_bias(self):
        """ALiBi/QQ-bias on the 3D segment kernel emit the same primitives."""
        from kernels import (
            UnifiedAttention3DTiledSpec,
            build_unified_attention_3d_tiled,
        )

        seg = build_unified_attention_3d_tiled(
            UnifiedAttention3DTiledSpec(
                head_size=128,
                block_size=16,
                num_query_heads=16,
                num_kv_heads=2,
                dtype="fp16",
                use_sinks=False,
                sliding_window=0,
                has_softcap=False,
                num_segments=128,
                num_seqs=4,
                use_alibi=True,
                use_qq_bias=True,
            )
        )
        ll = lower_kernel_to_llvm(seg, arch="gfx950")
        self.assertIn("sitofp i32", ll)
        self.assertIn("select i1", ll)
        # `qq_bias_stride0` is the last kernel param.
        self.assertIn("i32 %qq_bias_stride0", ll)
        # Both ALiBi and QQ-bias kernel-name suffixes show up.
        self.assertIn("_alibi", ll)
        self.assertIn("_qqb", ll)

    def test_tiled_2d_shipped_geometries_compile_and_fit_budget(self):
        """comgr build + resource-budget net over the shipped 2D-tiled geometries.

        Regression net for codegen failures that IR-text lowering misses. Each
        shipped (arch, dtype, D) flash variant must actually codegen through comgr
        and fit its arch resource budget. Catches, in one pass:

        - hard codegen rejections (LDS over the arch cap -- the fp16 D128 prefill
          regression, 81920 B > gfx942's 64 KB cap; invalid ISA; malformed IR):
          the compile step itself raises.
        - LDS growth toward the cap: the explicit cap assert.
        - register over-subscription: comgr does NOT fail on this -- it spills to
          scratch and compiles anyway -- so ``_assert_resources_fit`` asserts no
          scratch spill.

        No torch, no GPU launch -- comgr targets each arch via its triple, so
        this runs on any comgr/LLVM host regardless of the box's own GPU.
        """
        _check_budget_cases(self, _tiled_2d_budget_cases())

    def test_gfx950_dense_prefill_compiles_and_fits_budget(self):
        """comgr build + resource-budget net for the gfx950 dense flash-attn
        prefill kernel (``build_attention_dense``, its own builder / ABI -- NOT
        routed through the unified 2D-tiled path the matrix above covers).

        Dense bakes shape and ``AttentionDenseSpec.lds_v_row_pad`` in at build
        time and is LDS-heavy, so it is a live over-budget risk on its own.
        Covers default, persistent, and LSE-enabled wide-load variants.
        gfx950-only, torch-free -- comgr targets gfx950 via its triple.
        """
        _check_budget_cases(self, _gfx950_dense_prefill_budget_cases())

    def test_gfx942_dispatched_dense_prefill_compiles_and_fits_budget(self):
        """comgr build + resource-budget net for the gfx942 dense prefill kernels
        the dispatcher ships (D64 / D128 x fp16 / bf16, with and without LSE).

        The specs come from the gfx942 dense dispatch factory, so the check
        follows the shipped ``waves_per_eu``, persistent-grid and LDS-pad choices
        rather than a hand-built geometry. Those choices pin occupancy through
        ``amdgpu-waves-per-eu``: a register-pressure regression there does not
        fail the compile, it spills to scratch, which ``_assert_resources_fit``
        refuses. Torch-free; comgr targets gfx942 via its triple.
        """
        _check_budget_cases(self, _gfx942_dispatched_dense_budget_cases())

    def test_gfx950_dense_paged_spec_admission(self):
        """Paged spec fields + validation: accept the fp16/bf16 D64/D128 causal
        single-seq cohort, reject illegal / not-yet-validated combos. Pure-Python
        (no GPU)."""
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            supports_attention_dense,
        )

        base = dict(
            batch=1,
            seqlen_q=8192,
            seqlen_kv=8192,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="fp16",
            sliding_window=4096,
            block_n=64,
        )
        # Accept: fp16 D128 SW single-seq, page size divides block_n.
        ok, why = supports_attention_dense(
            AttentionDenseSpec(paged=True, block_size=16, num_kv_blocks=512, **base)
        )
        self.assertTrue(ok, why)
        # kernel name carries the paged tag (distinct binary / cache key).
        self.assertIn(
            "pgd16",
            AttentionDenseSpec(
                paged=True, block_size=16, num_kv_blocks=512, **base
            ).kernel_name(),
        )
        # num_kv_blocks is IR-live (sets the paged buffer-rsrc bound) so it MUST be part
        # of the kernel identity -- else two cache sizes collide in the launcher cache and
        # the larger reads later blocks as 0. Assert distinctness.
        n512 = AttentionDenseSpec(
            paged=True, block_size=16, num_kv_blocks=512, **base
        ).kernel_name()
        n1024 = AttentionDenseSpec(
            paged=True, block_size=16, num_kv_blocks=1024, **base
        ).kernel_name()
        self.assertNotEqual(n512, n1024)
        self.assertIn("nb512", n512)
        self.assertIn("nb1024", n1024)
        # Accept: bf16 too -- the paged mechanism is dtype-generic (both 2-byte).
        ok_bf, why_bf = supports_attention_dense(
            AttentionDenseSpec(
                paged=True,
                block_size=16,
                num_kv_blocks=512,
                **{**base, "dtype": "bf16"},
            )
        )
        self.assertTrue(ok_bf, why_bf)
        # Rejections (each a ValueError from __post_init__).
        for kw in (
            dict(block_size=0, num_kv_blocks=512),  # page size 0
            dict(block_size=128, num_kv_blocks=512),  # not a divisor of block_n (pow2)
            dict(
                block_size=24, num_kv_blocks=512
            ),  # non-power-of-two (shift/mask gate)
            dict(block_size=4, num_kv_blocks=512),  # < ROWS_PER_WAVE (8)
            dict(block_size=16, num_kv_blocks=0),  # num_kv_blocks 0
            dict(block_size=16, num_kv_blocks=70000),  # cache > 2 GiB (i32 overflow)
            dict(block_size=16, num_kv_blocks=512, batch=2),  # multi-seq
            dict(block_size=16, num_kv_blocks=512, varlen=True),
            dict(block_size=16, num_kv_blocks=512, persistent=True),
            dict(
                block_size=16, num_kv_blocks=512, causal=False, sliding_window=0
            ),  # causal-only
            dict(
                block_size=16, num_kv_blocks=512, seqlen_q=8100, seqlen_kv=8100
            ),  # partial last KV tile
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                AttentionDenseSpec(paged=True, **{**base, **kw})
        # Accept: plain causal (no window) and D64.
        for kw in (dict(sliding_window=0), dict(head_size=64)):
            with self.subTest(kw=kw):
                ok, why = supports_attention_dense(
                    AttentionDenseSpec(
                        paged=True, block_size=16, num_kv_blocks=512, **{**base, **kw}
                    )
                )
                self.assertTrue(ok, why)
        # 0-cost when off: a non-paged spec is unaffected.
        s = AttentionDenseSpec(**base)
        self.assertFalse(s.paged)
        self.assertNotIn("pgd", s.kernel_name())

    def test_gfx950_signature_matches_the_built_kernels_params(self):
        """gfx950 ``attention_dense_signature`` matches the built kernel's params.

        The arms straddle the case where ``runtime_shape`` and
        ``_has_shape_params`` disagree (the shape is a param AND baked), which a
        launcher gating on the wrong predicate mis-binds on GPU only.
        """
        from rocke.core.ir import PtrType
        from rocke.helpers.spec import ptr_type_str
        from kernels.common._attention_dense_strides import DENSE_STRIDE_NAMES
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            _has_shape_params,
            attention_dense_runtime_args,
            attention_dense_signature,
            build_attention_dense,
        )

        # The i32 shape/head scalars; every other kernarg is a pointer, scale, the
        # paged block-table stride, or one of the 12 trailing Q/K/V/O strides: the
        # launcher reads the shape scalars and the strides off the spec, not the rest.
        shape_scalars = (
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        )

        def type_str(param):
            if isinstance(param.type, PtrType):
                return ptr_type_str(param.type.pointee.name, param.type.space)
            return param.type.name

        base = dict(
            batch=2,
            seqlen_q=2048,
            seqlen_kv=2048,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="fp16",
            block_n=64,
        )
        arms = {
            "runtime-shape": AttentionDenseSpec(**base),
            "sliding-window": AttentionDenseSpec(**base, sliding_window=512),
            "bottom-right": AttentionDenseSpec(
                **{**base, "seqlen_q": 1024}, causal_bottom_right=True
            ),
            "persistent": AttentionDenseSpec(
                **base, persistent=True, num_persistent=256
            ),
            "persistent-ragged": AttentionDenseSpec(
                **{**base, "seqlen_q": 2000, "seqlen_kv": 2000},
                persistent=True,
                ragged=True,
                num_persistent=256,
            ),
            "lse": AttentionDenseSpec(**base, emit_lse=True),
            "ragged": AttentionDenseSpec(
                **{**base, "seqlen_q": 2000, "seqlen_kv": 2000}, ragged=True
            ),
            "varlen": AttentionDenseSpec(**base, varlen=True),
            "paged": AttentionDenseSpec(
                **{**base, "batch": 1},
                paged=True,
                sliding_window=256,
                block_size=16,
                num_kv_blocks=128,
            ),
            "fp8-kv": AttentionDenseSpec(**base, kv_storage_dtype="fp8e4m3"),
        }
        for arm, spec in arms.items():
            with self.subTest(arm=arm):
                params = build_attention_dense(spec, arch="gfx950").params
                sig = attention_dense_signature(spec)
                self.assertEqual([a["name"] for a in sig], [p.name for p in params])
                self.assertEqual(
                    [a["type"] for a in sig], [type_str(p) for p in params]
                )
                self.assertEqual(
                    _has_shape_params(spec), "batch" in [p.name for p in params]
                )
                # The launchers bind exactly the signature's shape/head scalars,
                # (persistent) fast-division pairs and the 12 trailing strides, in
                # order, from attention_dense_runtime_args.
                self.assertEqual(
                    list(attention_dense_runtime_args(spec)),
                    [
                        a["name"]
                        for a in sig
                        if a["name"] in shape_scalars
                        or a["name"].endswith(("_magic", "_shift"))
                        or a["name"] in DENSE_STRIDE_NAMES
                    ],
                )
                # Every dense body ends with the 12 strides, after every other param.
                self.assertEqual(
                    [a["name"] for a in sig][-len(DENSE_STRIDE_NAMES) :],
                    list(DENSE_STRIDE_NAMES),
                )
                self.assertEqual(
                    bool(spec.fastdiv_divisors),
                    spec.persistent and spec.runtime_shape,
                )
                self.assertEqual(
                    "num_query_heads" in attention_dense_runtime_args(spec),
                    spec.runtime_shape,
                )
        # The predicates really diverge on the bottom-right arm (shape is a param
        # AND baked). A sliding window is runtime-shape, so that arm checks the
        # runtime-shape ABI (shape and head kernargs) under a window.
        self.assertEqual(
            [
                arms[a].runtime_shape
                for a in ("runtime-shape", "sliding-window", "bottom-right")
            ],
            [True, True, False],
        )
        self.assertTrue(_has_shape_params(arms["bottom-right"]))
        # The mirror above only catches signature/params DISAGREEING, so dropping
        # the fp8 scales from both sides would still pass it. Pin that the fp8 arm
        # carries them as f32 and that a non-fp8 arm does not.
        fp8_sig = attention_dense_signature(arms["fp8-kv"])
        self.assertEqual(
            [a["type"] for a in fp8_sig if a["name"] in ("k_scale", "v_scale")],
            ["f32", "f32"],
        )
        # The scales sit right after ``scale`` and the 12 strides stay the tail: the
        # fp8 K/V body takes the same ABI as every dense body and ignores the strides.
        self.assertEqual(
            [a["name"] for a in fp8_sig][4:7], ["scale", "k_scale", "v_scale"]
        )
        self.assertEqual(
            [a["name"] for a in fp8_sig][-len(DENSE_STRIDE_NAMES) :],
            list(DENSE_STRIDE_NAMES),
        )
        self.assertNotIn(
            "k_scale",
            [a["name"] for a in attention_dense_signature(arms["runtime-shape"])],
        )

    def test_dense_launchers_reject_tensors_whose_shape_disagrees_with_the_spec(self):
        """The spec's batch, sequence lengths and head counts set the kernel's
        strides, GQA divide and buffer extents (runtime kernargs on the
        runtime-shape grid), and nothing on the device checks them against the
        allocation, so both launchers must reject a tensor of another shape --
        before compiling (no torch, no GPU needed)."""
        from types import SimpleNamespace

        from kernels.common.attention_dense_spec import validate_dense_tensor_shapes
        from kernels.gfx942.attention_dense import (
            Gfx942AttentionDenseSpec,
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec,
            run_attention_dense_torch as run_gfx950,
        )

        def t(*shape):
            return SimpleNamespace(shape=shape)

        good = {
            "q": t(2, 512, 32, 128),
            "k": t(2, 768, 8, 128),
            "v": t(2, 768, 8, 128),
            "out": t(2, 512, 32, 128),
        }
        bad_shapes = (
            ("q", t(2, 512, 16, 128), r"num_query_heads=32"),
            ("out", t(2, 512, 32, 64), r"head_size=128"),
            ("k", t(2, 768, 4, 128), r"num_kv_heads=8"),
            ("v", t(2, 768, 8, 64), r"head_size=128"),
            ("q", t(1, 512, 32, 128), r"batch=2"),
            ("out", t(2, 256, 32, 128), r"seqlen_q=512"),
            ("k", t(2, 512, 8, 128), r"seqlen_kv=768"),
            ("v", t(2, 1024, 8, 128), r"seqlen_kv=768"),
            ("k", t(2 * 768, 8, 128), r"seqlen_kv=768"),
        )
        for spec_cls, run in (
            (Gfx942AttentionDenseSpec, run_gfx942),
            (Gfx950AttentionDenseSpec, run_gfx950),
        ):
            spec = spec_cls(
                batch=2,
                seqlen_q=512,
                seqlen_kv=768,
                num_query_heads=32,
                num_kv_heads=8,
                head_size=128,
                causal=False,
                dtype="bf16",
            )
            validate_dense_tensor_shapes(spec, **good)
            # A raw device address carries no shape to check.
            validate_dense_tensor_shapes(spec, **{**good, "k": 0x1000})
            for name, bad, expected in bad_shapes:
                with self.subTest(arch=spec_cls.__name__, tensor=name, shape=bad.shape):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"^attention_dense launch failed - {name}\.shape=.*{expected}",
                    ):
                        validate_dense_tensor_shapes(spec, **{**good, name: bad})
                    # Wired into the launcher, before any compile or device access.
                    with self.assertRaisesRegex(ValueError, rf"{name}\.shape="):
                        run(spec=spec, scale=0.125, **{**good, name: bad})

    def test_packed_varlen_launch_holds_tensors_to_one_token_count(self):
        """A packed launch's tensors are [tokens, heads, head_size]: q and out
        share one token count and k and v another, which the offsets are then
        checked against; each must be a described array (its strides are the
        runners' stride admission's)."""
        from rocke.tests.host_arrays import HostArray

        from kernels.common.attention_dense_spec import validate_dense_tensor_shapes
        from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

        spec = Gfx950AttentionDenseSpec(
            batch=2,
            seqlen_q=512,
            seqlen_kv=256,
            num_query_heads=4,
            num_kv_heads=1,
            head_size=128,
            causal=True,
            dtype="bf16",
            varlen=True,
        )

        def packed(tokens, heads, **kw):
            return HostArray((tokens, heads, 128), "bf16", **kw)

        good = {
            "q": packed(768, 4),
            "k": packed(384, 1),
            "v": packed(384, 1),
            "out": packed(768, 4),
        }
        validate_dense_tensor_shapes(spec, **good)
        for name, bad, expected in (
            (
                "out",
                packed(767, 4),
                r"out\.shape\[0\]=767, expected q's token count 768",
            ),
            ("v", packed(383, 1), r"v\.shape\[0\]=383, expected k's token count 384"),
            (
                "k",
                packed(384, 2),
                r"k\.shape=\(384, 2, 128\), expected \[tokens, num_kv_heads=1",
            ),
            ("k", HostArray((2, 192, 1, 128), "bf16"), r"k\.shape=\(2, 192, 1, 128\)"),
        ):
            with self.subTest(tensor=name, expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    validate_dense_tensor_shapes(spec, **{**good, name: bad})

    def test_every_dense_launcher_binds_the_runtime_kernargs(self):
        """A module that packs kernargs with ``attention_dense_signature`` must take
        the scalar values from ``attention_dense_runtime_args``. A hand-written list
        drifts when the signature grows (the runtime head counts were missed in the
        gfx950 builder CLI and live benchmark that way) and only fails on a GPU."""
        from pathlib import Path

        library = Path(__file__).resolve().parents[1]
        offenders = []
        for path in sorted(library.rglob("*.py")):
            if "tests" in path.relative_to(library).parts:
                continue
            text = path.read_text(encoding="utf-8")
            if (
                "KernelLauncher(" not in text
                or "attention_dense_signature(" not in text
            ):
                continue
            if "attention_dense_runtime_args" not in text:
                offenders.append(str(path.relative_to(library)))
        self.assertEqual(offenders, [])

    def test_persist_decodes_build_with_distinct_names_on_both_arches(self):
        """Every persist decode an arch supports builds and has its own name,
        so no two decodes can share a cached binary."""
        from kernels.gfx942 import attention_dense as k942
        from kernels.gfx950 import attention_dense as k950

        base = dict(
            batch=1,
            seqlen_q=2048,
            seqlen_kv=2048,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="fp16",
            block_n=64,
            persistent=True,
        )
        # gqa_pair* pin num_persistent to their own work split (NQB=8, Hkv=8, gqa=4).
        num_persistent = {"gqa_pair": 64, "gqa_pair_2phase": 128}
        for arch, K, Spec in (
            ("gfx942", k942, k942.Gfx942AttentionDenseSpec),
            ("gfx950", k950, k950.Gfx950AttentionDenseSpec),
        ):
            with self.subTest(arch=arch):
                names = {}
                for decode in sorted(
                    Spec(**base).supported_persist_decodes() - {"auto"}
                ):
                    spec = Spec(
                        **base,
                        persist_decode=decode,
                        num_persistent=num_persistent.get(decode, 256),
                    )
                    K.build_attention_dense(spec, arch=arch)
                    names[decode] = spec.kernel_name()
                self.assertIn("bt_hkv_minor", names)
                self.assertEqual(len(set(names.values())), len(names), names)

    def test_nonpersist_auto_decode_by_shape(self):
        """Non-persistent auto: Swizzled Head-first for large causal MHA,
        bt_hkv_minor for other causal attention, qb_minor otherwise."""
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec
        from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

        cases = [
            # (Hq, Hkv, S, B, causal, extra) -> expected
            ((64, 64, 8192, 4, True, {}), "hq_minor_swz"),  # 32 blocks, 8192 items
            ((128, 128, 4096, 4, True, {}), "hq_minor_swz"),  # 16 blocks
            ((64, 8, 8192, 4, True, {}), "bt_hkv_minor"),  # GQA
            ((128, 128, 2048, 8, True, {}), "bt_hkv_minor"),  # only 8 blocks
            ((32, 32, 8192, 4, True, {}), "bt_hkv_minor"),  # 4096 items
            ((64, 64, 8192, 4, True, {"chiplet_num_xcds": 128}), "bt_hkv_minor"),
            ((64, 64, 8192, 4, True, {"sliding_window": 512}), "qb_minor"),
            ((64, 64, 8192, 4, False, {}), "qb_minor"),
        ]
        for Spec in (Gfx942AttentionDenseSpec, Gfx950AttentionDenseSpec):
            for (hq, hkv, s, b, causal, extra), want in cases:
                with self.subTest(
                    spec=Spec.__name__, shape=(hq, hkv, s, b, causal), extra=extra
                ):
                    spec = Spec(
                        batch=b,
                        seqlen_q=s,
                        seqlen_kv=s,
                        num_query_heads=hq,
                        num_kv_heads=hkv,
                        head_size=128,
                        causal=causal,
                        dtype="fp16",
                        block_n=64,
                        **extra,
                    )
                    self.assertEqual(spec.resolved_nonpersist_decode, want)

    def test_nonpersist_decode_builds_names_and_rejects_on_both_arches(self):
        """Every nonpersist decode builds, fills the grid and gets its own name;
        the persistent grid ignores it, and an unknown value is rejected."""
        from kernels.common.attention_dense_decode import NONPERSIST_DECODES
        from kernels.gfx942 import attention_dense as k942
        from kernels.gfx950 import attention_dense as k950

        base = dict(
            batch=2,
            seqlen_q=2048,
            seqlen_kv=2048,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="fp16",
            block_n=64,
        )
        work = (2048 // 256) * 32 * 2
        for arch, K, Spec in (
            ("gfx942", k942, k942.Gfx942AttentionDenseSpec),
            ("gfx950", k950, k950.Gfx950AttentionDenseSpec),
        ):
            with self.subTest(arch=arch):
                names = {}
                for decode, impl in NONPERSIST_DECODES.items():
                    spec = Spec(**base, nonpersist_decode=decode)
                    K.build_attention_dense(spec, arch=arch)
                    gx, gy, gz = K.attention_dense_grid(spec)
                    self.assertEqual(gx * gy * gz, work, decode)
                    names[decode] = spec.kernel_name()
                    if impl.tag:
                        self.assertIn(impl.tag, names[decode])
                self.assertEqual(len(set(names.values())), len(names))
                auto = Spec(**base)
                self.assertEqual(
                    auto.kernel_name(), names[auto.resolved_nonpersist_decode]
                )
                with self.assertRaisesRegex(ValueError, "nonpersist_decode"):
                    Spec(**base, nonpersist_decode="nope")
                persistent = dict(base, persistent=True, num_persistent=256)
                self.assertEqual(
                    Spec(**persistent, nonpersist_decode="bt_hkv_minor").kernel_name(),
                    Spec(**persistent).kernel_name(),
                )

    def test_dense_paged_prefill_compiles_and_fits_budget(self):
        """comgr build + resource-budget net for the PAGED dense prefill
        (fp16/bf16 D128 sliding-window, single-seq). Mirrors the non-paged dense
        budget test; the block_tables indirection adds a load but must still fit."""
        _check_budget_cases(self, _dense_paged_prefill_budget_cases())

    def test_dense_paged_smaller_tiles_compile_and_fit_budget(self):
        """comgr build + resource-budget net for paged K/V on the smaller dense
        tiles, at each tile's page limit."""
        _check_budget_cases(self, _dense_paged_smaller_tile_budget_cases())

    def test_gfx950_dense_sinks_required_when_enabled(self):
        """spec.use_sinks=True requires sinks parameter (not None)."""
        from types import SimpleNamespace

        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            run_attention_dense_torch,
        )

        spec = AttentionDenseSpec(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=64,
            causal=True,
            dtype="bf16",
            use_sinks=True,
        )
        qshape = (spec.batch, spec.seqlen_q, spec.num_query_heads, spec.head_size)
        kvshape = (spec.batch, spec.seqlen_kv, spec.num_kv_heads, spec.head_size)
        q = SimpleNamespace(shape=qshape)
        k = SimpleNamespace(shape=kvshape)
        v = SimpleNamespace(shape=kvshape)
        out = SimpleNamespace(shape=qshape)

        with self.assertRaises(ValueError) as ctx:
            run_attention_dense_torch(
                spec=spec,
                q=q,
                k=k,
                v=v,
                out=out,
                scale=1.0,
                sinks=None,
            )
        self.assertEqual(
            str(ctx.exception), "spec.use_sinks=True requires sinks that are not None"
        )

    def test_gfx950_dense_sinks_rejected_when_disabled(self):
        """spec.use_sinks=False rejects sinks parameter if provided."""
        from types import SimpleNamespace

        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            run_attention_dense_torch,
        )

        spec = AttentionDenseSpec(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=64,
            causal=True,
            dtype="bf16",
            use_sinks=False,
        )
        qshape = (spec.batch, spec.seqlen_q, spec.num_query_heads, spec.head_size)
        kvshape = (spec.batch, spec.seqlen_kv, spec.num_kv_heads, spec.head_size)
        q = SimpleNamespace(shape=qshape)
        k = SimpleNamespace(shape=kvshape)
        v = SimpleNamespace(shape=kvshape)
        out = SimpleNamespace(shape=qshape)
        sinks = [0.0] * spec.num_query_heads

        with self.assertRaises(ValueError) as ctx:
            run_attention_dense_torch(
                spec=spec,
                q=q,
                k=k,
                v=v,
                out=out,
                scale=1.0,
                sinks=sinks,
            )
        self.assertEqual(
            str(ctx.exception), "sinks provided but spec.use_sinks is False"
        )

    def test_gfx950_dense_sinks_passes_validation(self):
        """spec.use_sinks=True with sinks provided passes validation and reaches compile."""
        from types import SimpleNamespace
        from unittest import mock

        from rocke.tests.host_arrays import HostArray

        import kernels.gfx950.attention_dense as ad
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            run_attention_dense_torch,
        )

        spec = AttentionDenseSpec(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=64,
            causal=True,
            dtype="bf16",
            use_sinks=True,
        )
        qshape = (spec.batch, spec.seqlen_q, spec.num_query_heads, spec.head_size)
        kvshape = (spec.batch, spec.seqlen_kv, spec.num_kv_heads, spec.head_size)
        # Host-only stand-ins: the sinks check reads q's dtype and the sinks
        # array's description, and out is held apart from the sinks; k and v are
        # read for their shape only.
        q = HostArray(qshape, "bf16")
        k = SimpleNamespace(shape=kvshape)
        v = SimpleNamespace(shape=kvshape)
        out = HostArray(qshape, "bf16")
        sinks = HostArray((spec.num_query_heads,), "bf16")
        sentinel = RuntimeError("reached-compile")

        ad._DENSE_LAUNCHER_CACHE.clear()
        with mock.patch("rocke.helpers.compile.compile_kernel", side_effect=sentinel):
            with self.assertRaises(RuntimeError) as ok:
                run_attention_dense_torch(
                    spec=spec,
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    scale=1.0,
                    sinks=sinks,
                )
            self.assertIs(ok.exception, sentinel)

    def test_gfx950_dense_sinks_rejected_with_paged(self):
        """AttentionDenseSpec.__post_init__ rejects use_sinks with paged."""
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        base = dict(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="bf16",
            use_sinks=True,
        )

        # Valid: sinks without paged
        spec = AttentionDenseSpec(**base)
        self.assertTrue(spec.use_sinks)

        # Reject: use_sinks + paged
        with self.assertRaises(ValueError) as ctx:
            AttentionDenseSpec(
                paged=True, block_size=16, num_kv_blocks=512, sliding_window=128, **base
            )
        self.assertEqual(
            str(ctx.exception), "use_sinks is not yet supported with paged KV"
        )

    def test_gfx950_dense_sinks_rejected_with_varlen(self):
        """AttentionDenseSpec.__post_init__ rejects use_sinks with varlen."""
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        base = dict(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="bf16",
            use_sinks=True,
        )

        # Valid: sinks without varlen
        spec = AttentionDenseSpec(**base)
        self.assertTrue(spec.use_sinks)

        # Reject: use_sinks + varlen
        with self.assertRaises(ValueError) as ctx:
            AttentionDenseSpec(varlen=True, **base)
        self.assertEqual(
            str(ctx.exception), "use_sinks is not yet supported with varlen"
        )

    def test_attention_3d_workspace_size_matches_shapes(self):
        p = UnifiedAttentionProblem(
            total_q=3,
            num_seqs=2,
            num_query_heads=16,
            num_kv_heads=2,
            head_size=128,
            block_size=16,
            max_seqlen_q=2,
            max_seqlen_k=4096,
            dtype="fp16",
        )
        # AITER's 3D selector chooses 128 segments for this shape.
        # segm_output: 3 * 16 * 128 * 128 f32
        # segm_max/expsum: 2 * (3 * 16 * 128) f32
        expected = (3 * 16 * 128 * 128 + 2 * 3 * 16 * 128) * 4
        self.assertEqual(attention_3d_workspace_nbytes(p, arch="gfx950"), expected)

    def test_tiled_2d_support_gate_rejects_unsupported(self):
        from kernels import supports_tiled_2d

        base = dict(
            head_size=128,
            block_size=16,
            dtype="fp16",
            num_queries_per_kv=8,
            use_alibi=False,
            use_qq_bias=False,
            use_fp8=False,
            q_dtype=None,
        )
        ok_fp16, _ = supports_tiled_2d(**base)
        self.assertTrue(ok_fp16)
        # head_size in {64, 128, 256}, block_size in {16, 32, 64}, dtype=bf16,
        # alibi and qq_bias all supported. The additive bias is the spec's rule
        # (it depends on the score path), so the gate does not take it.
        for accept in [
            dict(head_size=256),
            dict(head_size=64),
            dict(block_size=32),
            dict(block_size=64),
            dict(dtype="bf16"),
            dict(use_alibi=True),
            dict(use_qq_bias=True),
        ]:
            kwargs = dict(base)
            kwargs.update(accept)
            ok, reason = supports_tiled_2d(**kwargs)
            self.assertTrue(ok, msg=f"expected accept for {accept}, got: {reason}")
        # FP8, unsupported head_size, and unsupported block_size still gated,
        # each by its own check: the reason names the rejected field.
        for override, reason_pattern in [
            (dict(head_size=72), r"only supports head_size in .*\(got 72\)"),
            (dict(block_size=24), r"only supports block_size in .*\(got 24\)"),
            (dict(use_fp8=True), r"use_fp8=True requires kv_storage_dtype"),
        ]:
            kwargs = dict(base)
            kwargs.update(override)
            ok, reason = supports_tiled_2d(**kwargs)
            self.assertFalse(ok, msg=f"expected reject for {override}, got: {reason}")
            self.assertRegex(reason, reason_pattern)

    def test_tiled_2d_dispatch_gate_accepts_block_m_per_warp_per_arch(self):
        """Regression: the shared dispatch entry
        ``supports_native_unified_attention_tiled`` forwards
        ``block_m_per_warp`` to the per-arch ``supports_tiled_2d`` gate. Every
        routed arch's gate must accept that kwarg. gfx950 previously raised
        ``TypeError`` here (its gate signature lacked the parameter), which
        broke the gfx950 SDPA dispatch path for ``backend in {tiled, auto}``.
        """
        from kernels import supports_native_unified_attention_tiled

        p = UnifiedAttentionProblem(
            total_q=128,
            num_seqs=3,
            num_query_heads=8,
            num_kv_heads=2,
            head_size=128,
            block_size=16,
            max_seqlen_q=129,
            max_seqlen_k=2011,
            dtype="fp16",
        )
        # Pin the routed arch so the test is deterministic on any host (the
        # default fallback is gfx950, which is exactly the broken path).
        for arch in ("gfx950", "gfx942"):
            with _patch_resolved_arch(arch):
                # Must not raise (the regression was a TypeError on the kwarg).
                ok, reason = supports_native_unified_attention_tiled(p, arch)
                self.assertIsInstance(ok, bool)
                self.assertIsInstance(reason, str)
                self.assertTrue(
                    ok, msg=f"{arch}: D128 fp16 GQA should be supported, got: {reason}"
                )

    def test_attention_dispatch_matrix_no_signature_drift_per_arch(self):
        """Broad per-arch drift net over the curated attention problem matrix.

        For every ``(arch, config)`` pair this drives the production dispatch
        surface exactly as the runtime selector would -- ``select_path``, the
        three ``supports_native_*`` gates, and (when a gate accepts) the matching
        arch spec builder -- and asserts there is no *signature drift*: each gate
        returns a ``(bool, str)`` tuple and each spec builder returns an instance
        of the arch's own spec class. This is the single test that would have
        caught BOTH regressions that motivated this matrix: the gfx950
        ``supports_tiled_2d`` missing-kwarg ``TypeError`` and the gfx950
        ``UnifiedAttention3DTiledSpec`` missing-field ``TypeError``.

        Deliberately NOT asserted: per-shape accept/reject verdicts (those
        legitimately differ by arch, e.g. HD=256 is unsupported on the gfx942 2D
        path).

        On the **selected** path (``select_path()``), gate-True must imply the
        matching spec builder constructs WITHOUT raising at all -- that is the
        production call path, so a ``ValueError`` there is a real crash (this is
        how the gfx942 combo-on-bf16 bug was caught: the arch-agnostic flag
        choosers handed the gfx942 2D spec gfx950-only knobs; now arch-gated to
        gfx950). On the **non-selected** builder we still exercise the call but
        tolerate a ``ValueError`` (arch-legitimate rejection of a path the
        runtime would not pick) while still failing on a ``TypeError`` (the
        signature-drift class).
        """
        import kernels.common.attention_unified as au
        from kernels import (
            supports_native_unified_attention,
            supports_native_unified_attention_tiled,
            supports_native_unified_attention_3d_tiled,
        )

        matrix = _attention_problem_matrix()
        self.assertTrue(matrix, "attention problem matrix is empty")
        for arch in ("gfx942", "gfx950"):
            spec_2d_cls = au._tiled_2d_impl(arch)[0]
            spec_3d_cls = au._tiled_3d_impl(arch)[0]
            for label, p in matrix:
                with self.subTest(arch=arch, cfg=label):
                    with _patch_resolved_arch(arch):
                        path = p.select_path()
                        self.assertIn(path, ("2d", "3d"))
                        for gate in (
                            supports_native_unified_attention,
                            supports_native_unified_attention_tiled,
                            supports_native_unified_attention_3d_tiled,
                        ):
                            ok, reason = gate(p, arch)
                            self.assertIsInstance(ok, bool)
                            self.assertIsInstance(reason, str)
                        ok_2d, _ = supports_native_unified_attention_tiled(p, arch)
                        ok_3d, _ = supports_native_unified_attention_3d_tiled(p, arch)
                        # Selected production path: gate-True => builder must
                        # construct the arch spec with NO exception.
                        if path == "2d" and ok_2d:
                            spec = au._tiled_spec_from_problem(p, arch)
                            self.assertIsInstance(spec, spec_2d_cls)
                        if path == "3d" and ok_3d:
                            spec3 = au._tiled_3d_spec_from_problem(p, arch)
                            self.assertIsInstance(spec3, spec_3d_cls)
                        # Non-selected builder: exercise for cross-path drift.
                        # Tolerate an arch-legitimate ValueError; a TypeError is
                        # the missing-kwarg/field signature drift we guard.
                        if path != "2d" and ok_2d:
                            try:
                                spec = au._tiled_spec_from_problem(p, arch)
                            except ValueError:
                                pass
                            else:
                                self.assertIsInstance(spec, spec_2d_cls)
                        if path != "3d" and ok_3d:
                            try:
                                spec3 = au._tiled_3d_spec_from_problem(p, arch)
                            except ValueError:
                                pass
                            else:
                                self.assertIsInstance(spec3, spec_3d_cls)

    def test_gfx942_l4_num_warps_matches_flash_selector(self):
        """The gfx942 D128 fp16 flash/L4 branch in ``_select_2d_num_warps`` must
        agree with ``_select_gfx942_flash_num_warps`` (what the flash kernel is
        actually built and launched with). The branch is not on the live grid
        path today (every flash site reads the flash selector directly), but
        ``num_warps`` is not part of the JitCache key, so a silent disagreement
        here is a latent wrong-CTA-count trap for any future caller. Pin them
        equal.
        """
        import kernels.common.attention_unified as au

        p = UnifiedAttentionProblem(
            total_q=4096,
            num_seqs=2,
            num_query_heads=8,
            num_kv_heads=1,
            head_size=128,
            block_size=16,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            dtype="fp16",
        )
        with _patch_resolved_arch("gfx942"):
            self.assertTrue(
                au._enable_gfx942_l4(p, "gfx942"),
                "shape must be in the gfx942 L4 flash region",
            )
            self.assertEqual(
                au._select_2d_num_warps(p, "gfx942"),
                au._select_gfx942_flash_num_warps(p, "gfx942"),
            )

    def test_gfx942_d64_decode_num_warps(self):
        """gfx942 D64 decode picks num_warps=1.

        Decode (max_seqlen_q == 1) is memory-bound and wins at nw=1 (BLOCK_M=32,
        4x the CTAs of nw=4). fp8 decode is excluded from the nw=1 lever
        (dequant-bound, wants more warps), so it stays at nw=4. bf16 full-causal
        sink prefill is intercepted earlier by its own cohort (see
        test_gfx942_sink_prefill_cohort). This branch is the production
        geometry change; pin it so a refactor can't silently revert it. The
        Python selectors are authoritative for production geometry; the C++
        selectors in attention_unified_selectors.cpp are a hand-maintained mirror
        kept in sync for parity (not exercised by production dispatch).
        """
        import kernels.common.attention_unified as au

        def _p(max_seqlen_q, use_fp8=False):
            return UnifiedAttentionProblem(
                total_q=max_seqlen_q,
                num_seqs=1,
                num_query_heads=64,
                num_kv_heads=8,
                head_size=64,
                block_size=16,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=2048,
                dtype="bf16",
                use_sinks=True,
                use_fp8=use_fp8,
            )

        with _patch_resolved_arch("gfx942"):
            self.assertEqual(au._select_2d_num_warps(_p(1), "gfx942"), 1)  # decode
            # prefill: intercepted by the sink-prefill cohort, two warps for a
            # small problem and the four-warp ring above
            self.assertEqual(au._select_2d_num_warps(_p(512), "gfx942"), 2)
            self.assertEqual(au._select_2d_num_warps(_p(2048), "gfx942"), 4)
            self.assertEqual(
                au._select_2d_num_warps(_p(1, use_fp8=True), "gfx942"), 4
            )  # fp8 decode excluded

    def test_gfx942_sink_prefill_cohort(self):
        """gfx942 sink prefill takes transposed-x8 with the scalar softmax state:
        the two-warp body for small problems, the four-warp depth-2 sliced-K ring
        above. Near misses keep the generic narrow path."""
        import kernels.common.attention_unified as au

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=1,
                num_query_heads=64,
                num_kv_heads=8,
                head_size=64,
                block_size=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="bf16",
                use_sinks=True,
                sliding_window=0,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        def _geom(spec):
            return (
                spec.num_warps,
                spec.block_m_per_warp,
                spec.tile_size,
                spec.waves_per_eu,
                spec.use_k_sliced_ring,
                spec.use_transposed_mask_limit,
            )

        with _patch_resolved_arch("gfx942"):
            for label, p, geom in (
                # 2048 x 64 x 64 query elements: past the ring threshold.
                ("d64_ring", _make_problem(), (4, 32, 64, 4, True, False)),
                (
                    "d64_two_warp",
                    _make_problem(total_q=512, max_seqlen_q=512, max_seqlen_k=512),
                    (2, 32, 64, 2, False, True),
                ),
                (
                    "d64_window_two_warp",
                    _make_problem(
                        total_q=512,
                        max_seqlen_q=512,
                        max_seqlen_k=512,
                        sliding_window=128,
                    ),
                    (2, 32, 64, 2, False, False),
                ),
                (
                    "d128_ring",
                    _make_problem(
                        head_size=128,
                        num_query_heads=128,
                        block_size=64,
                        total_q=512,
                        max_seqlen_q=512,
                        max_seqlen_k=512,
                    ),
                    (4, 32, 64, 4, True, True),
                ),
                (
                    "d128_window_ring",
                    _make_problem(
                        head_size=128,
                        num_query_heads=128,
                        block_size=64,
                        dtype="fp16",
                        sliding_window=128,
                    ),
                    (4, 32, 64, 4, True, False),
                ),
                (
                    "d128_two_warp",
                    _make_problem(
                        head_size=128,
                        num_query_heads=128,
                        block_size=64,
                        total_q=128,
                        max_seqlen_q=128,
                        max_seqlen_k=128,
                    ),
                    (2, 32, 64, 2, False, True),
                ),
                (
                    "batch4",
                    _make_problem(
                        num_seqs=4,
                        total_q=2048,
                        max_seqlen_q=512,
                        max_seqlen_k=512,
                        block_size=64,
                    ),
                    (4, 32, 64, 4, True, False),
                ),
            ):
                with self.subTest(cohort=label):
                    self.assertTrue(au._gfx942_sink_prefill(p, "gfx942"))
                    spec = au._tiled_spec_from_problem(p, "gfx942")
                    self.assertEqual(_geom(spec), geom)
                    self.assertTrue(spec.use_mfma_32x32x8)
                    self.assertTrue(spec.use_transposed_qk_32x32)
                    # The only layout that seeds the sink on the right rows.
                    self.assertTrue(spec.use_transposed_scalar_state)
                    self.assertFalse(spec.use_register_pv)
                    self.assertEqual(
                        spec.use_conflict_free_v_store, spec.use_k_sliced_ring
                    )
                    # The support gate sizes LDS for this body, not the plain one.
                    ok, why = au.supports_native_unified_attention(p, "gfx942")
                    self.assertTrue(ok, why)

            self.assertFalse(
                au._gfx942_sink_prefill(_make_problem(use_sinks=False), "gfx942")
            )
            for label, p in (
                ("head_size_256", _make_problem(head_size=256)),
                ("alibi", _make_problem(use_alibi=True)),
                ("softcap", _make_problem(softcap=50.0)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx942_sink_prefill(p, "gfx942"))
                    self.assertFalse(
                        au._tiled_spec_from_problem(
                            p, "gfx942"
                        ).use_transposed_scalar_state
                    )

            # Decode (q==1) routes to the 3D path; the gate excludes it too.
            self.assertFalse(
                au._gfx942_sink_prefill(_make_problem(max_seqlen_q=1), "gfx942")
            )
        with _patch_resolved_arch("gfx950"):
            self.assertFalse(au._gfx942_sink_prefill(_make_problem(), "gfx950"))

    def test_gfx950_sink_prefill_wpe3_cohort(self):
        """The gfx950 full-causal bf16 sink prefill wpe=3 gate fires only on its
        cohort (SWA, non-sink, decode, and other shapes miss it). Sink prefill
        now rides the single-batch combo, which is checked first and keeps
        waves_per_eu=2.
        """
        import kernels.common.attention_unified as au

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=1,
                num_query_heads=64,
                num_kv_heads=8,
                head_size=64,
                block_size=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="bf16",
                use_sinks=True,
                sliding_window=0,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        with _patch_resolved_arch("gfx950"):
            cohort = _make_problem()
            self.assertTrue(au._enable_gfx950_sink_prefill_wpe3(cohort, "gfx950"))
            self.assertTrue(au._enable_single_batch_combo(cohort, "gfx950"))
            self.assertEqual(au._select_2d_waves_per_eu(cohort, "gfx950"), 2)

            # Near-miss shapes must NOT hit the wpe=3 cohort.
            for label, p in (
                ("swa", _make_problem(sliding_window=128)),
                ("no_sinks", _make_problem(use_sinks=False)),
                ("bs32", _make_problem(block_size=32)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._enable_gfx950_sink_prefill_wpe3(p, "gfx950"))
            # Decode (q==1) routes to 3D; gate must still exclude it.
            self.assertFalse(
                au._enable_gfx950_sink_prefill_wpe3(
                    _make_problem(max_seqlen_q=1), "gfx950"
                )
            )
            # gfx942 must not hit the gfx950 gate.
            with _patch_resolved_arch("gfx942"):
                self.assertFalse(
                    au._enable_gfx950_sink_prefill_wpe3(_make_problem(), "gfx942")
                )

    def test_gfx950_multibatch_sink_prefill_cohort(self):
        """Multi-batch sink prefill without a window takes the transposed 32x32
        path at four warps on the 64-key tile, with the invariant hoist and the
        mode-2 interleave. Near misses keep their previous picks."""
        import kernels.common.attention_unified as au
        from builders.common.attention_spec_builder import _tiled_spec_from_problem

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=4,
                num_query_heads=128,
                num_kv_heads=8,
                head_size=128,
                block_size=64,
                max_seqlen_q=512,
                max_seqlen_k=512,
                dtype="bf16",
                use_sinks=True,
                sliding_window=0,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        with _patch_resolved_arch("gfx950"):
            for label, p in (
                ("d128_bf16", _make_problem()),
                ("d64_fp16", _make_problem(head_size=64, dtype="fp16", num_seqs=2)),
            ):
                with self.subTest(cohort=label):
                    self.assertTrue(au._gfx950_multibatch_sink_prefill(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertEqual(
                        (spec.num_warps, spec.tile_size, spec.block_m_per_warp),
                        (4, 64, 32),
                    )
                    self.assertTrue(spec.use_transposed_qk_32x32)
                    self.assertTrue(spec.use_transposed_scalar_state)
                    self.assertTrue(spec.use_transposed_invariant_hoist)
                    self.assertTrue(spec.use_softmax_mfma_interleave)
                    self.assertEqual(
                        (spec.softmax_interleave_mode, spec.softmax_interleave_groups),
                        (2, 4),
                    )

            for label, p in (
                ("window", _make_problem(sliding_window=128)),
                ("no_sinks", _make_problem(use_sinks=False)),
                ("single_batch", _make_problem(num_seqs=1)),
                ("short_q", _make_problem(max_seqlen_q=256)),
                ("softcap", _make_problem(softcap=50.0)),
                ("alibi", _make_problem(use_alibi=True)),
                ("block_size_16", _make_problem(block_size=16)),
                ("block_size_32", _make_problem(block_size=32)),
                ("fp8", _make_problem(use_fp8=True)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx950_multibatch_sink_prefill(p, "gfx950"))
            # Multi-batch sinks outside the cohort keep the previous pick: off the
            # transposed path, built spec included.
            for label, p in (
                ("alibi", _make_problem(use_alibi=True)),
                ("block_size_16", _make_problem(block_size=16)),
                ("block_size_32", _make_problem(block_size=32)),
            ):
                with self.subTest(previous_pick=label):
                    self.assertFalse(au._enable_transposed_qk_32x32(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertFalse(spec.use_transposed_qk_32x32)
                    self.assertFalse(spec.use_softmax_mfma_interleave)
            # A window still keeps sinks off the transposed path.
            self.assertFalse(
                au._enable_transposed_qk_32x32(
                    _make_problem(sliding_window=128), "gfx950"
                )
            )
        with _patch_resolved_arch("gfx942"):
            self.assertFalse(
                au._gfx950_multibatch_sink_prefill(_make_problem(), "gfx942")
            )

    def test_gfx950_d128_window_prefill_cohort(self):
        """Single-batch head_size-128 sliding-window prefill on gfx950 takes K
        single-buffer, Q straight to registers and the 16-half K LDS pad. Near
        misses keep their previous picks."""
        import kernels.common.attention_unified as au
        from kernels.common.attention_unified import (
            UnifiedAttentionProblem,
            _tiled_spec_from_problem,
        )

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=1,
                num_query_heads=32,
                num_kv_heads=8,
                head_size=128,
                block_size=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="bf16",
                sliding_window=256,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        pins = ("use_k_single_buffer", "use_q_direct_reg", "use_kq_lds_pad")
        with _patch_resolved_arch("gfx950"):
            for label, p in (
                ("bf16_w256", _make_problem()),
                (
                    "fp16_w4096_sinks",
                    _make_problem(dtype="fp16", sliding_window=4096, use_sinks=True),
                ),
                ("bs16_w128", _make_problem(block_size=16, sliding_window=128)),
            ):
                with self.subTest(cohort=label):
                    self.assertTrue(au._gfx950_d128_window_prefill(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertTrue(all(getattr(spec, f) for f in pins))
                    self.assertEqual(spec.kq_lds_pad_halves, 16)
            for label, p in (
                ("no_window", _make_problem(sliding_window=0)),
                ("head_size_64", _make_problem(head_size=64)),
                ("multi_batch", _make_problem(num_seqs=2, total_q=4096)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx950_d128_window_prefill(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertFalse(
                        spec.use_k_single_buffer
                        and spec.use_q_direct_reg
                        and spec.use_kq_lds_pad
                    )

    def test_gfx950_d64_window_prefill_cohort(self):
        """Single-batch head_size-64 sliding-window prefill at GQA >= 4 takes the
        64-key tile at waves_per_eu=4. Near misses keep their previous picks."""
        import kernels.common.attention_unified as au
        from builders.common.attention_spec_builder import _tiled_spec_from_problem

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=1,
                num_query_heads=64,
                num_kv_heads=8,
                head_size=64,
                block_size=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="bf16",
                use_sinks=True,
                sliding_window=128,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        with _patch_resolved_arch("gfx950"):
            for label, p in (
                ("sinks", _make_problem()),
                ("no_sinks_fp16", _make_problem(use_sinks=False, dtype="fp16")),
                ("block_size_16", _make_problem(block_size=16)),
                ("gqa4_w1024", _make_problem(num_query_heads=32, sliding_window=1024)),
            ):
                with self.subTest(cohort=label):
                    self.assertTrue(au._gfx950_d64_window_prefill(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertEqual((spec.tile_size, spec.waves_per_eu), (64, 4))

            for label, p in (
                ("no_window", _make_problem(sliding_window=0)),
                ("mha", _make_problem(num_query_heads=8)),
                ("block_size_32", _make_problem(block_size=32)),
                ("head_size_128", _make_problem(head_size=128)),
                ("multi_batch", _make_problem(num_seqs=2, total_q=4096)),
                ("qq_bias", _make_problem(use_qq_bias=True)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx950_d64_window_prefill(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertNotEqual((spec.tile_size, spec.waves_per_eu), (64, 4))
        with _patch_resolved_arch("gfx942"):
            self.assertFalse(au._gfx950_d64_window_prefill(_make_problem(), "gfx942"))

    def test_gfx950_d64_small_work_cohorts(self):
        """Single-batch D64 GQA 4-16 prefill with query rows x query heads at or
        below 2^15: a window leaves the combo for two narrow warps on the 64-key
        tile at waves_per_eu 4; sinks without a window keep the combo at one
        warp, waves_per_eu 4, no V double-buffer. Larger work and near misses
        keep their previous picks."""
        import kernels.common.attention_unified as au
        from builders.common.attention_spec_builder import _tiled_spec_from_problem

        def _make_problem(**overrides):
            base = dict(
                total_q=512,
                num_seqs=1,
                num_query_heads=64,
                num_kv_heads=8,
                head_size=64,
                block_size=64,
                max_seqlen_q=512,
                max_seqlen_k=512,
                dtype="bf16",
                sliding_window=128,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        def _narrow(spec):
            return (
                spec.num_warps,
                spec.block_m_per_warp,
                spec.tile_size,
                spec.waves_per_eu,
                spec.use_mfma_32x32,
                spec.use_transposed_qk_32x32,
            )

        narrow = (2, 16, 64, 4, False, False)
        with _patch_resolved_arch("gfx950"):
            for label, p in (
                ("w128_sinks", _make_problem(use_sinks=True)),
                ("w256_fp16", _make_problem(sliding_window=256, dtype="fp16")),
                (
                    "gqa4_s1024_bs16",
                    _make_problem(
                        num_query_heads=32,
                        total_q=1024,
                        max_seqlen_q=1024,
                        max_seqlen_k=1024,
                        block_size=16,
                    ),
                ),
                ("gqa16", _make_problem(num_query_heads=32, num_kv_heads=2)),
            ):
                with self.subTest(window=label):
                    self.assertTrue(au._gfx950_d64_window_narrow(p, "gfx950"))
                    self.assertFalse(au._enable_single_batch_combo(p, "gfx950"))
                    self.assertEqual(
                        _narrow(_tiled_spec_from_problem(p, "gfx950")), narrow
                    )

            for label, p in (
                ("causal", _make_problem(sliding_window=0, use_sinks=True)),
                (
                    "gqa4_s768_fp16",
                    _make_problem(
                        sliding_window=0,
                        use_sinks=True,
                        num_query_heads=32,
                        dtype="fp16",
                        total_q=768,
                        max_seqlen_q=768,
                        max_seqlen_k=768,
                    ),
                ),
            ):
                with self.subTest(sinks=label):
                    self.assertTrue(au._gfx950_d64_sink_small(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertEqual(
                        (spec.num_warps, spec.waves_per_eu, spec.use_v_double_buffer),
                        (1, 4, False),
                    )
                    self.assertTrue(spec.use_transposed_qk_32x32)

            for label, p in (
                (
                    "work_past_2e15",
                    _make_problem(total_q=513, max_seqlen_q=513, max_seqlen_k=513),
                ),
                (
                    "s256",
                    _make_problem(total_q=256, max_seqlen_q=256, max_seqlen_k=256),
                ),
                ("gqa2", _make_problem(num_kv_heads=32)),
                ("gqa32", _make_problem(num_kv_heads=2)),
                ("block_size_32", _make_problem(block_size=32)),
                ("head_size_128", _make_problem(head_size=128)),
                ("multi_batch", _make_problem(num_seqs=2, total_q=1024)),
                ("softcap", _make_problem(softcap=30.0)),
                ("no_window_no_sinks", _make_problem(sliding_window=0)),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx950_d64_window_narrow(p, "gfx950"))
                    self.assertFalse(au._gfx950_d64_sink_small(p, "gfx950"))
                    spec = _tiled_spec_from_problem(p, "gfx950")
                    self.assertNotEqual(_narrow(spec), narrow)
                    self.assertFalse(spec.num_warps == 1 and spec.waves_per_eu == 4)
        with _patch_resolved_arch("gfx942"):
            self.assertFalse(au._gfx950_d64_window_narrow(_make_problem(), "gfx942"))
            self.assertFalse(
                au._gfx950_d64_sink_small(
                    _make_problem(sliding_window=0, use_sinks=True), "gfx942"
                )
            )

    def test_gfx942_window_ring_prefill_cohort(self):
        """gfx942 GQA sliding-window prefill without sinks takes the transposed-x8
        depth-2 sliced-K ring (bf16 with the scalar softmax state), off both the
        4-warp route and the flash gates. Near misses keep their previous picks."""
        import kernels.common.attention_unified as au
        from builders.common.attention_spec_builder import _tiled_spec_from_problem

        def _make_problem(**overrides):
            base = dict(
                total_q=2048,
                num_seqs=1,
                num_query_heads=128,
                num_kv_heads=8,
                head_size=128,
                block_size=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="fp16",
                sliding_window=128,
            )
            base.update(overrides)
            return UnifiedAttentionProblem(**base)

        def _ring(spec):
            return (
                spec.num_warps,
                spec.block_m_per_warp,
                spec.tile_size,
                spec.waves_per_eu,
                spec.use_mfma_32x32x8,
                spec.use_transposed_qk_32x32,
                spec.use_conflict_free_v_store,
                spec.use_k_sliced_ring,
                spec.ring_depth,
            )

        ring = (4, 32, 64, 4, True, True, True, True, 2)
        with _patch_resolved_arch("gfx942"):
            for label, p in (
                ("d128_w128", _make_problem()),
                ("d128_w512_bs32", _make_problem(sliding_window=512, block_size=32)),
                ("d128_bf16_bs16", _make_problem(dtype="bf16", block_size=16)),
                ("d128_batch4", _make_problem(num_seqs=4, total_q=8192)),
                (
                    "d64_w4096",
                    _make_problem(
                        head_size=64, num_query_heads=64, sliding_window=4096
                    ),
                ),
            ):
                with self.subTest(cohort=label):
                    self.assertTrue(au._gfx942_window_ring_prefill(p, "gfx942"))
                    self.assertFalse(au._gfx942_4warp_fast(p, "gfx942"))
                    self.assertFalse(au._enable_gfx942_fp16_flash(p, "gfx942"))
                    self.assertFalse(au._enable_gfx942_bf16_flash(p, "gfx942"))
                    spec = _tiled_spec_from_problem(p, "gfx942")
                    self.assertEqual(_ring(spec), ring)
                    # The scalar softmax state is a bf16 win only.
                    self.assertEqual(
                        spec.use_transposed_scalar_state, p.dtype == "bf16"
                    )
                    # The support gate sizes LDS for the ring, not the plain body.
                    ok, why = au.supports_native_unified_attention(p, "gfx942")
                    self.assertTrue(ok, why)

            for label, p in (
                ("d128_w1024", _make_problem(sliding_window=1024)),
                ("d128_mha", _make_problem(num_query_heads=8)),
                (
                    "d64_w8192",
                    _make_problem(
                        head_size=64, num_query_heads=64, sliding_window=8192
                    ),
                ),
                ("no_window", _make_problem(sliding_window=0)),
                ("alibi", _make_problem(use_alibi=True)),
                ("softcap", _make_problem(softcap=50.0)),
                (
                    "head_size_256",
                    _make_problem(head_size=256, dtype="bf16", block_size=16),
                ),
            ):
                with self.subTest(near_miss=label):
                    self.assertFalse(au._gfx942_window_ring_prefill(p, "gfx942"))
                    self.assertNotEqual(
                        _ring(_tiled_spec_from_problem(p, "gfx942")), ring
                    )
            # Sinks belong to the sink-prefill cohort instead.
            sinks = _make_problem(use_sinks=True)
            self.assertFalse(au._gfx942_window_ring_prefill(sinks, "gfx942"))
            self.assertTrue(au._gfx942_sink_prefill(sinks, "gfx942"))
            # The wider D128 window keeps the 4-warp route.
            self.assertTrue(
                au._gfx942_4warp_fast(_make_problem(sliding_window=1024), "gfx942")
            )
        with _patch_resolved_arch("gfx950"):
            self.assertFalse(au._gfx942_window_ring_prefill(_make_problem(), "gfx950"))

    def test_tiled_3d_dispatch_gate_accepts_kwargs_per_arch(self):
        """Regression: the shared dispatch entry
        ``supports_native_unified_attention_3d_tiled`` forwards its kwargs to the
        per-arch ``supports_tiled_3d`` gate, and the auto selector routes decode
        (``max_seqlen_q == 1``) to this 3D split-KV path. Every routed arch's
        gate must accept the forwarded kwargs without raising. This guards the
        gfx950 3D spec-kwarg regression (the ``UnifiedAttention3DTiledSpec``
        missing-field break that took out production decode), mirroring the 2D
        dispatch test one path over.
        """
        from kernels import supports_native_unified_attention_3d_tiled

        p = UnifiedAttentionProblem(
            total_q=4,
            num_seqs=4,
            num_query_heads=8,
            num_kv_heads=1,
            head_size=128,
            block_size=16,
            max_seqlen_q=1,  # decode -> routes to the 3D split-KV builder
            max_seqlen_k=4096,
            dtype="fp16",
        )
        for arch in ("gfx950", "gfx942"):
            with _patch_resolved_arch(arch):
                # Must not raise (the regression was a TypeError on the kwarg).
                ok, reason = supports_native_unified_attention_3d_tiled(p, arch)
                self.assertIsInstance(ok, bool)
                self.assertIsInstance(reason, str)
                self.assertTrue(
                    ok,
                    msg=f"{arch}: D128 fp16 GQA decode should route to a "
                    f"supported 3D kernel, got: {reason}",
                )

    @staticmethod
    def _fp8_decode_problem(fp8_fnuz=False):
        return UnifiedAttentionProblem(
            total_q=1,
            num_seqs=1,
            num_query_heads=64,
            num_kv_heads=8,
            head_size=64,
            block_size=16,
            max_seqlen_q=1,
            max_seqlen_k=2048,
            dtype="bf16",
            use_fp8=True,
            fp8_fnuz=fp8_fnuz,
        )

    def test_gfx942_fp8_decode_rejects_ocp_requires_fnuz(self):
        """G3: OCP fp8 K/V on the gfx9_mfma family (gfx942) decodes as
        e4m3fnuz and silently mis-decodes -> the gate must reject it (loud
        error, not a NaN kernel) unless the caller opts into fnuz via
        ``fp8_fnuz=True``.
        """
        from kernels import (
            supports_native_unified_attention,
            supports_native_unified_attention_3d_tiled,
        )

        with _patch_resolved_arch("gfx942"):
            for gate in (
                supports_native_unified_attention_3d_tiled,
                supports_native_unified_attention,
            ):
                ok, reason = gate(self._fp8_decode_problem(), "gfx942")
                self.assertFalse(ok, msg=f"{gate.__name__} should reject OCP fp8")
                self.assertIn("fnuz", reason)
            # Opt-in acknowledges fnuz bytes -> not rejected for the format.
            ok_fnuz, _ = supports_native_unified_attention_3d_tiled(
                self._fp8_decode_problem(fp8_fnuz=True), "gfx942"
            )
            self.assertTrue(ok_fnuz)

    def test_gfx950_fp8_decode_accepts_ocp_rejects_fnuz(self):
        """gfx950 decodes OCP fp8 natively: the guard accepts OCP K/V but must
        reject fnuz-declared K/V, which would silently mis-decode on an OCP arch.
        """
        from kernels import supports_native_unified_attention_3d_tiled

        with _patch_resolved_arch("gfx950"):
            ok, reason = supports_native_unified_attention_3d_tiled(
                self._fp8_decode_problem(), "gfx950"
            )
            self.assertTrue(ok, msg=f"gfx950 decodes OCP fp8: {reason}")

            ok_fnuz, reason_fnuz = supports_native_unified_attention_3d_tiled(
                self._fp8_decode_problem(fp8_fnuz=True), "gfx950"
            )
            self.assertFalse(ok_fnuz, msg="gfx950 should reject fnuz-declared fp8")
            self.assertIn("fnuz", reason_fnuz)

    def test_tiled_3d_spec_builder_constructs_per_arch(self):
        """Focused guard on the 3D spec builder that broke: a decode problem must
        construct the arch's ``UnifiedAttention3DTiledSpec`` (signature parity)
        on both arches, and the gfx942-only 3D knobs must be inert on gfx950 --
        ``_gfx942_3d_tile_size_override`` is ``None`` and the two
        ``_enable_gfx942_3d_*`` toggles are ``False`` -- pinning the
        ignored-field contract that lets the shared builder pass those kwargs
        unconditionally.
        """
        import kernels.common.attention_unified as au

        p = UnifiedAttentionProblem(
            total_q=4,
            num_seqs=4,
            num_query_heads=8,
            num_kv_heads=1,
            head_size=128,
            block_size=16,
            max_seqlen_q=1,
            max_seqlen_k=4096,
            dtype="fp16",
        )
        for arch in ("gfx942", "gfx950"):
            with _patch_resolved_arch(arch):
                spec = au._tiled_3d_spec_from_problem(p, arch)
                self.assertIsInstance(spec, au._tiled_3d_impl(arch)[0])
        # The gfx942-only 3D knobs are inert on gfx950 (ignored-field contract).
        with _patch_resolved_arch("gfx950"):
            self.assertIsNone(au._gfx942_3d_tile_size_override(p, "gfx950"))
            self.assertFalse(au._enable_gfx942_3d_wide_kv_load(p, "gfx950"))

    def test_gfx942_3d_wide_kv_load_up_to_head_size_128(self):
        """The gfx942 3D wide K/V feed is on for fp16/bf16 up to head size 128;
        head size 256 keeps the async DMA (the wide feed relies on the
        compiler to overlap its copies). fp8 K/V turns it off."""
        import kernels.common.attention_unified as au

        def problem(head_size, **kw):
            return UnifiedAttentionProblem(
                total_q=4,
                num_seqs=4,
                num_query_heads=8,
                num_kv_heads=1,
                head_size=head_size,
                block_size=16,
                max_seqlen_q=1,
                max_seqlen_k=4096,
                dtype="bf16",
                **kw,
            )

        with _patch_resolved_arch("gfx942"):
            self.assertTrue(au._enable_gfx942_3d_wide_kv_load(problem(64), "gfx942"))
            self.assertTrue(au._enable_gfx942_3d_wide_kv_load(problem(128), "gfx942"))
            self.assertFalse(au._enable_gfx942_3d_wide_kv_load(problem(256), "gfx942"))
            self.assertFalse(
                au._enable_gfx942_3d_wide_kv_load(problem(128, use_fp8=True), "gfx942")
            )

    def test_gfx950_3d_graph_replay_is_opt_in(self):
        """gfx950 3D split-KV graph replay stays off unless explicitly enabled.

        Unset and ``=0`` disable. ``HIPDNN_GFX950_3D_GRAPH=1`` enables decode.
        Long prefill and feature-flagged shapes stay off even when enabled.
        """
        import os
        from unittest import mock

        import kernels.common.attention_unified as au

        decode = UnifiedAttentionProblem(
            total_q=1,
            num_seqs=1,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            block_size=16,
            max_seqlen_q=1,
            max_seqlen_k=1024,
            dtype="bf16",
        )
        prefill = UnifiedAttentionProblem(
            total_q=2048,
            num_seqs=1,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            block_size=16,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            dtype="bf16",
        )
        sinks = UnifiedAttentionProblem(
            total_q=1,
            num_seqs=1,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            block_size=16,
            max_seqlen_q=1,
            max_seqlen_k=1024,
            dtype="bf16",
            use_sinks=True,
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HIPDNN_GFX950_3D_GRAPH", None)
            self.assertFalse(au._enable_3d_graph_replay(decode, "gfx950"))
            self.assertFalse(au._enable_3d_graph_replay(prefill, "gfx950"))
            self.assertFalse(au._enable_3d_graph_replay(sinks, "gfx950"))
        with mock.patch.dict(os.environ, {"HIPDNN_GFX950_3D_GRAPH": "1"}):
            self.assertFalse(au._enable_3d_graph_replay(prefill, "gfx950"))
            self.assertFalse(au._enable_3d_graph_replay(sinks, "gfx950"))
        with mock.patch.dict(os.environ, {"HIPDNN_GFX950_3D_GRAPH": "0"}):
            self.assertFalse(au._enable_3d_graph_replay(decode, "gfx950"))
        with mock.patch.dict(os.environ, {"HIPDNN_GFX950_3D_GRAPH": "1"}):
            self.assertTrue(au._enable_3d_graph_replay(decode, "gfx950"))

    def test_tiled_2d_spec_builder_constructs_per_arch_all_branches(self):
        """Drive ``_tiled_spec_from_problem`` through its three branches and
        assert each constructs the arch's 2D spec without signature drift:

        * gfx942 fp16 long-prefill D128 & D64 (no SW/softcap, num_seqs>=2) ->
          the gfx942 fp16-flash branch (~13 flash flags),
        * bf16 multi-batch long-prefill HD64/BS32/GQA8 -> the bf16 transposed
          "combo" branch (gfx950, where the combo flags are valid),
        * a plain fp16 shape -> the default branch.

        The flash branch only fires on gfx942 and the combo branch only builds
        cleanly on gfx950; this asserts construction + correct arch spec type for
        whichever branch fires on the relevant arch, pinning the largest
        (~25-flag) silent surface.
        """
        import kernels.common.attention_unified as au

        def problem(**kw):
            base = dict(
                total_q=0,
                num_seqs=2,
                num_query_heads=8,
                num_kv_heads=1,
                head_size=128,
                block_size=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                dtype="fp16",
            )
            base.update(kw)
            if base["total_q"] == 0:
                base["total_q"] = base["num_seqs"] * base["max_seqlen_q"]
            return UnifiedAttentionProblem(**base)

        # (label, problem, arches to drive). Flash -> gfx942; combo -> gfx950;
        # default -> both.
        cases = [
            (
                "flash_d128",
                problem(head_size=128, block_size=16, dtype="fp16"),
                ("gfx942",),
            ),
            (
                "flash_d64",
                problem(head_size=64, block_size=64, dtype="fp16"),
                ("gfx942",),
            ),
            (
                "combo_bf16",
                problem(
                    head_size=64,
                    block_size=32,
                    dtype="bf16",
                    num_query_heads=64,
                    num_kv_heads=8,
                ),
                ("gfx950",),
            ),
            (
                "default_fp16",
                problem(head_size=128, dtype="fp16", num_seqs=1),
                ("gfx942", "gfx950"),
            ),
        ]
        for label, p, arches in cases:
            for arch in arches:
                with self.subTest(cfg=label, arch=arch):
                    with _patch_resolved_arch(arch):
                        spec = au._tiled_spec_from_problem(p, arch)
                        self.assertIsInstance(spec, au._tiled_2d_impl(arch)[0])

    def test_gfx950_d128_sw_routing(self):
        """Regression for the fp16 & bf16 D128 sliding-window routing.

        fp16 & bf16 D128 SW take the single-batch transposed-32x32 combo at
        every block size. block_size in {32, 64} once raised an uncaught
        ``ValueError`` in ``_tiled_spec_from_problem`` (``block_m=128 >
        tile_size=64`` with ``use_k_single_buffer``), so every block_size must
        build without raising and land on the T=64 combo path.
        """
        import kernels.common.attention_unified as au
        from kernels import supports_native_unified_attention_tiled

        with _patch_resolved_arch("gfx950"):
            for dtype in ("fp16", "bf16"):
                for bs in (16, 32, 64):
                    with self.subTest(dtype=dtype, block_size=bs):
                        p = _budget_problem(
                            head_size=128,
                            num_query_heads=32,
                            num_kv_heads=8,
                            dtype=dtype,
                            seq=8192,
                            block_size=bs,
                            sliding_window=4096,
                        )
                        ok, reason = supports_native_unified_attention_tiled(
                            p, "gfx950"
                        )
                        self.assertTrue(ok, msg=reason)
                        # Must not raise: block_size 32/64 previously hit an
                        # uncaught ValueError building the combo spec here.
                        spec = au._tiled_spec_from_problem(p, "gfx950")
                        # routed to the transposed-32x32 combo at T=64
                        self.assertTrue(spec.use_mfma_32x32)
                        self.assertEqual(spec.tile_size, 64)

    def test_tiled_3d_support_gate_rejects_unsupported(self):
        """Mirror of ``test_tiled_2d_support_gate_rejects_unsupported`` for the
        per-arch ``supports_tiled_3d`` gate. Both arches share the same
        accept/reject contract, so the cases are driven for each arch through
        that arch's own gate module, the one dispatch and pack-time validation
        call (``_tiled_3d_impl(arch)``).
        """
        import kernels.common.attention_unified as au

        base = dict(
            head_size=128,
            block_size=16,
            dtype="fp16",
            num_queries_per_kv=8,
            use_alibi=False,
            use_qq_bias=False,
            use_fp8=False,
            q_dtype=None,
        )
        for arch in ("gfx942", "gfx950"):
            *_, supports_tiled_3d = au._tiled_3d_impl(arch)
            ok_fp16, _ = supports_tiled_3d(arch=arch, **base)
            self.assertTrue(ok_fp16, msg=f"{arch}: base fp16 D128 should accept")
            # head_size {64,128,256}, block_size {16,32,64}, bf16, and every
            # num_queries_per_kv that divides BLOCK_M=16 are supported.
            for accept in [
                dict(head_size=256),
                dict(head_size=64),
                dict(block_size=32),
                dict(block_size=64),
                dict(dtype="bf16"),
                dict(num_queries_per_kv=1),
                dict(num_queries_per_kv=4),
                dict(num_queries_per_kv=16),
                dict(use_alibi=True),
                dict(use_qq_bias=True),
            ]:
                kwargs = dict(base)
                kwargs.update(accept)
                ok, reason = supports_tiled_3d(arch=arch, **kwargs)
                self.assertTrue(
                    ok, msg=f"{arch}: expected accept for {accept}, got: {reason}"
                )
            # Bad head_size, bad block_size, fp8-without-kv_storage, and an
            # unsupported dtype are gated on both arches.
            for override, reason_pattern in [
                (dict(head_size=72), r"only supports head_size in .*\(got 72\)"),
                (dict(block_size=24), r"only supports block_size in .*\(got 24\)"),
                (dict(use_fp8=True), r"use_fp8=True requires kv_storage_dtype"),
                (dict(dtype="fp8"), r"supports fp16/bf16 \(got 'fp8'\)"),
            ]:
                kwargs = dict(base)
                kwargs.update(override)
                ok, reason = supports_tiled_3d(arch=arch, **kwargs)
                self.assertFalse(
                    ok, msg=f"{arch}: expected reject for {override}, got: {reason}"
                )
                self.assertRegex(reason, reason_pattern)

    def test_gfx942_3d_dispatch_specs_fit_lds(self):
        """Every gfx942 3D segment spec default dispatch builds fits the 64 KiB
        LDS (one V slot; D256 at block 64 needs it)."""
        import re

        import kernels.common.attention_unified as au

        with _patch_resolved_arch("gfx942"):
            _, _, build, _, _ = au._tiled_3d_impl("gfx942")
            for head_size in (64, 128, 256):
                for block_size in (16, 32, 64):
                    with self.subTest(head_size=head_size, block_size=block_size):
                        problem = au.UnifiedAttentionProblem(
                            total_q=4,
                            num_seqs=4,
                            num_query_heads=16,
                            num_kv_heads=2,
                            head_size=head_size,
                            block_size=block_size,
                            max_seqlen_q=1,
                            max_seqlen_k=4096,
                            dtype="bf16",
                            num_cus=304,
                        )
                        spec = au._tiled_3d_spec_from_problem(problem, "gfx942")
                        ll = lower_kernel_to_llvm(
                            build(spec, arch="gfx942"), arch="gfx942"
                        )
                        lds = int(
                            re.search(
                                r"addrspace\(3\) global \[(\d+) x i8\]", ll
                            ).group(1)
                        )
                        self.assertLessEqual(lds, 64 * 1024)

    def test_unified_attention_3d_tiled_decode_grid(self):
        """``use_decode_grid``: seq_idx = block_id_x, no binary search over
        ``query_start_len`` (its ``bs_i`` induction variable), on both arches."""
        from dataclasses import replace

        import kernels.common.attention_unified as au

        for arch in ("gfx950", "gfx942"):
            with self.subTest(arch=arch), _patch_resolved_arch(arch):
                spec_type, _, build, _, _ = au._tiled_3d_impl(arch)
                spec = spec_type(
                    head_size=128,
                    block_size=16,
                    num_query_heads=32,
                    num_kv_heads=2,
                    dtype="fp16",
                    use_sinks=False,
                    sliding_window=0,
                    has_softcap=False,
                    num_segments=16,
                    num_seqs=16,
                )
                dg_spec = replace(spec, use_decode_grid=True)
                base_ll = lower_kernel_to_llvm(build(spec, arch=arch), arch=arch)
                dg_ll = lower_kernel_to_llvm(build(dg_spec, arch=arch), arch=arch)
                self.assertTrue(dg_spec.kernel_name().endswith("_dg"))
                self.assertIn("bs_i", base_ll)
                self.assertNotIn("bs_i", dg_ll)

    def test_gfx950_3d_multipage_tile(self):
        """``tile_size_override`` = k * block_size: one loop iteration stages a
        k-page KV tile, with each page id loaded once per tile (wave-uniform)
        and passed as the DMA soffset; invalid tiles are rejected."""
        import re
        from dataclasses import replace

        from kernels.gfx950.attention_tiled_3d import (
            UnifiedAttention3DTiledSpec,
            build_unified_attention_3d_tiled,
        )

        spec = UnifiedAttention3DTiledSpec(
            head_size=128,
            block_size=16,
            num_query_heads=32,
            num_kv_heads=8,
            dtype="fp16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
            num_segments=16,
            num_seqs=16,
            tile_size_override=32,
        )
        self.assertEqual(spec.tile_size, 32)
        self.assertEqual(spec.n_blocks_per_tile, 2)
        self.assertIn("_b16_t32_", spec.kernel_name())
        ll = lower_kernel_to_llvm(build_unified_attention_3d_tiled(spec), arch="gfx950")
        # LDS: Q [16,128] + K [2,32,128] + V [1,32,128], fp16 (P stays in
        # registers).
        lds_bytes = 2 * (16 * 128 + 2 * 32 * 128 + 32 * 128)
        self.assertIn(f"addrspace(3) global [{lds_bytes} x i8]", ll)
        # The page-sized tile keeps the old name and IR.
        page = replace(spec, tile_size_override=None)
        self.assertIsNone(re.search(r"_t\d+_", page.kernel_name()))
        for bad in (24, 8, 256):
            with self.subTest(tile=bad), self.assertRaises(ValueError):
                replace(spec, tile_size_override=bad)
        # D256 at T128 needs more async calls per tile than vmcnt can count.
        with self.assertRaises(ValueError):
            replace(spec, head_size=256, tile_size_override=128)
        # fp8 KV loads synchronously and keeps page-sized tiles.
        with self.assertRaises(ValueError):
            replace(spec, dtype="bf16", kv_storage_dtype="fp8e4m3")
        replace(spec, tile_size_override=16, dtype="bf16", kv_storage_dtype="fp8e4m3")

    def test_3d_dispatch_derives_decode_grid(self):
        """Default dispatch turns the decode grid on for all-decode problems on
        gfx942/gfx950 and keys the kernel cache on it."""
        from unittest import mock

        import kernels.common.attention_unified as au

        def problem(sq):
            return au.UnifiedAttentionProblem(
                total_q=16 * sq,
                num_seqs=16,
                num_query_heads=32,
                num_kv_heads=2,
                head_size=128,
                block_size=16,
                max_seqlen_q=sq,
                max_seqlen_k=4096,
                dtype="fp16",
                num_cus=256,
            )

        for arch in ("gfx950", "gfx942"):
            with self.subTest(arch=arch), _patch_resolved_arch(arch):
                self.assertTrue(
                    au._tiled_3d_spec_from_problem(problem(1), arch).use_decode_grid
                )
                self.assertFalse(
                    au._tiled_3d_spec_from_problem(problem(4), arch).use_decode_grid
                )
                keys = {}
                for on in (False, True):
                    with mock.patch.object(au, "_use_decode_grid", return_value=on):
                        keys[on] = au._tiled_3d_cache_key(problem(1), arch)
                self.assertNotEqual(keys[False], keys[True])

    def test_unified_attention_3d_tiled_kernel_compiles_gfx942(self):
        """gfx942 analogue of ``test_unified_attention_3d_tiled_kernel_compiles``
        (which exercises the default gfx950 arch only). Builds the gfx942 3D
        split-KV segment kernel and asserts the gfx942-specific narrow primitives
        it ACTUALLY emits -- the 16x16x16 MFMA atom and the 1-DWORD async
        global->LDS DMA (``raw.ptr.buffer.load.lds``) -- and that it does NOT emit
        the gfx950 wide 16x16x32 MFMA. Pure codegen, no GPU.
        """
        import kernels.common.attention_unified as au

        with _patch_resolved_arch("gfx942"):
            (
                UnifiedAttention3DTiledSpec,
                UnifiedAttentionReduceTiledSpec,
                build_unified_attention_3d_tiled,
                build_unified_attention_reduce_tiled,
                _supports_tiled_3d,
            ) = au._tiled_3d_impl("gfx942")
            seg = build_unified_attention_3d_tiled(
                UnifiedAttention3DTiledSpec(
                    head_size=128,
                    block_size=16,
                    num_query_heads=16,
                    num_kv_heads=2,
                    dtype="fp16",
                    use_sinks=False,
                    sliding_window=0,
                    has_softcap=False,
                    num_segments=128,
                    num_seqs=4,
                )
            )
            # gfx942, not gfx950: the assertions below are about what this
            # target can and cannot lower, so selection and emission must name
            # the same arch. The 16x16x32 MFMA asserted absent here, and its
            # ds.read.tr16 / permlane32.swap neighbours, are `ok` on gfx950 and
            # `arch_absent` on gfx942 in every committed arch-domain column.
            seg_ll = lower_kernel_to_llvm(seg, arch="gfx942")
            # The arch-dispatched reduce kernel must also build on gfx942.
            red = build_unified_attention_reduce_tiled(
                UnifiedAttentionReduceTiledSpec(
                    head_size=128,
                    num_query_heads=16,
                    num_kv_heads=2,
                    dtype="fp16",
                    num_segments=128,
                )
            )
            red_ll = lower_kernel_to_llvm(red, arch="gfx942")
        # gfx942 narrow 3D path: 16x16x16 MFMA + 1-DWORD async DMA KV feed.
        self.assertIn("@llvm.amdgcn.mfma.f32.16x16x16f16", seg_ll)
        self.assertIn("@llvm.amdgcn.raw.ptr.buffer.load.lds", seg_ll)
        # Must NOT use the gfx950 wide-K 16x16x32 MFMA.
        self.assertNotIn("@llvm.amdgcn.mfma.f32.16x16x32.f16", seg_ll)
        # Workspace writes for per-segment m / l / acc.
        self.assertIn("segm_output_ptr", seg_ll)
        self.assertIn("segm_max_ptr", seg_ll)
        self.assertIn("segm_expsum_ptr", seg_ll)
        # Native exp2 in the softmax (exponents <= 0).
        self.assertIn("@llvm.amdgcn.exp2.f32", seg_ll)
        self.assertNotIn("@llvm.exp2.f32", seg_ll)
        # Reduce kernel: exp2-weighted segment combine + NaN-safe factor.
        self.assertIn("@llvm.amdgcn.exp2.f32", red_ll)
        self.assertNotIn("@llvm.exp2.f32", red_ll)
        self.assertIn("fcmp ogt", red_ll)


# ---------------------------------------------------------------------
# AttentionDenseSpec — waves_per_eu validation, IR identity, cache isolation
# ---------------------------------------------------------------------


class TestAttentionDenseWavesPerEu(unittest.TestCase):
    """Tests for the waves_per_eu fix on AttentionDenseSpec.

    Three properties are verified independently so a single failure is
    unambiguous:

    1. ``__post_init__`` rejects out-of-range values (0, negative, >8).
    2. The emitted LLVM IR carries the correct ``amdgpu-waves-per-eu``
       attribute for each legal value — confirming the attribute reached
       codegen correctly both before and after the cache-key fix.
    3. Two specs differing only in ``waves_per_eu`` produce distinct emitted
       IR, and each variant compiles cleanly (cache-isolation fix: key now
       includes ``waves_per_eu``).

    All run without a GPU; the compile test needs comgr and is skipped when the
    toolchain is unavailable (matching the pattern in
    ``test_gfx950_dense_prefill_compiles_and_fits_budget``).
    """

    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )

    def test_waves_per_eu_validation_rejects_out_of_range(self):
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        for bad in (0, -1, 9, 100):
            with self.subTest(waves_per_eu=bad):
                with self.assertRaises(
                    ValueError, msg=f"waves_per_eu={bad} should be rejected"
                ):
                    AttentionDenseSpec(**self._BASE_KWARGS, waves_per_eu=bad)

        for good in (1, 2, 8):
            with self.subTest(waves_per_eu=good):
                # Must not raise
                AttentionDenseSpec(**self._BASE_KWARGS, waves_per_eu=good)

    def test_waves_per_eu_ir_attribute(self):
        """Each legal waves_per_eu value appears verbatim in the lowered IR."""
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            build_attention_dense,
        )
        from dataclasses import replace

        base = AttentionDenseSpec(**self._BASE_KWARGS)
        for wpe in (1, 2):
            with self.subTest(waves_per_eu=wpe):
                spec = replace(base, waves_per_eu=wpe)
                ll = lower_kernel_to_llvm(
                    build_attention_dense(spec, arch="gfx950"), arch="gfx950"
                )
                self.assertIn(f'"amdgpu-waves-per-eu"="{wpe},{wpe}"', ll)

    def test_waves_per_eu_cache_key_isolation(self):
        """A codegen knob splits cache identity; a runtime-param field does not.

        Both halves are asserted as an equivalence relation over whole keys, not
        by indexing into the tuple: the key's layout is an implementation detail
        of ``attention_dense_cache_key`` and every production caller treats it as
        opaque. The old version asserted ``key[1].waves_per_eu``, which broke as
        soon as the layout changed while the property it meant to protect was
        still intact.

        This test verifies identity only (no comgr needed);
        ``test_waves_per_eu_cache_isolation_artifacts`` covers the emitted
        artifact those distinct keys must map to.
        """
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
        )

        base = AttentionDenseSpec(**self._BASE_KWARGS)
        specs = {wpe: replace(base, waves_per_eu=wpe) for wpe in (1, 2)}
        keys = {
            wpe: attention_dense_cache_key(s, arch="gfx950") for wpe, s in specs.items()
        }

        # A codegen knob MUST split identity.
        self.assertNotEqual(
            keys[1],
            keys[2],
            "waves_per_eu=1 and waves_per_eu=2 produce identical cache keys; "
            "a sweep over waves_per_eu would silently reuse the first binary",
        )

        # A declared runtime-param field MUST NOT split identity -- one compiled
        # kernel serves every value, so a distinct key would mean a redundant
        # rebuild and a redundant AOT instance.
        self.assertEqual(
            base.runtime_param_fields,
            ("batch", "seqlen_q", "seqlen_kv", "num_query_heads", "num_kv_heads"),
            "test assumes the aligned dense spec declares the shape and head "
            "fields as runtime params",
        )
        for wpe, spec in specs.items():
            with self.subTest(waves_per_eu=wpe):
                reshaped = replace(
                    spec,
                    batch=spec.batch * 8,
                    seqlen_q=spec.seqlen_q * 2,
                    seqlen_kv=spec.seqlen_kv * 2,
                )
                self.assertEqual(
                    attention_dense_cache_key(reshaped, arch="gfx950"),
                    keys[wpe],
                    "changing batch/seqlen_q/seqlen_kv split the cache key; the "
                    "runtime-shape kernel serves every shape from one binary",
                )
                self.assertEqual(
                    reshaped.kernel_name(),
                    spec.kernel_name(),
                    "symbol name carries shape on the runtime path",
                )

        # Sanity: the two waves_per_eu variants are otherwise indistinguishable,
        # so the split above is attributable to waves_per_eu alone. The name
        # tags a non-default waves_per_eu (2 keeps the shipped symbol), so the
        # names differ by exactly that tag (wherever the block-order tags put it).
        wpe1 = specs[1].kernel_name().split("_")
        wpe1.remove("wpe1")
        self.assertEqual(
            wpe1,
            specs[2].kernel_name().split("_"),
            "kernel_name() differed beyond the waves_per_eu tag — test setup error",
        )

    def test_waves_per_eu_cache_isolation_artifacts(self):
        """Specs differing only in waves_per_eu emit distinct IR and compile.

        The artifact rocke owns is the IR, so that is what the cache slots must
        differ in. Asserting on the HSACO instead would be asserting a backend
        decision: ``amdgpu-waves-per-eu`` is an occupancy *hint*, and the
        allocator is free to land two hint values on the same register budget.
        It does exactly that here -- on the ROCm 7.2 comgr that torch bundles,
        this kernel compiles wpe 1, 2 and 8 to byte-identical code and only 4
        differs, while on an older /opt/rocm comgr 1 and 2 happen to differ.
        A test that passed standalone and failed under the suite only because
        importing torch swapped the comgr underneath it was measuring the
        toolchain, not the fix.

        Requires comgr; skipped when the toolchain is unavailable.
        """
        import hashlib
        from dataclasses import replace
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            build_attention_dense,
        )

        base = AttentionDenseSpec(**self._BASE_KWARGS)
        ir_hashes = {}
        for wpe in (1, 2):
            with self.subTest(waves_per_eu=wpe):
                kernel = build_attention_dense(
                    replace(base, waves_per_eu=wpe), arch="gfx950"
                )
                ir_hashes[wpe] = hashlib.sha256(
                    lower_kernel_to_llvm(kernel, arch="gfx950").encode()
                ).hexdigest()
                # Each variant must survive codegen, not just lowering.
                compile_kernel_or_skip(kernel, arch="gfx950")

        self.assertNotEqual(
            ir_hashes[1],
            ir_hashes[2],
            "waves_per_eu=1 and waves_per_eu=2 lowered to identical IR; "
            "waves_per_eu is not reaching the emitted kernel, so the two "
            "cache slots would hold the same artifact",
        )


# ---------------------------------------------------------------------
# Gfx950AttentionDenseSpec — performance-only codegen knobs
# ---------------------------------------------------------------------


class TestAttentionDenseGfx950CodegenKnobs(unittest.TestCase):
    """Every performance knob on the gfx950 dense spec reaches the emitted IR.

    Defaults must reproduce the shipped kernel (the representative-IR golden
    guards the bytes); each non-default value must change the lowered IR, the
    cache key and the symbol, and illegal values must be rejected at
    construction. CPU-only: lowering needs no comgr.
    """

    _GRID = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=8,
        num_kv_heads=1,
        head_size=128,
        causal=True,
        dtype="bf16",
    )
    _WIDE = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="fp16",
        persistent=True,
        num_persistent=16,
        persist_decode="gqa_pair",
        wide_lds_dma=True,
    )

    @staticmethod
    def _spec(base, **over):
        from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

        return Gfx950AttentionDenseSpec(**base, **over)

    @staticmethod
    def _build(spec):
        from kernels.gfx950.attention_dense import build_attention_dense

        return build_attention_dense(spec, arch="gfx950")

    @staticmethod
    def _lower(spec) -> str:
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx950.attention_dense import build_attention_dense

        return lower_kernel_to_llvm(
            build_attention_dense(spec, arch="gfx950"), arch="gfx950"
        )

    def test_defaults_resolve_to_the_shipped_policy(self):
        grid = self._spec(self._GRID)
        persistent = self._spec(self._GRID, persistent=True, num_persistent=16)
        wide = self._spec(self._WIDE)
        self.assertEqual(grid.resolved_exp_per_pv_step(), 2)
        self.assertEqual(persistent.resolved_exp_per_pv_step(), 1)
        for spec in (grid, persistent):
            self.assertTrue(spec.resolved_pv_sched_fence())
            self.assertTrue(spec.resolved_pv_sched_group_template())
            self.assertEqual(spec.resolved_iglp_mode(), -1)
            self.assertEqual(spec.resolved_pv_loop_order(), "d_major")
        self.assertFalse(wide.resolved_pv_sched_fence())
        self.assertFalse(wide.resolved_pv_sched_group_template())
        self.assertEqual(wide.resolved_iglp_mode(), 1)
        self.assertEqual(wide.resolved_pv_loop_order(), "k_major")
        for spec in (grid, persistent, wide):
            self.assertNotRegex(spec.kernel_name(), r"_cg[0-9a-f]{8}")
            self.assertNotIn("kpad", spec.kernel_name())

    def test_illegal_values_are_rejected(self):
        bad = (
            ("lds_num_buffers", 3),
            ("lazy_rescale_threshold", 0.0),
            ("lazy_rescale_threshold", 8.5),
            ("exp_per_pv_step", 0),
            ("pv_priority", 4),
            ("pv_priority", -1),
            ("pv_sched_fence_mask", 0x800),
            ("pv_sched_group_ds_read", 0),
            ("iglp_mode", 2),
            ("pv_loop_order", "row_major"),
            ("o_store_width", 3),
            ("o_store_width", 8),
        )
        for name, value in bad:
            with self.subTest(**{name: value}):
                with self.assertRaises(ValueError):
                    self._spec(self._GRID, **{name: value})

    def test_narrow_output_stores_are_bf16_only(self):
        fp16 = dict(self._GRID, dtype="fp16")
        for width in (1, 2):
            with self.subTest(o_store_width=width):
                with self.assertRaisesRegex(ValueError, "bf16-only"):
                    self._spec(fp16, o_store_width=width)
                self._spec(self._GRID, o_store_width=width)
        self._spec(fp16, o_store_width=4)

    def test_iglp_is_exclusive_with_manual_scheduling(self):
        with self.assertRaisesRegex(ValueError, "iglp_mode"):
            self._spec(self._GRID, iglp_mode=1)
        self._spec(
            self._GRID,
            iglp_mode=1,
            pv_sched_fence=False,
            pv_sched_group_template=False,
        )
        with self.assertRaisesRegex(ValueError, "iglp_mode"):
            self._spec(self._WIDE, pv_sched_fence=True)
        self._spec(self._WIDE, iglp_mode=-1, pv_sched_fence=True)

    def test_each_knob_changes_ir_cache_key_and_symbol(self):
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        no_manual = dict(pv_sched_fence=False, pv_sched_group_template=False)
        cases = (
            ("grid", self._GRID, dict(lazy_rescale_threshold=4.0), None),
            ("grid", self._GRID, dict(use_exp2_fast=False), None),
            ("grid", self._GRID, dict(exp_per_pv_step=1), None),
            ("grid", self._GRID, dict(partial_vmcnt_prefetch=False), None),
            (
                "grid",
                self._GRID,
                dict(pv_priority=0),
                ("call void @llvm.amdgcn.s.setprio", False),
            ),
            (
                "grid",
                self._GRID,
                dict(pv_priority=2),
                ("call void @llvm.amdgcn.s.setprio(i16 2)", True),
            ),
            ("grid", self._GRID, dict(pv_sched_fence=False), None),
            (
                "grid",
                self._GRID,
                dict(pv_sched_fence_mask=0x008),
                ("call void @llvm.amdgcn.sched.barrier(i32 8)", True),
            ),
            (
                "grid",
                self._GRID,
                dict(pv_sched_group_template=False),
                ("call void @llvm.amdgcn.sched.group.barrier", False),
            ),
            ("grid", self._GRID, dict(pv_sched_group_ds_read=4), None),
            (
                "grid",
                self._GRID,
                dict(iglp_mode=0, **no_manual),
                ("call void @llvm.amdgcn.iglp.opt(i32 0)", True),
            ),
            ("grid", self._GRID, dict(pv_loop_order="k_major"), None),
            ("grid", self._GRID, dict(causal_diag_split=False), None),
            ("grid", self._GRID, dict(o_store_width=2), None),
            ("grid", self._GRID, dict(o_store_width=1), None),
            ("grid", self._GRID, dict(scalar_dma_offset=True), None),
            ("grid", self._GRID, dict(scalar_mask_key=True), None),
            (
                "persistent",
                dict(self._GRID, persistent=True, num_persistent=16),
                dict(exp_per_pv_step=2),
                None,
            ),
            (
                "persistent",
                dict(self._GRID, persistent=True, num_persistent=16),
                dict(causal_diag_split=False),
                None,
            ),
            (
                "persistent",
                dict(self._GRID, persistent=True, num_persistent=16),
                dict(scalar_dma_offset=True),
                None,
            ),
            (
                "persistent",
                dict(self._GRID, persistent=True, num_persistent=16),
                dict(scalar_mask_key=True),
                None,
            ),
            ("wide", self._WIDE, dict(pv_loop_order="d_major"), None),
            (
                "wide",
                self._WIDE,
                dict(iglp_mode=-1),
                ("call void @llvm.amdgcn.iglp.opt", False),
            ),
        )
        baselines = {}
        for kind, base, over, marker in cases:
            with self.subTest(kind=kind, **over):
                if kind not in baselines:
                    default = self._spec(base)
                    baselines[kind] = (default, self._lower(default))
                default, default_ir = baselines[kind]
                tuned = self._spec(base, **over)
                tuned_ir = self._lower(tuned)
                self.assertNotEqual(tuned_ir, default_ir, "knob did not reach IR")
                self.assertNotEqual(
                    attention_dense_cache_key(tuned, arch="gfx950"),
                    attention_dense_cache_key(default, arch="gfx950"),
                )
                self.assertNotEqual(tuned.kernel_name(), default.kernel_name())
                self.assertRegex(tuned.kernel_name(), r"_cg[0-9a-f]{8}")
                if marker is not None:
                    text, present = marker
                    if present:
                        self.assertIn(text, tuned_ir)
                    else:
                        self.assertNotIn(text, tuned_ir)

    def test_codegen_token_is_deterministic_per_setting(self):
        first = self._spec(self._GRID, pv_priority=2, o_store_width=2)
        again = self._spec(self._GRID, o_store_width=2, pv_priority=2)
        other = self._spec(self._GRID, pv_priority=3, o_store_width=2)
        self.assertEqual(first.kernel_name(), again.kernel_name())
        self.assertNotEqual(first.kernel_name(), other.kernel_name())

    def test_d128_k_row_pad_reaches_the_lds_layout(self):
        """The D128 row pad is its own knob; the D64 group pad stays inert here
        (test_attention_dense_d64_lds.py locks that side)."""
        default = self._spec(self._GRID)
        padded = self._spec(self._GRID, lds_k_row_pad=16)
        self.assertNotEqual(self._lower(padded), self._lower(default))
        self.assertIn("krpad16", padded.kernel_name())
        self.assertNotIn("krpad", default.kernel_name())
        d64 = dict(self._GRID, head_size=64)
        self.assertEqual(
            self._lower(self._spec(d64, lds_k_row_pad=16)),
            self._lower(self._spec(d64)),
        )
        with self.assertRaises(ValueError):
            self._spec(self._GRID, lds_k_row_pad=12)
        with self.assertRaisesRegex(ValueError, "wide_lds_dma"):
            self._spec(self._WIDE, lds_k_row_pad=16)

    def test_scalar_knobs_default_off_and_reject_non_bool(self):
        from rocke.core.ir_serialize import serialize

        for base in (
            self._GRID,
            dict(self._GRID, persistent=True, num_persistent=16),
            self._WIDE,
        ):
            default = self._spec(base)
            self.assertFalse(default.scalar_dma_offset)
            self.assertFalse(default.scalar_mask_key)
            explicit_off = self._spec(
                base, scalar_dma_offset=False, scalar_mask_key=False
            )
            self.assertEqual(default.kernel_name(), explicit_off.kernel_name())
            self.assertEqual(
                serialize(self._build(default)),
                serialize(self._build(explicit_off)),
            )
            self.assertEqual(self._lower(default), self._lower(explicit_off))
        for name in ("scalar_dma_offset", "scalar_mask_key"):
            for bad in (1, 0, "true", "false", None):
                with self.subTest(**{name: bad}):
                    with self.assertRaises(ValueError):
                        self._spec(self._GRID, **{name: bad})

    def test_scalar_dma_offset_reaches_grid_and_persistent_d64_d128(self):
        from rocke.core.verify import verify

        def _walk(region):
            for op in region.ops:
                yield op
                for inner in op.regions:
                    yield from _walk(inner)

        def _wave_readfirstlanes(kernel):
            count = 0
            for op in _walk(kernel.body):
                if op.name != "tile.readfirstlane":
                    continue
                src = op.operands[0].op
                if (
                    src is not None
                    and src.name == "arith.div"
                    and src.operands[0].op is not None
                    and src.operands[0].op.name == "gpu.thread_id"
                    and src.operands[1].op is not None
                    and src.operands[1].op.name == "arith.constant"
                    and src.operands[1].op.attrs["value"] == 64
                ):
                    count += 1
            return count

        for persistent in (False, True):
            for head_size in (64, 128):
                base = dict(self._GRID, head_size=head_size)
                if persistent:
                    base.update(persistent=True, num_persistent=16)
                with self.subTest(persistent=persistent, head_size=head_size):
                    off = self._spec(base)
                    on = self._spec(base, scalar_dma_offset=True)
                    on_kernel = self._build(on)
                    self.assertEqual(verify(on_kernel), [])
                    # The default body reads its strides and takes its own scalar
                    # wave index, so only the scalar body's count is pinned.
                    self.assertGreater(_wave_readfirstlanes(on_kernel), 0)
                    off_ir = self._lower(off)
                    on_ir = self._lower(on)
                    self.assertNotEqual(
                        on_ir.replace(on.kernel_name(), off.kernel_name()),
                        off_ir,
                    )
                    self.assertGreater(
                        on_ir.count("call i32 @llvm.amdgcn.readfirstlane.i32"),
                        1,
                    )
                    # scalar_dma_offset rebases a per-wave buffer descriptor
                    # (base += soff, num_records clamped) and keeps soffset=0 so
                    # gfx950 raw MUBUF bounds checking stays active.
                    self.assertIn("raw.ptr.buffer.load.lds", on_ir)
                    self.assertEqual(
                        off_ir.count("i32 0, i32 0, i32 0)"),
                        on_ir.count("i32 0, i32 0, i32 0)"),
                    )
                    self.assertGreater(
                        on_ir.count("llvm.amdgcn.make.buffer.rsrc"),
                        off_ir.count("llvm.amdgcn.make.buffer.rsrc"),
                    )
                    self.assertIn("getelementptr i8, ptr addrspace(1)", on_ir)

        # Incompatible loaders must be rejected at spec construction rather than
        # silently ignored.
        incompatible = (
            (
                "paged",
                dict(self._GRID, paged=True, block_size=16, num_kv_blocks=64),
                "paged=True",
            ),
            ("wide_lds_dma", self._WIDE, "wide_lds_dma=True"),
            ("fp8e4m3", dict(self._GRID, kv_storage_dtype="fp8e4m3"), "fp8e4m3"),
        )
        for label, base, needle in incompatible:
            with self.subTest(incompatible=label):
                with self.assertRaisesRegex(ValueError, needle):
                    self._spec(base, scalar_dma_offset=True)

    def test_scalar_dma_offset_prefetch_headroom_preflight(self):
        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec,
            supports_attention_dense,
        )

        # Exact prefetch headroom boundary for D=64, Hkv=1, bf16 (128 B/row),
        # block_n=64 => 2*block_n = 128 rows headroom.
        # 16_777_088 + 128 = 16_777_216 = 2^31 / 128 -> refused;
        # 16_777_024 + 128 = 16_777_152 < 16_777_216 -> admitted.
        for skv, ragged, expect_on_ok in (
            (16_777_024, False, True),
            (16_777_088, False, False),
            (16_777_152, False, False),
            (16_777_215, True, False),
        ):
            spec_on = Gfx950AttentionDenseSpec(
                batch=1,
                seqlen_q=128,
                seqlen_kv=skv,
                num_query_heads=1,
                num_kv_heads=1,
                head_size=64,
                block_m=128,
                block_n=64,
                dtype="bf16",
                causal=False,
                ragged=ragged,
                scalar_dma_offset=True,
            )
            ok, reason = supports_attention_dense(spec_on)
            if expect_on_ok:
                self.assertTrue(ok, reason)
            else:
                self.assertFalse(ok)
                self.assertIn("scalar_dma_offset", reason)
            spec_off = Gfx950AttentionDenseSpec(
                batch=1,
                seqlen_q=128,
                seqlen_kv=skv,
                num_query_heads=1,
                num_kv_heads=1,
                head_size=64,
                block_m=128,
                block_n=64,
                dtype="bf16",
                causal=False,
                ragged=ragged,
                scalar_dma_offset=False,
            )
            ok_off, _ = supports_attention_dense(spec_off)
            self.assertTrue(ok_off)

    def test_scalar_mask_key_covers_causal_window_and_ragged_kbound(self):
        from rocke.core.verify import verify

        cases = (
            ("grid_window_right", dict(self._GRID, sliding_window=128, right_bound=64)),
            (
                "grid_ragged_kbound",
                dict(
                    self._GRID,
                    seqlen_q=500,
                    seqlen_kv=500,
                    ragged=True,
                    causal=False,
                ),
            ),
            (
                "persist_window",
                dict(
                    self._GRID,
                    persistent=True,
                    num_persistent=16,
                    sliding_window=128,
                ),
            ),
            (
                "persist_ragged_kbound",
                dict(
                    self._GRID,
                    persistent=True,
                    num_persistent=16,
                    seqlen_q=500,
                    seqlen_kv=500,
                    ragged=True,
                    causal=False,
                ),
            ),
        )
        for label, base in cases:
            with self.subTest(case=label):
                off = self._spec(base)
                on = self._spec(base, scalar_mask_key=True)
                on_kernel = self._build(on)
                self.assertEqual(verify(on_kernel), [])
                off_ir = self._lower(off)
                on_ir = self._lower(on)
                self.assertNotEqual(
                    on_ir.replace(on.kernel_name(), off.kernel_name()),
                    off_ir,
                )

    def test_scalar_dma_offset_ir_byte_offsets_match_default(self):
        """Evaluate emitted IR address expressions for every K/V async DMA load
        and prove flag-on (slab offset + base_offset + voff + soff) reads the
        byte flag-off reads (slab offset + voff + soff; a body that reads its
        strides moves K and V to their slab, a packed one does not) and clamps
        the flag-off resource's extent (the slab's, or the packed K/V extent)
        minus its base offset, across D=64/128, grid/persistent, and
        runtime/baked-shape modes."""
        from kernels.gfx950.attention_dense import attention_dense_runtime_args

        def _walk(region):
            for op in region.ops:
                yield op
                for inner in op.regions:
                    yield from _walk(inner)

        def _eval_int(val, env):
            if id(val) in env:
                return env[id(val)]
            if val.name in env:
                return env[val.name]
            op = val.op
            if op is None:
                raise AssertionError(f"unbound IR parameter {val.name}")
            name = op.name
            if name == "arith.constant":
                res = int(op.attrs["value"])
            elif name == "gpu.thread_id":
                res = env["tid"]
            elif name == "gpu.block_id":
                res = env[f"bid_{op.attrs['axis']}"]
            elif name == "tile.lane_id":
                res = env["tid"] % 64
            elif name in ("arith.zext", "tile.readfirstlane", "tile.pin_sgpr"):
                res = _eval_int(op.operands[0], env)
            elif name == "arith.add":
                res = _eval_int(op.operands[0], env) + _eval_int(op.operands[1], env)
            elif name == "arith.sub":
                res = _eval_int(op.operands[0], env) - _eval_int(op.operands[1], env)
            elif name == "arith.mul":
                res = _eval_int(op.operands[0], env) * _eval_int(op.operands[1], env)
            elif name == "arith.div":
                a, c = _eval_int(op.operands[0], env), _eval_int(op.operands[1], env)
                res = int(a / c)  # C/LLVM sdiv truncates toward zero
            elif name == "arith.mod":
                a, c = _eval_int(op.operands[0], env), _eval_int(op.operands[1], env)
                res = a - int(a / c) * c
            elif name == "arith.shl":
                res = _eval_int(op.operands[0], env) << _eval_int(op.operands[1], env)
            elif name == "arith.lshr":
                a = _eval_int(op.operands[0], env) & 0xFFFFFFFF
                res = a >> _eval_int(op.operands[1], env)
            elif name == "arith.umul_hi_i32":
                a = _eval_int(op.operands[0], env) & 0xFFFFFFFF
                c = _eval_int(op.operands[1], env) & 0xFFFFFFFF
                res = (a * c) >> 32
            elif name == "arith.smax":
                res = max(
                    _eval_int(op.operands[0], env), _eval_int(op.operands[1], env)
                )
            elif name == "arith.cmp":
                a, c = _eval_int(op.operands[0], env), _eval_int(op.operands[1], env)
                pred = op.attrs["pred"]
                if pred == "lt":
                    res = int(a < c)
                elif pred == "le":
                    res = int(a <= c)
                elif pred == "gt":
                    res = int(a > c)
                elif pred == "ge":
                    res = int(a >= c)
                elif pred == "eq":
                    res = int(a == c)
                else:
                    raise AssertionError(f"unexpected cmp pred {pred}")
            elif name == "arith.select":
                cond = _eval_int(op.operands[0], env)
                res = (
                    _eval_int(op.operands[1], env)
                    if cond
                    else _eval_int(op.operands[2], env)
                )
            elif name == "tile.smem_ptr_add":
                res = _eval_int(op.operands[1], env)
            elif name == "scf.for":
                # Bind loop IV / iter_args directly via env[id(val)] below.
                raise AssertionError(f"unbound scf.for value {val.name}")
            else:
                raise AssertionError(f"unexpected IR op in DMA address chain: {name}")
            env[id(val)] = res
            return res

        def _bind_loop_ivs(kernel, env, iv_values):
            idx = 0
            for op in _walk(kernel.body):
                if op.name == "scf.for":
                    env[op.attrs["iv"]] = iv_values[idx % len(iv_values)]
                    idx += 1
                    for arg in op.attrs.get("iter_args", ()):
                        # Buffer-index iter_args alternate 0/1; pin deterministically.
                        env[arg["name"]] = 1

        cases = (
            ("grid_d64", dict(self._GRID, head_size=64)),
            ("grid_d128", dict(self._GRID, head_size=128)),
            (
                "persist_d64",
                dict(self._GRID, head_size=64, persistent=True, num_persistent=16),
            ),
            (
                "persist_d128",
                dict(self._GRID, head_size=128, persistent=True, num_persistent=16),
            ),
            (
                "persist_ragged_d128",
                dict(
                    self._GRID,
                    seqlen_q=500,
                    seqlen_kv=500,
                    ragged=True,
                    causal=False,
                    persistent=True,
                    num_persistent=16,
                ),
            ),
        )
        for label, base in cases:
            with self.subTest(case=label):
                spec_base = {**base, "batch": 2}
                off_spec = self._spec(spec_base, scalar_dma_offset=False)
                on_spec = self._spec(spec_base, scalar_dma_offset=True)
                off_k = self._build(off_spec)
                on_k = self._build(on_spec)
                off_loads = [
                    op
                    for op in _walk(off_k.body)
                    if op.name == "tile.async_buffer_load_lds_addr"
                ]
                on_loads = [
                    op
                    for op in _walk(on_k.body)
                    if op.name == "tile.async_buffer_load_lds_addr"
                ]
                self.assertEqual(len(on_loads), len(off_loads))
                self.assertGreater(len(on_loads), 0)

                rt_args = attention_dense_runtime_args(off_spec)
                base_params = {f"%{k}": int(v) for k, v in rt_args.items()}
                for wave in (0, 1, 3):
                    for lane in (0, 1, 31, 32, 63):
                        tid = wave * 64 + lane
                        for bid_x, bid_y, bid_z, ivs in (
                            (0, 0, 0, (0, 1)),
                            (1, 3, 1, (2, 3)),
                        ):
                            off_env = {
                                **base_params,
                                "tid": tid,
                                "bid_x": bid_x,
                                "bid_y": bid_y,
                                "bid_z": bid_z,
                            }
                            on_env = dict(off_env)
                            _bind_loop_ivs(off_k, off_env, ivs)
                            _bind_loop_ivs(on_k, on_env, ivs)

                            for off_ld, on_ld in zip(off_loads, on_loads):
                                off_rsrc = off_ld.operands[0].op
                                on_rsrc = on_ld.operands[0].op
                                self.assertEqual(off_rsrc.name, "tile.buffer_rsrc")
                                self.assertEqual(on_rsrc.name, "tile.buffer_rsrc")
                                on_ptr_op = on_rsrc.operands[0].op
                                self.assertEqual(
                                    on_ptr_op.name, "tile.global_ptr_offset"
                                )

                                # A body that reads its strides moves the K/V
                                # pointer to its slab; a packed one addresses it
                                # directly. Both forms move it alike.
                                def _unslab(ptr, env):
                                    if (
                                        ptr.op is not None
                                        and ptr.op.name == "tile.global_ptr_add"
                                    ):
                                        return ptr.op.operands[0], _eval_int(
                                            ptr.op.operands[1], env
                                        )
                                    return ptr, 0

                                off_ptr, off_slab = _unslab(
                                    off_rsrc.operands[0], off_env
                                )
                                on_ptr, on_slab = _unslab(on_ptr_op.operands[0], on_env)
                                self.assertEqual(on_ptr.name, off_ptr.name)
                                self.assertEqual(on_slab, off_slab)

                                off_lds = _eval_int(off_ld.operands[1], off_env)
                                on_lds = _eval_int(on_ld.operands[1], on_env)
                                self.assertEqual(on_lds, off_lds)

                                off_byte = (
                                    off_slab
                                    + _eval_int(off_ld.operands[2], off_env)
                                    + _eval_int(off_ld.operands[3], off_env)
                                )
                                on_base_off = _eval_int(on_ptr_op.operands[1], on_env)
                                on_voff = _eval_int(on_ld.operands[2], on_env)
                                on_soff = _eval_int(on_ld.operands[3], on_env)
                                self.assertEqual(on_soff, 0)
                                self.assertEqual(
                                    on_slab + on_base_off + on_voff, off_byte
                                )

                                off_bound = _eval_int(off_rsrc.operands[1], off_env)
                                on_bound = _eval_int(on_rsrc.operands[1], on_env)
                                self.assertEqual(
                                    on_bound, max(off_bound - on_base_off, 0)
                                )


# ---------------------------------------------------------------------
# AttentionDenseSpec — runtime-shape cache-key/IR collision guard
# ---------------------------------------------------------------------


class TestAttentionDenseRuntimeShapeCollision(unittest.TestCase):
    """The cache key and the emitted IR must partition specs identically.

    ``attention_dense_cache_key`` drops every field named by
    ``runtime_param_fields``, so on the aligned dense path batch/seqlen_q/
    seqlen_kv no longer split cache identity: one binary serves every shape and
    the three values arrive as kernel arguments. That is only sound while the
    builder actually ignores those fields at codegen. The day someone adds a
    shape-dependent branch to ``build_attention_dense`` on the runtime path --
    a baked trip count, a specialized epilogue for short sequences, a buffer
    bound computed from ``batch`` -- the key stops distinguishing two configs
    whose IR differs, and ``_DENSE_LAUNCHER_CACHE`` starts serving the
    first-compiled binary for the wrong shape. Silently, with plausible-looking
    numerics, because a kernel built for seqlen_kv=512 run at 8192 reads
    garbage rather than crashing.

    ``TestAttentionDenseWavesPerEu.test_waves_per_eu_cache_key_isolation``
    covers the key half of that relation. This class covers the IR half, in
    both directions:

    - same key => same IR (the guard: shape fields must not reach codegen);
    - different key => different IR (the control, on a baked path, so a builder
      that ignored shape universally could not make the guard pass vacuously).

    No GPU and no comgr -- the artifact rocke owns here is the IR text.
    """

    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )

    # Deliberately far apart in every dimension and across the block_m/block_n
    # tiling boundaries, so a builder that baked *any* shape-derived constant
    # (trip counts, partial-tile predicates, buffer extents) shows a hash split.
    _SHAPES = ((1, 512, 512), (8, 2048, 2048), (64, 4096, 8192))

    @staticmethod
    def _ir_sha(spec):
        import hashlib

        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx950.attention_dense import build_attention_dense

        kernel = build_attention_dense(spec, arch="gfx950")
        return hashlib.sha256(
            lower_kernel_to_llvm(kernel, arch="gfx950").encode()
        ).hexdigest()

    def test_runtime_shape_specs_sharing_a_key_lower_to_identical_ir(self):
        """Shapes that collapse to one cache key must emit one kernel, for every
        nonpersist decode (a reversed order must read NQB from the param)."""
        from kernels.common.attention_dense_decode import NONPERSIST_DECODES

        for decode in ("auto", *NONPERSIST_DECODES):
            with self.subTest(nonpersist_decode=decode):
                self._check_runtime_shape_collision(nonpersist_decode=decode)

    def _check_runtime_shape_collision(self, **over):
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        for sliding_window in (0, 128):
            with self.subTest(sliding_window=sliding_window):
                base = AttentionDenseSpec(
                    **self._BASE_KWARGS, sliding_window=sliding_window, **over
                )
                self.assertTrue(
                    base.runtime_shape,
                    "test setup error: the base spec is not on the runtime-shape path",
                )

                keys, irs = {}, {}
                for shape in self._SHAPES:
                    with self.subTest(shape=shape):
                        b, sq, sk = shape
                        spec = replace(base, batch=b, seqlen_q=sq, seqlen_kv=sk)
                        keys[shape] = attention_dense_cache_key(spec, arch="gfx950")
                        irs[shape] = self._ir_sha(spec)
                        self.assertEqual(
                            spec.kernel_name(),
                            base.kernel_name(),
                            "symbol name carries shape on the runtime path",
                        )

                # Precondition: this is the collision the key deliberately creates.
                self.assertEqual(
                    len(set(keys.values())),
                    1,
                    f"runtime-shape specs did not share one cache key: {self._SHAPES}",
                )
                # The property under test: the collision is safe only if the IR agrees.
                self.assertEqual(
                    len(set(irs.values())),
                    1,
                    "specs sharing ONE cache key lowered to DIFFERENT IR "
                    + repr({s: irs[s][:12] for s in self._SHAPES})
                    + " -- a shape field reached codegen on the runtime path, so "
                    "_DENSE_LAUNCHER_CACHE will serve the first-compiled binary for "
                    "every other shape. Either stop baking that field, or drop it from "
                    "AttentionDenseSpec.runtime_param_fields so it splits the key again.",
                )

    def test_shape_dependent_auto_order_splits_the_key(self):
        """The auto non-persistent order reads batch/seqlen (hq_minor_swz for
        large causal MHA), so runtime-shape specs that resolve to different
        orders must not share a key; the same order still shares one kernel."""
        from dataclasses import replace

        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        base = AttentionDenseSpec(**{**self._BASE_KWARGS, "num_kv_heads": 32})
        small = replace(base, batch=1, seqlen_q=512, seqlen_kv=512)
        large = replace(base, batch=16, seqlen_q=4096, seqlen_kv=4096)
        larger = replace(base, batch=32, seqlen_q=4096, seqlen_kv=4096)
        self.assertTrue(small.runtime_shape and large.runtime_shape)
        self.assertNotEqual(
            small.resolved_nonpersist_decode, large.resolved_nonpersist_decode
        )
        self.assertEqual(
            large.resolved_nonpersist_decode, larger.resolved_nonpersist_decode
        )

        def key(spec):
            return attention_dense_cache_key(spec, arch="gfx950")

        self.assertNotEqual(key(small), key(large))
        self.assertEqual(key(large), key(larger))
        self.assertEqual(large.kernel_name(), larger.kernel_name())
        self.assertEqual(self._ir_sha(large), self._ir_sha(larger))

    def test_runtime_heads_share_one_key_and_ir(self):
        """Head configs that resolve to one block order must emit one kernel.

        The head-count twin of the shape test above: on the runtime path the GQA
        ratio, the token strides (Hq*D / Hkv*D), the K/V buffer-resource byte extent
        and the block-order decode's head digits are all computed from kernargs, so
        head configs on the same order share one key, IR and name. A single baked
        head-derived constant splits the IR under one key, so _DENSE_LAUNCHER_CACHE
        would serve the first-compiled config's strides to every other head config.

        The resolved order is part of the key (auto picks it partly from the head
        counts), so configs are grouped by it and checked within each group, for
        auto and every explicit order. An order that rejects a head config (e.g.
        hq_minor_swz needs Hq a multiple of the XCD count) skips that config.
        Covers GQA 16, non-pow2 GQA 5 and 7, and MHA.
        """
        from kernels.common.attention_dense_decode import NONPERSIST_DECODES
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        heads = ((128, 8), (40, 8), (28, 4), (32, 32), (64, 64))
        for decode in ("auto", *NONPERSIST_DECODES):
            for sliding_window in (0, 128):
                with self.subTest(
                    nonpersist_decode=decode, sliding_window=sliding_window
                ):
                    groups = {}
                    for hq, hkv in heads:
                        try:
                            spec = AttentionDenseSpec(
                                **{
                                    **self._BASE_KWARGS,
                                    "num_query_heads": hq,
                                    "num_kv_heads": hkv,
                                },
                                sliding_window=sliding_window,
                                nonpersist_decode=decode,
                            )
                        except ValueError:
                            continue
                        self.assertTrue(spec.runtime_shape)
                        groups.setdefault(spec.resolved_nonpersist_decode, []).append(
                            spec
                        )
                    # Anti-vacuity: some order must hold several head configs.
                    self.assertGreater(max(len(g) for g in groups.values()), 1)
                    for order, specs in groups.items():
                        keys = {
                            attention_dense_cache_key(s, arch="gfx950") for s in specs
                        }
                        irs = {self._ir_sha(s) for s in specs}
                        names = {s.kernel_name() for s in specs}
                        self.assertEqual(
                            len(keys), 1, f"{order}: head configs split the key"
                        )
                        self.assertEqual(
                            len(irs),
                            1,
                            f"{order}: head configs sharing ONE cache key lowered to "
                            "DIFFERENT IR -- a head-derived constant (a token stride, "
                            "the K/V buffer byte extent or a decode head digit) "
                            "reached codegen on the runtime path",
                        )
                        self.assertEqual(
                            len(names), 1, f"{order}: one key, several names: {names}"
                        )
                        self.assertNotRegex(names.pop(), r"_(hq|kv)\d+")

    def test_baked_shape_specs_split_both_key_and_ir(self):
        """Control: off the runtime path, each shape keeps its own key and IR.

        Without this, a builder that ignored batch/seqlen_q/seqlen_kv entirely
        -- emitting one kernel that is wrong everywhere -- would satisfy the
        guard above. The ragged persistent body still bakes the shape (persistent
        alone is on the runtime path now); a single qb_major workgroup is valid for
        every shape. Ragged is self-attention only, so the cohort keeps Sq == Skv.
        """
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        # The cohort only needs three DISTINCT shapes; the sizes are incidental.
        # Batch is capped at 32 because a ragged Q is bounded in bytes, and
        # (64, 4096, 4096) at Hq=32 D=128 lands on exactly 2**31 B.
        shapes = ((1, 512, 512), (8, 2048, 2048), (32, 4096, 4096))
        base = AttentionDenseSpec(
            **self._BASE_KWARGS,
            persistent=True,
            ragged=True,
            num_persistent=1,
            persist_decode="qb_major",
        )
        self.assertFalse(
            base.runtime_shape,
            "test setup error: ragged persistent no longer leaves the runtime path",
        )
        self.assertEqual(base.runtime_param_fields, ())

        keys, irs = {}, {}
        for shape in shapes:
            with self.subTest(shape=shape):
                b, sq, sk = shape
                spec = replace(base, batch=b, seqlen_q=sq, seqlen_kv=sk)
                keys[shape] = attention_dense_cache_key(spec, arch="gfx950")
                irs[shape] = self._ir_sha(spec)

        self.assertEqual(
            len(set(keys.values())),
            len(shapes),
            "baked-shape specs shared a cache key; shape must split identity "
            "when it is not a runtime kernel argument",
        )
        self.assertEqual(
            len(set(irs.values())),
            len(shapes),
            "baked-shape specs lowered to identical IR; the builder is "
            "ignoring shape on a path that bakes it, so the guard test above "
            "would pass vacuously",
        )


class TestAttentionDenseGfx950PersistentRuntimeShape(unittest.TestCase):
    """The gfx950 persistent body on the runtime-shape path, as gfx942's.

    The work count and KV trip count come from the shape kernargs, the work decode
    divides through host-computed fast-division pairs, and every address and extent
    is computed at launch, so one binary per decode order serves every batch,
    sequence length and head count. What stays baked (``num_persistent``, the
    decode order, the tile) must still split identity. Ragged persistent and the
    ``gqa_pair`` orders bake the shape by design and stay off the path.
    """

    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )
    _RUNTIME_FIELDS = (
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
    )
    _ABI_HEAD = ("q_ptr", "k_ptr", "v_ptr", "o_ptr", "scale")
    # (batch, Sq, Skv), (Hq, Hkv): far apart in every dimension, across tile
    # boundaries, GQA ratios and a cross-length pair, so any baked shape or head
    # term shows a split. hq_minor_swz swizzles query heads and needs MHA.
    _PROBLEMS = (
        ((1, 512, 512), (32, 8)),
        ((8, 2048, 2048), (40, 8)),
        ((64, 4096, 8192), (28, 4)),
        ((2, 1024, 1024), (64, 16)),
    )
    _MHA_PROBLEMS = (
        ((1, 512, 512), (16, 16)),
        ((8, 2048, 2048), (32, 32)),
        ((2, 1024, 1024), (64, 64)),
    )
    # Pinned so ``auto`` cannot resolve differently per problem (that axis is
    # test_auto_persist_decode_keys_on_the_resolved_order).
    _DECODES = {
        "bt_hkv_minor": dict(persist_decode="bt_hkv_minor"),
        "hkv_major": dict(persist_decode="hkv_major"),
        "hq_minor_swz": dict(persist_decode="hq_minor_swz"),
        "qb_major": dict(persist_decode="qb_major"),
        "qb_major_intl": dict(persist_decode="qb_major", interleave=True),
    }
    _FEATURES = {
        "sliding_window": dict(sliding_window=128),
        "lse": dict(emit_lse=True),
        "sinks": dict(use_sinks=True),
        "wide_dma": dict(wide_lds_dma=True),
    }
    _SHAPE_TOKEN_RE = r"_(b|hq|kv)\d+|sq\d+|sk\d+"

    def _spec(self, **kw):
        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec,
            supports_attention_dense,
        )

        spec = Gfx950AttentionDenseSpec(**kw)
        ok, why = supports_attention_dense(spec, arch="gfx950")
        self.assertTrue(ok, f"test setup error: spec out of scope: {why}")
        return spec

    def _persist(self, **kw):
        return self._spec(
            **{**self._BASE_KWARGS, "persistent": True, "num_persistent": 64, **kw}
        )

    @staticmethod
    def _ir(spec):
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx950.attention_dense import build_attention_dense

        return lower_kernel_to_llvm(
            build_attention_dense(spec, arch="gfx950"), arch="gfx950"
        )

    def _one_artifact(self, label, specs, problems=None):
        """Every spec shares one (key, IR, name), the name carries no shape token,
        the grid is the fixed ``num_persistent``, and the kernarg values still track
        the problem (``problems`` distinct ones, default one per spec). Returns the
        shared artifact."""
        import hashlib
        import re

        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import (
            attention_dense_grid,
            attention_dense_runtime_args,
        )

        arts, launch = set(), set()
        for spec in specs:
            self.assertTrue(spec.runtime_shape, label)
            self.assertEqual(spec.runtime_param_fields, self._RUNTIME_FIELDS, label)
            self.assertEqual(attention_dense_grid(spec), (spec.num_persistent, 1, 1))
            launch.add(tuple(attention_dense_runtime_args(spec).items()))
            arts.add(
                (
                    attention_dense_cache_key(spec, arch="gfx950"),
                    hashlib.sha256(self._ir(spec).encode()).hexdigest(),
                    spec.kernel_name(),
                )
            )
        self.assertEqual(
            len(arts),
            1,
            f"{label}: persistent specs did not collapse to one (key, IR, name): "
            f"{len(arts)} distinct -- a shape or head term reached the body or name",
        )
        self.assertEqual(
            len(launch),
            len(specs) if problems is None else problems,
            f"{label}: kernargs stopped tracking the problem",
        )
        (art,) = arts
        self.assertIsNone(
            re.search(self._SHAPE_TOKEN_RE, art[2]),
            f"{label}: name carries a shape token: {art[2]}",
        )
        return art

    def _problem_specs(self, problems, **kw):
        return [
            self._persist(
                **kw,
                batch=bt,
                seqlen_q=sq,
                seqlen_kv=sk,
                num_query_heads=hq,
                num_kv_heads=hkv,
            )
            for (bt, sq, sk), (hq, hkv) in problems
        ]

    def test_every_decode_order_serves_every_shape_and_head_count(self):
        """One (key, IR, name) per pinned order across shapes and head counts, and
        the orders split from each other: the order is baked into the decode."""
        by_order = {}
        for order, kw in self._DECODES.items():
            problems = self._MHA_PROBLEMS if order == "hq_minor_swz" else self._PROBLEMS
            with self.subTest(order=order):
                by_order[order] = self._one_artifact(
                    order, self._problem_specs(problems, **kw)
                )
        for i, part in enumerate(("cache key", "IR", "kernel name")):
            self.assertEqual(
                len({a[i] for a in by_order.values()}),
                len(by_order),
                f"persistent decode orders share a {part}",
            )

    def test_features_serve_every_shape_and_head_count(self):
        """Sliding window, LSE, sinks and wide DMA ride the same path."""
        for feature, kw in self._FEATURES.items():
            with self.subTest(feature=feature):
                self._one_artifact(
                    feature,
                    self._problem_specs(
                        self._PROBLEMS, persist_decode="qb_major", **kw
                    ),
                )

    def test_auto_persist_decode_keys_on_the_resolved_order(self):
        """``auto`` resolves from the shape and the shape is not in the key, so the
        key carries the resolved order: shapes resolving to different orders split
        (key, IR, name), shapes resolving to one order share them with the pinned
        order."""
        from dataclasses import replace

        base = self._persist()
        self.assertEqual(base.persist_decode, "auto")
        # Batch below the XCD count: bt_hkv_minor. Else hkv_major iff
        # gqa*nqb*B >= 2*NP.
        shapes = {
            "bt_hkv_minor": ((1, 512, 512), (2, 1024, 1024)),
            "hkv_major": ((8, 2048, 2048), (16, 1024, 1024)),
        }
        by_order = {}
        for order, order_shapes in shapes.items():
            specs = []
            for bt, sq, sk in order_shapes:
                spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk)
                self.assertEqual(
                    spec.resolved_persist_decode,
                    order,
                    "test setup error: the auto policy moved",
                )
                specs += [spec, replace(spec, persist_decode=order)]
            with self.subTest(order=order):
                by_order[order] = self._one_artifact(
                    f"auto->{order}", specs, problems=len(order_shapes)
                )
        for i, part in enumerate(("cache key", "IR", "kernel name")):
            self.assertNotEqual(
                by_order["bt_hkv_minor"][i],
                by_order["hkv_major"][i],
                f"auto resolving to different orders shares one {part}",
            )

    def test_body_reads_every_kernarg(self):
        """Anti-vacuity: each declared runtime kernarg is read by the body, so a
        builder that ignored the shape (one kernel, wrong everywhere) cannot pass
        the collapse checks above."""
        arms = {
            **self._DECODES,
            **{
                f: dict(persist_decode="qb_major", **kw)
                for f, kw in self._FEATURES.items()
            },
        }
        for arm, kw in arms.items():
            with self.subTest(arm=arm):
                spec = self._persist(
                    **kw,
                    **(
                        dict(num_query_heads=32, num_kv_heads=32)
                        if arm == "hq_minor_swz"
                        else {}
                    ),
                )
                lines = self._ir(spec).splitlines()
                (define,) = [ln for ln in lines if ln.startswith("define ")]
                body = "\n".join(ln for ln in lines if not ln.startswith("define "))
                for field in spec.runtime_kernarg_fields:
                    self.assertRegex(define, rf"\bi32 %{field}\b", f"{arm}: {field}")
                    self.assertRegex(
                        body,
                        rf"%{field}\b",
                        f"{arm}: kernarg {field!r} is declared but never read",
                    )

    def test_decode_has_no_runtime_operand_division(self):
        """The grid-stride decode divides through magic/shift kernargs. The one
        runtime-operand divide left is the prologue's ``gqa = Hq / Hkv``, once per
        CTA. Control: the grid body's per-CTA ``hkv = hq / gqa`` shows the probe
        can see a divide by a derived value."""
        import re

        def runtime_divisors(spec):
            return re.findall(
                r"= (?:s|u)(?:div|rem) i32 [^,\n]+, (%[\w.]+)", self._ir(spec)
            )

        grid = runtime_divisors(self._spec(**self._BASE_KWARGS))
        self.assertTrue(
            set(grid) - {"%num_kv_heads"},
            f"control: the grid body's runtime divide is not visible ({grid})",
        )
        for order, kw in self._DECODES.items():
            with self.subTest(order=order):
                heads = (
                    dict(num_query_heads=32, num_kv_heads=32)
                    if order == "hq_minor_swz"
                    else {}
                )
                self.assertEqual(
                    runtime_divisors(self._persist(**kw, **heads)),
                    ["%num_kv_heads"],
                    f"{order}: the work decode is back on software division",
                )

    # Non-pow2 divisors: B=3, gqa=40/8=5, nqb=1280/block_m, so every divisor needs
    # a real magic and some magic >= 2**31 (the two's-complement packing path).
    _FASTDIV_PROBE = dict(batch=3, seqlen_q=1280, seqlen_kv=1280, num_query_heads=40)

    def test_kernargs_append_the_decode_order_fastdiv_pairs(self):
        """ABI == ptrs + scale, the five shape i32s, then a magic/shift pair per
        divisor of the resolved order, then the 12 stride i32s, in the built
        kernel's param order; the values are ``calculate_magic_numbers`` of the
        divisors (and divide every work-item index exactly) and the packed
        ``[B, S, H, D]`` strides."""
        from kernels.common._attention_dense_strides import (
            DENSE_STRIDE_NAMES,
            packed_launch_strides,
        )
        from kernels.common.attention_dense_decode import PERSIST_DECODES
        from rocke.helpers.magic_division import calculate_magic_numbers
        from kernels.gfx950.attention_dense import (
            attention_dense_runtime_args,
            attention_dense_signature,
            build_attention_dense,
        )

        seen_negative = False
        for order in ("bt_hkv_minor", "hkv_major", "qb_major"):
            with self.subTest(order=order):
                spec = self._persist(**self._FASTDIV_PROBE, persist_decode=order)
                divisors = PERSIST_DECODES[order].fastdiv_divisors
                self.assertTrue(divisors)
                self.assertEqual(spec.fastdiv_divisors, divisors)
                pairs = [f"{d}_{p}" for d in divisors for p in ("magic", "shift")]
                fields = list(self._RUNTIME_FIELDS) + pairs
                self.assertEqual(list(spec.runtime_kernarg_fields), fields)
                # The strides are not shape kernargs of the spec: they follow them.
                abi = fields + list(DENSE_STRIDE_NAMES)
                head = len(self._ABI_HEAD)
                sig = attention_dense_signature(spec)
                self.assertEqual([a["name"] for a in sig], list(self._ABI_HEAD) + abi)
                params = build_attention_dense(spec, arch="gfx950").params[head:]
                self.assertEqual([p.name for p in params], abi)
                self.assertEqual([p.type.name for p in params], ["i32"] * len(abi))

                args = attention_dense_runtime_args(spec)
                self.assertEqual(list(args), abi)
                self.assertEqual(
                    {n: args[n] for n in DENSE_STRIDE_NAMES},
                    packed_launch_strides(spec),
                )
                nqb = spec.seqlen_q // spec.block_m
                value = {
                    "batch": spec.batch,
                    "num_query_heads": spec.num_query_heads,
                    "gqa": spec.num_queries_per_kv,
                    "nqb": nqb,
                }
                work = nqb * spec.num_query_heads * spec.batch
                for d in divisors:
                    magic, shift = args[f"{d}_magic"], args[f"{d}_shift"]
                    self.assertTrue(-(2**31) <= magic < 2**31, f"{d}: magic not i32")
                    seen_negative |= magic < 0
                    self.assertEqual(
                        (magic & 0xFFFFFFFF, shift), calculate_magic_numbers(value[d])
                    )
                    m = magic & 0xFFFFFFFF
                    for n in [*range(work), 2**30 - 1]:
                        self.assertEqual(
                            (((n * m) >> 32) + n) >> shift,
                            n // value[d],
                            f"{d}={value[d]}: fast division wrong at n={n}",
                        )
        self.assertTrue(
            seen_negative, "test setup error: the i32 packing path is not exercised"
        )

    def test_runtime_args_reject_work_count_past_fastdiv_limit(self):
        """The fast division is exact below 2**30: the launcher refuses a persistent
        launch whose work count W = nqb*Hq*B reaches it. The last valid W passes."""
        from dataclasses import replace
        from kernels.gfx950.attention_dense import attention_dense_runtime_args

        for order in ("bt_hkv_minor", "hkv_major", "qb_major"):
            with self.subTest(order=order):
                base = self._persist(
                    num_query_heads=1,
                    num_kv_heads=1,
                    num_persistent=1,
                    persist_decode=order,
                )
                # nqb = Hq = 1, so W == batch: a direct handle on the boundary.
                base = replace(base, seqlen_q=base.block_m, seqlen_kv=base.block_m)
                ok = attention_dense_runtime_args(replace(base, batch=2**30 - 1))
                self.assertEqual(ok["batch"], 2**30 - 1)
                with self.assertRaisesRegex(ValueError, r"2\*\*30"):
                    attention_dense_runtime_args(replace(base, batch=2**30))

    def test_ragged_and_gqa_pair_persistent_stay_baked(self):
        """Ragged persistent and the gqa_pair orders bake the shape by design: no
        shape kernargs, the shape and heads stay in the name, and each shape keeps
        its own key and IR."""
        import hashlib
        from dataclasses import replace

        from kernels.common._attention_dense_strides import (
            DENSE_STRIDE_NAMES,
            packed_launch_strides,
        )
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import (
            attention_dense_runtime_args,
            attention_dense_signature,
        )

        ragged = self._persist(
            seqlen_q=2000, seqlen_kv=2000, ragged=True, persist_decode="qb_major"
        )
        # gqa_pair's CTA count is a formula of the shape: NQB*Hkv*B.
        block_m = self._persist(seqlen_q=1024, seqlen_kv=1024).block_m
        gqa_pair = self._persist(
            seqlen_q=1024,
            seqlen_kv=1024,
            num_persistent=(1024 // block_m) * 8,
            persist_decode="gqa_pair",
        )
        for label, spec, other in (
            ("ragged", ragged, replace(ragged, seqlen_q=1000, seqlen_kv=1000)),
            ("gqa_pair", gqa_pair, None),
        ):
            with self.subTest(body=label):
                self.assertFalse(spec.runtime_shape)
                self.assertEqual(spec.runtime_param_fields, ())
                self.assertEqual(spec.fastdiv_divisors, ())
                # No shape kernargs: the only runtime args are the 12 packed strides.
                self.assertEqual(
                    attention_dense_runtime_args(spec), packed_launch_strides(spec)
                )
                self.assertEqual(
                    [a["name"] for a in attention_dense_signature(spec)],
                    list(self._ABI_HEAD) + list(DENSE_STRIDE_NAMES),
                )
                self.assertRegex(spec.kernel_name(), r"_hq\d+_kv\d+_.*sq\d+_sk\d+")
                if other is not None:
                    self.assertNotEqual(
                        attention_dense_cache_key(spec, arch="gfx950"),
                        attention_dense_cache_key(other, arch="gfx950"),
                    )
                    self.assertNotEqual(
                        hashlib.sha256(self._ir(spec).encode()).hexdigest(),
                        hashlib.sha256(self._ir(other).encode()).hexdigest(),
                    )


class TestAttentionDenseGfx942RuntimeShapeCollision(unittest.TestCase):
    """The gfx942 twin of :class:`TestAttentionDenseRuntimeShapeCollision`.

    Same property, same failure mode, different body -- and the gfx942 body is
    the one with an extra way to get it wrong. Its ``kernel_name()`` appends
    ``_b{batch}`` on top of the base name, so dropping batch from the cache key
    without dropping it from the symbol gives two specs that share ONE cache
    slot two DIFFERENT names -- which the ``assert art.kernel_name ==
    spec.kernel_name()`` in ``run_attention_dense_torch`` trips on the second
    shape served from the cache. The name assertion below covers that.

    Every gfx942 dense body the builder accepts is on the runtime path -- the
    default grid, ``sliding_window`` and ``persistent`` alike (``ragged`` /
    ``varlen`` / ``paged`` are rejected by ``supports_attention_dense``). The window,
    ``num_persistent`` and the resolved persistent decode order stay baked config
    values (``swa{W}`` / ``persist{N}`` / ``hkvmaj`` / ``intl`` in the name, cache-key
    fields); the shape does not. With no baked-shape gfx942 body left, the
    anti-vacuity control is :meth:`test_runtime_shape_body_reads_every_kernarg` (a
    builder that ignored the shape would leave its params unread); the baked-shape
    split control lives on gfx950, in
    :meth:`TestAttentionDenseRuntimeShapeCollision.test_baked_shape_specs_split_both_key_and_ir`.
    """

    # fp16 is arbitrary here -- every dtype takes the same runtime-shape cut now
    # that the exp2_fast policy reads compile-time config only.
    # test_bf16_d128_default_is_on_the_runtime_path covers the bf16 D128 config
    # that used to be excluded.
    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        block_n=64,
        causal=True,
        dtype="fp16",
    )

    # Far apart in every dimension and across the block_m/block_n tiling
    # boundaries -- and straddling the exp2_fast cut at 4096 -- so a baked trip
    # count, partial-tile predicate, buffer extent, or shape-dependent policy
    # shows a hash split.
    _SHAPES = ((1, 512, 512), (8, 2048, 2048), (64, 4096, 8192))

    # Every field the runtime-shape body reads from a kernel param, in kernarg order.
    _RUNTIME_FIELDS = (
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
    )

    @staticmethod
    def _spec(**kw):
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        return Gfx942AttentionDenseSpec(**kw)

    @staticmethod
    def _ir_sha(spec):
        import hashlib

        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx942.attention_dense import build_attention_dense

        kernel = build_attention_dense(spec, arch="gfx942")
        return hashlib.sha256(
            lower_kernel_to_llvm(kernel, arch="gfx942").encode()
        ).hexdigest()

    def test_runtime_shape_specs_sharing_a_key_lower_to_identical_ir(self):
        """Shapes that collapse to one cache key must emit one kernel -- and,
        on gfx942, one symbol name -- for every nonpersist decode (a reversed
        order must read NQB from the param)."""
        from kernels.common.attention_dense_decode import NONPERSIST_DECODES

        for decode in ("auto", *NONPERSIST_DECODES):
            with self.subTest(nonpersist_decode=decode):
                self._check_runtime_shape_collision(nonpersist_decode=decode)

    def _check_runtime_shape_collision(self, **over):
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        base = self._spec(**self._BASE_KWARGS, **over)
        self.assertTrue(
            base.runtime_shape,
            "test setup error: the base gfx942 spec is not on the runtime-shape path",
        )
        self.assertEqual(base.runtime_param_fields, self._RUNTIME_FIELDS)

        keys, irs, names = {}, {}, {}
        for shape in self._SHAPES:
            with self.subTest(shape=shape):
                bt, sq, sk = shape
                spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk)
                keys[shape] = attention_dense_cache_key(spec, arch="gfx942")
                irs[shape] = self._ir_sha(spec)
                names[shape] = spec.kernel_name()

        self.assertEqual(
            len(set(keys.values())),
            1,
            f"runtime-shape gfx942 specs did not share one cache key: {self._SHAPES}",
        )
        self.assertEqual(
            len(set(irs.values())),
            1,
            "gfx942 specs sharing ONE cache key lowered to DIFFERENT IR "
            + repr({s: irs[s][:12] for s in self._SHAPES})
            + " -- a shape field reached codegen on the runtime path, so "
            "_DENSE_LAUNCHER_CACHE will serve the first-compiled binary for "
            "every other shape.",
        )
        # gfx942-only: the b{batch} token must drop with the rest of the shape,
        # or run_attention_dense_torch's kernel-name assert fires on the second
        # shape served from the shared cache slot.
        self.assertEqual(
            len(set(names.values())),
            1,
            "gfx942 specs sharing ONE cache key produced DIFFERENT kernel names "
            + repr(sorted(set(names.values())))
            + " -- a shape token is still in kernel_name(), so the cached "
            "launcher's symbol will not match the second spec's name.",
        )
        for shape, name in names.items():
            for tok in (
                f"_b{shape[0]}",
                f"sq{shape[1]}",
                f"sk{shape[2]}",
                f"_hq{base.num_query_heads}",
                f"_kv{base.num_kv_heads}",
            ):
                self.assertNotIn(
                    tok,
                    name,
                    f"runtime-shape gfx942 name still carries {tok!r}: {name}",
                )

    def test_shape_dependent_auto_order_splits_the_key(self):
        """The auto non-persistent order reads batch/seqlen (hq_minor_swz for
        large causal MHA), so runtime-shape specs that resolve to different
        orders must not share a key; the same order still shares one kernel."""
        from dataclasses import replace

        from kernels.common.attention_dense_spec import attention_dense_cache_key

        base = self._spec(**{**self._BASE_KWARGS, "num_kv_heads": 32})
        small = replace(base, batch=1, seqlen_q=512, seqlen_kv=512)
        large = replace(base, batch=16, seqlen_q=4096, seqlen_kv=4096)
        larger = replace(base, batch=32, seqlen_q=4096, seqlen_kv=4096)
        self.assertTrue(small.runtime_shape and large.runtime_shape)
        self.assertNotEqual(
            small.resolved_nonpersist_decode, large.resolved_nonpersist_decode
        )
        self.assertEqual(
            large.resolved_nonpersist_decode, larger.resolved_nonpersist_decode
        )

        def key(spec):
            return attention_dense_cache_key(spec, arch="gfx942")

        self.assertNotEqual(key(small), key(large))
        self.assertEqual(key(large), key(larger))
        self.assertEqual(large.kernel_name(), larger.kernel_name())
        self.assertEqual(self._ir_sha(large), self._ir_sha(larger))

    def test_grid_still_varies_per_shape_under_one_cache_key(self):
        """One binary, but a fresh launch grid for every shape.

        The guard above deliberately collapses these specs onto ONE cache key and
        ONE kernel. That is only correct if the launch geometry is still recomputed
        per shape: the body derives its query block / query head / batch work item
        from ``block_id_{x,y,z}``, so a grid memoized alongside the launcher would
        leave the tail of the larger shapes uncomputed and over-launch the smaller
        ones. ``attention_dense_grid`` reads the spec, not the cache, and must
        therefore give a DISTINCT triple for each of ``_SHAPES``.
        """
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import attention_dense_grid

        base = self._spec(**self._BASE_KWARGS)
        self.assertTrue(
            base.runtime_shape,
            "test setup error: the base gfx942 spec is not on the runtime-shape path",
        )

        keys, grids = {}, {}
        for shape in self._SHAPES:
            with self.subTest(shape=shape):
                bt, sq, sk = shape
                spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk)
                keys[shape] = attention_dense_cache_key(spec, arch="gfx942")
                grids[shape] = attention_dense_grid(spec)

        self.assertEqual(
            len(set(keys.values())),
            1,
            f"test setup error: these shapes no longer share one cache key: {keys}",
        )
        self.assertEqual(
            len(set(grids.values())),
            len(self._SHAPES),
            "gfx942 runtime-shape specs sharing ONE cache key produced a repeated "
            "launch grid " + repr(grids) + " -- the grid stopped tracking the "
            "problem shape, so the single binary that cache slot serves is launched "
            "with the wrong CTA count for every shape but the first.",
        )

    # Persistent decode orders, pinned so ``auto`` cannot resolve differently per
    # shape (that axis is test_auto_persist_decode_keys_on_the_resolved_order).
    # num_persistent must not exceed the work space nqb*Hq*B of the SMALLEST shape
    # under test, or spec construction rejects it. Each maps to the name token its
    # order adds (qb_major adds none).
    _PERSIST_VARIANTS = {
        "bt_hkv_minor": (
            dict(persistent=True, num_persistent=64, persist_decode="bt_hkv_minor"),
            "_bthkvmin",
        ),
        "hkv_major": (
            dict(persistent=True, num_persistent=64, persist_decode="hkv_major"),
            "_hkvmaj",
        ),
        "hq_minor_swz": (
            dict(persistent=True, num_persistent=64, persist_decode="hq_minor_swz"),
            "_hqminswz",
        ),
        "qb_major": (
            dict(persistent=True, num_persistent=64, persist_decode="qb_major"),
            None,
        ),
        "qb_major_intl": (
            dict(
                persistent=True,
                num_persistent=64,
                persist_decode="qb_major",
                interleave=True,
            ),
            "_intl",
        ),
    }

    # A shape token in a gfx942 dense name: _b{B}, sq{Sq}, sk{Skv}, _hq{Hq}, _kv{Hkv}.
    # ``_b\d`` does not match ``_bn64`` / ``_bf16``.
    _SHAPE_TOKEN_RE = r"_(b|hq|kv)\d+|sq\d+|sk\d+"

    def test_persistent_shapes_share_one_key_ir_and_name(self):
        """The persistent grid rides the runtime path: one binary per decode order.

        Its work-item count and fold constants come from the params in the
        prologue, and the per-item decode divides through host-computed fast-
        division kernargs, so no shape term reaches the body. What stays baked --
        ``num_persistent`` and the decode order -- must still split the key, the IR
        and the name, or one cache slot would serve one decode body to the other.

        Shape still has to reach the launch: the persistent grid is a fixed
        ``num_persistent`` CTAs, so it is the kernarg values that must track the
        shape -- a launcher that memoized them with the binary would replay the
        first shape's work count and fast-division constants.
        """
        import re
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import (
            attention_dense_grid,
            attention_dense_runtime_args,
            supports_attention_dense,
        )

        by_variant = {}
        for variant, (kw, token) in self._PERSIST_VARIANTS.items():
            base = self._spec(**self._BASE_KWARGS, **kw)
            self.assertTrue(
                base.runtime_shape,
                f"{variant}: the persistent grid left the runtime-shape path",
            )
            self.assertEqual(base.runtime_param_fields, self._RUNTIME_FIELDS)
            arts, kernargs = set(), set()
            for bt, sq, sk in self._SHAPES:
                with self.subTest(variant=variant, shape=(bt, sq, sk)):
                    spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk)
                    ok, why = supports_attention_dense(spec, arch="gfx942")
                    self.assertTrue(ok, f"test setup error: spec out of scope: {why}")
                    self.assertEqual(
                        attention_dense_grid(spec), (spec.num_persistent, 1, 1)
                    )
                    kernargs.add(tuple(attention_dense_runtime_args(spec).items()))
                    arts.add(
                        (
                            attention_dense_cache_key(spec, arch="gfx942"),
                            self._ir_sha(spec),
                            spec.kernel_name(),
                        )
                    )
            self.assertEqual(
                len(arts),
                1,
                f"{variant}: persistent specs sharing one cache key did not collapse "
                f"to one (key, IR, name): {len(arts)} distinct -- a shape term "
                "reached the persistent body or its name",
            )
            self.assertEqual(
                len(kernargs),
                len(self._SHAPES),
                f"{variant}: the runtime kernargs stopped tracking the shape",
            )
            (by_variant[variant],) = arts
            name = by_variant[variant][2]
            self.assertIsNone(
                re.search(self._SHAPE_TOKEN_RE, name),
                f"{variant}: persistent gfx942 name still carries a shape token: "
                f"{name}",
            )
            self.assertIn(f"_persist{base.num_persistent}", name)
            for t in ("_hkvmaj", "_intl"):
                (self.assertIn if t == token else self.assertNotIn)(t, name)

        variants = list(by_variant)
        for i, part in enumerate(("cache key", "IR", "kernel name")):
            self.assertEqual(
                len({by_variant[v][i] for v in variants}),
                len(variants),
                f"persistent decode variants {variants} share a {part}; the decode "
                "order is baked into the work decode and must split identity",
            )

    def test_runtime_shape_body_reads_every_kernarg(self):
        """Anti-vacuity: every runtime kernarg is read by the body it is declared on.

        The collapse guards above are vacuous for a builder that ignored the shape
        entirely -- one kernel, wrong everywhere. On a baked path that showed up as
        IR that did not split per shape; with no baked gfx942 body left, the check
        is that each declared ``runtime_kernarg_fields`` param is actually used.
        The define-line match proves the probe can see the param names at all.

        The exceptions are per arm, and an exempt param must stay unread, so a body
        that starts reading one forces this map to follow. The one-item grid takes
        its batch index from the workgroup id and reads every tensor through its own
        (batch, head) slab (the stride parameters), so it never reads ``batch``. It
        reads ``seqlen_q`` only where something is sized by it: the query-block
        count of the ``bt_hkv_minor`` block order (``auto`` picks it for the causal
        default), the bottom-right diagonal offset, the LSE row index and the
        KV-segment store. The ``qb_minor`` arms pin the order that reads no
        query-block count, so the feature is the only reader there. The persistent
        grid reads both for its work count.
        """
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx942.attention_dense import build_attention_dense

        qb_minor = dict(nonpersist_decode="qb_minor")
        # arm -> (spec fields, the runtime kernargs its body does not read)
        arms = {
            "default": ({}, ("batch",)),
            "qb_minor": (qb_minor, ("batch", "seqlen_q")),
            "sliding_window": (dict(sliding_window=128), ("batch", "seqlen_q")),
            "bottom_right": (dict(qb_minor, causal_bottom_right=True), ("batch",)),
            "lse": (dict(qb_minor, emit_lse=True), ("batch",)),
            "kv_segments": (dict(qb_minor, kv_segments=2), ("batch",)),
            **{v: (kw, ()) for v, (kw, _) in self._PERSIST_VARIANTS.items()},
        }
        for arm, (kw, unread) in arms.items():
            with self.subTest(arm=arm):
                spec = self._spec(**self._BASE_KWARGS, **kw)
                self.assertTrue(spec.runtime_shape)
                ir = lower_kernel_to_llvm(
                    build_attention_dense(spec, arch="gfx942"), arch="gfx942"
                )
                lines = ir.splitlines()
                (define,) = [ln for ln in lines if ln.startswith("define ")]
                body = "\n".join(ln for ln in lines if not ln.startswith("define "))
                self.assertLessEqual(set(unread), set(spec.runtime_kernarg_fields))
                for field in spec.runtime_kernarg_fields:
                    self.assertRegex(
                        define,
                        rf"\bi32 %{field}\b",
                        f"{arm}: kernarg {field!r} is not declared under its name; "
                        "the use probe below cannot see it",
                    )
                    if field in unread:
                        self.assertNotRegex(
                            body,
                            rf"%{field}\b",
                            f"{arm}: kernarg {field!r} is now read; take it out of "
                            "this arm's exemptions",
                        )
                        continue
                    self.assertRegex(
                        body,
                        rf"%{field}\b",
                        f"{arm}: kernarg {field!r} is declared but never read -- the "
                        "body ignores it, so one binary is wrong for every value",
                    )

    def test_persistent_decode_has_no_runtime_operand_division(self):
        """The grid-stride decode divides through magic/shift kernargs, never sdiv.

        A plain divide by a runtime operand lowers to the backend's software integer
        division -- in every grid-stride iteration on the persistent grid. The one
        runtime-operand divide left is the prologue's ``gqa = Hq / Hkv``, once per
        CTA. Control: the default grid's per-CTA ``hkv = hq / gqa`` divides by a
        derived SSA value, so the probe is proven able to see such a divide.
        """
        import re

        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx942.attention_dense import build_attention_dense

        def runtime_divisors(spec):
            ir = lower_kernel_to_llvm(
                build_attention_dense(spec, arch="gfx942"), arch="gfx942"
            )
            return re.findall(r"= (?:s|u)(?:div|rem) i32 [^,\n]+, (%[\w.]+)", ir)

        default = runtime_divisors(self._spec(**self._BASE_KWARGS))
        self.assertIn("%num_kv_heads", default)
        self.assertTrue(
            set(default) - {"%num_kv_heads"},
            "control: the default grid's hkv = hq / gqa divide is not visible to "
            f"the probe ({default}); it cannot fire",
        )
        for variant, (kw, _) in self._PERSIST_VARIANTS.items():
            with self.subTest(variant=variant):
                divisors = runtime_divisors(self._spec(**self._BASE_KWARGS, **kw))
                self.assertEqual(
                    divisors,
                    ["%num_kv_heads"],
                    f"{variant}: persistent IR divides by a runtime operand other "
                    "than the prologue's gqa = Hq / Hkv -- the work decode is back "
                    "on software integer division",
                )

    def test_auto_persist_decode_keys_on_the_resolved_order(self):
        """``persist_decode='auto'`` resolves from the shape; the key must follow.

        The decode order picks the work-decode body, and the shape is no longer in
        the key, so keying the raw ``"auto"`` would let two shapes that resolve to
        different orders share one cache slot. Shapes resolving to different orders
        must split the key, the IR and the name; shapes resolving to the same order
        share all three -- and with the explicitly pinned order.
        """
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        base = self._spec(**self._BASE_KWARGS, persistent=True, num_persistent=64)
        self.assertEqual(base.persist_decode, "auto")
        # Batch below the XCD count: bt_hkv_minor. Else hkv_major iff
        # gqa*nqb*B >= 2*NP (nqb = Sq/256 here).
        shapes = {
            "bt_hkv_minor": ((1, 512, 512), (1, 1024, 1024)),
            "hkv_major": ((8, 2048, 2048), (64, 4096, 8192)),
        }

        def artifact(spec):
            return (
                attention_dense_cache_key(spec, arch="gfx942"),
                self._ir_sha(spec),
                spec.kernel_name(),
            )

        by_order = {}
        for order, order_shapes in shapes.items():
            arts = set()
            for bt, sq, sk in order_shapes:
                with self.subTest(order=order, shape=(bt, sq, sk)):
                    spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk)
                    self.assertEqual(
                        spec.resolved_persist_decode,
                        order,
                        "test setup error: the auto policy moved",
                    )
                    arts.add(artifact(spec))
                    arts.add(artifact(replace(spec, persist_decode=order)))
            self.assertEqual(
                len(arts),
                1,
                f"auto->{order}: same-order shapes (and the pinned order) did not "
                f"share one (key, IR, name): {len(arts)} distinct",
            )
            (by_order[order],) = arts

        for i, part in enumerate(("cache key", "IR", "kernel name")):
            self.assertNotEqual(
                by_order["bt_hkv_minor"][i],
                by_order["hkv_major"][i],
                f"auto resolving to bt_hkv_minor and hkv_major share one {part}; the "
                "cache would serve one decode body to the other order's shapes",
            )

    def test_sliding_window_shapes_share_one_key_ir_and_name(self):
        """Sliding-window rides the runtime path: one binary per window, every shape.

        Its KV-loop prune reads only the query block, the window and the runtime
        trip count, so no shape term reaches the body. The window itself is a
        compile-time constant (start_tile = qb*n_per - SW/BN) and must still split
        the key, the IR and the ``swa{W}`` name token -- otherwise one cache slot
        would serve one window's prune to every other window.
        """
        from dataclasses import replace
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import supports_attention_dense

        def artifact(spec):
            ok, why = supports_attention_dense(spec, arch="gfx942")
            self.assertTrue(ok, f"test setup error: spec out of scope: {why}")
            self.assertTrue(spec.runtime_shape)
            self.assertEqual(spec.runtime_param_fields, self._RUNTIME_FIELDS)
            return (
                attention_dense_cache_key(spec, arch="gfx942"),
                self._ir_sha(spec),
                spec.kernel_name(),
            )

        by_window = {}
        for window in (128, 256):
            base = self._spec(**self._BASE_KWARGS, sliding_window=window)
            arts = set()
            for bt, sq, sk in self._SHAPES:
                with self.subTest(window=window, shape=(bt, sq, sk)):
                    arts.add(
                        artifact(replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sk))
                    )
            self.assertEqual(
                len(arts),
                1,
                f"swa{window}: runtime-shape specs did not collapse to one "
                f"(key, IR, name): {len(arts)} distinct",
            )
            (by_window[window],) = arts
            self.assertIn(f"_swa{window}", by_window[window][2])

        for i, part in enumerate(("cache key", "IR", "kernel name")):
            self.assertNotEqual(
                by_window[128][i],
                by_window[256][i],
                f"sliding windows 128 and 256 share one {part}; the window is "
                "baked into the prune and must split identity",
            )

    def test_window_balancing_is_runtime_for_every_decode(self):
        """A window at least as long as the keys counts as plain causal, so the
        decodes' causal balancing (longest-first, fold, pair fold) depends on the
        launch's seqlen_kv. On the runtime path that is a select on a runtime flag,
        not a compile-time branch: every pinned decode, on both grids, keeps ONE
        (key, IR, name) across shapes on both sides of the window."""
        from dataclasses import replace
        from kernels.common.attention_dense_decode import NONPERSIST_DECODES
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        window = 1024
        # (batch, seqlen): window >= keys for the first two, < keys for the rest.
        shapes = ((2, 512), (1, 1024), (1, 2048), (3, 4096))
        grids = [dict(nonpersist_decode=n) for n in sorted(NONPERSIST_DECODES)] + [
            dict(persistent=True, num_persistent=64, persist_decode=n)
            for n in sorted(
                Gfx942AttentionDenseSpec.supported_persist_decodes() - {"auto"}
            )
        ]
        for kw in grids:
            base = self._spec(**self._BASE_KWARGS, sliding_window=window, **kw)
            arts = set()
            for bt, sq in shapes:
                with self.subTest(**kw, shape=(bt, sq)):
                    spec = replace(base, batch=bt, seqlen_q=sq, seqlen_kv=sq)
                    self.assertTrue(spec.runtime_shape)
                    arts.add(
                        (
                            attention_dense_cache_key(spec, arch="gfx942"),
                            self._ir_sha(spec),
                            spec.kernel_name(),
                        )
                    )
            self.assertEqual(len(arts), 1, f"{kw}: {len(arts)} distinct artifacts")

    def test_bf16_d128_default_is_on_the_runtime_path(self):
        """bf16 D128 at the exp2_fast tri-state default is one binary per shape.

        This config was once excluded from the runtime path, because the policy
        then cut on ``seqlen_q``: the emitted softmax was a function of the shape,
        and since ``_tuning_name_tags`` emits no token when the resolved value
        matches the policy, two shapes straddling the cut would have shared a cache
        key AND a kernel name while lowering to different IR -- a stale binary that
        the name assert in ``run_attention_dense_torch`` cannot catch.

        The policy now reads compile-time config only, so the exclusion is gone.
        Asserted in the strong direction, byte-level: the same body must lower for
        shapes on either side of the retired 4096 boundary. If someone reintroduces
        a shape term in :func:`default_use_exp2_fast`, the sha comparison fails here
        rather than silently reopening the collision.
        """
        from dataclasses import replace

        bf16 = self._spec(**{**self._BASE_KWARGS, "dtype": "bf16"})
        self.assertTrue(
            bf16.runtime_shape,
            "bf16 D128 lowers one body for every shape; it belongs on the "
            "runtime path",
        )
        self.assertEqual(bf16.runtime_param_fields, self._RUNTIME_FIELDS)

        lo = replace(bf16, seqlen_q=2048, seqlen_kv=2048)
        hi = replace(bf16, seqlen_q=4096, seqlen_kv=4096)
        self.assertEqual(
            lo.resolved_use_exp2_fast(),
            hi.resolved_use_exp2_fast(),
            "default_use_exp2_fast reads the problem shape again; a shape-dependent "
            "policy collides two bodies in one cache slot under a single name",
        )
        self.assertEqual(self._ir_sha(lo), self._ir_sha(hi))
        self.assertEqual(lo.kernel_name(), hi.kernel_name())

    def test_shipped_persistent_dispatch_is_on_the_runtime_path(self):
        """The persistent specs the shipped dispatch factory builds take the shape
        at runtime, and two persistent requests that differ only in shape and heads
        share one cache key and one kernel name.

        The cheap CPU counterpart of the ``persist_*`` cases in the gfx942 IR
        golden: fails fast with a readable message if the predicate is ever
        tightened back, instead of surfacing as an opaque hash diff.
        """
        import re

        from dispatch.attention import attention_tuning_spec
        from dispatch.attention.common import AttentionRequest
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        def spec_for(batch, seqlen, nhead_q, nhead_k):
            return attention_tuning_spec(
                AttentionRequest(
                    batch=batch,
                    seqlen_q=seqlen,
                    seqlen_k=seqlen,
                    nhead_q=nhead_q,
                    nhead_k=nhead_k,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx942",
                    dtype="bf16",
                    mask_type=1,  # causal
                ),
                "gfx942_dense",
            ).kernel_spec

        specs = [spec_for(8, 8192, 32, 8), spec_for(16, 4096, 64, 8)]
        if not all(s.persistent for s in specs):
            self.skipTest(
                "shipped gfx942 dispatch no longer selects persistent for these "
                "shapes; the golden's persist_* cases remain the binding check"
            )
        self.assertEqual(
            {s.resolved_persist_decode for s in specs},
            {"hkv_major"},
            "test setup error: the requests no longer resolve to one decode order",
        )
        for spec in specs:
            with self.subTest(b=spec.batch, sq=spec.seqlen_q, hq=spec.num_query_heads):
                self.assertTrue(spec.runtime_shape)
                self.assertEqual(spec.runtime_param_fields, self._RUNTIME_FIELDS)
                self.assertEqual(spec.fastdiv_divisors, ("batch", "gqa", "nqb"))
                name = spec.kernel_name()
                self.assertIsNone(
                    re.search(self._SHAPE_TOKEN_RE, name),
                    f"persistent gfx942 name still carries a shape token: {name}",
                )
                self.assertIn(f"_persist{spec.num_persistent}_hkvmaj", name)
        self.assertEqual(
            len({attention_dense_cache_key(s, arch="gfx942") for s in specs}),
            1,
            "shipped persistent specs differing only in shape/heads split the key",
        )
        self.assertEqual(len({s.kernel_name() for s in specs}), 1)

    def test_signature_matches_the_built_kernels_params(self):
        """``attention_dense_signature`` is checked against the kernel it describes.

        The signature mirrors the ``b.param`` order in ``build_attention_dense`` BY
        HAND, and a skew mis-binds kernargs at launch -- corrupting results on GPU
        only. Comparing it to a hand-written list cannot catch that, since both
        sides are hand-written; the ground truth has to be the built
        :class:`~rocke.core.ir.KernelDef`, whose ``params`` are the kernargs the
        emitted body actually reads. Every arm is covered: the default grid
        (q/k/v/o + scale + the five i32 shape args) and the persistent grid at each
        decode order, which appends that order's fast-division magic/shift pairs --
        a different tail per order, so a launcher packing one order's pairs for the
        other would feed the decode the wrong divisors. Each arm is also checked
        with ``use_sinks``, which appends ``sink_ptr`` after all of those; the 12
        stride i32s close every arm.
        """
        from rocke.core.ir import PtrType
        from rocke.helpers.spec import ptr_type_str
        from kernels.common._attention_dense_strides import DENSE_STRIDE_NAMES
        from kernels.gfx942.attention_dense import (
            attention_dense_signature,
            build_attention_dense,
        )

        def expected_type_str(param):
            """The signature-side type string for a built ``Param``.

            Pointers are compared field-by-field rather than by string: the
            signature spells them ``ptr<f16, global>`` while ``PtrType.name`` is
            ``ptr<f16,global>``, so the structured route through ``pointee`` /
            ``space`` (re-rendered by the same ``ptr_type_str`` the signature
            builder uses) is both exact and whitespace-agnostic.
            """
            if isinstance(param.type, PtrType):
                return ptr_type_str(param.type.pointee.name, param.type.space)
            return param.type.name

        rt = self._spec(**self._BASE_KWARGS)
        self.assertTrue(rt.runtime_shape)
        persist = {
            v: self._spec(**self._BASE_KWARGS, **kw)
            for v, (kw, _) in self._PERSIST_VARIANTS.items()
        }
        rt_sinks = self._spec(**self._BASE_KWARGS, use_sinks=True)
        persist_sinks = {
            v: self._spec(**self._BASE_KWARGS, **kw, use_sinks=True)
            for v, (kw, _) in self._PERSIST_VARIANTS.items()
        }
        # fp8 KV appends k_scale/v_scale after scale and retypes the K/V
        # pointers. Dropping either from the signature mis-binds every kernarg
        # after it, and the runner packs by that signature, so the damage shows
        # on GPU only. D64 on the default grid: the fp8 gate refuses the
        # transposed V path and the persistent grid.
        fp8_kwargs = dict(self._BASE_KWARGS, head_size=64)
        fp8 = self._spec(**fp8_kwargs, block_m=128, kv_storage_dtype="fp8e4m3")

        for arm, spec in (
            ("runtime-shape", rt),
            *persist.items(),
            ("runtime-shape+sinks", rt_sinks),
            *((f"{v}+sinks", s) for v, s in persist_sinks.items()),
            ("fp8-kv", fp8),
        ):
            with self.subTest(arm=arm):
                params = build_attention_dense(spec, arch="gfx942").params
                sig = attention_dense_signature(spec)
                self.assertEqual(
                    [a["name"] for a in sig],
                    [p.name for p in params],
                    f"gfx942 {arm} ABI: attention_dense_signature does not match "
                    "the b.param order the builder emits; the launcher would pack "
                    "kernargs into the wrong slots",
                )
                self.assertEqual(
                    [a["type"] for a in sig],
                    [expected_type_str(p) for p in params],
                    f"gfx942 {arm} ABI: attention_dense_signature disagrees with "
                    "the built kernel on a param type",
                )

        # The runtime path's whole point: exactly five extra i32 shape kernargs,
        # after scale; the persistent grid appends its decode's magic/shift pairs.
        # The 12 stride i32s are the constant tail of every arm, after all of those.
        strides = list(DENSE_STRIDE_NAMES)
        rt_names = [a["name"] for a in attention_dense_signature(rt)]
        self.assertEqual(
            rt_names,
            [
                "q_ptr",
                "k_ptr",
                "v_ptr",
                "o_ptr",
                "scale",
                *self._RUNTIME_FIELDS,
                *strides,
            ],
            "runtime-shape gfx942 ABI is not q/k/v/o + scale plus the five shape "
            "args and the 12 strides",
        )
        rt_head = rt_names[: -len(strides)]
        for variant, spec in persist.items():
            with self.subTest(arm=variant, tail="fastdiv"):
                pairs = [
                    f"{d}_{part}"
                    for d in spec.fastdiv_divisors
                    for part in ("magic", "shift")
                ]
                self.assertTrue(pairs, f"{variant}: no fast-division kernargs")
                self.assertEqual(
                    [a["name"] for a in attention_dense_signature(spec)],
                    rt_head + pairs + strides,
                    f"{variant}: persistent ABI is not the default ABI plus its "
                    "decode's magic/shift pairs before the strides",
                )

        # Sinks append exactly one kernarg, after any fast-division pairs and before
        # the 12 strides, which stay last.
        for plain, with_sinks in (
            (rt, rt_sinks),
            *((persist[v], s) for v, s in persist_sinks.items()),
        ):
            plain_names = [a["name"] for a in attention_dense_signature(plain)]
            self.assertEqual(
                [a["name"] for a in attention_dense_signature(with_sinks)],
                plain_names[: -len(strides)] + ["sink_ptr"] + strides,
            )


class TestAttentionDenseGfx942RuntimeHeads(unittest.TestCase):
    """The head-count half of :class:`TestAttentionDenseGfx942RuntimeShapeCollision`.

    On the runtime-shape path the gfx942 body also reads ``num_query_heads`` and
    ``num_kv_heads`` from kernel params, so the GQA ratio, the token strides
    (``Hq*D`` / ``Hkv*D``) and the buffer-resource extents are all computed at
    run time and one binary serves every head config. The failure mode is the
    batch/seqlen one again: a head-derived constant baked into the body while the
    cache key and name drop the heads would serve the first-compiled config's
    strides to every other head config -- silently wrong numerics, not a crash.

    IR is lowered through the Python engine at gfx942 for every LLVM flavor, so
    a flavor-specific bake cannot hide behind the default one.
    """

    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
        block_n=64,
        causal=True,
        dtype="bf16",
    )

    _RUNTIME_FIELDS = TestAttentionDenseGfx942RuntimeShapeCollision._RUNTIME_FIELDS

    # GQA 16, non-pow2 GQA 5 and 7, MHA.
    _HEADS = ((128, 8), (40, 8), (28, 4), (32, 32))

    # Persistent variants, decode order pinned so ``auto`` cannot resolve
    # differently per head config. num_persistent must not exceed nqb*Hq*B for the
    # smallest config under test. The gfx950 PERSISTENT body is the baked-heads
    # control (test_gfx950_baked_heads_split_key_ir_and_name).
    _PERSIST_VARIANTS = {
        "bt_hkv_minor": dict(
            persistent=True, num_persistent=64, persist_decode="bt_hkv_minor"
        ),
        "hkv_major": dict(
            persistent=True, num_persistent=64, persist_decode="hkv_major"
        ),
        "qb_major_intl": dict(
            persistent=True,
            num_persistent=64,
            persist_decode="qb_major",
            interleave=True,
        ),
        "hkv_major_swa": dict(
            persistent=True,
            num_persistent=64,
            persist_decode="hkv_major",
            sliding_window=128,
        ),
    }

    # The runtime K stride feeds three K/V load paths; each (head_size, dtype)
    # pins one, keyed to the (rows per async-load instruction, cfvst) it must take:
    # D128 bf16 the one-row _async_load, D64 the two-row _async_load, D128 fp16
    # the cfvst V loads. D128 bf16 defaults to cfvst too, so it forces cfvst off
    # to keep the one-row path covered.
    _LOAD_PATHS = {
        (128, "bf16"): (1, False),
        (128, "fp16"): (1, True),
        (64, "bf16"): (2, False),
    }
    _LOAD_PATH_KWARGS = {(128, "bf16"): {"use_cfvst": False}}

    @staticmethod
    def _spec(**kw):
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        return Gfx942AttentionDenseSpec(**kw)

    def _load_path_bases(self, **kw):
        """Yield ``(head_size, dtype)`` and a base spec per K/V load path, after
        checking the spec really takes that path."""
        from kernels.gfx942.attention_dense import _rows_per_instr

        for (d, dtype), path in self._LOAD_PATHS.items():
            base = self._spec(
                **{
                    **self._BASE_KWARGS,
                    "head_size": d,
                    "dtype": dtype,
                    **self._LOAD_PATH_KWARGS.get((d, dtype), {}),
                },
                **kw,
            )
            self.assertEqual(
                (_rows_per_instr(d), base.resolved_use_cfvst()),
                path,
                f"test setup error: D{d} {dtype} no longer takes its load path",
            )
            yield (d, dtype), base

    @staticmethod
    def _flavors():
        from rocke.core.lower_llvm import LLVM_FLAVORS

        assert LLVM_FLAVORS, "LLVM_FLAVORS is empty; flavor discovery is broken"
        return LLVM_FLAVORS

    @staticmethod
    def _ir(spec, flavor):
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from kernels.gfx942.attention_dense import build_attention_dense

        kernel = build_attention_dense(spec, arch="gfx942")
        return _lower_kernel_to_llvm_python(kernel, arch="gfx942", llvm_flavor=flavor)

    def _ir_shas(self, spec):
        import hashlib

        return tuple(
            hashlib.sha256(self._ir(spec, f).encode()).hexdigest()
            for f in self._flavors()
        )

    def _assert_supported(self, spec):
        from kernels.gfx942.attention_dense import supports_attention_dense

        ok, why = supports_attention_dense(spec, arch="gfx942")
        self.assertTrue(ok, f"test setup error: spec out of scope: {why}")

    # q/k/v/o + scale: the ABI head every gfx942 dense body shares.
    _ABI_HEAD = ("q_ptr", "k_ptr", "v_ptr", "o_ptr", "scale")

    def test_signature_appends_the_five_runtime_params(self):
        """Runtime ABI == q/k/v/o + scale + five trailing i32s + the 12 stride i32s,
        matching the built kernel's params and the launcher's runtime-args dict, in
        one order; the stride values are the packed ``[B, S, H, D]`` ones."""
        from kernels.common._attention_dense_strides import (
            DENSE_STRIDE_NAMES,
            packed_launch_strides,
        )
        from kernels.gfx942.attention_dense import (
            attention_dense_runtime_args,
            attention_dense_signature,
            build_attention_dense,
        )

        rt = self._spec(**self._BASE_KWARGS)
        self.assertTrue(rt.runtime_shape)
        self.assertEqual(rt.runtime_param_fields, self._RUNTIME_FIELDS)
        self.assertEqual(rt.fastdiv_divisors, ())
        self.assertEqual(rt.runtime_kernarg_fields, self._RUNTIME_FIELDS)

        # The strides are not shape kernargs of the spec: they follow them.
        abi = list(self._RUNTIME_FIELDS) + list(DENSE_STRIDE_NAMES)
        rt_sig = attention_dense_signature(rt)
        head = len(self._ABI_HEAD)
        self.assertEqual([a["name"] for a in rt_sig], list(self._ABI_HEAD) + abi)
        self.assertEqual([a["type"] for a in rt_sig[head:]], ["i32"] * len(abi))
        trailing = build_attention_dense(rt, arch="gfx942").params[head:]
        self.assertEqual([p.name for p in trailing], abi)
        self.assertEqual([p.type.name for p in trailing], ["i32"] * len(trailing))

        args = attention_dense_runtime_args(rt)
        self.assertEqual(list(args), abi)
        self.assertEqual(
            {f: args[f] for f in self._RUNTIME_FIELDS},
            {f: getattr(rt, f) for f in self._RUNTIME_FIELDS},
        )
        self.assertEqual(
            {f: args[f] for f in DENSE_STRIDE_NAMES}, packed_launch_strides(rt)
        )

    # Non-pow2 everywhere: B=3, gqa=40/8=5, nqb=1280/256=5 (block_m 256 at D128),
    # so every divisor needs a real magic, and 5 / 40 give a magic >= 2**31 --
    # the two's-complement i32 packing path.
    _FASTDIV_PROBE = dict(batch=3, seqlen_q=1280, seqlen_kv=1280, num_query_heads=40)
    _FASTDIV_DIVISORS = {
        "hkv_major": ("batch", "gqa", "nqb"),
        "qb_major": ("batch", "num_query_heads", "gqa"),
    }

    def test_persistent_kernargs_append_fastdiv_pairs_per_decode(self):
        """Persistent ABI == the five shape i32s + a magic/shift i32 pair per
        divisor of the resolved decode + the 12 stride i32s, in the built kernel's
        param order; the launcher's values are ``calculate_magic_numbers`` of the
        divisors, packed as two's-complement i32, and divide every work-item index
        exactly."""
        from kernels.common._attention_dense_strides import DENSE_STRIDE_NAMES
        from rocke.helpers.magic_division import calculate_magic_numbers
        from kernels.gfx942.attention_dense import (
            attention_dense_runtime_args,
            attention_dense_signature,
            build_attention_dense,
        )

        kw = {**self._BASE_KWARGS, **self._FASTDIV_PROBE}
        seen_negative = False
        for order, divisors in self._FASTDIV_DIVISORS.items():
            with self.subTest(order=order):
                spec = self._spec(
                    **kw, persistent=True, num_persistent=64, persist_decode=order
                )
                self._assert_supported(spec)
                self.assertTrue(spec.runtime_shape)
                self.assertEqual(spec.fastdiv_divisors, divisors)
                pairs = [f"{d}_{p}" for d in divisors for p in ("magic", "shift")]
                fields = list(self._RUNTIME_FIELDS) + pairs
                self.assertEqual(list(spec.runtime_kernarg_fields), fields)
                # The strides are not shape kernargs of the spec: they follow them.
                abi = fields + list(DENSE_STRIDE_NAMES)

                head = len(self._ABI_HEAD)
                sig = attention_dense_signature(spec)
                self.assertEqual([a["name"] for a in sig], list(self._ABI_HEAD) + abi)
                self.assertEqual([a["type"] for a in sig[head:]], ["i32"] * len(abi))
                params = build_attention_dense(spec, arch="gfx942").params[head:]
                self.assertEqual([p.name for p in params], abi)
                self.assertEqual([p.type.name for p in params], ["i32"] * len(abi))

                args = attention_dense_runtime_args(spec)
                self.assertEqual(list(args), abi)
                self.assertEqual(
                    {f: args[f] for f in self._RUNTIME_FIELDS},
                    {f: getattr(spec, f) for f in self._RUNTIME_FIELDS},
                )
                nqb = spec.seqlen_q // spec.block_m
                value = {
                    "batch": spec.batch,
                    "num_query_heads": spec.num_query_heads,
                    "gqa": spec.num_queries_per_kv,
                    "nqb": nqb,
                }
                work = nqb * spec.num_query_heads * spec.batch
                for d in divisors:
                    magic, shift = args[f"{d}_magic"], args[f"{d}_shift"]
                    self.assertTrue(-(2**31) <= magic < 2**31, f"{d}: magic not i32")
                    seen_negative |= magic < 0
                    self.assertEqual(
                        (magic & 0xFFFFFFFF, shift),
                        calculate_magic_numbers(value[d]),
                        f"{d}: kernarg magic/shift is not calculate_magic_numbers"
                        f"({value[d]})",
                    )
                    # The kernel's (umulhi(n, magic) + n) >> shift, over every
                    # work-item index plus the top of the dividend range.
                    m = magic & 0xFFFFFFFF
                    for n in [*range(work), 2**30 - 1]:
                        self.assertEqual(
                            (((n * m) >> 32) + n) >> shift,
                            n // value[d],
                            f"{d}={value[d]}: fast division wrong at n={n}",
                        )
        self.assertTrue(
            seen_negative,
            "test setup error: no magic >= 2**31, so the two's-complement packing "
            "is not exercised",
        )

    def test_runtime_args_reject_work_count_past_fastdiv_limit(self):
        """The fast division is exact for dividends below 2**30; the launcher must
        refuse a persistent launch whose work-item count W = nqb*Hq*B reaches it,
        since past it the decode is silently wrong. The last valid W passes."""
        from dataclasses import replace
        from kernels.gfx942.attention_dense import attention_dense_runtime_args

        for order in self._FASTDIV_DIVISORS:
            with self.subTest(order=order):
                # nqb = Hq = 1, so W == batch: a direct handle on the boundary.
                base = self._spec(
                    **{
                        **self._BASE_KWARGS,
                        "num_query_heads": 1,
                        "num_kv_heads": 1,
                    },
                    persistent=True,
                    num_persistent=1,
                    persist_decode=order,
                )
                base = replace(base, seqlen_q=base.block_m, seqlen_kv=base.block_m)
                ok = attention_dense_runtime_args(replace(base, batch=2**30 - 1))
                self.assertEqual(ok["batch"], 2**30 - 1)
                with self.assertRaisesRegex(ValueError, r"2\*\*30"):
                    attention_dense_runtime_args(replace(base, batch=2**30))
                # Non-persistent bodies have no fast division and no such bound.
                self.assertNotIn(
                    "batch_magic",
                    attention_dense_runtime_args(
                        replace(base, persistent=False, batch=2**30)
                    ),
                )

    def _assert_one_artifact(self, specs):
        """Every spec shares one cache key, one name with no head token, and one
        IR per flavor; the launch still tracks the per-spec problem -- through the
        grid on the default grid, through the kernarg values on the persistent
        grid, whose launch is a fixed ``num_persistent`` CTAs."""
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import (
            attention_dense_grid,
            attention_dense_runtime_args,
        )

        keys, irs, names = set(), set(), set()
        for spec in specs:
            with self.subTest(
                b=spec.batch,
                sq=spec.seqlen_q,
                sk=spec.seqlen_kv,
                hq=spec.num_query_heads,
                hkv=spec.num_kv_heads,
            ):
                self._assert_supported(spec)
                self.assertTrue(spec.runtime_shape)
                keys.add(attention_dense_cache_key(spec, arch="gfx942"))
                irs.add(self._ir_shas(spec))
                name = spec.kernel_name()
                names.add(name)
                self.assertNotRegex(name, r"_(hq|kv)\d+")
                if spec.persistent:
                    self.assertEqual(
                        attention_dense_grid(spec), (spec.num_persistent, 1, 1)
                    )
                else:
                    self.assertEqual(
                        attention_dense_grid(spec)[1], spec.num_query_heads
                    )

        self.assertEqual(len(keys), 1, "head configs did not share one cache key")
        self.assertEqual(
            len(irs),
            1,
            "specs sharing ONE cache key lowered to DIFFERENT IR -- a head-derived "
            "constant reached codegen on the runtime path, so _DENSE_LAUNCHER_CACHE "
            "serves the first-compiled config's strides to every other one",
        )
        self.assertEqual(len(names), 1, f"one cache key, several names: {names}")
        if specs[0].persistent:
            launch = {tuple(attention_dense_runtime_args(s).items()) for s in specs}
            what = "persistent kernargs"
        else:
            launch = {attention_dense_grid(s) for s in specs}
            what = "grid"
        self.assertEqual(
            len(launch),
            len(specs),
            f"{what} stopped tracking the problem under one cache key: {launch}",
        )

    def test_head_configs_share_one_key_ir_and_name(self):
        from dataclasses import replace

        for path, base in self._load_path_bases():
            with self.subTest(path=path):
                self._assert_one_artifact(
                    [
                        replace(base, num_query_heads=hq, num_kv_heads=hkv)
                        for hq, hkv in self._HEADS
                    ]
                )

    def test_heads_and_shape_varied_together_share_one_artifact(self):
        from dataclasses import replace

        shapes = ((1, 512, 512), (8, 2048, 2048), (64, 4096, 8192), (2, 1024, 1024))
        for path, base in self._load_path_bases():
            with self.subTest(path=path):
                self._assert_one_artifact(
                    [
                        replace(
                            base,
                            batch=bt,
                            seqlen_q=sq,
                            seqlen_kv=sk,
                            num_query_heads=hq,
                            num_kv_heads=hkv,
                        )
                        for (bt, sq, sk), (hq, hkv) in zip(shapes, self._HEADS)
                    ]
                )

    def test_sliding_window_heads_and_shape_share_one_artifact(self):
        """Non-persistent sliding-window takes runtime heads and shape too."""
        from dataclasses import replace

        shapes = ((1, 512, 512), (8, 2048, 2048), (64, 4096, 8192), (2, 1024, 1024))
        for path, base in self._load_path_bases(sliding_window=128):
            with self.subTest(path=path):
                self._assert_one_artifact(
                    [
                        replace(
                            base,
                            batch=bt,
                            seqlen_q=sq,
                            seqlen_kv=sk,
                            num_query_heads=hq,
                            num_kv_heads=hkv,
                        )
                        for (bt, sq, sk), (hq, hkv) in zip(shapes, self._HEADS)
                    ]
                )

    def test_persistent_heads_and_shape_share_one_artifact(self):
        """The persistent grid takes runtime heads and shape too: per pinned decode
        order (and with a sliding window), on every K/V load path, every head
        config -- alone and varied together with the shape -- shares one key, IR
        per flavor, and name."""
        from dataclasses import replace

        shapes = ((1, 512, 512), (8, 2048, 2048), (64, 4096, 8192), (2, 1024, 1024))
        for variant, kw in self._PERSIST_VARIANTS.items():
            for path, base in self._load_path_bases(**kw):
                self.assertTrue(base.runtime_shape)
                self.assertEqual(base.runtime_param_fields, self._RUNTIME_FIELDS)
                with self.subTest(variant=variant, path=path, axis="heads"):
                    self._assert_one_artifact(
                        [
                            replace(base, num_query_heads=hq, num_kv_heads=hkv)
                            for hq, hkv in self._HEADS
                        ]
                    )
                with self.subTest(variant=variant, path=path, axis="heads+shape"):
                    self._assert_one_artifact(
                        [
                            replace(
                                base,
                                batch=bt,
                                seqlen_q=sq,
                                seqlen_kv=sk,
                                num_query_heads=hq,
                                num_kv_heads=hkv,
                            )
                            for (bt, sq, sk), (hq, hkv) in zip(shapes, self._HEADS)
                        ]
                    )

    def _gfx950_ir(self, spec, flavor):
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from kernels.gfx950.attention_dense import build_attention_dense

        kernel = build_attention_dense(spec, arch="gfx950")
        return _lower_kernel_to_llvm_python(kernel, arch="gfx950", llvm_flavor=flavor)

    # gfx950 dense reads heads at runtime on both bodies now (same as gfx942), so the
    # RAGGED persistent body is the remaining baked-heads control: ragged is never
    # runtime_shape, so it bakes Hq/Hkv/gqa. num_persistent stays within nqb*Hq*B for
    # every head config under test.
    _GFX950_BAKED = dict(
        persistent=True, ragged=True, num_persistent=64, persist_decode="hkv_major"
    )

    def _gfx950_spec(self, **kw):
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec as Gfx950AttentionDenseSpec,
            supports_attention_dense,
        )

        spec = Gfx950AttentionDenseSpec(**{**kw, **self._GFX950_BAKED})
        ok, why = supports_attention_dense(spec, arch="gfx950")
        self.assertTrue(
            ok, f"test setup error: gfx950 persistent spec out of scope: {why}"
        )
        self.assertNotIn(
            "num_query_heads",
            spec.runtime_param_fields,
            "test setup error: gfx950 ragged persistent dense took runtime heads; it "
            "can no longer serve as the baked-heads control",
        )
        return spec

    def test_gfx950_baked_heads_split_key_ir_and_name(self):
        """Control: the gfx950 RAGGED persistent body bakes the heads, so each head
        config keeps its own key, IR and ``hq``/``kv``-tagged name. Every runtime body
        (both archs' grid and persistent decodes) takes the heads at runtime; without
        a body that bakes them, a probe or builder that ignored heads everywhere would
        pass the guards above unnoticed."""
        import hashlib
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        keys, irs, names = set(), set(), set()
        for hq, hkv in self._HEADS:
            with self.subTest(hq=hq, hkv=hkv):
                spec = self._gfx950_spec(
                    **{**self._BASE_KWARGS, "num_query_heads": hq, "num_kv_heads": hkv}
                )
                keys.add(attention_dense_cache_key(spec, arch="gfx950"))
                irs.add(
                    tuple(
                        hashlib.sha256(self._gfx950_ir(spec, f).encode()).hexdigest()
                        for f in self._flavors()
                    )
                )
                name = spec.kernel_name()
                names.add(name)
                self.assertIn(f"_hq{hq}_kv{hkv}_", name)
        n = len(self._HEADS)
        self.assertEqual(len(keys), n, "gfx950: heads did not split key")
        self.assertEqual(len(irs), n, "gfx950: heads did not split IR")
        self.assertEqual(len(names), n, "gfx950: heads did not split name")

    def test_head_name_tokens_track_runtime_shape(self):
        """The ``_head_name_parts`` hook drops ``hq``/``kv`` exactly when the body
        takes heads at runtime. The shared base never does (it is always baked) and
        the gfx950 ragged persistent body still bakes heads, so both keep the tokens;
        the gfx950 grid and plain persistent bodies read heads at runtime (like
        gfx942) and drop them."""
        from kernels.common.attention_dense_spec import AttentionDenseSpec
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec as Gfx950AttentionDenseSpec,
        )

        # Shared base: always baked, keeps the tokens.
        self.assertEqual(
            AttentionDenseSpec(**self._BASE_KWARGS).kernel_name(),
            "rocke_attention_dense_d128_hq128_kv8_bn64_bf16_sq2048_sk2048_causal_lazyrs"
            "_npbthkvmin",
        )
        # gfx950 grid: runtime heads, drops the tokens AND declares them as kernargs.
        grid = Gfx950AttentionDenseSpec(**self._BASE_KWARGS)
        self.assertTrue(grid.runtime_shape)
        self.assertNotRegex(grid.kernel_name(), r"_(hq|kv)\d+")
        self.assertIn("num_query_heads", grid.runtime_param_fields)
        self.assertIn("num_kv_heads", grid.runtime_param_fields)
        # gfx950 plain persistent: runtime heads too, drops the tokens.
        runtime_persist = Gfx950AttentionDenseSpec(
            **self._BASE_KWARGS,
            persistent=True,
            num_persistent=64,
            persist_decode="hkv_major",
        )
        self.assertTrue(runtime_persist.runtime_shape)
        self.assertNotRegex(runtime_persist.kernel_name(), r"_(hq|kv)\d+")
        self.assertIn("num_query_heads", runtime_persist.runtime_param_fields)
        # gfx950 ragged persistent: baked heads, keeps the tokens.
        persist = self._gfx950_spec(**self._BASE_KWARGS)
        self.assertFalse(persist.runtime_shape)
        self.assertIn("_hq128_kv8_", persist.kernel_name())
        self.assertNotIn("num_query_heads", persist.runtime_param_fields)

    # Hq=91, Hkv=13, D=128: gqa=7, Hq*D=11648, Hkv*D=1664, 2*Hkv*D=3328 -- values
    # that occur in the IR only if a head-derived constant is baked.
    _PROBE_HEADS = dict(num_query_heads=91, num_kv_heads=13)
    _PROBE_LITERALS = (11648, 1664, 3328)

    @classmethod
    def _literal_hits(cls, ir):
        import re

        # An integer operand, not an SSA-name suffix like %gep.1664 or %v1664.
        return [
            lit for lit in cls._PROBE_LITERALS if re.search(rf"(?<![\w.]){lit}\b", ir)
        ]

    def test_runtime_ir_bakes_no_head_derived_constant(self):
        """Byte-level probe on every runtime body of both arches -- the default grid
        and each persistent decode -- with a positive control on the gfx950 RAGGED
        persistent body at the same heads, which bakes them, so the probe is proven
        able to fire."""
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec as Gfx950AttentionDenseSpec,
            supports_attention_dense,
        )

        kw = {**self._BASE_KWARGS, **self._PROBE_HEADS}
        bodies = {
            "default": self._spec(**kw),
            **{v: self._spec(**kw, **pkw) for v, pkw in self._PERSIST_VARIANTS.items()},
        }
        for spec in bodies.values():
            self.assertTrue(spec.runtime_shape)
            self._assert_supported(spec)
        gfx950_bodies = {
            "default": Gfx950AttentionDenseSpec(**kw),
            **{
                v: Gfx950AttentionDenseSpec(**kw, **pkw)
                for v, pkw in self._PERSIST_VARIANTS.items()
            },
        }
        for body, spec in gfx950_bodies.items():
            self.assertTrue(spec.runtime_shape, body)
            ok, why = supports_attention_dense(spec, arch="gfx950")
            self.assertTrue(ok, f"test setup error: gfx950 {body}: {why}")
        baked = self._gfx950_spec(**kw)

        for flavor in self._flavors():
            for body, spec in bodies.items():
                with self.subTest(flavor=flavor, body=body):
                    self.assertEqual(
                        self._literal_hits(self._ir(spec, flavor)),
                        [],
                        f"runtime-shape gfx942 {body} IR carries a head-derived "
                        "constant",
                    )
            for body, spec in gfx950_bodies.items():
                with self.subTest(flavor=flavor, body=f"gfx950 {body}"):
                    self.assertEqual(
                        self._literal_hits(self._gfx950_ir(spec, flavor)),
                        [],
                        f"runtime-shape gfx950 {body} IR carries a head-derived "
                        "constant",
                    )
            with self.subTest(flavor=flavor, body="gfx950 control"):
                self.assertTrue(
                    self._literal_hits(self._gfx950_ir(baked, flavor)),
                    "control: the gfx950 (baked-heads) IR shows none of "
                    f"{self._PROBE_LITERALS}; the probe cannot fire",
                )


# ---------------------------------------------------------------------
# AttentionDenseSpec — the shared supports() preflight
# ---------------------------------------------------------------------


class TestDenseSpecPreflight(unittest.TestCase):
    """``check_dense_spec_preflight`` is the one gate both dense bodies share.

    The four checks it holds (dataclass re-validation, positive extents, block_n
    dividing the query tile, 32-bit extents) are properties of the BASE spec with
    the same verdict for every dense body, so they live in ``kernels.common``
    instead of being copy-pasted per arch. gfx942 has enforced all four since P0
    and has its own coverage in ``test_attention_dense_gfx942.py``; this class
    covers the gfx950 half, which only started enforcing them when they moved.

    The 32-bit pair is load-bearing here in a way it is not on gfx942. gfx950's
    aligned path takes batch/seqlen as runtime kernel params, so the K/V extent
    is a device-side ``mul`` of two kernargs rather than a constant folded at
    emission -- there is nothing in the IR to inspect -- and those fields no
    longer split the launcher-cache key, so a guard that only ran on a cache miss
    would be bypassed by exactly the oversized second shape it exists to catch.
    ``test_runtime_shape_collision_does_not_smuggle_an_oversized_shape_past``
    pins that.
    """

    _BASE_KWARGS = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )

    def _spec(self, **kw):
        from kernels.gfx950.attention_dense import AttentionDenseSpec

        return AttentionDenseSpec(**{**self._BASE_KWARGS, **kw})

    def test_rejects_non_positive_extents(self):
        """Every dataclass validator is a divisibility test and Python's ``%`` is
        sign-following (``-256 % 256 == 0``, ``8 % -1 == 0``), so zero and negative
        shapes pass all of them. ``num_query_heads=0`` is the worst: ``gqa = Hq //
        Hkv == 0`` emits ``sdiv i32 %hq, 0`` into the kernel."""
        from kernels.gfx950.attention_dense import supports_attention_dense

        cases = [
            (dict(batch=0), "batch"),
            (dict(batch=-1), "batch"),
            (dict(seqlen_q=-2048, seqlen_kv=-2048), "seqlen"),
            (dict(num_query_heads=0, num_kv_heads=8), "num_query_heads"),
            (dict(num_query_heads=8, num_kv_heads=-1), "num_kv_heads"),
            # head_size is NOT here: the dataclass restricts it to {64, 128}, so a
            # non-positive value never reaches supports(). The preflight still
            # checks it -- cheap, and it keeps the loop honest if that set widens.
        ]
        for kw, marker in cases:
            with self.subTest(**kw):
                ok, why = supports_attention_dense(self._spec(**kw), arch="gfx950")
                self.assertFalse(ok, f"{kw} must be rejected (supports said ok)")
                self.assertIn(marker, why, why)

    def test_rejects_extents_past_32_bit_addressing(self):
        """Offsets are IRBuilder add/mul, which lower to ``add nsw`` / ``mul nsw``
        i32 -- signed overflow is UB, not a wrap, so LLVM may poison the whole
        address chain rather than merely read the wrong place.

        Each case is picked so only ONE of the two bounds can fire, otherwise the
        test would pass merely because K/V happens to be checked before Q/O:
        the K/V case holds Hq=Hkv=8 to keep qo_elems at 2**30, and the Q/O case
        keeps kv_bytes an order of magnitude under the limit.
        """
        from kernels.common.attention_dense_spec import INT32_LIMIT
        from kernels.gfx950.attention_dense import supports_attention_dense

        kv_over = dict(
            batch=64,
            seqlen_q=16384,
            seqlen_kv=16384,
            num_query_heads=8,
            num_kv_heads=8,
        )
        qo_over = dict(batch=16, seqlen_q=8192, seqlen_kv=8192, num_query_heads=128)
        for kw, marker in ((kv_over, "K/V"), (qo_over, "Q/O")):
            with self.subTest(marker=marker):
                spec = self._spec(**kw)
                # Premise: the OTHER bound must still be under, or the marker
                # assertion proves nothing about which check fired.
                kv_bytes = (
                    spec.batch * spec.seqlen_kv * spec.num_kv_heads * spec.head_size * 2
                )
                qo_elems = (
                    spec.batch * spec.seqlen_q * spec.num_query_heads * spec.head_size
                )
                over, under = (
                    (kv_bytes, qo_elems) if marker == "K/V" else (qo_elems, kv_bytes)
                )
                self.assertGreaterEqual(over, INT32_LIMIT, "test setup error")
                self.assertLess(under, INT32_LIMIT, "test setup error: both over")

                ok, why = supports_attention_dense(spec, arch="gfx950")
                self.assertFalse(ok, f"{kw} must be rejected")
                self.assertIn(marker, why, why)

    def test_extents_just_under_the_32_bit_limit_are_accepted(self):
        """Paired with the rejections above: without this, tightening the bound to
        any smaller value would go unnoticed. 16128 = 63*256 keeps the tile
        multiples legal; kv=2113929216 B and qo=1056964608 elements are both under
        2**31."""
        from kernels.gfx950.attention_dense import supports_attention_dense

        ok, why = supports_attention_dense(
            self._spec(
                batch=64,
                seqlen_q=16128,
                seqlen_kv=16128,
                num_query_heads=8,
                num_kv_heads=8,
            ),
            arch="gfx950",
        )
        self.assertTrue(ok, why)

    def test_ragged_bounds_qo_in_bytes_not_elements(self):
        """A ragged Q is read through a buffer resource whose num_records AND
        voffset are i32 BYTES (``buffer_rsrc(q, B*Sq*Hq*D*2)`` fed by
        ``buffer_load_vN(q_rsrc, mul(addr, 2))``), so its ceiling is half the
        element count the ``global_load_vN`` paths get.

        The two cases differ ONLY in ``ragged``, which is the point: an element
        bound would accept both, and a bound that fired on every spec would
        reject both. 2**30 <= qo_elems < 2**31 is exactly the window where the
        unit matters, and K/V is held an order of magnitude under so the Q/O
        marker proves which check fired.
        """
        from kernels.common.attention_dense_spec import INT32_LIMIT
        from kernels.gfx950.attention_dense import supports_attention_dense

        # 40192 = 157*256 keeps the non-ragged tile multiple legal, so the same
        # dims are constructible both ways.
        dims = dict(
            batch=8,
            seqlen_q=40192,
            seqlen_kv=40192,
            num_query_heads=32,
            num_kv_heads=8,
        )
        qo_elems = 8 * 40192 * 32 * 128
        self.assertLess(qo_elems, INT32_LIMIT, "test setup error: element bound fires")
        self.assertGreaterEqual(qo_elems * 2, INT32_LIMIT, "test setup error")
        kv_bytes = 8 * 40192 * 8 * 128 * 2
        self.assertLess(kv_bytes, INT32_LIMIT, "test setup error: K/V bound fires")

        ok, why = supports_attention_dense(
            self._spec(ragged=True, **dims), arch="gfx950"
        )
        self.assertFalse(ok, "ragged Q past the 32-bit BYTE limit must be rejected")
        self.assertIn("Q/O", why, why)
        self.assertIn("B,", why, f"the ragged refusal must name bytes: {why}")

        ok, why = supports_attention_dense(self._spec(**dims), arch="gfx950")
        self.assertTrue(ok, f"the same dims are in range when element-addressed: {why}")

    def test_ragged_qo_extent_just_under_the_byte_limit_is_accepted(self):
        """Paired with the rejection above, so tightening the ragged bound any
        further would be caught. qo = 2113929216 B and kv = 2113929216 B are both
        just under 2**31."""
        from kernels.gfx950.attention_dense import supports_attention_dense

        ok, why = supports_attention_dense(
            self._spec(
                ragged=True,
                batch=64,
                seqlen_q=16128,
                seqlen_kv=16128,
                num_query_heads=8,
                num_kv_heads=8,
            ),
            arch="gfx950",
        )
        self.assertTrue(ok, why)

    def test_runtime_shape_collision_does_not_smuggle_an_oversized_shape_past(self):
        """The reason this guard has to live in ``supports``, not in the builder.

        Two specs differing only in the runtime-param fields share one cache key
        by construction (that is the whole point of the runtime-shape path), so a
        bound checked at emission time is checked once, for whichever shape
        compiled first, and never again. ``supports`` runs per launch -- ahead of
        the ``_DENSE_LAUNCHER_CACHE`` lookup in ``run_attention_dense`` -- so it
        still sees the real shape of the second launch.
        """
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx950.attention_dense import supports_attention_dense

        # One pinned block order: auto would pick a different one per shape.
        small = self._spec(
            batch=1, num_query_heads=8, num_kv_heads=8, nonpersist_decode="bt_hkv_minor"
        )
        huge = self._spec(
            batch=64,
            seqlen_q=16384,
            seqlen_kv=16384,
            num_query_heads=8,
            num_kv_heads=8,
            nonpersist_decode="bt_hkv_minor",
        )
        self.assertTrue(small.runtime_shape and huge.runtime_shape)
        self.assertEqual(
            attention_dense_cache_key(small, arch="gfx950"),
            attention_dense_cache_key(huge, arch="gfx950"),
            "test setup error: these two shapes no longer collide in the cache",
        )
        ok, _ = supports_attention_dense(small, arch="gfx950")
        self.assertTrue(ok)
        ok, why = supports_attention_dense(huge, arch="gfx950")
        self.assertFalse(ok, "an oversized shape rode the cache-mate's key through")
        self.assertIn("K/V", why, why)

    def test_supports_returns_rather_than_raises_for_block_n_zero(self):
        """``__post_init__`` evaluates ``seqlen_kv % block_n`` BEFORE it validates
        ``block_n > 0``, so block_n=0 raises ZeroDivisionError -- which must not
        escape a ``(bool, str)`` API. The preflight's re-validation catches both
        that and ValueError."""
        spec = self._spec(block_n=64)
        object.__setattr__(spec, "block_n", 0)  # frozen dataclass; bypass the ctor
        from kernels.gfx950.attention_dense import supports_attention_dense

        ok, why = supports_attention_dense(spec, arch="gfx950")
        self.assertFalse(ok)
        self.assertTrue(why)

    def test_preflight_revalidates_the_concrete_subclass_not_the_base(self):
        """The preflight reconstructs ``type(spec)``, so an arch's private-knob
        validators run too. Reconstructing the BASE would silently drop them --
        which is what a naive lift of the gfx942 version would have done, since
        gfx942 has no private validators to lose.
        """
        from kernels.common.attention_dense_spec import check_dense_spec_preflight
        from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

        spec = Gfx950AttentionDenseSpec(**self._BASE_KWARGS)
        object.__setattr__(spec, "waves_per_eu", 99)  # gfx950-private validator
        ok, why = check_dense_spec_preflight(spec)
        self.assertFalse(ok, "a gfx950-private knob violation slipped past")
        self.assertIn("Gfx950AttentionDenseSpec", why, why)

    def test_both_arches_route_through_the_shared_preflight(self):
        """Pin the wiring, not just the behavior: a future arch (or a refactor that
        re-inlines the checks) must not be able to skip the shared gate while the
        per-check tests above keep passing against a private copy."""
        from unittest import mock

        from kernels.gfx942 import attention_dense as g942
        from kernels.gfx950 import attention_dense as g950

        sentinel = (False, "PREFLIGHT-SENTINEL")
        for mod, arch, spec in (
            (g950, "gfx950", self._spec()),
            (g942, "gfx942", g942.Gfx942AttentionDenseSpec(**self._BASE_KWARGS)),
        ):
            with self.subTest(arch=arch):
                # Premise: this spec is otherwise accepted, so a False verdict can
                # only have come from the patched preflight.
                ok, why = mod.supports_attention_dense(spec, arch=arch)
                self.assertTrue(ok, why)
                with mock.patch.object(
                    mod, "check_dense_spec_preflight", return_value=sentinel
                ):
                    ok, why = mod.supports_attention_dense(spec, arch=arch)
                self.assertFalse(ok, f"{arch} supports() ignored the shared preflight")
                self.assertEqual(why, sentinel[1])


# ---------------------------------------------------------------------
# CDNA primitives — attention tiled waves-per-EU
# ---------------------------------------------------------------------


class TestAttentionCdnaPrimitives(unittest.TestCase):
    def test_attention_tiled_2d_waves_per_eu(self):
        from kernels import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
        )
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        spec = UnifiedAttention2DTiledSpec(
            head_size=128,
            block_size=16,
            num_query_heads=16,
            num_kv_heads=2,
            dtype="fp16",
            use_sinks=False,
            sliding_window=0,
            has_softcap=False,
            waves_per_eu=2,
        )
        ll = lower_kernel_to_llvm(build_unified_attention_2d_tiled(spec), arch="gfx950")
        self.assertIn('"amdgpu-waves-per-eu"="2,2"', ll)

    def test_gfx950_fp16_sinks_gate_selection(self):
        """Gate firing and waves_per_eu for fp16+sinks on gfx950 — verified by
        selector output, not by inference.

        Gate 1 (_enable_combo_2d): fp16, D=64, block_size=32, GQA-8, sinks,
          multi-seq prefill. Must fire -> wpe=4 from _select_2d_waves_per_eu.
        Gate 2 (_enable_gfx950_sink_prefill_wpe3): fp16, D=64, block_size=16,
          num_seqs<=1, full-causal, sinks. Must fire, but the single-batch combo
          also takes this sink prefill and is checked first -> wpe=2.

        CPU-only (no GPU, no comgr): exercises the selector logic in isolation.
        """
        from unittest.mock import patch

        import kernels.common.attention_unified as au
        from kernels.common.attention_unified import UnifiedAttentionProblem

        gate1_problem = UnifiedAttentionProblem(
            head_size=64,
            block_size=32,
            dtype="fp16",
            num_query_heads=64,
            num_kv_heads=8,
            total_q=1280,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            use_sinks=True,
            num_seqs=2,
        )
        gate2_problem = UnifiedAttentionProblem(
            head_size=64,
            block_size=16,
            dtype="fp16",
            num_query_heads=64,
            num_kv_heads=8,
            total_q=2048,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            use_sinks=True,
            num_seqs=1,
        )

        # Gate 1: combo must fire, selecting wpe=4
        self.assertTrue(
            au._enable_combo_2d(gate1_problem, "gfx950"),
            "_enable_combo_2d did not fire for fp16+sinks Gate 1 cohort",
        )
        self.assertEqual(
            au._select_2d_waves_per_eu(gate1_problem, "gfx950"),
            4,
            "waves_per_eu for fp16+sinks Gate 1 (combo) should be 4",
        )
        # Gate 2: wpe3 gate must fire; the single-batch combo wins with wpe=2
        self.assertTrue(
            au._enable_gfx950_sink_prefill_wpe3(gate2_problem, "gfx950"),
            "_enable_gfx950_sink_prefill_wpe3 did not fire for fp16+sinks Gate 2 cohort",
        )
        self.assertTrue(au._enable_single_batch_combo(gate2_problem, "gfx950"))
        self.assertEqual(
            au._select_2d_waves_per_eu(gate2_problem, "gfx950"),
            2,
            "waves_per_eu for fp16+sinks Gate 2 (single-batch combo) should be 2",
        )


# ---------------------------------------------------------------------
# MFMA gremlin — attention
# ---------------------------------------------------------------------


class TestEveryAttentionKernelUsesMfma(unittest.TestCase):
    """Assert every attention kernel emits a real ``@llvm.amdgcn.mfma.*``
    intrinsic in its LLVM IR. The kernels MUST use MFMA -- the
    warp-distributed scalar inner is not acceptable for production.
    """

    def _llvm_for(self, build_fn, spec):
        return lower_kernel_to_llvm(build_fn(spec), arch="gfx950")

    def test_fmha_mfma_uses_mfma(self):
        from kernels import FmhaMfmaSpec, build_fmha_fwd_mfma
        from kernels.common._fmha_common import FmhaCommonSpec, FmhaShape

        spec = FmhaMfmaSpec(
            common=FmhaCommonSpec(
                shape=FmhaShape(head_size=64, num_query_heads=2, num_kv_heads=2),
                dtype="f16",
                mask_mode="none",
            ),
            seqlen_q=16,
            seqlen_k=16,
        )
        ll = self._llvm_for(build_fmha_fwd_mfma, spec)
        # Expect MFMA invocations for both QK and PV chains.
        n_mfma = ll.count("@llvm.amdgcn.mfma.f32.16x16x16")
        # head_size=64, atom.k=16 -> 4 QK atoms per K-tile + 4 PV atoms
        # per K-tile. Counting at least one is enough; the parity test
        # verifies the chain is correct.
        self.assertGreaterEqual(n_mfma, 1, f"got {n_mfma} MFMA calls")


# ---------------------------------------------------------------------
# Extended attention builds
# ---------------------------------------------------------------------


class TestExtendedAttentionBuilds(unittest.TestCase):
    def _common(self, *, dtype="f16", mask_mode="none"):
        from kernels import FmhaCommonSpec, FmhaShape

        return FmhaCommonSpec(
            shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8),
            dtype=dtype,
            mask_mode=mask_mode,
        )

    def _gqa_common(self):
        from kernels import FmhaCommonSpec, FmhaShape

        return FmhaCommonSpec(
            shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=2),
            dtype="f16",
            mask_mode="causal",
        )

    def test_fmha_fwd_varlen_builds_and_lowers(self):
        from kernels import FmhaFwdVarlenSpec, build_fmha_fwd_varlen

        spec = FmhaFwdVarlenSpec(
            common=self._common(mask_mode="causal"),
            max_seqlen_q=256,
            max_seqlen_k=256,
            batch=2,
        )
        ll = lower_kernel_to_llvm(build_fmha_fwd_varlen(spec), arch="gfx950")
        self.assertIn("@llvm.exp2.f32", ll)
        self.assertIn("define amdgpu_kernel", ll)

    def test_fmha_appendkv_with_rotary_emits_cos_sin_loads(self):
        from rocke.helpers.rotary import RotarySpec
        from kernels import FmhaAppendKvSpec, build_fmha_fwd_appendkv

        spec = FmhaAppendKvSpec(
            common=self._common(),
            batch=2,
            rotary=RotarySpec(head_size=64, layout="half"),
        )
        ll = lower_kernel_to_llvm(build_fmha_fwd_appendkv(spec), arch="gfx950")
        self.assertGreaterEqual(ll.count("load float"), 32)

    def test_fmha_paged_prefill_builds(self):
        from kernels import (
            FmhaFwdPagedPrefillSpec,
            build_fmha_fwd_paged_prefill,
        )

        spec = FmhaFwdPagedPrefillSpec(
            common=self._common(mask_mode="causal"),
            page_block_size=16,
            max_blocks_per_seq=32,
            batch=2,
        )
        kernel = build_fmha_fwd_paged_prefill(spec)
        self.assertIn("block_table", [p.name for p in kernel.params])

    def test_fmha_splitkv_decode_two_kernel_pipeline(self):
        from kernels import (
            FmhaFwdSplitKvDecodeSpec,
            build_fmha_fwd_splitkv_decode_reduce,
            build_fmha_fwd_splitkv_decode_segment,
        )

        spec = FmhaFwdSplitKvDecodeSpec(
            common=self._common(),
            batch=4,
            num_segments=8,
        )
        seg = build_fmha_fwd_splitkv_decode_segment(spec)
        red = build_fmha_fwd_splitkv_decode_reduce(spec)
        self.assertEqual(
            sorted(p.name for p in seg.params)[:3],
            sorted(["Q", "K", "V"])[:3],
        )
        ll_red = lower_kernel_to_llvm(red, arch="gfx950")
        self.assertIn("@llvm.exp2.f32", ll_red)

    def test_fmha_head_grouping_builds_for_gqa(self):
        from kernels import (
            FmhaFwdHeadGroupingSpec,
            build_fmha_fwd_head_grouping,
        )

        spec = FmhaFwdHeadGroupingSpec(
            common=self._gqa_common(),
            seqlen_q=128,
            seqlen_k=128,
        )
        ll = lower_kernel_to_llvm(build_fmha_fwd_head_grouping(spec), arch="gfx950")
        self.assertIn("@llvm.amdgcn.workgroup.id.z", ll)

    def test_fmha_bwd_uses_atomic_fadd(self):
        from kernels import FmhaBwdSpec, build_fmha_bwd

        spec = FmhaBwdSpec(
            common=self._common(),
            seqlen_q=64,
            seqlen_k=64,
        )
        ll = lower_kernel_to_llvm(build_fmha_bwd(spec), arch="gfx950")
        # 3 atomic accumulators (dQ, dK, dV) per K-step per head dim.
        self.assertGreaterEqual(ll.count("atomicrmw fadd ptr addrspace(1)"), 3)

    def test_fmha_fwd_fp8_emits_cvt_fp8_intrinsic(self):
        from kernels import FmhaFwdFp8Spec, build_fmha_fwd_fp8

        spec = FmhaFwdFp8Spec(
            common=self._common(),
            kv_dtype="fp8e4m3",
            seqlen_q=32,
        )
        ll = lower_kernel_to_llvm(build_fmha_fwd_fp8(spec), arch="gfx950")
        self.assertIn("@llvm.amdgcn.cvt.f32.fp8", ll)


# ---------------------------------------------------------------------
# Sage attention builds
# ---------------------------------------------------------------------


class TestSageAttentionBuilds(unittest.TestCase):
    def _spec(self, quant_mode, *, head_size=64):
        from rocke.helpers.qk_scale import QkScaleSpec
        from kernels import (
            FmhaCommonSpec,
            FmhaShape,
            SageAttentionSpec,
        )

        common = FmhaCommonSpec(
            shape=FmhaShape(head_size=head_size, num_query_heads=8, num_kv_heads=8),
            dtype="f16",
            mask_mode="none",
        )
        return SageAttentionSpec(
            common=common,
            quant_mode=quant_mode,
            q_scale=QkScaleSpec(
                layout="per_block",
                scale_block=16,
                stride_batch=128,
                stride_head=8,
                stride_block=1,
            ),
            k_scale=QkScaleSpec(
                layout="per_block",
                scale_block=64,
                stride_batch=128,
                stride_head=8,
                stride_block=1,
            ),
            seqlen_q=16,
            seqlen_k=64,
        )

    def test_fp16_baseline_no_fp8_cvt(self):
        from kernels.common.sage_attention import build_sage_attention

        ll = lower_kernel_to_llvm(
            build_sage_attention(self._spec("fp16_bf16")), arch="gfx950"
        )
        self.assertNotIn("@llvm.amdgcn.cvt.f32.fp8", ll)

    def test_fp8_variant_uses_fp8_cvt(self):
        from kernels.common.sage_attention import build_sage_attention

        ll = lower_kernel_to_llvm(
            build_sage_attention(self._spec("fp8_bf16")), arch="gfx950"
        )
        self.assertIn("@llvm.amdgcn.cvt.f32.fp8", ll)

    def test_int_variants_add_codebook_params(self):
        from kernels.common.sage_attention import build_sage_attention

        # i4 sage needs head_size=128 (each lane owns one packed byte =
        # two nibbles); i8 sage works at head_size=64.
        for qm, hs in (("i8_fp8_bf16", 64), ("i4_fp8_bf16", 128)):
            kernel = build_sage_attention(self._spec(qm, head_size=hs))
            names = [p.name for p in kernel.params]
            self.assertIn("codebook_k", names, f"qm={qm}")
            self.assertIn("codebook_v", names, f"qm={qm}")


# ---------------------------------------------------------------------
# Sparse attention builds
# ---------------------------------------------------------------------


class TestSparseAttentionBuilds(unittest.TestCase):
    def _common(self):
        from kernels import FmhaCommonSpec, FmhaShape

        return FmhaCommonSpec(
            shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8),
            dtype="f16",
            mask_mode="none",
        )

    def test_jenga_emits_mask_byte_guard(self):
        from kernels import (
            JengaSparseSpec,
            build_jenga_sparse_attention,
        )

        spec = JengaSparseSpec(
            common=self._common(),
            seqlen_q=32,
            seqlen_k=128,
            block_q=1,
            block_k=32,
        )
        ll = lower_kernel_to_llvm(build_jenga_sparse_attention(spec), arch="gfx950")
        self.assertIn("load i8", ll)
        self.assertIn("icmp ne i8", ll)

    def test_vsa_loads_block_count_then_lut(self):
        from kernels import (
            VsaSparseSpec,
            build_vsa_sparse_attention,
        )

        spec = VsaSparseSpec(
            common=self._common(),
            seqlen_q=32,
            seqlen_k=256,
            block_q=1,
            block_k=32,
            max_blocks_per_q=4,
        )
        ll = lower_kernel_to_llvm(build_vsa_sparse_attention(spec), arch="gfx950")
        self.assertGreaterEqual(ll.count("load i32"), 2)


# ---------------------------------------------------------------------
# FmhaKernelBuilder boilerplate API
# ---------------------------------------------------------------------


class TestFmhaKernelBuilder(unittest.TestCase):
    """Tests for the FmhaKernelBuilder boilerplate-killer."""

    def _common(self):
        from kernels.common._fmha_common import FmhaCommonSpec, FmhaShape

        return FmhaCommonSpec(
            shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=2),
            dtype="f16",
            mask_mode="causal",
        )

    def test_signature_matches_old_varlen(self):
        """The builder-generated signature for fmha_varlen must match
        the canonical Q/K/V/O/cu/scale/total/batch/strides ABI exactly."""
        from kernels.common._fmha_common import FmhaKernelBuilder

        kb = FmhaKernelBuilder("probe", self._common())
        kb.add_tensor("Q")
        kb.add_tensor("K")
        kb.add_tensor("V")
        kb.add_tensor("O")
        kb.add_ptr("cu_seqlens_q", dtype="i32")
        kb.add_ptr("cu_seqlens_k", dtype="i32")
        kb.add_scalar("scale_log2", "f32")
        kb.add_scalar("total_q", "i32")
        kb.add_scalar("batch", "i32")
        kb.add_strides("q", "k", "v", "o")
        sig = kb.signature()
        names = [item["name"] for item in sig]
        self.assertEqual(
            names,
            [
                "Q",
                "K",
                "V",
                "O",
                "cu_seqlens_q",
                "cu_seqlens_k",
                "scale_log2",
                "total_q",
                "batch",
                "stride_q_token",
                "stride_q_head",
                "stride_k_token",
                "stride_k_head",
                "stride_v_token",
                "stride_v_head",
                "stride_o_token",
                "stride_o_head",
            ],
        )

    def test_decode_grid_emits_gqa_div(self):
        """When ``num_queries_per_kv > 1`` the grid decode emits a
        divide on head_idx (otherwise it short-circuits to identity).
        """
        from kernels.common._fmha_common import FmhaKernelBuilder

        kb = FmhaKernelBuilder("probe_grid", self._common())
        kb.add_scalar("scale_log2", "f32")
        kb.decode_grid()
        # head_idx = block_id_y, kv_head_idx = head_idx // 4 (HQ=8 / HK=2).
        # Lower and check the IR shows the divide.
        kb.builder.ret()
        ll = lower_kernel_to_llvm(kb.kernel, arch="gfx950")
        # The arith.div lowers to ``sdiv i32 ..., 4``.
        self.assertIn("sdiv i32", ll)

    def test_add_tensor_accepts_fp8_kv_dtype(self):
        """add_tensor with dtype='fp8e4m3' produces an fp8 pointer
        (used by fmha_fwd_fp8 / sage)."""
        from kernels.common._fmha_common import FmhaKernelBuilder

        kb = FmhaKernelBuilder("probe_fp8", self._common())
        kb.add_tensor("K", dtype="fp8e4m3", align=8)
        sig = kb.signature()
        k_entry = next(item for item in sig if item["name"] == "K")
        # The "type" field renders as "ptr<fp8e4m3, global>".
        self.assertIn("fp8e4m3", k_entry["type"])

    def test_tensor_descriptor_naive_3d(self):
        """tensor_descriptor returns a 3-coord descriptor whose
        offset() works for an (token, head, d) triple."""
        from kernels.common._fmha_common import FmhaKernelBuilder

        kb = FmhaKernelBuilder("probe_desc", self._common())
        kb.add_tensor("Q")
        kb.add_strides("q")
        desc = kb.tensor_descriptor("q")
        self.assertEqual(desc.upper_names, ("token", "head", "d"))


class TestAttentionHarnessTimers(unittest.TestCase):
    """The attention benchmark must time every lane with one shared clock.

    The harness keeps both Triton and CK DSL apples-to-apples by:

    1. Allocating one explicit HIP stream per lane.
    2. Routing the Triton call through ``torch.cuda.stream(...)`` so its
       launches land on that stream.
    3. Passing the same HIP stream handle into the CK DSL runner so its
       raw ``hipModuleLaunchKernel`` calls share the stream.
    4. Recording HIP events on that stream via
       :func:`rocke.runtime.time_launches`.

    These tests pin down (1, 3, 4): the timer goes through
    ``time_launches`` with the caller-supplied stream and follows up
    with a per-stream release.
    """

    @staticmethod
    def _load_harness_with_fake_aiter():
        import importlib.util
        import sys
        import types
        from pathlib import Path
        from unittest import mock

        # The harness's reference implementation imports torch at module scope,
        # so it cannot be loaded without torch; skip torch-free instead of
        # erroring. Import torch BEFORE patching sys.modules so it stays in the
        # parent process's module table after ``mock.patch.dict`` exits.
        import_or_skip_until("torch", TICKET)

        # The harness moved into the library tree (builders/); resolve it via the
        # package system (editable-installed) rather than a hardcoded path, then
        # load it under a private name with a fake ``aiter`` injected.
        module_path = importlib.util.find_spec(
            "builders.gfx950.attention.prefill.parity_unified_attention"
        ).origin
        fake_aiter = types.ModuleType("aiter")
        fake_ops = types.ModuleType("aiter.ops")
        fake_triton = types.ModuleType("aiter.ops.triton")
        fake_attention = types.ModuleType("aiter.ops.triton.attention")
        fake_unified = types.ModuleType("aiter.ops.triton.attention.unified_attention")
        fake_unified.use_2d_kernel = lambda *a, **k: True
        fake_unified.unified_attention = lambda *a, **k: None
        modules = {
            "aiter": fake_aiter,
            "aiter.ops": fake_ops,
            "aiter.ops.triton": fake_triton,
            "aiter.ops.triton.attention": fake_attention,
            "aiter.ops.triton.attention.unified_attention": fake_unified,
        }
        spec = importlib.util.spec_from_file_location(
            "rocke_attention_parity_timer_test",
            module_path,
        )
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, modules):
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        return mod

    def test_lane_timer_routes_through_time_launches_with_stream(self):
        from unittest import mock

        mod = self._load_harness_with_fake_aiter()

        calls = []

        def fake_time_launches(fn, *, warmup, iters, stream):
            calls.append(("time_launches", warmup, iters, stream))
            fn()
            return 0.123

        def fake_sync(stream=0):
            calls.append(("sync", stream))

        with mock.patch("rocke.runtime.time_launches", fake_time_launches), mock.patch(
            "rocke.runtime.synchronize_and_release", fake_sync
        ):
            ms = mod._time_lane_ms(
                lambda: calls.append(("launch",)),
                warmup=2,
                attempts=5,
                stream=77,
            )

        self.assertEqual(ms, 0.123)
        self.assertIn(("time_launches", 2, 5, 77), calls)
        # Must release the args bucket for THIS lane's stream, not stream 0.
        self.assertIn(("sync", 77), calls)

    def test_lane_timer_is_the_only_timer(self):
        """Sanity: the harness must NOT also export a torch-event timer.

        Keeping two clocks in the harness is what produced the
        apples-to-oranges Triton-vs-CK comparison the README originally
        called out. Make that contract explicit so a future patch that
        re-introduces a torch-event timer will fail this test.
        """
        mod = self._load_harness_with_fake_aiter()
        self.assertTrue(hasattr(mod, "_time_lane_ms"))
        self.assertFalse(hasattr(mod, "_time_torch_call_loop"))
        self.assertFalse(hasattr(mod, "_time_rocke_call_loop"))


def test_every_declared_budget_names_a_budget_case():
    """A budget key that matches no kernel a budget test builds (name drift from a
    re-tuned selector -- these names carry tokens like wpe2 / persist256 / ksring
    that get re-tuned) would silently drop that kernel's occupancy floor or spill
    allowance. Every ``_MIN_WAVES_PER_SIMD`` key and every kernel this file has a
    measured scratch allowance for must be the name of a kernel some budget case
    (``_BUDGET_CASE_SETS``) builds. The cases are built, not compiled, so the
    check needs no compiler and holds in any selection of this file's tests."""
    built = {case.build().name for cases in _BUDGET_CASE_SETS for case in cases()}
    declared = set(_MIN_WAVES_PER_SIMD) | measured_budget_kernels(
        _MEASURED_BUDGETS_PATH
    )
    orphaned = declared - built
    assert (
        not orphaned
    ), f"budget declared for kernels no budget case builds: {sorted(orphaned)}"


if __name__ == "__main__":
    unittest.main()
