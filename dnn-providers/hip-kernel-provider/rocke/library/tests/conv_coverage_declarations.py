# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What each conv test file covers, for the conv coverage map
(``tests/conv_coverage.py``; ``tests/test_conv_coverage.py`` holds it).

One :class:`Covers` line per claim of a test file (most files make one; a
file with host checks and device checks makes one per level). A new conv test
file needs its line here; a new catalog instance of a family already listed
needs nothing. A family a catalog ships with no numeric evidence declared on
its arch is a :class:`Hole`, with the reason; ``HOLE_FLOOR`` counts them and
only goes down.

Fields of a :class:`Covers`:

- ``tests``: a glob of test files relative to ``library/tests``, or
  ``ctest:<entry>`` for an entry that runs no test file (a C++ host program);
- ``level``: 0 host logic (specs, validators, refusals, dispatch, IR
  structure or golden), 1 host compile (the kernel builds, or compiles, for
  the arch), 2 device numeric per family, 3 device numeric per catalog
  instance (every instance of the family), 4 exhaustive (a full matrix);
- ``directions``, ``algorithms``: space-separated; algorithms are family
  names as the catalogs spell them (fnmatch patterns allowed), ``*`` for all,
  ``catalog`` for every family a catalog ships, ``-`` (with directions ``-``)
  for a file that tests no kernel (tooling, references);
- ``arches``: the target arches the evidence is about, space-separated, ``*``
  for arch-independent host logic. For level 2 and up, the arches on which the
  device cases execute (read from the file's skip conditions);
- ``oracle``: one of :data:`ORACLES`; ``dtypes`` space-separated or ``*``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "DECLARATIONS",
    "FAMILY_BUILDERS",
    "HELPER_ALGORITHMS",
    "HOLES",
    "HOLE_FLOOR",
    "LEVELS",
    "ORACLES",
    "OTHER_FAMILIES",
    "Covers",
    "Hole",
]

LEVELS = (0, 1, 2, 3, 4)
ORACLES = {
    "numpy": "a NumPy reference computed in the test",
    "pinned": "a frozen qualified reference bundle",
    "ir-golden": "sha256 of emitted IR against a golden",
    "ir-structure": "properties of the emitted IR or ISA",
    "engine-parity": "the Python and C++ engines emit the same bytes",
    "host-contract": "host logic: specs, validators, dispatch, launch plans",
    "refusal": "typed refusals of invalid configurations",
    "compile": "the kernel builds and compiles",
    "tooling": "tests of test or benchmark tooling, no kernel",
}


@dataclass(frozen=True)
class Covers:
    """One claim of the test files ``tests`` match (see the module docstring)."""

    tests: str
    level: int
    directions: str
    algorithms: str
    arches: str
    oracle: str
    dtypes: str = "*"


@dataclass(frozen=True)
class Hole:
    """A catalog family with no numeric evidence declared on its arch."""

    arch: str
    direction: str
    algorithm: str
    why: str


# Conv families built outside select_direct_kernel_builder, and their
# direction (a direct variant's name says its own).
OTHER_FAMILIES = {
    "winograd_fwd": "fwd",
    "winograd_fwd_rt": "fwd",
    "winograd_gen": "fwd",
    "winograd_gemm_wmma": "fwd",
    "winograd_fused_1d_wmma": "fwd",
    "deep_fused_conv_pool": "fwd",
    "fwd_split_k_reduce": "fwd",
}
# The kernel module (stem) each of those families is built in, for placing a
# recorded kernel by its builder.
FAMILY_BUILDERS = {
    "conv_winograd_fwd": "winograd_fwd",
    "conv_winograd_fwd_rt": "winograd_fwd_rt",
    "conv_winograd_gen": "winograd_gen",
    "conv_winograd_gemm_wmma": "winograd_gemm_wmma",
    "conv_winograd_fused_1d_wmma": "winograd_fused_1d_wmma",
    "deep_fused_conv_pool": "deep_fused_conv_pool",
    "conv_fwd_split_k_reduce": "fwd_split_k_reduce",
    "conv_direct_nchw_fwd_smallk": "direct_nchw_fwd",
}
# Families that run only as a step of another's launch plan (weight
# transforms, folds, reductions): rows of their own, never a catalog's.
HELPER_ALGORITHMS = frozenset(
    {
        "direct_dgrad_transpose",
        "direct_dgrad_reorganize",
        "direct_dgrad_transpose_rtc",
        "direct_dgrad_reorganize_rtc",
        "direct_split_reduce",
        "direct_wgrad_fold",
        "direct_wgrad_slab_fold",
        "direct_wgrad_reduce",
        "direct_wgrad_ws_reduce",
        "direct_fwd_rr_wfmt",
        "fwd_split_k_reduce",
    }
)

# Arches, as the declarations below spell them.
_942, _950, _1250 = "gfx942", "gfx950", "gfx1250"
_MFMA = f"{_942} {_950}"
_ALL = f"{_942} {_950} {_1250}"
_DIRECT_FWD_MFMA = (
    "direct_grouped direct_nongrouped direct_grouped_halo direct_depthwise "
    "direct_depthwise_col direct_depthwise_spatial direct_depthwise_tiled "
    "direct_split_reduce"
)
_DIRECT_DGRAD_MFMA = (
    "direct_grouped_dgrad direct_depthwise_dgrad direct_depthwise_spatial_dgrad "
    "direct_depthwise_tiled_dgrad direct_grouped_dgrad_mfma"
)
_NCHW = "direct_nchw_*"
C = Covers

# One line per claim, kept as a table.
# fmt: off
DECLARATIONS = (
    # ----- dispatch, catalogs, identities, ABI: host logic of every family -----
    C("dispatch/test_grouped_conv_dispatch.py", 0, "*", "catalog", _ALL, "host-contract"),
    C("dispatch/test_conv_winograd_aot_dispatch.py", 0, "fwd", "winograd_*", _1250, "refusal"),
    C("dispatch/test_conv_winograd_dispatch.py", 0, "fwd", "winograd_*", _1250, "host-contract"),
    C("test_conv_abi.py", 0, "*", "*", "*", "host-contract"),
    C("test_conv_build_signatures.py", 0, "*", "*", "*", "host-contract"),
    C("test_conv_spec_flags.py", 0, "*", "*", "*", "host-contract"),
    C("test_kernel_label.py", 0, "*", "*", "*", "host-contract"),
    C("test_capability_keys.py", 0, "*", "implicit_gemm direct_*", "*", "host-contract"),
    C("test_conv_ir_golden.py", 0, "*", "*", "*", "ir-golden"),
    C("test_conv_platform_regressions.py", 0, "*", "implicit_gemm direct_grouped_dgrad_4c", "*", "ir-golden"),
    C("test_verify_dsl_docs_conv.py", 0, "*", "implicit_gemm direct_grouped_dgrad_4c", "*", "ir-structure"),
    C("test_ceil_div_callers.py", 0, "*", "implicit_gemm direct_grouped*", "*", "ir-structure"),
    C("test_conv_engine_bridge_cpp_refusals.py", 0, "*", "implicit_gemm", "*", "refusal"),
    C("test_conv_engine_bridge_python_lowerer.py", 0, "*", "direct_*", f"{_950} {_1250}", "engine-parity"),
    C("test_conv_engine_bridge_sched.py", 0, "*", "direct_*wmma winograd_gemm_wmma", _1250, "engine-parity"),
    C("test_conv_direct_grouped_backend_parity.py", 0, "*", "direct_*", "*", "engine-parity"),
    C("test_conv_tr_lane_map.py", 0, "*", "direct_*", "*", "host-contract"),
    C("test_conv_reg_knobs.py", 0, "*", "implicit_gemm direct_depthwise_dgrad", "*", "host-contract"),
    C("test_conv_tf32_register_guard.py", 0, "*", "implicit_gemm direct_*", "*", "refusal", "tf32"),
    C("test_conv_tf32_validate_gate.py", 0, "*", "implicit_gemm", "*", "refusal", "tf32"),
    C("test_direct_tf32_plumbing.py", 0, "*", "direct_*", "*", "refusal", "fp32 tf32"),
    C("test_benchmark_tf32_plumbing.py", 0, "*", "implicit_gemm", "*", "host-contract", "tf32"),
    C("test_direct_kernel_cache.py", 0, "*", "direct_*", "*", "host-contract"),
    C("test_conv_reference_contract.py", 0, "fwd", "implicit_gemm", _MFMA, "host-contract"),
    # ----- host compile: the catalogs' instances build -----
    C("test_convolution_forward_aot_packaging.py", 1, "fwd", "catalog", _950, "compile"),
    C("test_convolution_forward_aot_packaging_gfx942.py", 1, "fwd", "catalog", _942, "compile"),
    C("test_gfx1250_conv_fwd_aot_packaging.py", 1, "fwd", "catalog", _1250, "compile"),
    C("test_convolution_backward_data_aot_packaging.py", 1, "dgrad", "catalog", _ALL, "compile"),
    C("test_convolution_backward_filter_aot_packaging.py", 1, "wgrad", "catalog", _950, "compile"),
    C("test_convolution_backward_filter_gfx942_aot_packaging.py", 0, "wgrad", "catalog", _942, "host-contract"),
    # ----- implicit GEMM -----
    C("test_conv_fwd_correctness.py", 2, "fwd", "implicit_gemm", _ALL, "numpy"),
    C("test_conv_fwd_pgr_patch_gpu.py", 2, "fwd", "implicit_gemm", _MFMA, "numpy"),
    C("test_conv_pinned_reference.py", 2, "fwd", "implicit_gemm", _MFMA, "pinned", "fp16 bf16"),
    C("test_conv_implicit_gemm_numeric.py", 2, "fwd", "implicit_gemm", _MFMA, "numpy"),
    C("test_convolution_forward_aot_numeric.py", 2, "fwd", "implicit_gemm direct_depthwise_spatial", _950, "numpy"),
    C("test_conv_implicit_gemm_gfx950_variants.py", 0, "fwd dgrad", "implicit_gemm", _950, "ir-structure"),
    C("test_conv_implicit_gemm_gfx950_variants.py", 2, "fwd dgrad", "implicit_gemm", _950, "numpy"),
    C("test_conv_fwd_split_k.py", 0, "fwd", "implicit_gemm fwd_split_k_reduce", "*", "refusal"),
    C("test_conv_fwd_split_k.py", 2, "fwd", "implicit_gemm fwd_split_k_reduce", f"{_950} {_1250}", "numpy"),
    C("test_conv_fwd_group_merge_gate.py", 0, "fwd", "implicit_gemm", "*", "refusal"),
    C("test_conv_fwd_patch_offsets.py", 0, "fwd", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_fwd_prefetch_global_regs.py", 0, "fwd", "implicit_gemm", _950, "ir-structure"),
    C("test_conv_fwd_tf32.py", 0, "fwd", "implicit_gemm", _MFMA, "ir-structure", "tf32"),
    C("test_img2col_spec.py", 0, "fwd", "implicit_gemm", "*", "host-contract"),
    C("test_conv_aot_grid_limits.py", 0, "*", "implicit_gemm", "*", "host-contract"),
    C("test_conv_implicit_gemm_vector_width.py", 0, "*", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_kouter_fragment_reader.py", 0, "*", "implicit_gemm", "*", "host-contract"),
    C("test_conv_mma_operand_roles.py", 0, "*", "implicit_gemm", "*", "host-contract"),
    C("test_conv_split_k.py", 0, "*", "implicit_gemm", "*", "refusal"),
    C("test_conv_split_k_planner.py", 0, "*", "implicit_gemm", "*", "refusal"),
    C("test_conv_dgrad_correctness.py", 2, "dgrad", "implicit_gemm", _ALL, "numpy"),
    C("test_conv_dgrad_correctness.py", 4, "dgrad", "implicit_gemm", _MFMA, "numpy"),
    C("test_conv_dgrad_patch.py", 0, "dgrad", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_dgrad_spec_policy.py", 0, "dgrad", "implicit_gemm", "*", "refusal"),
    C("test_conv_dgrad_tf32.py", 0, "dgrad", "implicit_gemm", _MFMA, "ir-structure", "tf32"),
    C("test_conv_dgrad_uniform_k_decode.py", 0, "dgrad", "implicit_gemm", _950, "ir-structure"),
    C("test_conv_gradient_contract.py", 0, "dgrad wgrad", "implicit_gemm", _MFMA, "host-contract"),
    C("test_conv_gradient_correctness.py", 2, "dgrad wgrad", "implicit_gemm", _MFMA, "numpy"),
    C("test_conv_wgrad_correctness.py", 0, "wgrad", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_wgrad_correctness.py", 2, "wgrad", "implicit_gemm", _ALL, "numpy"),
    C("test_conv_wgrad_streamk_gpu.py", 2, "wgrad", "implicit_gemm", _MFMA, "numpy"),
    C("test_streamk_sweep_launch.py", 2, "wgrad", "implicit_gemm", _MFMA, "numpy"),
    C("test_conv_split_k_wgrad.py", 0, "wgrad", "implicit_gemm", "*", "refusal"),
    C("test_conv_wgrad_group_merge_gate.py", 0, "wgrad", "implicit_gemm", "*", "refusal"),
    C("test_conv_wgrad_prefetch_addr.py", 0, "wgrad", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_wgrad_prefetch_global_regs.py", 0, "wgrad", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_wgrad_streamk.py", 0, "wgrad", "implicit_gemm", "*", "ir-structure"),
    C("test_conv_wgrad_tf32.py", 0, "wgrad", "implicit_gemm", _MFMA, "ir-structure", "tf32"),
    C("test_conv_wgrad_aot_no_16bit_atomic.py", 0, "wgrad", "implicit_gemm", _950, "refusal"),
    C("test_conv_wgrad_aot_probe.py", 0, "wgrad", "*", _950, "host-contract"),
    C("test_conv_wgrad_aot_zero_dw.py", 0, "wgrad", "*", _950, "host-contract"),
    C("test_conv_wgrad_aot_ws_store.py", 0, "wgrad", "implicit_gemm", _950, "host-contract"),
    C("test_conv_wgrad_ws_store_binding.py", 0, "wgrad", "implicit_gemm", _950, "engine-parity"),
    C("test_convolution_wgrad_label.py", 0, "wgrad", "*", _950, "host-contract"),
    C("test_convolution_wgrad_patch_view.py", 0, "wgrad", "*", _950, "host-contract"),
    C("test_conv_wgrad_grid_reason.py", 0, "wgrad", "*", _950, "host-contract"),
    C("test_conv_wgrad_identity_split_k.py", 0, "wgrad", "implicit_gemm direct_wgrad_*", _950, "host-contract"),
    C("test_dtype_dispatch.py", 0, "*", "implicit_gemm direct_grouped*", _MFMA, "ir-structure"),
    C("test_dtype_dispatch.py", 2, "fwd dgrad", "direct_grouped direct_grouped_dgrad", _MFMA, "numpy"),
    # ----- direct, MFMA arches -----
    C("test_direct_conv_correctness.py", 0, "*", "direct_*", "*", "refusal"),
    C("test_direct_conv_correctness.py", 2, "fwd", _DIRECT_FWD_MFMA, _MFMA, "numpy"),
    C("test_direct_conv_correctness.py", 2, "dgrad", _DIRECT_DGRAD_MFMA, _MFMA, "numpy"),
    C("test_direct_conv_correctness.py", 2, "fwd", "direct_depthwise", _1250, "numpy"),
    C("test_direct_conv_correctness.py", 2, "wgrad", "direct_wgrad_tiled direct_wgrad_gather direct_wgrad_dw direct_wgrad_dw_cols direct_wgrad_dw_mfma direct_wgrad_grouped_mfma direct_wgrad_fold direct_depthwise_wgrad", _950, "numpy"),
    C("test_direct_conv_correctness.py", 2, "wgrad", "direct_wgrad direct_wgrad_small_c direct_wgrad_small_k direct_wgrad_grouped_wmma direct_wgrad_wmma direct_depthwise_wgrad direct_depthwise_wgrad_wmma", _1250, "numpy"),
    C("test_conv_direct_tf32_scalar.py", 0, "fwd dgrad", "direct_depthwise* direct_grouped_dgrad", "*", "refusal", "fp32 tf32"),
    C("test_conv_direct_tf32_scalar.py", 2, "fwd dgrad", "direct_depthwise direct_depthwise_col direct_grouped_dgrad direct_depthwise_dgrad", _MFMA, "numpy", "fp32 tf32"),
    C("test_conv_direct_tf32_mfma.py", 0, "fwd dgrad", "direct_grouped direct_grouped_dgrad_mfma", _MFMA, "ir-structure", "tf32"),
    C("test_conv_direct_tf32_mfma.py", 2, "fwd dgrad", "direct_grouped direct_grouped_dgrad_mfma", _MFMA, "numpy", "tf32"),
    C("test_conv_direct_nongrouped_tf32.py", 0, "fwd", "direct_nongrouped direct_grouped_halo", "*", "ir-structure", "fp32 tf32"),
    C("test_conv_direct_nongrouped_tf32.py", 2, "fwd", "direct_nongrouped", _MFMA, "numpy", "fp32 tf32"),
    C("test_conv_dgrad_4c.py", 0, "dgrad", "direct_grouped_dgrad_4c", _MFMA, "host-contract"),
    C("test_conv_dgrad_4c.py", 2, "dgrad", "direct_grouped_dgrad_4c", _MFMA, "numpy"),
    C("test_conv_dgrad_fused_weights.py", 2, "dgrad", "direct_grouped_dgrad_fused", _MFMA, "numpy"),
    C("test_direct_mfma_dgrad_correctness.py", 2, "dgrad", "direct_grouped_dgrad_fused", _MFMA, "numpy"),
    C("test_conv_dgrad_depthwise_windowed.py", 0, "fwd dgrad", "direct_depthwise_*win", "*", "host-contract"),
    C("test_conv_dgrad_depthwise_windowed.py", 2, "dgrad", "direct_depthwise_dgrad_win", _ALL, "numpy"),
    C("test_conv_dgrad_depthwise_windowed.py", 2, "fwd", "direct_depthwise_win", _950, "numpy"),
    C("test_direct_depthwise_dgrad_v2.py", 2, "dgrad", "direct_depthwise_dgrad", _ALL, "numpy"),
    C("test_direct_depthwise_col_validate.py", 0, "fwd", "direct_depthwise_col", "*", "refusal"),
    C("test_direct_depthwise_wgrad_cachepolicy.py", 0, "wgrad", "direct_depthwise_wgrad", "*", "host-contract"),
    # ----- direct, gfx950 only -----
    C("test_conv_gfx950_wip_cells_numeric.py", 2, "dgrad", "implicit_gemm direct_depthwise_dgrad_win", _950, "numpy"),
    C("test_conv_gfx950_wip_cells_numeric.py", 2, "fwd wgrad", "direct_depthwise_win direct_fwd_flex_mfma direct_split_reduce direct_wgrad_dw direct_wgrad_dw_mfma direct_wgrad_fold", _950, "numpy"),
    C("test_direct_grouped_dw_gfx950.py", 0, "*", "direct_depthwise_* direct_wgrad_dw* direct_*_pp_mfma", _950, "host-contract"),
    C("test_direct_grouped_dw_gfx950.py", 2, "*", "direct_depthwise_win direct_depthwise_dgrad_win direct_depthwise_spatial direct_wgrad_dw direct_wgrad_dw_mfma direct_dgrad_pp_mfma direct_fwd_pp_mfma", _950, "numpy"),
    C("test_direct_fwd_pp_mfma.py", 0, "fwd", "direct_fwd_pp_mfma", "*", "refusal"),
    C("test_direct_fwd_pp_mfma.py", 2, "fwd", "direct_fwd_pp_mfma", _950, "numpy"),
    C("test_direct_dgrad_pp_mfma.py", 0, "dgrad", "direct_dgrad_pp_mfma", "*", "refusal"),
    C("test_direct_dgrad_pp_mfma.py", 2, "dgrad", "direct_dgrad_pp_mfma", _950, "numpy"),
    C("test_direct_fwd_flex_mfma.py", 0, "fwd dgrad", "direct_*_flex_mfma", "*", "refusal"),
    C("test_direct_fwd_flex_mfma.py", 2, "fwd dgrad", "direct_*_flex_mfma direct_split_reduce", _950, "numpy"),
    C("test_direct_fwd_flex_knobs.py", 0, "fwd dgrad", "direct_*_flex_mfma", "*", "host-contract"),
    C("test_direct_fwd_flex_knobs.py", 2, "fwd dgrad", "direct_*_flex_mfma direct_split_reduce", _950, "numpy"),
    C("test_direct_fwd_rr_tap1d.py", 0, "fwd", "direct_fwd_rr_* direct_fwd_tap1d_mfma", "*", "host-contract"),
    C("test_direct_fwd_rr_tap1d.py", 2, "fwd", "direct_fwd_rr_* direct_fwd_tap1d_mfma", _950, "numpy"),
    C("test_direct_fwd_rr_family_refusals.py", 0, "fwd", "direct_fwd_rr_mfma direct_fwd_tap1d_mfma direct_fwd_rowstream_mfma", _950, "refusal"),
    C("test_conv_direct_rr_selection.py", 0, "fwd", "direct_fwd_rr_mfma", _950, "host-contract"),
    C("test_conv_direct_wide_offsets.py", 0, "fwd wgrad", "direct_fwd_rr_mfma direct_fwd_flex_mfma direct_wgrad_tiled", _950, "ir-structure"),
    C("test_convolution_label_builders.py", 0, "fwd dgrad", "direct_* implicit_gemm", _MFMA, "refusal"),
    C("test_dgrad_smallc_mfma.py", 0, "dgrad", "direct_dgrad_smallc_mfma", "*", "host-contract"),
    C("test_dgrad_smallc_mfma.py", 2, "dgrad", "direct_dgrad_smallc_mfma", _950, "numpy"),
    C("test_direct_lds_dma_mfma_caps.py", 0, "*", "direct_*_mfma direct_wgrad_tiled direct_wgrad_gather", _950, "refusal"),
    C("test_fwd_small_mfma.py", 0, "fwd", "direct_fwd_small*_mfma", "*", "host-contract"),
    C("test_fwd_small_mfma.py", 2, "fwd", "direct_fwd_small*_mfma", _950, "numpy"),
    C("test_direct_wgrad_tiled_gather.py", 0, "wgrad", "direct_wgrad_tiled direct_wgrad_gather", _950, "host-contract"),
    C("test_direct_wgrad_tiled_gather.py", 2, "wgrad", "direct_wgrad_tiled direct_wgrad_gather direct_wgrad_fold direct_wgrad_slab_fold", _950, "numpy"),
    C("test_conv_direct_wgrad_tiled_d16.py", 0, "wgrad", "direct_wgrad_tiled", _950, "ir-structure"),
    C("test_conv_direct_wgrad_tiled_l64_offsets.py", 0, "wgrad", "direct_wgrad_tiled", _950, "ir-structure"),
    C("test_conv_wgrad_aot_dw_dtype.py", 0, "wgrad", "direct_wgrad_*", _950, "host-contract"),
    C("test_direct_wgrad_specs.py", 0, "wgrad", "direct_wgrad_*", "*", "host-contract"),
    # ----- direct NCHW (gfx950) -----
    C("test_conv_direct_nchw_validation.py", 0, "*", _NCHW, _950, "refusal"),
    C("test_conv_direct_nchw_dilated_wide.py", 0, "*", _NCHW, _950, "host-contract"),
    C("test_conv_nchw_native_wgrad_gates.py", 0, "wgrad", _NCHW, _950, "refusal"),
    C("test_convolution_nchw_native_packaging.py", 0, "*", _NCHW, _MFMA, "refusal"),
    C("test_conv_direct_nchw_dgrad_fprop.py", 0, "dgrad", "direct_nchw_dgrad_fprop", _950, "host-contract"),
    C("test_conv_direct_nchw_kcyx.py", 0, "fwd dgrad", "direct_nchw_fwd direct_nchw_dgrad_fprop", _950, "refusal"),
    C("test_conv_direct_nchw_kcyx.py", 2, "fwd dgrad", "direct_nchw_fwd direct_nchw_dgrad_fprop", _950, "numpy"),
    C("test_conv_direct_nchw_fwd.py", 2, "fwd dgrad", "direct_nchw_fwd direct_nchw_dgrad direct_split_reduce", _950, "numpy"),
    C("test_conv_direct_nchw_dgrad.py", 2, "dgrad", "direct_nchw_dgrad", _950, "numpy"),
    C("test_conv_direct_nchw_wgrad.py", 2, "wgrad", "direct_nchw_wgrad", _950, "numpy"),
    C("test_conv_direct_nchw_wgrad_per_axis.py", 2, "wgrad", "direct_nchw_wgrad", _950, "numpy"),
    C("test_conv_direct_nchw_dilated.py", 2, "*", "direct_nchw_fwd direct_nchw_dgrad direct_nchw_wgrad", _950, "numpy"),
    C("test_conv_direct_nchw_tails.py", 2, "*", "direct_nchw_fwd direct_nchw_dgrad direct_nchw_wgrad", _950, "numpy"),
    C("test_conv_direct_nchw_dw_fwd.py", 2, "fwd", "direct_nchw_dw_fwd", _950, "numpy"),
    C("test_conv_direct_nchw_dw_bwd.py", 2, "dgrad wgrad", "direct_nchw_dw_* direct_wgrad_fold", _950, "numpy"),
    C("test_conv_direct_nchw_patch.py", 2, "*", "direct_nchw_patch_* direct_wgrad_fold", _950, "numpy"),
    # ----- WMMA and Winograd (gfx1250) -----
    C("test_direct_fwd_wmma.py", 0, "fwd", "direct_fwd_*wmma", _1250, "host-contract"),
    C("test_direct_fwd_wmma.py", 2, "fwd", "direct_fwd_wmma", _1250, "numpy"),
    C("test_direct_fwd_gstream_wmma.py", 0, "fwd", "direct_fwd_gstream_wmma", _1250, "host-contract"),
    C("test_direct_fwd_gstream_wmma.py", 2, "fwd", "direct_fwd_gstream_wmma", _1250, "numpy"),
    C("test_direct_fwd_tapouter_wmma.py", 0, "fwd", "direct_fwd_tapouter_wmma", _1250, "host-contract"),
    C("test_direct_fwd_tapouter_wmma.py", 2, "fwd", "direct_fwd_tapouter_wmma", _1250, "numpy"),
    C("test_direct_dw_fwd_wmma.py", 0, "fwd", "direct_dw_fwd_wmma", _1250, "host-contract"),
    C("test_direct_dw_fwd_wmma.py", 2, "fwd", "direct_dw_fwd_wmma", _1250, "numpy"),
    C("test_fwd_small_wmma.py", 0, "fwd", "direct_fwd_small*_wmma", _1250, "host-contract"),
    C("test_fwd_small_wmma.py", 2, "fwd", "direct_fwd_small*_wmma", _1250, "numpy"),
    C("test_direct_depthwise_fwd_cpl.py", 0, "fwd", "direct_depthwise", _1250, "host-contract"),
    C("test_direct_depthwise_fwd_cpl.py", 2, "fwd", "direct_depthwise", _1250, "numpy"),
    C("test_direct_dgrad_wmma.py", 0, "dgrad", "direct_dgrad_wmma", _1250, "host-contract"),
    C("test_direct_dgrad_wmma.py", 2, "dgrad", "direct_dgrad_wmma", _1250, "numpy"),
    C("test_dgrad_stem_wmma.py", 0, "dgrad", "direct_dgrad_patch_wmma direct_dgrad_smallc_wmma", _1250, "host-contract"),
    C("test_dgrad_stem_wmma.py", 2, "dgrad", "direct_dgrad_patch_wmma direct_dgrad_smallc_wmma", _1250, "numpy"),
    C("test_direct_wgrad_wmma.py", 0, "wgrad", "direct_wgrad_wmma", _1250, "host-contract"),
    C("test_direct_grouped_wgrad_wmma.py", 0, "wgrad", "direct_wgrad_grouped_wmma", _1250, "host-contract"),
    C("test_direct_dw_wgrad_wmma.py", 0, "wgrad", "direct_depthwise_wgrad_wmma", _1250, "host-contract"),
    C("test_direct_wgrad_refusals.py", 0, "wgrad", "direct_wgrad*", _1250, "refusal"),
    C("test_direct_wgrad_small_k.py", 0, "wgrad", "direct_wgrad_small_k", _1250, "host-contract"),
    C("test_conv_winograd_fwd_cpu.py", 0, "fwd", "winograd_fwd", _1250, "host-contract"),
    C("test_conv_winograd_fwd_rt_cpu.py", 0, "fwd", "winograd_fwd_rt", _1250, "host-contract"),
    C("test_conv_winograd_gen_cpu.py", 0, "fwd", "winograd_*", _1250, "host-contract"),
    C("test_conv_winograd_select.py", 0, "fwd", "winograd_*", _1250, "host-contract"),
    C("test_conv_winograd_gemm_wmma.py", 0, "fwd", "winograd_gemm_wmma", _1250, "host-contract"),
    C("test_conv_winograd_gemm_wmma.py", 2, "fwd", "winograd_gemm_wmma", _1250, "numpy"),
    C("test_conv_winograd_fwd_gpu.py", 2, "fwd", "winograd_fwd", _1250, "numpy"),
    C("test_conv_winograd_fwd_rt_gpu.py", 2, "fwd", "winograd_fwd_rt", _1250, "numpy"),
    C("test_conv_winograd_gen_gpu.py", 2, "fwd", "winograd_gen", _1250, "numpy"),
    C("test_conv_winograd_dispatch_gpu.py", 2, "fwd", "winograd_*", _1250, "numpy"),
    # ----- C++ host programs (library/cpp/tests) -----
    C("ctest:rocke_conv_implicit_gemm_spec_guards", 0, "fwd", "implicit_gemm", _950, "refusal"),
    C("ctest:rocke_conv_implicit_gemm_dgrad_spec_guards", 0, "dgrad", "implicit_gemm", "*", "refusal"),
    C("ctest:rocke_conv_direct_fwd_pp_mfma_host", 0, "fwd", "direct_fwd_pp_mfma", _950, "refusal"),
    C("ctest:rocke_conv_direct_fwd_flex_mfma_host", 0, "fwd", "direct_fwd_flex_mfma", _950, "refusal"),
    C("ctest:rocke_conv_direct_fwd_rr_mfma_host", 0, "fwd", "direct_fwd_rr_mfma", _950, "refusal"),
    C("ctest:rocke_conv_direct_fwd_tap1d_mfma_host", 0, "fwd", "direct_fwd_tap1d_mfma", _950, "refusal"),
    C("ctest:rocke_conv_direct_dgrad_pp_mfma_host", 0, "dgrad", "direct_dgrad_pp_mfma", _950, "refusal"),
    C("ctest:rocke_conv_direct_dw_dgrad_host", 0, "dgrad", "direct_depthwise_dgrad*", "*", "refusal"),
    C("ctest:rocke_conv_direct_wgrad_refusals_host", 0, "wgrad", "direct_wgrad*", _1250, "refusal"),
    C("ctest:rocke_conv_direct_nchw_host", 0, "*", _NCHW, _950, "refusal"),
    # ----- references and tooling: no kernel -----
    C("test_conv_problem_reference.py", 0, "-", "-", "*", "tooling"),
    C("test_nchw_conv_ref.py", 0, "-", "-", "*", "tooling"),
    C("test_conv_fill.py", 0, "-", "-", "*", "tooling"),
    C("test_conv_batch_and_miopen_parse.py", 0, "-", "-", "*", "tooling"),
    C("test_run_conv_shards.py", 0, "-", "-", "*", "tooling"),
    C("test_early_stop.py", 0, "-", "-", "*", "tooling"),
    C("test_wgrad_cached_candidate_filter.py", 0, "-", "-", "*", "tooling"),
    C("test_conv_coverage.py", 0, "-", "-", "*", "tooling"),
    C("test_aot_launch_zeroing.py", 0, "-", "-", "*", "tooling"),
    C("test_fwd_merge_window.py", 0, "-", "-", "*", "tooling"),
    # The per-instance numeric check, once it lands:
    # C("test_conv_instance_numeric.py", 3, "*", "catalog", _950, "numpy"),
)
# fmt: on

# Catalog families with no numeric evidence declared on their arch. Closing
# one: declare the test that launches it, delete the hole, lower HOLE_FLOOR.
HOLES = (
    Hole(
        _1250,
        "fwd",
        "direct_depthwise_col",
        "the wave32 depthwise forward tests launch direct_depthwise only",
    ),
    Hole(
        _1250,
        "fwd",
        "direct_depthwise_spatial",
        "the wave32 depthwise forward tests launch direct_depthwise only",
    ),
    Hole(
        _1250,
        "fwd",
        "direct_depthwise_tiled",
        "the wave32 depthwise forward tests launch direct_depthwise only",
    ),
    Hole(
        _942,
        "dgrad",
        "direct_dgrad_mfma_rtc",
        "the MFMA dgrad tests launch the compile-time-channel variants, not rtc",
    ),
    Hole(
        _950,
        "dgrad",
        "direct_dgrad_mfma_rtc",
        "the MFMA dgrad tests launch the compile-time-channel variants, not rtc",
    ),
    Hole(
        _942,
        "wgrad",
        "direct_wgrad_dw_cols",
        "direct wgrad numerics run on gfx950 and gfx1250 only; gfx942 has "
        "packaging checks",
    ),
)
HOLE_FLOOR = 6
