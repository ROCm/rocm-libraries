# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The attention tuning space as data: knob axes, codepath knobs,
production stacks, and the knobs held out of the space.

Nothing here walks or builds a spec: the axis helpers and the walk are the
shared :mod:`rocke.dispatch.tuning`, and :mod:`.unified_rules` /
:mod:`.dense_rules` decide legality.
"""

from __future__ import annotations

from typing import Mapping, Tuple

from kernels.common.attention_dense_decode import NONPERSIST_DECODES, PERSIST_DECODES
from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    gfx950_dense_tile_legality,
)

from rocke.dispatch.tuning.axes import (  # noqa: F401  (re-exported for the rules)
    KnobAxis,
    Knobs,
    axis_knob_names,
    choices as _choices_axis,
    flag as _flag,
    gated as _gated,
    knob_requirements,
    sorted_items as _items,
    values as _values,
)


# AMDGPU ``sched_barrier`` ABI: 0 is a full fence, and each bit lets one
# instruction class cross it (ALU, VALU, SALU, MFMA, VMEM, VMEM rd, VMEM wr,
# DS, DS rd, DS wr, transcendental). 0x108 is MFMA + DS-read.
_SCHED_BARRIER_MASKS = (0x0,) + tuple(1 << bit for bit in range(11)) + (0x108,)
# The kernel clamps the group count to the per-tile MFMA count.
_SOFTMAX_INTERLEAVE_GROUPS = (1, 2, 4, 8, 16)
# Pad width in halves; a multiple of 8 keeps b128 LDS access aligned.
_KQ_LDS_PAD_HALVES = (8, 16, 24, 32)
# Multiples of the 32x32x8 QK k-step; the kernel rejects widths that do not
# split head_size into at least two slices.
_K_SLICE_HD = (8, 16, 32, 64)

# The LDS-saving knobs lead as enablers: once they are decided, every later
# axis only grows the LDS footprint, so the LDS budget prunes like a validator.
_GFX950_2D_AXES: Tuple[KnobAxis, ...] = (
    _flag("use_fp8_mfma_qk", enabler=True),
    _flag("use_fp8_mfma_pv", enabler=True),
    _flag("use_register_pv", enabler=True),
    _flag("use_q_direct_reg", enabler=True),
    _flag("use_k_single_buffer", enabler=True),
    _flag("use_transposed_scalar_state"),
    _flag("use_transposed_invariant_hoist"),
    _flag("use_transposed_mask_once"),
    _flag("use_transposed_half_local_pv"),
    _flag("use_mfma32_skip_legacy_qreg"),
    _flag("use_transposed_mask_limit"),
    _flag("use_mask_phase_split"),
    _flag("use_agpr_alloc_zero"),
    _flag("use_grouped_kv2_softmax"),
    _flag("use_fast_paged_kv_desc"),
    _flag("use_early_v_schedule"),
    _flag("use_v_double_buffer"),
    _flag("use_staggered_iter_wait"),
    _values("kv_ring_depth", 2, (2, 3)),
    _flag("use_q_reread"),
    _flag("use_qblock_reverse"),
    _gated("use_kq_lds_pad", {"kq_lds_pad_halves": _KQ_LDS_PAD_HALVES}),
    _gated("use_sched_barrier", {"sched_barrier_mask": _SCHED_BARRIER_MASKS}),
    KnobAxis(
        "use_softmax_mfma_interleave",
        ((),)
        + tuple(
            (("use_softmax_mfma_interleave", True), ("softmax_interleave_mode", m))
            for m in (0, 1)
        )
        + tuple(
            (
                ("use_softmax_mfma_interleave", True),
                ("softmax_interleave_mode", 2),
                ("softmax_interleave_groups", g),
            )
            for g in _SOFTMAX_INTERLEAVE_GROUPS
        ),
    ),
)

_GFX942_2D_AXES: Tuple[KnobAxis, ...] = (
    _flag("use_q_direct_global", enabler=True),
    _gated(
        "use_conflict_free_v_store",
        {
            "use_conflict_free_v_store_split": (True, False),
            "use_conflict_free_v_ck_vlds": (True, False),
        },
        enabler=True,
    ),
    _flag("use_conflict_free_v"),
    _flag("use_mfma_32x32"),
    _flag("use_fp8_mfma_qk"),
    _flag("use_fp8_mfma_pv"),
    _flag("use_register_pv"),
    _flag("use_transposed_scalar_state"),
    _flag("use_transposed_invariant_hoist"),
    _flag("use_transposed_mask_once"),
    _flag("use_transposed_half_local_pv"),
    _flag("use_mfma32_skip_legacy_qreg"),
    _flag("use_transposed_mask_limit"),
    _flag("use_grouped_kv2_softmax"),
    _flag("use_fast_paged_kv_desc"),
    _flag("use_early_v_schedule"),
    _flag("use_agpr_alloc_zero"),
    _flag("use_k_single_buffer"),
    _gated("use_k_sliced_ring", {"ring_depth": (2, 3), "k_slice_hd": _K_SLICE_HD}),
    _flag("use_k_sliced_ldsseq"),
    _flag("use_iglp_opt"),
    _flag("use_qk_pv_sched_group_barrier"),
    _flag("use_v_hbm_direct"),
    _flag("use_global_load_lds_k"),
    _values("kv_cache_policy", "stream", ("stream", "all", "global", "nt")),
    _flag("use_q_major_grid"),
    _flag("use_qblock_reverse"),
    _flag("use_causal_mask_phase_split"),
)

# The gfx942 4-warp GQA builders read one tuning knob, the q-block order.
_GFX942_4WARP_AXES: Tuple[KnobAxis, ...] = (_flag("use_qblock_reverse"),)

# The K/V cache policy's base value follows the problem (``_kv_cache_policy_3d``).
# Combinations the spec rejects (e.g. a K/V layout knob without paged fp16/bf16
# K/V) are dropped.
_3D_AXES: Tuple[KnobAxis, ...] = (
    _flag("use_wide_kv_load"),
    _choices_axis("kv_cache_policy", ("stream", "all")),
    _flag("use_kv_lds_swizzle"),
    _flag("use_wave_page_id_load"),
)
_GFX950_3D_AXES: Tuple[KnobAxis, ...] = _3D_AXES + (_flag("use_scalar_reduce"),)

# Dense-kernel spec fields the tuning space never varies. Problem fields come
# from the request; variant fields are fixed by the registered dense candidate
# (gfx950: the grid or persistent body, wide DMA under persistent and the
# qb_minor order under grid; gfx942: its tuned candidate sweeps persistence too,
# its qbminor candidate scopes the grid axes out); ``waves_per_eu`` is
# walked by its own loop, as on the unified paths. The tile is swept on both.
DENSE_PROBLEM_FIELDS = frozenset(
    {
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
        "head_size",
        "causal",
        "dtype",
        "sliding_window",
        "ragged",
        "varlen",
        "paged",
        "block_size",
        "num_kv_blocks",
        "use_sinks",
        "causal_bottom_right",
        # A fact of the target GPU, not a tuning choice: the base spec keeps
        # its default (8 XCDs).
        "chiplet_num_xcds",
    }
)
# Problem fields only some arches' dense specs declare: the band's right bound
# (gfx950 only), the additive bias, and the KV storage format, which both dense
# kernels now carry on the shared fp8 sync-dequant loader. The storage format is
# set from the request and never swept -- a tuning point must not change the KV
# cache's storage format.
# gfx942's ``use_bias_x4`` (the bias load width) is not a
# request fact but is classed here on purpose: no axis sweeps it, no pin can name
# it, the kernel's policy resolves it, and it must stay None with the bias off, so
# it is inert on every stored (bias-off) id. Listing it here keeps it out of the
# defaults fingerprint, so every gfx942 dense tuning id stays what it was before the
# field existed. Sweeping it later means moving it to an axis, which re-keys every
# gfx942 dense id: document that like the ``v_reg_prefetch`` migration in AGENTS.md.
DENSE_ARCH_PROBLEM_FIELDS: Mapping[str, frozenset] = {
    "gfx950": frozenset({"right_bound", "use_additive_bias", "kv_storage_dtype"}),
    "gfx942": frozenset({"use_additive_bias", "use_bias_x4", "kv_storage_dtype"}),
}
DENSE_VARIANT_FIELDS: Mapping[str, frozenset] = {
    "gfx950": frozenset({"persistent", "wide_lds_dma"}),
    "gfx942": frozenset(),
}
# Optional extra outputs each dense kernel implements. Set from the request, like
# problem fields, and never swept: a tuning point must not add or drop an output.
DENSE_OUTPUT_FIELDS: Mapping[str, frozenset] = {
    "gfx950": frozenset({"emit_lse"}),
    "gfx942": frozenset({"emit_lse"}),
}
DENSE_LOOP_FIELDS = frozenset({"waves_per_eu"})
# Knobs with nothing to sweep: the validator accepts a single value, or (gfx942
# ``lazy_rescale``) the body never reads the field and only the name changes.
DENSE_UNTUNABLE_KNOBS: Mapping[str, frozenset] = {
    "gfx950": frozenset({"lds_num_buffers"}),
    "gfx942": frozenset({"lazy_rescale"}),
}
# Axes whose values are relative to the base spec (request or policy derived),
# so a choice may equal a dataclass default; the base-equal choice is pruned.
DENSE_BASE_RELATIVE_KNOBS = frozenset(
    {"num_persistent", "persistent", "block_m", "block_n"}
)

_DENSE_LDS_PADS = (0, 8, 16, 24, 32)
_DENSE_LAZY_THRESHOLDS = (1.0, 2.0, 4.0)
_DENSE_EXP_PER_PV_STEP = (1, 2, 3, 4)
_DENSE_PV_SCHED_DS_READS = (1, 2, 3, 4)
# KV-segment split of the default grid (1 = no split).
_DENSE_KV_SEGMENTS = (2, 4, 8)
# Symbolic persistent-CTA counts, resolved against the problem by
# :func:`resolve_dense_num_persistent` (the ``tile_policy="2x"`` pattern).
_NUM_PERSISTENT_MULTIPLES = ("half", "0.75x", "1.25x", "1.5x", "1.75x", "2x")
_GFX950_NUM_PERSISTENT_POLICIES = _NUM_PERSISTENT_MULTIPLES + (
    "gqa_pair",
    "gqa_pair_2phase",
    "work",
)
# gfx942 has no gqa_pair decodes, so none of their exact CTA counts.
_GFX942_NUM_PERSISTENT_POLICIES = _NUM_PERSISTENT_MULTIPLES + ("work",)
_GFX942_LDS_ROW_PADS = (0, 4, 8, 12, 16, 24, 32)
_GFX942_V_ROW_PADS = (0, 8, 16, 32, 64)
_GFX942_BLOCK_M = (32, 64, 128, 256, 512)
_GFX942_BLOCK_N = (32, 64, 128, 256)
# Derive the gfx950 block_m / block_n axes from gfx950_dense_tile_legality so
# the axis and the LDS predicate are always in sync.  The legality function is
# the single source of truth: the axes below, the supports_attention_dense gate,
# and (via this import) the tuning sweep all reference the same budget model.
_GFX950_LEGAL_TILES: dict = {
    hs: gfx950_dense_tile_legality(head_size=hs) for hs in (64, 128)
}
_GFX950_BLOCK_M: tuple = tuple(
    sorted({bm for tiles in _GFX950_LEGAL_TILES.values() for bm, bn in tiles})
)
_GFX950_BLOCK_N: tuple = tuple(
    sorted({bn for tiles in _GFX950_LEGAL_TILES.values() for bm, bn in tiles})
)


def _num_persistent_axis(policies: Tuple[str, ...]) -> KnobAxis:
    return KnobAxis(
        "num_persistent", ((),) + tuple((("num_persistent", p),) for p in policies)
    )


def _decode_axis(name: str, registry: Mapping, supported) -> KnobAxis:
    """``name`` over the registry's decodes (in registry order) that the arch's
    spec accepts; ``auto`` is the default."""
    return _values(name, "auto", tuple(d for d in registry if d in supported))


# One axis per spec field. The PV scheduling knobs lead as enablers: IGLP needs
# the manual fence and sched_group template off, and a manual one needs IGLP
# off, so each can only be reached once the others are decided. Then
# prerequisites-first: the tile sets the query-block count the CTA counts and
# decodes are exact for, persist_decode's gqa_pair modes need an exact
# num_persistent, interleave is read only on the resolved qb_major decode,
# nonpersist_decode only by the grid body, and the fence mask / DS-read count /
# rescale threshold follow their parents.
_GFX950_DENSE_AXES: Tuple[KnobAxis, ...] = (
    _values("pv_sched_fence", None, (True, False), enabler=True),
    _values("pv_sched_group_template", None, (True, False), enabler=True),
    _values("iglp_mode", None, (-1, 0, 1), enabler=True),
    _choices_axis("block_m", _GFX950_BLOCK_M),
    _choices_axis("block_n", _GFX950_BLOCK_N),
    _num_persistent_axis(_GFX950_NUM_PERSISTENT_POLICIES),
    _decode_axis(
        "persist_decode",
        PERSIST_DECODES,
        Gfx950AttentionDenseSpec.supported_persist_decodes(),
    ),
    _flag("interleave"),
    _decode_axis(
        "nonpersist_decode",
        NONPERSIST_DECODES,
        Gfx950AttentionDenseSpec.supported_nonpersist_decodes(),
    ),
    _values("lazy_rescale", True, (False,)),
    _values("lazy_rescale_threshold", 8.0, _DENSE_LAZY_THRESHOLDS),
    _values("pv_sched_fence_mask", 0, _SCHED_BARRIER_MASKS),
    _values("pv_sched_group_ds_read", 2, _DENSE_PV_SCHED_DS_READS),
    _values("lds_k_row_pad", 8, _DENSE_LDS_PADS),
    _values("lds_v_row_pad", 32, _DENSE_LDS_PADS),
    _values("lds_k_group_pad", 8, _DENSE_LDS_PADS),
    _values("use_exp2_fast", True, (False,)),
    _values("exp_per_pv_step", None, _DENSE_EXP_PER_PV_STEP),
    _values("partial_vmcnt_prefetch", True, (False,)),
    _values("pv_priority", 1, (0, 1, 2, 3)),
    _values("pv_loop_order", None, ("d_major", "k_major")),
    _values("causal_diag_split", True, (False,)),
    _values("o_store_width", 4, (1, 2, 4)),
    _values("kv_segments", 1, _DENSE_KV_SEGMENTS),
    _flag("scalar_dma_offset"),
    _flag("scalar_mask_key"),
)

# On gfx942's tuned dense candidate persistent is a knob here as well as the tile
# (block_m, block_n); the qbminor candidate scopes it out (dense_rules.py). The LDS-saving knobs
# lead as enablers: they can bring an otherwise over-budget tile under the LDS
# limit (e.g. D64 block_n=256 fits only with lds_k_group_pad=0). Then
# prerequisites-first: independent K double buffering and V register prefetch
# need the BF16 D128 CFVST body (on by default) on the persistent grid. Exp2
# policy reads persistent, v_row_pad policy reads
# block_n, a non-derived v_row_pad needs the swizzle off, interleave is read
# only on the resolved qb_major decode, nonpersist_decode only on the
# non-persistent grid, iglp_mode / the PV fence follow iglp, and qk_lookahead
# comes last: it needs KDB, VPF, the diagonal split, lds_row_pad 0 and block_m
# 256, and dispatch offers it only with the xcd_local persist_decode
# (dense_rules.py ``_gfx942_dense_pairing``; the kernel accepts any decode).
_GFX942_DENSE_AXES: Tuple[KnobAxis, ...] = (
    _values("use_cfvst", None, (True, False), enabler=True),
    _values("lds_row_pad", 8, _GFX942_LDS_ROW_PADS, enabler=True),
    _values("lds_k_group_pad", 8, _DENSE_LDS_PADS, enabler=True),
    _values("lds_num_buffers", 1, (2,)),
    _flag("v_reg_prefetch"),
    _choices_axis("persistent", (True, False)),
    _choices_axis("block_m", _GFX942_BLOCK_M),
    _choices_axis("block_n", _GFX942_BLOCK_N),
    _num_persistent_axis(_GFX942_NUM_PERSISTENT_POLICIES),
    _decode_axis(
        "persist_decode",
        PERSIST_DECODES,
        Gfx942AttentionDenseSpec.supported_persist_decodes(),
    ),
    _flag("interleave"),
    _decode_axis(
        "nonpersist_decode",
        NONPERSIST_DECODES,
        Gfx942AttentionDenseSpec.supported_nonpersist_decodes(),
    ),
    _values("use_v_swizzle", None, (True, False)),
    _values("v_row_pad", None, _GFX942_V_ROW_PADS),
    _values("use_exp2_fast", None, (True, False)),
    _flag("iglp"),
    _values("iglp_mode", 0, (0, 1)),
    _values("pv_sched_fence_mask", None, _SCHED_BARRIER_MASKS),
    _values("pv_priority", 0, (0, 1, 2, 3)),
    _values("pv_loop_order", "d_major", ("d_major", "k_major")),
    _values("o_store_width", 4, (1, 2, 4)),
    _values("causal_diag_split", False, (True,)),
    _values("kv_segments", 1, _DENSE_KV_SEGMENTS),
    _values("window_wave_skip", False, (True,)),
    _values("qk_lookahead", False, (True,)),
)

# RDNA WMMA (gfx11/gfx12) prefill (``WmmaFmhaFwdV2Spec``) fields the space never
# varies: the head-width buckets, mask class, bias kind, score features, layout
# (with hipDNN's ``dense_q`` / ``seqused_q`` query-side options) and K/V storage
# all come from the request.
WMMA_PROBLEM_FIELDS = frozenset(
    {
        "dtype",
        "head_dim",
        "head_dim_v",
        "mask",
        "bias",
        "use_softcap",
        "use_sinks",
        "use_alibi",
        "use_qq_bias",
        "layout",
        "page_block_size",
        "dense_q",
        "seqused_q",
        "kv_dtype",
        "name",
    }
)
# The policy spells every prefill knob out (``block_m`` and ``wave_pair``
# included), so each axis offers every setting and the base-equal choice is
# pruned; the validator drops a wave-pair setting the head widths or the family
# cannot run (gfx11 splits any width above 128; the pair needs multiples of 32).
_RDNA_WMMA_AXES: Tuple[KnobAxis, ...] = (
    _choices_axis("block_m", (32, 64, 128)),
    _choices_axis("wave_pair", (True, False)),
    _choices_axis("block_n", (16, 32, 64)),
    _choices_axis("waves_per_eu", (0, 1, 2, 4)),
    _choices_axis("scheduler_strategy", (None, "max-ilp")),
    _choices_axis("lazy_rescale", (True, False)),
    _choices_axis("k_pad", (0, 8, 16)),
    _choices_axis("v_pad", (0, 8, 16)),
    _choices_axis("cta_order", ("hqb", "hbq")),
)

# RDNA WMMA split-KV decode (``WmmaFmhaDecodeSpec``) fields the space never
# varies: the bucket, bias kind, score features, layout and K/V storage come
# from the request; ``wmma_family`` records which family resolved the knobs.
WMMA_DECODE_PROBLEM_FIELDS = frozenset(
    {
        "head_size",
        "dtype",
        "bias",
        "softcap",
        "sinks",
        "alibi",
        "qq_bias",
        "kv_dtype",
        "layout",
        "page_block_size",
        "name",
    }
)
WMMA_DECODE_PATH_FIELDS = frozenset({"wmma_family"})
# The policy resolves every decode knob per family and bucket
# (``resolve_wmma_fmha_decode_spec``), so each axis offers every setting.
_RDNA_WMMA_DECODE_AXES: Tuple[KnobAxis, ...] = (
    _choices_axis("num_waves", (1, 2, 4, 8)),
    _choices_axis("dv_split", (1, 2, 4)),
    _choices_axis("q_mode", ("reg", "lds")),
    _choices_axis("v_store_early", (True, False)),
    _choices_axis("prefetch", (True, False)),
    _choices_axis("lockstep", (True, False)),
    _choices_axis("scheduler_strategy", (None, "max-ilp")),
    _choices_axis("waves_per_eu", (0, 1, 2, 4)),
    _choices_axis("fp8_cvt", (True, False)),
    _choices_axis("tanh_fast", (True, False)),
)

# Axes cover every tuning field; ones an arch rejects are pruned at once.
_AXES: Mapping[Tuple[str, str], Tuple[KnobAxis, ...]] = {
    ("gfx950", "2d"): _GFX950_2D_AXES,
    ("gfx942", "2d"): _GFX942_2D_AXES,
    ("gfx950", "3d"): _GFX950_3D_AXES,
    ("gfx942", "3d"): _3D_AXES,
    ("gfx950", "dense"): _GFX950_DENSE_AXES,
    ("gfx942", "dense"): _GFX942_DENSE_AXES,
    **{
        (arch, path): axes
        for arch in ("gfx11-generic", "gfx1151", "gfx12-generic", "gfx1201")
        for path, axes in (
            ("wmma", _RDNA_WMMA_AXES),
            ("wmma_decode", _RDNA_WMMA_DECODE_AXES),
        )
    },
}

# Knobs fixed by the geometry variant's codepath rather than enumerated.
_CODEPATH_KNOBS: Mapping[Tuple[str, str], Mapping[str, object]] = {
    ("gfx950", "wide32"): {"use_mfma_32x32": True},
    ("gfx950", "transposed32"): {
        "use_mfma_32x32": True,
        "use_transposed_qk_32x32": True,
    },
    ("gfx942", "wide32x8"): {"use_mfma_32x32x8": True},
    ("gfx942", "transposed_x8"): {
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
    },
}

# Kernel knobs held out of the feasible space until an fp32-reference sweep
# passes: gfx942 transposed-x8 K-HBM-direct prefill produced wrong outputs.
# Admitting use_k_hbm_direct also needs the selector to drop it for i64 caches:
# its spec refuses use_i64_kv_addr.
KNOWN_WRONG_KNOBS: Mapping[str, frozenset] = {
    "gfx942": frozenset({"use_k_hbm_direct"}),
    "gfx950": frozenset(),
}

# Knobs the kernels document as measured dead ends. They are not
# KNOWN_WRONG_KNOBS: outputs are correct, so the full sweep still samples
# them. Production stacks simply do not turn them on.
#   gfx950 use_q_reread       -- "[TESTED: dead end, kept gated]": slower, no
#                                occupancy gain.
#   gfx942 use_conflict_free_v -- the synchronous gather store is several times
#                                slower; use_conflict_free_v_store supersedes it.
DEAD_END_KNOBS: Mapping[str, frozenset] = {
    "gfx950": frozenset({"use_q_reread"}),
    "gfx942": frozenset({"use_conflict_free_v"}),
}


# Production sweep: the hand-curated stacks per (arch, codepath), walked
# exhaustively. Codepath base knobs (_CODEPATH_KNOBS) are applied on top.
_R4_S1 = {
    "use_transposed_scalar_state": True,
    "use_transposed_invariant_hoist": True,
    "use_transposed_mask_once": True,
}
_R4_MLIM = {**_R4_S1, "use_transposed_mask_limit": True}
_R4_HLPV = {
    **_R4_MLIM,
    "use_transposed_half_local_pv": True,
    "use_mfma32_skip_legacy_qreg": True,
}
_VDBUF = {"use_v_double_buffer": True}
_VDBUF_STGW = {**_VDBUF, "use_staggered_iter_wait": True}
_PROD_SCHED_BARRIER_MASKS = (0x0, 0x008, 0x108)
_SWZ_WPID = {"use_kv_lds_swizzle": True, "use_wave_page_id_load": True}

# The longest-first q-block order production ships for some causal prefill
# problems (``_enable_qblock_reverse``): a ``qrev`` stack on each 2D codepath, which
# is that codepath's baseline with the order on. It does not stack the order on the
# other production options (scalar state, mask optimizations), so a sweep need not
# contain the exact spec production selects for a cohort. It is not the walk's lead (the
# default spec of a variant stays the ascending order): the hipDNN catalog packs
# each pinned variant's default spec for every problem size, and the order pays only
# above one resident wave.
_QREV = {"use_qblock_reverse": True}

_PRODUCTION_STACKS: Mapping[Tuple[str, str], Tuple[Tuple[str, Mapping], ...]] = {
    ("gfx950", "narrow"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("regpv", {"use_register_pv": True}),
        ("fp8qk", {"use_fp8_mfma_qk": True}),
        ("fp8pv", {"use_fp8_mfma_pv": True}),
        ("fp8both", {"use_fp8_mfma_qk": True, "use_fp8_mfma_pv": True}),
        ("early_v", {"use_early_v_schedule": True}),
        ("vdbuf", _VDBUF),
        ("vdbuf_stgw", _VDBUF_STGW),
    )
    + tuple(
        (
            f"{prefix}schedb_{mask:#x}",
            {**extra, "use_sched_barrier": True, "sched_barrier_mask": mask},
        )
        for mask in _PROD_SCHED_BARRIER_MASKS
        for prefix, extra in (("", {}), ("vdbuf_", _VDBUF))
    ),
    ("gfx950", "wide32"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("early_v", {"use_early_v_schedule": True}),
        ("vdbuf", _VDBUF),
        ("vdbuf_stgw", _VDBUF_STGW),
    ),
    ("gfx950", "transposed32"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("scalar", {"use_transposed_scalar_state": True}),
        ("r4_s1", _R4_S1),
        ("r4_s1_mlim", _R4_MLIM),
        ("r4_hlpv", _R4_HLPV),
        ("early_v", {"use_early_v_schedule": True}),
        ("vdbuf", _VDBUF),
        ("vdbuf_stgw", _VDBUF_STGW),
        ("ksb", {"use_k_single_buffer": True}),
        ("ksb_qdreg", {"use_k_single_buffer": True, "use_q_direct_reg": True}),
        ("ring3", {"kv_ring_depth": 3}),
        ("qdreg", {"use_q_direct_reg": True}),
        ("gkv2", {"use_grouped_kv2_softmax": True}),
        ("fastkv", {"use_fast_paged_kv_desc": True}),
        ("r4_mlim_vdbuf", {**_R4_MLIM, **_VDBUF}),
        ("r4_mlim_phase", {**_R4_MLIM, "use_mask_phase_split": True}),
        ("r4_hlpv_agpr0", {**_R4_HLPV, "use_agpr_alloc_zero": True}),
    ),
    ("gfx942", "narrow"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("regpv", {"use_register_pv": True}),
        ("early_v", {"use_early_v_schedule": True}),
        ("iglp", {"use_iglp_opt": True}),
        ("qmajor", {"use_q_major_grid": True}),
        ("gldsk", {"use_global_load_lds_k": True}),
        ("fastkv", {"use_fast_paged_kv_desc": True}),
        ("vhbm", {"use_v_hbm_direct": True}),
    ),
    ("gfx942", "wide32x8"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("iglp", {"use_iglp_opt": True}),
        ("qmajor", {"use_q_major_grid": True}),
    ),
    ("gfx942", "gfx942_4warp"): (("baseline", {}), ("qrev", _QREV)),
    ("gfx942", "transposed_x8"): (
        ("baseline", {}),
        ("qrev", _QREV),
        ("scalar", {"use_transposed_scalar_state": True}),
        ("r4_s1", _R4_S1),
        ("r4_s1_mlim", _R4_MLIM),
        ("cfvst", {"use_conflict_free_v_store": True}),
        (
            "cfvst_nosplit",
            {
                "use_conflict_free_v_store": True,
                "use_conflict_free_v_store_split": False,
            },
        ),
        ("ksb", {"use_k_single_buffer": True}),
        ("qdglob", {"use_q_direct_global": True}),
        ("vhbm", {"use_v_hbm_direct": True}),
        ("gldsk", {"use_global_load_lds_k": True}),
        ("qmajor", {"use_q_major_grid": True}),
        ("cphase", {"use_causal_mask_phase_split": True}),
        ("agpr0", {"use_agpr_alloc_zero": True}),
        ("iglp", {"use_iglp_opt": True}),
        ("schedg", {"use_qk_pv_sched_group_barrier": True}),
    )
    + tuple(
        (
            f"ring_d{depth}_w32{'_ldsseq' if seq else ''}",
            {
                "use_conflict_free_v_store": True,
                "use_k_sliced_ring": True,
                "ring_depth": depth,
                "k_slice_hd": 32,
                **({"use_k_sliced_ldsseq": True} if seq else {}),
            },
        )
        for depth, seq in ((2, False), (3, False), (3, True))
    )
    + (("kvcp_nt", {"kv_cache_policy": "nt"}),),
    # 3D: the K/V layout combinations the dispatcher picks on some problem
    # (``_dispatch_3d_knobs`` leads each problem's production walk).
    ("gfx942", "splitkv"): (
        ("baseline", {}),
        ("widekv", {"use_wide_kv_load": True}),
        ("widekv_swz_wpid", {"use_wide_kv_load": True, **_SWZ_WPID}),
        ("swz_wpid", _SWZ_WPID),
    ),
    ("gfx950", "splitkv"): (
        ("baseline", {}),
        ("wpid", {"use_wave_page_id_load": True}),
        ("swz_wpid", _SWZ_WPID),
    ),
}
# Production micro-axes layered on some stacks: padded K for the single-K
# unaliased-Q stack, the sched_group_barrier interleave on three transposed
# stacks, and a reduced 2D waves-per-EU set.
_PROD_PAD_STACKS = frozenset({"ksb_qdreg"})
_PROD_PAD = {"use_kq_lds_pad": True, "kq_lds_pad_halves": 16}
_PROD_INTERLEAVE_STACKS = frozenset({"baseline", "r4_hlpv", "vdbuf"})
_PROD_INTERLEAVE = {
    "use_softmax_mfma_interleave": True,
    "softmax_interleave_mode": 2,
    "softmax_interleave_groups": 4,
}


# Knobs the kernel emits only on one body and ignores elsewhere: softmax
# interleave only on the transposed-32x32 body, the sched_barrier fence only in
# the 16x16 QK loop. Setting them anywhere else re-emits the same kernel.
_TRANSPOSED_ONLY_KNOBS: Mapping[str, Tuple[str, ...]] = {
    "gfx950": ("use_softmax_mfma_interleave",),
}
_NARROW_ONLY_KNOBS: Mapping[str, Tuple[str, ...]] = {
    "gfx950": ("use_sched_barrier",),
}


def tuning_axes(arch: str, path: str) -> Tuple[KnobAxis, ...]:
    try:
        return _AXES[(arch, path)]
    except KeyError:
        raise ValueError(f"no explicit {path.upper()} tuning axes for arch {arch!r}")
