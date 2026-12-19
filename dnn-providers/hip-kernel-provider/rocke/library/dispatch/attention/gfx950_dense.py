# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx950 dense attention candidates (CDNA4, wave64, 32x32 MFMA + dense persistent).

Unified-kernel candidates for gfx950 live in :mod:`.gfx950_unified`.

The grid and persistent bodies are separate algorithms because they serve
different requests: only the grid body runs a moving bottom-right causal
diagonal. Wide DMA is a variant of the persistent algorithm (it requires the
persistent body). Each candidate is identified the same way as a unified
tuning geometry: ``spec_id`` names it and ``tuning_id`` names one
configuration from its knob space -- the tile (``block_m`` / ``block_n``)
included -- with ``auto`` being the candidate's default spec. The candidates
are opt-in: only an explicit ``algorithm`` + ``spec_id`` selects one, except
that an unpinned request for dense tensors (``layout='dense'``) with more
than one query row is pinned to the body :func:`dense_auto_order` names (see
:func:`dispatch.attention.dispatch_attention`). Admission is the kernel's own
``supports_attention_dense``; dispatch adds no stricter gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

from rocke.dispatch.core import CandidateRegistry, KernelCandidate

from .candidate import (
    DENSE_GRID_ALGORITHM,
    DENSE_PERSIST_ALGORITHM,
    make_dense_candidate,
)
from .common import AttentionRequest, f32_bias_refusal, normalize_band
from .dense_rules import (
    dense_kv_segments,
    dense_paged_fields,
    dense_paged_tile_fits,
    dense_wave_segments,
)

_DENSE_LAYOUT = "default"
_DENSE_TILE = "default"
# Base-spec values the knob space starts from (and sweeps away from): the
# gfx950 CU count and the shipped occupancy hint.
_DEFAULT_NUM_PERSISTENT = 256
_DEFAULT_WAVES_PER_EU = 2
# Sliding-window default geometry. A band of width W visits about block_m + W
# keys per query row, so the 128-row tile wastes fewer masked keys per row than
# the 256-row one, and its smaller CTA lets two persistent CTAs share a CU. It
# also doubles the K/V reads of the grid, so once the 256-row grid already holds
# this many CTAs per CU the grid keeps the shared tile. The persistent bodies keep
# the window tile at any CTA count for causal windows: measured faster at 2048
# and 4096 CTAs at head_size 64 and 128.
_WINDOW_TILE = "bm128"
_WINDOW_NUM_PERSISTENT = 2 * _DEFAULT_NUM_PERSISTENT
_WINDOW_TILE_MAX_CTAS_PER_CU = 8
# Short sinks prefill takes the 128-row tile up to this length (see
# _short_sinks_cohort).
_SHORT_SINKS_MAX_SEQLEN = 2048
_FEATURES = frozenset(
    {"causal", "sliding_window", "full_attention", "band", "sinks", "lse"}
)


@dataclass(frozen=True)
class Gfx950DenseVariant:
    """One registered gfx950 dense candidate: a body (algorithm), and wide DMA
    for the persistent one."""

    variant_id: str
    algorithm: str
    persistent: bool
    wide_lds_dma: bool
    features: frozenset
    nonpersist_decode: str = "auto"

    @property
    def candidate_name(self) -> str:
        return f"attention_gfx950_dense_{self.variant_id}"

    @property
    def spec_id(self) -> str:
        return f"gfx950_dense_{self.variant_id}"


GFX950_DENSE_VARIANTS: Tuple[Gfx950DenseVariant, ...] = (
    Gfx950DenseVariant(
        "grid",
        DENSE_GRID_ALGORITHM,
        persistent=False,
        wide_lds_dma=False,
        # Additive bias is grid-body only, and fp32 only (see _base_spec). fp8 KV is
        # grid-only too -- the spec rejects persistent/paged (so the persistent
        # variants advertise neither). The spec also rejects bias with paged K/V or
        # fp8 KV, so the candidates declare both features and a request for either
        # pair is reported as a refused pin.
        features=_FEATURES
        | {"causal_bottom_right", "attn_bias", "layout_paged", "fp8"},
    ),
    # The grid body at the qb_minor block order: the grid the hipDNN kernel ingestor
    # launches, so it serves hipDNN's fp32 attn_mask too.
    Gfx950DenseVariant(
        "qbminor",
        DENSE_GRID_ALGORITHM,
        persistent=False,
        wide_lds_dma=False,
        features=_FEATURES | {"causal_bottom_right", "attn_bias", "layout_paged"},
        nonpersist_decode="qb_minor",
    ),
    Gfx950DenseVariant(
        "persist",
        DENSE_PERSIST_ALGORITHM,
        persistent=True,
        wide_lds_dma=False,
        features=_FEATURES,
    ),
    Gfx950DenseVariant(
        "persist_widedma",
        DENSE_PERSIST_ALGORITHM,
        persistent=True,
        wide_lds_dma=True,
        features=_FEATURES,
    ),
)
GFX950_DENSE_VARIANT_BY_NAME = {v.candidate_name: v for v in GFX950_DENSE_VARIANTS}
GFX950_DENSE_VARIANT_BY_SPEC_ID = {v.spec_id: v for v in GFX950_DENSE_VARIANTS}


_DENSE_BR_BAND_ERROR = (
    "dense: a window or lookahead with bottom-right alignment and "
    "seqlen_q != seqlen_k is not implemented"
)


def _is_ragged(sq: int, sk: int, block_m: int, block_n: int) -> bool:
    """Lengths that are not tile multiples run the on-chip-padded ragged body (any
    mask: the padded keys / query rows are handled by the key-pad mask and the
    guarded store, not by the diagonal)."""
    return sq % block_m != 0 or sk % block_n != 0


def _dense_band(req: AttentionRequest) -> Tuple[bool, int, bool]:
    """``(causal, right_bound, moving_bottom_right)`` the dense body computes for
    ``req``. Raises ``ValueError`` for a band dense cannot serve.

    ``causal`` False is the unbounded right side; ``right_bound`` is the lookahead
    (0 = plain causal). The dense body anchors its window / lookahead on the
    top-left diagonal; only the plain causal mask has a compile-time shifted
    (bottom-right) variant, so a window or lookahead at bottom-right alignment with
    ``seqlen_q != seqlen_k`` is rejected here instead of being computed top-left.
    """
    band = normalize_band(req, uniform_lengths=True)
    sq, sk = int(req.seqlen_q), int(req.seqlen_k)
    window = int(req.sliding_window)
    causal = band.right_bound is not None
    right_bound = band.right_bound or 0
    if band.top_left or sq == sk:
        if causal and right_bound >= sk - 1:
            # Top-left: row 0 already sees key R >= sk - 1, so every row sees every
            # key; the non-causal body computes the same (window included).
            return False, 0, False
        return causal, right_bound, False  # the diagonals coincide, or top-left
    # Bottom-right alignment with seqlen_q != seqlen_k.
    if not causal:
        if window > 0:
            raise ValueError(_DENSE_BR_BAND_ERROR)
        return False, 0, False  # full attention: alignment is moot
    if window > 0 or right_bound > 0:
        raise ValueError(_DENSE_BR_BAND_ERROR)
    return True, 0, True  # plain causal, compile-time shifted diagonal


def _plain_operands(req: AttentionRequest) -> bool:
    """No fp8, bias or LSE output: the operands every window and sinks rule
    below was measured with."""
    return not (req.use_fp8 or req.use_attn_bias or req.emit_lse)


def _short_sinks_cohort(req: AttentionRequest) -> bool:
    """Sinks prefill with no window, equal lengths of at most
    ``_SHORT_SINKS_MAX_SEQLEN`` and a multiple of the 128-row tile: head_size 64
    under any mask, head_size 128 under the plain causal mask.

    Measured on the 256-CU part, both dtypes, 1 and 4 batches: the 128-row tile
    beat the 256-row one at every such shape (with two persistent CTAs per CU on
    the persistent body), and at head_size 64 the grid body beat the persistent
    one. At 4096 rows, and at head_size 128 without a causal mask, it did not.
    """
    sq, sk = int(req.seqlen_q), int(req.seqlen_k)
    if not req.use_sinks or int(req.sliding_window) or sq != sk:
        return False
    if sq > _SHORT_SINKS_MAX_SEQLEN or sq % 128:
        return False
    if not _plain_operands(req):
        return False
    if int(req.hdim_q) != int(req.hdim_v):
        return False
    if int(req.hdim_q) == 64:
        return True
    band = normalize_band(req, uniform_lengths=True)
    return int(req.hdim_q) == 128 and band.right_bound == 0


def _default_block_m(req: AttentionRequest, variant: Gfx950DenseVariant) -> int:
    """Query tile of the variant's default spec.

    The 128-row tile for short sinks prefill on every body
    (:func:`_short_sinks_cohort`). Otherwise the shared 256-row tile, except on
    the wide-DMA body (the only one whose ``block_m`` is recorded, so its tuning
    IDs already name the tile) when that tile leaves CTAs idle: while the
    full-tile work count (query blocks x query heads x batch) is at most the
    persistent CTA count, a 128-row tile doubles the work items and halves each
    causal item's KV loop. Measured on the
    256-CU part at D128, both dtypes, plain causal: the 128-row tile wins every
    shape at or below that count and loses at every larger one. A non-causal
    request (sinks) keeps the shared tile: it has no KV loop to halve.
    """
    from kernels.common.attention_dense_spec import DENSE_TILE_GEOMETRIES

    if _short_sinks_cohort(req):
        return int(DENSE_TILE_GEOMETRIES["bm128"]["block_m"])
    bm = int(DENSE_TILE_GEOMETRIES[_DENSE_TILE]["block_m"])
    if not variant.wide_lds_dma or int(req.hdim_q) != 128:
        return bm
    if normalize_band(req, uniform_lengths=True).right_bound is None:
        return bm
    work = -(-int(req.seqlen_q) // bm) * int(req.nhead_q) * int(req.batch)
    return bm // 2 if work <= _DEFAULT_NUM_PERSISTENT else bm


def _derived(base, knobs: Mapping[str, object]) -> Mapping[str, object]:
    """``ragged`` for the tile the knobs choose: non-tile-multiple lengths take
    the on-chip ragged path."""
    block_m = int(knobs.get("block_m", base.block_m))
    block_n = int(knobs.get("block_n", base.block_n))
    ragged = _is_ragged(int(base.seqlen_q), int(base.seqlen_kv), block_m, block_n)
    return {"ragged": ragged}


def _base_spec(req: AttentionRequest, variant: Gfx950DenseVariant):
    """The variant's default ``Gfx950AttentionDenseSpec`` for ``req``.

    Persist and wide DMA come from the variant; the tile is the sliding-window
    tile where that applies, else :func:`_default_block_m`, and every other
    tuning field starts at the shipped
    default; the knob space varies them. Wide DMA cannot take the ragged path,
    so where its default tile would be ragged it starts at the first registered
    tile that is not (its ``block_m`` is resolved per problem and recorded).
    """
    from kernels.common.attention_dense_kv_split import max_kv_segments_for_extent
    from kernels.common.attention_dense_spec import DENSE_TILE_GEOMETRIES
    from kernels.gfx950.attention_dense import (
        GFX950_DENSE_LAYOUTS,
        Gfx950AttentionDenseSpec,
    )

    # Exact compare: ``arch`` is canonical by construction. See gfx942_dense.py.
    if req.arch != "gfx950":
        raise ValueError(
            f"gfx950 dense spec factory requires arch='gfx950', got {req.arch!r}"
        )
    use_bias = req.use_attn_bias  # a bool: AttentionRequest refuses anything else
    refusal = f32_bias_refusal(req, "gfx950 dense")
    if refusal is not None:
        raise ValueError(refusal)
    sq, sk = int(req.seqlen_q), int(req.seqlen_k)
    window = int(req.sliding_window)
    shared_bm = int(DENSE_TILE_GEOMETRIES[_DENSE_TILE]["block_m"])
    shared_ctas = -(-sq // shared_bm) * int(req.nhead_q) * int(req.batch)
    num_cus = int(req.num_cus) or _DEFAULT_NUM_PERSISTENT
    window_geometry = DENSE_TILE_GEOMETRIES[_WINDOW_TILE]
    # A paged request whose pages do not fit the window tile keeps the shared one.
    # The persistent bodies' exemption from the CTA cap was measured on causal
    # windows without fp8, bias or LSE output.
    persistent_window = (
        variant.persistent and _plain_operands(req) and _dense_band(req)[0]
    )
    window_tile = (
        bool(window)
        and (persistent_window or shared_ctas < _WINDOW_TILE_MAX_CTAS_PER_CU * num_cus)
        and dense_paged_tile_fits(
            req, int(window_geometry["block_m"]), int(window_geometry["block_n"])
        )
    )
    geometry = DENSE_TILE_GEOMETRIES[_WINDOW_TILE if window_tile else _DENSE_TILE]
    layout = GFX950_DENSE_LAYOUTS[_DENSE_LAYOUT]
    bn = int(geometry["block_n"])
    causal, right_bound, moving_bottom_right = _dense_band(req)
    # The sliding-window tile keeps its own geometry; otherwise the shared tile,
    # halved on an under-filled wide-DMA grid or for short sinks prefill.
    bm = int(geometry["block_m"]) if window_tile else _default_block_m(req, variant)
    ragged = _is_ragged(sq, sk, bm, bn)
    kv_segments = 1
    if (
        moving_bottom_right
        and not variant.persistent
        and not req.use_sinks
        and not req.emit_lse
        and not use_bias
    ):
        # A short query chunk over a long KV prefix launches few CTAs: halve the
        # query tile, then split each work item's KV range so the grid covers the
        # device (see dense_kv_segments).
        cus = int(req.num_cus) if int(req.num_cus) > 0 else _DEFAULT_NUM_PERSISTENT
        batch_heads = int(req.batch) * int(req.nhead_q)
        # Fewer segments where more would push the FP32 workspace index past i32.
        max_seg = max_kv_segments_for_extent(
            req.batch, sq, req.nhead_q, req.hdim_q, max_segments=8
        )
        if -(-sq // bm) * batch_heads < cus:
            small = DENSE_TILE_GEOMETRIES["bm128"]
            sbm, sbn = int(small["block_m"]), int(small["block_n"])
            if not _is_ragged(sq, sk, sbm, sbn):
                bm, bn, ragged = sbm, sbn, False
                kv_segments = dense_kv_segments(
                    -(-sq // bm) * batch_heads, cus, max_segments=max_seg
                )
        elif not ragged:
            # A grid that covers the device can still leave its last wave mostly
            # empty (a head count just past the CU count): split to fill it.
            kv_segments = dense_wave_segments(
                -(-sq // bm) * batch_heads, cus, max_segments=max_seg
            )
    if ragged and variant.wide_lds_dma:
        for tile in DENSE_TILE_GEOMETRIES.values():
            if not _is_ragged(sq, sk, int(tile["block_m"]), int(tile["block_n"])):
                bm, bn, ragged = int(tile["block_m"]), int(tile["block_n"]), False
                break
    # Both flags are checked as bools by _request_errors before any candidate is
    # consulted, so they are read here without re-coercing.
    if req.use_fp8:
        # gfx950 decodes OCP fp8; reject an FNUZ-encoded request here (it would
        # otherwise map to the same OCP spec and be decoded ~2x off).
        from .tuning_specs import validate_explicit_fp8_encoding

        validate_explicit_fp8_encoding(
            arch="gfx950", use_fp8=True, fp8_fnuz=req.fp8_fnuz
        )
    return Gfx950AttentionDenseSpec(
        batch=int(req.batch),
        seqlen_q=sq,
        seqlen_kv=sk,
        num_query_heads=int(req.nhead_q),
        num_kv_heads=int(req.nhead_k),
        head_size=int(req.hdim_q),
        causal=causal,
        dtype=req.dtype.lower(),
        block_m=bm,
        block_n=bn,
        waves_per_eu=_DEFAULT_WAVES_PER_EU,
        lds_v_row_pad=int(layout["lds_v_row_pad"]),
        persistent=variant.persistent,
        num_persistent=(
            _WINDOW_NUM_PERSISTENT
            if window_tile or _short_sinks_cohort(req)
            else _DEFAULT_NUM_PERSISTENT
        ),
        persist_decode="auto",
        ragged=ragged,
        sliding_window=window,
        use_sinks=bool(req.use_sinks),
        wide_lds_dma=variant.wide_lds_dma,
        nonpersist_decode=variant.nonpersist_decode,
        causal_bottom_right=moving_bottom_right,
        emit_lse=bool(req.emit_lse),
        right_bound=right_bound,
        kv_segments=kv_segments,
        use_additive_bias=use_bias,
        **dense_paged_fields(req),
        kv_storage_dtype="fp8e4m3" if req.use_fp8 else None,
    )


def dense_auto_order(req: AttentionRequest) -> Tuple[str, ...]:
    """Candidate names, best first, for an unpinned dense-layout request.

    The persistent body pays off once the default tile yields at least one
    work item per persistent CTA and the causal diagonal is fixed (the moving
    bottom-right diagonal runs only on the grid body). Wide DMA additionally
    needs a causal D128 problem whose lengths are tile multiples. For plain
    causal (no lookahead) it is also taken below that work count: its default
    tile halves there (:func:`_default_block_m`), which keeps every persistent
    CTA busy. On the persistent grid wide DMA also serves causal sliding-window
    requests, with or without sinks, and sinks requests without a window under
    any mask, all without fp8, bias or LSE output. Short head_size-64
    sinks prefill (:func:`_short_sinks_cohort`) takes the grid body first. Each
    later entry is a fallback for when an earlier body refuses the request.
    """
    from kernels.common.attention_dense_spec import DENSE_TILE_GEOMETRIES

    try:
        causal, right_bound, moving_bottom_right = _dense_band(req)
    except ValueError:
        return ()
    geometry = DENSE_TILE_GEOMETRIES[_DENSE_TILE]
    bm, bn = int(geometry["block_m"]), int(geometry["block_n"])
    sq, sk = int(req.seqlen_q), int(req.seqlen_k)
    work_items = -(-sq // bm) * int(req.nhead_q) * int(req.batch)
    persistent = not moving_bottom_right and work_items >= _DEFAULT_NUM_PERSISTENT
    window = int(req.sliding_window)
    sinks = bool(req.use_sinks)
    wide_shape = (
        not moving_bottom_right
        and int(req.hdim_q) == int(req.hdim_v) == 128
        and sq % bm == 0
        and sk % bn == 0
    )
    wide_ok = wide_shape and causal and not window and not sinks
    # Measured on the persistent grid only: the under-filled grid keeps the
    # plain causal rule below. A window was measured only under the causal band.
    wide_masked_ok = (
        wide_shape
        and _plain_operands(req)
        and ((causal and (window > 0 or sinks)) or (sinks and not window))
    )
    by_id = {v.variant_id: v.candidate_name for v in GFX950_DENSE_VARIANTS}
    if persistent and int(req.hdim_q) == 64 and _short_sinks_cohort(req):
        order = ("grid", "persist")
    elif persistent:
        order = (
            ("persist_widedma", "persist", "grid")
            if wide_ok or wide_masked_ok
            else ("persist", "grid")
        )
    elif wide_ok and not right_bound:
        order = ("persist_widedma", "grid")
    else:
        order = ("grid",)
    return tuple(by_id[v] for v in order)


def _supports(spec, *, arch):
    from kernels.gfx950.attention_dense import supports_attention_dense

    return supports_attention_dense(spec, arch=arch)


def _make_gfx950_attention_dense_candidate(
    variant: Gfx950DenseVariant,
) -> KernelCandidate:
    """One gfx950 dense variant. Opt-in: selected only by its ``algorithm`` and
    ``spec_id``."""
    return make_dense_candidate(
        arch="gfx950",
        name=variant.candidate_name,
        spec_id=variant.spec_id,
        variant_id=variant.variant_id,
        algorithm=variant.algorithm,
        base_spec=lambda req: _base_spec(req, variant),
        supports=_supports,
        features=variant.features,
        recorded=frozenset({"block_m"}) if variant.wide_lds_dma else frozenset(),
        derived=_derived,
    )


def register(route: CandidateRegistry, execution: CandidateRegistry) -> None:
    for variant in GFX950_DENSE_VARIANTS:
        candidate = _make_gfx950_attention_dense_candidate(variant)
        route.register(candidate)
        execution.register(candidate)
