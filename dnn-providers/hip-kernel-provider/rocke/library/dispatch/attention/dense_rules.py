# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dense-kernel tuning rules and the per-candidate dense space.

The axes are data in :mod:`.axes`. This module owns what is specific to the
dense bodies: which axes a base spec reads (scope), which explicit values
restate a policy, and which knobs are inert on others. :class:`DenseSpace`
states those rules as the hooks of the shared
:class:`rocke.dispatch.tuning.KnobSpace`, which makes every spec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields as _dataclass_fields, replace
from functools import lru_cache
from itertools import product
from operator import index
from typing import Callable, Iterable, Mapping, Optional, Tuple

from kernels.common.attention_dense_kv_split import kv_split_admits
from rocke.dispatch.tuning import WavesPerEuSpace
from rocke.dispatch.tuning.walk import one_knob_at_a_time

from .axes import (
    DENSE_ARCH_PROBLEM_FIELDS,
    DENSE_OUTPUT_FIELDS,
    DENSE_PROBLEM_FIELDS,
    KnobAxis,
    axis_knob_names,
    tuning_axes,
)
from .common import (
    AttentionRequest,
    AttentionTuningSpec,
    DEFAULT_OFF_DENSE_OPTIONS,
    normalize_band,
)
from .waves import waves_per_eu_sweep_values

DenseSupports = Callable[..., Tuple[bool, str]]
# Request-set fields: never recorded as a tuning point's defaults (problem fields,
# including the arch-specific band fields, and output fields).
_REQUEST_FIELDS = DENSE_PROBLEM_FIELDS.union(
    *DENSE_ARCH_PROBLEM_FIELDS.values(), *DENSE_OUTPUT_FIELDS.values()
)


def _gfx950_dense_inert_knobs(spec) -> dict:
    defaults = _dense_field_defaults(type(spec))
    inert = {}
    if (
        not spec.lazy_rescale
        and spec.lazy_rescale_threshold != defaults["lazy_rescale_threshold"]
    ):
        inert["lazy_rescale_threshold"] = "read only with lazy_rescale"
    if (
        not spec.resolved_pv_sched_fence()
        and spec.pv_sched_fence_mask != defaults["pv_sched_fence_mask"]
    ):
        inert["pv_sched_fence_mask"] = "read only while the fence is on"
    if (
        not spec.resolved_pv_sched_group_template()
        and spec.pv_sched_group_ds_read != defaults["pv_sched_group_ds_read"]
    ):
        inert["pv_sched_group_ds_read"] = "read only while the template is on"
    return inert


def _gfx942_dense_inert_knobs(spec) -> dict:
    # Only the conflict-free-V store builds the transposed V_lds these shape.
    if spec.resolved_use_cfvst():
        return {}
    return {
        name: "read only on the cfvst path"
        for name in ("v_row_pad", "use_v_swizzle")
        if getattr(spec, name) is not None
    }


def _gfx942_order_per_problem(spec) -> bool:
    """Whether the base sets its grid's decode order from the problem (the bias
    geometry follows the mask), not from the spec's own policy: the order is then a
    recorded field, and stays an axis with the grid kind and the KV split. A candidate
    that pins its order for every problem (``DenseSpace.pinned_axes``) never records it.
    """
    return bool(spec.use_additive_bias) and spec.nonpersist_decode != "auto"


def _gfx942_dense_pairing(spec) -> Optional[str]:
    """Why dispatch does not offer ``spec``, a kernel the gfx942 gate accepts:
    qk_lookahead is offered only on the xcd_local decode, the measured
    configuration (it was not measured on another decode). The body runs on every
    persistent decode."""
    if spec.qk_lookahead and spec.resolved_persist_decode != "xcd_local":
        return (
            "dispatch offers qk_lookahead only with persist_decode='xcd_local' "
            f"(the measured configuration), got {spec.persist_decode!r}"
        )
    return None


@dataclass(frozen=True)
class _DenseTuningArch:
    """What the shared dense walk needs to know about one arch's dense body.

    ``scope`` drops an axis for a base spec whose problem or variant never
    reads it (the symbol drops it too, so offering it only re-emits the base
    kernel). ``policy_knobs`` are ``None`` fields resolved by a
    ``resolved_<name>()`` policy; an explicit value equal to the policy is a
    duplicate. ``inert`` names the remaining knob-on-knob dependencies.
    ``num_persistent_over_tiles`` resolves the symbolic CTA counts for every
    ``block_m`` the tile axis offers, not only the base's, because a count
    such as ``gqa_pair`` is exact for one tile. ``production_crossed`` axes
    get a full one-knob-at-a-time production pass at each of their values
    instead of being one more single knob. ``pairing`` refuses a kernel the
    arch's gate accepts but dispatch does not offer (the measured configuration,
    not a legality rule).
    """

    scope: Mapping[str, Callable[[object], bool]]
    policy_knobs: Tuple[str, ...]
    inert: Callable[[object], Mapping[str, str]]
    num_persistent_over_tiles: bool = False
    production_crossed: Tuple[str, ...] = ()
    pairing: Optional[Callable[[object], Optional[str]]] = None


_DENSE_ARCH: Mapping[str, _DenseTuningArch] = {
    "gfx950": _DenseTuningArch(
        scope={
            "num_persistent": lambda s: bool(s.persistent),
            "persist_decode": lambda s: bool(s.persistent),
            "interleave": lambda s: bool(s.persistent) and bool(s.causal),
            # A knob only where the variant leaves the order to auto: a variant
            # that sets it (qbminor) keeps it in sweeps and ignores the knob.
            "nonpersist_decode": lambda s: (
                not s.persistent and s.nonpersist_decode == "auto"
            ),
            # Wide DMA locks the K/V slab pads.
            "lds_k_row_pad": lambda s: int(s.head_size) == 128 and not s.wide_lds_dma,
            "lds_v_row_pad": lambda s: int(s.head_size) == 128 and not s.wide_lds_dma,
            "lds_k_group_pad": lambda s: int(s.head_size) < 128,
            # Sliding window keeps its own three-phase band loop.
            "causal_diag_split": lambda s: (
                bool(s.causal) and int(s.sliding_window) == 0
            ),
            "kv_segments": kv_split_admits,
            "scalar_dma_offset": lambda s: (
                not s.wide_lds_dma and not s.paged and s.kv_storage_dtype != "fp8e4m3"
            ),
            "scalar_mask_key": lambda s: (
                bool(s.causal) or int(s.sliding_window) > 0 or bool(s.ragged)
            ),
        },
        policy_knobs=(
            "exp_per_pv_step",
            "pv_sched_fence",
            "pv_sched_group_template",
            "iglp_mode",
            "pv_loop_order",
        ),
        inert=_gfx950_dense_inert_knobs,
        num_persistent_over_tiles=True,
        # The query tile changes what every other knob does.
        production_crossed=("block_m",),
    ),
    "gfx942": _DenseTuningArch(
        # persistent is itself an axis here, so the persistent-only knobs stay
        # and the per-spec duplicate check drops them on non-persistent specs.
        # A candidate that pins the block order (qbminor, the AOT grids) pins the
        # grid kind with it, through ``DenseSpace.pinned_axes``, not through the
        # base spec: a spec whose order is set (the bias geometry's) does not say
        # whether the order is pinned for every problem or picked for this one.
        scope={
            # A base that pins its persistent decode (the ingestor's persistent
            # grid) pins the CTA count with it: the decode's legality was checked
            # at that count, and the launch passes exactly that many CTAs.
            "num_persistent": lambda s: s.persist_decode == "auto",
            "interleave": lambda s: bool(s.causal),
            "lds_row_pad": lambda s: int(s.head_size) == 128,
            "lds_k_group_pad": lambda s: int(s.head_size) < 128,
            # Policy turns cfvst (and its swizzle) on only where it is legal;
            # the knobs can only turn it off.
            "use_cfvst": lambda s: s.resolved_use_cfvst(),
            "use_v_swizzle": lambda s: s.resolved_use_cfvst(),
            "v_row_pad": lambda s: s.resolved_use_cfvst(),
            "causal_diag_split": lambda s: (
                bool(s.causal) and int(s.sliding_window) == 0
            ),
            "kv_segments": kv_split_admits,
            "window_wave_skip": lambda s: bool(s.causal) and int(s.sliding_window) > 0,
        },
        policy_knobs=("use_cfvst", "use_exp2_fast", "v_row_pad", "use_v_swizzle"),
        inert=_gfx942_dense_inert_knobs,
        pairing=_gfx942_dense_pairing,
    ),
}


# ---------------------------------------------------------------------------
# The dense band reading, shared by the gfx942 and gfx950 dense candidates.
# ---------------------------------------------------------------------------
_DENSE_BR_BAND_ERROR = (
    "NOT_YET_IMPLEMENTED: dense: a window or lookahead with bottom-right alignment "
    "needs seqlen_q == seqlen_k (AICK-4754)"
)


def is_ragged(sq: int, sk: int, block_m: int, block_n: int) -> bool:
    """Lengths that are not tile multiples run the on-chip-padded ragged body (any
    mask: the padded keys / query rows are handled by the key-pad mask and the
    guarded store, not by the diagonal)."""
    return sq % block_m != 0 or sk % block_n != 0


def dense_band(req: AttentionRequest) -> Tuple[bool, int, bool]:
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


def dense_kv_segments(work_items: int, num_cus: int, max_segments: int = 8) -> int:
    """KV-segment count for a default-grid dense launch of ``work_items`` CTAs.

    Splits only a grid with fewer work items than CUs, aiming at about two CTAs per
    CU: the power of two nearest ``2 * num_cus / work_items``, capped at
    ``max_segments``. A grid that already covers the device runs unsplit, since the
    split's partial-output traffic and combine pass then cost more than they buy."""
    if work_items <= 0 or num_cus <= 0 or work_items >= num_cus:
        return 1
    ratio = 2.0 * num_cus / work_items
    return max(1, min(max_segments, 1 << max(0, round(math.log2(ratio)))))


def dense_wave_segments(
    work_items: int, num_cus: int, max_segments: int = 8, target: float = 0.8
) -> int:
    """KV-segment count by wave quantization: the smallest power of two ``S`` whose
    ``work_items * S`` CTAs fill their last wave on ``num_cus`` CUs to at least
    ``target``, else the most efficient ``S`` (smallest on ties). A grid that
    already fills its waves keeps one segment."""
    if work_items <= 0 or num_cus <= 0:
        return 1
    best, best_eff = 1, 0.0
    s = 1
    while s <= max_segments:
        ctas = work_items * s
        eff = ctas / (-(-ctas // num_cus) * num_cus)
        if eff >= target:
            return s
        if eff > best_eff + 1e-9:
            best, best_eff = s, eff
        s *= 2
    return best


def _dense_arch(arch: str) -> _DenseTuningArch:
    try:
        return _DENSE_ARCH[arch]
    except KeyError:
        raise ValueError(f"no dense tuning space for arch {arch!r}") from None


@lru_cache(maxsize=None)
def _dense_field_defaults(spec_type: type) -> Mapping[str, object]:
    return {f.name: f.default for f in _dataclass_fields(spec_type)}


def resolve_dense_num_persistent(
    spec, policy: str, block_m: Optional[int] = None
) -> int:
    """Persistent-CTA count for one symbolic ``num_persistent`` policy, at
    ``block_m`` (the spec's by default).

    ``half`` / ``0.75x`` / ... / ``2x`` scale the base count; ``gqa_pair`` /
    ``gqa_pair_2phase`` are the exact counts those decodes require. They repeat
    ``PersistDecode.required_num_persistent`` because this takes the tile as an
    argument: the sweep asks at tiles the base spec is not built for, where a
    ``dataclasses.replace`` would fail the decode's ``check``. Held to ``check`` by
    ``test_num_persistent_policies_reach_every_persistent_decode``. ``work`` is one
    CTA per (query block, head, batch) work item.
    """
    nqb = -(-int(spec.seqlen_q) // int(block_m or spec.block_m))
    pairs = nqb * int(spec.num_kv_heads) * int(spec.batch)
    base = int(spec.num_persistent)
    counts = {
        "half": base // 2,
        "0.75x": base * 3 // 4,
        "1.25x": base * 5 // 4,
        "1.5x": base * 3 // 2,
        "1.75x": base * 7 // 4,
        "2x": base * 2,
        "gqa_pair": pairs,
        "gqa_pair_2phase": pairs * int(spec.num_queries_per_kv) // 2,
        "work": nqb * int(spec.num_query_heads) * int(spec.batch),
    }
    try:
        return counts[policy]
    except KeyError:
        raise ValueError(
            f"num_persistent policy must be one of {sorted(counts)}, got {policy!r}"
        ) from None


def dense_paged_fields(req) -> dict:
    """Paged-KV spec fields of a ``layout="paged"`` request; empty for any other.

    The block count is known only from the cache tensor, so this is the smallest
    cache that holds the request; binding retargets it from ``k.shape[0]``
    (:meth:`AttentionTuningSpec.with_num_kv_blocks`).
    """
    if req.layout.strip().lower() != "paged":
        return {}
    try:
        block_size = index(req.kv_block_size)
    except TypeError:
        raise ValueError(
            f"kv_block_size must be an integer, got {req.kv_block_size!r}"
        ) from None
    if block_size <= 0:
        raise ValueError(f"kv_block_size must be positive, got {block_size}")
    pages_per_seq = -(-int(req.seqlen_k) // block_size)
    return {
        "paged": True,
        "block_size": block_size,
        "num_kv_blocks": int(req.batch) * pages_per_seq,
    }


def dense_paged_tile_fits(req, block_m: int, block_n: int) -> bool:
    """Whether the request's pages fit a ``block_m`` x ``block_n`` tile; True when the
    request is not paged. A smaller tile that fails this keeps the default tile."""
    from kernels.common._attention_dense_paged import paged_tile_check

    paged = dense_paged_fields(req)
    return not paged or paged_tile_check(paged["block_size"], block_m, block_n)[0]


@lru_cache(maxsize=256)
def dense_axes_for(base, arch: str) -> Tuple[KnobAxis, ...]:
    """The declared dense axes that apply to ``base``, with concrete values."""
    rules = _dense_arch(arch)
    declared = tuning_axes(arch, "dense")
    block_ms = [int(base.block_m)]
    if rules.num_persistent_over_tiles:
        block_ms += [
            int(value)
            for axis in declared
            if axis.name == "block_m"
            for choice in axis.choices
            for _name, value in choice
            if int(value) != int(base.block_m)
        ]
    axes = []
    for axis in declared:
        scope = rules.scope.get(axis.name)
        if scope is not None and not scope(base):
            continue
        if axis.name == "num_persistent":
            counts: list[int] = []
            for block_m in block_ms:
                for choice in axis.choices:
                    for _name, policy in choice:
                        n = resolve_dense_num_persistent(base, policy, block_m)
                        if n > 0 and n != int(base.num_persistent) and n not in counts:
                            counts.append(n)
            axis = KnobAxis(
                axis.name, ((),) + tuple((("num_persistent", n),) for n in counts)
            )
        axes.append(axis)
    return tuple(axes)


def _dense_policy_value(spec, name: str):
    try:
        return getattr(replace(spec, **{name: None}), f"resolved_{name}")()
    except ValueError:
        return None


def _dense_redundant_knobs(spec, arch: str) -> dict:
    """``{field: why}`` for every field of ``spec`` whose explicit value
    compiles to the same IR as leaving it at its default.

    An explicit value equal to what its policy resolves to, or a knob the body
    does not read for this spec, re-emits an existing kernel under a different
    symbol. The walk treats such a prefix as invalid; every relation here
    points at an earlier axis or at the base spec, so pruning is exact.
    Canonicalization drops these fields instead.
    """
    rules = _dense_arch(arch)
    redundant = {}
    for name in rules.policy_knobs:
        value = getattr(spec, name)
        if value is not None and value == _dense_policy_value(spec, name):
            redundant[name] = f"{name}={value!r} restates its policy"
    if not spec.persistent:
        if spec.persist_decode != "auto":
            redundant["persist_decode"] = "read only by the persistent body"
        if spec.interleave:
            redundant["interleave"] = "read only by the persistent body"
    elif (
        spec.persist_decode != "auto"
        and replace(spec, persist_decode="auto").resolved_persist_decode
        == spec.persist_decode
    ):
        redundant["persist_decode"] = (
            f"persist_decode={spec.persist_decode!r} is what auto resolves to"
        )
    if spec.persistent:
        if spec.nonpersist_decode != "auto":
            redundant["nonpersist_decode"] = "read only by the non-persistent body"
    elif (
        spec.nonpersist_decode != "auto"
        and replace(spec, nonpersist_decode="auto").resolved_nonpersist_decode
        == spec.nonpersist_decode
    ):
        redundant["nonpersist_decode"] = (
            f"nonpersist_decode={spec.nonpersist_decode!r} is what auto resolves to"
        )
    if spec.interleave and "interleave" not in redundant:
        nqb = -(-int(spec.seqlen_q) // int(spec.block_m))
        if not spec.causal or spec.resolved_persist_decode != "qb_major" or nqb < 2:
            redundant["interleave"] = (
                "read only on the causal qb_major decode with NQB > 1"
            )
    for name, why in rules.inert(spec).items():
        redundant.setdefault(name, f"{name} is {why}")
    return redundant


def _dense_redundant_knob(spec, arch: str) -> Optional[str]:
    """Why ``spec`` re-emits a kernel an earlier walk step already emits."""
    return next(iter(_dense_redundant_knobs(spec, arch).values()), None)


@lru_cache(maxsize=256)
def _dense_defaults(base, recorded: frozenset) -> Tuple[Tuple[str, object], ...]:
    """The default spec's values that are neither request fields (problem or
    output) nor resolved per problem: the candidate's body, the base constants
    (the CU-count default, the shipped WPE, the layout pads) and every dataclass
    default."""
    return tuple(
        (f.name, getattr(base, f.name))
        for f in _dataclass_fields(base)
        if f.name not in _REQUEST_FIELDS
        and f.name not in recorded
        and not (f.name in DEFAULT_OFF_DENSE_OPTIONS and getattr(base, f.name) is False)
    )


@dataclass(frozen=True)
class DenseSpace(WavesPerEuSpace):
    """One dense candidate's space. ``base`` is its default kernel spec for the
    request; ``supports`` is the kernel's own validator."""

    supports: DenseSupports = None
    recorded_fields: frozenset = frozenset()
    # Problem fields that also depend on knobs, recomputed on every build:
    # ``derived(base, knobs) -> {field: value}`` (gfx950: ``ragged`` follows
    # the swept tile).
    derived: Optional[
        Callable[[object, Mapping[str, object]], Mapping[str, object]]
    ] = None
    # The axes this candidate walks, or None for every declared dense axis in
    # scope. An empty set leaves the default spec alone.
    axis_names: Optional[frozenset] = None
    # Axes the candidate's grid fixes for every problem (a variant that pins the
    # block order pins the grid kind and the KV split with it, so every spec it
    # offers launches the kind of grid its default does): dropped from its space
    # whatever the base spec says, and the decode order is never recorded for it.
    pinned_axes: frozenset = frozenset()

    def refuse(self, base, knobs):
        # An fp8 KV base pins use_cfvst=False (the sync-dequant loader cannot
        # fill a transposed V_lds), which takes the axis out of scope: without
        # this, a pinned use_cfvst=True is filtered out as "a known knob this
        # problem does not read" and the caller is handed the opposite kernel
        # with no word that the pin was dropped. The kernel's own validator
        # refuses the combination, but the pin never reaches it.
        #
        # Scoped to fp8 on purpose. The other bases that resolve cfvst off
        # (bf16 D64, paged K/V) leave the field None, and their pins are
        # dropped by the same rule; widening the refusal to them would change
        # what every existing dense pin returns, which is not this change's
        # business.
        if getattr(base, "kv_storage_dtype", None) is not None and bool(
            knobs.get("use_cfvst", False)
        ):
            return (
                "use_cfvst=True is rejected with an fp8 KV cache: the "
                "sync-dequant loader writes V_lds in [token, dim] order and "
                "has no transposed store -- see default_use_cfvst"
            )
        return None

    def recorded(self, base):
        # A moving bottom-right diagonal on the default grid resolves its query
        # tile and KV-segment count per problem (the short-chunk rule), so both
        # are recorded there, and the gfx942 bias geometry records its decode order
        # (below). Every other base keeps its key unchanged.
        moving = getattr(base, "causal_bottom_right", False) and int(
            base.seqlen_q
        ) != int(base.seqlen_kv)
        fields = self.recorded_fields
        if moving and self.arch == "gfx942":
            # gfx942 also turns the diagonal split on for every moving diagonal.
            fields = fields | {"causal_diag_split"}
        if moving and not base.persistent:
            fields = fields | {"block_m", "kv_segments"}
        if (
            self.arch == "gfx942"
            and "nonpersist_decode" not in self.pinned_axes
            and _gfx942_order_per_problem(base)
        ):
            # The bias geometry picks the grid's decode order from the mask, so the
            # order is resolved per problem like the tile it goes with. A base that
            # leaves it to the spec's own policy resolves nothing here, and neither
            # does a candidate that pins it: the ingestor's grids keep their key as
            # it was, with a bias too.
            fields = fields | {"nonpersist_decode"}
        return fields

    def axes(self, base):
        axes = tuple(
            a for a in dense_axes_for(base, self.arch) if a.name not in self.pinned_axes
        )
        if self.axis_names is None:
            return axes
        return tuple(a for a in axes if a.name in self.axis_names)

    def production(self, base, axes, is_valid) -> Iterable[dict]:
        crossed_names = _dense_arch(self.arch).production_crossed
        crossed = [a for a in axes if a.name in crossed_names]
        rest = tuple(a for a in axes if a.name not in crossed_names)
        for choices in product(*(a.choices for a in crossed)):
            point = {k: v for choice in choices for k, v in choice}
            if point and not is_valid(point):
                continue
            for knobs in one_knob_at_a_time(
                rest, lambda k, point=point: is_valid({**point, **k})
            ):
                yield {**point, **knobs}

    def known_knobs(self, base):
        declared = tuning_axes(self.arch, "dense")
        if self.axis_names is not None:
            declared = tuple(a for a in declared if a.name in self.axis_names)
        return axis_knob_names(declared)

    def defaults(self, base, kernel):
        # The fields recorded per problem carry their value in the knobs, so the
        # fingerprint must not also hash this problem's default for them.
        return dict(_dense_defaults(base, self.recorded(base)))

    def build(self, base, knobs):
        extra = self.derived(base, knobs) if self.derived is not None else {}
        return replace(base, **knobs, **extra)

    def inert(self, base, kernel):
        inert = dict(_dense_redundant_knobs(kernel, self.arch))
        # The grid body never reads the persistent-CTA count.
        if not kernel.persistent and kernel.num_persistent != base.num_persistent:
            inert["num_persistent"] = "read only by the persistent body"
        return inert

    def validate(self, base, kernel):
        ok, why = self.supports(kernel, arch=self.arch)
        pairing = _dense_arch(self.arch).pairing
        if ok and pairing is not None:
            refusal = pairing(kernel)
            if refusal is not None:
                return False, refusal
        return ok, why

    def outer_default(self, base):
        return int(base.waves_per_eu)

    def outer_values(self, base, level):
        return waves_per_eu_sweep_values(int(base.waves_per_eu), level)

    def wrap(self, base, kernel, knobs, key, tid):
        return AttentionTuningSpec(
            path="dense",
            arch=self.arch,
            builder_kind="dense",
            compile_backend="llvm",
            candidate_name=self.candidate_name,
            tuning_id=tid,
            kernel_spec=kernel,
            variant_id=self.variant_id,
            config_key=key,
            knobs=knobs,
        )
