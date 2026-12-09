# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unified tiled-attention tuning: geometry variants and their knob space.

A variant fixes the geometry (codepath, tile, warps, segments, backend); the
knobs on its axes vary the rest. :class:`UnifiedSpace` states the unified
rules as the hooks of the shared :class:`rocke.dispatch.tuning.KnobSpace`,
which makes every spec -- production stacks, the full walk, the sampler, knob
pins and id search all go through its ``canonicalize``.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields as _dataclass_fields
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Tuple

from kernels.common.attention_unified import (
    _enable_gfx942_3d_wide_kv_load,
    _kv_cache_policy_3d,
    _kv_lds_swizzle_3d,
    _wave_page_id_load_3d,
)

from rocke.dispatch.tuning import WavesPerEuSpace

from .axes import (
    DEAD_END_KNOBS,
    KNOWN_WRONG_KNOBS,
    _CODEPATH_KNOBS,
    _NARROW_ONLY_KNOBS,
    _PROD_INTERLEAVE,
    _PROD_INTERLEAVE_STACKS,
    _PROD_PAD,
    _PROD_PAD_STACKS,
    _PRODUCTION_STACKS,
    _TRANSPOSED_ONLY_KNOBS,
    _items,
    axis_knob_names,
    tuning_axes,
)
from .common import (
    ATTENTION_ABI_VERSION,
    DEFAULT_OFF_REDUCE_OPTIONS,
    AttentionRequest,
    AttentionTuningSpec,
    attention_problem,
)
from .tuning_specs import (
    ExplicitAttention2DConfig,
    ExplicitAttention3DConfig,
    make_explicit_attention_2d_spec,
    make_explicit_attention_3d_specs,
    resolve_num_segments,
)
from .waves import FULL_WAVES, PRODUCTION_WAVES

TUNING_ALGORITHM = "unified_tuning"


@dataclass(frozen=True)
class AttentionGeometryVariant:
    arch: str
    path: str
    codepath: str
    builder_kind: str
    tile_policy: str
    num_warps: int = 1
    block_m_per_warp: int = 16
    # 3D: a count, or 0 for the split rule's; unused on 2D.
    num_segments: int = 0
    compile_backend: str = "llvm"

    @property
    def variant_id(self) -> str:
        if self.path == "2d":
            tile = self.tile_policy.replace("x", "xb")
            return (
                f"{self.codepath}_nw{self.num_warps}_mw"
                f"{self.block_m_per_warp}_t{tile}_{self.compile_backend}"
            )
        tile = self.tile_policy.replace("x", "xb")
        seg = self.num_segments or "auto"
        return f"{self.codepath}_seg{seg}_t{tile}"

    @property
    def candidate_name(self) -> str:
        return f"attention_{self.arch}_u{self.path}_{self.variant_id}"

    @property
    def spec_id(self) -> str:
        return f"{self.arch}_u{self.path}_{self.variant_id}"


def _policy_conflict(arch: str, knobs: Mapping[str, object]) -> Optional[str]:
    if not knobs.get("use_transposed_qk_32x32"):
        for name in _TRANSPOSED_ONLY_KNOBS.get(arch, ()):
            if knobs.get(name):
                return f"{name} is only emitted on the transposed-32x32 path"
    if knobs.get("use_mfma_32x32"):
        for name in _NARROW_ONLY_KNOBS.get(arch, ()):
            if knobs.get(name):
                return f"{name} is only emitted in the 16x16 QK loop"
    return None


def _explicit_3d_specs(problem, variant, knobs, wpe):
    config = ExplicitAttention3DConfig(
        num_segments=variant.num_segments,
        tile_policy=variant.tile_policy,
        waves_per_eu=wpe,
        knobs=_items(knobs),
    )
    return make_explicit_attention_3d_specs(problem, config, arch=variant.arch)


def _explicit_2d_spec(problem, variant, knobs, wpe):
    config = ExplicitAttention2DConfig(
        num_warps=variant.num_warps,
        block_m_per_warp=variant.block_m_per_warp,
        tile_policy=variant.tile_policy,
        waves_per_eu=wpe,
        compile_backend=variant.compile_backend,
        builder_kind=variant.builder_kind,
        knobs=_items(knobs),
    )
    return make_explicit_attention_2d_spec(problem, config, arch=variant.arch)


# 3D spec fields whose base the explicit builder resolves per problem
# (``make_explicit_attention_3d_specs``), not the dataclass default. A knob
# equal to the policy value restates it, and every 3D id records the effective
# value, so the same knobs name the same kernel on every problem.
_3D_POLICY_FIELDS: Mapping[str, Callable[..., object]] = {
    "kv_cache_policy": _kv_cache_policy_3d,
}


def _dispatch_3d_knobs(problem, arch: str) -> dict:
    """The K/V layout knobs the dispatcher's 3D spec builder turns on for
    ``problem`` (``_spec_generic_3d``)."""
    knobs = {
        "use_kv_lds_swizzle": _kv_lds_swizzle_3d(problem, arch),
        "use_wave_page_id_load": _wave_page_id_load_3d(problem, arch),
    }
    if arch == "gfx942":
        knobs["use_wide_kv_load"] = _enable_gfx942_3d_wide_kv_load(problem, arch)
    return {name: True for name, on in knobs.items() if on}


def _variant_axes(variant: AttentionGeometryVariant):
    if variant.builder_kind == "gfx942_4warp_gqa":
        return ()  # the 4-warp GQA builder reads no tuning knobs
    return tuning_axes(variant.arch, variant.path)


# ``use_scalar_reduce`` is admitted in the tuning space only where Pass 1/2
# keeps per-segment factors in wave registers via ``v_readlane_b32``
# (``num_segments <= 64``), guaranteeing 0-LDS codegen and 100% bit-exact
# output on both bf16 and fp16.
_SCALAR_REDUCE_MAX_SEGMENTS = 64

_LSE_OUTPUT_FIELDS = frozenset({"emit_lse", "lse_layout"})


@lru_cache(maxsize=None)
def _field_defaults(spec_type: type) -> Mapping[str, object]:
    """Declared field defaults (``MISSING`` for required fields)."""
    return {f.name: f.default for f in _dataclass_fields(spec_type)}


@lru_cache(maxsize=None)
def _declared_defaults(spec_type: type) -> Tuple[Tuple[str, object], ...]:
    """The fields with a declared default -- the ones knobs are a delta
    against -- for the defaults fingerprint."""
    return tuple(
        (name, value)
        for name, value in _field_defaults(spec_type).items()
        if value is not MISSING
    )


def _other_codepath_knobs(arch: str, knobs: Mapping[str, object]) -> frozenset:
    """The set knobs in ``knobs`` that only another codepath's body emits (see
    :func:`_policy_conflict`); on this one they re-emit the same kernel."""
    inert = set()
    if not knobs.get("use_transposed_qk_32x32"):
        inert.update(k for k in _TRANSPOSED_ONLY_KNOBS.get(arch, ()) if knobs.get(k))
    if knobs.get("use_mfma_32x32"):
        inert.update(k for k in _NARROW_ONLY_KNOBS.get(arch, ()) if knobs.get(k))
    return frozenset(inert)


def _production_knob_sets(variant: AttentionGeometryVariant):
    """Curated stacks for one geometry, plus their pad / interleave variants.

    A stack that turns on a dead-end or known-wrong knob is a data error: the
    production level exists to keep those out.
    """
    stacks = _PRODUCTION_STACKS.get((variant.arch, variant.codepath))
    if not stacks:
        return
    base = dict(_CODEPATH_KNOBS.get((variant.arch, variant.codepath), {}))
    banned = DEAD_END_KNOBS.get(variant.arch, frozenset()) | KNOWN_WRONG_KNOBS.get(
        variant.arch, frozenset()
    )
    for name, overrides in stacks:
        knobs = dict(base)
        knobs.update(overrides)
        if any(knobs.get(knob) for knob in banned):
            raise ValueError(
                f"production stack {variant.arch}/{variant.codepath}/{name} "
                f"sets a dead-end knob"
            )
        yield knobs
        if (
            name in _PROD_PAD_STACKS
            and variant.arch == "gfx950"
            and variant.codepath != "narrow"
        ):
            yield {**knobs, **_PROD_PAD}
        if (
            name in _PROD_INTERLEAVE_STACKS
            and variant.arch == "gfx950"
            and variant.codepath == "transposed32"
        ):
            yield {**knobs, **_PROD_INTERLEAVE}


def _sets_dead_end(spec: AttentionTuningSpec) -> bool:
    banned = DEAD_END_KNOBS.get(spec.arch, frozenset())
    return any(getattr(spec.kernel_spec, knob, False) for knob in banned)


# gfx950 2D LDS rules. The tiled 2D validator does not model LDS, so an
# over-budget spec only fails at codegen. These mirror attention_tiled_2d.py;
# whether the KQ pad is laid out and whether Q is staged in K_lds come from
# the spec itself.
_KQ_PAD_KNOBS = ("use_kq_lds_pad", "kq_lds_pad_halves")


def _k_schedule_bufs(spec) -> int:
    if spec.use_k_single_buffer:
        return 1
    depth = int(spec.kv_ring_depth)
    return depth if depth > 2 else 2


def _gfx950_2d_lds_bytes(spec) -> int:
    """The LDS pool the LLVM lowering packs for one gfx950 tiled 2D spec."""
    tile = int(spec.tile_size_eff)
    head = int(spec.head_size)
    block_m = int(spec.block_m)
    kv_fp8 = spec.kv_storage_dtype == "fp8e4m3"
    fp8_qk = spec.fp8_k_in_lds
    fp8_pv = kv_fp8 and bool(spec.use_fp8_mfma_pv)
    k_elem_bytes = 1 if fp8_qk else 2
    v_elem_bytes = 1 if fp8_pv else 2
    k_bufs = _k_schedule_bufs(spec)
    v_bufs = 2 if spec.use_v_double_buffer else 1

    slab_rows = spec.kq_lds_pad_slab_rows
    if slab_rows:
        slab_cols = slab_rows * head + int(spec.kq_lds_pad_halves)
        k_bytes = k_bufs * (tile // slab_rows) * slab_cols * k_elem_bytes
    else:
        k_bytes = k_bufs * tile * head * k_elem_bytes
    v_bytes = v_bufs * tile * head * v_elem_bytes

    transposed = bool(spec.use_mfma_32x32 and spec.use_transposed_qk_32x32)
    p_bytes = (
        0
        if spec.use_register_pv or transposed
        else block_m * (tile + (16 if fp8_pv else 8)) * v_elem_bytes
    )
    q_bytes = (
        0 if spec.use_q_direct_reg or spec.q_staged_in_k_lds else block_m * head * 2
    )
    acc_bytes = block_m * (32 if head <= 64 else head) * 2
    fp8_staging_bytes = 3 * tile * head if fp8_qk else 0
    loop_bytes = k_bytes + v_bytes + p_bytes + q_bytes + fp8_staging_bytes
    # The transposed body touches the epilogue slab only after the KV loop, so
    # the lowering's liveness packing overlays it on the loop buffers.
    if transposed:
        return max(loop_bytes, acc_bytes)
    return loop_bytes + acc_bytes


def _gfx950_2d_legality(spec) -> Tuple[bool, str]:
    from rocke.core.arch import ArchTarget

    capacity = ArchTarget.from_gfx("gfx950").lds_capacity_bytes
    used = _gfx950_2d_lds_bytes(spec)
    if used > capacity:
        return False, (
            f"estimated LDS {used} B exceeds the gfx950 {capacity} B LDS budget; "
            "codegen would fail"
        )
    return True, "ok"


class UnifiedKernels(NamedTuple):
    kernel_spec: Any
    reduce_spec: Any = None


@dataclass(frozen=True)
class UnifiedSpace(WavesPerEuSpace):
    """One geometry variant's space. ``base`` is the request's
    ``UnifiedAttentionProblem``."""

    variant: AttentionGeometryVariant = None

    # A problem whose production stacks are all illegal can still have a
    # legal full-space point; auto takes the first one that is not a dead end.
    default_from_full = True

    def _resolved_num_segments(self, base) -> int:
        return resolve_num_segments(base, self.variant.num_segments, arch=self.arch)

    def _scalar_reduce_admitted(self, base) -> bool:
        return (
            self.arch == "gfx950"
            and self.path == "3d"
            and self._resolved_num_segments(base) <= _SCALAR_REDUCE_MAX_SEGMENTS
        )

    def axes(self, base):
        axes = _variant_axes(self.variant)
        if (
            self.arch == "gfx950"
            and self.path == "3d"
            and not self._scalar_reduce_admitted(base)
        ):
            return tuple(a for a in axes if a.name != "use_scalar_reduce")
        return axes

    def fixed(self, base):
        return _CODEPATH_KNOBS.get((self.arch, self.variant.codepath), {})

    def _rule_segments(self) -> bool:
        """Whether the variant takes the split rule's segment count."""
        return self.path == "3d" and self.variant.num_segments == 0

    def known_knobs(self, base):
        known = axis_knob_names(_variant_axes(self.variant))
        # A rule variant's id records the count the rule resolved to.
        return known | {"num_segments"} if self._rule_segments() else known

    def refuse(self, base, knobs):
        wrong = sorted(k for k in KNOWN_WRONG_KNOBS.get(self.arch, ()) if knobs.get(k))
        if wrong:
            return f"{wrong} are known to produce wrong output on {self.arch}"
        if (
            self.arch == "gfx950"
            and self.path == "3d"
            and knobs.get("use_scalar_reduce")
            and not self._scalar_reduce_admitted(base)
        ):
            nseg = self._resolved_num_segments(base)
            return (
                f"use_scalar_reduce requires num_segments <= "
                f"{_SCALAR_REDUCE_MAX_SEGMENTS} (got {nseg})"
            )
        if self._rule_segments() and "num_segments" in knobs:
            # A recorded count replays only while the rule still resolves to it.
            want = resolve_num_segments(base, 0, arch=self.arch)
            if knobs["num_segments"] != want:
                return (
                    f"{self.candidate_name} takes the split rule's segment count, "
                    f"{want} for this problem, not {knobs['num_segments']!r}"
                )
        return None

    def prefilter(self, base, knobs):
        inert = _other_codepath_knobs(self.arch, {**self.fixed(base), **knobs})
        return {k: v for k, v in knobs.items() if k not in inert}

    def build(self, base, knobs):
        knobs = dict(knobs)
        wpe = knobs.pop("waves_per_eu", None)
        if self.path == "3d":
            return UnifiedKernels(*_explicit_3d_specs(base, self.variant, knobs, wpe))
        return UnifiedKernels(_explicit_2d_spec(base, self.variant, knobs, wpe))

    def field_value(self, kernel, name):
        value = getattr(kernel.kernel_spec, name, MISSING)
        if value is MISSING and kernel.reduce_spec is not None:
            return getattr(kernel.reduce_spec, name, MISSING)
        return value

    def defaults(self, base, kernel):
        reduce = kernel.reduce_spec
        recorded = self.recorded(base)
        return {
            "codepath": dict(self.fixed(base)),
            # The LSE output fields are outputs the caller selects, not defaults
            # that knobs are a delta against: keeping them out of the kernel and
            # the split-KV reduce defaults leaves every config_key, and so every
            # stored pin, as before the fields existed.
            "kernel": {
                name: value
                for name, value in _declared_defaults(type(kernel.kernel_spec))
                if name not in recorded and name not in _LSE_OUTPUT_FIELDS
            },
            "reduce": (
                None
                if reduce is None
                else {
                    name: value
                    for name, value in _declared_defaults(type(reduce))
                    if name not in _LSE_OUTPUT_FIELDS
                    and not (name in DEFAULT_OFF_REDUCE_OPTIONS and value is False)
                }
            ),
        }

    def recorded(self, base):
        if self.path != "3d":
            return frozenset()
        rule = {"num_segments"} if self._rule_segments() else set()
        return frozenset(_3D_POLICY_FIELDS) | rule

    def base_value(self, base, kernel, name):
        policy = _3D_POLICY_FIELDS.get(name) if self.path == "3d" else None
        if policy is not None:
            return policy(base, arch=self.arch)
        value = _field_defaults(type(kernel.kernel_spec)).get(name, MISSING)
        if value is MISSING and kernel.reduce_spec is not None:
            return _field_defaults(type(kernel.reduce_spec)).get(name, MISSING)
        return value

    def _gfx950_2d(self) -> bool:
        return self.arch == "gfx950" and self.path == "2d"

    def inert(self, base, kernel):
        spec = kernel.kernel_spec
        if not self._gfx950_2d() or not spec.use_kq_lds_pad:
            return {}
        why = spec.kq_lds_pad_off_reason
        return {} if why is None else dict.fromkeys(_KQ_PAD_KNOBS, why)

    def validate(self, base, kernel):
        if (
            self.arch == "gfx950"
            and self.path == "3d"
            and kernel.reduce_spec is not None
            and getattr(kernel.reduce_spec, "use_scalar_reduce", False)
            and kernel.reduce_spec.num_segments > _SCALAR_REDUCE_MAX_SEGMENTS
        ):
            return (
                False,
                f"use_scalar_reduce requires num_segments <= "
                f"{_SCALAR_REDUCE_MAX_SEGMENTS} "
                f"(got {kernel.reduce_spec.num_segments})",
            )
        if not self._gfx950_2d():
            return True, "ok"
        return _gfx950_2d_legality(kernel.kernel_spec)

    def outer_values(self, base, level):
        if level == "production" and self.path == "2d":
            return PRODUCTION_WAVES
        return FULL_WAVES

    def production(self, base, axes, is_valid):
        # 3D leads with the dispatcher's knobs for this problem, so a variant's
        # default spec is the shipped kernel at the variant's geometry.
        if self.path == "3d":
            yield _dispatch_3d_knobs(base, self.arch)
        yield from _production_knob_sets(self.variant)

    def is_valid(self, base, knobs):
        if _policy_conflict(self.arch, knobs):
            return False
        try:
            kernel = self.build(base, knobs)
        except (ValueError, NotImplementedError):
            return False
        return self.validate(base, kernel)[0]

    def accept_default(self, spec):
        return not _sets_dead_end(spec)

    def wrap(self, base, kernel, knobs, key, tid):
        variant = self.variant
        return AttentionTuningSpec(
            path=variant.path,
            arch=variant.arch,
            builder_kind="tiled_3d" if variant.path == "3d" else variant.builder_kind,
            compile_backend="llvm" if variant.path == "3d" else variant.compile_backend,
            candidate_name=variant.candidate_name,
            tuning_id=tid,
            kernel_spec=kernel.kernel_spec,
            fp8_fnuz=bool(base.fp8_fnuz),
            num_kv_blocks=int(base.num_kv_blocks),
            reduce_spec=kernel.reduce_spec,
            variant_id=variant.variant_id,
            config_key=key,
            knobs=knobs,
        )


@lru_cache(maxsize=None)
def unified_space(variant: AttentionGeometryVariant) -> UnifiedSpace:
    return UnifiedSpace(
        abi=ATTENTION_ABI_VERSION,
        arch=variant.arch,
        path=variant.path,
        variant_id=variant.variant_id,
        candidate_name=variant.candidate_name,
        variant=variant,
    )


def canonicalize_tuning_spec(
    problem, variant: AttentionGeometryVariant, knobs: Mapping[str, object]
) -> Tuple[Optional[AttentionTuningSpec], str]:
    """``variant`` with ``knobs`` applied, in canonical form, or ``(None, why)``."""
    return unified_space(variant).canonicalize(problem, knobs)


def _explicit_configs(
    problem, variant: AttentionGeometryVariant
) -> Iterable[AttentionTuningSpec]:
    return unified_space(variant).stream(problem, "full")


def _production_configs(problem, variant: AttentionGeometryVariant):
    return unified_space(variant).stream(problem, "production")


def iter_tuning_specs(
    req: AttentionRequest,
    variant: AttentionGeometryVariant,
    level: str = "production",
):
    """Specs for one geometry at ``level``: ``production`` walks the curated
    stacks (no dead-end knobs); ``full`` walks every kernel knob -- consume it
    through :func:`sample_tuning_specs` unless the space is known to be small."""
    return unified_space(variant).stream(attention_problem(req), level)


def sample_tuning_specs(
    req: AttentionRequest,
    variant: AttentionGeometryVariant,
    n: int,
    seed: int = 0,
) -> Iterable[AttentionTuningSpec]:
    """Up to ``n`` distinct random legal specs from the full knob space, dead
    ends included; ``KNOWN_WRONG_KNOBS`` never."""
    return unified_space(variant).sample(attention_problem(req), n, seed)
