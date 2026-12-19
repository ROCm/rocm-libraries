# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The SDPA forward engines' alternative knobs are the knobs their shipped UEDs add.

The runtime enumerates an unslotted engine's candidates for a graph and refuses an enumeration
in which two kernels have the same tuple of UED knob values (``GenericPlanBuilder``, "Ambiguous
enrolled knob tuple"). ``gen_descriptors.FORWARD_ALTERNATIVE_KNOBS`` lists, per forward engine, the
graph-determined fields that tell apart the kernels serving one graph; the generator turns them
into knobs. The ``Test<Engine>KnobTuples`` census suites (``TestFlydslSdpaCdnaKnobTuples``,
``TestFlydslSdpaCdnaDualwaveKnobTuples``, ``TestFlydslSdpaCdnaDecodeKnobTuples``,
``TestFlydslSdpaAiwKnobTuples``, ``TestFlydslSdpaRdnaKnobTuples`` and
``TestFlydslSdpaRdnaDecodeKnobTuples``: a census over the shipped kernels and a graph set) check
that the tuples are distinct; these tests hold the dict to the shipped UEDs and KMDs, which need
no ``dvc pull``. ``sdpa_cdna_decode`` has no entry: its census suite checks that its tuning knobs
already tell apart the candidates of every graph.

The applicability sweep at the end mirrors the kernel matchers over ``instances_for`` for all six
forward ops, with no DVC content and no flydsl or torch import, and checks the tuple property
on every graph of a compact grid.
"""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Callable, NamedTuple

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
DESCRIPTORS = FLYDSL.parent / "src/engines/kernel_ingestor_engine/descriptors/FlyDSL"

sys.path.insert(0, str(FLYDSL))
sys.path.insert(0, str(FLYDSL / "kernels_src"))
import gen_descriptors as gd  # noqa: E402
from generators._instances import Instance, instances_for  # noqa: E402
from kernels.attention_rdna4 import fmha_tuning_gfx1201 as tuning  # noqa: E402

pytestmark = pytest.mark.quick

FORWARD_OPS = sorted(gd.FORWARD_ALTERNATIVE_KNOBS)


def _load(op: str, suffix: str) -> dict:
    path = DESCRIPTORS / op / f"flydsl_{op}.{suffix}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_there_are_forward_engines_to_check() -> None:
    assert FORWARD_OPS == [
        "sdpa_aiw",
        "sdpa_cdna",
        "sdpa_cdna_dualwave",
        "sdpa_gfx1250",
        "sdpa_gfx1250_prefill",
        "sdpa_rdna",
        "sdpa_rdna_decode",
    ]


@pytest.mark.parametrize("op", FORWARD_OPS)
def test_every_forward_alternative_knob_is_an_int_kmd_field_of_its_op(op: str) -> None:
    types = {f["name"]: f["type"] for f in _load(op, "kmd")["fields"]}
    for field in gd.FORWARD_ALTERNATIVE_KNOBS[op]:
        assert types.get(field) == "int", (op, field)


@pytest.mark.parametrize("op", FORWARD_OPS)
def test_the_shipped_engine_adds_exactly_the_forward_alternative_knobs(op: str) -> None:
    knobs = set(_load(op, "ued")["knobs"])
    assert knobs - gd.TUNING_FIELDS == gd.FORWARD_ALTERNATIVE_KNOBS[op], op


# ---------------------------------------------------------------------------
# Applicability sweep
#
# One function per kernel family mirrors the kernel matchers' baked-field rules
# (``familyKernelMatches`` for the CDNA engines, ``familyMatches`` for the RDNA ones,
# ``flydslSdpaAiwKernelMatches`` for the aiw one) on a graph described by the fields those
# rules read. Each spec of a compact grid is matched against every instance of an op and
# arch; the instances a spec matches are the candidates the runtime enumerates for it.
# ---------------------------------------------------------------------------

SWEEP_OPS = sorted({*FORWARD_OPS, "sdpa_cdna_decode"})

# A graph's additive bias, by dtype and by what the objects can read: ``q`` in the query's
# dtype and ``f32``; ``vec`` contiguous along the keys and row-aligned, ``strided`` anything else.
BIAS_KINDS = ("none", "q_vec", "q_strided", "f32_vec", "f32_strided")

# The generic head-dim marker of an RDNA or aiw row (a ``None`` knob).
GENERIC = 0
QK_MASK_ALIGN = 8


def _bias_kinds(dtype: str) -> tuple[str, ...]:
    """The bias kinds a graph of @p dtype can carry: an f32 graph's bias is the f32 one."""
    return tuple(b for b in BIAS_KINDS if dtype != "f32" or not b.startswith("q_"))


def _baked(knobs: dict, name: str) -> int | None:
    value = knobs.get(name)
    return GENERIC if value is None and name in knobs else value


# The CDNA families' constants (``familyKnob``): a field one of them fixes is read from here
# rather than from the row.
_CDNA_CONSTANTS = {
    "sdpa_cdna": {"any_diagonal": 1, "split_kv": 0, "pack_gqa": 0},
    "sdpa_cdna_dualwave": {
        "kv_align": 0,
        "dv_split": 1,
        "split_kv": 0,
        "pack_gqa": 0,
        "bias_kstrided": 0,
        "has_dropout": 0,
        "v_mask": 0,
    },
    "sdpa_cdna_decode": {
        "any_diagonal": 1,
        "kv_align": 0,
        "split_kv": 1,
        "pack_gqa": 1,
        "bias_kstrided": 0,
        "has_dropout": 0,
        "v_mask": 0,
    },
}


class Spec(NamedTuple):
    """A graph as the kernel matchers read it."""

    dtype: str
    head_dim: int
    head_dim_v: int
    causal: int
    bias: str
    sink: int
    dropout: int
    kv_aligned: bool  # the key length is a multiple of every kv_align an object bakes
    diag_zero: bool  # the causal diagonal is the plain top-left one


def _flag(op: str, knobs: dict, name: str) -> int:
    """A row's field as the matcher reads it: a family constant, else the row's, else 0."""
    constants = _CDNA_CONSTANTS.get(op, {})
    return constants[name] if name in constants else knobs.get(name) or 0


def _cdna_matches(op: str, k: dict, s: Spec) -> bool:
    """``familyKernelMatches`` on the fields a row bakes."""
    biased = s.bias != "none"
    dualwave = op == "sdpa_cdna_dualwave"
    split = _flag(op, k, "split_kv") == 1
    # Only a key-contiguous, row-aligned bias in the query's dtype is read by the vectorized objects.
    expected_vec_bias = "f32_vec" if s.dtype == "f32" else "q_vec"
    if biased and _flag(op, k, "bias_kstrided") == 0 and s.bias != expected_vec_bias:
        return False
    if _CDNA_CONSTANTS[op].get("any_diagonal", k.get("any_diagonal")) == 0 and (
        not s.diag_zero
    ):
        return False
    if s.dtype == "f32" and (dualwave or split):
        return False
    if _flag(op, k, "kv_align") > 0 and not s.kv_aligned:
        return False
    qk_mask = _flag(op, k, "qk_mask")
    v_mask = _flag(op, k, "v_mask")
    baked_d, baked_dv = k["head_dim"], k["head_dim_v"]
    follows = qk_mask == 1 and baked_dv == baked_d
    if v_mask == 1:
        if (
            not follows
            or split
            or s.head_dim_v == s.head_dim
            or s.head_dim_v > baked_dv
            or s.head_dim_v % QK_MASK_ALIGN
        ):
            return False
    elif (s.head_dim_v != s.head_dim) if follows else (baked_dv != s.head_dim_v):
        return False
    if qk_mask == 1:
        return s.head_dim <= baked_d and s.head_dim % QK_MASK_ALIGN == 0
    return qk_mask == 0 and baked_d == s.head_dim


def _rdna_matches(op: str, k: dict, s: Spec) -> bool:
    """``familyMatches`` plus the engine's tile check, on the fields a row bakes."""
    baked_d, baked_dv = _baked(k, "head_dim"), _baked(k, "head_dim_v")
    head_max = k["head_dim_max"]
    if baked_d == GENERIC:
        if s.head_dim % QK_MASK_ALIGN or s.head_dim > head_max:
            return False
    elif baked_d != s.head_dim or head_max != s.head_dim:
        return False
    if _flag(op, k, "v_mask") == 1:
        if (
            baked_d != GENERIC
            or baked_dv != GENERIC
            or s.head_dim_v == s.head_dim
            or s.head_dim_v > head_max
            or s.head_dim_v % QK_MASK_ALIGN
        ):
            return False
    elif (
        (s.head_dim_v != s.head_dim)
        if baked_dv == GENERIC
        else (baked_dv != s.head_dim_v)
    ):
        return False
    if s.bias != "none" and k["bias_q"] != (1 if s.bias.startswith("q_") else 0):
        return False
    # The decode objects take one 16-row tile; every object's column split divides its head.
    if op == "sdpa_rdna_decode" and k["block_m"] != 16:
        return False
    return k["dv_split"] > 0 and head_max % k["dv_split"] == 0


def _aiw_matches(op: str, k: dict, s: Spec) -> bool:
    """``flydslSdpaAiwKernelMatches`` on the fields a row bakes."""
    baked_d = _baked(k, "head_dim")
    if baked_d == GENERIC:
        if (
            s.head_dim % QK_MASK_ALIGN
            or s.head_dim_v % QK_MASK_ALIGN
            or max(s.head_dim, s.head_dim_v) > k["head_dim_max"]
        ):
            return False
    elif baked_d != s.head_dim or k["head_dim_v"] != s.head_dim_v:
        return False
    if s.bias == "none":
        return True
    # An f32 mask needs an f32 object; a key axis not contiguous needs a strided one.
    return k["bias_f32"] == (1 if s.bias.startswith("f32_") else 0) and (
        k["bias_kstrided"] == 1 or s.bias.endswith("_vec")
    )


def _gfx1250_matches(op: str, k: dict, s: Spec) -> bool:
    """``flydslSdpaGfx1250KernelMatches`` on the fields a row bakes."""
    if (
        _baked(k, "head_dim") == GENERIC
        and k.get("head_dim_max", 0) > 512
        and s.head_dim <= 512
    ):
        return False
    return _rdna_matches(op, k, s)


def _gfx1250_prefill_matches(op: str, k: dict, s: Spec) -> bool:
    """``flydslSdpaGfx1250PrefillKernelMatches`` on the fields a row bakes."""
    del op
    return s.head_dim == k["head_dim"] and s.head_dim_v == k["head_dim_v"]


_MATCHERS: dict[str, Callable[[str, dict, Spec], bool]] = {
    "sdpa_cdna": _cdna_matches,
    "sdpa_cdna_dualwave": _cdna_matches,
    "sdpa_cdna_decode": _cdna_matches,
    "sdpa_gfx1250": _gfx1250_matches,
    "sdpa_gfx1250_prefill": _gfx1250_prefill_matches,
    "sdpa_rdna": _rdna_matches,
    "sdpa_rdna_decode": _rdna_matches,
    "sdpa_aiw": _aiw_matches,
}

# The tuning table's schedule an aiw row records beside its baked fields (the generator's
# ``_SCHEDULE_KNOBS``).
_AIW_SCHEDULE = (
    "block_m",
    "block_n",
    "row_subtiles",
    "waves_per_eu",
    "k_prefetch_dist",
    "v_prefetch_dist",
    "kv_addr_hoist",
)


def _aiw_knobs(instance: Instance) -> dict:
    """An aiw row's knobs with the tuning table's schedule and the workgroup size it implies."""
    k = instance.knobs
    padded = k["head_dim"] is None
    meta = tuning.FmhaInputMetadata(
        num_heads=8,
        head_dim=k["head_dim_max"] - 8 if padded else k["head_dim"],
        causal=bool(k["causal"]),
        dtype_str=instance.dtype,
        head_dim_v=None if padded else k["head_dim_v"],
        bias=bool(k["has_bias"]),
        bias_f32=bool(k["bias_f32"]),
        bias_key_strided=bool(k["bias_kstrided"]),
        sink=bool(k["has_sink"]),
        **({"dropout": True, "philox_width": 32} if k["has_dropout"] else {}),
    )
    if k.get("block_m") is not None:
        overrides = tuning.FmhaKnobs(
            block_m=k["block_m"],
            block_n=32,
            row_subtiles=1,
            k_prefetch_dist=0,
            v_prefetch_dist=0,
        )
    elif padded and k["head_dim_max"] == 80:
        overrides = tuning.FmhaKnobs(row_subtiles=1)
    else:
        overrides = None
    plan = tuning.plan(meta, overrides=overrides).knobs
    knobs = dict(k)
    knobs.update({name: int(getattr(plan, name)) for name in _AIW_SCHEDULE})
    # The workgroup is NUM_WAVES * 32: with the K prefetch off, one wave per 16 * row_subtiles
    # rows of block_m and no shards; otherwise the row tiles the head dim allows, times the
    # shards that divide the V/O window.
    shards = plan.shards
    if shards is None:
        shards = (
            1
            if plan.k_prefetch_dist == 0 or plan.row_subtiles > 1
            else tuning.resolve_shards(
                plan.block_dmodel,
                plan.block_dmodel_v or plan.block_dmodel,
                plan.block_n,
            )
        )
    if plan.k_prefetch_dist == 0:
        waves = plan.block_m // (16 * plan.row_subtiles)
    else:
        waves = max(
            1, tuning.q_tiles_per_block(plan.block_dmodel, shards) // plan.row_subtiles
        )
        waves *= shards
    knobs["block_threads"] = waves * 32
    return knobs


def _row_knobs(op: str, instance: Instance) -> dict:
    return _aiw_knobs(instance) if op == "sdpa_aiw" else instance.knobs


def _head_dim_pairs(rows: list[dict]) -> list[tuple[int, int]]:
    """The (head_dim, head_dim_v) pairs to sweep: every row's own, its tile's widths, and one
    step below each (a generic tier's range, a pair tier's narrower V)."""
    pairs: set[tuple[int, int]] = set()
    for k in rows:
        d, dv = k.get("head_dim"), k.get("head_dim_v")
        top = k.get("head_dim_max") or d
        if d and dv:
            pairs.add((d, dv))
        for width in filter(None, (d, dv, top)):
            pairs.add((width, width))
        if top:
            pairs.update({(top - 8, top - 8), (top, top - 8), (top - 8, top)})
    return sorted(p for p in pairs if min(p) > 0 and not any(x % 8 for x in p))


def _sweep(op: str, arch: str) -> tuple[list[tuple], list[bool], int]:
    """Match every spec of the grid against the rows of @p op on @p arch.

    Returns the collisions (a spec and the instances sharing an enrolled knob tuple), the
    per-row matched flags and the number of specs.
    """
    instances = instances_for(op, arch)
    rows = [_row_knobs(op, i) for i in instances]
    enrolled = _load(op, "ued")["knobs"]
    tuples = [tuple(k.get(name) for name in enrolled) for k in rows]
    matches = _MATCHERS[op]
    # A spec can match only rows that agree with it on these, so group the rows by them.
    buckets: dict[tuple, list[int]] = {}
    for n, (i, k) in enumerate(zip(instances, rows)):
        key = (
            i.dtype,
            k["causal"],
            _flag(op, k, "has_sink"),
            _flag(op, k, "has_dropout"),
            k["has_bias"],
            k.get("gqa_ratio") if op == "sdpa_gfx1250_prefill" else None,
        )
        buckets.setdefault(key, []).append(n)
    pairs = _head_dim_pairs(rows)
    matched = [False] * len(rows)
    collisions: list[tuple] = []
    specs = 0
    for (dtype, causal, sink, dropout, has_bias, _gqa), members in buckets.items():
        kinds = [b for b in _bias_kinds(dtype) if (b != "none") == bool(has_bias)]
        kv_values = (
            (True, False)
            if any(_flag(op, rows[n], "kv_align") for n in members)
            else (True,)
        )
        diag_values = (
            (True, False)
            if any(
                _CDNA_CONSTANTS.get(op, {}).get(
                    "any_diagonal", rows[n].get("any_diagonal")
                )
                == 0
                for n in members
            )
            else (True,)
        )
        for (d, dv), bias, kv_aligned, diag_zero in product(
            pairs, kinds, kv_values, diag_values
        ):
            spec = Spec(
                dtype, d, dv, causal, bias, sink, dropout, kv_aligned, diag_zero
            )
            specs += 1
            hits = [n for n in members if matches(op, rows[n], spec)]
            for n in hits:
                matched[n] = True
            seen: dict[tuple, int] = {}
            for n in hits:
                if tuples[n] in seen:
                    collisions.append(
                        (spec, instances[seen[tuples[n]]].name, instances[n].name)
                    )
                seen.setdefault(tuples[n], n)
    return collisions, matched, specs


def _archs(op: str) -> list[str]:
    return sorted(p.stem for p in (DESCRIPTORS / op).glob("*.dvc"))


@pytest.mark.parametrize(
    "op,arch", [(op, arch) for op in SWEEP_OPS for arch in _archs(op)]
)
def test_every_instance_is_matched_and_no_graph_enumerates_a_knob_tuple_twice(
    op: str, arch: str
) -> None:
    collisions, matched, specs = _sweep(op, arch)
    assert specs > 0, (op, arch)
    assert not collisions, (op, arch, collisions[:3])
    unmatched = [i.name for i, hit in zip(instances_for(op, arch), matched) if not hit]
    assert not unmatched, (op, arch, unmatched[:5])


def test_the_sweep_imports_neither_torch_nor_flydsl() -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import test_sdpa_fwd_enumeration as t\n"
        "op = t.SWEEP_OPS[0]\n"
        "arch = t._archs(op)[0]\n"
        "t._sweep(op, arch)\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'flydsl'))\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


@pytest.mark.parametrize("arch", ["gfx11-generic", "gfx12-generic"])
@pytest.mark.parametrize(
    "head_dim,head_dim_v",
    [(64, 32), (64, 96), (128, 64), (256, 128)],
)
def test_rdna_f32_unequal_head_dims_are_matched_by_v_mask_tiers(
    arch: str, head_dim: int, head_dim_v: int
) -> None:
    instances = instances_for("sdpa_rdna", arch)
    for causal in (0, 1):
        for bias in ("none", "f32_vec"):
            spec = Spec("f32", head_dim, head_dim_v, causal, bias, 0, 0, True, True)
            hits = [
                inst
                for inst in instances
                if inst.dtype == "f32"
                and inst.knobs["causal"] == causal
                and inst.knobs["has_bias"] == (0 if bias == "none" else 1)
                and inst.knobs["has_dropout"] == 0
                and _rdna_matches("sdpa_rdna", inst.knobs, spec)
            ]
            assert hits, (arch, head_dim, head_dim_v, causal, bias)
            assert all(inst.knobs["v_mask"] == 1 for inst in hits)
            top = max(hits, key=lambda inst: inst.priority)
            expected_tier = next(
                t for t in (64, 128, 256) if t >= max(head_dim, head_dim_v)
            )
            assert top.knobs["head_dim_max"] == expected_tier
