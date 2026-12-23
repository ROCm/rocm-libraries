# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-side contract of the gfx950 dense kernel's additive bias: the spec field and
its refusals, the kernel name and cache identity, the kernel-param / launcher ABI, the
runner's bias validation, the dispatcher wiring and the bias load shape (vector on
the aligned body, scalar on the ragged one). No GPU; the numerics are
``test_attention_dense_bias_gfx950_gpu.py``.
"""

from __future__ import annotations

import re
from dataclasses import replace
import pytest

from _dense_bias_common import assert_kernel_bias_constants
from kernels.common._attention_additive_bias import (
    additive_bias_layout,
    additive_bias_strides,
    check_additive_bias_index,
)
from kernels.common._attention_dense_strides import DENSE_STRIDE_NAMES
from kernels.common.attention_dense_spec import attention_dense_cache_key
from kernels.gfx950.attention_dense import (
    LOG2E,
    Gfx950AttentionDenseSpec,
    attention_dense_signature,
    body_serves_strides,
    build_attention_dense,
    run_attention_dense_torch,
)
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.runtime.device_array import array_info
from rocke.tests.host_arrays import HostArray

_BIAS_PARAMS = [
    "additive_bias_ptr",
    "additive_bias_batch_stride",
    "additive_bias_head_stride",
    "additive_bias_sq_stride",
]

_BASE = Gfx950AttentionDenseSpec(
    batch=2,
    seqlen_q=512,
    seqlen_kv=512,
    num_query_heads=8,
    num_kv_heads=2,
    head_size=128,
    causal=True,
    dtype="bf16",
)

# The grid-body modes the bias composes with.
_MODES = {
    "default": {},
    "noncausal": {"causal": False},
    "d64_fp16": {"head_size": 64, "dtype": "fp16"},
    "window": {"sliding_window": 128},
    "bottom_right": {"seqlen_kv": 1024, "causal_bottom_right": True},
    "ragged": {"seqlen_q": 500, "seqlen_kv": 700, "ragged": True},
    "varlen": {"varlen": True},
    "sinks": {"use_sinks": True},
    "lse": {"emit_lse": True},
    "lse_d64": {"emit_lse": True, "head_size": 64, "dtype": "fp16"},
    "lookahead": {"right_bound": 16},
}


def _bias(spec_kw):
    return replace(_BASE, **spec_kw, use_additive_bias=True)


@pytest.mark.parametrize("mode", list(_MODES))
def test_kernel_params_match_the_launcher_signature(mode):
    """KernelLauncher packs kernargs by position, so the builder's params and
    attention_dense_signature must name the same list, the four bias params before
    the twelve strides."""
    spec = _bias(_MODES[mode])
    params = [p.name for p in build_attention_dense(spec).params]
    assert params == [a["name"] for a in attention_dense_signature(spec)]
    # The four bias params come before the twelve launch-time strides, which stay last.
    assert params[-16:-12] == _BIAS_PARAMS
    assert tuple(params[-12:]) == DENSE_STRIDE_NAMES
    plain = replace(spec, use_additive_bias=False)
    plain_params = [p.name for p in build_attention_dense(plain).params]
    assert plain_params == params[:-16] + params[-12:]


# The modes whose body keeps packed addressing with the bias off too.
_PACKED_MODES = ("ragged", "varlen")


@pytest.mark.parametrize("mode", list(_MODES))
def test_a_bias_body_takes_packed_tensors_only(mode):
    """The bias reads are written against packed Q/K/V/O, so a bias body ignores its
    12 stride kernargs and the runner admits packed tensors only. The same mode
    without the bias reads them, except the modes that are packed anyway: the bias
    alone turns the strides off."""
    spec = _bias(_MODES[mode])
    assert body_serves_strides(spec) is False
    plain = replace(spec, use_additive_bias=False)
    assert body_serves_strides(plain) is (mode not in _PACKED_MODES)


@pytest.mark.parametrize("mode", list(_MODES))
def test_bias_is_in_the_name_and_the_cache_key(mode):
    spec = _bias(_MODES[mode])
    plain = replace(spec, use_additive_bias=False)
    assert "_addb" in spec.kernel_name()
    assert "addb" not in plain.kernel_name()
    assert attention_dense_cache_key(spec, arch="gfx950") != attention_dense_cache_key(
        plain, arch="gfx950"
    )


_BIAS_X4_LOAD = re.compile(r"load <4 x float>, ptr addrspace\(1\) [^,]+, align (\d+)")
# The tile's bias pointer: additive_bias_elem_ptr's byte GEP off the bias kernarg.
_BIAS_TILE_PTR = re.compile(
    r"%(\S+) = getelementptr inbounds i8, ptr addrspace\(1\) %additive_bias_ptr, i64 %\S+\n"
)
# An x4 bias load at a constant element offset from a tile pointer.
_BIAS_X4_AT = re.compile(
    r"%(\S+) = getelementptr inbounds float, ptr addrspace\(1\) %(\S+), i32 (\d+)\n"
    r"\s*%\S+ = load <4 x float>, ptr addrspace\(1\) %\1, align 4\n"
)


@pytest.mark.parametrize("mode", list(_MODES))
def test_the_aligned_body_reads_the_bias_four_keys_per_element_aligned_load(mode):
    """The non-ragged body reads the bias with one <4 x float> load per four keys,
    element-aligned only (the host contract promises no 16-byte alignment), all
    from ONE pointer per KV tile at constant element offsets 0, 8, ... (so the
    backend folds them into load immediates); the ragged body keeps masked scalar
    loads, the D128 LSE body plain scalar ones (the vector form would spill it),
    and bias off emits no such load."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    def llvm(spec):
        return lower_kernel_to_llvm(
            build_attention_dense(spec, arch="gfx950"),
            arch="gfx950",
            llvm_flavor="llvm22",
        )

    spec = _bias(_MODES[mode])
    ll = llvm(spec)
    aligns = _BIAS_X4_LOAD.findall(ll)
    if spec.ragged or (spec.emit_lse and spec.head_size == 128):
        assert aligns == []
    else:
        assert aligns and set(aligns) == {"4"}
        groups: dict[str, list[int]] = {}
        for m in _BIAS_X4_AT.finditer(ll):
            groups.setdefault(m.group(2), []).append(int(m.group(3)))
        # Every x4 load is a constant offset from a tile pointer ...
        assert sum(map(len, groups.values())) == len(aligns)
        assert set(groups) <= set(_BIAS_TILE_PTR.findall(ll))
        # ... and each tile pointer serves the whole tile: BN // 32 * 4 groups, 8 keys
        # apart.
        per_tile = spec.block_n // 32 * 4
        for offsets in groups.values():
            assert offsets == list(range(0, 8 * per_tile, 8))
    assert _BIAS_X4_LOAD.findall(llvm(replace(spec, use_additive_bias=False))) == []


# One masked bias load of the ragged body: the element index is clamped to 0 where the
# lane is out of range, and the loaded value is replaced by 0.0 under the same
# condition.
_MASKED_BIAS_LOAD = re.compile(
    r"%(?P<idx>[\w.]+) = select i1 %(?P<c>[\w.]+), i32 %[\w.]+, i32 0\n"
    r"\s*%(?P<gep>[\w.]+) = getelementptr inbounds float, ptr addrspace\(1\) "
    r"%additive_bias_ptr, i32 %(?P=idx)\n"
    r"\s*%(?P<ld>[\w.]+) = load float, ptr addrspace\(1\) %(?P=gep), align 4\n"
    r"\s*%[\w.]+ = select i1 %(?P=c), float %(?P=ld), float 0x0000000000000000\n"
)
# A scalar bias load's address: a float GEP straight off the bias kernarg (the vector
# form goes through the byte GEP of ``_BIAS_TILE_PTR``).
_BIAS_SCALAR_GEP = re.compile(
    r"getelementptr inbounds float, ptr addrspace\(1\) %additive_bias_ptr"
)

# The ragged modes whose bias loads are counted: the plain one, and one at a second
# head size and dtype with LSE.
_RAGGED_MODES = {
    "ragged": _MODES["ragged"],
    "ragged_d64_fp16_lse": {
        **_MODES["ragged"],
        "head_size": 64,
        "dtype": "fp16",
        "emit_lse": True,
    },
}


def _assert_every_bias_load_is_masked(spec):
    """Every scalar load off the bias pointer in ``spec``'s lowered (ragged) kernel is
    ``select(c, index, 0)``, a load, ``select(c, value, 0.0)`` with one condition ``c``
    per load, and ``c`` is ``row < seqlen_q and key < seqlen_kv``: a lane past the last
    query row or key of a partial tile reads element 0 (always in range) and adds
    nothing. The body has no vector bias load."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    assert spec.ragged
    ll = lower_kernel_to_llvm(
        build_attention_dense(spec, arch="gfx950"), arch="gfx950", llvm_flavor="llvm22"
    )
    loads = _BIAS_SCALAR_GEP.findall(ll)
    masked = list(_MASKED_BIAS_LOAD.finditer(ll))
    assert loads and len(masked) == len(loads)
    assert _BIAS_X4_LOAD.findall(ll) == []
    # A mask that kept only one bound, or loosened one, has the load shape above too.
    defs = dict(re.findall(r"%(\S+) = (.+)\n", ll))
    bounds = {f"icmp slt i32 %v, {spec.seqlen_q}", f"icmp slt i32 %v, {spec.seqlen_kv}"}
    for m in masked:
        cond = defs.get(m["c"], "<not an instruction>")
        both = re.fullmatch(r"and i1 %([\w.]+), %([\w.]+)", cond)
        assert both, f"%{m['c']} = {cond}"
        assert {re.sub(r"%[\w.]+", "%v", defs[x]) for x in both.groups()} == bounds


@pytest.mark.parametrize("mode", list(_RAGGED_MODES))
def test_the_ragged_body_masks_every_bias_load(mode):
    """A lane past the last query row or key of a partial tile must not read the bias
    out of range; see ``_assert_every_bias_load_is_masked``. The body has no unmasked
    or vector bias load."""
    _assert_every_bias_load_is_masked(_bias(_RAGGED_MODES[mode]))


def _ll_float(x):
    """``x`` as an fp32 constant in LLVM IR text (the double's hex)."""
    import struct

    f32 = struct.unpack("<f", struct.pack("<f", x))[0]
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", f32))[0]


@pytest.mark.parametrize("mode", ["default", "ragged", "lse", "lse_d64", "d64_fp16"])
def test_the_bias_floor_lets_minus_inf_and_nan_through(mode):
    """A finite bias is raised to the floor as ``max(vq, fma(v, 0, floor_q))`` with
    ``vq = v * log2e / 4``: the fma is NaN for -inf and NaN, and ``maxnum`` returns
    its other operand, so those two are not raised (a plain max against the floor
    constant, the earlier form, turned -inf and NaN into the floor). Every biased
    element has one guard, in the vector-load and the scalar-load bodies alike, and
    no max has the floor, or its quarter-scaled twin, as an operand."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm
    from kernels.gfx950.attention_dense import _BIAS_FLOOR, LOG2E

    spec = _bias(_MODES[mode])
    ll = lower_kernel_to_llvm(
        build_attention_dense(spec, arch="gfx950"), arch="gfx950", llvm_flavor="llvm22"
    )
    zero = _ll_float(0.0)
    floor_q = _ll_float(_BIAS_FLOOR * LOG2E / 4)
    guards = re.findall(
        rf"@llvm\.fmuladd\.f32\(float %\S+, float {zero}, float {floor_q}\)", ll
    )
    # One per element of every KV-tile body: 16 per 32 keys of the tile.
    assert guards and len(guards) % (16 * (spec.block_n // 32)) == 0
    floors = {floor_q, _ll_float(_BIAS_FLOOR)}
    for m in re.finditer(r"@llvm\.maxnum\.f32\(float (\S+), float (\S+)\)", ll):
        assert not floors & {m.group(1), m.group(2)}


def test_bias_keeps_the_runtime_shape_cohort():
    """The bias strides are kernargs, so an aligned bias kernel still serves every
    batch and length from one binary."""
    spec = _bias({})
    assert spec.runtime_shape
    other = replace(spec, batch=5, seqlen_q=1024, seqlen_kv=2048)
    assert attention_dense_cache_key(spec, arch="gfx950") == attention_dense_cache_key(
        other, arch="gfx950"
    )


@pytest.mark.parametrize("sliding_window", [0, 128])
@pytest.mark.parametrize("block_m", [256, 128])
def test_bias_head_counts_share_one_kernel(block_m, sliding_window):
    """The head counts are kernargs too, so one aligned bias binary serves every head
    configuration at one block order: the bias head index and the GQA mapping are
    computed at launch. A head count baked into the bias addressing would split the
    IR under one cache key, and the cache would serve one head configuration's
    kernel to all of them. The block order is pinned (the catalog's qb_minor)
    because auto picks it partly from the head counts."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    specs = [
        replace(
            _bias({"sliding_window": sliding_window}),
            num_query_heads=hq,
            num_kv_heads=hkv,
            block_m=block_m,
            nonpersist_decode="qb_minor",
        )
        for hq, hkv in ((128, 8), (40, 8), (28, 4), (32, 32), (64, 64))
    ]
    assert all(s.runtime_shape for s in specs)
    keys = {attention_dense_cache_key(s, arch="gfx950") for s in specs}
    names = {s.kernel_name() for s in specs}
    irs = {
        lower_kernel_to_llvm(
            build_attention_dense(s, arch="gfx950"), arch="gfx950", llvm_flavor="llvm22"
        )
        for s in specs
    }
    assert len(keys) == 1
    assert len(names) == 1 and not re.search(r"_(hq|kv)\d+", names.pop())
    assert len(irs) == 1


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_use_additive_bias_must_be_a_bool(value):
    message = bool_flag_refusal("use_additive_bias", value, what=type(_BASE).__name__)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        replace(_BASE, use_additive_bias=value)


def test_bias_is_refused_on_the_persistent_body():
    replace(_BASE, persistent=True, num_persistent=256)  # the persistent spec is valid
    with pytest.raises(
        ValueError, match=r"use_additive_bias is implemented on the grid body only"
    ):
        replace(_BASE, persistent=True, num_persistent=256, use_additive_bias=True)


def test_bias_is_refused_with_paged_kv():
    paged = dict(
        batch=1,
        paged=True,
        block_size=64,
        num_kv_blocks=8,
        seqlen_q=512,
        seqlen_kv=512,
        sliding_window=128,
    )
    replace(_BASE, **paged)  # the paged spec itself is valid
    with pytest.raises(
        ValueError, match=r"use_additive_bias is not supported with paged K/V"
    ):
        replace(_BASE, **paged, use_additive_bias=True)


def test_bias_is_refused_with_a_kv_segment_split():
    # The split's segment store returns before the bias epilogue's keyless-row
    # handling, so the two do not compose.
    replace(_BASE, kv_segments=2)  # the split spec itself is valid
    with pytest.raises(
        ValueError, match=r"use_additive_bias is not supported with kv_segments > 1"
    ):
        replace(_BASE, kv_segments=2, use_additive_bias=True)


def test_bias_is_refused_with_fp8_kv_as_not_yet_implemented():
    # The fp8 loader dequantizes K/V and the epilogue adds the bias. Each path is
    # computed against a reference alone; no test computes the pair, so the spec
    # refuses it until one does: a shortcut, not a kernel limit.
    replace(_BASE, kv_storage_dtype="fp8e4m3")  # the fp8 spec itself is valid
    with pytest.raises(
        ValueError,
        match=r"^NOT_YET_IMPLEMENTED: use_additive_bias is not supported with fp8 KV",
    ):
        replace(_BASE, kv_storage_dtype="fp8e4m3", use_additive_bias=True)


def test_the_bias_constants_keep_their_order():
    """This kernel's floor and live-row threshold are the shared ones, ordered against
    its own sentinel when the module is imported, and the lowered kernel uses the
    sentinel and the threshold. A drifted alias, a sentinel above the threshold or a
    kernel without those two constants in its IR fails here (see
    ``assert_kernel_bias_constants``)."""
    import kernels.gfx950.attention_dense as dense
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    assert_kernel_bias_constants(dense, "Gfx950")
    ll = lower_kernel_to_llvm(
        build_attention_dense(_bias({}), arch="gfx950"),
        arch="gfx950",
        llvm_flavor="llvm22",
    )
    assert _ll_float(dense._MASK_SENTINEL) in ll
    assert _ll_float(dense._BIAS_LIVE_ROW_MIN) in ll


@pytest.mark.parametrize(
    "constant, value",
    [
        ("sentinel", -(2.0**97)),
        ("sentinel", -(2.0**98)),
        ("BIAS_LIVE_ROW_MIN", -(2.0**97)),
        ("BIAS_LIVE_ROW_MIN", -(2.0**97) * LOG2E),
        ("BIAS_FLOOR", -(2.0**99)),
        ("BIAS_FLOOR", -(2.0**98) * 0.8),
    ],
    ids=[
        "sentinel_above_threshold",
        "sentinel_at_threshold",
        "threshold_above_floor_score",
        "threshold_at_floor_score",
        "floor_score_far_below_threshold",
        "floor_score_below_threshold_only_after_log2e",
    ],
)
def test_the_shared_bias_constants_check_refuses_any_constant_out_of_order(
    constant, value, monkeypatch
):
    """``check_bias_constants``, once for both dense kernels, raises (not asserts:
    ``python -O`` would strip it) when the sentinel is not below the live-row threshold
    or the threshold is not below the floor's score (``BIAS_FLOOR * log2e``); each case
    breaks one constant of the shipped, in-order set."""
    import kernels.common._attention_additive_bias as shared
    from kernels.gfx950.attention_dense import _MASK_SENTINEL

    assert shared.BIAS_FLOOR == -(2.0**97) and shared.BIAS_LIVE_ROW_MIN == -(2.0**98)
    # The shipped values are in order.
    shared.check_bias_constants(_MASK_SENTINEL, LOG2E)
    sentinel = _MASK_SENTINEL
    if constant == "sentinel":
        sentinel = value
    else:
        monkeypatch.setattr(shared, constant, value)
    with pytest.raises(ValueError, match="bias constants must satisfy"):
        shared.check_bias_constants(sentinel, LOG2E)


def test_a_bias_request_for_fp8_kv_is_refused_by_the_grid_candidate():
    from dispatch.attention import attention_tuning_spec
    from rocke.dispatch.core import PinRefused

    for kw in (dict(use_fp8=True, use_attn_bias=False), dict(use_attn_bias=True)):
        attention_tuning_spec(_request(**kw), "gfx950_dense_grid")  # each alone is fine
    with pytest.raises(PinRefused, match=r"not supported with fp8 KV"):
        attention_tuning_spec(_request(use_fp8=True), "gfx950_dense_grid")


def test_a_bias_request_for_paged_kv_is_refused_by_the_grid_candidate():
    """The candidate declares both features (paged K/V and the bias), the spec refuses
    the pair, and the dispatcher reports the pin as refused."""
    from dispatch.attention import attention_tuning_spec
    from rocke.dispatch.core import PinRefused

    paged = dict(batch=1, layout="paged", kv_block_size=16)
    # Each alone is fine: paged K/V without the bias, and the bias without paged K/V.
    attention_tuning_spec(_request(**paged, use_attn_bias=False), "gfx950_dense_grid")
    attention_tuning_spec(_request(), "gfx950_dense_grid")
    with pytest.raises(PinRefused, match=r"not supported with paged K/V"):
        attention_tuning_spec(_request(**paged), "gfx950_dense_grid")


@pytest.mark.parametrize(
    "spec_kw, request_kw, message",
    [
        (
            {"seqlen_q": 500},
            {"seqlen_q": 500},
            r"seqlen_q must be a multiple of block_m",
        ),
        (
            {"seqlen_kv": 700},
            {"seqlen_k": 700},
            r"seqlen_kv must be a multiple of block_n",
        ),
    ],
    ids=["q", "kv"],
)
def test_a_partial_tile_is_served_by_a_ragged_bias_spec_only(
    spec_kw, request_kw, message
):
    """The aligned body adds the bias with no mask, so it is only right on whole tiles:
    a spec that is not ragged yet leaves a partial tile is refused when it is built
    (the rule is the shared spec's, with or without the bias). The dispatcher sets
    ``ragged`` for such a request, and the ragged body it gets masks its bias loads."""
    from dispatch.attention import attention_tuning_spec

    with pytest.raises(ValueError, match=message):
        replace(_BASE, **spec_kw)
    with pytest.raises(ValueError, match=message):
        _bias(spec_kw)
    spec = attention_tuning_spec(
        _request(**request_kw), "gfx950_dense_grid"
    ).kernel_spec
    assert spec.use_additive_bias
    _assert_every_bias_load_is_masked(spec)


def test_the_kv_segment_knob_is_out_of_scope_with_a_bias():
    """The tuning axis and the kernel's admission share one rule (``kv_split_admits``),
    so a bias spec is not offered a split the spec would refuse."""
    from dispatch.attention.dense_rules import dense_axes_for

    plain = replace(_BASE, persistent=False)
    assert "kv_segments" in {a.name for a in dense_axes_for(plain, "gfx950")}
    biased = replace(plain, use_additive_bias=True)
    assert "kv_segments" not in {a.name for a in dense_axes_for(biased, "gfx950")}


# --------------------------------------------------------------------------- #
# Runner validation (raised before any compile or launch). Every check runs on
# host-only array stand-ins (HostArray), so none needs torch or a GPU.
# --------------------------------------------------------------------------- #

_B, _H, _SQ, _SKV = 2, 8, 512, 512


# The HIP device the stand-ins claim to live on, and another one.
_DEVICE, _OTHER_DEVICE = 0, 1


def _fake_bias(
    shape, strides, *, storage_elems, offset=0, device=_DEVICE, dtype="fp32"
):
    """A host-only stand-in: lets a case state strides no real allocation could back
    (past the i32 limit) without allocating. ``storage_elems`` is the allocation and
    ``offset`` how far into it the array starts."""
    return HostArray(
        shape,
        dtype,
        strides=strides,
        device=device,
        backed_elements=storage_elems - offset,
    )


def _packed(shape):
    """Contiguous element strides of ``shape``."""
    strides, step = [], 1
    for extent in reversed(shape):
        strides.insert(0, step)
        step *= extent
    return tuple(strides), step


def _fake_packed(shape, **kw):
    strides, elems = _packed(shape)
    return _fake_bias(shape, strides, storage_elems=elems, **kw)


def _fake_operands():
    """Stand-ins for q/k/v/out: the runner reads only ``q.device`` (and the packed
    extents under varlen) before the bias checks raise."""
    q = HostArray((1,), "bf16", device=_DEVICE)
    return dict(q=q, k=q, v=q, out=q, scale=0.125)


# id -> (bias or None, error, message regex)
_MALFORMED = {
    "missing": (
        None,
        ValueError,
        r"spec\.use_additive_bias=True requires additive_bias",
    ),
    "fp16": (
        _fake_packed((_B, _H, _SQ, _SKV), dtype="fp16"),
        ValueError,
        r"additive_bias must be float32, got fp16",
    ),
    "rank3": (_fake_packed((_H, _SQ, _SKV)), ValueError, r"must be rank-4"),
    "key-extent": (
        _fake_packed((_B, _H, _SQ, _SKV // 2)),
        ValueError,
        r"key dim must equal seqlen_kv=512, got 256",
    ),
    "head-extent": (
        _fake_packed((_B, 2, _SQ, _SKV)),
        ValueError,
        r"dim 1 \(query head\) must be 1 or 8, got 2",
    ),
    "batch-extent": (
        _fake_packed((3, _H, _SQ, _SKV)),
        ValueError,
        r"dim 0 \(batch\) must be 1 or 2, got 3",
    ),
    "query-extent": (
        _fake_packed((_B, _H, 7, _SKV)),
        ValueError,
        r"dim 2 \(query\) must be 1 or 512, got 7",
    ),
    # A [B, H, Skv, Sq] tensor transposed to [B, H, Sq, Skv].
    "key-stride": (
        _fake_bias(
            (_B, _H, _SQ, _SKV),
            (_H * _SQ * _SKV, _SQ * _SKV, 1, _SQ),
            storage_elems=_B * _H * _SQ * _SKV,
        ),
        ValueError,
        r"contiguous along Skv",
    ),
}


@pytest.mark.parametrize("case", list(_MALFORMED))
def test_runner_refuses_a_malformed_bias(case):
    bias, error, match = _MALFORMED[case]
    with pytest.raises(error, match=match):
        run_attention_dense_torch(
            spec=_bias({}), additive_bias=bias, **_fake_operands()
        )


def test_runner_refuses_a_bias_for_a_plain_spec():
    with pytest.raises(
        ValueError, match=r"additive_bias provided but spec\.use_additive_bias is False"
    ):
        run_attention_dense_torch(
            spec=_BASE,
            additive_bias=_fake_packed((_B, _H, _SQ, _SKV)),
            **_fake_operands(),
        )


# id -> (cu_seqlens_q, cu_seqlens_kv, message regex). Spec maxima Sq = Skv = 512,
# block_m 256, block_n 64; 1024 packed query and 1280 packed key tokens. The
# refusals are the shared offsets check's
# (``kernels.common._attention_dense_varlen.validate_varlen_offsets``).
_BAD_OFFSETS = {
    "kv-past-the-maximum": (
        [0, 512, 1024],
        [0, 256, 1280],
        r"cu_seqlens_kv lengths\[1\]=1024, expected at most seqlen_kv=512",
    ),
    "q-past-the-maximum": (
        [0, 256, 1024],
        [0, 640, 1280],
        r"cu_seqlens_q lengths\[1\]=768, expected at most seqlen_q=512",
    ),
    "q-not-tile-aligned": (
        [0, 500, 1024],
        [0, 640, 1280],
        r"cu_seqlens_q lengths\[0\]=500, expected a multiple of block_m=256",
    ),
    "q-wrong-entry-count": (
        [0, 512, 768, 1024],
        [0, 640, 1280],
        r"cu_seqlens_q\.shape=\(4,\), expected \(batch\+1,\)=\(3,\)",
    ),
    "kv-short-of-the-packed-tensor": (
        [0, 512, 1024],
        [0, 256, 512],
        r"cu_seqlens_kv\[2\]=512, expected the packed tensor's token count 1280",
    ),
}


@pytest.mark.parametrize("case", list(_BAD_OFFSETS))
def test_runner_refuses_varlen_offsets_the_bias_cannot_serve(case):
    """The varlen body loads the bias unmasked by in-sequence position, so the
    offsets are checked as for LSE (here with LSE off) before any compile."""
    cu_q, cu_kv, match = _BAD_OFFSETS[case]
    with pytest.raises(ValueError, match=match):
        _run_varlen_bias(_offsets(cu_q), _offsets(cu_kv))


def test_runner_refuses_an_empty_kv_sequence_that_has_queries():
    """The prologue always scores KV tile 0: for an empty sequence that is the next
    sequence's keys, or K/V past the packed tensor for the last one. The check is the
    shared one, so it is a NotImplementedError, not malformed input."""
    with pytest.raises(NotImplementedError, match=r"packed KV sequence 0 must be"):
        _run_varlen_bias(_offsets([0, 512, 1024]), _offsets([0, 0, 512]), kv_tokens=512)


def _offsets(values, device=_DEVICE):
    """A host-only int32 ``cu_seqlens`` array."""
    return HostArray((len(values),), "i32", values=values, device=device)


def _run_varlen_bias(cu_seqlens_q, cu_seqlens_kv, q_tokens=1024, kv_tokens=1280):
    """A varlen bias launch with LSE off, on host-only stand-ins."""
    q = HostArray((q_tokens, _H, 128), "bf16", device=_DEVICE)
    kv = HostArray((kv_tokens, 2, 128), "bf16", device=_DEVICE)
    run_attention_dense_torch(
        spec=_bias({"varlen": True}),
        q=q,
        k=kv,
        v=kv,
        out=q,
        scale=0.125,
        additive_bias=_fake_packed((_B, _H, _SQ, _SKV)),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
    )


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_kv"])
def test_runner_refuses_varlen_offsets_off_q_device(name):
    """The kernel dereferences the offsets, so they must be on q's device. With LSE
    on, the LSE buffer check already requires it; this is the LSE-off path. A
    stand-in on another device ordinal is enough (no GPU needed)."""
    host_offsets = {"cu_seqlens_q": [0, 512, 1024], "cu_seqlens_kv": [0, 640, 1280]}
    offsets = {key: _offsets(values) for key, values in host_offsets.items()}
    offsets[name] = _offsets(host_offsets[name], device=_OTHER_DEVICE)
    with pytest.raises(
        ValueError,
        match=rf"{name}\.device={_OTHER_DEVICE}, expected q's device {_DEVICE}$",
    ):
        _run_varlen_bias(offsets["cu_seqlens_q"], offsets["cu_seqlens_kv"])


def test_the_lse_overlap_check_sees_the_bias(monkeypatch):
    """The LSE buffer may not overlap any input the kernel reads, the bias included.
    The check itself needs GPU tensors (the numeric suite runs it for real); here
    the inputs it receives are captured."""
    import kernels.common._lse_store as lse_store

    seen = {}

    def capture(lse, q, expected, inputs):
        seen.update(inputs)
        raise RuntimeError("captured")

    monkeypatch.setattr(lse_store, "_check_lse_buffer", capture)
    bias = _fake_packed((_B, _H, _SQ, _SKV))
    operands = _fake_operands()
    operands["q"] = HostArray((_B, _SQ, _H, 128), "bf16", device=_DEVICE)
    with pytest.raises(RuntimeError, match="captured"):
        run_attention_dense_torch(
            spec=_bias({"emit_lse": True}),
            additive_bias=bias,
            lse=object(),
            **operands,
        )
    assert seen["additive_bias"] is bias


_DIMS = dict(batch=_B, num_query_heads=_H, seqlen_q=_SQ, seqlen_kv=_SKV, device=None)
_PACKED = (_H * _SQ * _SKV, _SQ * _SKV, _SKV, 1)
_PACKED_ELEMS = _B * _H * _SQ * _SKV


def test_strides_broadcast_and_pass_through():
    full = _fake_bias((_B, _H, _SQ, _SKV), _PACKED, storage_elems=_PACKED_ELEMS)
    assert additive_bias_strides(full, **_DIMS) == _PACKED[:3]
    # Broadcast axes give 0 whatever stride the tensor writes there.
    row = _fake_bias((1, 1, 1, _SKV), (99, 99, 99, 1), storage_elems=_SKV)
    assert additive_bias_strides(row, **_DIMS) == (0, 0, 0)


def test_a_single_key_bias_needs_no_unit_key_stride():
    fake = _fake_bias(
        (_B, _H, _SQ, 1), (_H * _SQ * 7, _SQ * 7, 7, 7), storage_elems=_B * _H * _SQ * 7
    )
    dims = {**_DIMS, "seqlen_kv": 1}
    assert additive_bias_strides(fake, **dims) == (_H * _SQ * 7, _SQ * 7, 7)


def test_strides_refuse_a_bias_on_another_device():
    fake = _fake_bias((1, 1, 1, _SKV), (0, 0, 0, 1), storage_elems=_SKV)
    with pytest.raises(ValueError, match="same device as q"):
        additive_bias_strides(fake, **{**_DIMS, "device": _OTHER_DEVICE})


def test_strides_past_the_i32_limit_are_not_implemented():
    fake = _fake_bias((_B, _H, _SQ, _SKV), (2**30, 2**28, _SKV, 1), storage_elems=2**40)
    with pytest.raises(NotImplementedError, match=r"exceeds the kernels' i32"):
        additive_bias_strides(fake, **_DIMS)


@pytest.mark.parametrize(
    "reach, ok", [(2**31 - 1, True), (2**31, False)], ids=["at-limit", "past-limit"]
)
def test_the_i32_limit_is_on_the_largest_element_index(reach, ok):
    """The bound is on the largest index the kernel reads (here seqlen_kv - 1)."""
    dims = dict(
        batch=1, num_query_heads=1, seqlen_q=1, seqlen_kv=reach + 1, device=None
    )
    fake = _fake_bias((1, 1, 1, reach + 1), (0, 0, 0, 1), storage_elems=reach + 1)
    if ok:
        assert additive_bias_strides(fake, **dims) == (0, 0, 0)
    else:
        with pytest.raises(NotImplementedError, match=r"max element index 2147483648"):
            additive_bias_strides(fake, **dims)


def test_strides_beyond_the_storage_are_refused():
    fake = _fake_bias((_B, _H, _SQ, _SKV), _PACKED, storage_elems=1024)
    with pytest.raises(ValueError, match="only backs"):
        additive_bias_strides(fake, **_DIMS)


def test_the_storage_offset_counts_against_the_backing():
    exact = _fake_bias((_B, _H, _SQ, _SKV), _PACKED, storage_elems=_PACKED_ELEMS)
    assert additive_bias_strides(exact, **_DIMS) == _PACKED[:3]
    shifted = _fake_bias(
        (_B, _H, _SQ, _SKV), _PACKED, storage_elems=_PACKED_ELEMS, offset=1
    )
    with pytest.raises(ValueError, match="only backs"):
        additive_bias_strides(shifted, **_DIMS)


_LAYOUT_DIMS = {k: v for k, v in _DIMS.items() if k != "device"}


@pytest.mark.parametrize(
    "shape, strides, want",
    [
        ((_B, _H, _SQ, _SKV), _PACKED, (_PACKED[:3], _PACKED_ELEMS - 1)),
        # Broadcast axes give 0 whatever stride is written there, and add nothing.
        ((1, 1, 1, _SKV), (99, 99, 99, 1), ((0, 0, 0), _SKV - 1)),
        (
            (_B, 1, _SQ, _SKV),
            (_SQ * _SKV, 99, _SKV, 1),
            ((_SQ * _SKV, 0, _SKV), _B * _SQ * _SKV - 1),
        ),
        # A full axis at stride 0 (an expanded bias) is a broadcast too.
        ((_B, _H, _SQ, _SKV), (0, 0, _SKV, 1), ((0, 0, _SKV), _SQ * _SKV - 1)),
    ],
    ids=["packed", "key-row", "batch-only", "expanded"],
)
def test_layout_is_the_strides_and_the_largest_index_from_shape_alone(
    shape, strides, want
):
    assert additive_bias_layout(shape, strides, **_LAYOUT_DIMS) == want


@pytest.mark.parametrize(
    "case", [c for c in _MALFORMED if c not in ("missing", "fp16")]
)
def test_layout_refuses_what_the_runner_refuses(case):
    bias, error, match = _MALFORMED[case]
    info = array_info(bias)
    with pytest.raises(error, match=match):
        additive_bias_layout(info.shape, info.strides, **_LAYOUT_DIMS)


def test_layout_leaves_the_index_bound_to_its_caller():
    strides = (2**31, 2**28, _SKV, 1)
    _, max_idx = additive_bias_layout((_B, _H, _SQ, _SKV), strides, **_LAYOUT_DIMS)
    assert max_idx >= 2**31


def test_the_index_check_needs_no_tensor():
    check_additive_bias_index(2**31 - 1)
    with pytest.raises(
        NotImplementedError,
        match=r"max element index 2147483648 exceeds the kernels' i32 bias addressing",
    ):
        check_additive_bias_index(2**31)


# --------------------------------------------------------------------------- #
# Dispatcher wiring
# --------------------------------------------------------------------------- #


def _request(**kw):
    from dispatch.attention import AttentionRequest

    fields = dict(
        batch=2,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=512,
        seqlen_k=512,
        hdim_q=128,
        hdim_v=128,
        arch="gfx950",
        mask_type=1,
        dtype="bf16",
        use_attn_bias=True,
    )
    fields.update(kw)
    return AttentionRequest(**fields)


def test_the_grid_candidate_builds_a_bias_spec():
    from dispatch.attention import attention_tuning_spec

    spec = attention_tuning_spec(_request(), "gfx950_dense_grid").kernel_spec
    assert spec.use_additive_bias and not spec.persistent
    plain = attention_tuning_spec(_request(use_attn_bias=False), "gfx950_dense_grid")
    assert not plain.kernel_spec.use_additive_bias


@pytest.mark.parametrize("spec_id", ["gfx950_dense_grid", "gfx950_dense_qbminor"])
def test_a_short_bottom_right_bias_chunk_keeps_one_kv_segment(spec_id):
    # A short query chunk over a long KV prefix splits the KV range when bias is
    # off; with bias on the factory keeps the unsplit grid the bias path supports.
    from dispatch.attention import attention_tuning_spec

    chunk = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=512,
        seqlen_k=8192,
        mask_type=2,
        kv_block_size=64,
        num_cus=256,
    )
    plain = attention_tuning_spec(_request(**chunk, use_attn_bias=False), spec_id)
    assert plain.kernel_spec.kv_segments > 1
    spec = attention_tuning_spec(_request(**chunk), spec_id).kernel_spec
    assert spec.use_additive_bias and spec.kv_segments == 1


def test_a_bias_request_sweeps_bias_specs_only():
    from dispatch.attention import attention_candidates
    from rocke.dispatch.tuning import walk

    (grid,) = [c for c in attention_candidates() if c.spec_id == "gfx950_dense_grid"]
    for use_bias in (True, False):
        req = _request(
            algorithm=grid.algorithm, spec_id=grid.spec_id, use_attn_bias=use_bias
        )
        with walk.sweep_level("production"):
            specs = [s.kernel_spec for s in grid.sweep_space(req)]
        assert specs and all(s.use_additive_bias is use_bias for s in specs), use_bias


def test_only_the_grid_dense_candidates_declare_bias():
    from dispatch.attention import attention_candidates

    refused = {
        c.spec_id: c.admits(_request())
        for c in attention_candidates()
        if c.spec_id.startswith("gfx950_dense")
        and c.spec_id not in ("gfx950_dense_grid", "gfx950_dense_qbminor")
    }
    assert set(refused) == {"gfx950_dense_persist", "gfx950_dense_persist_widedma"}
    for spec_id, (ok, why) in refused.items():
        assert not ok and "cannot serve features ['attn_bias']" in why, spec_id


def test_a_q_dtype_bias_is_refused():
    from dispatch.attention import attention_tuning_spec
    from rocke.dispatch.core import PinRefused

    with pytest.raises(
        PinRefused, match=r"failed - attn_bias_dtype='q', expected 'f32'"
    ):
        attention_tuning_spec(_request(attn_bias_dtype="q"), "gfx950_dense_grid")


@pytest.mark.parametrize("value", ["false", None, 1, 0])
def test_a_non_bool_use_attn_bias_is_refused(value):
    # bool("false") is True: coercing would enable the bias the caller turned off.
    # The request refuses it on construction, before any cache: 1 == True and
    # hashes alike, so a request selected earlier with True would otherwise
    # serve a request with 1 from the candidate's spec cache.
    from dispatch.attention import attention_tuning_spec

    attention_tuning_spec(_request(use_attn_bias=bool(value)), "gfx950_dense_grid")
    message = bool_flag_refusal("use_attn_bias", value, what="AttentionRequest")
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _request(use_attn_bias=value)


def test_the_binding_hands_attn_bias_to_the_runner(monkeypatch):
    import kernels.gfx950.attention_dense as dense
    from dispatch.attention import attention_tuning_spec
    from dispatch.attention.bindings import bind_dense_attention_torch

    calls = []
    monkeypatch.setattr(
        dense, "run_attention_dense_torch", lambda **kw: calls.append(kw)
    )
    req = _request()
    ts = attention_tuning_spec(req, "gfx950_dense_grid")
    bias, override = object(), object()
    tensors = {"q": "q", "k": "k", "v": "v", "out": "o", "attn_bias": bias}
    binding = bind_dense_attention_torch(req, ts, tensors)
    binding.launch()
    binding.launch(additive_bias=override)
    no_bias = {k: v for k, v in tensors.items() if k != "attn_bias"}
    bind_dense_attention_torch(req, ts, no_bias).launch()
    assert calls[0]["additive_bias"] is bias and calls[0]["spec"].use_additive_bias
    assert calls[1]["additive_bias"] is override
    assert "additive_bias" not in calls[2]
