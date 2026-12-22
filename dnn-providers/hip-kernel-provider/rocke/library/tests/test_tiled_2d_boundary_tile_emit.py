# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only emit and identity tests for the tiled 2D ``use_boundary_tile_mask`` knob.

With the knob on, the softmax of a KV tile tests the tile once against
workgroup-uniform bounds: interior tiles keep their scaled scores and only boundary
tiles select each score against its element mask, inside one ``scf.if_else``. With
it off nothing changes. The knob is part of the kernel name and of the dispatcher
identity, so a knob-on and a knob-off comparison cannot alias one compiled kernel.
Arch is pinned, so no GPU or comgr is needed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import re
import types

import kernels.common.attention_unified as au
import numpy as np
import pytest
from builders.common import attention_spec_builder as asb
from dispatch.attention import (
    AttentionRequest,
    dispatch_attention,
    tuning_spec_with_knobs,
)
from rocke.core.ir_print import print_ir

_MODULES = {
    "gfx950": "kernels.gfx950.attention_tiled_2d",
    "gfx942": "kernels.gfx942.attention_tiled_2d",
}
_SPLIT_FIELD = {
    "gfx950": "use_mask_phase_split",
    "gfx942": "use_causal_mask_phase_split",
}


@pytest.fixture(params=["gfx950", "gfx942"])
def arch(request, monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", request.param)
    return request.param


def _mod(arch):
    return importlib.import_module(_MODULES[arch])


def _problem(**kw):
    fields = dict(
        total_q=4096,
        num_seqs=1,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
        dtype="bf16",
        num_cus=304,
        num_kv_blocks=4096 // 16 + 8,
    )
    fields.update(kw)
    return au.UnifiedAttentionProblem(**fields)


def _spec(arch, problem, overrides=None, *, knob=False):
    """The factory spec with only the knob (and the phase split, which the knob
    replaces) chosen here, so the tests pick the arm."""
    forced = {"use_boundary_tile_mask": knob, **(overrides or {})}
    if knob:
        forced.setdefault(_SPLIT_FIELD[arch], False)
    return au._tiled_spec_from_problem(problem, arch, overrides=forced)


def _build(arch, spec):
    return _mod(arch).build_unified_attention_2d_tiled(spec, arch=arch)


# ---------------------------------------------------------------------------
# What the branch emits, per score layout
# ---------------------------------------------------------------------------


def _braced(text, open_at):
    """The text between the ``{`` at ``open_at`` and its matching ``}``."""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_at + 1 : i]
    raise AssertionError("unbalanced region")


def _regions(ir, *, nth=0):
    """The (then, else) region text of the ``nth`` ``scf.if_else`` of ``ir``."""
    at = -1
    for _ in range(nth + 1):
        at = ir.index("scf.if_else", at + 1)
    then_at = ir.index("region 'then' {", at) + len("region 'then' ")
    then_body = _braced(ir, then_at)
    else_at = ir.index("region 'else' {", then_at + len(then_body)) + len(
        "region 'else' "
    )
    return then_body, _braced(ir, else_at)


def _neg_inf_selects(text, ir):
    """Count of ``arith.select`` ops in ``text`` whose false operand is a -inf f32."""
    names = re.findall(r'(%\w+) = arith\.constant \{ity = "f32", value = -inf\}', ir)
    assert names
    alt = "|".join(re.escape(n) for n in names)
    return len(re.findall(rf"arith\.select %\w+, %\w+, ({alt}) :", text))


def _n_mask(spec):
    """Per-tile score count: what the element mask selects over."""
    tile = spec.tile_size_eff
    if spec.use_mfma_32x32 or getattr(spec, "use_mfma_32x32x8", False):
        return 16 * (tile // 32)
    return (spec.block_m_per_warp // 4) * (tile // 16)


_NARROW_16 = dict(
    block_m_per_warp=16,
    use_mfma_32x32=False,
    use_transposed_qk_32x32=False,
    use_transposed_scalar_state=False,
    use_transposed_mask_once=False,
    use_transposed_half_local_pv=False,
    use_mfma32_skip_legacy_qreg=False,
    use_transposed_mask_limit=False,
    use_softmax_mfma_interleave=False,
)
_NARROW_PROBLEM = dict(num_query_heads=8, num_kv_heads=8, head_size=64)
_FLASH_D64 = dict(head_size=64, block_size=32, num_query_heads=64)
_NARROW_FP16 = dict(
    dtype="fp16",
    total_q=512,
    max_seqlen_q=512,
    max_seqlen_k=512,
    block_size=64,
    num_kv_blocks=512 // 64 + 8,
)
_NARROW_NW4_WINDOW = dict(
    head_size=64,
    num_query_heads=64,
    total_q=2048,
    max_seqlen_q=2048,
    max_seqlen_k=2048,
    num_kv_blocks=2048 // 16 + 8,
    sliding_window=128,
    use_sinks=True,
)

# (arch, id, problem fields, spec overrides, sliding window baked)
_LAYOUT_CASES = [
    # Transposed 32x32 with the mask-limit threshold (causal, no window).
    ("gfx950", "t32-mask-limit-d64", _FLASH_D64, {}, False),
    ("gfx942", "t32-mask-limit-d128", {}, {}, False),
    ("gfx942", "t32-mask-limit-d64", _FLASH_D64, {}, False),
    # Transposed 32x32 with the plain per-element mask (window, softcap, band).
    ("gfx950", "t32-plain-d128-window", dict(sliding_window=1024), {}, True),
    ("gfx950", "t32-plain-d128-softcap", dict(softcap=30.0), {}, False),
    ("gfx950", "t32-plain-d128-top-left", dict(causal_top_left=True), {}, False),
    ("gfx950", "t32-plain-d128-band", dict(right_bound=5), {}, False),
    ("gfx950", "t32-plain-d128-unbounded", dict(right_bound=-1), {}, False),
    (
        "gfx950",
        "t32-plain-d128-window-band",
        dict(sliding_window=1024, right_bound=5),
        {},
        True,
    ),
    # 16x16 narrow layout.
    (
        "gfx950",
        "n16-d256-fp16",
        dict(head_size=256, block_size=64, dtype="fp16"),
        {},
        False,
    ),
    (
        "gfx950",
        "n16-d256-fp16-window",
        dict(head_size=256, block_size=64, dtype="fp16", sliding_window=512),
        {},
        True,
    ),
    ("gfx950", "n16-d64", _NARROW_PROBLEM, _NARROW_16, False),
    (
        "gfx950",
        "n16-d64-softcap",
        dict(softcap=30.0, **_NARROW_PROBLEM),
        _NARROW_16,
        False,
    ),
    ("gfx942", "n16-d128-fp16", _NARROW_FP16, {}, False),
    ("gfx942", "n16-d128-fp16-softcap", dict(softcap=30.0, **_NARROW_FP16), {}, False),
    ("gfx942", "n16-d64-window", _NARROW_NW4_WINDOW, {}, True),
]


def _layout_params():
    return [
        pytest.param(a, p, o, w, id=f"{a}-{name}") for a, name, p, o, w in _LAYOUT_CASES
    ]


@pytest.mark.parametrize(
    "case_arch, problem_fields, overrides, windowed", _layout_params()
)
def test_knob_branches_the_mask_of_each_layout(
    case_arch, problem_fields, overrides, windowed, monkeypatch
):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", case_arch)
    problem = _problem(**problem_fields)
    off = _spec(case_arch, problem, overrides)
    on = _spec(case_arch, problem, overrides, knob=True)
    assert (off.use_boundary_tile_mask, on.use_boundary_tile_mask) == (False, True)
    ir_off = print_ir(_build(case_arch, off))
    ir_on = print_ir(_build(case_arch, on))
    n_mask = _n_mask(on)

    # One more branch; its else region holds every element mask, its then region none.
    assert ir_on.count("scf.if_else") == ir_off.count("scf.if_else") + 1
    then_body, else_body = _regions(ir_on, nth=ir_off.count("scf.if_else"))
    assert _neg_inf_selects(then_body, ir_on) == 0
    assert _neg_inf_selects(else_body, ir_on) == n_mask
    # The mask moved, it was not duplicated or dropped: the kernel holds as many
    # -inf selects as without the knob (a sink adds a few of its own).
    assert _neg_inf_selects(ir_on, ir_on) == _neg_inf_selects(ir_off, ir_off)
    # Each score keeps a compare feeding its select on the boundary path.
    assert else_body.count("arith.cmp") >= n_mask
    # The tile range is wave-uniform: one readfirstlane for the upper bound, one more
    # for the lower bound of a window.
    lanes = lambda ir: ir.count("tile.readfirstlane")  # noqa: E731
    assert lanes(ir_on) == lanes(ir_off) + (2 if windowed else 1)


_DEF_LINE = re.compile(r"^\s*(%\w+(?:, %\w+)*) = ([\w.]+)\s*(.*)$")


class _Dataflow:
    """Structural hashes of the values of a printed kernel: two values hash equal
    exactly when they are the same expression over the same leaves (kernel
    arguments, loop variables and carries), whatever their SSA names."""

    def __init__(self, ir):
        self.defs = {}
        for line in ir.splitlines():
            m = _DEF_LINE.match(line)
            if not m:
                continue
            names = m.group(1).split(", ")
            op, rest = m.group(2), m.group(3)
            parts = re.match(r"([^{:]*)(\{[^}]*\})?", rest)
            head, attrs = parts.group(1), parts.group(2)
            for pos, name in enumerate(names):
                self.defs[name] = (
                    op,
                    pos,
                    attrs or "",
                    re.findall(r"%\w+", head),
                )
        self.memo = {}

    def hash(self, name):
        if name in self.memo:
            return self.memo[name]
        if name not in self.defs:
            return name  # a leaf: argument, loop variable or carry
        op, pos, attrs, operands = self.defs[name]
        text = f"{op}/{pos}{attrs}(" + ",".join(self.hash(o) for o in operands) + ")"
        self.memo[name] = hashlib.sha256(text.encode()).hexdigest()
        return self.memo[name]


def _yielded(body):
    (line,) = [ln for ln in body.splitlines() if "scf.yield" in ln]
    return re.findall(r"%\w+", line.split("{")[0])


def _mask_selects(ir):
    """(mask, score) names of every ``select(mask, score, -inf)``, in program order."""
    names = re.findall(r'(%\w+) = arith\.constant \{ity = "f32", value = -inf\}', ir)
    alt = "|".join(re.escape(n) for n in names)
    return re.findall(rf"arith\.select (%\w+), (%\w+), (?:{alt}) :", ir)


@pytest.mark.parametrize(
    "case_arch, problem_fields, overrides, windowed",
    # A sink adds -inf selects of its own, outside the mask.
    [p for p in _layout_params() if not p.values[1].get("use_sinks")],
)
def test_boundary_path_is_the_old_mask_element_by_element(
    case_arch, problem_fields, overrides, windowed, monkeypatch
):
    """Score ``i`` of the knob-on kernel is selected by the same mask expression, over
    the same scaled score, as score ``i`` of the knob-off kernel: a mask paired with
    the wrong score (an order slip of the two loops) passes the counts above."""
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", case_arch)
    problem = _problem(**problem_fields)
    ir_off = print_ir(_build(case_arch, _spec(case_arch, problem, overrides)))
    ir_on = print_ir(_build(case_arch, _spec(case_arch, problem, overrides, knob=True)))
    off, on = _Dataflow(ir_off), _Dataflow(ir_on)
    off_pairs = _mask_selects(ir_off)
    then_body, else_body = _regions(ir_on, nth=ir_off.count("scf.if_else"))
    scores = _yielded(then_body)
    selected = _yielded(else_body)
    assert len(off_pairs) == len(scores) == len(selected)
    on_selects = {
        m.group(1): (m.group(2), m.group(3))
        for m in re.finditer(
            r"(%\w+) = arith\.select (%\w+), (%\w+), %\w+ :", else_body
        )
    }
    for i, ((off_mask, off_score), score, sel) in enumerate(
        zip(off_pairs, scores, selected, strict=True)
    ):
        on_mask, on_score = on_selects[sel]
        assert on_score == score, i
        assert on.hash(on_mask) == off.hash(off_mask), f"mask of score {i}"
        assert on.hash(score) == off.hash(off_score), f"scaled score {i}"


def test_knob_is_a_keyword_only_default_off_bool(arch):
    cls = _mod(arch).UnifiedAttention2DTiledSpec
    field = {f.name: f for f in dataclasses.fields(cls)}["use_boundary_tile_mask"]
    assert field.default is False and field.kw_only
    spec = _spec(arch, _problem())
    assert spec.use_boundary_tile_mask is False
    with pytest.raises(ValueError):
        dataclasses.replace(spec, use_boundary_tile_mask="false")


def test_kernel_name_tags_only_the_knob_on_spec(arch):
    off = _spec(arch, _problem())
    on = dataclasses.replace(off, use_boundary_tile_mask=True)
    assert "btm" not in off.kernel_name().split("_")
    assert on.kernel_name().split("_").count("btm") == 1
    assert on.kernel_name().replace("_btm", "") == off.kernel_name()
    # The LSE suffix stays last.
    lse = dataclasses.replace(on, emit_lse=True)
    assert lse.kernel_name().endswith("_btm_lse")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

_WIDE_NON_TRANSPOSED = {
    "gfx950": dict(
        use_transposed_qk_32x32=False,
        use_transposed_scalar_state=False,
        use_transposed_mask_once=False,
        use_transposed_half_local_pv=False,
        use_mfma32_skip_legacy_qreg=False,
        use_transposed_mask_limit=False,
        use_softmax_mfma_interleave=False,
    ),
    "gfx942": dict(
        use_transposed_qk_32x32=False,
        use_transposed_scalar_state=False,
        use_transposed_invariant_hoist=False,
        use_transposed_mask_once=False,
        use_transposed_mask_limit=False,
        use_conflict_free_v_store=False,
        use_k_single_buffer=False,
        use_k_sliced_ring=False,
    ),
}


def _refusal(arch, problem, overrides):
    with pytest.raises(ValueError) as err:
        _spec(arch, problem, overrides, knob=True)
    return str(err.value)


def test_rule_refuses_the_non_transposed_32x32_layout(arch):
    text = _refusal(arch, _problem(), _WIDE_NON_TRANSPOSED[arch])
    assert text == (
        "use_boundary_tile_mask requires the transposed 32x32 or the 16x16 score "
        "layout - use_transposed_qk_32x32=False, expected True"
    )


@pytest.mark.parametrize(
    "feature, field, problem_fields",
    [
        ("ALiBi", "use_alibi", dict(use_alibi=True)),
        ("QQ bias", "use_qq_bias", dict(use_qq_bias=True)),
    ],
)
def test_rule_refuses_the_terms_the_branch_does_not_model(
    arch, feature, field, problem_fields
):
    # The factory resolves these problems to the 16x16 body; forcing the knob on is
    # what the rule refuses.
    text = _refusal(arch, _problem(dtype="fp16", **problem_fields), {})
    assert text == (
        f"use_boundary_tile_mask does not support {feature} - {field}=True, "
        "expected False"
    )


def test_rule_refuses_the_mask_phase_split(arch):
    problem = _problem(**_FLASH_D64)
    forced = {_SPLIT_FIELD[arch]: True}
    with pytest.raises(ValueError) as err:
        au._tiled_spec_from_problem(
            problem, arch, overrides={"use_boundary_tile_mask": True, **forced}
        )
    feature = (
        "the mask phase split" if arch == "gfx950" else "the causal mask phase split"
    )
    assert str(err.value) == (
        f"use_boundary_tile_mask does not support {feature} - "
        f"{_SPLIT_FIELD[arch]}=True, expected False"
    )


def test_gfx950_rule_refuses_additive_bias_and_grouped_kv2(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx950")
    text = _refusal("gfx950", _problem(use_additive_bias=True), {})
    assert text == (
        "use_boundary_tile_mask does not support additive bias - "
        "use_additive_bias=True, expected False"
    )
    text = _refusal(
        "gfx950",
        _problem(),
        dict(
            _NARROW_16,
            use_mfma_32x32=True,
            use_transposed_qk_32x32=True,
            block_m_per_warp=32,
            use_grouped_kv2_softmax=True,
        ),
    )
    assert text == (
        "use_boundary_tile_mask does not support grouped-KV2 softmax - "
        "use_grouped_kv2_softmax=True, expected False"
    )


def test_gfx950_fastkv_register_p_refuses_the_knob(monkeypatch):
    from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
        build_unified_attention_2d_fastkv_register_p,
        make_fastkv_register_p_spec,
        supports_fastkv_register_p_2d_spec,
    )

    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx950")
    # The factory turns use_exp2_fast on for this body, which the wrapper refuses first.
    spec = make_fastkv_register_p_spec(
        _spec("gfx950", _problem(**_FLASH_D64), {"use_exp2_fast": False})
    )
    on = dataclasses.replace(spec, use_boundary_tile_mask=True)
    with pytest.raises(ValueError, match="does not support use_boundary_tile_mask"):
        build_unified_attention_2d_fastkv_register_p(on, arch="gfx950")
    ok, why = supports_fastkv_register_p_2d_spec(on)
    assert not ok and "does not support use_boundary_tile_mask" in why
    assert supports_fastkv_register_p_2d_spec(spec) == (True, "supported")


def test_gfx942_4warp_builders_and_predicate_refuse_the_knob(monkeypatch):
    mod = _mod("gfx942")
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx942")
    window = dict(
        total_q=8192,
        max_seqlen_q=8192,
        max_seqlen_k=8192,
        num_kv_blocks=8192 // 16 + 8,
        sliding_window=4096,
    )
    for problem in (
        _problem(**window),  # the general body
        _problem(head_size=256, num_query_heads=16, num_kv_heads=2),  # the lean body
    ):
        assert au._gfx942_4warp_fast(problem, "gfx942")
        off = _spec("gfx942", problem)
        on = dataclasses.replace(off, use_boundary_tile_mask=True)
        assert mod.supports_gfx942_4warp_gqa_spec(off)[0]
        ok, why = mod.supports_gfx942_4warp_gqa_spec(on)
        assert not ok and "do not support use_boundary_tile_mask" in why
        with pytest.raises(
            NotImplementedError, match="do not support use_boundary_tile_mask"
        ):
            mod.build_gfx942_4warp_gqa(on)


def test_pack_time_predicate_ignores_the_knob(arch):
    """The native pack-time support predicate must not read the knob: a spec that
    packs with the knob off packs with it on."""
    mod = _mod(arch)
    for problem, overrides in (
        (_problem(**_FLASH_D64), {}),
        (_problem(**_NARROW_FP16), {}),
    ):
        off = _spec(arch, problem, overrides)
        on = dataclasses.replace(off, use_boundary_tile_mask=True)
        assert mod.supports_tiled_2d_spec(on) == mod.supports_tiled_2d_spec(off)


# ---------------------------------------------------------------------------
# Dispatcher identity
# ---------------------------------------------------------------------------


def test_knob_splits_the_tiled_cache_key_and_the_kernel_name(arch, monkeypatch):
    """The resolved decision is part of the tiled cache key, so the two arms of an
    A/B never share a compiled kernel (a cache alias makes the comparison vacuous)."""
    problem = _problem(**_FLASH_D64)
    # The knob-off arm is the selector's decision forced off: this body is one the
    # gfx942 default turns the knob on for.
    monkeypatch.setattr(au, "_enable_2d_boundary_tile_mask", lambda *_: False)
    monkeypatch.setattr(asb, "_enable_2d_boundary_tile_mask", lambda *_: False)
    key_off = au._tiled_cache_key(problem, arch)
    spec_off = au._tiled_spec_from_problem(problem, arch)
    assert spec_off.use_boundary_tile_mask is False
    monkeypatch.setattr(au, "_enable_2d_boundary_tile_mask", lambda *_: True)
    monkeypatch.setattr(asb, "_enable_2d_boundary_tile_mask", lambda *_: True)
    # The factory spec turns the knob on only with the split off; the split is a
    # tuning-only choice here (gfx950 turns it on for D256 bf16 only).
    spec_on = au._tiled_spec_from_problem(problem, arch)
    assert spec_on.use_boundary_tile_mask is True
    assert au._tiled_cache_key(problem, arch) != key_off
    assert spec_on.kernel_name() != spec_off.kernel_name()
    assert dataclasses.replace(spec_on, use_boundary_tile_mask=False) == spec_off


_REQ = {
    arch_name: AttentionRequest(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=256,
        seqlen_k=256,
        hdim_q=128,
        hdim_v=128,
        arch=arch_name,
        mask_type=2,  # BOTTOM_RIGHT_CAUSAL
        dtype="bf16",
    )
    for arch_name in ("gfx950", "gfx942")
}
# A narrow-body and a transposed-body tuning variant of each arch's tiled 2D kernel,
# with the config_key and spec_hash develop computed for them before the knob
# existed: a knob left off must keep both, or every stored pin stops resolving.
_STORED = {
    "gfx950": {
        "gfx950_u2d_narrow_nw1_mw16_t1xb_llvm": (
            "71b379b26143236e",
            "c97e33ec12b3b1a4",
        ),
        "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm": (
            "3473a28ed1ffbef6",
            "947b400a21efa211",
        ),
    },
    "gfx942": {
        "gfx942_u2d_narrow_nw1_mw16_t1xb_llvm": (
            "23742b663ef81a19",
            "738d09721910c8ad",
        ),
        "gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm": (
            "7de27360a59d8c9e",
            "c48eb463d5303d03",
        ),
    },
}
_STORED_PARAMS = [
    pytest.param(a, spec_id, id=spec_id)
    for a, ids in _STORED.items()
    for spec_id in ids
]


def _resolved(arch, spec_id, knobs):
    return dispatch_attention(
        dataclasses.replace(
            _REQ[arch], algorithm="unified_tuning", spec_id=spec_id, tuning_knobs=knobs
        )
    )


@pytest.mark.parametrize("arch_name, spec_id", _STORED_PARAMS)
def test_knob_splits_kernel_name_cache_key_and_spec_hash(arch_name, spec_id):
    off = _resolved(arch_name, spec_id, {})
    on = _resolved(arch_name, spec_id, {"use_boundary_tile_mask": True})
    assert off.spec.kernel_spec.use_boundary_tile_mask is False
    assert on.spec.kernel_spec.use_boundary_tile_mask is True
    assert on.spec.kernel_name() == off.spec.kernel_name() + "_btm"
    assert on.spec.cache_key() != off.spec.cache_key()
    assert on.spec.identity() != off.spec.identity()
    assert on.spec.config_key != off.spec.config_key
    assert on.spec.tuning_id != off.spec.tuning_id
    assert on.kernel_id.spec_hash != off.kernel_id.spec_hash
    # The A/B arms differ in this one field alone.
    assert dataclasses.replace(on.spec.kernel_spec, use_boundary_tile_mask=False) == (
        off.spec.kernel_spec
    )


@pytest.mark.parametrize("arch_name, spec_id", _STORED_PARAMS)
def test_knob_off_keeps_the_stored_identities(arch_name, spec_id):
    config_key, spec_hash = _STORED[arch_name][spec_id]
    off = _resolved(arch_name, spec_id, {})
    assert off.spec.config_key == config_key
    assert off.kernel_id.spec_hash == spec_hash
    # Naming the knob off explicitly is the same configuration.
    explicit = tuning_spec_with_knobs(
        _REQ[arch_name], spec_id, {"use_boundary_tile_mask": False}
    )
    assert explicit.config_key == config_key
    assert explicit.tuning_id == off.spec.tuning_id
    on = tuning_spec_with_knobs(
        _REQ[arch_name], spec_id, {"use_boundary_tile_mask": True}
    )
    assert on.config_key != config_key


# ---------------------------------------------------------------------------
# The on-GPU numeric cases reach bodies the knob covers
# ---------------------------------------------------------------------------


def test_production_cases_resolve_the_default_on_table(monkeypatch):
    """Each production case of the GPU test resolves knob on with no override, at the
    compute-unit count it is launched with, and the cases cover every body and group
    size of the table; otherwise that test could pass with the knob off."""
    from . import _boundary_tile_cases as bc

    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx942")
    cases = bc.production_cases()
    assert len({c.name for c in cases}) == len(cases)
    keys = set()
    for case in cases:
        inputs = types.SimpleNamespace(
            query=np.empty((sum(q for q, _ in case.scenario.seq_lens), 0)),
            sinks=object() if case.scenario.use_sinks else None,
            alibi_slopes=None,
            qq_bias=None,
        )
        problem = bc.production_problem(case.scenario, inputs)
        spec = au._tiled_spec_from_problem(problem, "gfx942")
        assert spec.use_boundary_tile_mask, case.name
        assert au._gfx942_4warp_fast(problem, "gfx942") is False, case.name
        keys.add(
            (
                spec.dtype,
                spec.head_size,
                spec.block_size,
                problem.num_query_heads // problem.num_kv_heads,
                bool(problem.sliding_window),
            )
        )
    # d64 at block size 16 and 32 in both dtypes (4), fp16 d128 at group size 4 and 1
    # (2), fp16 d256 window at group size 1 (1); the ragged and narrow-window cases
    # repeat a cell.
    assert len(keys) == 7, sorted(keys)


def test_numeric_cases_reach_admitted_bodies(arch):
    """Every case of the GPU numeric test builds a knob-on factory spec without a
    refusal and is not served by a 4-wave builder (which ignores the knob), and the
    list covers the mask kinds the ticket names; otherwise that test could pass
    while checking nothing."""
    from . import _boundary_tile_cases as bc

    cases = bc.cases(arch)
    assert len({c.name for c in cases}) == len(cases)
    for case in cases:
        assert bc.refusal(case.scenario, arch) is None, case.name
        if case.hipcc:
            problem = bc.scenario_problem(case.scenario)
            assert au._select_2d_compile_backend(problem, arch) == "hipcc", case.name
    scenarios = [c.scenario for c in cases]
    assert {s.dtype for s in scenarios} == {"bf16", "fp16"}
    kinds = {
        "window": any(s.sliding_window for s in scenarios),
        "sinks": any(s.use_sinks for s in scenarios),
        "causal": any(not s.sliding_window and s.default_mask for s in scenarios),
        "bottom-right (q < kv)": any(
            s.default_mask and any(q < kv for q, kv in s.seq_lens) for s in scenarios
        ),
        "keyless rows (q > kv)": any(
            s.default_mask and any(q > kv for q, kv in s.seq_lens) for s in scenarios
        ),
        "ragged": any(len(s.seq_lens) > 1 for s in scenarios),
        "gqa": any(s.num_query_heads != s.num_kv_heads for s in scenarios),
        "mha": any(s.num_query_heads == s.num_kv_heads for s in scenarios),
        "softcap": any(s.softcap for s in scenarios),
    }
    if arch == "gfx950":
        kinds |= {
            "top-left": any(s.causal_top_left for s in scenarios),
            "unbounded": any(s.right_bound < 0 for s in scenarios),
            "band": any(s.right_bound > 0 for s in scenarios),
        }
    assert all(kinds.values()), [k for k, v in kinds.items() if not v]
