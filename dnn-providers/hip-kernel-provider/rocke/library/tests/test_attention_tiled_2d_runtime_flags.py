# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only IR tests for run-time feature flags on the gfx950 tiled 2D kernel.

``runtime_flags`` keeps a compiled-in feature's code and switches it per launch
by a bit of one trailing i32 kernarg. The IR must show: one flag word, last in the
ABI and matching the launch signature; each gate computed once in the prologue
(an SGPR compare); sinks and LSE as uniform branches; softcap and additive bias
unswitched above the KV loop, with the off copy free of the feature's loop body.
No GPU: specs are built and lowered to LLVM text.
"""

from __future__ import annotations

import importlib
import re

import pytest
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.helpers.runtime_params import FLAG_PARAM, RuntimeFlags
from rocke.helpers.spec import SignatureBuilder

# Same base as the LSE IR tests (test_attention_unified_2d_lse_ir.py).
_BASE = {
    "head_size": 128,
    "block_size": 64,
    "num_query_heads": 4,
    "num_kv_heads": 2,
    "dtype": "bf16",
    "use_sinks": False,
    "sliding_window": 0,
    "has_softcap": False,
    "use_alibi": False,
}
_BRANCH = {
    "transposed32": {
        "use_mfma_32x32": True,
        "block_m_per_warp": 32,
        "use_transposed_qk_32x32": True,
        "use_transposed_scalar_state": True,
    },
    "striped16": {},
}
_ALL_FLAGS = ("sinks", "emit_lse", "softcap", "additive_bias")
_FEATURE_KW = {
    "sinks": {"use_sinks": True},
    "emit_lse": {"emit_lse": True},
    "softcap": {"has_softcap": True},
    "additive_bias": {"use_additive_bias": True},
}


def _module():
    return importlib.import_module("kernels.gfx950.attention_tiled_2d")


def _spec(branch, **kw):
    return _module().UnifiedAttention2DTiledSpec(**{**_BASE, **_BRANCH[branch], **kw})


def _kernel(spec):
    return _module().build_unified_attention_2d_tiled(spec, arch="gfx950")


def _ll(kd) -> str:
    return lower_kernel_to_llvm(kd, arch="gfx950")


def _signature_names(spec):
    au = importlib.import_module("kernels.common.attention_unified")
    sb = SignatureBuilder().extend(
        au.tiled_2d_signature(
            "gfx950",
            "bf16",
            include_additive_bias=spec.use_additive_bias,
            emit_lse=spec.emit_lse,
        )
    )
    RuntimeFlags(spec.runtime_flags).append_signature(sb)
    return [it["name"] for it in sb.build()]


def _full_spec(branch):
    kw = {}
    for f in _ALL_FLAGS:
        kw.update(_FEATURE_KW[f])
    return _spec(branch, runtime_flags=_ALL_FLAGS, **kw)


def _gate_branch_index(ll: str, bit: int) -> int:
    """Position of the ``br`` that consumes the flag bit's gate."""
    and_m = re.search(rf"%(and_\d+) = and i32 %{FLAG_PARAM}, {bit}\b", ll)
    assert and_m, f"no gate for bit {bit}"
    ne_m = re.search(rf"%(ne_\d+) = icmp ne i32 %{and_m.group(1)}, 0", ll)
    assert ne_m, f"gate for bit {bit} is not an integer compare"
    return ll.index(f"br i1 %{ne_m.group(1)},")


def _kv_iv_names(ll: str):
    return sorted(set(re.findall(r"%(kv_tile\w*) = phi i32", ll)))


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_default_spec_emits_no_flag_word_or_gate(branch):
    kd = _kernel(_spec(branch, has_softcap=True))
    ll = _ll(kd)
    assert FLAG_PARAM not in ll
    assert "rtf" not in kd.name


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_flag_word_is_one_last_kernarg_matching_the_launch_signature(branch):
    spec = _full_spec(branch)
    kd = _kernel(spec)
    ll = _ll(kd)
    define = next(line for line in ll.splitlines() if line.startswith("define "))
    assert define.count(f"i32 %{FLAG_PARAM}") == 1
    assert define.split(") #", 1)[0].endswith(f", i32 %{FLAG_PARAM}")
    assert [p.name for p in kd.params] == _signature_names(spec)
    assert [p.name for p in kd.params][-1] == FLAG_PARAM


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_each_gate_is_one_integer_compare_computed_in_the_prologue(branch):
    ll = _ll(_kernel(_full_spec(branch)))
    for bit in (1, 2, 4, 8):
        assert len(re.findall(rf"= and i32 %{FLAG_PARAM}, {bit}\b", ll)) == 1
    assert len(re.findall(r"icmp ne i32 %and_\d+, 0", ll)) == 4
    first_loop = ll.index("kv_tile")
    for bit in (1, 2, 4, 8):
        assert re.search(rf"= and i32 %{FLAG_PARAM}, {bit}\b", ll).start() < first_loop


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_sinks_gate_is_a_prologue_branch_and_lse_gate_an_epilogue_branch(branch):
    ll = _ll(_kernel(_full_spec(branch)))
    first_loop = ll.index("kv_tile")
    last_loop_phi = max(ll.rindex(f"%{n} = phi") for n in _kv_iv_names(ll))
    assert _gate_branch_index(ll, 1) < first_loop  # sinks
    assert _gate_branch_index(ll, 2) > last_loop_phi  # emit_lse, after the KV loop


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_softcap_unswitch_is_one_branch_above_two_loop_copies(branch):
    ll = _ll(_kernel(_spec(branch, has_softcap=True, runtime_flags=("softcap",))))
    assert _kv_iv_names(ll) == ["kv_tile_off", "kv_tile_on"]
    on = ll.index("%kv_tile_on = phi")
    off = ll.index("%kv_tile_off = phi")
    assert _gate_branch_index(ll, 1) < on < off


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_additive_bias_unswitch_is_one_branch_above_two_loop_copies(branch):
    spec = _spec(
        branch,
        use_additive_bias=True,
        runtime_flags=("additive_bias",),
    )
    ll = _ll(_kernel(spec))
    assert _kv_iv_names(ll) == ["kv_tile_off", "kv_tile_on"]
    assert _gate_branch_index(ll, 1) < ll.index("%kv_tile_on = phi")


@pytest.mark.parametrize("branch", sorted(_BRANCH))
def test_two_unswitched_features_nest_into_four_loop_copies(branch):
    spec = _spec(
        branch,
        has_softcap=True,
        use_additive_bias=True,
        runtime_flags=("softcap", "additive_bias"),
    )
    ll = _ll(_kernel(spec))
    assert _kv_iv_names(ll) == [
        "kv_tile_off_off",
        "kv_tile_off_on",
        "kv_tile_on_off",
        "kv_tile_on_on",
    ]
    assert (
        _gate_branch_index(ll, 1)
        < _gate_branch_index(ll, 2)
        < ll.index("%kv_tile_on_on = phi")
    )
    assert _kernel(spec).name.endswith("_rtf_softcap_additive_bias")


def test_runtime_flag_names_must_be_compiled_in():
    with pytest.raises(ValueError, match="needs has_softcap"):
        _spec("striped16", runtime_flags=("softcap",))


def test_unadopted_feature_is_refused():
    with pytest.raises(ValueError, match="not runtime-switchable"):
        _spec("striped16", use_alibi=True, runtime_flags=("sliding_window",))


def test_duplicate_runtime_flag_is_refused():
    with pytest.raises(ValueError, match="duplicate"):
        _spec("striped16", has_softcap=True, runtime_flags=("softcap", "softcap"))


def test_kernel_name_marks_runtime_flags_apart_from_compile_in():
    compiled_in = _kernel(_spec("striped16", has_softcap=True))
    runtime = _kernel(_spec("striped16", has_softcap=True, runtime_flags=("softcap",)))
    assert compiled_in.name != runtime.name
    assert runtime.name.endswith("_rtf_softcap")


def test_cjump_selector_emits_one_switch_over_one_copy_per_flag_word():
    spec = _spec(
        "transposed32",
        has_softcap=True,
        use_additive_bias=True,
        runtime_flags=("softcap", "additive_bias"),
        runtime_selector="cjump",
    )
    ll = _ll(_kernel(spec))
    assert ll.count("switch i32") == 1
    assert len(_kv_iv_names(ll)) == 4


def test_cjump_profiles_emit_one_copy_per_listed_profile():
    spec = _spec(
        "transposed32",
        has_softcap=True,
        use_additive_bias=True,
        runtime_flags=("softcap", "additive_bias"),
        runtime_selector="cjump",
        runtime_cjump_profiles=(("softcap",), ()),
    )
    ll = _ll(_kernel(spec))
    assert ll.count("switch i32") == 1
    assert len(_kv_iv_names(ll)) == 2


def test_cjump_profiles_must_name_runtime_flags():
    with pytest.raises(ValueError, match="runtime_cjump_profiles needs distinct"):
        _spec(
            "striped16",
            has_softcap=True,
            runtime_flags=("softcap",),
            runtime_selector="cjump",
            runtime_cjump_profiles=(("alibi",),),
        )


def test_presence_mode_and_runtime_flags_are_exclusive():
    with pytest.raises(ValueError, match="exclusive"):
        _spec(
            "striped16",
            has_softcap=True,
            presence_mode="uniform",
            runtime_flags=("softcap",),
        )
