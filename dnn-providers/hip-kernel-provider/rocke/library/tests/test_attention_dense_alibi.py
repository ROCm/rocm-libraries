# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU spec / ABI / IR coverage of ALiBi in the gfx942 and gfx950 dense kernels."""

from __future__ import annotations

import re

import pytest
from kernels.common.attention_dense_spec import attention_dense_cache_key
from kernels.gfx942 import attention_dense as dense942
from kernels.gfx950 import attention_dense as dense950

_ARCHES = {
    "gfx942": (dense942, dense942.Gfx942AttentionDenseSpec),
    "gfx950": (dense950, dense950.Gfx950AttentionDenseSpec),
}


def _spec(arch, **over):
    kw = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=12,
        num_kv_heads=4,
        head_size=128,
        dtype="bf16",
    )
    kw.update(over)
    return _ARCHES[arch][1](**kw)


def _params(arch, spec):
    kernel = _ARCHES[arch][0].build_attention_dense(spec, arch=arch)
    return [p.name for p in kernel.params], kernel


def _lowered(arch, spec):
    from rocke.helpers.compile import _lower_llvm_via_backend

    kernel = _ARCHES[arch][0].build_attention_dense(spec, arch=arch)
    llvm = _lower_llvm_via_backend(kernel, arch=arch, backend="python", spec=None)
    return llvm.replace(kernel.name, "KERNEL")


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize(
    "over,match",
    [
        ({"use_alibi": True, "use_sinks": True, "causal": False}, "use_sinks"),
        (
            {
                "use_alibi": True,
                "use_sinks": True,
                "causal_bottom_right": True,
                "seqlen_q": 256,
            },
            "use_sinks",
        ),
        (
            {
                "use_alibi": True,
                "causal_bottom_right": True,
                "seqlen_q": 256,
                "emit_lse": True,
            },
            "emit_lse",
        ),
        (
            {"use_alibi": True, "use_additive_bias": True},
            "use_alibi is not supported with use_additive_bias",
        ),
    ]
    + [
        (
            {"use_alibi": True, "alibi_mode": "seed_tile"},
            "alibi_mode must be 'auto' or one of",
        ),
        # The dense bodies have no per-score add.
        (
            {"use_alibi": True, "alibi_mode": "post_score"},
            "alibi_mode must be 'auto' or one of",
        ),
        ({"use_alibi": False, "alibi_mode": "pre_qk"}, "alibi_mode requires use_alibi"),
        ({"use_alibi": 1}, "use_alibi must be a bool"),
    ],
)
def test_spec_refusals(arch, over, match):
    with pytest.raises(ValueError, match=match):
        _spec(arch, **over)


def test_gfx950_sinks_refused_with_a_lookahead():
    """A right bound moves the anchor off the query row."""
    with pytest.raises(ValueError, match="use_sinks"):
        _spec("gfx950", use_alibi=True, use_sinks=True, right_bound=64)


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize(
    "over",
    [{}, dict(sliding_window=128), dict(persistent=True)],
    ids=["causal", "window", "persistent"],
)
def test_sinks_with_alibi_on_top_left_causal(arch, over):
    """Sinks + ALiBi build where every row anchors at its own query (hipDNN's
    band): the sink pointer and the slopes pointer are both parameters."""
    params, _ = _params(arch, _spec(arch, use_alibi=True, use_sinks=True, **over))
    assert "sink_ptr" in params and "alibi_slopes_ptr" in params


_MASKS = {
    "full": dict(causal=False),
    "causal": dict(causal=True),
    # gfx942 D64 at each dtype's shipped VGPR budget (the mode follows the budget).
    "causal_fp16": dict(
        causal=True, dtype="fp16", waves_per_eu=dense942._tuned_waves_per_eu(64, "fp16")
    ),
    "causal_bf16": dict(
        causal=True, dtype="bf16", waves_per_eu=dense942._tuned_waves_per_eu(64, "bf16")
    ),
    "bottom_right": dict(causal=True, causal_bottom_right=True, seqlen_q=256),
}


@pytest.mark.parametrize(
    "arch,head_size,mask,mode",
    [
        ("gfx950", 64, "full", "pre_qk_invariant"),
        ("gfx950", 64, "causal", "pre_qk_invariant"),
        ("gfx950", 128, "full", "pre_qk"),
        ("gfx950", 128, "causal", "pre_qk_invariant"),
        ("gfx942", 64, "full", "pre_qk_invariant"),
        ("gfx942", 64, "causal_fp16", "pre_qk_invariant"),
        ("gfx942", 64, "causal_bf16", "post_qk"),
        ("gfx942", 128, "full", "pre_qk_invariant"),
        ("gfx942", 128, "causal", "pre_qk"),
        ("gfx942", 128, "bottom_right", "pre_qk_invariant"),
    ],
)
@pytest.mark.parametrize("persistent", [False, True], ids=["grid", "persistent"])
def test_default_mode_per_family(arch, head_size, mask, mode, persistent):
    """ "auto" resolves to the mode measured best for the family and must be
    the same kernel as naming it: one name, one cache slot, the same IR."""
    base = dict(
        use_alibi=True, head_size=head_size, persistent=persistent, **_MASKS[mask]
    )
    auto, named = _spec(arch, **base), _spec(arch, alibi_mode=mode, **base)
    assert auto.resolved_alibi_mode == mode
    assert auto.kernel_name() == named.kernel_name()
    assert attention_dense_cache_key(auto, arch=arch) == attention_dense_cache_key(
        named, arch=arch
    )
    assert _lowered(arch, auto) == _lowered(arch, named)


# gfx942 is covered by test_kernel_name_covers_every_baked_parameter
# (test_attention_dense_gfx942.py).
def test_gfx950_name_token_and_cache_identity():
    arch = "gfx950"
    off = _spec(arch)
    on = _spec(arch, use_alibi=True)
    assert "_alibi_" in on.kernel_name() + "_"
    assert off.kernel_name() != on.kernel_name()
    assert attention_dense_cache_key(off, arch=arch) != attention_dense_cache_key(
        on, arch=arch
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_slopes_param_iff_alibi(arch):
    mod = _ARCHES[arch][0]
    off_params, _ = _params(arch, _spec(arch))
    on_spec = _spec(arch, use_alibi=True)
    on_params, _ = _params(arch, on_spec)
    assert "alibi_slopes_ptr" not in off_params
    assert [p for p in on_params if p not in off_params] == ["alibi_slopes_ptr"]
    sig = [a["name"] for a in mod.attention_dense_signature(on_spec)]
    assert sig == on_params


class _Slopes:
    def __init__(self, shape, device="cuda:0"):
        self.shape, self.dtype, self.is_cuda = shape, "torch.float32", True
        self.device = device

    def stride(self, dim):
        return 1


class _OnDevice:
    def __init__(self, device):
        self.device = device


@pytest.mark.parametrize("arch", _ARCHES)
def test_runner_refuses_fewer_slopes_than_query_heads(arch):
    # The kernel reads one slope per query head; refused before any tensor is read.
    _run_with_slopes(arch, _Slopes((4,)), r"alibi_slopes must have shape \(12,\)")


@pytest.mark.parametrize("arch", _ARCHES)
def test_runner_refuses_slopes_on_another_device(arch):
    # The kernel reads the slopes on q's GPU.
    _run_with_slopes(arch, _Slopes((12,), device="cuda:1"), "same device as q")


@pytest.mark.parametrize("arch", _ARCHES)
def test_runner_refuses_slopes_with_a_raw_q_address(arch):
    # A raw address has no device to check the slopes against.
    _run_with_slopes(arch, _Slopes((12,)), "requires q with a device", q=0x1000)


def _run_with_slopes(arch, slopes, match, q=None):
    with pytest.raises(ValueError, match=match):
        _ARCHES[arch][0].run_attention_dense_torch(
            spec=_spec(arch, use_alibi=True, causal=True),
            q=_OnDevice("cuda:0") if q is None else q,
            k=None,
            v=None,
            out=None,
            scale=0.125,
            arch=arch,
            alibi_slopes=slopes,
        )


_DEF = re.compile(r"^\s*(%[\w.]+) = (.*)$", re.M)
_REF = re.compile(r"%[\w.]+")
_MFMA_SEED = re.compile(
    r"call <16 x float> @llvm\.amdgcn\.mfma\.[^(]*\(.*?<16 x float> (%[\w.]+)"
)
_SLOPES = "%alibi_slopes_ptr"


def _readers_of(ir, source):
    """Every SSA value whose def-use chain reads ``source``."""
    users = {}
    for name, rhs in _DEF.findall(ir):
        for ref in set(_REF.findall(rhs)):
            users.setdefault(ref, []).append(name)
    out, stack = set(), [source]
    while stack:
        for user in users.get(stack.pop(), ()):
            if user not in out:
                out.add(user)
                stack.append(user)
    return out


def _mfma_seeds(ir):
    return _MFMA_SEED.findall(ir)


def _is_zero(ir, value):
    rhs = re.search(rf"^\s*{re.escape(value)} = (.*)$", ir, re.M).group(1)
    return "zeroinitializer" in rhs and not _REF.search(rhs)


def _count_calls(ir, callee):
    return len(re.findall(rf"= call [^@]*@llvm\.amdgcn\.{callee}", ir))


@pytest.mark.parametrize("arch", _ARCHES)
def test_slope_source_is_picked_at_run_time(arch):
    """One binary serves caller and built-in slopes: a uniform branch on the
    ``alibi_slopes_ptr`` argument reads the caller slope when it is not null and
    computes the built-in one otherwise, and the slope it picks reaches the QK
    accumulator."""
    off = _lowered(arch, _spec(arch))
    on = _lowered(arch, _spec(arch, use_alibi=True))
    assert on.count("ptrtoint") == off.count("ptrtoint") + 1
    assert on.count("br i1 ") == off.count("br i1 ") + 1
    load = r"raw\.ptr\.buffer\.load"
    assert _count_calls(on, load) == _count_calls(off, load) + 1

    (addr,) = re.findall(rf"(%[\w.]+) = ptrtoint ptr addrspace\(1\) {_SLOPES} ", on)
    (cond,) = re.findall(rf"(%[\w.]+) = icmp ne i64 {re.escape(addr)}, 0", on)
    assert re.search(rf"br i1 {re.escape(cond)}, label", on)
    (rsrc,) = re.findall(
        rf"(%[\w.]+) = call [^@]*@llvm\.amdgcn\.make\.buffer\.rsrc[\w.]*"
        rf"\(ptr addrspace\(1\) {_SLOPES},",
        on,
    )
    (slope,) = re.findall(
        rf"(%[\w.]+) = call [^@]*@llvm\.amdgcn\.{load}[\w.]*"
        rf"\(ptr addrspace\(8\) {re.escape(rsrc)},",
        on,
    )
    # The f32 load result may pass through a bitcast before the merge phi; loop
    # phis further down also read the slope, so pick the merge phi by its operand.
    loaded = {slope} | set(
        re.findall(rf"(%[\w.]+) = bitcast \S+ {re.escape(slope)} to", on)
    )
    (merge,) = [
        name
        for name, rhs in _DEF.findall(on)
        if rhs.startswith("phi ") and loaded & set(_REF.findall(rhs))
    ]
    merged = _readers_of(on, merge)
    assert any(seed in merged for seed in _mfma_seeds(on))


# The gfx950 persistent grid serves ALiBi too (folded-scale and window phases).
@pytest.mark.parametrize(
    "arch,over",
    [
        pytest.param(arch, dict(causal=causal), id=f"{causal}-{arch}")
        for causal in (True, False)
        for arch in _ARCHES
    ]
    + [
        pytest.param("gfx950", dict(persistent=True, **over), id=f"persistent-{i}")
        for i, over in (
            ("wide_dma", {}),
            ("window", dict(wide_lds_dma=False, sliding_window=128)),
        )
    ],
)
def test_alibi_seeds_the_qk_accumulator(arch, over):
    """The ALiBi bias seeds the QK MFMA accumulator: every MFMA chain that
    starts from zero without ALiBi starts from a bias built from the slopes
    pointer with it, and the MFMA count does not change."""
    off = _lowered(arch, _spec(arch, **over))
    on = _lowered(arch, _spec(arch, use_alibi=True, **over))
    off_seeds, on_seeds = _mfma_seeds(off), _mfma_seeds(on)
    assert len(on_seeds) == len(off_seeds)
    qk_heads = [i for i, seed in enumerate(off_seeds) if _is_zero(off, seed)]
    assert qk_heads
    slope_readers = _readers_of(on, _SLOPES)
    for i in qk_heads:
        assert not _is_zero(on, on_seeds[i])
        assert on_seeds[i] in slope_readers


@pytest.mark.parametrize("arch", _ARCHES)
def test_lse_shift_only_off_the_top_left_diagonal(arch):
    """Top-left causal anchors at the query row, so the LSE needs no correction;
    full attention anchors at the last key and does."""
    base = dict(use_alibi=True)
    tl_lse = _lowered(arch, _spec(arch, emit_lse=True, **base))
    tl = _lowered(arch, _spec(arch, **base))
    full_lse = _lowered(arch, _spec(arch, causal=False, emit_lse=True, **base))
    full = _lowered(arch, _spec(arch, causal=False, **base))
    # Each LSE variant adds its store; full attention also adds the row shift.
    assert tl_lse.count("fadd") - tl.count("fadd") < full_lse.count(
        "fadd"
    ) - full.count("fadd")
