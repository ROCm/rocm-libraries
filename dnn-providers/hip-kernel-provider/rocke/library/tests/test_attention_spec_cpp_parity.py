# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ tiled spec-from-problem hooks build the same spec Python does.

``rocke_engine.<arch>_attn_tiled_spec_from_problem`` runs the C++ selectors and
spec assembly; ``attention_unified._tiled_spec_from_problem`` is the reference.
Every field both specs carry must match, and where Python raises (spec
validation, LDS budget) C++ must raise the same exception type. Python's
reference has its development knobs unset; C++ runs with one set, since it reads
no environment (``_python_selector_knobs``)."""

from __future__ import annotations

import itertools
import re
from dataclasses import asdict, replace

import pytest
from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    _tiled_3d_spec_from_problem,
    _tiled_spec_from_problem,
)
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from ._python_selector_knobs import (
    KNOB_SETTINGS,
    knob_set,
    knob_setting_id,
    unset_knobs,
)


@pytest.fixture(scope="module")
def engine():
    return import_or_skip_until("rocke_engine", BUILD_VARIANT)


@pytest.fixture(autouse=True)
def _unset_python_selector_knobs():
    with unset_knobs():
        yield


def _problems_2d():
    for (
        dtype,
        head_size,
        block_size,
        (nq, nkv),
        num_seqs,
        max_seqlen_q,
        sliding_window,
        extra,
    ) in itertools.product(
        ("fp16", "bf16"),
        (64, 128, 256),
        (16, 32, 64),
        ((8, 8), (32, 8), (64, 8)),
        (1, 4),
        (1, 512, 2048),
        (0, 256, 4096),
        (None, "use_sinks", "softcap", "use_alibi", "use_fp8", "num_kv_blocks"),
    ):
        kw = {}
        if extra == "softcap":
            kw["softcap"] = 30.0
        elif extra == "num_kv_blocks":
            kw["num_kv_blocks"] = 1 << 22  # past the i32 KV buffer range
        elif extra is not None:
            kw[extra] = True
        yield UnifiedAttentionProblem(
            dtype=dtype,
            head_size=head_size,
            block_size=block_size,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=num_seqs,
            total_q=num_seqs * max_seqlen_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max(max_seqlen_q, 2048),
            sliding_window=sliding_window,
            **kw,
        )


def _outcome(fn, *args):
    try:
        return fn(*args), None
    except (ValueError, RuntimeError, NotImplementedError) as e:
        return None, type(e)


def _check_spec(engine, arch, problems, keys=None, dim="2d", knobs=None):
    """Python's spec with the knobs unset against C++'s with ``knobs`` set."""
    if dim == "3d":
        hook = getattr(engine, f"{arch}_attn_tiled_3d_spec_from_problem")
        py_fn = _tiled_3d_spec_from_problem
    else:
        hook = getattr(engine, f"{arch}_attn_tiled_spec_from_problem")
        py_fn = _tiled_spec_from_problem
    problems = list(problems)
    references = [_outcome(py_fn, p, arch) for p in problems]
    with knob_set(knobs or {}):
        results = [_outcome(hook, asdict(p), arch) for p in problems]
    for p, (py, py_err), (cpp, cpp_err) in zip(problems, references, results):
        assert py_err == cpp_err, (p, py_err, cpp_err)
        if py is None:
            continue
        py = asdict(py)
        shared = py.keys() & cpp.keys() if keys is None else keys
        diff = {k: (cpp[k], py[k]) for k in shared if cpp[k] != py[k]}
        assert not diff, (p, diff)


@pytest.mark.parametrize("knobs", KNOB_SETTINGS, ids=knob_setting_id)
def test_gfx942_2d_spec_matches_python(engine, knobs):
    _check_spec(engine, "gfx942", _problems_2d(), knobs=knobs)


def test_gfx942_2d_hook_serves_only_gfx942(engine):
    p = asdict(next(_problems_2d()))
    with pytest.raises(NotImplementedError, match="gfx942"):
        engine.gfx942_attn_tiled_spec_from_problem(p, "gfx950")
    with pytest.raises(NotImplementedError, match="target_ctas"):
        engine.gfx942_attn_tiled_spec_from_problem(dict(p, target_ctas=256), "gfx942")


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_2d_hook_honours_waves_per_eu_pin(engine, arch):
    problems = [
        replace(p, waves_per_eu=wpe)
        for p in itertools.islice(_problems_2d(), 0, None, 37)
        for wpe in (1, 3)
    ]
    # gfx950 still differs from Python on fields the pin does not touch.
    _check_spec(engine, arch, problems, keys={"waves_per_eu"})
    p = replace(next(_problems_2d()), waves_per_eu=3)
    spec = getattr(engine, f"{arch}_attn_tiled_spec_from_problem")(asdict(p), arch)
    assert spec["waves_per_eu"] == 3


# The gfx942 2D validator rejects whose text C++ copies from Python. The others
# are only compared by exception type.
_GFX942_2D_COPIED_MESSAGES = (
    "gfx942 tiled-2D attention does not support the fp8 K/V cache",
    "gfx942 tiled-2D attention supports only the narrow",
)


def test_gfx942_2d_validator_messages_match_python(engine):
    hits = dict.fromkeys(_GFX942_2D_COPIED_MESSAGES, 0)
    for p in _problems_2d():
        try:
            _tiled_spec_from_problem(p, "gfx942")
            continue
        except ValueError as e:
            message = str(e)
        except (RuntimeError, NotImplementedError):
            continue
        prefix = next((m for m in hits if message.startswith(m)), None)
        if prefix is None:
            continue
        hits[prefix] += 1
        with pytest.raises(ValueError) as cpp:
            engine.gfx942_attn_tiled_spec_from_problem(asdict(p), "gfx942")
        assert str(cpp.value) == message, p
    assert all(hits.values()), hits


def test_gfx942_2d_knob_list_order_matches_python(engine):
    # Set at opposite ends of Python's list, so a C++ list built in any other
    # order shows up.
    knobs = {"use_fp8_mfma_pv": True, "use_mfma_32x32": True}
    p = next(_problems_2d())
    with pytest.raises(ValueError) as py:
        replace(_tiled_spec_from_problem(p, "gfx942"), **knobs)
    assert str(py.value).endswith("use_mfma_32x32, use_fp8_mfma_pv"), py.value
    spec = engine.gfx942_attn_tiled_spec_from_problem(asdict(p), "gfx942")
    with pytest.raises(RuntimeError, match=re.escape(str(py.value))):
        engine.gfx942_attention_tiled_2d_lower_llvm({**spec, **knobs}, "gfx942")


def test_gfx942_2d_lds_budget_messages_match_python(engine):
    # The single-K lever is rejected by spec validation on these shapes, so the
    # text carries the validator's message as well as the per-lever results.
    rejected = 0
    for p in _problems_2d():
        try:
            _tiled_spec_from_problem(p, "gfx942")
            continue
        except RuntimeError as e:
            message = str(e)
        except (ValueError, NotImplementedError):
            continue
        rejected += "single-K n/a (rejected by spec validation: " in message
        with pytest.raises(RuntimeError) as cpp:
            engine.gfx942_attn_tiled_spec_from_problem(asdict(p), "gfx942")
        assert str(cpp.value) == message, p
    assert rejected


def _gfx950_regpv_d256_spec(monkeypatch):
    import kernels.common.attention_unified as au

    # The D256 fast route turns register-PV off, which bypasses the resolver.
    monkeypatch.setattr(au, "_d256_gfx950_fast", lambda *args, **kwargs: False)
    p = UnifiedAttentionProblem(
        dtype="bf16",
        head_size=256,
        block_size=64,
        num_query_heads=16,
        num_kv_heads=2,
        num_seqs=1,
        total_q=4096,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
    )
    spec = _tiled_spec_from_problem(p, "gfx950")
    assert spec.use_register_pv and spec.tile_size == 128
    return replace(spec, use_k_single_buffer=False)


def test_gfx950_lds_resolver_skips_lever_rejected_by_validation(engine, monkeypatch):
    from kernels.common.attention_unified import _resolve_lds_budget

    base = _gfx950_regpv_d256_spec(monkeypatch)
    # Single-K would fit, but early-V rejects it; Python falls through to T=64.
    early_v = replace(base, use_early_v_schedule=True)
    py = asdict(_resolve_lds_budget(early_v, "gfx950"))
    assert (py["use_k_single_buffer"], py["tile_size"]) == (False, 64)
    cpp = engine.unified_attention_resolve_lds_budget(asdict(early_v), "gfx950")
    diff = {k: (cpp[k], py[k]) for k in py.keys() & cpp.keys() if cpp[k] != py[k]}
    assert not diff, diff
    # Nothing fits: the text lists single-K's validation reject.
    wide = replace(base, use_v_double_buffer=True, num_warps=8)
    with pytest.raises(RuntimeError) as py_err:
        _resolve_lds_budget(wide, "gfx950")
    assert "single-K n/a (rejected by spec validation: " in str(py_err.value)
    with pytest.raises(RuntimeError) as cpp_err:
        engine.unified_attention_resolve_lds_budget(asdict(wide), "gfx950")
    assert str(cpp_err.value) == str(py_err.value)


def _problems_3d():
    for (
        dtype,
        head_size,
        block_size,
        (nq, nkv),
        num_seqs,
        max_seqlen_q,
        max_seqlen_k,
        sliding_window,
        (num_cus, target_ctas),
        extra,
    ) in itertools.product(
        ("fp16", "bf16"),
        (64, 128, 256),
        (16, 32),
        ((32, 8), (8, 8)),
        (1, 16),
        (1, 8),
        (2048, 16384, 65536),
        (0, 256),
        ((120, 0), (304, 0), (600, 0), (304, 2048)),
        (None, "use_fp8", "use_sinks", "num_kv_blocks", "kv_2gib", "waves_per_eu"),
    ):
        kw = {}
        if extra == "num_kv_blocks":
            kw["num_kv_blocks"] = 1 << 22  # past the i32 KV buffer range
        elif extra == "kv_2gib":
            # Past the 0x7FFF0000-byte buffer bound but within 2^31 bytes, which
            # only the gfx942 3D wide and fp8 K/V loaders read with i32 offsets.
            kw["num_kv_blocks"] = (1 << 31) // (block_size * nkv * head_size * 2)
        elif extra == "waves_per_eu":
            kw["waves_per_eu"] = 3
        elif extra is not None:
            kw[extra] = True
        yield UnifiedAttentionProblem(
            dtype=dtype,
            head_size=head_size,
            block_size=block_size,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=num_seqs,
            total_q=num_seqs * max_seqlen_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            sliding_window=sliding_window,
            num_cus=num_cus,
            target_ctas=target_ctas,
            **kw,
        )
    # Long prefills whose preferred segment count puts the segment workspace's
    # last index past i32, so the count is capped (and, at 32 x 8193 tokens,
    # floors at one segment).
    for num_seqs, seqlen in ((1, 65536), (2, 32768), (32, 8193)):
        yield UnifiedAttentionProblem(
            dtype="bf16",
            head_size=256,
            block_size=32,
            num_query_heads=32,
            num_kv_heads=8,
            num_seqs=num_seqs,
            total_q=num_seqs * seqlen,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            num_cus=304,
        )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("knobs", KNOB_SETTINGS, ids=knob_setting_id)
def test_3d_spec_matches_python(engine, arch, knobs):
    _check_spec(engine, arch, _problems_3d(), dim="3d", knobs=knobs)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_3d_hook_rejects_other_arch_and_bad_fields(engine, arch):
    hook = getattr(engine, f"{arch}_attn_tiled_3d_spec_from_problem")
    p = asdict(next(_problems_3d()))
    other = "gfx950" if arch == "gfx942" else "gfx942"
    with pytest.raises(NotImplementedError, match=arch):
        hook(p, other)
    biased = hook(dict(p, use_additive_bias=True), arch)
    assert biased["use_additive_bias"] is (arch == "gfx950")
    band = dict(p, causal_top_left=True, right_bound=-1)
    if arch == "gfx950":
        spec = hook(band, arch)
        assert (spec["causal_top_left"], spec["right_bound"]) == (True, -1)
    else:
        with pytest.raises(ValueError, match="top-left/unbounded"):
            hook(band, arch)
    with pytest.raises(ValueError):
        hook(dict(p, num_kv_heads=3), arch)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_2d_spec_carries_dropout(engine, arch):
    """The C++ spec selector sets the dropout flags like Python's, instead of
    refusing them."""
    base = next(itertools.islice(_problems_2d(), 0, None, 41))
    _check_spec(
        engine,
        arch,
        [replace(base, dropout=True), replace(base, dropout_mask=True)],
    )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("flag", ["dropout", "dropout_mask"])
def test_3d_spec_refuses_dropout_like_python(engine, arch, flag):
    hook = getattr(engine, f"{arch}_attn_tiled_3d_spec_from_problem")
    p = replace(next(_problems_3d()), **{flag: True})
    with pytest.raises(NotImplementedError) as py_err:
        _tiled_3d_spec_from_problem(p, arch)
    with pytest.raises(NotImplementedError) as cpp_err:
        hook(asdict(p), arch)
    assert str(cpp_err.value) == str(py_err.value)
