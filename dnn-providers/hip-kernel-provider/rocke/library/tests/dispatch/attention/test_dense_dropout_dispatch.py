# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatcher contract for dense attention dropout: the request field, the dense
candidates and their specs, and the dense binding's dropout inputs (host only)."""

import copy
import dataclasses
import math

import numpy as np
import pytest

from dispatch.attention import (
    AttentionRequest,
    attention_execution_candidates,
    dispatch_attention,
    dispatch_attention_all,
)
from dispatch.attention import bindings
from dispatch.attention.dense_rules import dense_axes_for

_DENSE_SPEC_IDS = {
    "gfx942": (
        "gfx942_dense",
        "gfx942_dense_qbminor",
        "gfx942_dense_persist_aot",
        "gfx942_dense_btminor_aot",
        "gfx942_dense_hqswz_aot",
    ),
    "gfx950": (
        "gfx950_dense_grid",
        "gfx950_dense_qbminor",
        "gfx950_dense_persist",
        "gfx950_dense_persist_widedma",
    ),
}
_CASES = [(arch, sid) for arch, ids in _DENSE_SPEC_IDS.items() for sid in ids]
_ARCHES = sorted(_DENSE_SPEC_IDS)


def _request(arch, **overrides):
    fields = dict(
        batch=2,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=512,
        seqlen_k=512,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        mask_type=1,
        dtype="bf16",
    )
    fields.update(overrides)
    return AttentionRequest(**fields)


def _chunk_request(arch, **overrides):
    """A short bottom-right query chunk over a long KV prefix: with dropout off
    the dense base spec splits each work item's KV range across CTAs."""
    return _request(
        arch,
        batch=1,
        nhead_q=8,
        nhead_k=8,
        seqlen_q=512,
        seqlen_k=8192,
        mask_type=2,
        layout="dense",
        **overrides,
    )


def _pinned(req, spec_id):
    candidate = next(
        c for c in attention_execution_candidates() if c.spec_id == spec_id
    )
    return dataclasses.replace(req, algorithm=candidate.algorithm, spec_id=spec_id)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5, math.nan, math.inf, True, "0.1", None])
def test_dropout_p_outside_its_range_is_refused(bad):
    with pytest.raises(
        ValueError, match=r"dropout_p=.*expected a finite number in \[0, 1\)"
    ):
        _request("gfx950", dropout_p=bad)


def test_dropout_p_takes_a_numpy_scalar():
    req = _request("gfx950", dropout_p=np.float32(0.25))
    assert req.dropout_p == 0.25 and type(req.dropout_p) is float


@pytest.mark.parametrize(
    "feature,value", [("dropout_p", 0.1), ("dropout_mask", True)], ids=["p", "mask"]
)
def test_dropout_feature_and_request_identity(feature, value):
    """Dropout is reported only when on, and an off request keeps the
    ``normalized()`` payload (so the request_hash) it had before the field."""
    off = _request("gfx950")
    on = _request("gfx950", **{feature: value})
    name = "dropout_mask" if feature == "dropout_mask" else "dropout"
    assert name not in off.features() and name in on.features()
    assert feature not in off.normalized()
    assert on.normalized()[feature] == value


def test_dropout_p_zero_is_off():
    assert _request("gfx950", dropout_p=0).dropout_p == 0.0


# The two dropout forms: the Philox probability and the explicit mask.
_FORMS = {
    "dropout": {"dropout_p": 0.1},
    "dropout_mask": {"dropout_mask": True},
}


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize("form", _FORMS)
def test_pinned_dense_spec_follows_the_request(arch, spec_id, form):
    on = dispatch_attention(_pinned(_request(arch, **_FORMS[form]), spec_id))
    off = dispatch_attention(_pinned(_request(arch), spec_id))
    assert getattr(on.spec.kernel_spec, form) is True
    assert getattr(off.spec.kernel_spec, form) is False
    other = "dropout_mask" if form == "dropout" else "dropout"
    assert not getattr(on.spec.kernel_spec, other)
    # Distinct binaries: the dropout kernel takes the dropout arguments.
    assert on.spec.kernel_spec.kernel_name() != off.spec.kernel_spec.kernel_name()
    # Same configuration: dropout is the caller's, not a knob, so a stored pin
    # serves both.
    assert on.spec.config_key == off.spec.config_key
    assert on.spec.tuning_id == off.spec.tuning_id


@pytest.mark.parametrize("arch", _ARCHES)
def test_dense_layout_request_is_served_by_dense_with_dropout(arch):
    result = dispatch_attention(_request(arch, layout="dense", dropout_p=0.1))
    assert result.spec.path == "dense"
    assert result.spec.kernel_spec.dropout is True


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
def test_one_ragged_sequence_with_dropout_takes_the_dense_kernel(arch, form):
    """A one-sequence ragged request runs on the dense layout's kernel; its mask has
    the dense extents, so both layouts draw the same mask."""
    kw = dict(batch=1, **_FORMS[form])
    ragged = dispatch_attention(_request(arch, layout="ragged", **kw))
    dense = dispatch_attention(_request(arch, layout="dense", **kw))
    assert ragged.spec.path == "dense"
    assert getattr(ragged.spec.kernel_spec, form) is True
    assert ragged.spec.kernel_spec == dense.spec.kernel_spec


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
def test_dense_serves_dropout_with_an_additive_bias(arch, form):
    result = dispatch_attention(
        _request(arch, layout="dense", use_attn_bias=True, **_FORMS[form])
    )
    assert result.spec.path == "dense"
    spec = result.spec.kernel_spec
    assert spec.use_additive_bias is True
    assert getattr(spec, form) is True


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
def test_dropout_keeps_one_kv_segment(arch, form):
    off = dispatch_attention(_chunk_request(arch))
    on = dispatch_attention(_chunk_request(arch, **_FORMS[form]))
    assert off.spec.kernel_spec.kv_segments > 1
    assert on.spec.kernel_spec.kv_segments == 1
    assert getattr(on.spec.kernel_spec, form) is True


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
def test_dropout_takes_the_kv_split_out_of_the_knob_space(arch, form):
    spec = dispatch_attention(_chunk_request(arch, **_FORMS[form])).spec.kernel_spec
    assert "kv_segments" not in {a.name for a in dense_axes_for(spec, arch)}


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
@pytest.mark.parametrize("on", [False, True])
def test_dense_sweep_keeps_the_requested_dropout(arch, form, on):
    """A tuning sweep varies performance knobs only; it must never add or drop
    dropout, nor reach a KV split with it."""
    results = [
        r
        for r in dispatch_attention_all(
            _chunk_request(arch, **(_FORMS[form] if on else {})),
            candidate_prefix="attention_",
        )
        if hasattr(r.spec, "kernel_spec") and r.spec.path == "dense"
    ]
    assert results, "no dense configuration was enumerated"
    assert {getattr(r.spec.kernel_spec, form) for r in results} == {on}
    if on:
        assert {r.spec.kernel_spec.kv_segments for r in results} == {1}


@pytest.mark.parametrize("form", _FORMS)
@pytest.mark.parametrize(
    "arch,spec_id", [("gfx942", "gfx942_dense"), ("gfx950", "gfx950_dense_grid")]
)
def test_fp8_dropout_is_refused_on_the_fp8_candidates(arch, spec_id, form):
    # Each arch decodes one fp8 encoding: FNUZ on gfx942, OCP on gfx950.
    fp8 = dict(use_fp8=True, fp8_fnuz=arch == "gfx942")
    req = _pinned(_request(arch, **fp8, **_FORMS[form]), spec_id)
    with pytest.raises(ValueError, match=f"{form} is not supported with fp8 KV"):
        dispatch_attention(req)


# --- binding --------------------------------------------------------------


def _tensors(**extra):
    # The dense binding forwards these untouched; the runner is replaced.
    return {name: object() for name in ("q", "k", "v", "out")} | extra


@pytest.fixture
def runner(monkeypatch):
    calls = []
    monkeypatch.setattr(
        bindings, "_dense_runner", lambda arch: lambda **kw: calls.append(kw)
    )
    return calls


_MASK = {"dropout_mask": True}


def _bound(arch, request_kw, tensors, **kwargs):
    req = _pinned(_request(arch, **request_kw), _DENSE_SPEC_IDS[arch][0])
    return dispatch_attention(req).bind_torch(tensors, **kwargs)


@pytest.mark.parametrize("arch", _ARCHES)
def test_binding_forwards_seed_offset_and_p(arch, runner):
    seed, offset = object(), 7
    _bound(
        arch, {"dropout_p": 0.25}, _tensors(dropout_seed=seed, dropout_offset=offset)
    ).launch()
    (call,) = runner
    assert call["dropout_seed"] is seed
    assert call["dropout_offset"] == 7
    assert call["dropout_p"] == 0.25
    assert call["spec"].dropout is True


@pytest.mark.parametrize("arch", _ARCHES)
def test_launch_kwargs_give_each_call_its_seed(arch, runner):
    binding = _bound(arch, {"dropout_p": 0.25}, _tensors())
    binding.launch(dropout_seed=1, dropout_offset=0)
    binding.launch(dropout_seed=2, dropout_offset=64)
    assert [(c["dropout_seed"], c["dropout_offset"]) for c in runner] == [
        (1, 0),
        (2, 64),
    ]


@pytest.mark.parametrize("arch", _ARCHES)
def test_dropout_off_passes_no_dropout_inputs(arch, runner):
    _bound(arch, {"dropout_p": 0.0}, _tensors()).launch()
    (call,) = runner
    assert not {"dropout_seed", "dropout_offset", "dropout_p"} & call.keys()


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("given", [{}, {"dropout_seed": 1}, {"dropout_offset": 1}])
def test_dropout_without_seed_and_offset_is_refused(arch, given, runner):
    binding = _bound(arch, {"dropout_p": 0.25}, _tensors(**given))
    with pytest.raises(
        ValueError, match="dropout_p=0.25 requires dropout_seed and dropout_offset"
    ):
        binding.launch()
    assert not runner


@pytest.mark.parametrize("arch", _ARCHES)
def test_seed_bound_with_dropout_off_is_refused(arch, runner):
    with pytest.raises(
        ValueError, match=r"dropout_seed given but request.dropout_p is 0"
    ):
        _bound(arch, {"dropout_p": 0.0}, _tensors(dropout_seed=1))


@pytest.mark.parametrize("arch", _ARCHES)
def test_seed_launched_with_dropout_off_is_refused(arch, runner):
    binding = _bound(arch, {"dropout_p": 0.0}, _tensors())
    with pytest.raises(
        ValueError, match=r"dropout_offset given but request.dropout_p is 0"
    ):
        binding.launch(dropout_offset=3)
    assert not runner


@pytest.mark.parametrize("arch", _ARCHES)
def test_dropout_p_is_not_a_launch_option(arch, runner):
    """The probability belongs to the request (it selects the kernel), so a
    launch cannot change it."""
    binding = _bound(
        arch, {"dropout_p": 0.25}, _tensors(dropout_seed=1, dropout_offset=0)
    )
    with pytest.raises(TypeError, match="unexpected keyword.*dropout_p"):
        binding.launch(dropout_p=0.5)


@pytest.fixture
def dump_calls(monkeypatch, runner):
    """Records dump launches in ``runner``'s list, after the attention calls,
    so the order shows; the dump-array check and compile are no-ops."""
    from kernels.common import attention_dropout_dump

    monkeypatch.setattr(
        attention_dropout_dump,
        "prepare_dropout_dump",
        lambda rng_dump, **kw: lambda **launch: runner.append(
            {"rng_dump": rng_dump} | kw | launch
        ),
    )
    return runner


@pytest.mark.parametrize("arch", _ARCHES)
def test_rng_dump_is_written_after_attention_over_its_mask(arch, dump_calls):
    dump = object()
    binding = _bound(arch, {"dropout_p": 0.25}, _tensors(rng_dump=dump), stream=5)
    binding.launch(dropout_seed=3, dropout_offset=8)
    attention, written = dump_calls
    spec = attention["spec"]
    assert written["rng_dump"] is dump
    assert written["mask_shape"] == (
        spec.batch,
        spec.num_query_heads,
        spec.seqlen_q,
        spec.seqlen_kv,
    )
    assert (written["arch"], written["stream"]) == (arch, 5)
    assert (
        written["dropout_seed"],
        written["dropout_offset"],
        written["dropout_p"],
    ) == (
        3,
        8,
        0.25,
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_bad_rng_dump_is_refused_before_the_attention_launch(arch, runner):
    from rocke.tests.host_arrays import HostArray

    binding = _bound(
        arch, {"dropout_p": 0.25}, _tensors(dropout_seed=1, dropout_offset=0)
    )
    with pytest.raises(ValueError, match="rng_dump must have dtype float32"):
        binding.launch(rng_dump=HostArray((1, 1, 1, 1), "fp16"))
    assert not runner


@pytest.mark.parametrize("arch", _ARCHES)
def test_dropout_dump_compile_failure_queues_no_attention_launch(
    arch, dump_calls, monkeypatch
):
    from kernels.common import attention_dropout_dump

    def fail(rng_dump, **kw):
        raise RuntimeError("dump compile failed")

    monkeypatch.setattr(attention_dropout_dump, "prepare_dropout_dump", fail)
    binding = _bound(arch, {"dropout_p": 0.25}, _tensors(rng_dump=object()))
    with pytest.raises(RuntimeError, match="dump compile failed"):
        binding.launch(dropout_seed=3, dropout_offset=8)
    assert not dump_calls


@pytest.mark.parametrize("arch", _ARCHES)
def test_rng_dump_is_checked_against_the_launch_arrays(arch, runner, monkeypatch):
    # Only the dump kernel's compile and launch are stubbed: the real overlap
    # check sees what the dense binder passes as the launch's arrays.
    from kernels.common import attention_dropout_dump
    from rocke.tests.host_arrays import HostArray

    dumps = []
    monkeypatch.setattr(
        attention_dropout_dump,
        "_dropout_dump_launcher",
        lambda arch: lambda vals, config: dumps.append(vals),
    )
    arrays = {n: HostArray((2, 512, 8, 128), "bf16") for n in ("q", "k", "v", "out")}
    dump = HostArray((2, 8, 512, 512), "fp32")
    binding = _bound(arch, {"dropout_p": 0.25}, arrays | {"rng_dump": dump})
    binding.launch(dropout_seed=3, dropout_offset=8)
    assert len(runner) == 1
    assert [d["rng_dump"] for d in dumps] == [dump]
    # The same memory under the output's dtype: the launch checks refuse an fp32 out.
    aliased = copy.copy(dump)
    aliased.dtype = "bf16"
    binding = _bound(
        arch, {"dropout_p": 0.25}, arrays | {"out": aliased, "rng_dump": dump}
    )
    with pytest.raises(ValueError, match="rng_dump overlaps out"):
        binding.launch(dropout_seed=3, dropout_offset=8)
    assert len(runner) == 1


@pytest.mark.parametrize("arch", _ARCHES)
def test_rng_dump_with_dropout_off_is_refused(arch, runner):
    with pytest.raises(ValueError, match="rng_dump given but request.dropout_p is 0"):
        _bound(arch, {"dropout_p": 0.0}, _tensors(rng_dump=object()))


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("form", _FORMS)
def test_binding_refuses_a_spec_that_disagrees_on_dropout(arch, form):
    req = _pinned(_request(arch, **_FORMS[form]), _DENSE_SPEC_IDS[arch][0])
    spec = dispatch_attention(req).spec
    off = dataclasses.replace(
        spec, kernel_spec=dataclasses.replace(spec.kernel_spec, **{form: False})
    )
    with pytest.raises(ValueError, match=f"kernel_spec.{form}=False disagrees"):
        bindings.bind_dense_attention_torch(req, off, _tensors())


# --- explicit dropout mask ----------------------------------------------------


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_mask_with_a_probability_is_declined_by_every_dense_candidate(arch, spec_id):
    req = _pinned(_request(arch, dropout_p=0.1, dropout_mask=True), spec_id)
    with pytest.raises(ValueError, match="dropout_p and dropout_mask are exclusive"):
        dispatch_attention(req)


@pytest.mark.parametrize("arch", _ARCHES)
def test_binding_forwards_mask_and_scale_per_launch(arch, runner):
    mask, scale = object(), object()
    binding = _bound(arch, _MASK, _tensors(dropout_mask=mask))
    binding.launch(dropout_scale=scale)
    binding.launch(dropout_scale=2.0)
    first, second = runner
    assert first["dropout_mask"] is mask and first["dropout_scale"] is scale
    assert second["dropout_scale"] == 2.0 and first["spec"].dropout_mask
    assert not {"dropout_seed", "dropout_offset", "dropout_p"} & first.keys()


@pytest.mark.parametrize("arch", _ARCHES)
def test_mask_binding_refusals(arch, runner):
    with pytest.raises(ValueError, match="requires dropout_mask and dropout_scale"):
        _bound(arch, _MASK, _tensors(dropout_scale=1.0)).launch()
    with pytest.raises(
        ValueError, match="dropout_scale given but request.dropout_mask is off"
    ):
        _bound(arch, {"dropout_mask": False}, _tensors(dropout_scale=1.0))
    with pytest.raises(ValueError, match="given but the request takes a dropout_mask"):
        _bound(arch, _MASK, _tensors(dropout_seed=1))
    with pytest.raises(
        ValueError, match="rng_dump given but the request takes a dropout_mask"
    ):
        _bound(arch, _MASK, _tensors(rng_dump=object()))
    assert not runner
