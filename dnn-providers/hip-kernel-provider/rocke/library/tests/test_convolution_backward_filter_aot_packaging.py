# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests for the public surface of the gfx950 wgrad AOT adapter
(``builders/common/convolution_backward_filter.py``) the native pack mirrors.

The specs are packaged here from the dispatcher's registered gfx950 wgrad
instances (``dispatch/grouped_convolution_instances/gfx950_wgrad.json``) and the
helpers they pull in, as the IngestorGenerator wgrad tools package them:

* every one is packageable and its ``instance_id`` is its identity's hash;
* ``gfx950_conv_wgrad_aot_runtime_candidates`` is exactly the serving instances,
  in catalog order;
* ``gfx950_conv_wgrad_aot_fold_fields`` / ``_reduce_fields`` name a helper the
  catalog ships;
* ``gfx950_conv_wgrad_aot_step_signature`` is the signature each plan step's
  values follow;
* ``gfx950_conv_wgrad_aot_problem_for_request`` and
  ``supports_gfx950_conv_wgrad_aot_problem`` are the graph contract;
* ``allow_16bit_atomic_split_k=False`` (the provider's
  ``ROCKE_WGRAD_NO_16BIT_ATOMIC_SPLIT_K=1``) refuses exactly the single-stage
  split-K instances that would otherwise serve.
"""

from __future__ import annotations

import functools

import pytest
from builders.common.convolution_backward_filter import (
    _DIRECT_PLACEHOLDERS,
    ABI_FOLD,
    ABI_WGRAD_REDUCE,
    HELPER_VARIANT_FOLD,
    HELPER_VARIANT_WGRAD_REDUCE,
    KERNEL_FAMILY_WGRAD_HELPER,
    Gfx950ConvWgradAotSpec,
    Gfx950ConvWgradProblem,
    aot_wgrad_direct_instance_fields,
    gfx950_conv_wgrad_aot_fold_fields,
    gfx950_conv_wgrad_aot_plan,
    gfx950_conv_wgrad_aot_problem_for_request,
    gfx950_conv_wgrad_aot_reduce_fields,
    gfx950_conv_wgrad_aot_runtime_candidates,
    gfx950_conv_wgrad_aot_step_signature,
    supports_gfx950_conv_wgrad_aot,
    supports_gfx950_conv_wgrad_aot_problem,
)
from dispatch import grouped_convolution as gc

_IMPLICIT_CARRIED = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
    "pipeline",
    "epilogue",
    "vector_size_a",
    "vector_size_b",
    "vector_size_c",
    "group_merge",
    "ws_replicas",
    "split_k",
    "lds_k_pad",
    "lds_layout",
)
_IMPLICIT_FLAGS = (
    "lds_k_outer",
    "grouped",
    "prefetch_addr",
    "prefetch_global_regs",
    "two_stage",
    "async_dma",
    "unroll_k",
)


def _spec(identity) -> Gfx950ConvWgradAotSpec:
    """The packaged instance of ``identity``, as make_conv_wgrad_aot_config
    builds it."""
    if not identity.is_direct:
        return Gfx950ConvWgradAotSpec(
            dtype=identity.dtype_a,
            wave_size=identity.wave_size,
            instance_id=identity.stable_hash(),
            **{name: getattr(identity, name) for name in _IMPLICIT_CARRIED},
            **{name: int(getattr(identity, name)) for name in _IMPLICIT_FLAGS},
        )
    return Gfx950ConvWgradAotSpec(
        dtype=identity.dtype_a,
        wave_size=identity.wave_size,
        instance_id=identity.stable_hash(),
        **_DIRECT_PLACEHOLDERS,
        **aot_wgrad_direct_instance_fields(identity),
    )


def _packaged_helper(identity):
    """A helper as the wgrad enumerate tool ships it: the fold states its
    native ``out``."""
    import dataclasses
    import json

    if identity.algorithm != HELPER_VARIANT_FOLD:
        return identity
    knobs = dict(json.loads(identity.knobs), out=identity.dtype_a)
    return dataclasses.replace(identity, knobs=json.dumps(knobs, sort_keys=True))


@functools.lru_cache(maxsize=1)
def _catalog() -> tuple[Gfx950ConvWgradAotSpec, ...]:
    registered = gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
    specs, helpers = [], {}
    for entry in registered:
        specs.append(_spec(entry.identity))
        for helper in entry.helpers:
            helper = _packaged_helper(helper)
            helpers.setdefault(helper.stable_hash(), _spec(helper))
    return (*specs, *helpers.values())


@pytest.fixture(autouse=True)
def _catalog_flavor(monkeypatch):
    flavors = {
        s.identity.llvm_flavor
        for s in gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
    }
    assert len(flavors) == 1
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavors.pop())


def _problem(n, c, k, hw, y, s=1, p=0, g=1, dtype="fp16"):
    return Gfx950ConvWgradProblem(
        N=n,
        Hi=hw,
        Wi=hw,
        C=c,
        K=k,
        Y=y,
        X=y,
        sH=s,
        sW=s,
        pH=p,
        pW=p,
        groups=g,
        dtype=dtype,
    )


_PROBLEMS = (
    _problem(2, 64, 64, 14, 3, p=1),
    _problem(4, 64, 128, 28, 1, s=2),
    _problem(8, 64, 64, 56, 3, p=1, g=64, dtype="bf16"),
    _problem(8, 32, 32, 56, 3, p=1, g=4),
    _problem(16, 256, 256, 56, 3, p=1, dtype="bf16"),
)


def test_every_catalog_instance_is_packageable():
    specs = _catalog()
    assert any(s.kernel_family == KERNEL_FAMILY_WGRAD_HELPER for s in specs)
    for spec in specs:
        ok, why = supports_gfx950_conv_wgrad_aot(spec)
        assert ok, f"{spec.direct_variant} {spec.instance_id}: {why}"


# What hipkernel:Gfx950ConvWgradAot offers for each of _PROBLEMS, written down
# rather than derived through the adapter's own filter: the candidate count, the
# first and last instance ids in catalog order, and a digest of the whole ordered
# id list. A change to the catalog, an admission rule or the order shows here and
# is re-recorded on purpose.
_EXPECTED_CANDIDATES = (
    (
        135,
        (
            "c9ec28f8cf69eb69d05eccc1e427034e2fa1170e",
            "0c7fef8186464f616f472e6a34bd13205903a5a1",
        ),
        (
            "873ff43049d5b03f745def26f1c3502c640e96c8",
            "136b0358d82e67cfa74b3b078dc6b476793e85ca",
        ),
        "b266bb3ee5ee9248",
    ),
    (
        109,
        (
            "fa01b41ccc8132a39a88a2b7f9f1e2d43c287b61",
            "9a0112945d82e995d741efc2ddeb58a5a6742b5c",
        ),
        (
            "873ff43049d5b03f745def26f1c3502c640e96c8",
            "136b0358d82e67cfa74b3b078dc6b476793e85ca",
        ),
        "d4b60dbfd4e837f5",
    ),
    (
        18,
        (
            "aebc74fe3469b297b49139b35e8a790b8eef3b53",
            "9224051dfdf0723fb9cefdb8f9ddd466dd8c3f97",
        ),
        (
            "1d862ee3ebe4521c688820399cd934c63a3cfcc5",
            "293d7eb9fe9a99da74f80d1c26d11d2bd2e59dee",
        ),
        "df00c66f5c8a172c",
    ),
    (
        114,
        (
            "f2fce11962b58620424ed8eb789113cdda921b14",
            "aaaa8cd3b64bdbc89fe2f33345757bd69434a91e",
        ),
        (
            "873ff43049d5b03f745def26f1c3502c640e96c8",
            "136b0358d82e67cfa74b3b078dc6b476793e85ca",
        ),
        "46cd0b028e686057",
    ),
    (
        135,
        (
            "4478c8d639d51b134f671434b0d3c7d4a80ddeca",
            "48badf86bdd36485b5c0b68d0fa04bff8dc7da67",
        ),
        (
            "2af0e355f8092da075a1698c0b475b19daa2c9f0",
            "9efe28b5b88dbe4b1eb636e6e0a2a6cced830301",
        ),
        "3f8c4d09e24d0ac9",
    ),
)


@pytest.mark.parametrize(
    ("problem", "expected"), list(zip(_PROBLEMS, _EXPECTED_CANDIDATES)), ids=repr
)
def test_runtime_candidates_are_the_serving_instances_in_catalog_order(
    problem, expected
):
    import hashlib

    count, head, tail, digest = expected
    specs = _catalog()
    got = [
        s.instance_id for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, specs)
    ]
    assert len(got) == count
    assert tuple(got[: len(head)]) == head
    assert tuple(got[-len(tail) :]) == tail
    assert hashlib.sha256("\n".join(got).encode()).hexdigest()[:16] == digest
    # Catalog order: the candidates are a subsequence of the catalog.
    order = {s.instance_id: i for i, s in enumerate(specs)}
    assert [order[i] for i in got] == sorted(order[i] for i in got)


def test_helper_fields_name_a_helper_the_catalog_ships():
    specs = _catalog()
    shipped = {
        (s.dtype, s.direct_variant, s.taps, s.reduce_ws_replicas)
        for s in specs
        if s.is_helper
    }
    folded = [s for s in specs if s.is_folded]
    two_stage = [s for s in specs if not s.is_direct and s.two_stage]
    assert folded and two_stage
    for spec in folded:
        fields = gfx950_conv_wgrad_aot_fold_fields(spec)
        assert fields["direct_variant"] == HELPER_VARIANT_FOLD
        assert (spec.dtype, HELPER_VARIANT_FOLD, fields["taps"], 0) in shipped
    for spec in two_stage:
        fields = gfx950_conv_wgrad_aot_reduce_fields(spec)
        assert fields["direct_variant"] == HELPER_VARIANT_WGRAD_REDUCE
        key = (spec.dtype, HELPER_VARIANT_WGRAD_REDUCE, 0)
        assert (*key, fields["reduce_ws_replicas"]) in shipped
    with pytest.raises(ValueError):
        gfx950_conv_wgrad_aot_fold_fields(two_stage[0])
    with pytest.raises(ValueError):
        gfx950_conv_wgrad_aot_reduce_fields(folded[0])


def test_every_plan_step_follows_its_abis_signature():
    """A step's ``values`` are by-value arguments of its ABI's signature, in
    its order."""
    seen = set()
    for problem in _PROBLEMS:
        for spec in _catalog():
            plan, _ = gfx950_conv_wgrad_aot_plan(spec, problem)
            if plan is None:
                continue
            for step in plan.steps:
                names = [
                    a["name"]
                    for a in gfx950_conv_wgrad_aot_step_signature(step.abi, spec.dtype)
                ]
                values = [name for name, _ in step.values]
                # Every value is a signature argument, in signature order.
                assert [n for n in names if n in values] == values, step.abi
                if step.abi not in (ABI_FOLD, ABI_WGRAD_REDUCE):
                    # A conv step passes every argument after the three
                    # operands and their sizes; ws_ptr is bound as a buffer.
                    assert [n for n in names[6:] if n != "ws_ptr"] == values
                seen.add(step.abi)
    assert len(seen) >= 3
    with pytest.raises(ValueError):
        gfx950_conv_wgrad_aot_step_signature("bogus", "fp16")


def test_problem_for_request_is_the_wgrad_graph_contract():
    req = gc.ConvGroupedRequest(
        N=2,
        C=64,
        K=64,
        Hi=28,
        Wi=28,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
        arch="gfx950",
        direction="wgrad",
        G=4,
    )
    problem = gfx950_conv_wgrad_aot_problem_for_request(req)
    assert (problem.N, problem.C, problem.K, problem.groups) == (2, 64, 64, 4)
    assert (problem.Ho, problem.Wo) == (28, 28)
    assert supports_gfx950_conv_wgrad_aot_problem(problem) == (True, "ok")
    assert not supports_gfx950_conv_wgrad_aot_problem(problem, arch="gfx942")[0]
    import dataclasses

    for bad in (
        dataclasses.replace(req, direction="dgrad"),
        dataclasses.replace(req, arch="gfx942"),
        dataclasses.replace(req, dtype="fp32"),
        dataclasses.replace(req, C=63),
    ):
        with pytest.raises(ValueError):
            gfx950_conv_wgrad_aot_problem_for_request(bad)
    with pytest.raises(TypeError):
        gfx950_conv_wgrad_aot_problem_for_request(problem)


def test_disabling_the_16bit_atomic_refuses_only_single_stage_split_k():
    refused = kept_two_stage = 0
    for problem in _PROBLEMS:
        for spec in _catalog():
            if spec.is_direct:
                continue
            allowed, _ = gfx950_conv_wgrad_aot_plan(spec, problem)
            plan, why = gfx950_conv_wgrad_aot_plan(
                spec, problem, allow_16bit_atomic_split_k=False
            )
            atomic_split = spec.split_k != 1 and not spec.two_stage
            if atomic_split:
                assert plan is None
                refused += allowed is not None
                if allowed is not None:
                    assert "16-bit atomic split-K disabled" in why
            else:
                assert (plan is None) == (allowed is None)
                kept_two_stage += plan is not None and bool(spec.two_stage)
    assert refused and kept_two_stage


@pytest.mark.parametrize(
    ("variant", "knob"),
    (
        (HELPER_VARIANT_FOLD, "taps"),
        (HELPER_VARIANT_WGRAD_REDUCE, "reduce_ws_replicas"),
    ),
)
def test_a_helper_with_an_unset_size_knob_is_refused_not_defaulted(variant, knob):
    """taps == 0 and reduce_ws_replicas == 0 size nothing: the preflight refuses
    them, as the native pack does, instead of defaulting the replicas to 8."""
    import dataclasses

    helpers = [s for s in _catalog() if s.is_helper and s.direct_variant == variant]
    assert helpers
    good = helpers[0]
    assert supports_gfx950_conv_wgrad_aot(good)[0]
    bad = dataclasses.replace(good, **{knob: 0})
    ok, why = supports_gfx950_conv_wgrad_aot(bad)
    assert not ok
    assert f"{knob} > 0" in why
    if variant == HELPER_VARIANT_WGRAD_REDUCE:
        with pytest.raises(ValueError):
            bad.reduce_spec()


def test_a_dilated_direct_instance_is_refused():
    import dataclasses

    direct = next(s for s in _catalog() if s.is_direct and not s.is_helper)
    assert supports_gfx950_conv_wgrad_aot(direct)[0]
    for name in ("dilation_h", "dilation_w"):
        ok, why = supports_gfx950_conv_wgrad_aot(
            dataclasses.replace(direct, **{name: 2})
        )
        assert not ok
        assert "dilation" in why


def _request_for(problem, allow):
    return gc.ConvGroupedRequest(
        N=problem.N,
        C=problem.C,
        K=problem.K,
        Hi=problem.Hi,
        Wi=problem.Wi,
        Y=problem.Y,
        X=problem.X,
        pad_h=problem.pH,
        pad_w=problem.pW,
        stride_h=problem.sH,
        stride_w=problem.sW,
        G=problem.groups,
        dtype=problem.dtype,
        arch="gfx950",
        direction="wgrad",
        allow_16bit_atomic_split_k=allow,
    )


@pytest.mark.parametrize("allow", (True, False))
@pytest.mark.parametrize("problem", _PROBLEMS, ids=repr)
def test_dispatcher_and_adapter_admit_the_same_instances(problem, allow):
    """The dispatcher's admitted names are the adapter's candidates, with the
    16-bit atomic opt-out on and off (the request carries the flag into the
    adapter's problem)."""
    req = _request_for(problem, allow)
    adapter_problem = gfx950_conv_wgrad_aot_problem_for_request(req)
    assert adapter_problem.allow_16bit_atomic_split_k is allow
    registered = gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
    # The dispatcher selects the request's dtype before it asks _admits.
    dispatcher = {
        e.identity.stable_hash()
        for e in registered
        if e.identity.dtype_a == problem.dtype and gc._admits(e.identity, req)[0]
    }
    adapter = {
        s.instance_id
        for s in gfx950_conv_wgrad_aot_runtime_candidates(
            adapter_problem, [s for s in _catalog() if not s.is_helper]
        )
    }
    assert dispatcher == adapter
    assert dispatcher
    # The opt-out is the explicit argument too, and the two spellings agree.
    explicit = {
        s.instance_id
        for s in gfx950_conv_wgrad_aot_runtime_candidates(
            problem,
            [s for s in _catalog() if not s.is_helper],
            allow_16bit_atomic_split_k=allow,
        )
    }
    assert explicit == adapter
