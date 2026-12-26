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
* ``allow_16bit_atomic_split_k=False`` (the provider's ``atomic_16bit_split_k=0``
  knob pin) refuses exactly the single-stage split-K instances that would
  otherwise serve.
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
    gfx950_conv_wgrad_aot_split_k,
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
    volumetric = dataclasses.replace(req, Di=8, Z=3, stride_d=1, pad_d=1, dilation_d=1)
    with pytest.raises(ValueError, match="supports 2D convolution only"):
        gfx950_conv_wgrad_aot_problem_for_request(volumetric)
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


def test_both_wgrad_gates_refuse_a_reduce_grid_past_65535(monkeypatch):
    """A wide K passes the reduce kernel's grid y (``ceil(K / tile_m)``) past
    65535 while Stage 1 still fits: N=256, C=1, K=300000, 2x2, 1x1. The
    two-stage instances that serve the shape otherwise are refused by the
    dispatcher's ``_admits`` and by the adapter for that reason, no two-stage
    instance is planned, and the two gates still admit the same set."""
    problem = _problem(256, 1, 300000, 2, 1)
    req = _request_for(problem, True)
    registered = gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
    two_stage = [
        e.identity
        for e in registered
        if e.identity.dtype_a == problem.dtype and e.identity.two_stage
    ]
    assert not any(gc._admits(i, req)[0] for i in two_stage)
    # The reduce-grid check is what refuses them: without it they are admitted.
    with monkeypatch.context() as m:
        m.setattr(gc, "_wgrad_reduce_grid_reason", lambda ident, req: "")
        gated = [i for i in two_stage if gc._admits(i, req)[0]]
    assert gated
    for identity in gated:
        why = gc._admits(identity, req)[1]
        assert why.startswith("wgrad reduce grid: grid y = 75000"), why
    specs = [s for s in _catalog() if not s.is_helper and s.dtype == problem.dtype]
    gated_ids = {i.stable_hash() for i in gated}
    for spec in specs:
        if not spec.two_stage:
            continue
        plan, why = gfx950_conv_wgrad_aot_plan(spec, problem)
        assert plan is None
        if spec.instance_id in gated_ids:
            assert why.startswith("wgrad reduce grid: grid y = 75000"), why
    dispatcher = {
        e.identity.stable_hash()
        for e in registered
        if e.identity.dtype_a == problem.dtype and gc._admits(e.identity, req)[0]
    }
    adapter = {
        s.instance_id for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, specs)
    }
    assert dispatcher == adapter


# Real model-zoo backward-weight shapes: the 2-D NHWC dWeight cases of the
# grouped-conv benchmark list. The large-kernel depthwise ones (31x31, 51x5,
# 5x51) are inside the graph contract but no catalog family bakes their
# filter, so the engine declines them; they are named here so that a catalog
# change that starts (or stops) serving one shows up.
_MODEL_ZOO_UNSERVED = frozenset({"B008", "B009", "B010", "B028"})


def _model_zoo_problems():
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/common/grouped_conv_shapes/bench_cases_conv_bwd.json"
    )
    out = []
    for case in json.loads(path.read_text()):
        if "dWeight" not in case["grads"] or case["op"] != "conv2d":
            continue
        if case["layout"] != "NHWC" or "groups" not in case:
            continue
        if "pad" in case:
            pad = (case["pad"], case["pad"])
        elif case["pads_before"] == case["pads_after"]:
            pad = tuple(case["pads_before"])
        else:
            continue
        for dtype in ("fp16", "bf16"):
            problem = Gfx950ConvWgradProblem(
                N=case["N"],
                Hi=case["H"],
                Wi=case["W"],
                C=case["Cin"],
                K=case["Cout"],
                Y=case["Kh"],
                X=case["Kw"],
                sH=case["stride"],
                sW=case["stride"],
                pH=pad[0],
                pW=pad[1],
                dH=case["dilation"],
                dW=case["dilation"],
                groups=case["groups"],
                dtype=dtype,
            )
            out.append(
                pytest.param(case["case_id"], problem, id=f"{case['case_id']}-{dtype}")
            )
    return out


@pytest.mark.parametrize(("case_id", "problem"), _model_zoo_problems())
def test_model_zoo_wgrad_shapes_are_served_by_a_catalog_instance(case_id, problem):
    """Each model-zoo shape inside the graph contract is served by at least one
    catalog instance of a family the provider ships (not
    ``direct_wgrad_dw_cols``, which its KDPs hold back until the ranker codes
    it), so the engine -- not another one -- answers it; the named exceptions
    are the large-kernel depthwise shapes no family bakes."""
    ok, why = supports_gfx950_conv_wgrad_aot_problem(problem)
    assert ok, f"{case_id}: {why}"
    served = [
        s
        for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, _catalog())
        if s.direct_variant != "direct_wgrad_dw_cols"
    ]
    if case_id in _MODEL_ZOO_UNSERVED:
        assert not served, f"{case_id} is served now: drop it from the exceptions"
    else:
        assert served, f"{case_id} is not served by any shipped catalog instance"


def test_only_value_error_becomes_a_refusal(monkeypatch):
    """gfx950_conv_wgrad_aot_plan turns rocKE's refusal type (ValueError) into
    ``(None, why)`` and lets anything else -- a bug -- propagate."""
    import builders.common.convolution_backward_filter as cbf

    problem = _PROBLEMS[0]
    spec = next(s for s in _catalog() if not s.is_direct and s.dtype == problem.dtype)

    def refuse(*args, **kwargs):
        raise ValueError("refused by the resolver")

    monkeypatch.setattr(cbf, "_implicit_plan", refuse)
    assert cbf.gfx950_conv_wgrad_aot_plan(spec, problem) == (
        None,
        "ValueError: refused by the resolver",
    )

    def crash(*args, **kwargs):
        raise RuntimeError("a bug")

    monkeypatch.setattr(cbf, "_implicit_plan", crash)
    with pytest.raises(RuntimeError, match="a bug"):
        cbf.gfx950_conv_wgrad_aot_plan(spec, problem)


def test_fp32_dw_tiled_plans_diverge_by_design():
    """The documented divergence between the two engines, pinned: for the same
    admitted direct_wgrad_tiled instance at dw16=0, the dispatcher (like the
    AOT sweep's run path) binds the kernel to a zeroed fp32 dW in one launch,
    while the adapter (and the provider pack, whose dW is native 16-bit) runs it
    into an fp32 workspace and casts that into dW with the one-replica reduce
    helper."""
    problem = _PROBLEMS[0]
    req = _request_for(problem, True)
    adapter_problem = gfx950_conv_wgrad_aot_problem_for_request(req)
    by_id = {s.instance_id: s for s in _catalog() if not s.is_helper}
    checked = 0
    for entry in gc.registered_conv_grouped_instances("gfx950", direction="wgrad"):
        ident = entry.identity
        if ident.dtype_a != problem.dtype or ident.algorithm != "direct_wgrad_tiled":
            continue
        spec = by_id[ident.stable_hash()]
        if spec.dw16 or not gc._admits(ident, req)[0]:
            continue
        dispatched = gc.launch_plan_for(req, entry)
        assert len(dispatched.steps) == 1
        assert dict(dispatched.buffer_dtypes) == {"dw": "fp32"}
        assert dispatched.zero_outputs == ("dw",)
        plan, why = gfx950_conv_wgrad_aot_plan(spec, adapter_problem)
        assert plan is not None, why
        assert len(plan.steps) == 2, plan.steps
        assert plan.workspaces, plan
        checked += 1
    assert checked, "no dw16=0 direct_wgrad_tiled instance serves the problem"


def test_plain_direct_wgrad_is_refused_at_the_spec_as_not_yet_implemented():
    """Plain direct_wgrad (no cast-through-workspace plan yet) is refused by
    the spec contract, not only at plan time; the C++ parseAotInstance refuses
    it too."""
    import dataclasses

    tiled = next(
        s
        for s in _catalog()
        if s.is_direct and s.direct_variant == "direct_wgrad_tiled"
    )
    plain = dataclasses.replace(tiled, direct_variant="direct_wgrad")
    ok, why = supports_gfx950_conv_wgrad_aot(plain)
    assert not ok
    assert why.startswith("NOT YET IMPLEMENTED")


def test_a_single_stage_instance_with_an_unset_split_k_is_refused():
    """A single-stage instance bakes the packed-atomic epilogue for split_k -1,
    which the resolver has no degree for: the spec refuses it and the resolver
    raises rather than running it at degree 1 on an unzeroed dW. A two-stage -1
    stays legal."""
    import dataclasses

    from kernels.common.conv_split_k import resolve_wgrad_identity_split_k

    single = next(
        s for s in _catalog() if not s.is_direct and not s.two_stage and s.split_k > 1
    )
    unset = dataclasses.replace(single, split_k=-1)
    ok, why = supports_gfx950_conv_wgrad_aot(unset)
    assert not ok
    assert "split_k" in why
    with pytest.raises(ValueError, match="single-stage"):
        resolve_wgrad_identity_split_k(unset.to_identity(), _PROBLEMS[0].to_problem())
    two_stage = next(s for s in _catalog() if not s.is_direct and s.two_stage)
    auto = dataclasses.replace(two_stage, split_k=-1)
    auto = dataclasses.replace(auto, instance_id=auto.to_identity().stable_hash())
    assert supports_gfx950_conv_wgrad_aot(auto) == (True, "ok")


@pytest.mark.parametrize("value", ("false", 0, 1, "True"))
def test_the_explicit_opt_out_must_be_a_bool(value):
    """The explicit allow_16bit_atomic_split_k of plan/serves/candidates is
    type-checked as the problem's and the request's are: the string 'false' is
    truthy and must not re-enable the packed 16-bit atomic."""
    problem = _PROBLEMS[0]
    spec = next(s for s in _catalog() if not s.is_direct and s.dtype == problem.dtype)
    with pytest.raises(ValueError, match="must be a bool"):
        gfx950_conv_wgrad_aot_plan(spec, problem, allow_16bit_atomic_split_k=value)
    with pytest.raises(ValueError, match="must be a bool"):
        gfx950_conv_wgrad_aot_runtime_candidates(
            problem, [spec], allow_16bit_atomic_split_k=value
        )


@pytest.mark.parametrize(
    "problem",
    (
        _problem(1 << 20, 64, 64, 224, 3, p=1),  # dY and X past 2^31 bytes
        _problem(2, 16384, 16384, 14, 3, p=1),  # fp32 dW past 2^31 bytes
        _problem(2, 65536 * 8, 65536 * 8, 7, 1, g=65536),  # groups past grid z
    ),
    ids=("huge_batch", "huge_filter", "too_many_groups"),
)
def test_the_dispatcher_refuses_what_the_wgrad_abi_cannot_address(problem):
    """The dispatcher's wgrad requests carry the adapter's signed 32-bit ABI
    gate (_problem_error): a shape the adapter refuses is refused by the
    request check, so no instance is admitted for it."""
    error = supports_gfx950_conv_wgrad_aot_problem(problem)
    assert not error[0], error
    req = _request_for(problem, True)
    assert gc._request_errors(req), req
    assert not gc.dispatch_conv_grouped_all(req)


@pytest.mark.parametrize(
    ("problem", "merged"),
    ((_PROBLEMS[3], False), (_PROBLEMS[2], True)),
    ids=("grouped", "group_merged"),
)
def test_the_probe_builds_the_ir_a_served_problem_builds(problem, merged):
    """build_gfx950_conv_wgrad_aot packages an implicit instance on
    _implicit_gemm_probe's stand-in problem (rocKE's _probe_problem), on the
    claim that the binary is shape-generic: a grouped and a group-merged
    instance lower to the same LLVM IR on the probe as on a real problem they
    serve, so a change to the probe that alters the packaged code fails here."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from builders.common.convolution_backward_filter import _implicit_gemm_probe
    from kernels.common.conv_implicit_gemm_wgrad import build_implicit_gemm_conv_wgrad

    spec = next(
        s
        for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, _catalog())
        if not s.is_direct
        and (s.group_merge > 1 if merged else s.grouped == 1 and s.group_merge == 1)
    )

    def ir(conv_problem):
        import dataclasses

        kernel = build_implicit_gemm_conv_wgrad(
            spec.to_instance_spec(conv_problem), arch="gfx950"
        )
        # The name spells the problem; the code under it must not.
        kernel = dataclasses.replace(kernel, name=spec.kernel_symbol_prefix())
        return lower_kernel_to_llvm(kernel, arch="gfx950")

    assert ir(_implicit_gemm_probe(spec)) == ir(problem.to_problem())


_MISTYPED_IMPLICIT = (
    ("split_k", "2"),
    ("split_k", 2.0),
    ("split_k", True),
    ("group_merge", True),
    ("group_merge", 1.0),
    ("ws_replicas", True),
    ("ws_replicas", -1),
    ("lds_k_outer", True),
    ("lds_k_pad", -1),
    ("vector_size_a", 8.0),
    ("vector_size_b", True),
    ("vector_size_c", "2"),
)


@pytest.mark.parametrize(
    ("field", "value"),
    _MISTYPED_IMPLICIT,
    ids=[f"{f}={v!r}" for f, v in _MISTYPED_IMPLICIT],
)
def test_a_mistyped_implicit_field_is_refused_not_raised(field, value):
    """supports_gfx950_conv_wgrad_aot answers ``(False, reason)`` for a
    non-int or negative implicit-GEMM integer field (the C++ parser reads each
    with a typed intField): no ``TypeError`` out of the predicate, and no bool
    or float admitted as the int it compares equal to."""
    import dataclasses

    two_stage = next(s for s in _catalog() if not s.is_direct and s.two_stage)
    assert supports_gfx950_conv_wgrad_aot(two_stage) == (True, "ok")
    ok, why = supports_gfx950_conv_wgrad_aot(
        dataclasses.replace(two_stage, **{field: value})
    )
    assert not ok and field in why, why


_MISTYPED_DIRECT = (
    (HELPER_VARIANT_FOLD, "wave_size", 64.0),
    (HELPER_VARIANT_FOLD, "wave_size", True),
    (HELPER_VARIANT_FOLD, "filter_h", False),
    (HELPER_VARIANT_FOLD, "filter_h", 0.0),
    (HELPER_VARIANT_WGRAD_REDUCE, "wave_size", 64.0),
    (HELPER_VARIANT_WGRAD_REDUCE, "filter_h", 0.0),
    (HELPER_VARIANT_WGRAD_REDUCE, "cpg", False),
    ("direct_wgrad_tiled", "wave_size", 64.0),
)


@pytest.mark.parametrize(
    ("variant", "field", "value"),
    _MISTYPED_DIRECT,
    ids=[f"{v}-{f}={x!r}" for v, f, x in _MISTYPED_DIRECT],
)
def test_a_mistyped_direct_or_helper_field_is_refused(variant, field, value):
    """A bool or float that compares equal to the int the contract wants
    (``wave_size=64.0``, a helper's ``filter_h=False`` or ``0.0``) is refused
    by supports_gfx950_conv_wgrad_aot, as the C++ intField refuses it, on
    direct instances and on both helpers."""
    import dataclasses

    spec = next(s for s in _catalog() if s.is_direct and s.direct_variant == variant)
    assert supports_gfx950_conv_wgrad_aot(spec) == (True, "ok")
    ok, why = supports_gfx950_conv_wgrad_aot(
        dataclasses.replace(spec, **{field: value})
    )
    assert not ok and field in why, why


@pytest.mark.parametrize(
    ("changes", "reason"),
    (
        (dict(async_dma=1), "NOT YET IMPLEMENTED: async_dma"),
        (dict(vector_size_c=0), "NOT YET IMPLEMENTED: a single-stage split-K"),
        (dict(epilogue="default"), "needs the cshuffle epilogue"),
    ),
    ids=("async_dma", "unstated_store_width", "default_epilogue"),
)
def test_the_spec_refuses_what_the_native_pack_refuses(changes, reason):
    """Single-stage split-K instances the C++ parseAotInstance / implicitAdmits
    never serve are refused by the spec too, so the builder never packages a
    kernel the engine drops: async_dma (not modelled by the native plan), an
    unstated vector_size_c (no default store width in the pack) and a
    non-cshuffle epilogue (no packed 16-bit atomic)."""
    import dataclasses

    single = next(
        s for s in _catalog() if not s.is_direct and not s.two_stage and s.split_k > 1
    )
    assert supports_gfx950_conv_wgrad_aot(single) == (True, "ok")
    ok, why = supports_gfx950_conv_wgrad_aot(dataclasses.replace(single, **changes))
    assert not ok and reason in why, why


def test_the_builder_raises_on_a_refused_spec():
    """build_gfx950_conv_wgrad_aot runs the spec contract before building: a
    two-stage instance at split_k 1 and a plain direct_wgrad instance raise
    rather than package a binary."""
    import dataclasses

    from builders.common.convolution_backward_filter import (
        build_gfx950_conv_wgrad_aot,
    )

    two_stage = next(s for s in _catalog() if not s.is_direct and s.two_stage)
    tiled = next(
        s
        for s in _catalog()
        if s.is_direct and s.direct_variant == "direct_wgrad_tiled"
    )
    for refused, match in (
        (dataclasses.replace(two_stage, split_k=1), "two_stage=1 requires split_k"),
        (
            dataclasses.replace(tiled, direct_variant="direct_wgrad"),
            "NOT YET IMPLEMENTED",
        ),
    ):
        with pytest.raises(ValueError, match="invalid packaged AOT wgrad instance"):
            build_gfx950_conv_wgrad_aot(refused)
        assert match in supports_gfx950_conv_wgrad_aot(refused)[1]


_MALFORMED = (
    ("stride_h", "sH", 2.0),
    ("dilation_h", "dH", 1.5),
    ("stride_w", "sW", "1"),
    ("N", "N", 8.7),
    ("G", "groups", True),
    ("pad_h", "pH", 1.0),
)


@pytest.mark.parametrize(
    ("req_field", "problem_field", "value"),
    _MALFORMED,
    ids=[f"{r}={v!r}" for r, _, v in _MALFORMED],
)
def test_both_wgrad_gates_refuse_a_non_int_extent(req_field, problem_field, value):
    """The dispatcher's wgrad gate and the adapter's _problem_error are one
    copy (kernels.common.conv_wgrad_abi): a float, string or bool extent is
    refused by both, never coerced by int() into a shape the dispatcher then
    admits and truncates."""
    import dataclasses

    req = dataclasses.replace(_request_for(_PROBLEMS[0], True), **{req_field: value})
    assert gc._request_errors(req), req
    assert not gc.dispatch_conv_grouped_all(req)
    problem = dataclasses.replace(_PROBLEMS[0], **{problem_field: value})
    ok, why = supports_gfx950_conv_wgrad_aot_problem(problem)
    assert not ok and why, why


@pytest.mark.parametrize("field", ("Hi", "stride_h", "G"))
@pytest.mark.parametrize("int_first", (True, False), ids=("int_first", "float_first"))
def test_the_wgrad_type_gate_is_not_served_from_the_cache(field, int_first):
    """A frozen request hashes and compares ``Hi=28.0`` equal to ``Hi=28``:
    the cached request check is keyed by field type too, so whichever of the
    two is checked first, the int one is admitted and the float one refused."""
    import dataclasses

    gc._request_errors_typed.cache_clear()
    good = _request_for(_PROBLEMS[0], True)
    bad = dataclasses.replace(good, **{field: float(getattr(good, field))})
    assert bad == good and hash(bad) == hash(good)
    order = (good, bad) if int_first else (bad, good)
    verdicts = {id(req): gc._request_errors(req) for req in order}
    assert verdicts[id(good)] == ()
    assert any("int" in e for e in verdicts[id(bad)]), verdicts[id(bad)]


_I32 = (1 << 31) - 1
_ABI_BASE = dict(
    N=1, Hi=8, Wi=8, C=8, K=8, Y=3, X=3, sH=1, sW=1, pH=1, pW=1, dH=1, dW=1, groups=1
)
#: One row per wgrad_abi_errors branch: (message fragment, at the limit,
#: past it). The at-limit shape must not raise that branch's message (it may
#: fail a later one: an i32-wide extent overflows the byte counts), the
#: past-limit one must.
_ABI_BRANCHES = (
    ("N must be", dict(N=1), dict(N=0)),
    ("Hi must be", dict(Hi=_I32, pH=0), dict(Hi=_I32 + 1)),
    ("sH must be", dict(sH=_I32), dict(sH=0)),
    ("sW must be", dict(sW=_I32), dict(sW=_I32 + 1)),
    ("dilation_h must be", dict(dH=1), dict(dH=0)),
    ("dilation_w must be", dict(dW=_I32, X=1), dict(dW=_I32 + 1, X=1)),
    ("pH must be", dict(pH=0), dict(pH=-1)),
    ("pW must be", dict(pW=_I32), dict(pW=_I32 + 1)),
    ("groups must be", dict(groups=65535, C=65535, K=65535), dict(groups=65536)),
    ("C=12 is not divisible", dict(C=16, groups=8), dict(C=12, groups=8)),
    ("K=12 is not divisible", dict(K=16, groups=8), dict(K=12, groups=8)),
    ("padded height", dict(Hi=_I32 - 2, pH=1), dict(Hi=_I32 - 1, pH=1)),
    ("padded width", dict(Wi=_I32 - 2, pW=1), dict(Wi=_I32 - 1, pW=1)),
    ("effective filter height", dict(Y=2, dH=_I32 - 1), dict(Y=2, dH=_I32)),
    ("effective filter width", dict(X=3, dW=_I32 // 2), dict(X=3, dW=_I32 // 2 + 1)),
    ("nonpositive output", dict(Hi=3, Y=3, pH=0), dict(Hi=2, Y=3, pH=0)),
    (
        "dY byte count",
        dict(N=1 << 21, Hi=1, Wi=1, Y=1, X=1, pH=0, pW=0, K=511),
        dict(N=1 << 21, Hi=1, Wi=1, Y=1, X=1, pH=0, pW=0, K=512),
    ),
    (
        "X byte count",
        dict(N=1 << 21, Hi=1, Wi=1, Y=1, X=1, pH=0, pW=0, C=511),
        dict(N=1 << 21, Hi=1, Wi=1, Y=1, X=1, pH=0, pW=0, C=512),
    ),
    (
        "dW byte count",
        dict(K=1 << 14, C=(1 << 15) - 1, Y=1, X=1, pH=0, pW=0),
        dict(K=1 << 14, C=1 << 15, Y=1, X=1, pH=0, pW=0),
    ),
)
# Every extent, stride and dilation of wgrad_abi_errors' shared positive-i32
# loop, at both ends: 1 admitted and 0 refused, INT32_MAX admitted and one
# past it refused.
_ABI_LABELS = {"dH": "dilation_h", "dW": "dilation_w"}
_ABI_BRANCHES += tuple(
    (f"{_ABI_LABELS.get(name, name)} must be", {name: at}, {name: past})
    for name in ("N", "Hi", "Wi", "C", "K", "Y", "X", "sH", "sW", "dH", "dW")
    for at, past in ((1, 0), (_I32, _I32 + 1))
)


@pytest.mark.parametrize(
    ("fragment", "at_limit", "past_limit"),
    _ABI_BRANCHES,
    ids=[f"{b[0]}:{b[2]}" for b in _ABI_BRANCHES],
)
def test_each_wgrad_abi_bound_admits_its_limit_and_refuses_past_it(
    fragment, at_limit, past_limit
):
    """wgrad_abi_errors, the one copy of the bounds both wgrad gates apply,
    per branch: the limit itself does not raise the branch's refusal and one
    step past it does (padding past i32 or negative, stride and dilation 0 or
    past i32, padded and effective-filter extents past i32, a nonpositive
    output, channels off a multiple of groups, the grid-z groups cap and the
    dY / X / dW byte counts)."""
    from kernels.common.conv_wgrad_abi import wgrad_abi_errors

    def errors(changes):
        return " | ".join(wgrad_abi_errors(**{**_ABI_BASE, **changes}))

    assert wgrad_abi_errors(**_ABI_BASE) == []
    assert fragment not in errors(at_limit), errors(at_limit)
    assert fragment in errors(past_limit), errors(past_limit)


@pytest.mark.parametrize("axis", ("height", "width"))
def test_a_padded_extent_just_below_the_effective_filter_is_refused(axis):
    """The padded extent one short of the effective filter, with stride 2:
    Python's flooring ``//`` gives 0 output rows and refuses it, where a
    truncating ``(Hi + 2*pH - eff) / sH + 1`` would give 1 and admit it. The
    native deriveGeometry checks ``padded >= eff`` before dividing
    (``TestGfx950ConvWgradGeometry.PaddedExtentBelowTheFilterIsRefusedPerAxis``
    pins the same rows)."""
    from kernels.common.conv_wgrad_abi import wgrad_abi_errors

    side = {"height": dict(Hi=2, Y=3, sH=2), "width": dict(Wi=2, X=3, sW=2)}[axis]
    below = {**_ABI_BASE, "pH": 0, "pW": 0, **side}
    assert "nonpositive output" in " | ".join(wgrad_abi_errors(**below))
    at = {**below, "Hi" if axis == "height" else "Wi": 3}
    assert wgrad_abi_errors(**at) == []


def _admitted(problem, direct):
    req = _request_for(problem, True)
    for entry in gc.registered_conv_grouped_instances("gfx950", direction="wgrad"):
        if entry.identity.is_direct is direct and gc._admits(entry.identity, req)[0]:
            return entry.identity, req
    raise AssertionError(f"no {'direct' if direct else 'implicit'} instance")


def test_dispatcher_refuses_a_direct_wgrad_grid_past_the_launch_limits(monkeypatch):
    """The dispatcher's direct-wgrad admission applies the adapter's and the
    C++ gridFits launch limits (grid y/z 65535): a direct grid past them is
    refused at admission, not at launch.

    Defence in depth, not a reachable input: a request large enough to reach
    this limit is refused first by the signed 32-bit ABI gate
    (test_each_wgrad_abi_bound_admits_its_limit_and_refuses_past_it pins its
    limits), so the value is patched in below that gate."""
    identity, req = _admitted(_PROBLEMS[2], direct=True)
    monkeypatch.setattr(gc, "direct_geometry", lambda spec: ((1, 65536, 1), (64, 1, 1)))
    assert gc._admits(identity, req) == (False, "grid y = 65536 exceeds 65535")


def test_dispatcher_refuses_an_implicit_wgrad_grid_past_the_launch_limits(
    monkeypatch,
):
    """The dispatcher's implicit-GEMM wgrad admission applies the launch
    limits to the Stage 1 grid: grid z past 65535 is refused at admission.

    Defence in depth, not a reachable input: through the shipped path grid z
    cannot pass 65535 (groups is capped at 65535 and the split-K resolver
    clamps the degree to the z budget), so the grid is patched below the gate
    (test_each_wgrad_abi_bound_admits_its_limit_and_refuses_past_it pins the
    groups cap)."""
    identity, req = _admitted(_PROBLEMS[0], direct=False)
    monkeypatch.setattr(gc, "_wgrad_implicit_grid", lambda ident, r: (1, 1, 65536))
    assert gc._admits(identity, req) == (False, "grid z = 65536 exceeds 65535")


def test_both_wgrad_gates_refuse_a_fold_workspace_past_i32(monkeypatch):
    """A folded direct family's partial-slot scratch is addressed through
    the i32 ws_bytes kernarg: the dispatcher's admission and the adapter's
    plan refuse a workspace past it, as the C++ directPlan does.

    Defence in depth, not a reachable input: a request large enough to reach
    this limit is refused first by the signed 32-bit ABI gate
    (test_each_wgrad_abi_bound_admits_its_limit_and_refuses_past_it pins its
    limits), so the value is patched in below that gate."""
    from kernels.conv import direct_variants as dv
    from kernels.conv.direct_variants import DIRECT_WGRAD_FOLDED

    problem = _PROBLEMS[2]
    req = _request_for(problem, True)
    folded = next(
        e.identity
        for e in gc.registered_conv_grouped_instances("gfx950", direction="wgrad")
        if e.identity.algorithm in DIRECT_WGRAD_FOLDED
        and gc._admits(e.identity, req)[0]
    )
    spec = next(
        s
        for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, _catalog())
        if s.is_direct and s.is_folded
    )
    assert gfx950_conv_wgrad_aot_plan(spec, problem)[0] is not None

    class _Huge:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def workspace_bytes(self):
            return 1 << 31

    real_launch, real_spec = gc._direct_launch_spec, dv.direct_spec_for_problem
    monkeypatch.setattr(
        gc,
        "_direct_launch_spec",
        lambda ident, r: (_Huge(real_launch(ident, r)[0]), "ok"),
    )
    monkeypatch.setattr(
        dv,
        "direct_spec_for_problem",
        lambda *a, **k: (_Huge(real_spec(*a, **k)[0]), "ok"),
    )
    why = "the fold workspace exceeds the signed 32-bit ws_bytes kernarg"
    assert gc._admits(folded, req) == (False, why)
    assert gfx950_conv_wgrad_aot_plan(spec, problem) == (None, why)


@pytest.mark.parametrize(
    "args",
    ((4, 4, 0, 1, 1), (4, 4, 4, 0, 1), (4, 4, 4, 1, 0), (4, 4, 6, 4, 1)),
    ids=("groups0", "merge0", "split0", "merge_not_dividing"),
)
def test_wgrad_launch_grid_refuses_rather_than_rewrites(args):
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_launch_grid

    with pytest.raises(ValueError, match="wgrad launch grid"):
        wgrad_launch_grid(*args)


def test_the_provider_held_families_diverge_from_the_dispatcher_by_design():
    """The documented divergence the hold-back makes, pinned: rocKE's
    dispatcher registers and serves direct_wgrad_dw_cols (its gfx950 list
    keeps it), while the provider's KDPs drop PROVIDER_HELD_DIRECT_VARIANTS
    until a ranker codes them. On the 11x11 "same" depthwise shape only
    dw_cols serves, so the dispatcher picks it and the provider has no
    candidate. Re-shipping the family (dropping it from the set) or a new
    family that serves this shape changes this test on purpose."""
    from builders.common.convolution_backward_filter import (
        DIRECT_VARIANT_WGRAD_DW_COLS,
        PROVIDER_HELD_DIRECT_VARIANTS,
    )

    assert PROVIDER_HELD_DIRECT_VARIANTS == {DIRECT_VARIANT_WGRAD_DW_COLS}
    problem = Gfx950ConvWgradProblem(
        N=8, Hi=224, Wi=224, C=3, K=3, Y=11, X=11, sH=1, sW=1, pH=5, pW=5, groups=3
    )
    req = _request_for(problem, True)
    assert gc.dispatch_conv_grouped(req).spec.algorithm == DIRECT_VARIANT_WGRAD_DW_COLS
    candidates = gfx950_conv_wgrad_aot_runtime_candidates(problem, _catalog())
    assert candidates
    shipped = [
        s for s in candidates if s.direct_variant not in PROVIDER_HELD_DIRECT_VARIANTS
    ]
    assert shipped == []


@pytest.mark.parametrize("value", ("0", 3, True))
def test_a_spec_outside_its_contract_gets_no_plan(value):
    """gfx950_conv_wgrad_aot_plan validates the instance before planning it:
    a spec supports_gfx950_conv_wgrad_aot refuses (a string or out-of-domain
    flag that a truthiness test would read as set) is refused, not planned."""
    import dataclasses

    problem = _PROBLEMS[0]
    spec = next(
        s
        for s in gfx950_conv_wgrad_aot_runtime_candidates(problem, _catalog())
        if not s.is_direct and s.dtype == problem.dtype
    )
    assert gfx950_conv_wgrad_aot_plan(spec, problem)[0] is not None
    bad = dataclasses.replace(spec, two_stage=value)
    plan, why = gfx950_conv_wgrad_aot_plan(bad, problem)
    assert (plan, why) == (None, "unsupported instance: two_stage must be 0, 1 or 2")


@pytest.mark.parametrize(
    "field, value",
    (("two_stage", "0"), ("two_stage", 3), ("async_dma", True), ("grouped", "1")),
)
def test_a_spec_outside_its_flag_domain_builds_no_identity(field, value):
    """A flag is coerced with ``bool()`` on the way to a KernelIdentity, so
    ``two_stage='0'`` would name an enabled two-stage instance (a different hash
    and ABI) if it were not refused first: ``to_identity``, ``to_instance_spec``
    and the split-K resolver, which reach it without ``supports``, raise."""
    import dataclasses

    spec = next(s for s in _catalog() if not s.is_direct and s.two_stage)
    bad = dataclasses.replace(spec, **{field: value})
    assert not supports_gfx950_conv_wgrad_aot(bad)[0]
    # two_stage 2 is the ws-store form, so its domain is 0..2.
    domain = "0, 1 or 2" if field == "two_stage" else "0 or 1"
    with pytest.raises(ValueError, match=f"{field} must be {domain}"):
        bad.to_identity()
    with pytest.raises(ValueError, match=f"{field} must be {domain}"):
        bad.to_instance_spec(_PROBLEMS[0].to_problem())
    with pytest.raises(ValueError, match=f"{field} must be {domain}"):
        gfx950_conv_wgrad_aot_split_k(bad, _PROBLEMS[0])


def test_a_reduce_identity_without_dtype_d_is_not_packaged_as_native_width():
    """A Stage 2 identity states ``dtype_d`` only where it leaves fp32, so one
    for a 16-bit instance that omits it spells an fp32 fold: its store would be
    twice the width of the native dW the engine allocates. Packaging refuses it
    (the knob must equal the identity's own dtype) rather than building it, and
    the fp32 spelling stays valid only for an fp32 identity."""
    import dataclasses
    import json

    reduce_spec = next(
        s
        for s in _catalog()
        if s.is_helper and s.direct_variant == HELPER_VARIANT_WGRAD_REDUCE
    )
    identity = reduce_spec.to_identity()
    knobs = json.loads(identity.knobs)
    assert knobs["dtype_d"] == identity.dtype_a != "fp32"
    del knobs["dtype_d"]
    bad = dataclasses.replace(identity, knobs=json.dumps(knobs, sort_keys=True))
    with pytest.raises(ValueError, match="does not match the instance's own dtype"):
        aot_wgrad_direct_instance_fields(bad)
