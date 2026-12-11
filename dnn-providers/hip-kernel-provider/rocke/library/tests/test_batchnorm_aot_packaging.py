# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests for the shape-generic AOT batchnorm instances
(hipkernel:Gfx950BatchnormInferAot, hipkernel:Gfx950BatchnormFwdTrainAot and
hipkernel:Gfx950BatchnormBwdAot).

An instance is one compiled kernel of rocKE's batchnorm family; these tests hold the
adapter (``builders/common/batchnorm.py``) to the dispatcher it is built on, over each
engine's registered list (``dispatch/batchnorm_instances/<arch>_batchnorm_<op>.json``):

* the lists are well formed (sorted set, every record supported, helper closure, ids
  unique, ABI version and LLVM flavor the adapter's);
* an instance's label is the name the dispatcher's own candidate gives the kernel, and the
  built kernel takes the arguments the plan binds, in order;
* the plan serves exactly what rocKE's candidates admit, and is rocKE's own launch: the
  grids, geometry arguments and workspace of the benchmark launch helpers;
* the engine contract's refusals state their reasons.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import fields, replace

import pytest
from builders.common import batchnorm as bn
from dispatch import batchnorm_instances as lists
from rocke.dispatch.families import batchnorm as dsp
from rocke.instances.common import batchnorm2d as bn2d
from rocke.instances.common import batchnorm2d_ro as ro

ARCH = "gfx950"
OPS = bn.OPS
_COUNTS = {"infer": 61, "fwd_train": 372, "bwd": 489}
_HELPERS = {"infer": 0, "fwd_train": 32, "bwd": 152}


@pytest.fixture(scope="module", params=OPS)
def op(request):
    return request.param


@pytest.fixture(scope="module")
def specs(op):
    return bn.registered_batchnorm_aot_specs(op, ARCH)


def _problem(op, **kw):
    base = dict(
        op=op,
        layout="NCHW",
        n=8,
        c=64,
        h=14,
        w=14,
        dtype="fp16",
        out_dtype="same",
        stat_form="var_eps",
        running=False,
        saved=True,
    )
    base.update(kw)
    return bn.BatchnormAotProblem(**base)


# ---------------------------------------------------------------------------
# The registered lists
# ---------------------------------------------------------------------------


def test_lists_hold_the_pinned_instances(op, specs):
    """The counts of the shipped catalogs; a change here is a decision."""
    assert len(specs) == _COUNTS[op]
    assert sum(s.helper for s in specs) == _HELPERS[op]


def test_lists_are_canonical_sorted_sets(op):
    path = lists.instance_list_path(ARCH, op)
    lst = lists.load_instance_list(path)
    assert path.read_text(encoding="utf-8") == lists.format_instance_list(lst)
    keys = [(r["dtype"], r["label"]) for r in lst.records]
    assert keys == sorted(keys)
    assert (lst.arch, lst.op) == (ARCH, op)


def test_lists_state_the_adapter_constants(op):
    lst = lists.load_instance_list(lists.instance_list_path(ARCH, op))
    assert lst.abi_version == dsp.BATCHNORM_ABI_VERSION
    assert lst.llvm_flavor == bn.TARGETS[ARCH].llvm_flavor
    assert lst.llvm_flavor == lists.DEFAULT_LLVM_FLAVORS[ARCH]


def test_flavor_is_the_conv_dispatchers():
    from dispatch.grouped_convolution import DEFAULT_LLVM_FLAVORS

    assert lists.DEFAULT_LLVM_FLAVORS[ARCH] == DEFAULT_LLVM_FLAVORS[ARCH]


def test_every_instance_is_supported_and_unique(op, specs):
    for spec in specs:
        ok, why = bn.supports_batchnorm_aot(spec)
        assert ok, (spec.label, why)
    assert len({s.instance_id for s in specs}) == len(specs)
    assert len({(s.dtype, s.label) for s in specs}) == len(specs)


def test_every_primary_instance_lists_its_helpers(op, specs):
    labels = {(s.dtype, s.label, s.out_dtype) for s in specs}
    for spec in specs:
        if spec.helper:
            continue
        for helper in bn.helper_specs(spec):
            assert (helper.dtype, helper.label, helper.out_dtype) in labels, (
                spec.label,
                helper.label,
            )
            assert helper.helper == 1


def test_every_helper_is_launched_by_a_listed_primary(op, specs):
    used = {h.label for s in specs if not s.helper for h in bn.helper_specs(s)}
    assert {s.label for s in specs if s.helper} <= used


def test_spec_record_round_trip(op, specs):
    for spec in specs:
        record = bn.spec_to_record(spec)
        assert bn.spec_from_record(op, ARCH, record) == spec


def test_records_with_a_wrong_label_are_refused(op, specs):
    record = dict(bn.spec_to_record(specs[0]), label="rocke_batchnorm2d_other")
    with pytest.raises(ValueError, match="record names"):
        bn.spec_from_record(op, ARCH, record)


def test_engine_names_and_builders(op):
    names = {
        "infer": "hipkernel:Gfx950BatchnormInferAot",
        "fwd_train": "hipkernel:Gfx950BatchnormFwdTrainAot",
        "bwd": "hipkernel:Gfx950BatchnormBwdAot",
    }
    cls = bn.SPEC_CLASSES[op][ARCH]
    assert cls.engine() == names[op] == bn.TARGETS[ARCH].engine(op)
    assert (cls.ARCH, cls.OP) == (ARCH, op)
    builder = getattr(bn, f"build_gfx950_batchnorm_{op}_aot")
    import inspect

    assert (
        inspect.signature(builder).parameters["spec"].annotation is not inspect._empty
    )
    assert callable(getattr(bn, f"supports_gfx950_batchnorm_{op}_aot"))


def test_spec_fields_are_ints_and_strings():
    spec = bn.registered_batchnorm_aot_specs("infer", ARCH)[0]
    assert tuple(f.name for f in fields(spec)) == bn.SPEC_ORDER
    for name in bn.SPEC_ORDER:
        assert type(getattr(spec, name)) in (int, str), name


def test_instance_universe_contains_every_registered_instance(op, specs):
    universe = {s.instance_id for s in bn.enumerate_specs(op, ARCH)}
    assert {s.instance_id for s in specs} <= universe


def test_other_engines_specs_are_refused():
    infer = bn.registered_batchnorm_aot_specs("infer", ARCH)[0]
    ok, why = bn.supports_gfx950_batchnorm_bwd_aot(infer)
    assert not ok and "belongs to the infer engine" in why
    ok, why = bn.supports_batchnorm_aot(infer, arch="gfx942")
    assert not ok and "requires arch=gfx950" in why


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(dtype="fp64"), "fp16, bf16 or fp32 only"),
        (dict(out_dtype="fp16"), "out_dtype must be one of"),
        (dict(layout="NHWC"), "layout does not match"),
        (dict(wave_size=32), "wave_size must be 64"),
        (dict(instance_id="x" * 40), "SHA-1 hex"),
        (dict(unroll=2), "do not take unroll"),
        (dict(helper=1), "helper must be 1 exactly"),
        (dict(block_size=1000), None),
    ],
)
def test_supports_names_its_refusals(change, reason):
    spec = next(
        s
        for s in bn.registered_batchnorm_aot_specs("infer", ARCH)
        if s.kernel_family == "dyn" and s.dtype == "fp16"
    )
    ok, why = bn.supports_batchnorm_aot(replace(spec, **change))
    assert not ok
    if reason:
        assert reason in why


def test_instance_ids_are_stable():
    """The id is a function of arch, op, flavor, ABI and label; a change is an ABI event."""
    spec = bn.make_spec(
        "infer",
        ARCH,
        dtype="fp16",
        kernel_family="dyn",
        mode="infer",
        block_size=512,
        vec=8,
        channels_per_block=2,
        n_groups=1,
    )
    assert spec.label == "rocke_batchnorm2d_fwd_f16_b512_v8_cpb2_dyn"
    import hashlib

    text = f"gfx950|infer|llvm22|{dsp.BATCHNORM_ABI_VERSION}|{spec.label}"
    assert spec.instance_id == hashlib.sha1(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Kernel identity
# ---------------------------------------------------------------------------


def _dispatcher_name(spec) -> str:
    """The kernel name rocKE's own candidate gives ``spec``'s kernel."""
    fam, role = spec.kernel_family, spec.role
    dt = "fp16" if spec.dtype == "fp16" else spec.dtype
    out = "f32" if spec.out_dtype == "fp32" else ""
    cand = spec.candidate()
    if fam in ("dyn", "flat", "bwd"):
        # a request the candidate admits (the flat kernels split on H * W % vec; a
        # register-cached backward kernel holds the channel; a fused-statistics one serves
        # the backward without saved statistics)
        h, w = (1, spec.vec + 1) if fam == "flat" and not spec.aligned else (16, 16)
        n = 8 * max(spec.n_groups, 1)
        if spec.reg_chunks:
            n, h, w = 1, 1, spec.vec
        req = bn._request(
            bn.BatchnormAotProblem(
                {"infer": "infer", "train": "fwd_train", "bwd": "bwd"}[spec.mode],
                "NCHW",
                n,
                8 * max(spec.channels_per_block, 1),
                h,
                w,
                spec.dtype,
                spec.out_dtype,
                saved=not spec.recompute_stats,
            ),
            ARCH,
        )
        return cand.select_spec(req).kernel_name()
    if fam == "split":
        return cand.spec(dt, ARCH, out).kernel_name(role)
    if fam == "nhwc":
        return cand.spec(dt, ARCH, out).kernel_name(role)
    if fam == "mcw":
        return cand.spec(dt, ARCH, out).kernel_name()
    return cand.spec(dt, ARCH, out).kernel_name(spec.mode)


def test_labels_are_the_dispatchers_kernel_names(op, specs):
    for spec in specs:
        assert spec.candidate() is not None, spec.label
        assert _dispatcher_name(spec) == spec.label, spec.label


def _kind_representatives(specs):
    seen = {}
    for spec in specs:
        key = (
            spec.kernel_family,
            spec.mode,
            spec.role,
            spec.dtype,
            spec.out_dtype,
            bool(spec.reg_chunks),
            spec.recompute_stats,
        )
        seen.setdefault(key, spec)
    return list(seen.values())


def test_built_kernels_take_the_planned_arguments(op, specs):
    for spec in _kind_representatives(specs):
        names = bn.kernel_arg_names(spec)
        assert names == bn.arg_order(spec), spec.label
        kernel = bn._construct(spec)
        assert kernel.name == spec.label


def test_arg_order_covers_every_kind(op, specs):
    kinds = {(s.kernel_family, s.mode, s.role) for s in specs}
    assert kinds <= set(bn.ARG_ORDER)


def test_flat_and_helper_kinds_by_engine():
    assert {k for k in bn._INFER_PRIMARY} == {
        ("dyn", "infer", "main"),
        ("flat", "infer", "main"),
        ("nhwc", "infer", "infer"),
    }
    for op in OPS:
        assert set(bn._PRIMARY_KINDS[op]).isdisjoint(bn._HELPER_KINDS[op])


# ---------------------------------------------------------------------------
# Problems and refusals
# ---------------------------------------------------------------------------


def test_fold_spatial():
    assert bn.fold_spatial((28,)) == (1, 28)
    assert bn.fold_spatial((7, 9)) == (7, 9)
    assert bn.fold_spatial((4, 7, 9)) == (28, 9)
    with pytest.raises(ValueError):
        bn.fold_spatial(())


@pytest.mark.parametrize(
    "kw, reason",
    [
        (dict(op="train"), "op must be one of"),
        (dict(layout="CHWN"), "layout must be one of"),
        (dict(dtype="fp64"), "unsupported dtype"),
        (dict(out_dtype="fp16"), "out_dtype must be one of"),
        (dict(dtype="fp32", out_dtype="fp32"), "upcast"),
        (dict(stat_form="inv_std"), "stat_form"),
        (
            dict(op="fwd_train", stat_form="inv_var"),
            "stat_form applies to inference only",
        ),
        (dict(running=True), "running statistics belong to forward training"),
        (dict(n=0), "n must be positive"),
        (
            dict(n=2**20, c=2**9, h=2**5, w=2**5),
            "n*c*h*w 549755813888 > 2**31-1; i32 addressing would wrap",
        ),
        (dict(op="fwd_train", n=1, h=1, w=1), "N * spatial > 1"),
    ],
)
def test_problem_refusals(kw, reason):
    problem = _problem(kw.pop("op", "infer"), **kw)
    assert reason in bn.problem_refusal(problem, ARCH)


def test_no_refusal_for_the_contract():
    for op in OPS:
        assert bn.problem_refusal(_problem(op), ARCH) == ""
    # backward and inference accept one value per channel
    assert bn.problem_refusal(_problem("bwd", n=1, h=1, w=1), ARCH) == ""
    assert bn.problem_refusal(_problem("infer", n=1, h=1, w=1), ARCH) == ""
    for dtype in ("fp16", "bf16"):
        assert (
            bn.problem_refusal(_problem("infer", dtype=dtype, out_dtype="fp32"), ARCH)
            == ""
        )


def test_refused_problems_get_no_plan(op, specs):
    spec = next(s for s in specs if not s.helper)
    plan, why = bn.batchnorm_aot_plan(
        spec, _problem(op, dtype=spec.dtype, n=2**20, c=2**9, h=2**5, w=2**5)
    )
    assert plan is None and "> 2**31-1; i32 addressing would wrap" in why


def test_helpers_never_serve(op, specs):
    helper = next((s for s in specs if s.helper), None)
    if helper is None:
        pytest.skip("the engine has no helper kernels")
    plan, why = bn.batchnorm_aot_plan(helper, _problem(op))
    assert plan is None and why == bn.REASON_HELPER


def test_mismatches_between_instance_and_problem(op, specs):
    spec = next(
        s for s in specs if not s.helper and s.dtype == "fp16" and s.out_dtype == "same"
    )
    assert "dtype bf16" in bn.batchnorm_aot_plan(spec, _problem(op, dtype="bf16"))[1]
    assert (
        "out_dtype fp32"
        in bn.batchnorm_aot_plan(spec, _problem(op, out_dtype="fp32"))[1]
    )
    other = {"infer": "bwd", "fwd_train": "infer", "bwd": "fwd_train"}[op]
    assert "engine operation" in bn.batchnorm_aot_plan(spec, _problem(other))[1]
    flipped = "NHWC" if spec.layout == "NCHW" else "NCHW"
    assert "layout" in bn.batchnorm_aot_plan(spec, _problem(op, layout=flipped))[1]


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

#: One problem per kind of kernel the engines launch, with the family it must be served by.
_SHAPES = [
    (8, 64, 14, 14),
    (1, 3, 33, 33),
    (32, 256, 28, 28),
    (128, 64, 56, 56),
    (2, 2048, 7, 7),
    (16, 17, 28, 28),
    (4, 1, 1, 1),
    (64, 512, 14, 14),
]


def _all_problems(op):
    for layout, (n, c, h, w), dtype, out in itertools.product(
        ("NCHW", "NHWC"),
        _SHAPES,
        ("fp16", "bf16", "fp32"),
        ("same", "fp32"),
    ):
        if out == "fp32" and dtype == "fp32":
            continue
        base = dict(layout=layout, n=n, c=c, h=h, w=w, dtype=dtype, out_dtype=out)
        if op == "infer":
            yield _problem(op, stat_form="var_eps", **base)
            yield _problem(op, stat_form="inv_var", **base)
        elif op == "fwd_train":
            yield _problem(op, running=True, **base)
            yield _problem(op, running=False, saved=False, **base)
        else:
            yield _problem(op, saved=True, **base)
            yield _problem(op, saved=False, **base)


def _plans(op, specs):
    out = []
    for problem in _all_problems(op):
        if bn.problem_refusal(problem, ARCH):
            continue
        for spec in specs:
            if spec.helper:
                continue
            plan, why = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
            if plan is not None:
                out.append((spec, problem, plan))
    return out


@pytest.fixture(scope="module")
def planned(op, specs):
    return _plans(op, specs)


def test_every_kind_is_planned(op, specs, planned):
    served = {(s.kernel_family, s.mode, s.role) for s, _, _ in planned}
    primary = {(s.kernel_family, s.mode, s.role) for s in specs if not s.helper}
    assert served == primary


def test_plan_steps_bind_the_kernel_signatures(op, specs, planned):
    listed = {s.label: s for s in specs}
    for spec, problem, plan in planned:
        assert plan.launches == len(plan.steps) >= 1
        for step in plan.steps:
            kernel = listed[step.kernel]
            assert tuple(a[0] for a in step.args) == bn.arg_order(kernel)
            assert all(a[1] in bn.ARG_KINDS for a in step.args)
            assert all(g > 0 for g in step.grid) and step.block > 0
            assert (
                step.block <= 1024 and step.grid[1] <= 65535 and step.grid[2] <= 65535
            )
        assert plan.steps[-1].kernel == spec.label


def test_plan_arguments_carry_the_problem(op, specs, planned):
    for spec, problem, plan in planned:
        for step in plan.steps:
            args = {name: (kind, value) for name, kind, value in step.args}
            assert args["N"] == ("int", problem.n)
            assert args["C"] == ("int", problem.c)
            assert args["H"] == ("int", problem.h)
            assert args["W"] == ("int", problem.w)
            if "inv_var" in args:
                assert args["inv_var"] == ("int", int(problem.stat_form == "inv_var"))
            for name, (kind, value) in args.items():
                if kind == "buf":
                    assert value in bn.BUFFERS, (name, value)


def test_workspace_regions_are_disjoint_and_referenced(op, specs, planned):
    for spec, problem, plan in planned:
        regions = sorted(plan.workspaces, key=lambda r: r[1])
        for (_, o1, s1), (_, o2, _) in zip(regions, regions[1:]):
            assert o1 + s1 <= o2
        names = {r[0] for r in plan.workspaces}
        used = {
            value for step in plan.steps for _, kind, value in step.args if kind == "ws"
        }
        assert used <= names
        assert set(plan.memsets) <= names
        assert plan.workspace_bytes == max(
            (o + s for _, o, s in plan.workspaces), default=0
        )
        for name, offset, size in plan.workspaces:
            assert size > 0
            if name.startswith(("sync", "err")):
                assert offset % bn.WORKSPACE_ALIGN == 0


def test_plans_are_deterministic_and_digested(op, specs, planned):
    for spec, problem, plan in planned[:40]:
        again, _ = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
        assert again == plan
        assert again.digest() == plan.digest()
        assert plan.serialize() == again.serialize()
    digests = {plan.digest() for _, _, plan in planned}
    assert len(digests) > len(planned) // 4


def test_serves_is_plan_existence(op, specs):
    problem = _problem(op)
    for spec in specs[:30]:
        ok, why = bn.batchnorm_aot_serves(spec, problem)
        plan, why2 = bn.batchnorm_aot_plan(
            spec, problem, max_resident=bn.DEFAULT_RO_RESIDENT_CTAS
        )
        assert ok == (plan is not None) and why == why2


def test_runtime_candidates_keep_catalog_order(op, specs):
    problem = _problem(op, dtype="bf16")
    got = bn.batchnorm_aot_runtime_candidates(problem, specs)
    assert got == [s for s in specs if bn.batchnorm_aot_serves(s, problem)[0]]
    assert all(not s.helper and s.dtype == "bf16" for s in got)


def test_typed_entry_points_check_the_operation():
    infer = bn.registered_batchnorm_aot_specs("infer", ARCH)
    spec = next(
        s
        for s in infer
        if s.kernel_family == "dyn" and s.dtype == "fp16" and s.out_dtype == "same"
    )
    assert bn.batchnorm_infer_aot_serves(spec, _problem("infer"))[
        0
    ], bn.batchnorm_infer_aot_serves(spec, _problem("infer"))
    assert "engine operation" in bn.batchnorm_bwd_aot_plan(spec, _problem("infer"))[1]
    assert (
        "engine operation" in bn.batchnorm_fwd_train_aot_plan(spec, _problem("bwd"))[1]
    )


# -- rocKE's own launch ------------------------------------------------------


def _spec_of(specs, **want):
    for s in specs:
        if all(getattr(s, k) == v for k, v in want.items()):
            return s
    raise LookupError(want)


def test_dyn_infer_plan_is_the_dispatchers_launch():
    specs = bn.registered_batchnorm_aot_specs("infer", ARCH)
    spec = _spec_of(specs, kernel_family="dyn", dtype="fp16", out_dtype="same")
    problem = _problem("infer", dtype="fp16", n=4, c=64, h=7, w=7)
    plan, why = bn.batchnorm_aot_plan(spec, problem)
    assert plan is not None, why
    (step,) = plan.steps
    rs = spec.rocke_spec()
    assert step.grid == bn2d.batchnorm2d_grid(64, rs, n=4, h=7, w=7)
    assert step.block == spec.block_size
    args = dict((n, (k, v)) for n, k, v in step.args)
    assert args["Mean"] == ("buf", "mean") and args["VarOrInvVar"] == (
        "buf",
        "variance",
    )
    assert args["eps"] == ("scalar", "eps") and args["inv_var"] == ("int", 0)
    inv = bn.batchnorm_aot_plan(spec, replace(problem, stat_form="inv_var"))[0]
    iargs = dict((n, (k, v)) for n, k, v in inv.steps[0].args)
    assert iargs["VarOrInvVar"] == ("buf", "inv_variance")
    assert iargs["inv_var"] == ("int", 1)
    assert iargs["eps"][0] == "float"


def test_flat_infer_grid_is_the_flat_kernels():
    specs = bn.registered_batchnorm_aot_specs("infer", ARCH)
    spec = _spec_of(specs, kernel_family="flat", dtype="fp16", aligned=1)
    for n, c, h, w in ((8, 64, 56, 56), (1, 3, 33, 32), (2, 8, 8, 16)):
        problem = _problem("infer", n=n, c=c, h=h, w=w)
        plan, why = bn.batchnorm_aot_plan(spec, problem)
        admitted = bn2d.flat_infer_admits(spec.rocke_spec(), n, c, h, w)[0]
        assert (plan is not None) == admitted, why
        if plan:
            assert plan.steps[0].grid == bn2d.batchnorm2d_flat_infer_grid(
                n, c, h, w, spec.rocke_spec()
            )


def _train_split(specs, dtype="fp16", out="same", mode="train"):
    return next(
        s
        for s in specs
        if s.kernel_family == "split"
        and s.role == "apply"
        and s.dtype == dtype
        and s.out_dtype == out
        and s.mode == mode
    )


def test_split_train_plan_is_the_two_launch_runner():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    problem = _problem("fwd_train", n=64, c=256, h=28, w=28, running=True)
    for spec in (
        s
        for s in specs
        if s.kernel_family == "split"
        and s.role == "apply"
        and s.dtype == "fp16"
        and s.out_dtype == "same"
    ):
        plan, why = bn.batchnorm_aot_plan(spec, problem)
        cand = spec.candidate()
        admissible = cand.plans(bn._request(problem, ARCH))
        assert (plan is not None) == bool(admissible), why
        if plan is None:
            continue
        geom = bn.pick_plan(spec, admissible, problem)
        assert geom in admissible
        reduce, apply_ = plan.steps
        assert (
            reduce.kernel == bn.reduce_helper(spec).label
            and apply_.kernel == spec.label
        )
        grid = bn2d.batchnorm2d_split_dyn_grid(256, geom)
        assert reduce.grid == apply_.grid == grid
        args = dict((n, (k, v)) for n, k, v in apply_.args)
        assert args["NChunk"] == ("int", geom.n_chunk) and args["SplitN"] == (
            "int",
            geom.sn,
        )
        assert args["Workspace"] == ("ws", "scratch")
        assert plan.region("scratch") == (0, 4 * cand.workspace_floats(256, geom))
        assert args["RunningMeanIn"] == ("buf", "running_mean_in")
        assert args["RunningVarOut"] == ("buf", "running_var_out")
        assert args["momentum"] == ("scalar", "momentum")


def test_optional_outputs_are_null_pointers():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    spec = next(
        s
        for s in specs
        if s.kernel_family == "dyn" and s.dtype == "fp16" and s.out_dtype == "same"
    )
    problem = _problem("fwd_train", n=8, c=64, h=14, w=14, running=False, saved=False)
    plan, why = bn.batchnorm_aot_plan(spec, problem)
    assert plan is not None, why
    args = dict((n, (k, v)) for n, k, v in plan.steps[0].args)
    for name in (
        "RunningMeanIn",
        "RunningVarIn",
        "RunningMeanOut",
        "RunningVarOut",
        "SavedMean",
        "SavedInvStd",
    ):
        assert args[name] == ("null", 0), name
    assert args["momentum"] == ("float", 0.0)
    saved = bn.batchnorm_aot_plan(spec, replace(problem, saved=True))[0]
    sargs = dict((n, (k, v)) for n, k, v in saved.steps[0].args)
    assert sargs["SavedMean"] == ("buf", "saved_mean")
    assert sargs["SavedInvStd"] == ("buf", "saved_inv_variance")


def _recompute_plan(spec, problem):
    """rocKE's own statistics pre-pass plan (``bwd_recompute_plan``) of ``spec`` on ``problem``,
    on the geometry the adapter picks."""
    cand = spec.candidate()
    req = bn._request(problem, ARCH)
    geom = None
    if spec.kernel_family == "split":
        geom = bn.pick_plan(spec, cand.plans(req), problem)
    elif spec.kernel_family == "nhwc":
        plans = cand.plans(
            problem.n, problem.c, problem.h, problem.w, problem.dtype, ARCH
        )
        geom = bn.pick_plan(spec, plans, problem)
    elif spec.kernel_family == "ro":
        plans = cand.plans(
            problem.dtype, problem.n, problem.c, problem.h, problem.w, 2048
        )
        geom = bn.pick_plan(spec, plans, problem)
    return dsp.bwd_recompute_plan(cand, problem.c, geom, dtype=problem.dtype, arch=ARCH)


def _bwd_specs():
    return bn.registered_batchnorm_aot_specs("bwd", ARCH)


@pytest.mark.parametrize("family", ["bwd", "split", "nhwc", "mcw", "ro"])
def test_backward_without_saved_statistics_is_the_recompute_plan(family):
    specs = _bwd_specs()
    layout = "NHWC" if family == "nhwc" else "NCHW"
    shapes = {
        "bwd": (16, 64, 14, 14),
        "split": (64, 256, 28, 28),
        "nhwc": (16, 64, 14, 14),
        "mcw": (16, 64, 7, 7),
        "ro": (128, 256, 56, 56),
    }
    n, c, h, w = shapes[family]
    seen = 0
    for spec in specs:
        if (
            spec.helper
            or spec.kernel_family != family
            or spec.dtype != "fp16"
            or spec.out_dtype != "same"
            or spec.recompute_stats
            or spec.reg_chunks
        ):
            continue
        problem = _problem("bwd", layout=layout, n=n, c=c, h=h, w=w, saved=False)
        plan, why = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
        if plan is None:
            continue
        seen += 1
        stats = bn.stats_helpers(spec)
        assert plan.stats_launches == len(stats)
        assert [s.kernel for s in plan.steps[: len(stats)]] == [s.label for s in stats]
        assert all(
            s.helper and s.mode == "train" and s.out_dtype == "same" for s in stats
        )
        assert plan.region("stats_mean") == (0, 4 * c)
        assert plan.region("stats_inv_variance") == (4 * c, 4 * c)
        for step in plan.steps[: plan.stats_launches]:
            args = dict((n_, (k, v)) for n_, k, v in step.args)
            if "Y" in args:
                assert args["Y"] == ("null", 0)
                assert args["SavedMean"] == ("ws", "stats_mean")
                assert args["SavedInvStd"] == ("ws", "stats_inv_variance")
                assert args["eps"] == ("float", bn.BWD_RECOMPUTE_EPS)
            else:  # a statistics-reduce half only fills the partials
                assert args["Workspace"] == ("ws", "scratch")
        for step in plan.steps[plan.stats_launches :]:
            args = dict((n_, (k, v)) for n_, k, v in step.args)
            assert args["Mean"] == ("ws", "stats_mean")
            assert args["InvStd"] == ("ws", "stats_inv_variance")
        sf = dsp.bwd_stats_floats(c)
        rplan = _recompute_plan(spec, problem)
        assert rplan.stats_floats == sf
        assert rplan.launches == plan.launches
        if family in ("split",) or (family == "nhwc" and spec.role != "fused"):
            assert plan.region("scratch") == (4 * sf, 4 * rplan.scratch_floats)
        else:
            assert rplan.scratch_floats == 0
        if family == "ro":
            _, sync_size = plan.region("sync")
            assert 2 * sync_size >= 4 * rplan.sync_ints
        saved = bn.batchnorm_aot_plan(
            spec, replace(problem, saved=True), max_resident=2048
        )[0]
        assert saved is not None and saved.stats_launches == 0
        assert saved.launches == plan.launches - plan.stats_launches
        sargs = dict((n_, (k, v)) for n_, k, v in saved.steps[-1].args)
        assert sargs["Mean"] == ("buf", "saved_mean")
    assert seen, family


def test_fused_statistics_backward_is_one_launch_without_saved_statistics():
    """The fused kernels compute the statistics themselves: one launch, no workspace, the
    pre-pass epsilon as an f32 literal; they refuse problems that carry saved statistics.
    """
    problem = _problem("bwd", n=8, c=64, h=16, w=16, saved=False)
    seen = 0
    for spec in _bwd_specs():
        if not spec.recompute_stats or spec.dtype != "fp16" or spec.out_dtype != "same":
            continue
        assert bn.stats_helpers(spec) == () and bn.helper_specs(spec) == ()
        refused, why = bn.batchnorm_aot_plan(spec, replace(problem, saved=True))
        assert refused is None and "saved statistics" in why
        plan, why = bn.batchnorm_aot_plan(spec, problem)
        if plan is None:
            assert why == "channel does not fit the register cache", why
            continue
        seen += 1
        assert plan.launches == 1 and plan.stats_launches == 0
        assert plan.workspaces == () and plan.memsets == ()
        args = dict((n_, (k, v)) for n_, k, v in plan.steps[0].args)
        assert "Mean" not in args and "InvStd" not in args
        assert args["eps"] == ("float", bn.BWD_RECOMPUTE_EPS)
        assert plan.steps[0].grid == (problem.c // spec.channels_per_block, 1, 1)
    assert seen


def test_register_cached_backward_serves_saved_statistics_only():
    """A register-cached kernel with saved-statistics arguments has no training twin: it serves
    the backward with saved statistics when the channel fits its registers, and refuses the
    backward without them (the fused kernels serve that)."""
    small = _problem("bwd", n=4, c=64, h=16, w=16)
    seen = 0
    for spec in _bwd_specs():
        if not spec.reg_chunks or spec.recompute_stats or spec.helper:
            continue
        if spec.dtype != "fp16" or spec.out_dtype != "same":
            continue
        cap = spec.reg_chunks * spec.block_size * spec.vec
        assert bn.stats_helpers(spec) == ()
        plan, why = bn.batchnorm_aot_plan(spec, small)
        fits = small.n * small.h * small.w <= cap
        assert (plan is not None) == fits, (spec.label, why)
        if plan is not None:
            seen += 1
            assert plan.launches == 1 and plan.workspaces == ()
            args = dict((n_, (k, v)) for n_, k, v in plan.steps[0].args)
            assert args["Mean"] == ("buf", "saved_mean")
        none, why = bn.batchnorm_aot_plan(spec, replace(small, saved=False))
        assert none is None
        assert why in (
            bn.REASON_NO_STATISTICS_KERNEL,
            "channel does not fit the register cache",
        )
        big = replace(small, n=cap // (small.h * small.w) + 1)
        assert bn.batchnorm_aot_plan(spec, big)[0] is None
    assert seen


def _train_cached_specs():
    return [
        s
        for s in bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
        if s.kernel_family == "dyn" and s.reg_chunks
    ]


def test_register_cached_training_is_one_launch_of_the_dynamic_training_kernel():
    """A register-cached training kernel has the dynamic training kernel's arguments, one
    launch, no workspace; it serves a channel that fits its registers (a ragged one also an
    ``H*W`` that is not a multiple of ``vec``)."""
    specs = _train_cached_specs()
    assert len(specs) == 183 and any(s.ragged for s in specs)
    assert {s.mode for s in specs} == {"train"}
    seen = {0: 0, 1: 0}
    for spec in specs:
        if spec.dtype != "fp16" or spec.out_dtype != "same" or spec.vec == 1:
            continue
        assert bn.arg_order(spec) == bn.ARG_ORDER[("dyn", "train", bn.ROLE_MAIN)]
        assert bn.stats_helpers(spec) == () and bn.helper_specs(spec) == ()
        cap = spec.reg_chunks * spec.block_size * spec.vec
        even = _problem("fwd_train", n=1, c=64, h=1, w=spec.vec * 2)
        odd = _problem("fwd_train", n=1, c=64, h=1, w=spec.vec * 2 + 1)
        big = replace(even, n=cap // even.w + 1)
        plan, why = bn.batchnorm_aot_plan(spec, even)
        assert (plan is not None) == (even.w <= cap), (spec.label, why)
        if plan is not None:
            seen[spec.ragged] += 1
            assert plan.launches == 1 and plan.workspaces == () and plan.memsets == ()
            assert plan.steps[0].grid == (even.c, 1, 1)
            assert plan.steps[0].block == spec.block_size
        plan, why = bn.batchnorm_aot_plan(spec, odd)
        if spec.ragged:
            assert (plan is not None) == (
                -(-odd.w // spec.vec) <= spec.reg_chunks * spec.block_size
            ), why
        else:
            assert plan is None and why == "H*W not a multiple of vec"
        assert bn.batchnorm_aot_plan(spec, big)[0] is None
        tiny = replace(even, w=spec.vec - 1) if spec.vec > 1 else None
        if tiny is not None and tiny.w > 0:
            assert bn.batchnorm_aot_plan(spec, tiny)[0] is None
    assert seen[0] and seen[1]


def test_ragged_register_cached_backward_serves_the_fused_statistics_form():
    """The shipped ragged backward kernels are the fused no-saved-statistics ones."""
    ragged = [s for s in bn.registered_batchnorm_aot_specs("bwd", ARCH) if s.ragged]
    assert len(ragged) == 22
    assert all(s.recompute_stats and s.reg_chunks for s in ragged)
    seen = 0
    for spec in ragged:
        if spec.dtype != "fp16" or spec.out_dtype != "same":
            continue
        odd = _problem("bwd", n=2, c=64, h=1, w=spec.vec * 3 + 1, saved=False)
        plan, why = bn.batchnorm_aot_plan(spec, odd)
        if plan is None:
            assert why == "channel does not fit the register cache", why
            continue
        seen += 1
        assert plan.launches == 1 and plan.stats_launches == 0
        assert plan.workspaces == () and plan.memsets == ()
    assert seen


def test_odd_channel_nhwc_inference_is_served_by_the_scalar_vector_kernels():
    """The NHWC inference kernels with ``vec`` 1 and a wide row tile (tx 16 / 64) serve an odd
    channel count."""
    problem = _problem("infer", layout="NHWC", n=64, c=963, h=24, w=24)
    got = {
        (s.tx, s.vec, s.unroll)
        for s in bn.registered_batchnorm_aot_specs("infer", ARCH)
        if s.kernel_family == "nhwc"
        and s.dtype == "fp16"
        and s.out_dtype == "same"
        and bn.batchnorm_aot_serves(s, problem)[0]
    }
    assert {(1, 1, 4), (16, 1, 4), (64, 1, 2)} <= got
    assert not any(vec > 1 for _, vec, _ in got)


def test_read_once_plans_need_a_capacity_and_memset_the_exchange():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    problem = _problem("fwd_train", n=128, c=256, h=56, w=56)
    hit = 0
    for spec in specs:
        if (
            spec.kernel_family != "ro"
            or spec.dtype != "fp16"
            or spec.out_dtype != "same"
        ):
            continue
        plan, why = bn.batchnorm_aot_plan(spec, problem)
        assert plan is None and why == bn.REASON_RO_CAPACITY
        plan, why = bn.batchnorm_aot_plan(
            spec, problem, max_resident=lambda label: 2048
        )
        if plan is None:
            continue
        hit += 1
        (step,) = plan.steps
        args = dict((n, (k, v)) for n, k, v in step.args)
        assert args["SyncI"] == args["SyncF"] == ("ws", "sync")
        assert args["Err"] == ("ws", "err")
        assert args["Epoch"] == ("int", 0)
        assert args["MaxSpin"] == ("int", bn.RO_MAX_SPIN)
        grid = args["Grid"][1]
        assert step.grid == (grid, 1, 1) and grid <= 2048
        assert plan.memsets == ("sync", "err")
        # the exchange regions are adjacent: one zero-fill, covering both
        sync_at, sync_size = plan.region("sync")
        err_at, err_size = plan.region("err")
        assert sync_at + sync_size == err_at
        assert plan.memset_spans() == ((sync_at, sync_size + err_size),)
        offset, size = plan.region("sync")
        assert size >= 4 * ro.batchnorm2d_ro_sync_ints(256)
        # a plan that does not fit the device is refused
        tight, why = bn.batchnorm_aot_plan(spec, problem, max_resident=lambda label: 1)
        assert tight is None
    assert hit


def test_read_once_statistics_kernel_capacity_is_checked():
    specs = _bwd_specs()
    problem = _problem("bwd", n=128, c=256, h=56, w=56, saved=False)
    spec = next(
        s
        for s in specs
        if s.kernel_family == "ro"
        and s.dtype == "fp16"
        and s.out_dtype == "same"
        and not s.helper
        and bn.batchnorm_aot_plan(s, problem, max_resident=2048)[0] is not None
    )
    stats = bn.stats_helpers(spec)[0]
    plan, why = bn.batchnorm_aot_plan(
        spec, problem, max_resident=lambda label: 2048 if label == spec.label else 1
    )
    assert plan is None and "statistics kernel" in why
    plan, _ = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
    assert plan.memsets == ("sync_stats", "err_stats", "sync", "err")
    # statistics and main exchange regions are laid out back to back: one zero-fill
    first = plan.region("sync_stats")[0]
    last_at, last_size = plan.region("err")
    assert plan.memset_spans() == ((first, last_at + last_size - first),)
    assert plan.steps[0].kernel == stats.label


def test_nhwc_plans_are_rockes_geometry():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    problem = _problem("fwd_train", layout="NHWC", n=32, c=128, h=28, w=28)
    checked = 0
    for spec in specs:
        if (
            spec.kernel_family != "nhwc"
            or spec.helper
            or spec.dtype != "fp16"
            or spec.out_dtype != "same"
        ):
            continue
        plan, why = bn.batchnorm_aot_plan(spec, problem)
        cand = spec.candidate()
        admissible = cand.plans(32, 128, 28, 28, "fp16", ARCH)
        assert (plan is not None) == bool(admissible), (spec.label, why)
        if plan is None:
            continue
        checked += 1
        geom = bn.pick_plan(spec, admissible, problem)
        assert geom in admissible
        last = plan.steps[-1]
        assert last.grid == bn2d.batchnorm2d_nhwc_grid(128, geom)
        args = dict((n, (k, v)) for n, k, v in last.args)
        if spec.role == "apply":
            assert args["Splits"] == ("int", geom.splits)
            assert plan.region("scratch")[1] == 4 * cand.workspace_floats(128, geom)
        assert args["eps"] == ("scalar", "eps")
    assert checked


def test_pick_plan_rules_are_pure():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    problem = _problem("fwd_train", n=64, c=256, h=28, w=28)
    spec = next(
        s
        for s in specs
        if s.kernel_family == "split"
        and s.role == "apply"
        and s.dtype == "fp16"
        and s.out_dtype == "same"
    )
    plans = spec.candidate().plans(bn._request(problem, ARCH))
    assert plans
    assert bn.pick_plan(spec, plans, problem) == bn.pick_plan(
        spec, list(reversed(plans))[::-1], problem
    )
    assert bn.pick_plan(spec, [], problem) is None


def test_mixed_output_dtype_picks_the_of32_kernels():
    for op, mode in (("infer", "infer"), ("fwd_train", "train"), ("bwd", "bwd")):
        specs = bn.registered_batchnorm_aot_specs(op, ARCH)
        problem = _problem(op, dtype="fp16", out_dtype="fp32", n=16, c=64, h=14, w=14)
        got = bn.batchnorm_aot_runtime_candidates(problem, specs)
        assert got, op
        assert all(s.out_dtype == "fp32" and s.label.endswith("_of32") for s in got)
        assert all(s.dtype == "fp16" for s in got)


def test_forward_reduce_kernels_have_no_mixed_twin():
    specs = bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
    reduces = [s for s in specs if s.role == "reduce"]
    assert reduces and all(s.out_dtype == "same" for s in reduces)
    reduce = reduces[0]
    ok, why = bn.supports_batchnorm_aot(
        replace(reduce, out_dtype="fp32").with_instance_id()
    )
    assert not ok and "reads no Y" in why


def test_backward_reduce_helpers_follow_the_instance_out_dtype():
    specs = _bwd_specs()
    apply_ = next(
        s
        for s in specs
        if s.kernel_family == "split"
        and s.role == "apply"
        and s.mode == "bwd"
        and s.out_dtype == "fp32"
    )
    assert bn.reduce_helper(apply_).out_dtype == "fp32"
    train = next(
        s
        for s in bn.registered_batchnorm_aot_specs("fwd_train", ARCH)
        if s.kernel_family == "split" and s.role == "apply" and s.out_dtype == "fp32"
    )
    assert bn.reduce_helper(train).out_dtype == "same"


# -- the corpus ------------------------------------------------------------

#: (op, layout, n, c, h, w, dtype): one row of each kernel kind of the batchnorm corpus.
_CORPUS = [
    ("infer", "NCHW", 1, 64, 28, 28, "fp16"),
    ("infer", "NCHW", 128, 64, 56, 56, "fp16"),
    ("infer", "NCHW", 1, 921, 28, 7, "fp16"),
    ("infer", "NCHW", 2, 3, 1, 1, "fp16"),
    ("infer", "NCHW", 32, 256, 14, 14, "fp32"),
    ("infer", "NHWC", 16, 5, 28, 28, "fp16"),
    ("infer", "NHWC", 64, 17, 14, 14, "fp32"),
    ("infer", "NHWC", 128, 256, 28, 28, "fp32"),
    ("fwd_train", "NCHW", 128, 64, 56, 56, "fp16"),
    ("fwd_train", "NCHW", 1, 64, 28, 28, "fp16"),
    ("fwd_train", "NCHW", 32, 1024, 7, 7, "bf16"),
    ("fwd_train", "NCHW", 8, 2048, 7, 7, "fp32"),
    ("fwd_train", "NHWC", 32, 128, 28, 28, "fp16"),
    ("fwd_train", "NHWC", 64, 17, 14, 14, "fp32"),
    ("fwd_train", "NHWC", 2, 3, 2, 2, "fp16"),
    ("bwd", "NCHW", 128, 64, 56, 56, "fp16"),
    ("bwd", "NCHW", 4, 1024, 7, 7, "bf16"),
    ("bwd", "NCHW", 32, 256, 14, 14, "fp32"),
    ("bwd", "NHWC", 32, 128, 28, 28, "fp16"),
    ("bwd", "NHWC", 64, 17, 14, 14, "fp32"),
]


@pytest.mark.parametrize("row", _CORPUS, ids=lambda r: "-".join(map(str, r)))
@pytest.mark.parametrize("variant", ["base", "mixed", "alt"])
def test_corpus_rows_are_served(row, variant):
    op, layout, n, c, h, w, dtype = row
    out = "same"
    kw = {}
    if variant == "mixed":
        if dtype == "fp32":
            pytest.skip("the upcast is a 16-bit X form")
        out = "fp32"
    if variant == "alt":
        if op == "infer":
            kw["stat_form"] = "inv_var"
        elif op == "fwd_train":
            kw["running"] = True
        else:
            kw["saved"] = False
    problem = bn.BatchnormAotProblem(op, layout, n, c, h, w, dtype, out, **kw)
    assert bn.problem_refusal(problem, ARCH) == ""
    candidates = bn.batchnorm_aot_runtime_candidates(
        problem, bn.registered_batchnorm_aot_specs(op, ARCH)
    )
    assert candidates, problem
    assert not any(s.helper for s in candidates)


# ---------------------------------------------------------------------------
# Geometry ranks
# ---------------------------------------------------------------------------


def _plan_families(specs):
    return [s for s in specs if s.kernel_family in ("split", "nhwc", "ro")]


def test_the_catalog_offers_a_plan_kernel_once_per_geometry_rank(op, specs):
    catalog = bn.batchnorm_aot_catalog(specs)
    by_label = {}
    for spec in catalog:
        by_label.setdefault((spec.dtype, spec.label, spec.out_dtype), []).append(spec)
    for spec in specs:
        entries = by_label[(spec.dtype, spec.label, spec.out_dtype)]
        count = bn.geom_rank_count(spec)
        assert [e.geom_rank for e in entries] == list(range(count))
        assert entries[0] == spec
        if spec.helper or spec.kernel_family not in ("split", "nhwc", "ro"):
            assert count == 1
        elif spec.role == bn.ROLE_FUSED:
            assert count == 1
        else:
            assert count == bn.GEOM_RANKS
    assert len({s.instance_id for s in catalog}) == len(catalog)
    for spec in catalog:
        ok, why = bn.supports_batchnorm_aot(spec)
        assert ok, (spec.label, spec.geom_rank, why)
    # Rank 0 keeps the id the instance had before the rank existed.
    assert [s.instance_id for s in catalog if s.geom_rank == 0] == [
        s.instance_id for s in specs
    ]


def test_every_rank_runs_the_same_kernel(op, specs):
    for spec in bn.batchnorm_aot_catalog(specs):
        base = replace(spec, geom_rank=0).with_instance_id()
        assert spec.label == base.label
        assert spec.dtype == base.dtype and spec.block_size == base.block_size
        if spec.geom_rank:
            assert spec.instance_id != base.instance_id


def test_a_geometry_rank_beyond_the_kernels_ranks_is_not_supported(op, specs):
    spec = next(s for s in _plan_families(specs) if not s.helper)
    beyond = replace(spec, geom_rank=bn.geom_rank_count(spec)).with_instance_id()
    ok, why = bn.supports_batchnorm_aot(beyond)
    assert not ok and "geom_rank" in why
    flat = next(s for s in specs if s.kernel_family in ("dyn", "flat", "bwd", "mcw"))
    ok, _ = bn.supports_batchnorm_aot(replace(flat, geom_rank=1).with_instance_id())
    assert not ok


def test_rank_zero_is_the_plan_the_kernel_always_ran(op, specs):
    """The plan of a catalog instance at rank 0 is the spec's own; the ranks that serve are
    different geometries."""
    checked = 0
    for layout in ("NCHW", "NHWC"):
        problem = _problem(op, layout=layout, n=32, c=256, h=28, w=28)
        for spec in _plan_families(specs):
            if spec.helper or spec.dtype != "fp16" or spec.layout != layout:
                continue
            plans = []
            for entry in bn.batchnorm_aot_catalog([spec]):
                plan, _ = bn.batchnorm_aot_plan(entry, problem, max_resident=2048)
                plans.append(plan)
            if plans[0] is None:
                assert all(p is None for p in plans)
                continue
            checked += 1
            base, _ = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
            assert plans[0].digest() == base.digest()
            served = [p for p in plans if p is not None]
            assert len({p.digest() for p in served}) == len(served)
    assert checked > 0


@pytest.mark.parametrize(
    "shape",
    [dict(n=1, c=4, h=2, w=2), dict(n=2, c=64, h=7, w=7), dict(n=8, c=96, h=9, w=5)],
)
def test_the_ranks_a_kernel_serves_are_a_prefix(op, specs, shape):
    for layout in ("NCHW", "NHWC"):
        problem = _problem(op, layout=layout, **shape)
        for spec in _plan_families(specs):
            if spec.helper or spec.dtype != "fp16" or spec.layout != layout:
                continue
            served = [
                bn.batchnorm_aot_serves(entry, problem, max_resident=2048)[0]
                for entry in bn.batchnorm_aot_catalog([spec])
            ]
            assert served == sorted(served, reverse=True), (spec.label, shape)


# ---------------------------------------------------------------------------
# The static default order
# ---------------------------------------------------------------------------

_ORDER_PROBLEMS = {
    "infer": [
        dict(n=1, c=64, h=28, w=28),
        dict(n=8, c=2048, h=20, w=20),
        dict(n=64, c=256, h=24, w=24, layout="NHWC"),
    ],
    "fwd_train": [
        dict(n=8, c=64, h=28, w=28),
        dict(n=128, c=320, h=8, w=8),
        dict(n=16, c=512, h=65, w=65),
        dict(n=16, c=128, h=30, w=30, layout="NHWC"),
    ],
    "bwd": [
        dict(n=8, c=64, h=28, w=28),
        dict(n=128, c=184, h=16, w=16, saved=False),
        dict(n=16, c=512, h=65, w=65),
        dict(n=16, c=128, h=30, w=30, layout="NHWC"),
    ],
}


def test_the_order_model_files_state_their_features(op):
    from dispatch import batchnorm_default_order as order

    model = order.load_model(ARCH, op)
    assert tuple(model["features"]) == order.FEATURES
    assert model["op"] == op and len(model["trees"]) > 0
    for tree in model["trees"]:
        n = len(tree["feature"])
        assert all(len(tree[k]) == n for k in ("threshold", "left", "right", "value"))
        for i in range(n):
            if tree["feature"][i] >= 0:
                assert tree["feature"][i] < len(order.FEATURES)
                assert 0 < tree["left"][i] < n and 0 < tree["right"][i] < n


@pytest.mark.parametrize("index", range(4))
def test_the_default_order_ranks_the_serving_instances(op, specs, index):
    problems = _ORDER_PROBLEMS[op]
    if index >= len(problems):
        pytest.skip("fewer problems for this engine")
    problem = _problem(op, **problems[index])
    catalog = [
        s
        for s in bn.batchnorm_aot_catalog(specs)
        if s.dtype == problem.dtype and s.out_dtype == problem.out_dtype
    ]
    scores = bn.batchnorm_aot_default_scores(problem, catalog, max_resident=2048)
    ordered = bn.batchnorm_aot_default_order(problem, catalog, max_resident=2048)
    serving = [s for s, sc in zip(catalog, scores) if sc is not None]
    assert serving and sorted(map(id, ordered)) == sorted(map(id, serving))
    live = [sc for sc in scores if sc is not None]
    assert all(0.0 < sc <= 1.0 + 1e-6 for sc in live)
    assert scores[catalog.index(ordered[0])] == max(live)
    # No helper ever serves, and a non-serving instance has no score.
    assert all(not s.helper for s in ordered)
    for spec, sc in zip(catalog, scores):
        assert (sc is not None) == bn.batchnorm_aot_serves(
            spec, problem, max_resident=2048
        )[0]


def test_the_default_order_features_are_the_plans(op, specs):
    from dispatch import batchnorm_default_order as order

    problem = _problem(op, n=32, c=256, h=28, w=28)
    for spec in bn.batchnorm_aot_catalog(specs):
        if spec.helper or spec.dtype != "fp16" or spec.layout != "NCHW":
            continue
        plan, _ = bn.batchnorm_aot_plan(spec, problem, max_resident=2048)
        if plan is None:
            continue
        features = order.order_features(spec, problem, plan)
        assert len(features) == len(order.FEATURES)
        named = dict(zip(order.FEATURES, features))
        assert named["geomRank"] == spec.geom_rank
        assert named["nSteps"] == plan.launches
        assert named["blockMain"] == plan.steps[-1].block
        assert named["workspace"] == plan.workspace_bytes
        assert named["fills"] == len(plan.memset_spans())
        assert named["M"] == 32 * 28 * 28 and named["C"] == 256
        assert all(isinstance(f, int) for f in features)


_GOOD_RECORD = {"label": "k", "dtype": "fp16", "kernel_family": "dyn", "mode": "train"}


def _list_doc(**changes):
    doc = {
        "arch": "gfx950",
        "op": "fwd_train",
        "llvm_flavor": "llvm22",
        "abi_version": "v",
        "instances": [dict(_GOOD_RECORD)],
    }
    doc.update(changes)
    return {k: v for k, v in doc.items() if v is not None}


@pytest.mark.parametrize(
    "doc, reason",
    [
        (_list_doc(abi_version=None), "missing 'abi_version'"),
        (_list_doc(extra=1), "unknown key(s) ['extra']"),
        (
            _list_doc(instances=[{"label": "k", "dtype": "fp16", "mode": "train"}]),
            "needs a string 'kernel_family'",
        ),
        (
            _list_doc(instances=[dict(_GOOD_RECORD, block_size="256")]),
            "field 'block_size' must be an int",
        ),
        (
            _list_doc(instances=[dict(_GOOD_RECORD, vec=True)]),
            "field 'vec' must be an int",
        ),
        (
            _list_doc(instances=[dict(_GOOD_RECORD), dict(_GOOD_RECORD)]),
            "duplicate instance k",
        ),
        (
            _list_doc(
                instances=[dict(_GOOD_RECORD, label="b"), dict(_GOOD_RECORD, label="a")]
            ),
            "not sorted by (dtype, label)",
        ),
    ],
)
def test_the_instance_list_loader_refuses_a_broken_list(tmp_path, doc, reason):
    import json

    path = tmp_path / "list.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(lists.InstanceListError, match=re.escape(reason)):
        lists.load_instance_list(path)


def test_the_instance_list_loader_reads_a_good_list(tmp_path):
    import json

    path = tmp_path / "list.json"
    path.write_text(json.dumps(_list_doc()))
    lst = lists.load_instance_list(path)
    assert (lst.arch, lst.op) == ("gfx950", "fwd_train")
    assert lst.records[0]["label"] == "k" and lst.records[0]["role"] == "main"


def test_a_list_registered_under_another_op_is_refused(tmp_path, monkeypatch):
    import json

    path = tmp_path / "list.json"
    path.write_text(json.dumps(_list_doc(op="bwd")))
    monkeypatch.setattr(lists, "instance_list_path", lambda arch, op: path)
    with pytest.raises(lists.InstanceListError, match="registered as gfx950 fwd_train"):
        lists.registered_instance_records("gfx950", "fwd_train")
