# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run-time conditions in the evaluation plan, the record of both sides, the baseline parity
and the dataset disclosure; CPU fakes only, under a library-free session guard."""

import json
import re
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import acceptance, conditions, evaluation
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes
from .test_mechanized import (  # noqa: F401 - every test runs as a library-free session does
    BAR,
    HELP,
    LABEL,
    _attested,
    _challenge,
    _frozen_job,
    _plan_call,
    _record,
    _replay,
    _rows,
    _write,
    methodology,
    session_guard,
)


@pytest.fixture(autouse=True)
def _fresh_sources():
    conditions.clear_cache()
    yield
    conditions.clear_cache()


def _document(out):
    return json.loads((out / "evaluation/plan.json").read_text())


def _plan(tmp_path, monkeypatch, overrides=None, changes=None, acknowledge=False, **arguments):
    """A frozen fixture job with its challenge set and plan, as ``(server, job, out, plan)``.
    ``overrides`` edit the fake libraries, ``changes`` the fixture methodology."""
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,), overrides=overrides)
    _challenge(server, job)
    if acknowledge:
        arguments["acknowledge"] = job["result"]["verdict"]["reasons"]
    if changes:
        arguments["methodology"] = methodology(**changes)
    return server, job, out, _plan_call(server, job, **arguments)


def _recorded(server, job, out, plan, edit=None, name="ok"):
    rows = _rows(out, plan["plan_sha256"])
    if edit:
        edit(rows)
    return _record(server, job, _write(out, rows, name), plan["plan_sha256"])


TIMING = methodology()["steps"]["timing"]["command"]
STRIDES = " ".join(f"--stride_{o} {{stride_{o}}}" for o in "abcd")


# --- the plan ---------------------------------------------------------------------------------

# The condition catalog of a plan reads the generator's data-type and activation tables for
# every frozen library (conditions.request_of, library_activations). Without the generator it
# is unavailable, so the plan is diagnostic, has no condition case, and no parity is replayed
# over it. A test that asserts one of those carries the generator mark; one that is refused
# before the catalog, or holds without it, does not.


@pytest.mark.generator
def test_the_plan_times_every_planned_condition(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch, acceptance_criteria=BAR)
    document = _document(out)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert plan["conditions"] == document["conditions"]["counts"]
    assert plan["request_assumptions"] == [
        "storage",
        "beta",
        "c_equals_d",
        "alpha",
        "workspace_bytes",
    ]
    assert document["request_assumptions"]["recorded_in_job"] is True
    assert set(document["steps"]) == {"timing", "library_load_proof"}  # no other step
    timing = [e for e in document["steps"]["timing"] if e.get("condition")]
    assert {e["sample"] for e in timing} == {"condition"}
    planned = 0
    for library in document["conditions"]["libraries"]:
        assert library["covered"] and library["mandatory"] == {}
        for row in library["conditions"]:
            cases = [
                e
                for e in timing
                if e["condition"] == row["condition"] and e["layout"] == library["layout"]
            ]
            if row["status"] == "planned":
                planned += 1
                assert row["cases"] == 2 and len(cases) == 4, row  # two sizes, both sides
            else:
                assert not cases and row["reason"] and row["evidence"], row
    assert planned == document["conditions"]["counts"]["planned"] > 0
    by_case = {}
    for entry in timing:
        # The two sides of a case differ in the library directory of their side only.
        # One --lib option, in its place; only its path is set aside for the comparison.
        library = f"--lib libs/{entry['side']} "
        words = entry["options"].split()
        assert [word for word in words if "lib" in word] == ["--lib", f"libs/{entry['side']}"]
        assert words[words.index("--lib") + 1] == f"libs/{entry['side']}"
        assert entry["options"].count(library) == 1
        by_case.setdefault(entry["case"], {})[entry["side"]] = entry["options"].replace(
            library, "--lib LIBRARY "
        )
    assert all(set(sides) == {"zero-shot", "baseline"} for sides in by_case.values())
    assert all(sides["zero-shot"] == sides["baseline"] for sides in by_case.values())
    beta = next(e for e in timing if e["condition"] == "beta")
    assert beta["options"].endswith("--beta 0.5 --c_equal_d")
    assert beta["request"] == {"beta": 0.5, "c_equals_d": True}  # read back from the command
    assert beta["outside_assumptions"] == ["beta"]
    apart = next(e for e in timing if e["condition"] == "c_differs_from_d")
    assert apart["request"] == {"beta": 0.5} and apart["outside_assumptions"] == [
        "beta",
        "c_equals_d",
    ]
    same = next(e for e in timing if e["condition"] == "c_equals_d")
    assert same["request"] == {"c_equals_d": True} and same["outside_assumptions"] == []
    # every condition is timed at a fresh challenge shape; one on a batch at a batched shape
    fresh = {e["case"] for e in document["steps"]["timing"] if e["sample"] == "fresh"}
    assert all(e["case"].split("@")[0] in fresh for e in timing)
    strided = [e for e in timing if e["condition"] == "padded_batch_strides"]
    for entry in strided:
        size = evaluation._case_fields(entry)[2]
        assert size["batch"] > 1 and f"--batch_count {size['batch']} " in entry["options"]
        assert entry["request"]["stride_a"] > size["m"] * size["k"]
    assert strided and not [e for e in timing if e["condition"] == "batch"]
    padded = next(e for e in timing if e["condition"] == "padded_leading_dimensions")
    size = evaluation._case_fields(padded)[2]
    stored = conditions.stored(size, padded["layout"])
    assert padded["request"]["lda"] == stored["a"][0] + 3
    assert padded["request"]["ldd"] == size["m"] + 3
    assert f"--lda {padded['request']['lda']} --ldb {padded['request']['ldb']}" in padded["options"]
    assert padded["outside_assumptions"] == ["storage"]
    silu = next(e for e in timing if e["condition"] == "activation_silu")
    assert silu["options"].endswith("--activation_type swish")
    assert silu["request"] == {"activation": "silu"}
    bias = next(e for e in timing if e["condition"] == "bias_f32_r")
    assert bias["options"].endswith("--bias_vector --bias_type f32_r")
    assert not [e for e in timing if e["condition"] == "activation_sigmoid"]
    base = next(e for e in document["steps"]["timing"] if not e.get("condition"))
    assert "--beta" not in base["options"] and "request" not in base
    # the stored plan is exactly what its inputs produce
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]


GAPS = [
    ({"conditions__beta": None}, "beta", "no conditions entry beta"),
    ({"conditions__activation": None}, "activation_gelu", "no conditions entry activation"),
    ({"conditions__bias": None}, "bias_f32_r", "no conditions entry bias"),
    # a flag with the wrong value is not the condition
    (
        {"conditions__beta__arguments": "--beta 0 --c_equal_d"},
        "beta",
        "beta is 0.0: it must be nonzero",
    ),
    (
        {"conditions__alpha_host_scalar__arguments": "--alpha 1"},
        "alpha_host_scalar",
        "alpha is 1.0",
    ),
    (
        {"conditions__activation__arguments": "--activation_type none"},
        "activation_gelu",
        "activation is none: it must be gelu",
    ),
    (
        # a batch stated after the timing command's own is the one the client reads
        {"conditions__padded_batch_strides__arguments": f"{STRIDES} --batch_count 1"},
        "padded_batch_strides",
        "the command states batch 1; the case is planned at batch",
    ),
    ({"conditions__beta__arguments": "--alpha 2"}, "beta", "alpha is 2.0, not the 1.0"),
    ({"conditions__beta__arguments": "--beta 0.5"}, "beta", "c_equals_d is False: it must be True"),
    (
        {"conditions__c_differs_from_d__arguments": "--beta 0.5 --c_equal_d"},
        "c_differs_from_d",
        "c_equals_d is True: it must be False",
    ),
    # a second condition in the same arguments, a duplicate, an abbreviation
    (
        {"conditions__bias__arguments": "--bias_vector --bias_type {bias_type} --beta 0.5"},
        "bias_f32_r",
        "beta is 0.5, not the 0.0 of the library's base request",
    ),
    (
        {
            "conditions__padded_leading_dimensions__arguments": "--lda {lda} --lda {lda} "
            "--ldb {ldb} --ldc {ldc} --ldd {ldd}"
        },
        "padded_leading_dimensions",
        "--lda is stated twice: the client would hold both values",
    ),
    ({"conditions__beta__arguments": "--bet 1 --c_equal_d"}, "beta", "--bet abbreviates --beta"),
    # a placeholder the arguments ignore
    (
        {"conditions__padded_leading_dimensions__arguments": "--lda 1 --ldb 1 --ldc 1 --ldd 1"},
        "padded_leading_dimensions",
        "it must exceed the packed",
    ),
    (
        {"conditions__padded_batch_strides__parameters": {}},
        "padded_batch_strides",
        "gives no integer parameter padding",
    ),
    (
        {"conditions__padded_leading_dimensions__parameters": {"padding": 0}},
        "padded_leading_dimensions",
        "no integer parameter padding",
    ),
    ({"settings__condition_sizes": None}, "beta", "no setting condition_sizes"),
    (
        {"steps__timing__command": TIMING.replace(" {condition}", "")},
        "beta",
        "the timing command has no {condition} placeholder",
    ),
]


@pytest.mark.generator
@pytest.mark.parametrize("change, name, words", GAPS)
def test_a_methodology_that_does_not_state_a_condition_gives_a_diagnostic_plan(
    tmp_path, monkeypatch, change, name, words
):
    server, job, out, plan = _plan(tmp_path, monkeypatch, changes=change, acceptance_criteria=BAR)
    assert plan["label"] == "diagnostic"
    reason = next(r for r in plan["diagnostic_reasons"] if words in r)
    assert reason.startswith(f"methodology: {name}: "), plan["diagnostic_reasons"]
    document = _document(out)
    assert not [e for e in document["steps"]["timing"] if e.get("condition") == name]
    row = next(
        r for r in document["conditions"]["libraries"][0]["conditions"] if r["condition"] == name
    )
    assert row["status"] == "planned" and row["cases"] == 0 and row["not_timed_because"]
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "fail" and words in gate["checks"]["plan"]["detail"]


@pytest.mark.generator
@pytest.mark.parametrize(
    "stated, words",
    [
        ("--beta 0.5", "beta is 0.5, not the 0.0 of the library's base request"),
        ("--c_equal_d", "c_equals_d is True, not the False"),
        ("--batch_count 2", "the command states batch 2; the case is planned at batch 1"),
        ("--activation_type relu", "activation is relu, not the none"),
    ],
)
def test_base_cases_must_issue_the_library_base_request(tmp_path, monkeypatch, stated, words):
    command = TIMING.replace("{condition}", f"{stated} {{condition}}")
    _, _, _, plan = _plan(tmp_path, monkeypatch, changes={"steps__timing__command": command})
    assert plan["label"] == "diagnostic"
    assert any(
        reason.startswith(f"base cases: {LABEL} ") and words in reason
        for reason in plan["diagnostic_reasons"]
    ), plan["diagnostic_reasons"][:4]


@pytest.mark.generator
def test_a_timing_command_must_state_the_batch_of_each_case(tmp_path, monkeypatch):
    command = TIMING.replace(" --batch_count {batch}", "")
    _, _, _, plan = _plan(tmp_path, monkeypatch, changes={"steps__timing__command": command})
    assert plan["label"] == "diagnostic"
    words = "the command states batch 1; the case is planned at batch "
    reasons = plan["diagnostic_reasons"]
    assert any(reason.startswith(f"base cases: {LABEL} NN: {words}") for reason in reasons)
    assert any(r.startswith(f"methodology: padded_batch_strides: {words}") for r in reasons)


def test_a_timing_command_that_renders_two_cases_alike_is_refused(tmp_path, monkeypatch):
    # A second hole the last round left, at the size of the first in a batch of two. Without
    # the batch count the two cases are one command.
    rounds = fakes.shape_record("some-arch")["rounds"]
    rounds[-1]["worst_sizes"].append(dict(fakes.HOLE, batch=2))
    command = TIMING.replace(" --batch_count {batch}", "")
    hole = f"{LABEL}:NN:{fakes.HOLE['m']}x{fakes.HOLE['n']}x{fakes.HOLE['k']}"
    refusal = f"the timing command does not tell {hole}x1 from {hole}x2: it must select each one"
    with pytest.raises(InvalidArguments, match=re.escape(refusal)):
        _plan(
            tmp_path,
            monkeypatch,
            overrides={(LABEL, "NN"): {"rounds": rounds}},
            changes={"steps__timing__command": command},
        )
    assert not list(tmp_path.rglob("plan.json"))


@pytest.mark.generator
def test_a_base_command_may_state_the_client_defaults(tmp_path, monkeypatch):
    command = TIMING.replace("{condition}", "--beta 0 --alpha 1 {condition}")
    _, _, out, plan = _plan(tmp_path, monkeypatch, changes={"steps__timing__command": command})
    # a condition that states beta or alpha after them is read with its own value
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    timing = _document(out)["steps"]["timing"]
    beta = next(e for e in timing if e.get("condition") == "beta")
    assert "--beta 0 --alpha 1 --beta 0.5 --c_equal_d" in beta["options"]
    assert beta["request"] == {"beta": 0.5, "c_equals_d": True}
    alpha = next(e for e in timing if e.get("condition") == "alpha_host_scalar")
    assert alpha["options"].endswith("--alpha 2.0") and alpha["request"] == {"alpha": 2.0}
    # with the condition placed before them, the client reads the command's own later statement
    early = TIMING.replace("{condition}", "{condition} --beta 0 --alpha 1")
    _, _, _, plan = _plan(
        tmp_path / "early", monkeypatch, changes={"steps__timing__command": early}
    )
    assert "methodology: beta: beta is 0.0: it must be nonzero" in plan["diagnostic_reasons"]


@pytest.mark.generator
def test_a_batched_condition_may_state_the_strided_mode(tmp_path, monkeypatch):
    # the timing command binds the batch count; the condition states the client's default
    # batch mode beside its strides
    changes = {
        "steps__timing__command": TIMING.replace("{condition}", "--beta 0 --alpha 1 {condition}"),
        "conditions__padded_batch_strides__arguments": f"{STRIDES} --batch_mode 0",
    }
    _, _, out, plan = _plan(tmp_path, monkeypatch, changes=changes)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    timing = _document(out)["steps"]["timing"]
    strided = [e for e in timing if e.get("condition") == "padded_batch_strides"]
    assert strided
    for entry in strided:
        size = evaluation._case_fields(entry)[2]
        assert size["batch"] > 1 and f"--batch_count {size['batch']} " in entry["options"]
        assert entry["options"].endswith(" --batch_mode 0")
        # mode 0 is the base request's, so only the strides are the condition
        assert set(entry["request"]) == {f"stride_{o}" for o in "abcd"}
        assert entry["request"]["stride_a"] > size["m"] * size["k"]


@pytest.mark.generator
def test_a_batched_condition_no_drawn_size_fits_is_named_and_has_no_case(tmp_path, monkeypatch):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    # caps that hold one GEMM, 1x1x1 in a single matrix, so no drawn size is batched
    _challenge(server, job, max_elements=3)
    sizes = json.loads((out / "evaluation/challenge/sizes.json").read_text())
    assert {size["layout"] for size in sizes} == set(fakes.LAYOUTS)
    assert {size["batch"] for size in sizes} == {1}
    plan = _plan_call(server, job, acceptance_criteria=BAR)
    unfit = [f"no evaluation size of {LABEL} {layout} fits it" for layout in fakes.LAYOUTS]
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"] == [
        f"methodology: padded_batch_strides: {reason}" for reason in unfit
    ]
    document = _document(out)
    timed = {e.get("condition") for e in document["steps"]["timing"]}
    assert "beta" in timed and "padded_batch_strides" not in timed
    rows = [
        next(r for r in library["conditions"] if r["condition"] == "padded_batch_strides")
        for library in document["conditions"]["libraries"]
    ]
    assert [(row["status"], row["cases"], row["not_timed_because"]) for row in rows] == [
        ("planned", 0, [reason]) for reason in unfit
    ]
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "fail" and not gate["passes"]
    assert all(reason in gate["checks"]["plan"]["detail"] for reason in unfit)


@pytest.mark.parametrize(
    "change, words",
    [
        ({"conditions__beta__status": "guessed"}, "condition beta: status must be"),
        ({"conditions__betta": {"arguments": "--beta 1"}}, "betta: not a condition of the catalog"),
        ({"conditions__beta__source": ""}, "condition beta: no source"),
        ({"conditions__beta__arguments": ""}, "condition beta: no arguments"),
        ({"conditions__beta__arguments": 5}, "condition beta: the arguments must be text"),
        ({"conditions__beta__arguments": "--beta {gamma}"}, "condition beta: unknown placeholders"),
        ({"settings__condition_sizes__value": 0}, "condition_sizes: value must be a positive"),
        ({"settings__condition_sizes__source": ""}, "setting condition_sizes: no source"),
        (
            {"settings__request_capture": {"value": "csv"}},
            "setting request_capture: status must be",
        ),
        (
            {"steps__library_load_proof__command": "fakebench load --all {condition}"},
            "placeholders with no value in this step, which runs once for the job ['condition']",
        ),
        # refused where the condition's case is rendered, after the catalog
        pytest.param(
            {"conditions__beta__arguments": "--beta {lda} --c_equal_d"},
            "placeholder 'lda' has no value for this condition",
            marks=pytest.mark.generator,
        ),
        (
            {"conditions__beta__arguments": "--beta 0.5;true --c_equal_d"},
            "condition beta: words that are not plain arguments ['0.5;true']",
        ),
    ],
)
def test_a_condition_entry_is_checked_like_a_step(tmp_path, monkeypatch, change, words):
    with pytest.raises(InvalidArguments, match=re.escape(words)):
        _plan(tmp_path, monkeypatch, changes=change)


@pytest.mark.generator
def test_a_replacement_runner_keeps_its_own_options_in_a_condition(tmp_path, monkeypatch):
    # the fixture's runner is not the client, so an option only it knows is its own to read
    changes = {"conditions__beta__arguments": "--beta 0.5 --c_equal_d --custom"}
    _, _, out, plan = _plan(tmp_path, monkeypatch, changes=changes)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    beta = next(e for e in _document(out)["steps"]["timing"] if e.get("condition") == "beta")
    assert beta["options"].endswith("--beta 0.5 --c_equal_d --custom")


@pytest.mark.generator
def test_condition_flags_are_checked_on_the_commands_a_plan_renders(tmp_path, monkeypatch):
    assert evaluation.check_methodology(methodology(), HELP)[2]["validated"] is True
    # a flag no case emits need not be in the capture (no fixture library splits a kernel)
    unused = HELP.replace("  --workspace X\n", "")
    assert unused != HELP
    _, _, _, plan = _plan(tmp_path / "unused", monkeypatch, bench_help=unused)
    assert plan["label"] == "acceptance" and plan["flags_validated"] is True
    # one that a planned case emits must be
    missing = HELP.replace("  --bias_vector X\n", "")
    assert evaluation.check_methodology(methodology(), missing)[2]["validated"] is True
    with pytest.raises(InvalidArguments, match="flags absent .*--bias_vector"):
        _plan(tmp_path / "missing", monkeypatch, bench_help=missing)


@pytest.mark.generator
def test_a_library_without_the_epilogue_is_planned_without_those_conditions(tmp_path, monkeypatch):
    plain = {(LABEL, "TT"): {"header": fakes.PLAIN_HEADER}}
    _, _, out, plan = _plan(tmp_path, monkeypatch, overrides=plain)
    assert plan["label"] == "acceptance"
    document = _document(out)
    library = next(row for row in document["conditions"]["libraries"] if row["layout"] == "TT")
    rows = {row["condition"]: row for row in library["conditions"]}
    assert rows["bias"]["status"] == "excluded" and rows["bias"]["evidence"] == {"UseBias": 0}
    assert rows["beta"]["status"] == "planned" and rows["beta"]["cases"] == 2
    timed = {e.get("condition") for e in document["steps"]["timing"] if e["layout"] == "TT"}
    assert {"beta", "c_equals_d"} <= timed
    assert not {name for name in timed if name and name.startswith(("bias", "activation"))}


@pytest.mark.generator
def test_library_modes_reach_the_plan(tmp_path, monkeypatch):
    overrides = {
        (LABEL, "NT"): {"header": dict(fakes.HEADER, UseBeta=False)},
        (LABEL, "TN"): {"header": dict(fakes.HEADER, StridedBatched=False)},
    }
    _, _, out, plan = _plan(tmp_path, monkeypatch, overrides=overrides)
    document = _document(out)
    libraries = {row["layout"]: row for row in document["conditions"]["libraries"]}
    no_beta = {row["condition"]: row for row in libraries["NT"]["conditions"]}
    assert no_beta["c_differs_from_d"]["status"] == "excluded"
    assert no_beta["c_equals_d"]["cases"] == 2  # same memory with beta zero is still timed
    # For a library that needs a general batch the strided conditions are excluded, and the
    # one timing command of the methodology cannot serve it, which the plan says.
    general = {row["condition"]: row for row in libraries["TN"]["conditions"]}
    assert libraries["TN"]["mandatory"] == {"batch_layout": "general"}
    assert (
        general["padded_batch_strides"]["status"] == "excluded"
        and general["general_batched"]["status"] == "planned"
    )
    assert plan["label"] == "diagnostic"
    assert (
        f"base cases: {LABEL} TN: batch_layout is strided, not the general of the library's "
        "base request"
    ) in plan["diagnostic_reasons"]
    assert not any(f"base cases: {LABEL} NN" in reason for reason in plan["diagnostic_reasons"])


@pytest.mark.generator
def test_a_frozen_library_outside_the_covered_set_is_in_the_catalog(tmp_path, monkeypatch):
    unchecked = {(LABEL, "NN"): {"outcome": "written_not_loaded"}}
    _, _, out, plan = _plan(tmp_path, monkeypatch, overrides=unchecked, acknowledge=True)
    document = _document(out)
    assert [LABEL, "NN"] not in document["covered"]
    libraries = {row["layout"]: row for row in document["conditions"]["libraries"]}
    assert set(libraries) == set(fakes.LAYOUTS)  # every frozen file has a row
    assert libraries["NN"]["covered"] is False and libraries["NT"]["covered"] is True
    rows = libraries["NN"]["conditions"]
    assert rows and not [row for row in rows if row["status"] == "planned"]
    beta = next(row for row in rows if row["condition"] == "beta")
    assert (
        "the problem-type coverage check does not count it as covered "
        "(outcome written_not_loaded, loader check" in beta["reason"]
    )
    assert not [e for e in document["steps"]["timing"] if e["layout"] == "NN"]


def test_a_catalog_that_cannot_be_derived_makes_the_plan_diagnostic(tmp_path, monkeypatch):
    _, _, _, plan = _plan(tmp_path, monkeypatch, overrides={(LABEL, "NN"): {"header": None}})
    assert plan["label"] == "diagnostic" and plan["conditions"] == {"status": "unavailable"}
    assert "no ProblemType header" in plan["diagnostic_reasons"][0]
    assert acceptance._uncovered({"conditions": {"status": "unavailable", "reason": "why"}}) == [
        "no condition catalog: why"
    ]
    assert acceptance._uncovered({}) == ["no condition catalog: absent"]


@pytest.mark.generator
def test_a_workspace_condition_is_planned_when_a_kernel_splits(tmp_path, monkeypatch):
    kernels = [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]
    _, _, out, _ = _plan(tmp_path, monkeypatch, overrides={(LABEL, "NN"): {"solutions": kernels}})
    entry = next(e for e in _document(out)["steps"]["timing"] if e.get("condition") == "workspace")
    assert entry["request"] == {"workspace_bytes": 1 << 20}
    assert entry["options"].endswith(f"--workspace {1 << 20}")
    assert entry["outside_assumptions"] == ["workspace_bytes"]


@pytest.mark.generator
def test_a_plan_without_its_condition_cases_is_not_the_plan_that_was_issued(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch, acceptance_criteria=BAR)
    path = out / "evaluation/plan.json"
    document = _document(out)
    document["steps"]["timing"] = [e for e in document["steps"]["timing"] if not e.get("condition")]
    path.chmod(0o644)
    path.write_text(json.dumps(document, indent=1) + "\n")
    with pytest.raises(evaluation.EvaluationError, match="its retained receipt names"):
        evaluation.check_plan(out, evaluation.freeze_module.verify(out))
    # With the receipt rewritten to match, the plan is still not what its inputs produce.
    receipt = out / "evaluation/receipt.json"
    issued = dict(json.loads(receipt.read_text()), plan_sha256=evaluation._sha(path.read_bytes()))
    receipt.chmod(0o644)
    receipt.write_text(json.dumps(issued) + "\n")
    with pytest.raises(evaluation.EvaluationError, match="differs in steps"):
        evaluation.check_plan(out, evaluation.freeze_module.verify(out))
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "fail" and not gate["passes"]
    # and a plan that says a planned condition has no case fails the gate by itself
    thin = {
        "conditions": {
            "libraries": [
                {
                    "type": "a",
                    "layout": "NN",
                    "conditions": [
                        {"condition": "beta", "status": "planned", "cases": 0},
                        {"condition": "bias", "status": "excluded"},
                        {"condition": "c_equals_d", "status": "planned", "cases": 2},
                    ],
                }
            ]
        }
    }
    assert acceptance._uncovered(thin) == ["a NN: beta has no timing case"]


# --- the record has a UID on each side, the stated request replayed and both parities --------


@pytest.mark.generator
def test_complete_results_with_conditions_record_and_promote(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    recorded = _recorded(server, job, out, plan)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    timing = _document(out)["steps"]["timing"]
    zero_shot = [e for e in timing if e["side"] == "zero-shot"]
    assert any(e.get("condition") for e in zero_shot)
    parity, baseline = recorded["kernel_match"], recorded["baseline_kernel_match"]
    assert parity["status"] == "ok" and parity["agree"] == parity["cases"] == len(zero_shot)
    assert baseline["status"] == "ok" and baseline["agree"] == baseline["cases"] == len(zero_shot)
    # the bar is over the fresh cases; each condition is summarized apart
    bar = recorded["speedup"]
    assert bar["passes"] is True and bar["fresh"]["cases"] < len(zero_shot)
    assert {"beta", "bias_f32_r", "padded_batch_strides", "c_equals_d"} <= set(bar["conditions"])
    assert bar["conditions"]["beta"]["min_speedup"] == pytest.approx(1.2)
    assert bar["conditions"]["beta"]["measured"] == bar["conditions"]["beta"]["cases"] > 0
    acceptance_check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance_check["passes"], acceptance_check["checks"]
    assert acceptance_check["checks"]["baseline_kernel_match"]["status"] == "pass"


@pytest.mark.generator
def test_a_record_without_a_baseline_replay_is_incomplete_and_not_eligible(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    monkeypatch.setattr(evaluation, "predict_baseline", None)
    recorded = _recorded(server, job, out, plan)
    assert recorded["kernel_match"]["status"] == "ok"
    assert recorded["baseline_kernel_match"]["status"] == "unavailable"
    assert (
        "no CPU replay of the baseline library's dispatch"
        in recorded["baseline_kernel_match"]["reason"]
    )
    assert recorded["reasons"] == ["baseline kernel match: unavailable"]
    assert recorded["status"] == "checks_failed"
    check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert not check["passes"] and check["not_passed"] == ["results", "baseline_kernel_match"]
    # the bar itself is met and reported
    assert check["checks"]["acceptance_criteria"]["status"] == "pass"
    # a replay that predicts fewer cases than it was given, or fails, is none either
    timing = _document(out)["steps"]["timing"]
    given = sum(e["side"] == "baseline" and e["layout"] == "NN" for e in timing)

    def short(arch, pair, shapes):
        return [fakes.BASELINE_UID] * (len(shapes) - 1)

    monkeypatch.setattr(evaluation, "predict_baseline", short)
    check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert check["checks"]["baseline_kernel_match"] == {
        "status": "unavailable",
        "detail": f"the replay returned {given - 1} of {given} predictions",
    }

    def failing(arch, pair, shapes):
        raise RuntimeError("no model of the baseline's library families")

    monkeypatch.setattr(evaluation, "predict_baseline", failing)
    check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert check["checks"]["baseline_kernel_match"] == {
        "status": "unavailable",
        "detail": "RuntimeError: no model of the baseline's library families",
    }


def _first(rows, suffix, key="solution_uid"):
    return next(row for row in rows if row["id"].endswith(suffix) and key in row)


def _each(rows, suffix, **change):
    for row in rows:
        if row["id"].startswith("timing:") and row["id"].endswith(suffix):
            row.update(change)


RECORD_GAPS = [
    # the baseline side has a UID on every row, never a frozen kernel, and the dispatch's pick
    ("no-baseline-uid", lambda rows: _first(rows, ":baseline").pop("solution_uid"), ":baseline"),
    (
        "frozen-baseline",
        lambda rows: _first(rows, ":baseline").update(solution_uid=fakes.uid("f", "NT", 1)),
        "the baseline ran a kernel of the built library (SolutionUID 0ufNT1): timing:",
    ),
    (
        "other-baseline",
        lambda rows: _each(rows, ":baseline", solution_uid="x"),
        "baseline kernel match: mismatch",
    ),
    # a condition case is planned evidence like any other
    (
        "no-condition-row",
        lambda rows: rows.remove(_first(rows, "@beta:zero-shot")),
        "@beta:zero-shot",
    ),
    (
        "condition-options",
        lambda rows: _first(rows, "@beta:zero-shot").update(options="fakebench time --beta 0"),
        "the command differs from the planned one: timing:",
    ),
    # a reported request that differs from the planned one
    (
        "request",
        lambda rows: _first(rows, "@beta:zero-shot").update(request={"beta": 0.0, "batch": 1}),
        "beta launched 0.0, planned 0.5",
    ),
]


# The rows that edit the record of a condition case. A plan has one only with the catalog.
CONDITION_CASE_GAPS = ("no-condition-row", "condition-options", "request")


@pytest.mark.parametrize(
    "name, edit, words",
    [
        pytest.param(*gap, marks=pytest.mark.generator) if gap[0] in CONDITION_CASE_GAPS else gap
        for gap in RECORD_GAPS
    ],
    ids=[gap[0] for gap in RECORD_GAPS],
)
def test_each_gap_in_the_record_is_a_named_reason(tmp_path, monkeypatch, name, edit, words):
    server, job, out, plan = _plan(tmp_path, monkeypatch, acceptance_criteria=BAR)
    recorded = _recorded(server, job, out, plan, edit, name)
    assert recorded["status"] == "checks_failed"
    assert any(words in reason for reason in recorded["reasons"]), recorded["reasons"][:6]
    check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert not check["passes"] and "results" in check["not_passed"]


def test_a_missing_baseline_uid_is_counted_and_never_agreed(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch)

    def drop(rows):
        for row in rows:
            if row["id"].endswith(":baseline"):
                del row["solution_uid"]

    recorded = _recorded(server, job, out, plan, drop)
    baseline = recorded["baseline_kernel_match"]
    assert baseline["status"] == "mismatch" and baseline["agree"] == 0
    assert baseline["unlaunched"] == baseline["cases"]
    assert (
        sum(r.startswith("no SolutionUID reported:") for r in recorded["reasons"])
        == baseline["cases"]
    )


def test_a_plan_that_times_nothing_has_no_parity_on_either_side(tmp_path, monkeypatch):
    # no library passed its loader check, so none is covered and the plan has no case
    unchecked = {(LABEL, layout): {"outcome": "written_not_loaded"} for layout in fakes.LAYOUTS}
    server, job, out, plan = _plan(
        tmp_path, monkeypatch, overrides=unchecked, acknowledge=True, acceptance_criteria=BAR
    )
    assert plan["label"] == "diagnostic" and plan["counts"] == {"timing": 0}
    recorded = _recorded(server, job, out, plan)  # the load proof alone
    assert recorded["results"] == 1
    # agreement over no case is not an agreement
    assert recorded["kernel_match"] == {
        "status": "unavailable",
        "reason": "no planned zero-shot timing case",
    }
    assert recorded["baseline_kernel_match"] == {
        "status": "unavailable",
        "reason": "no planned baseline timing case",
    }
    assert recorded["reasons"] == [
        "kernel match: unavailable",
        "baseline kernel match: unavailable",
    ]
    assert recorded["status"] == "checks_failed"
    assert recorded["speedup"]["criteria"]["min_speedup"]["status"] == "unavailable"


def test_results_over_a_plan_without_a_catalog_have_no_parity_and_compare_no_request(
    tmp_path, monkeypatch
):
    headless = {(LABEL, "NN"): {"header": None}}
    server, job, out, plan = _plan(tmp_path, monkeypatch, overrides=headless)
    assert plan["conditions"] == {"status": "unavailable"}
    reported = []

    def capture(rows):  # one case of the library without a header reports the request it issued
        timed = next(row for row in rows if row["id"].startswith(f"timing:{LABEL}:NN:"))
        timed["request"] = {"beta": 0.0}
        reported.append(timed["id"])

    recorded = _recorded(server, job, out, plan, capture)
    parity = recorded["kernel_match"]
    assert parity["status"] == "unavailable" and set(parity) == {"status", "reason"}
    assert parity["reason"].startswith("EvaluationError: ")
    assert parity["reason"].endswith("the frozen library has no ProblemType header")
    # the request the case reported is named as not compared, not passed over
    assert recorded["reasons"] == [
        f"request not compared: {reported[0]}: EvaluationError",
        "kernel match: unavailable",
    ]
    assert recorded["status"] == "checks_failed"


@pytest.mark.generator
def test_parity_replays_the_request_each_command_states(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch)
    seen, calls = [], {}

    def replay(arch, logic_file, shapes):
        seen.extend(shapes)
        layout = Path(logic_file).stem.split("_")[-1]
        calls.setdefault(layout, []).append([shape["batch"] for shape in shapes])
        # another kernel for any request that reads C
        return [fakes.uid(LABEL, layout, 1 if shape["beta"] else 0) for shape in shapes]

    monkeypatch.setattr(evaluation, "predict", replay)
    recorded = _recorded(server, job, out, plan)
    assert all({"lda", "stride_d", "alpha_source", "c_equals_d"} <= set(shape) for shape in seen)
    stated = [shape for shape in seen if shape["beta"]]
    assert stated and all(shape["beta"] == 0.5 for shape in stated)
    assert {shape["c_equals_d"] for shape in stated} == {True, False}  # beta, and C apart from D
    planned = {evaluation._case_fields(e)[2]["batch"] for e in _document(out)["steps"]["timing"]}
    assert {shape["batch"] for shape in seen} == planned and max(planned) > 1  # each case's own
    # case by case, conditions included, the batch count each zero-shot command states
    stated_batches, batched_conditions = {}, set()
    for entry in _document(out)["steps"]["timing"]:
        if entry["side"] != "zero-shot":
            continue
        batch = int(re.search(r" --batch_count (\d+) ", entry["options"])[1])
        stated_batches.setdefault(entry["layout"], []).append(batch)
        if entry.get("condition") and batch > 1:
            batched_conditions.add(entry["condition"])
    assert set(calls) == set(stated_batches) == set(fakes.LAYOUTS)
    for layout, batches in stated_batches.items():
        assert calls[layout] and all(found == batches for found in calls[layout]), layout
    assert "padded_batch_strides" in batched_conditions
    padded = [shape for shape in seen if shape["lda"] not in (shape["m"], shape["k"])]
    assert padded and all(shape["ldd"] == shape["m"] + 3 for shape in padded)
    parity = recorded["kernel_match"]
    assert parity["status"] == "mismatch" and len(parity["mismatches"]) == len(stated)
    assert all(item["beta"] == 0.5 for item in parity["mismatches"])


@pytest.mark.generator
def test_a_batched_case_the_replay_cannot_decide_keeps_its_batch(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch)
    timing = [e for e in _document(out)["steps"]["timing"] if e["side"] == "zero-shot"]
    strided = next(e for e in timing if e.get("condition") == "padded_batch_strides")
    batch = int(re.search(r" --batch_count (\d+) ", strided["options"])[1])
    assert batch > 1  # a batch the challenge set sampled
    at_batch = [e for e in timing if f" --batch_count {batch} " in e["options"]]

    def replay(arch, logic_file, shapes):
        layout = Path(logic_file).stem.split("_")[-1]
        return [
            (
                {"unavailable": "automatic split unresolved"}
                if shape["batch"] == batch
                else fakes.uid(LABEL, layout, 0)
            )
            for shape in shapes
        ]

    monkeypatch.setattr(evaluation, "predict", replay)
    parity = _recorded(server, job, out, plan)["kernel_match"]
    assert parity["status"] == "unavailable" and not parity["mismatches"]
    assert parity["agree"] == parity["cases"] - len(at_batch)
    assert len(parity["undecided"]) == len(at_batch) > 0
    assert f"{len(at_batch)} cases have no replay: automatic split unresolved" in parity["reason"]
    assert all(item["batch"] == batch for item in parity["undecided"])
    assert any(item["stride_a"] > item["m"] * item["k"] for item in parity["undecided"])


@pytest.mark.generator
def test_a_case_the_replay_cannot_decide_is_unavailable_not_agreed(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch)

    def replay(arch, logic_file, shapes):
        layout = Path(logic_file).stem.split("_")[-1]
        return [
            (
                {"unavailable": "automatic split unresolved"}
                if shape["beta"]
                else fakes.uid(LABEL, layout, 0)
            )
            for shape in shapes
        ]

    monkeypatch.setattr(evaluation, "predict", replay)
    parity = _recorded(server, job, out, plan)["kernel_match"]
    assert parity["status"] == "unavailable" and parity["agree"] < parity["cases"]
    assert "cases have no replay: automatic split unresolved" in parity["reason"]
    assert parity["undecided"][0]["beta"] == 0.5 and not parity["mismatches"]


# Origami counts ``modeled`` CUs on a device that reports ``reported`` units to HIP. A gfx1201
# part reports one unit per two CUs.
@pytest.mark.parametrize(
    "arch, modeled, reported", [("some-arch", 96, 96), ("gfx942", 304, 304), ("gfx1201", 64, 32)]
)
def test_predict_admits_a_stated_request_and_marks_what_it_cannot_decide(
    tmp_path, monkeypatch, arch, modeled, reported
):
    import types

    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import scoring

    kernel = {"MacroTile0": 128, "MacroTile1": 128, "DepthU": 16, "CUOccupancy": 1}
    kernel["NumThreads"] = 256  # the launch-grid limit of the replay counts work items
    kernels = [
        dict(kernel, SolutionUID="split", GlobalSplitU=-1, _WorkspaceSizePerElemC=4),
        dict(kernel, SolutionUID="plain", GlobalSplitU=1, _WorkspaceSizePerElemC=0),
    ]
    header = dict(fakes.HEADER, DataType=4, ComputeDataType=0)
    logic = tmp_path / "library.yaml"
    logic.write_text(
        f"ProblemType: {json.dumps(header)}\nDefaultSolution: {{}}\n"
        f"Solutions: {json.dumps(kernels)}\n"
    )
    ranked = []

    admitted = []

    class Scorer(scoring.RuntimeScorer):
        """The scorer with its native module replaced: a device under uniform summation
        order, no selection refusal and a fixed ranking. ``admits`` is its own."""

        def __init__(self, arch, problem, snapshot=None):
            self.arch, self.problem_type, self.target = arch, problem, None
            self.native = types.SimpleNamespace(selection_refusals=self.no_refusal)
            policy = {"uniform_summation_order": True}
            device = {"kind": "properties", "multiProcessorCount": reported}
            self.profile = types.SimpleNamespace(
                compute_units=modeled, policy=policy, device=device
            )
            self.calls, self.undecided = 0, {}

        @staticmethod
        def no_refusal(target, problem, records, shapes):
            admitted.append([dict(shape) for shape in shapes])
            return [[None] * len(shapes) for _ in records]

        def native_order(self, solutions, size):
            ranked.append(size)
            return [0, 1]

    assert Scorer.admits is scoring.RuntimeScorer.admits
    monkeypatch.setattr(scoring, "RuntimeScorer", Scorer)

    def sketched(solution):
        """The part of the loader's record that the filter reads. The kernels here are
        sketches, not stored solutions, so the whole conversion is not theirs."""
        from tensilelite.ExecutionPolicy import resolve_policy

        return {"tileProcessingStrategy": resolve_policy(solution).strategy.value}

    monkeypatch.setattr(scoring, "loader_record", sketched)
    size = {"m": 128, "n": 128, "k": 4096, "batch": 1}
    request, _ = conditions.request_of("bench", size, "NN")
    plain = {**size, **conditions.replay_fields(request)}
    small = dict(plain, workspace_bytes=1 << 20)
    resolved = []

    def split(solution, problem_type, compute_units, m, n, batch, k):
        resolved.append(compute_units)
        return 64

    monkeypatch.setattr(models, "automatic_split", split)
    wider = dict(small, workspace_bytes=4 << 20)
    assert evaluation.predict(arch, logic, [plain, small, wider]) == [
        "split",  # no workspace stated, so the first kernel of the ranking
        "plain",  # 4 MiB of split workspace does not fit in 1 MiB
        "split",
    ]
    # The count HIP reports reaches the resolver, which converts it to Origami's itself.
    assert resolved == [reported, reported]
    # the scorer's filter was given the requests as stated, with that count
    assert admitted == [[dict(shape, compute_units=reported) for shape in (plain, small, wider)]]
    assert all(
        set(shape) == {"m", "n", "k", "batch"} for shape in ranked
    )  # the ranking reads sizes

    def unresolved(*_):
        raise models.ReplayUnavailable("automatic split unresolved: no launch mapping")

    monkeypatch.setattr(models, "automatic_split", unresolved)
    found = evaluation.predict(arch, logic, [plain, small])
    assert found[0] == "split"
    assert found[1] == {"unavailable": "automatic split unresolved: no launch mapping"}


def test_the_replay_takes_the_reported_count_from_the_record_or_from_origami(monkeypatch):
    """A record of device properties states the count HIP reports. Any other record states
    Origami's count, which TensileLite's ``reported_units`` converts or cannot."""
    import types

    from tensilelite.Kintsugi import automatic

    def scorer(arch, modeled, **device):
        profile = types.SimpleNamespace(device=device)
        return types.SimpleNamespace(arch=arch, compute_units=modeled, profile=profile)

    asked = []
    monkeypatch.setattr(automatic, "reported_units", lambda *device: asked.append(device))
    stated = scorer("gfx1201", 64, kind="properties", multiProcessorCount=32)
    assert evaluation._reported_units(stated) == 32 and not asked
    monkeypatch.setattr(automatic, "reported_units", lambda *device: asked.append(device) or 28)
    nominal = scorer("gfx1201", 56, kind="nominal", compute_units=56)
    assert evaluation._reported_units(nominal) == 28 and asked == [("gfx1201", 56)]
    monkeypatch.setattr(automatic, "reported_units", lambda *device: None)
    assert evaluation._reported_units(scorer("gfx1201", 57, kind="nominal")) is None


@pytest.mark.generator
def test_a_captured_request_is_compared_and_can_be_required(tmp_path, monkeypatch):
    capture = {
        "value": "the client's echoed arguments",
        "source": "fixture",
        "status": "documented",
    }
    server, job, out, plan = _plan(
        tmp_path, monkeypatch, changes={"settings__request_capture": capture}
    )
    timing = _document(out)["steps"]["timing"]
    assert _document(out)["request_capture"] == "the client's echoed arguments"
    recorded = _recorded(server, job, out, plan)
    assert recorded["status"] == "checks_failed"
    assert sum(r.startswith("no request reported: timing:") for r in recorded["reasons"]) == len(
        timing
    )

    def echo(rows):
        entries = {e["id"]: e for e in timing}
        for row in rows:
            if row["id"] in entries:
                # what the plan says the case states, and one field every case shares
                row["request"] = {"bias_source": "d", **(entries[row["id"]].get("request") or {})}

    assert _recorded(server, job, out, plan, echo, "echoed")["status"] == "checks_passed"

    def wrong(rows):
        echo(rows)
        _first(rows, "@beta:zero-shot")["request"]["beta"] = 0.0

    recorded = _recorded(server, job, out, plan, wrong, "wrong")
    assert [r for r in recorded["reasons"] if r.startswith("request mismatch")] == [
        next(r for r in recorded["reasons"] if "beta launched 0.0, planned 0.5" in r)
    ]


def test_a_ratio_that_is_not_finite_is_no_measurement(tmp_path, monkeypatch):
    server, job, out, plan = _plan(tmp_path, monkeypatch, acceptance_criteria=BAR)

    def overflow(rows):
        fresh = next(e for e in _document(out)["steps"]["timing"] if e["sample"] == "fresh")
        for row in rows:
            if row["id"].startswith(f"timing:{fresh['case']}:"):
                row["time_us"] = 1e-200 if row["id"].endswith(":zero-shot") else 1e308

    recorded = _recorded(server, job, out, plan, overflow)
    bar = recorded["speedup"]
    assert bar["fresh"]["measured"] == bar["fresh"]["cases"] - 1
    assert bar["fresh"]["min_speedup"] == pytest.approx(1.2)  # no infinite ratio entered it
    assert bar["criteria"]["min_speedup"]["status"] == "unavailable" and bar["passes"] is False
    check = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert check["checks"]["acceptance_criteria"]["status"] == "unavailable" and not check["passes"]


# --- dataset disclosure -----------------------------------------------------------------------


def _without(domains, pair):
    """``evaluation._domains`` as if the record of ``pair`` stated no domain."""

    def found(root, pairs):
        return {key: value for key, value in domains(root, pairs).items() if key != pair}

    return found


def _with_dataset(tmp_path, monkeypatch, text, name="suite.tsv", overrides=None):
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,), overrides=overrides)
    _challenge(server, job)
    sizes = json.loads((out / "evaluation/challenge/sizes.json").read_text())
    inside = next(s for s in sizes if s["layout"] == "NN" and s["sample"] == "fresh")
    path = tmp_path / name
    path.write_text(text.format(**inside))
    return _plan_call(server, job, dataset=str(path)), out


ROWS = (
    "type\ttranspose\tm\tn\tk\tbatch\tnote\n"
    "f8->b8/f32\tNN\t{m}\t{n}\t{k}\t{batch}\tSENTINEL-A\n"  # a planned case
    "f8->b8/f32\tNN\t96\t224\t240\t1\tSENTINEL-B\n"  # in the domain, not planned
    "f8->b8/f32\tNT\t5000000000\t8\t8\t1\tSENTINEL-C\n"  # M above the index limit
    "f8->b8/f32\tTN\t200000\t200000\t8\t1\tSENTINEL-D\n"  # operands above the memory budget
    "f64->f64/f64\tNN\t64\t64\t64\t1\tSENTINEL-E\n"  # a type the job did not build
    "f8->b8/f32\tNN\tmany\t64\t64\t1\tSENTINEL-F\n"  # no integer M
)
INDEX_MAX, BATCH_MAX = 2**32 - 1, 2**31 - 1
# what the fixture libraries record, the limits of ``shapes.domain`` for the fakes' device
DOMAIN = {
    "box": {"m": [1, INDEX_MAX], "n": [1, INDEX_MAX], "k": [1, INDEX_MAX], "batch": [1, BATCH_MAX]},
    "memory_budget_bytes": fakes.DEVICE["totalGlobalMem"],
}


@pytest.mark.generator
def test_a_registered_dataset_is_disclosed_by_counts_only(tmp_path, monkeypatch):
    plan, out = _with_dataset(tmp_path, monkeypatch, ROWS)
    assert plan["dataset"]["use"].startswith("registered only")
    found = plan["dataset"]["disclosure"]
    assert found["status"] == "disclosed" and found["format"] == "tsv"
    assert found["rows"] == 6 and found["unparsed"] == 1 and found["type_not_identified"] == 0
    assert found["matched_on"] == ["type", "layout", "m", "n", "k", "batch"]
    assert found["outside_plan"] == {
        "rows": 4,
        "reasons": {
            "size not among the planned cases": 3,
            "no frozen library for its type and layout": 1,
        },
    }
    assert found["outside_domain"] == {
        "rows": 2,
        "reasons": {
            f"m outside [1, {INDEX_MAX}]": 1,
            "packed operands exceed the memory budget": 1,
        },
        "domains": [DOMAIN],
        "domain_unknown": {"rows": 0, "libraries": []},
    }
    assert found["outside_both"] == 2
    text = (out / "evaluation/plan.json").read_text()
    shown = text.split('"dataset"')[1]
    for own in (plan["dataset"]["path"], plan["dataset"]["sha256"]):
        shown = shown.replace(own, "")  # the file's path and digest can hold any digits
    assert "SENTINEL" not in text and "224" not in shown
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    # the disclosure is part of the plan that was issued, and the plan holds
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]


def test_the_batch_is_part_of_a_planned_shape(tmp_path, monkeypatch):
    # condition cases are timed at fresh shapes, so they add no shape; another batch of a
    # planned M, N and K is not planned
    rows = ROWS + "f8->b8/f32\tNN\t{m}\t{n}\t{k}\t2147483000\tSENTINEL-G\n"
    plan, out = _with_dataset(tmp_path, monkeypatch, rows)
    found = plan["dataset"]["disclosure"]
    assert found["rows"] == 7
    assert found["outside_plan"]["reasons"]["size not among the planned cases"] == 4
    timing = _document(out)["steps"]["timing"]
    assert found["planned_shapes"] == len({(e["layout"], e["case"].split("@")[0]) for e in timing})
    assert found["planned_shapes"] == len({e["case"] for e in timing if not e.get("condition")})


def test_a_comma_separated_dataset_is_read_the_same_way(tmp_path, monkeypatch):
    plan, _ = _with_dataset(tmp_path, monkeypatch, ROWS.replace("\t", ","), name="suite.csv")
    found = plan["dataset"]["disclosure"]
    assert found["format"] == "csv" and found["rows"] == 6 and found["unparsed"] == 1
    assert found["outside_plan"]["rows"] == 4 and found["outside_domain"]["rows"] == 2


def test_a_recorded_domain_is_used_with_its_joint_limits(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import shapes

    domains = evaluation._domains

    def capped(root, pairs):  # as if every library had recorded a joint cap
        return {
            pair: shapes.capped(domain, max_mnk=1 << 20)
            for pair, domain in domains(root, pairs).items()
        }

    monkeypatch.setattr(evaluation, "_domains", capped)
    rows = ROWS.splitlines(keepends=True)[0]
    rows += "f8->b8/f32\tTN\t64\t64\t64\t8\tSENTINEL-G\nf8->b8/f32\tTN\t64\t64\t64\t1\tH\n"
    plan, _ = _with_dataset(tmp_path, monkeypatch, rows)
    found = plan["dataset"]["disclosure"]["outside_domain"]
    assert found["reasons"] == {"exceeds the max_mnk cap": 1}  # 8 * 64**3 is above the cap
    assert found["domains"][0]["box"]["m"] == [1, 1 << 20]


def test_a_box_with_a_batch_axis_is_used_as_recorded(tmp_path, monkeypatch):
    from .test_mechanized import ARCH

    # every library's record and certificate state a box of their own, batch 1 to 16
    box = {"m": [1, 32768], "n": [1, 32768], "k": [1, 65536], "batch": [1, 16]}
    recorded = fakes.shape_record(ARCH)
    change = {
        "sizes": dict(recorded["sizes"], box=box),
        "selection_check": {"domain": dict(recorded["selection_check"]["domain"], box=box)},
    }
    rows = (
        "type\ttranspose\tm\tn\tk\tbatch\tnote\n"
        "f8->b8/f32\tNN\t{m}\t{n}\t{k}\t{batch}\tSENTINEL-A\n"  # a planned case
        "f8->b8/f32\tNN\t96\t224\t240\t1\tSENTINEL-B\n"  # in the box, not planned
        "f8->b8/f32\tNT\t40000\t8\t8\t1\tSENTINEL-C\n"  # M above the box
        "f8->b8/f32\tTN\t64\t64\t64\t8\tSENTINEL-D\n"  # a batch inside its interval
        "f64->f64/f64\tNN\t64\t64\t64\t1\tSENTINEL-E\n"  # a type the job did not build
        "f8->b8/f32\tNN\tmany\t64\t64\t1\tSENTINEL-F\n"  # no integer M
    )
    above = "f8->b8/f32\tTN\t64\t64\t64\t32\tSENTINEL-G\n"  # a batch above its interval
    overrides = {(LABEL, layout): change for layout in fakes.LAYOUTS}
    plan, _ = _with_dataset(tmp_path, monkeypatch, rows + above, overrides=overrides)
    found = plan["dataset"]["disclosure"]
    assert found["rows"] == 7 and found["unparsed"] == 1
    assert found["outside_domain"] == {
        "rows": 2,
        "reasons": {"m outside [1, 32768]": 1, "batch outside [1, 16]": 1},
        "domains": [dict(DOMAIN, box=box)],
        "domain_unknown": {"rows": 0, "libraries": []},
    }
    # Without the batch above the interval only M is outside, and batch 8 is admitted. Without
    # the row that has no integer M every row is parsed.
    (tmp_path / "without").mkdir()
    parsed = "".join(rows.splitlines(keepends=True)[:-1])
    plan, _ = _with_dataset(tmp_path / "without", monkeypatch, parsed, overrides=overrides)
    found = plan["dataset"]["disclosure"]
    assert found["rows"] == 5 and found["unparsed"] == 0
    assert found["outside_domain"]["rows"] == 1
    assert found["outside_domain"]["reasons"] == {"m outside [1, 32768]": 1}
    assert found["outside_domain"]["domains"] == [dict(DOMAIN, box=box)]


@pytest.mark.generator
def test_a_library_without_a_recorded_domain_is_named_not_passed_over(tmp_path, monkeypatch):
    rows = ROWS + "f8->b8/f32\tNN\t5000000000\t8\t8\t1\tSENTINEL-G\n"
    monkeypatch.setattr(evaluation, "_domains", _without(evaluation._domains, (LABEL, "NN")))
    plan, _ = _with_dataset(tmp_path, monkeypatch, rows)
    found = plan["dataset"]["disclosure"]["outside_domain"]
    # the NN rows cannot be placed in a domain, so none of the three parsed ones counts as inside
    assert found["domain_unknown"] == {"rows": 3, "libraries": [f"{LABEL} NN"]}
    assert found["domains"] == [DOMAIN] and found["rows"] == 2  # the NT and TN rows
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"] == [f"dataset: no sampling domain recorded for {LABEL} NN"]


def test_a_record_without_a_usable_domain_has_none(tmp_path):
    from kintsugi.advisor.zeroshot import driver

    recorded = fakes.shape_record("some-arch")["sizes"]
    directory = tmp_path / driver.slug(LABEL)
    directory.mkdir()
    for layout, sizes in (("NN", recorded), ("NT", {}), ("TN", {"box": recorded["box"]})):
        (directory / f"record_{layout}.json").write_text(json.dumps({"sizes": sizes}))
    pairs = [(LABEL, layout) for layout in fakes.LAYOUTS]  # TT has no record at all
    assert list(evaluation._domains(tmp_path, pairs)) == [(LABEL, "NN")]


@pytest.mark.generator
def test_a_dataset_in_client_type_names_is_matched_on_the_frozen_headers(tmp_path, monkeypatch):
    header = dict(fakes.HEADER, DataTypeA=4, DataTypeB=4, DestDataType=4, ComputeDataType=0)
    overrides = {(LABEL, layout): {"header": header} for layout in fakes.LAYOUTS}
    rows = (
        "transA,transB,m,n,k,batch,a_type,b_type,d_type,compute_type\n"
        "N,N,{m},{n},{k},{batch},f16_r,f16_r,f16_r,f32_r\n"
        "T,N,{m},{n},{k},{batch},f16_r,f16_r,f16_r,f32_r\n"
        "N,N,{m},{n},{k},{batch},f32_r,f32_r,f32_r,f32_r\n"
    )
    plan, _ = _with_dataset(tmp_path, monkeypatch, rows, name="typed.csv", overrides=overrides)
    found = plan["dataset"]["disclosure"]
    assert found["matched_on"] == ["type", "layout", "m", "n", "k", "batch"]
    assert found["type_not_identified"] == 0
    assert found["outside_plan"]["reasons"] == {
        "size not among the planned cases": 1,  # the TN row, whose size is NN's
        "no frozen library for its type and layout": 1,
    }


def test_a_dataset_without_type_columns_says_its_rows_are_not_typed(tmp_path, monkeypatch):
    rows = json.dumps([{"M": 1, "N": 2, "K": 3}, {"sizem": 70000, "sizen": 2, "sizek": 3}])
    plan, _ = _with_dataset(
        tmp_path, monkeypatch, rows.replace("{", "{{").replace("}", "}}"), name="suite.json"
    )
    found = plan["dataset"]["disclosure"]
    assert found["format"] == "json" and found["matched_on"] == ["m", "n", "k", "batch"]
    assert found["rows"] == 2 and found["unparsed"] == 1  # the rows name M differently
    assert found["type_not_identified"] == 1
    assert found["outside_plan"]["reasons"] == {"size not among the planned cases": 1}


def test_an_unreadable_dataset_is_refused_and_a_large_one_is_not_read(tmp_path, monkeypatch):
    with pytest.raises(InvalidArguments, match="dataset: rows unreadable"):
        _with_dataset(tmp_path, monkeypatch, "[1, 2", name="broken.json")
    assert not list(tmp_path.rglob("plan.json"))
    # so is JSON that holds no list of row objects
    (tmp_path / "list").mkdir()
    with pytest.raises(InvalidArguments, match="dataset: rows unreadable: ValueError"):
        _with_dataset(tmp_path / "list", monkeypatch, "[1, 2]", name="list.json")
    assert not list(tmp_path.rglob("plan.json"))
    # above the read limit the same rows are never read, and the file is registered, not refused
    monkeypatch.setattr(evaluation, "MAX_DISCLOSED_BYTES", 4)
    (tmp_path / "large").mkdir()
    plan, _ = _with_dataset(tmp_path / "large", monkeypatch, "[1, 2", name="broken.json")
    assert plan["dataset"]["bytes"] == 5 and plan["dataset"]["disclosure"] == {
        "status": "undisclosed",
        "reason": "the dataset is larger than 4 bytes: its rows are not read",
        "gaps": ["dataset: the dataset is larger than 4 bytes: its rows are not read"],
    }


@pytest.mark.generator
def test_a_dataset_above_the_read_limit_is_registered_without_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "MAX_DISCLOSED_BYTES", 16)
    plan, _ = _with_dataset(tmp_path, monkeypatch, ROWS)
    assert (
        plan["dataset"]["disclosure"]["status"] == "undisclosed"
        and len(plan["dataset"]["sha256"]) == 64
    )
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"][0].startswith("dataset: the dataset is larger than 16 bytes")
