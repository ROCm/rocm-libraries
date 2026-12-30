# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of the run-time conditions of the default methodology.

They cover what a plan made from the default alone times, what it leaves to the base cases
and how an override states or removes a condition. CPU fakes only, under a library-free
session guard.
"""

import json
import re
from pathlib import Path

import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import conditions, evaluation, methodology

from . import test_mechanized as mechanized
from . import zeroshot_fakes as fakes
from .test_mechanized import (  # noqa: F401 - session_guard is the session fixture
    BAR,
    LABEL,
    _challenge,
    _frozen_job,
    _record,
    _replay,
    _rows,
    _write,
    build,
    session_guard,
)


def _source(path):
    """A hipBLASLt file, read at import because the tests run under a guard that denies some."""
    found = Path(__file__).resolve().parents[3] / path
    return found.read_text() if found.is_file() else None


CLIENT = _source("clients/bench/src/client.cpp")
ARGUMENTS = _source("clients/common/src/hipblaslt_arguments.cpp")
DOCUMENTS = {
    name: _source(name)
    for name in (
        "utilities/geko/geko/bench/log.py",
        "docs/how-to/how-to-use-hipblaslt-offline-tuning.rst",
        "docs/how-to/how-to-general-batched-gemm.rst",
        "docs/conceptual/hipblaslt-clients.rst",
        "clients/scripts/performance/problems/matmul_probset2_bench.yaml",
        "clients/bench/README.md",
    )
}
DEFAULT = methodology.default()
TIMING = DEFAULT["steps"]["timing"]["command"]
# The default's parameters are the product dashboard's values (the bench's default where it
# has none). Each is the value of the client's default request.
DASHBOARD = {
    "padded_leading_dimensions": {"padding": 0},
    "padded_batch_strides": {"padding": 0},
    "alpha_host_scalar": {"alpha": 1},
    "workspace": {"workspace_bytes": 128 << 20},
}
LEFT = "the value of the client's default request, which the base cases time"
# An override that takes those values away again.
REMOVED = {
    "conditions": {
        "alpha_host_scalar": None,
        "padded_leading_dimensions": {"parameters": None},
        "padded_batch_strides": {"parameters": None},
    }
}
# What a plan then names for a stock library.
UNSTATED = [
    "methodology: padded_leading_dimensions: conditions entry padded_leading_dimensions gives "
    "no integer parameter padding",
    "methodology: padded_batch_strides: conditions entry padded_batch_strides gives no integer "
    "parameter padding",
    "methodology: alpha_host_scalar: no conditions entry alpha_host_scalar",
]
# An override that states them, with values of this test.
STATED = {
    "conditions": {
        "alpha_host_scalar": {
            "arguments": "--alpha 2",
            "source": "a value of this test",
            "status": "owner-instruction",
        },
        "padded_leading_dimensions": {"parameters": {"padding": 3}},
        "padded_batch_strides": {"parameters": {"padding": 5}},
    }
}


@pytest.fixture(autouse=True)
def _fresh_sources():
    conditions.clear_cache()
    yield
    conditions.clear_cache()


def _planned(tmp_path, monkeypatch, libraries=None, **call):
    """Plan a frozen fixture job with the default methodology and the overrides of ``call``.

    Returns ``(server, job, out, plan, stored plan)``. ``libraries`` edits the fake libraries.
    """
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,), overrides=libraries)
    _challenge(server, job)
    plan = server.handlers.call("kintsugi_evaluation_plan", dict(job_id=job["job_id"], **call))
    return server, job, out, plan, json.loads((out / "evaluation/plan.json").read_text())


def _layered(tmp_path, monkeypatch, server, call, libraries=None, **arguments):
    """``_planned`` with the server's own overrides under the call's.

    Returns ``(job, plan, stored plan)``.
    """
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    fakes.install(monkeypatch, labels=(LABEL,), overrides=libraries)
    found = fakes.server(tmp_path, evaluation_overrides=server)
    job = build(found)
    _challenge(found, job)
    asked = dict(job_id=job["job_id"], methodology_overrides=call, **arguments)
    plan = found.handlers.call("kintsugi_evaluation_plan", asked)
    stored = Path(job["result"]["out_dir"]) / "evaluation/plan.json"
    return job, plan, json.loads(stored.read_text())


def _arguments(document, layout="NN"):
    """``{condition: the words its cases add to the base command}`` of one library, the same
    on each side."""
    found = {side: {} for side in methodology.SIDES}
    for entry in document["steps"]["timing"]:
        if entry.get("condition") and entry["layout"] == layout:
            words = entry["options"].partition(" --print_kernel_info ")[2]
            assert found[entry["side"]].setdefault(entry["condition"], words) == words
    assert found["zero-shot"] == found["baseline"]
    return found["zero-shot"]


def _rows_of(document, layout):
    library = next(row for row in document["conditions"]["libraries"] if row["layout"] == layout)
    return {row["condition"]: row for row in library["conditions"]}


def _planned_rows_hold(document):
    """Assert that every planned condition of every library has one fresh size on both sides,
    or none and the reason. Returns ``{layout: the conditions without a case}``."""
    timing = document["steps"]["timing"]
    fresh = {entry["case"] for entry in timing if entry["sample"] == "fresh"}
    unstated = {}
    for layout in fakes.LAYOUTS:
        for name, row in _rows_of(document, layout).items():
            if row["status"] != "planned":
                continue
            cases = [
                entry
                for entry in timing
                if entry.get("condition") == name and entry["layout"] == layout
            ]
            assert row["cases"] == (0 if "not_timed_because" in row else 1), row
            assert len(cases) == 2 * row["cases"]
            assert all(entry["case"].split("@")[0] in fresh for entry in cases)
        rows = _rows_of(document, layout).items()
        unstated[layout] = {name for name, row in rows if row.get("not_timed_because")}
    return unstated


# --- the default document --------------------------------------------------------------------


def test_the_default_states_every_condition_a_document_gives_arguments_for():
    stated = DEFAULT["conditions"]
    known = {found.setting or found.name: found for found in conditions.conditions()}
    assert set(stated) <= set(known)
    # Mode 2 of the alpha vector is never requested by the host, so no library is planned
    # under it.
    assert set(known) - set(stated) == {"alpha_vector_mode_2"}
    # A value the methodology must choose is a parameter. The default takes the alpha and the
    # paddings from the product dashboard's runs and the workspace from the bench's default.
    # Each is the value of the client's default request.
    given = {name: entry["parameters"] for name, entry in stated.items() if "parameters" in entry}
    assert given == DASHBOARD
    needing = [name for name, found in known.items() if found.parameters and name in stated]
    assert needing == ["padded_leading_dimensions", "padded_batch_strides", "workspace"]
    # the host alpha alone may be stated by the arguments themselves
    stating = {name: found.optional for name, found in known.items() if found.optional}
    assert stating == {"alpha_host_scalar": ("alpha",)}
    assert not [name for name, found in known.items() if found.optional and found.parameters]
    for name in (*needing, *stating):
        assert "parameter" in stated[name]["source"] and "override" in stated[name]["note"]
        assert "product dashboard" in stated[name]["source"]
        assert "the request the base cases" in stated[name]["note"]
        assert stated[name]["parameters"] == {
            key: conditions.BASE[key] for key in stated[name]["parameters"]
        }
    # the dashboard's records hold the alpha and the layout; they hold no workspace
    assert "bench's own default" in stated["workspace"]["source"]
    assert "have no such field" in stated["workspace"]["source"]
    assert DEFAULT["settings"]["condition_sizes"]["value"] == 1
    assert "request_capture" not in DEFAULT["settings"]
    assert TIMING.endswith(" --print_kernel_info {condition}")
    statuses = {name: entry["status"] for name, entry in stated.items()}
    # Only the value of a nonzero beta comes from other bench inputs than the product's, and
    # the workspace from the bench's default.
    assert {name for name, status in statuses.items() if status == "inferred"} == {
        "beta",
        "c_differs_from_d",
        "workspace",
    }
    assert set(statuses.values()) == {"documented", "inferred"}


def test_every_literal_of_the_default_conditions_is_in_a_document():
    literals = set()
    for entry in DEFAULT["conditions"].values():
        words = entry["arguments"].split()
        for option, value in zip(words, words[1:]):
            if option.startswith("--") and not value.startswith(("--", "{")):
                literals.add((option, value))
    assert literals == {
        ("--beta", "1"),
        ("--batch_mode", "1"),
        ("--scaleA", "1"),
        ("--scaleB", "1"),
        ("--scaleA", "2"),
        ("--scaleB", "2"),
        ("--scaleC", "1"),
        ("--scaleD", "1"),
    }
    if CLIENT is None or None in DOCUMENTS.values():
        pytest.skip("the hipBLASLt sources are not checked out")
    # a nonzero beta, as the bench inputs in the tree write it
    assert 'row["beta"] = float(beta)' in DOCUMENTS["utilities/geko/geko/bench/log.py"]
    tuning = DOCUMENTS["docs/how-to/how-to-use-hipblaslt-offline-tuning.rst"]
    assert re.search(r"hipblaslt-bench .*--beta 1\.000000", tuning)
    # the codes of the enumerated options, from the bench's option table
    options = conditions.bench_options()
    assert "1 = General Batched GEMM" in options["batch_mode"]["help"]
    for name in ("scaleA", "scaleB"):
        assert "1 = scalar, 2 = vector" in options[name]["help"]
    for name in ("scaleC", "scaleD"):
        assert options[name]["help"].endswith("0 = None, 1 = scalar")
    batched = DOCUMENTS["docs/how-to/how-to-general-batched-gemm.rst"]
    assert "./hipblaslt-bench --batch_mode 1" in batched
    probset = DOCUMENTS["clients/scripts/performance/problems/matmul_probset2_bench.yaml"]
    assert "scaleA: 2" in probset and "scaleB: 2" in probset
    # the guides also show options with example values, which are not values to time, and the
    # default takes none of them
    assert '"``--alpha 1.5``"' in batched and '"``--beta 0.5``"' in batched
    emulation = _source("docs/how-to/fp-emulation.rst")
    cap = 128 << 20  # the runtime's cap for a split reduction (models.MAX_GSU_WORKSPACE)
    stated = {int(size) for size in re.findall(r"--workspace (\d+)", emulation)}
    assert stated and min(stated) > cap  # no example of a small workspace
    # the client documentation and the bench's README list the scale options with a value
    for name in ("clients/bench/README.md", "docs/conceptual/hipblaslt-clients.rst"):
        for option in ("scaleA", "scaleB"):
            assert re.search(rf"^\s*--{option} <value>", DOCUMENTS[name], re.M), (name, option)


def test_the_default_parameters_are_the_clients_default_request():
    assert conditions.BASE == {"padding": 0, "alpha": 1, "workspace_bytes": 128 << 20}
    named = {
        name for found in conditions.conditions() for name in found.parameters + found.optional
    }
    assert named == set(conditions.BASE)  # every parameter has its value there
    # the bench's default workspace is the one the size model takes a request to have
    assumed = {item["name"]: item for item in models.request_assumptions()["assumptions"]}
    assert conditions.BASE["workspace_bytes"] == assumed["workspace_bytes"]["assumed"]
    assert conditions.BASE["workspace_bytes"] == models.MAX_GSU_WORKSPACE
    if CLIENT is None or ARGUMENTS is None:
        pytest.skip("the bench sources are not checked out")
    options = conditions.bench_options()
    assert options["alpha"]["default"] == 1.0 and options["alphai"]["default"] == 0.0
    # the default of --workspace is an expression that gives 128 MiB outside the bench's
    # tuning mode, which the timing command clears
    option = re.search(r'\("workspace",\s*value<size_t>\(&arg\.(\w+)\)->default_value\(', CLIENT)
    end = CLIENT.index('"Set fixed workspace memory size', option.end())
    assert " ".join(CLIENT[option.end() : end].split()) == (
        "tuningEnv && tuningMaxWorkSpace ? atoi(tuningMaxWorkSpace) : 128 * 1024 * 1024),"
    )
    assert 'tuningEnv = getenv("HIPBLASLT_TUNING_FILE")' in " ".join(CLIENT.split())
    assert "-u HIPBLASLT_TUNING_FILE " in TIMING
    assert f"{option[1]} = 128 * 1024 * 1024;" in ARGUMENTS  # and before any option is read


def test_the_default_conditions_pass_the_in_tree_help_capture():
    if DOCUMENTS["clients/bench/README.md"] is None:
        pytest.skip("the bench sources are not checked out")
    capture = methodology.Capture(DOCUMENTS["clients/bench/README.md"])
    options = conditions.bench_options()
    for entry in DEFAULT["conditions"].values():
        for word in entry["arguments"].split():
            if word.startswith("--"):
                # listed, and with a value exactly where the bench's parser reads one
                assert capture.arity[word] is not options[word[2:]]["flag"], word
    validation = methodology.check(DEFAULT, DOCUMENTS["clients/bench/README.md"])[2]
    assert validation["validated"] is True


# --- a plan made from the default alone ------------------------------------------------------

# A plan made from the default sizes each case and names its types from TensileLite's table of
# problem types (methodology._problem_type). The condition catalog of any plan, like a request
# read under a library's header, takes the data types from the generator
# (conditions._type_names). A test that needs such a plan or request carries the generator mark.


@pytest.mark.generator
def test_a_plan_from_the_default_alone_times_the_documented_conditions(tmp_path, monkeypatch):
    server, job, out, plan, document = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    assert plan["methodology"]["source"] == "built-in default"
    # Every condition a stock library admits has a value. Neither a parameter at the
    # dashboard's value, the command's own alpha 1 and beta 0 nor a base case is a reason.
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert _arguments(document) == {
        "beta": "--beta 1 --c_equal_d",
        "c_differs_from_d": "--beta 1",
        "c_equals_d": "--c_equal_d",
        "bias_f32_r": "--bias_vector --bias_type f32_r",
        "bias_f16_r": "--bias_vector --bias_type f16_r",
        "activation_gelu": "--activation_type gelu",
        "activation_relu": "--activation_type relu",
        "activation_silu": "--activation_type swish",
        "activation_clamp": "--activation_type clamp",
        "alpha_vector": "--scaleAlpha_vector",
    }
    timing = document["steps"]["timing"]
    assert all(" --alpha 1 --beta 0 " in entry["options"] for entry in timing)
    beta = next(entry for entry in timing if entry.get("condition") == "beta")
    assert beta["request"] == {"beta": 1.0, "c_equals_d": True}  # the later --beta counts
    # no planned condition of any library is left without a case
    assert _planned_rows_hold(document) == {layout: set() for layout in fakes.LAYOUTS}
    for layout in fakes.LAYOUTS:
        # what the default leaves at the dashboard's value is excluded with the parameter, and
        # no case states it because the base cases are its cases
        left = {
            name: row["evidence"]
            for name, row in _rows_of(document, layout).items()
            if row["status"] == "excluded" and LEFT in row["reason"]
        }
        stock = ("padded_leading_dimensions", "padded_batch_strides", "alpha_host_scalar")
        assert left == {name: {"parameters": DASHBOARD[name]} for name in stock}
        for name in stock:
            row = _rows_of(document, layout)[name]
            assert f"another value in conditions.{name}.parameters" in row["reason"]
            assert "cases" not in row and "not_timed_because" not in row
    assert not [entry for entry in timing if entry.get("condition") in DASHBOARD]
    base = [entry["options"] for entry in timing if not entry.get("condition")]
    assert base and not [
        word for options in base for word in ("--ld", "--stride", "--workspace") if word in options
    ]
    assert plan["conditions"] == document["conditions"]["counts"]
    listed = [
        row for library in document["conditions"]["libraries"] for row in library["conditions"]
    ]
    assert plan["conditions"] == {
        status: sum(row["status"] == status for row in listed) for status in ("planned", "excluded")
    }
    # the stored plan is what its inputs produce, and its conditions are covered
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "pass", gate["checks"]["plan"]


@pytest.mark.generator
def test_a_default_without_its_parameters_names_what_it_cannot_state(tmp_path, monkeypatch):
    server, job, out, plan, document = _planned(
        tmp_path, monkeypatch, acceptance_criteria=BAR, methodology_overrides=REMOVED
    )
    # Diagnostic for the conditions without a value and for nothing else. Neither the
    # command's own alpha 1 and beta 0 nor a base case is a reason.
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == UNSTATED
    assert _arguments(document) == _arguments(_default_plan(tmp_path / "default", monkeypatch))
    names = {"padded_leading_dimensions", "padded_batch_strides", "alpha_host_scalar"}
    # every library plans them without a case and gives the reason
    assert _planned_rows_hold(document) == {layout: names for layout in fakes.LAYOUTS}
    for layout in fakes.LAYOUTS:
        rows = _rows_of(document, layout)
        assert all(rows[name]["status"] == "planned" and rows[name]["cases"] == 0 for name in names)
    assert not [e for e in document["steps"]["timing"] if e.get("condition") in names]
    # the stored plan is what its inputs produce, and it cannot count for acceptance
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "fail" and not gate["passes"]


def _default_plan(tmp_path, monkeypatch):
    return _planned(tmp_path, monkeypatch)[4]


@pytest.mark.generator
def test_the_default_leaves_a_split_kernel_the_benchs_own_workspace(tmp_path, monkeypatch):
    split = [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]
    libraries = {(LABEL, "NT"): {"solutions": split}}
    _, _, _, plan, document = _planned(tmp_path / "default", monkeypatch, libraries=libraries)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    row = _rows_of(document, "NT")["workspace"]
    assert row["status"] == "excluded" and LEFT in row["reason"]
    assert row["evidence"] == {"parameters": {"workspace_bytes": 128 << 20}}
    assert not [e for e in document["steps"]["timing"] if e.get("condition") == "workspace"]
    none = _rows_of(document, "NN")["workspace"]  # no kernel splits, the library's own reason
    assert none["status"] == "excluded" and "no kernel of the library" in none["reason"]
    # without the parameter the plan names the size it cannot state
    removed = {"conditions": {**REMOVED["conditions"], "workspace": {"parameters": None}}}
    _, _, _, plan, document = _planned(
        tmp_path / "removed", monkeypatch, libraries=libraries, methodology_overrides=removed
    )
    words = (
        "methodology: workspace: conditions entry workspace gives no integer parameter "
        "workspace_bytes"
    )
    assert plan["diagnostic_reasons"] == [*UNSTATED, words]
    assert _rows_of(document, "NT")["workspace"]["cases"] == 0
    assert _rows_of(document, "NN")["workspace"]["status"] == "excluded"  # no kernel splits
    # a size above the bench's default is neither that default nor a small workspace
    large = {"conditions": {"workspace": {"parameters": {"workspace_bytes": 1 << 30}}}}
    _, _, _, plan, document = _planned(
        tmp_path / "large", monkeypatch, libraries=libraries, methodology_overrides=large
    )
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == [
        "methodology: workspace: workspace_bytes is 1073741824: it must be below the cap"
    ]
    assert _rows_of(document, "NT")["workspace"]["not_timed_because"]


@pytest.mark.generator
def test_the_default_states_the_modes_a_library_may_enable(tmp_path, monkeypatch):
    libraries = {
        (LABEL, "NT"): {"header": dict(fakes.HEADER, UseScaleAB="Scalar")},
        (LABEL, "TN"): {
            "header": dict(fakes.HEADER, UseScaleAB="Vector", UseScaleCD=True, UseScaleAlphaVec=5)
        },
        (LABEL, "TT"): {"header": dict(fakes.HEADER, StridedBatched=False)},
    }
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, libraries=libraries)
    assert _arguments(document, "NT")["scale_ab_scalar"] == "--scaleA 1 --scaleB 1"
    rich = _arguments(document, "TN")
    assert rich["scale_ab_vector"] == "--scaleA 2 --scaleB 2"
    assert rich["scale_cd"] == "--scaleC 1 --scaleD 1"
    assert rich["alpha_device_scalar"] == "--device_scalar_alpha"
    general = _arguments(document, "TT")
    assert general == {"general_batched": "--batch_mode 1"}
    case = next(e for e in document["steps"]["timing"] if e.get("condition") == "general_batched")
    assert evaluation._case_fields(case)[2]["batch"] > 1  # at a batched fresh size
    # a library that needs a general batch still needs a timing command of its own
    others = [reason for reason in plan["diagnostic_reasons"] if f"{LABEL} TT" not in reason]
    assert [reason for reason in others if "strided" not in reason] == []
    # nothing is left to base cases that do not issue that library's base request
    rows = _rows_of(document, "TT")
    for name in ("padded_leading_dimensions", "alpha_host_scalar"):
        assert rows[name]["status"] == "planned" and rows[name]["cases"] == 0
        assert rows[name]["not_timed_because"] == [
            f"the base cases of {LABEL} TT do not issue the base request it is left to"
        ]
    assert _rows_of(document, "NT")["alpha_host_scalar"]["status"] == "excluded"


# --- overrides -------------------------------------------------------------------------------


@pytest.mark.generator
def test_an_override_states_what_the_default_leaves_out(tmp_path, monkeypatch):
    server, job, out, plan, document = _planned(
        tmp_path, monkeypatch, acceptance_criteria=BAR, methodology_overrides=STATED
    )
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert plan["methodology"]["source"] == "built-in default with overrides"
    changed = {change["path"]: change["to"] for change in plan["methodology"]["overridden"]}
    # the default holds each entry, so an override changes the fields it names
    assert changed == {
        **{
            f"conditions.alpha_host_scalar.{field}": value
            for field, value in STATED["conditions"]["alpha_host_scalar"].items()
        },
        "conditions.padded_leading_dimensions.parameters.padding": 3,
        "conditions.padded_batch_strides.parameters.padding": 5,
    }
    record, default = document["methodology"]["document"]["conditions"], DEFAULT["conditions"]
    assert {name: record[name] for name in default if name not in STATED["conditions"]} == {
        name: entry for name, entry in default.items() if name not in STATED["conditions"]
    }
    # a parameter an override gives keeps the documented arguments and takes the caller's value
    padded = record["padded_leading_dimensions"]
    assert padded["arguments"] == default["padded_leading_dimensions"]["arguments"]
    assert padded["status"] == "override" and padded["source"] == "call override"
    assert record["alpha_host_scalar"]["status"] == "owner-instruction"
    timing = document["steps"]["timing"]
    alpha = next(entry for entry in timing if entry.get("condition") == "alpha_host_scalar")
    assert alpha["options"].endswith(" --print_kernel_info --alpha 2")
    assert " --alpha 1 --beta 0 " in alpha["options"] and alpha["request"] == {"alpha": 2.0}
    padded = next(e for e in timing if e.get("condition") == "padded_leading_dimensions")
    size = evaluation._case_fields(padded)[2]
    assert padded["request"]["ldd"] == size["m"] + 3
    strided = next(e for e in timing if e.get("condition") == "padded_batch_strides")
    size = evaluation._case_fields(strided)[2]
    assert size["batch"] > 1 and strided["request"]["stride_d"] == size["m"] * size["n"] + 5
    # results recorded under that plan are complete, each condition summarized apart
    receipt = plan["plan_sha256"]
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    assert {"beta", "alpha_host_scalar", "padded_batch_strides"} <= set(
        recorded["speedup"]["conditions"]
    )


@pytest.mark.generator
def test_an_override_of_a_parameter_times_its_condition(tmp_path, monkeypatch):
    split = {(LABEL, "NT"): {"solutions": [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]}}
    call = {
        "conditions": {
            "alpha_host_scalar": {"parameters": {"alpha": 2.5}},
            "padded_leading_dimensions": {"parameters": {"padding": 3}},
            "padded_batch_strides": {"parameters": {"padding": 5}},
            "workspace": {"parameters": {"workspace_bytes": 1 << 20}},
        }
    }
    _, _, _, plan, document = _planned(
        tmp_path / "all",
        monkeypatch,
        libraries=split,
        acceptance_criteria=BAR,
        methodology_overrides=call,
    )
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    changed = {change["path"]: change for change in plan["methodology"]["overridden"]}
    assert {path: (change["from"], change["to"]) for path, change in changed.items()} == {
        "conditions.alpha_host_scalar.parameters.alpha": (1, 2.5),
        "conditions.padded_leading_dimensions.parameters.padding": (0, 3),
        "conditions.padded_batch_strides.parameters.padding": (0, 5),
        "conditions.workspace.parameters.workspace_bytes": (128 << 20, 1 << 20),
    }
    record = document["methodology"]["document"]["conditions"]
    for name in DASHBOARD:
        # the arguments stay the default's; the value and its provenance are the caller's
        assert record[name]["arguments"] == DEFAULT["conditions"][name]["arguments"]
        assert record[name]["status"] == "override" and record[name]["source"] == "call override"
        row = _rows_of(document, "NT")[name]
        assert row["status"] == "planned" and row["cases"] == 1, row
    timing = document["steps"]["timing"]
    alpha = next(entry for entry in timing if entry.get("condition") == "alpha_host_scalar")
    assert alpha["options"].endswith(" --print_kernel_info --alpha 2.5")
    assert " --alpha 1 --beta 0 " in alpha["options"] and alpha["request"] == {"alpha": 2.5}
    padded = next(e for e in timing if e.get("condition") == "padded_leading_dimensions")
    assert padded["request"]["ldd"] == evaluation._case_fields(padded)[2]["m"] + 3
    strided = next(e for e in timing if e.get("condition") == "padded_batch_strides")
    size = evaluation._case_fields(strided)[2]
    assert size["batch"] > 1 and strided["request"]["stride_d"] == size["m"] * size["n"] + 5
    small = next(entry for entry in timing if entry.get("condition") == "workspace")
    assert small["options"].endswith(" --workspace 1048576") and small["layout"] == "NT"
    assert small["request"] == {"workspace_bytes": 1 << 20}
    # with one input alone, the others stay at the dashboard's values, left to the base cases
    one = {"conditions": {"alpha_host_scalar": {"parameters": {"alpha": 2}}}}
    _, _, _, plan, document = _planned(tmp_path / "one", monkeypatch, methodology_overrides=one)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    rows = _rows_of(document, "NN")
    assert rows["alpha_host_scalar"]["status"] == "planned" and rows["alpha_host_scalar"]["cases"]
    assert _arguments(document)["alpha_host_scalar"] == "--alpha 2"
    for name in ("padded_leading_dimensions", "padded_batch_strides"):
        assert rows[name]["status"] == "excluded" and LEFT in rows[name]["reason"]
    # the dashboard's own value, stated by a call, is the default again
    same = {"conditions": {"alpha_host_scalar": {"parameters": {"alpha": 1}}}}
    _, _, _, plan, document = _planned(tmp_path / "same", monkeypatch, methodology_overrides=same)
    assert plan["label"] == "acceptance" and plan["methodology"]["overridden"] == []
    assert plan["methodology"]["source"] == "built-in default"
    assert _rows_of(document, "NN")["alpha_host_scalar"]["status"] == "excluded"


@pytest.mark.generator
def test_an_override_inserts_what_another_removed(tmp_path, monkeypatch):
    # on a server without the default's values, the call's override adds whole entries
    _, plan, document = _layered(tmp_path, monkeypatch, REMOVED, STATED, acceptance_criteria=BAR)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    by = {"server": {}, "call": {}}
    for change in plan["methodology"]["overridden"]:
        by[change["by"]][change["path"]] = (change["from"], change["to"])
    default = DEFAULT["conditions"]
    assert by["server"] == {
        "conditions.alpha_host_scalar": (default["alpha_host_scalar"], None),
        "conditions.padded_leading_dimensions.parameters": ({"padding": 0}, None),
        "conditions.padded_batch_strides.parameters": ({"padding": 0}, None),
    }
    assert by["call"] == {
        "conditions.alpha_host_scalar": (None, STATED["conditions"]["alpha_host_scalar"]),
        "conditions.padded_leading_dimensions.parameters": (None, {"padding": 3}),
        "conditions.padded_batch_strides.parameters": (None, {"padding": 5}),
    }
    assert _arguments(document)["alpha_host_scalar"] == "--alpha 2"
    rows = _rows_of(document, "NN")
    assert all(rows[name]["cases"] == 1 for name in STATED["conditions"])


@pytest.mark.generator
def test_a_call_that_states_no_padding_leaves_the_condition_to_the_base_cases(
    tmp_path, monkeypatch
):
    zero = {"padded_batch_strides": {"parameters": {"padding": 0}}}
    call = {"conditions": {**STATED["conditions"], **zero}}
    server, job, _, plan, document = _planned(
        tmp_path, monkeypatch, acceptance_criteria=BAR, methodology_overrides=call
    )
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    # the value is the default's, so no change of it is recorded
    paths = [change["path"] for change in plan["methodology"]["overridden"]]
    assert not [path for path in paths if "padded_batch_strides" in path]
    for layout in fakes.LAYOUTS:
        rows = _rows_of(document, layout)
        strided = rows["padded_batch_strides"]
        assert strided["status"] == "excluded" and LEFT in strided["reason"]
        assert strided["evidence"] == {"parameters": {"padding": 0}}
        assert "cases" not in strided and "not_timed_because" not in strided  # no case is counted
        assert rows["padded_leading_dimensions"]["cases"] == 1  # padding 3 is timed
        assert rows["alpha_host_scalar"]["cases"] == 1  # stated by the arguments, so timed
    timing = document["steps"]["timing"]
    assert not [entry for entry in timing if entry.get("condition") == "padded_batch_strides"]
    for layout in fakes.LAYOUTS:
        assert _arguments(document, layout)["alpha_host_scalar"] == "--alpha 2"
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "pass", gate["checks"]["plan"]
    assert not gate["passes"]  # no result is recorded


@pytest.mark.generator
def test_without_a_batched_size_the_default_asks_for_no_strided_case(tmp_path, monkeypatch):
    drawn = evaluation.challenge_module.draw
    hole = evaluation.challenge_module.KNOWN_FAILING

    def unbatched(*args, **kwargs):  # every size has batch 1
        found = drawn(*args, **kwargs)
        return dict(found, sizes=[size for size in found["sizes"] if size.get("batch", 1) == 1])

    def holes(*args, **kwargs):  # every batched size is a known failing one, none is fresh
        found = drawn(*args, **kwargs)
        sizes = [
            dict(size, sample=hole) if size.get("batch", 1) > 1 else size for size in found["sizes"]
        ]
        return dict(found, sizes=sizes)

    def batched(document, layout):
        """Whether a base case of the library is a batch."""
        return any(
            evaluation._case_fields(entry)[2]["batch"] > 1
            for entry in document["steps"]["timing"]
            if not entry.get("condition") and entry["layout"] == layout
        )

    asked = {"conditions": {"padded_batch_strides": {"parameters": {"padding": 5}}}}
    for name, draw, base in (("unbatched", unbatched, False), ("holes", holes, True)):
        monkeypatch.setattr(evaluation.challenge_module, "draw", draw)
        _, _, out, plan, document = _planned(tmp_path / name, monkeypatch)
        timing = document["steps"]["timing"]
        fresh = [entry for entry in timing if entry["sample"] == "fresh" or not base]
        assert fresh and all(evaluation._case_fields(entry)[2]["batch"] == 1 for entry in fresh)
        # zero padding asks for nothing, so the plan is not diagnostic for the strides
        assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
        for layout in fakes.LAYOUTS:
            rows = _rows_of(document, layout)
            strided = rows["padded_batch_strides"]
            assert strided["status"] == "excluded"
            assert strided["evidence"] == {"parameters": {"padding": 0}}
            # the row says that the base cases time the strides only where one is a batch
            assert batched(document, layout) is base
            assert (LEFT in strided["reason"]) is base
            assert (
                "no base case of the library has a batch above 1: no case issues such a "
                "request" in strided["reason"]
            ) is not base
            # the conditions that need no batch are left to the base cases
            for other in ("padded_leading_dimensions", "alpha_host_scalar"):
                assert rows[other]["status"] == "excluded" and LEFT in rows[other]["reason"]
        check = evaluation.freeze_module.verify(out)
        assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]
        # a padding that is asked for has no fresh size to be timed at, and the plan names it
        _, _, _, plan, document = _planned(
            tmp_path / f"{name}-asked", monkeypatch, methodology_overrides=asked
        )
        assert plan["label"] == "diagnostic" and sorted(plan["diagnostic_reasons"]) == sorted(
            f"methodology: padded_batch_strides: no evaluation size of {LABEL} {layout} fits it"
            for layout in fakes.LAYOUTS
        )
        for layout in fakes.LAYOUTS:
            strided = _rows_of(document, layout)["padded_batch_strides"]
            assert strided["status"] == "planned" and strided["cases"] == 0
            assert strided["not_timed_because"]


@pytest.mark.generator
def test_a_base_request_the_plan_rejects_times_nothing_for_the_default(tmp_path, monkeypatch):
    # no condition is left to base cases that issue another alpha
    command = TIMING.replace(" --alpha 1 ", " --alpha 2 ")
    assert command != TIMING
    call = {"steps": {"timing": {"command": command}}}
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, methodology_overrides=call)
    assert plan["label"] == "diagnostic"
    assert any(reason.startswith("base cases: ") for reason in plan["diagnostic_reasons"])
    names = ("padded_leading_dimensions", "padded_batch_strides", "alpha_host_scalar")
    for layout in fakes.LAYOUTS:
        rows = _rows_of(document, layout)
        for name in names:
            assert rows[name]["status"] == "planned" and rows[name]["cases"] == 0
            assert rows[name]["not_timed_because"] == [
                f"the base cases of {LABEL} {layout} do not issue the base request it is left to"
            ]
    assert not [
        row
        for layout in fakes.LAYOUTS
        for row in _rows_of(document, layout).values()
        if row["status"] == "excluded" and "parameters" in row["evidence"]
    ]


@pytest.mark.generator
def test_only_the_shipped_default_leaves_a_condition_to_the_base_cases(tmp_path, monkeypatch):
    # given as a replacement, the same document is the caller's own recipe, which states a
    # value to time for each condition, or the plan names it
    copy = json.loads(json.dumps(DEFAULT))
    _, _, _, plan, document = _planned(tmp_path / "replaced", monkeypatch, methodology=copy)
    assert plan["methodology"]["source"] == "replacement (call)"
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == [
        *UNSTATED[:2],
        "methodology: alpha_host_scalar: alpha is 1.0: it must be not 1",
    ]
    names = {"padded_leading_dimensions", "padded_batch_strides", "alpha_host_scalar"}
    assert _planned_rows_hold(document) == {layout: names for layout in fakes.LAYOUTS}
    # The defaults of another executable than the bench the default is written for are not
    # known to be the client's. The bench's name among the words of another executable's
    # command does not make it the bench.
    others = (
        "otherbench",
        "otherbench --like hipblaslt-bench",
        "TOOL=bin/hipblaslt-bench otherbench",
    )
    for index, other in enumerate(others):
        command = TIMING.replace(" hipblaslt-bench ", f" {other} ")
        assert command != TIMING and methodology.runner_of(command) is None
        call = {"steps": {"timing": {"command": command}}}
        _, _, _, plan, document = _planned(
            tmp_path / f"runner{index}", monkeypatch, methodology_overrides=call
        )
        assert plan["methodology"]["source"] == "built-in default with overrides"
        assert plan["label"] == "diagnostic"
        named = {reason.split(": ")[1] for reason in plan["diagnostic_reasons"]}
        assert names <= named, plan["diagnostic_reasons"]
        assert not [
            row
            for layout in fakes.LAYOUTS
            for row in _rows_of(document, layout).values()
            if row["status"] == "excluded" and LEFT in row["reason"]
        ]
    # such an executable may read an option joined to its value, and the padding a call gives
    # is the one the case requests
    joined = {
        "arguments": "--lda={lda} --ldb={ldb} --ldc={ldc} --ldd={ldd}",
        "parameters": {"padding": 3},
    }
    call = {
        "steps": {"timing": {"command": TIMING.replace(" hipblaslt-bench ", " otherbench ")}},
        "conditions": {**STATED["conditions"], "padded_leading_dimensions": joined},
    }
    _, _, _, plan, document = _planned(tmp_path / "joined", monkeypatch, methodology_overrides=call)
    assert not [r for r in plan["diagnostic_reasons"] if "padded_leading_dimensions" in r]
    for layout in fakes.LAYOUTS:
        assert _rows_of(document, layout)["padded_leading_dimensions"]["cases"] == 1
    padded = next(
        entry
        for entry in document["steps"]["timing"]
        if entry.get("condition") == "padded_leading_dimensions"
    )
    size = evaluation._case_fields(padded)[2]
    assert padded["options"].endswith(f" --ldc={size['m'] + 3} --ldd={size['m'] + 3}")
    assert padded["request"]["ldd"] == size["m"] + 3
    assert methodology.runner_of(TIMING) is methodology.RUNNERS["hipblaslt-bench"]
    assert methodology.runner_of("env -u X /opt/bin/hipblaslt-bench -m {m}") is not None
    assert methodology.runner_of("--no-executable") is None
    # The bench itself is the bench only without its tuning mode, in which its default
    # workspace is another. A command that keeps the tuning file is refused.
    kept = TIMING.replace("-u HIPBLASLT_TUNING_FILE ", "")
    set_ = TIMING.replace(
        " HIPBLASLT_TENSILE_LIBPATH=", " HIPBLASLT_TUNING_FILE=t HIPBLASLT_TENSILE_LIBPATH="
    )
    for index, command in enumerate((kept, set_)):
        assert command != TIMING
        _refused(
            tmp_path / f"tuning{index}",
            monkeypatch,
            {"steps": {"timing": {"command": command}}},
            "the command starts with env -u HIPBLASLT_TUNING_FILE",
        )


@pytest.mark.generator
def test_a_parameter_the_arguments_do_not_use_is_named(tmp_path, monkeypatch):
    def entry(name="alpha_host_scalar", **fields):
        return {"conditions": {name: fields}}

    def other(value, field="alpha", name="alpha", key="alpha_host_scalar"):
        return [
            f"methodology: {key}: conditions entry {key} gives parameter {name} {value}, and a "
            f"case of its arguments requests another {field}"
        ]

    # A server states the alpha in the arguments and a call gives the parameter another value.
    # The plan would record 3 and time 2.
    literal, asked = entry(arguments="--alpha 2"), entry(parameters={"alpha": 3})
    _, plan, document = _layered(tmp_path / "call", monkeypatch, literal, asked)
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == other(3)
    assert _rows_of(document, "NN")["alpha_host_scalar"]["cases"] == 0
    assert "alpha_host_scalar" not in _arguments(document)
    # the other way round, a server gives the parameter and a call states the alpha
    _, plan, _ = _layered(tmp_path / "server", monkeypatch, asked, literal)
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == other(3)
    # A call that gives the default's own value beside a server's arguments asks for it, and
    # the plan would record 1 and time 2. Once the server took the value away, and once it
    # kept it, so that the call changes nothing in the document.
    bare = entry(arguments="--alpha 2", parameters=None)
    for name, server in (("back", bare), ("again", literal)):
        _, plan, _ = _layered(tmp_path / name, monkeypatch, server, entry(parameters={"alpha": 1}))
        assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == other(1), name
        changes = [c for c in plan["methodology"]["overridden"] if c["by"] == "call"]
        assert bool(changes) is (name == "back")
    # the value the server's arguments state, given by the call, is no other value
    agreed = entry(parameters={"alpha": 2})
    _, plan, document = _layered(tmp_path / "agreed", monkeypatch, literal, agreed)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert _arguments(document)["alpha_host_scalar"] == "--alpha 2"
    # an alpha a call gives is a number, also beside arguments that hold no placeholder, and
    # not text that happens to render the same request
    for index, text in enumerate(("2", "3 --alpha 2")):
        _, plan, document = _layered(
            tmp_path / f"text{index}", monkeypatch, literal, entry(parameters={"alpha": text})
        )
        assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == [
            "methodology: alpha_host_scalar: conditions entry alpha_host_scalar gives no "
            "numeric parameter alpha"
        ]
        for layout in fakes.LAYOUTS:  # no alpha case is issued
            assert _rows_of(document, layout)["alpha_host_scalar"]["cases"] == 0
            assert "alpha_host_scalar" not in _arguments(document, layout)
    # the default's value that no override gave asks for nothing, so the alpha is timed at 2
    _, plan, document = _layered(tmp_path / "kept", monkeypatch, literal, {"conditions": {}})
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert _arguments(document)["alpha_host_scalar"] == "--alpha 2"
    # With a placeholder that is a part of the value, or stands in it twice, the plan would
    # record 3 and time 30 or 33. So would the default's own 1, timed as 10.
    built = (
        ({"arguments": "--alpha {alpha}0", "parameters": {"alpha": 3}}, 3),
        ({"arguments": "--alpha {alpha}{alpha}", "parameters": {"alpha": 3}}, 3),
        ({"arguments": "--alpha {alpha}0"}, 1),
    )
    for index, (fields, value) in enumerate(built):
        _, _, _, plan, _ = _planned(
            tmp_path / f"built{index}", monkeypatch, methodology_overrides=entry(**fields)
        )
        assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == other(value)
    # a size the arguments state beside another one asked for, and a size built of two
    split = {(LABEL, "NT"): {"solutions": [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]}}
    sized = {"field": "workspace_bytes", "name": "workspace_bytes", "key": "workspace"}
    twice = "--workspace {workspace_bytes}{workspace_bytes}"
    built = (
        ({"arguments": "--workspace 4096", "parameters": {"workspace_bytes": 1 << 20}}, 1 << 20),
        ({"arguments": twice, "parameters": {"workspace_bytes": 512}}, 512),
    )
    for index, (fields, value) in enumerate(built):
        _, _, _, plan, _ = _planned(
            tmp_path / f"workspace{index}",
            monkeypatch,
            libraries=split,
            methodology_overrides=entry("workspace", **fields),
        )
        assert plan["diagnostic_reasons"] == other(value, **sized)
    # A size the arguments state beside the default's own. A parameter the condition must
    # give is the size of its cases, whether a call gives the bench's size again or not.
    stated = entry("workspace", arguments="--workspace 4096")
    again = entry("workspace", parameters={"workspace_bytes": 128 << 20})
    for index, call in enumerate((again, {"conditions": {}})):
        _, plan, _ = _layered(
            tmp_path / f"sized{index}", monkeypatch, stated, call, libraries=split
        )
        assert plan["label"] == "diagnostic"
        assert plan["diagnostic_reasons"] == other(128 << 20, **sized)
        assert not [c for c in plan["methodology"]["overridden"] if c["by"] == "call"]
    # one leading dimension stated apart from the padding the others take
    partly = {
        "arguments": f"--lda {{lda}} --ldb {1 << 62} --ldc {{ldc}} --ldd {{ldd}}",
        "parameters": {"padding": 3},
    }
    _, _, _, plan, _ = _planned(
        tmp_path / "partly",
        monkeypatch,
        methodology_overrides=entry("padded_leading_dimensions", **partly),
    )
    assert plan["diagnostic_reasons"] == other(
        3, field="ldb", name="padding", key="padded_leading_dimensions"
    )


@pytest.mark.generator
def test_a_binding_parameter_is_the_value_a_case_requests():
    known = {found.name: found for found in conditions.conditions()}
    alpha, padded = known["alpha_host_scalar"], known["padded_leading_dimensions"]
    whole = "--lda {lda} --ldb {ldb} --ldc {ldc} --ldd {ldd}"
    binding = conditions.binding
    stated = {"arguments": "--alpha 2", "parameters": {"alpha": 1}}
    read = {"arguments": "--alpha {alpha}0", "parameters": {"alpha": 1}}
    # over the default, a parameter binds when an override gave it or the arguments read it
    assert binding(alpha, stated, set()) == [] and binding(alpha, stated, {"alpha"}) == ["alpha"]
    assert binding(alpha, read, set()) == ["alpha"]
    assert binding(alpha, {"arguments": "--alpha 2"}, {"alpha"}) == []  # none is recorded
    assert binding(alpha, {"arguments": "--alpha 2", "parameters": [1]}, {"alpha"}) == []
    # a parameter the condition must give binds whatever the arguments are
    literal = {"arguments": "--lda 7 --ldb 7 --ldc 7 --ldd 7", "parameters": {"padding": 3}}
    assert binding(padded, literal, set()) == binding(padded, literal, {"padding"}) == ["padding"]
    assert binding(padded, {"arguments": whole, "parameters": {"padding": 3}}, set()) == ["padding"]
    sized = {"arguments": "--workspace 4096", "parameters": {"workspace_bytes": 128 << 20}}
    assert binding(known["workspace"], sized, set()) == ["workspace_bytes"]
    assert binding(known["workspace"], sized) == []  # a replacement's literal does not bind
    assert binding(padded, literal) == []
    # in a replacement only the alpha its arguments read binds, and no parameter it had to give
    assert binding(alpha, stated) == [] and binding(alpha, read) == ["alpha"]
    assert binding(padded, {"arguments": whole, "parameters": {"padding": 3}}) == []
    assert binding(known["beta"], {"arguments": "--beta 1", "parameters": {"beta": 1}}, set()) == []

    size, workspace = {"m": 4, "n": 5, "k": 6, "batch": 1}, known["workspace"]

    def other(found, arguments, parameters, given=frozenset(), runner="hipblaslt-bench"):
        """What ``unrequested`` says of one case, as the plan renders and reads it."""
        command = f"{runner} {conditions.PLACE}"
        values = conditions.case_values(found, size, "NN", parameters)
        request, _ = conditions.request_of(
            command,
            size,
            "NN",
            fakes.HEADER,
            arguments.format(**values),
            conditions.restatable(found),
        )
        entry = {"arguments": arguments, "parameters": parameters}
        reasons = conditions.unrequested(
            found, entry, given, values, request, command, size, "NN", fakes.HEADER
        )
        assert all(reason.startswith(f"conditions entry {found.name} gives ") for reason in reasons)
        return [reason.partition(" requests another ")[2] or reason for reason in reasons]

    # the option with its placeholder requests the parameter, however the value is written
    for value in (2, 3, 0, -1.5, 0.1, 2.5e-3, 1e30):
        assert other(alpha, "--alpha {alpha}", {"alpha": value}) == [], value
        assert other(alpha, "--alpha {alpha:}", {"alpha": value}) == [], value
        assert other(alpha, "--alpha {alpha}", {"alpha": value}, None) == [], value
    assert other(alpha, "--alpha 2.0", {"alpha": 2}, {"alpha"}) == []
    assert other(alpha, "--alpha 2e0", {"alpha": 2.0}, {"alpha"}) == []
    # a value built around the placeholder is another one, in a replacement too
    for arguments in ("--alpha {alpha}0", "--alpha {alpha}{alpha}", "--alpha 1{alpha}"):
        for value in (2, 3, 7):
            assert other(alpha, arguments, {"alpha": value}) == ["alpha"], (arguments, value)
            assert other(alpha, arguments, {"alpha": value}, None) == ["alpha"]
    assert other(alpha, "--alpha {alpha}0", {"alpha": -1.5}) == []  # -1.50 is -1.5
    # the placeholder given to another option, and arguments that state another alpha
    for arguments in ("--alphai {alpha}", "--alpha 2 --alphai {alpha}"):
        assert other(alpha, arguments, {"alpha": 3}) == ["alpha"], arguments
    assert other(alpha, "--alpha 2", {"alpha": 3}, {"alpha"}) == ["alpha"]
    # a binding alpha is a finite number, and not text, even text that renders the same request
    unnumbered = ["conditions entry alpha_host_scalar gives no numeric parameter alpha"]
    for value in ("x y", "2", "3 --alpha 2", True, None, [2], float("inf")):
        assert other(alpha, "--alpha 2", {"alpha": value}, {"alpha"}) == unnumbered, value
        assert other(alpha, "--alpha 2", {"alpha": value}) == []  # the default's is not read
        assert other(alpha, "--alpha 2", {"alpha": value}, None) == []  # nor a replacement's
    # values the options cannot state are no request to compare with
    assert other(workspace, "--workspace 4096", {"workspace_bytes": 1 << 70}) == [
        "conditions entry workspace gives workspace_bytes 1180591620717411303424: "
        "--workspace 1180591620717411303424 is not a value of the option"
    ]
    # what binds nothing is not compared (the default's own value, a replacement's literal)
    assert other(alpha, "--alpha 2", {"alpha": 1}) == []
    assert other(alpha, "--alpha 2", {"alpha": 5}, None) == []
    # every leading dimension is the parameter's, so one stated apart is another layout
    assert other(padded, whole, {"padding": 3}) == []
    apart = "--lda {lda} --ldb 7 --ldc {ldc} --ldd {ldd}"
    assert other(padded, apart, {"padding": 3}) == ["ldb"]
    assert other(padded, "--lda 9 --ldb 9 --ldc 9 --ldd 9", {"padding": 3}) == [
        "lda, ldc, ldd"  # B is stored with 6 rows, so 9 is its 6 + 3
    ]
    assert other(padded, "--lda 9 --ldb 9 --ldc 9 --ldd 9", {"padding": 3}, None) == []
    assert other(padded, apart.replace("7", "{ldb}0"), {"padding": 3}, None) == []  # a replacement
    # another executable may join an option and its value; the client reads no such word
    joined = "--lda={lda} --ldb={ldb} --ldc={ldc} --ldd={ldd}"
    assert other(padded, joined, {"padding": 3}, runner="otherbench") == []
    assert other(padded, joined, {"padding": 3}) == ["lda, ldb, ldc, ldd"]
    strided = known["padded_batch_strides"]
    strides = " ".join(f"--stride_{o} {{stride_{o}}}" for o in "abcd")
    assert other(strided, strides, {"padding": 5}) == []
    assert other(strided, strides.replace("{stride_c}", "{stride_c}1"), {"padding": 5}) == [
        "stride_c"
    ]
    assert other(workspace, "--workspace {workspace_bytes}", {"workspace_bytes": 512}) == []
    twice = "--workspace {workspace_bytes}{workspace_bytes}"
    assert other(workspace, twice, {"workspace_bytes": 512}) == ["workspace_bytes"]


def test_an_unknown_parameter_is_refused(tmp_path, monkeypatch):
    refused = (
        (
            {"workspace": {"parameters": {"workspace_size": 1 << 20}}},
            r"condition workspace: unknown parameters \['workspace_size'\]; it takes "
            "workspace_bytes",
        ),
        (
            {"alpha_host_scalar": {"parameters": {"value": 2}}},
            r"condition alpha_host_scalar: unknown parameters \['value'\]; it takes alpha",
        ),
        (
            {"padded_batch_strides": {"parameters": {"padding": 5, "pad": 5}}},
            r"condition padded_batch_strides: unknown parameters \['pad'\]; it takes padding",
        ),
        (
            {"beta": {"parameters": {"padding": 1}}},
            r"condition beta: unknown parameters \['padding'\]; it takes none",
        ),
        # a misspelled removal would leave the default's value in place
        (
            {"padded_batch_strides": {"parameters": {"paddding": None}}},
            r"condition padded_batch_strides: unknown parameters \['paddding'\]; it takes padding",
        ),
        # an entry without its arguments is no entry
        (
            {"alpha_host_scalar": {"arguments": None}},
            "condition alpha_host_scalar: no arguments",
        ),
    )
    for index, (entries, words) in enumerate(refused):
        _refused(tmp_path / str(index), monkeypatch, {"conditions": entries}, words)


@pytest.mark.generator
def test_a_replacement_methodology_is_read_as_before(tmp_path, monkeypatch):
    # A replacement may hold parameter names the conditions do not take. They are not read, and
    # the stored plan is the plan its inputs produce.
    document = mechanized.methodology(  # the fixture's own methodology, a replacement
        conditions__beta__parameters={"beta": 0.5},
        conditions__padded_leading_dimensions__parameters={"padding": 3, "pad": 5},
    )
    _, _, out, plan, stored = _planned(
        tmp_path / "named", monkeypatch, methodology=document, acceptance_criteria=BAR
    )
    assert plan["methodology"]["source"] == "replacement (call)"
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    record = stored["methodology"]["document"]["conditions"]
    assert record["beta"]["parameters"] == {"beta": 0.5}
    assert record["padded_leading_dimensions"]["parameters"] == {"padding": 3, "pad": 5}
    padded = next(
        e for e in stored["steps"]["timing"] if e.get("condition") == "padded_leading_dimensions"
    )
    assert padded["request"]["ldd"] == evaluation._case_fields(padded)[2]["m"] + 3
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]
    # parameters that are no object, beside arguments that read none, are not read either
    listed = mechanized.methodology(
        conditions__beta__parameters=[3], conditions__alpha_host_scalar__parameters="none"
    )
    _, _, out, plan, stored = _planned(
        tmp_path / "listed", monkeypatch, methodology=listed, acceptance_criteria=BAR
    )
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    assert stored["methodology"]["document"]["conditions"]["beta"]["parameters"] == [3]
    check = evaluation.freeze_module.verify(out)
    assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]

    def derived(document):
        """Every row and the timed cases that a plan derives from its conditions entries."""
        rows = {
            (library["layout"], row["condition"]): (row["status"], row.get("cases"))
            for library in document["conditions"]["libraries"]
            for row in library["conditions"]
        }
        timed = sorted(
            (entry["layout"], entry["condition"], entry["side"], entry["request"].get("alpha"))
            for entry in document["steps"]["timing"]
            if entry.get("condition")
        )
        return rows, document["conditions"]["counts"], timed

    # the plan of the fixture's methodology as it is has the same rows and the same cases
    plain = _planned(tmp_path / "plain", monkeypatch, methodology=mechanized.methodology())[4]
    assert derived(stored) == derived(plain)
    assert {"beta", "alpha_host_scalar"} <= {name for _, name, _, _ in derived(plain)[2]}
    # a replacement that uses the alpha placeholder gets the value it gives
    for index, (arguments, timed) in enumerate(
        (("--alpha {alpha}", 3.0), ("--alpha {alpha}0", None), ("--alpha {alpha}{alpha}", None))
    ):
        placed = mechanized.methodology(
            conditions__alpha_host_scalar__arguments=arguments,
            conditions__alpha_host_scalar__parameters={"alpha": 3},
        )
        _, _, out, plan, stored = _planned(
            tmp_path / f"placed{index}", monkeypatch, methodology=placed, acceptance_criteria=BAR
        )
        check = evaluation.freeze_module.verify(out)
        assert evaluation.check_plan(out, check)[1] == plan["plan_sha256"]
        cases = [
            entry["request"]
            for entry in stored["steps"]["timing"]
            if entry.get("condition") == "alpha_host_scalar"
        ]
        if timed:
            assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
            assert cases and all(request == {"alpha": timed} for request in cases)
        else:
            assert plan["label"] == "diagnostic" and not cases
            assert plan["diagnostic_reasons"] == [
                "methodology: alpha_host_scalar: conditions entry alpha_host_scalar gives "
                "parameter alpha 3, and a case of its arguments requests another alpha"
            ]
    # over the shipped default the same names are refused, because its values would stay in place
    methodology.check(document)
    methodology.check_overrides({"conditions": {"beta": {"parameters": {"beta": 0.5}}}})
    with pytest.raises(methodology.EvaluationError, match="condition beta: unknown parameters"):
        methodology.check_overrides(
            {"conditions": {"beta": {"parameters": {"beta": 0.5}}}}, shipped=True
        )


def test_only_a_parameter_at_the_clients_default_leaves_a_condition_to_the_base_cases():
    known = {found.setting or found.name: found for found in conditions.conditions()}
    stated = DEFAULT["conditions"]

    def left(name, **changes):
        return conditions.left_to_base(known[name], {**stated[name], **changes})

    for name, parameters in DASHBOARD.items():
        reason, evidence = left(name)
        assert evidence == {"parameters": parameters} and LEFT in reason
        assert f"conditions.{name}.parameters" in reason
        # no entry, no parameter or another value is a case to check, or a gap to name
        assert conditions.left_to_base(known[name], None) is None
        assert left(name, parameters={}) is None
        ((key, value),) = parameters.items()
        for other in (value + 1, value - 1, str(value), None, [value]):
            assert left(name, parameters={key: other}) is None, (name, other)
        for other in (None, [value], "none"):  # no object of parameters at all
            assert left(name, parameters=other) is None, (name, other)
        assert left(name, parameters={**parameters, "other": value}) is None  # a stray name
        # arguments that do not compute every value from the parameter state a request of
        # their own, which is checked as a case
        words = stated[name]["arguments"].split()
        assert left(name, arguments=" ".join(words[:-1] + ["7"])) is None
        assert left(name, arguments=stated[name]["arguments"] + " --c_equal_d") is None
        assert left(name, arguments=" ".join(reversed(words))) is None
    for name in DASHBOARD:  # without a base case that is a batch, no case issues the request
        reason, evidence = conditions.left_to_base(known[name], stated[name], False)
        assert evidence == {"parameters": DASHBOARD[name]} and LEFT not in reason
        assert "no base case of the library has a batch above 1: no case issues such a" in reason
    assert left("alpha_host_scalar", parameters={"alpha": 1.0})  # 1.0 is 1
    assert left("alpha_host_scalar", parameters={"alpha": True}) is None  # true is not
    assert left("padded_batch_strides", parameters={"padding": 0.0}) is None  # an integer
    assert left("padded_batch_strides", parameters={"padding": False}) is None
    # in any order of its options, and for no condition without a parameter
    swapped = "--ldd {ldd} --ldc {ldc} --ldb {ldb} --lda {lda}"
    assert left("padded_leading_dimensions", arguments=swapped)
    assert conditions.left_to_base(known["beta"], stated["beta"]) is None
    assert conditions.left_to_base(known["beta"], {**stated["beta"], "parameters": {}}) is None
    # the value a placeholder of the host alpha is given
    alpha = known["alpha_host_scalar"]
    assert conditions.case_values(alpha, {"m": 2, "n": 3, "k": 4}, "NN", {"alpha": 2.5}) == {
        "alpha": 2.5
    }
    assert conditions.case_values(alpha, {"m": 2, "n": 3, "k": 4}, "NN", {}) == {}
    # a stored plan holds a condition's required parameters, not its optional ones
    defined = conditions.definitions()
    assert defined["alpha_host_scalar"]["parameters"] == []
    assert defined["workspace"]["parameters"] == ["workspace_bytes"]
    assert conditions.methodology_gaps(alpha, {"arguments": "--alpha 2"}, TIMING) == []
    # parameters that are no object are a gap to name, not an error
    for found, wrong in ((alpha, [3]), (known["padded_batch_strides"], "3"), (alpha, 3)):
        key = found.setting or found.name
        entry = {"arguments": stated[key]["arguments"], "parameters": wrong}
        assert conditions.methodology_gaps(found, entry, TIMING) == [
            f"conditions entry {key}: parameters must be an object"
        ]
        assert conditions.left_to_base(found, entry) is None
        assert conditions.binding(found, entry, set()) == []
    # where nothing reads them they are left alone, with no gap and no value of a case
    size = {"m": 2, "n": 3, "k": 4}
    beta = known["beta"]
    for wrong in ([3], "3", 3, None):
        entry = {"arguments": "--alpha 2", "parameters": wrong}
        assert conditions.methodology_gaps(alpha, entry, TIMING) == []
        assert (
            conditions.methodology_gaps(beta, dict(stated["beta"], parameters=wrong), TIMING) == []
        )
        assert conditions.case_values(alpha, size, "NN", wrong) == {}
        assert conditions.case_values(beta, size, "NN", wrong) == (
            conditions.case_values(beta, size, "NN", {})
        )
    # a placeholder needs the parameter however it is written
    for arguments in ("--alpha={alpha}", "--alpha {alpha:}", "--alpha {alpha}"):
        for parameters in ({}, {"alpha": "2"}, {"alpha": True}):
            entry = {"arguments": arguments, "parameters": parameters}
            assert conditions.methodology_gaps(alpha, entry, TIMING) == [
                "conditions entry alpha_host_scalar gives no numeric parameter alpha"
            ], entry
        entry = {"arguments": arguments, "parameters": {"alpha": 2.5}}
        assert conditions.methodology_gaps(alpha, entry, TIMING) == []


def test_parameters_that_are_no_object_are_refused(tmp_path, monkeypatch):
    for parameters in ([3], "3", 3):
        call = {"conditions": {"padded_batch_strides": {"parameters": parameters}}}
        _refused(
            tmp_path / str(type(parameters).__name__),
            monkeypatch,
            call,
            "condition padded_batch_strides: parameters must be an object",
        )


@pytest.mark.generator
def test_a_partial_override_changes_one_condition_and_keeps_the_rest(tmp_path, monkeypatch):
    call = {
        "conditions": {"beta": {"arguments": "--beta 0.5 --c_equal_d"}},
        "settings": {"condition_sizes": {"value": 2}},
    }
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, methodology_overrides=call)
    assert [change["path"] for change in plan["methodology"]["overridden"]] == [
        "conditions.beta.arguments",
        "settings.condition_sizes.value",
    ]
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []  # nothing else
    timing = document["steps"]["timing"]
    beta = [
        entry
        for entry in timing
        if entry.get("condition") == "beta"
        and entry["layout"] == "NN"
        and entry["side"] == "zero-shot"
    ]
    assert len(beta) == 2 and len({entry["case"] for entry in beta}) == 2  # two sizes
    assert all(entry["options"].endswith(" --beta 0.5 --c_equal_d") for entry in beta)
    assert all(entry["request"]["beta"] == 0.5 for entry in beta)
    apart = next(entry for entry in timing if entry.get("condition") == "c_differs_from_d")
    assert apart["options"].endswith(" --beta 1")  # the default's, untouched
    record = document["methodology"]["document"]["conditions"]
    assert record["beta"]["status"] == "override" and record["beta"]["source"] == "call override"
    assert record["c_differs_from_d"] == DEFAULT["conditions"]["c_differs_from_d"]


MISSING = [
    # a condition removed from the default
    ({"conditions": {"beta": None}}, {"beta": "no conditions entry beta"}),
    (
        {"conditions": {"bias": None}},
        {"bias_f32_r": "no conditions entry bias", "bias_f16_r": "no conditions entry bias"},
    ),
    # the default's entry of the host alpha, removed
    (
        {"conditions": {"alpha_host_scalar": None}},
        {"alpha_host_scalar": "no conditions entry alpha_host_scalar"},
    ),
    # a parameter that is not an integer of at least 0, the value of no padding
    *(
        (
            {"conditions": {"padded_batch_strides": {"parameters": {"padding": value}}}},
            {
                "padded_batch_strides": "conditions entry padded_batch_strides gives no integer "
                "parameter padding"
            },
        )
        for value in (-1, True, 1.5, "3")
    ),
    # no padding in arguments that do not compute it leaves nothing to the base cases
    (
        {
            "conditions": {
                "padded_leading_dimensions": {
                    "arguments": "--lda 1 --ldb 1 --ldc 1 --ldd 1",
                    "parameters": {"padding": 0},
                }
            }
        },
        {
            "padded_leading_dimensions": "conditions entry padded_leading_dimensions gives no "
            "integer parameter padding"
        },
    ),
    # the host alpha a placeholder needs, absent or not a number
    *(
        (
            {"conditions": {"alpha_host_scalar": {"arguments": "--alpha {alpha}", **parameters}}},
            {
                "alpha_host_scalar": "conditions entry alpha_host_scalar gives no numeric "
                "parameter alpha"
            },
        )
        for parameters in (
            {"parameters": None},
            {"parameters": {"alpha": "2"}},
            {"parameters": {"alpha": True}},
        )
    ),
    # the settings every condition needs
    (
        {"settings": {"condition_sizes": None}},
        {"beta": "no setting condition_sizes", "alpha_vector": "no setting condition_sizes"},
    ),
    (
        {"steps": {"timing": {"command": TIMING.replace(" {condition}", "")}}},
        {
            "beta": "the timing command has no {condition} placeholder",
            "activation_gelu": "the timing command has no {condition} placeholder",
        },
    ),
]


@pytest.mark.generator
@pytest.mark.parametrize("call, named", MISSING)
def test_a_missing_condition_setting_is_named_by_the_plan(tmp_path, monkeypatch, call, named):
    overrides = {
        section: {**STATED.get(section, {}), **entries} for section, entries in call.items()
    }
    overrides = {**STATED, **overrides}
    server, job, _, plan, document = _planned(
        tmp_path, monkeypatch, acceptance_criteria=BAR, methodology_overrides=overrides
    )
    assert plan["label"] == "diagnostic"
    rows, timing = _rows_of(document, "NN"), document["steps"]["timing"]
    for name, words in named.items():
        assert f"methodology: {name}: {words}" in " | ".join(plan["diagnostic_reasons"])
        assert rows[name]["status"] == "planned" and rows[name]["cases"] == 0
        assert any(words in reason for reason in rows[name]["not_timed_because"])
        assert not [entry for entry in timing if entry.get("condition") == name]
    # nothing but what the override took away is named
    assert all(reason.startswith("methodology: ") for reason in plan["diagnostic_reasons"])
    if "conditions" in call:
        assert {reason.split(": ")[1] for reason in plan["diagnostic_reasons"]} == set(named)
    gate = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert gate["checks"]["plan"]["status"] == "fail" and not gate["passes"]


def test_an_override_of_a_condition_is_checked_like_the_default(tmp_path, monkeypatch):
    from kintsugi.mcp.tools import InvalidArguments

    refused = (
        ({"conditions": {"gamma": {"arguments": "--beta 1"}}}, "unknown condition 'gamma'"),
        ({"conditions": {"beta": {"value": 1}}}, "condition beta: unknown fields"),
        ({"conditions": {"beta": {"arguments": ""}}}, "condition beta: no arguments"),
        (
            {"conditions": {"beta": {"arguments": "--beta=1 --c_equal_d"}}},
            "the value of an option is the next word",
        ),
    )
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    for call, words in refused:
        with pytest.raises(InvalidArguments, match=words):
            server.handlers.call(
                "kintsugi_evaluation_plan", {"job_id": job["job_id"], "methodology_overrides": call}
            )
        assert not (out / "evaluation/plan.json").exists()


# --- what a plan must not accept, because the client would run another experiment ------------


def _refused(tmp_path, monkeypatch, call, words):
    from kintsugi.mcp.tools import InvalidArguments

    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    with pytest.raises(InvalidArguments, match=words):
        server.handlers.call(
            "kintsugi_evaluation_plan", {"job_id": job["job_id"], "methodology_overrides": call}
        )
    assert not (out / "evaluation/plan.json").exists()


@pytest.mark.parametrize(
    "more, words",
    [
        ("--iters 1", "condition beta: --iters carries iterations of the timing command"),
        ("-i 1", "condition beta: -i carries iterations of the timing command"),
        ("--initialization zero", "--initialization carries initialization of the timing"),
        ("--transA T", "--transA carries trans_a of the timing command"),
        ("--batch_count 2", "--batch_count carries batch of the timing command"),
        ("--flush", "--flush carries icache_flush of the timing command"),
    ],
)
def test_a_condition_cannot_restate_the_case_or_a_setting(tmp_path, monkeypatch, more, words):
    call = {"conditions": {"beta": {"arguments": f"--beta 1 --c_equal_d {more}"}}}
    _refused(tmp_path, monkeypatch, call, words)


CHANGED = [
    # an option of the bench that is no option of a condition
    (
        {"conditions": {"beta": {"arguments": "--beta 1 --c_equal_d --algo_method all"}}},
        "beta",
        "--algo_method is not an option of a run-time condition",
    ),
    # a word the client reads no option in, with or without a help capture
    (
        {"conditions": {"c_equals_d": {"arguments": "--c_equal_d 0"}}},
        "c_equals_d",
        "0 is not an option of the client",
    ),
    (
        {"conditions": {"c_equals_d": {"arguments": "--c_equal_d --unexpected"}}},
        "c_equals_d",
        "--unexpected is not an option of the client",
    ),
    # a value that is no number, of a part that does not count or beside the condition
    (
        {"conditions": {"beta": {"arguments": "--beta 1 --betai bad --c_equal_d"}}},
        "beta",
        "--betai bad is not a value of the option",
    ),
    (
        {
            "conditions": {
                "activation": {"arguments": "--activation_type {activation} --activation_arg1 bad"}
            }
        },
        "activation_gelu",
        "--activation_arg1 bad is not a value of the option",
    ),
    # a bias stride the client refuses
    (
        {
            "conditions": {
                "bias": {"arguments": "--bias_vector --bias_type {bias_type} --bias_stride 999999"}
            }
        },
        "bias_f32_r",
        "--bias_stride 999999 is above M",
    ),
    # an imaginary part, which the client drops for a real scalar
    (
        {"conditions": {"alpha_host_scalar": {"arguments": "--alpha 1 --alphai 2"}}},
        "alpha_host_scalar",
        "--alphai 2: the client drops the imaginary part of a real scalar",
    ),
    (
        {"conditions": {"beta": {"arguments": "--beta 0 --betai 2 --c_equal_d"}}},
        "beta",
        "--betai 2: the client drops the imaginary part of a real scalar",
    ),
    # a finite value the client's scalar type cannot hold is named, and the plan is written
    (
        {"conditions": {"alpha_host_scalar": {"arguments": "--alpha 1e40"}}},
        "alpha_host_scalar",
        "1e+40 is not finite in the client's float32 scalar",
    ),
    (
        {"conditions": {"beta": {"arguments": "--beta 1e60 --c_equal_d"}}},
        "beta",
        "1e+60 is not finite in the client's float32 scalar",
    ),
    (
        {
            "conditions": {
                "alpha_host_scalar": {"arguments": "--alpha {alpha}", "parameters": {"alpha": 1e40}}
            }
        },
        "alpha_host_scalar",
        "1e+40 is not finite in the client's float32 scalar",
    ),
    (
        {
            "conditions": {
                "alpha_host_scalar": {
                    "arguments": "--alpha {alpha}",
                    "parameters": {"alpha": 10**400},
                }
            }
        },
        "alpha_host_scalar",
        "is not a value of the option",
    ),
    # a number the client reads another value of
    (
        {"conditions": {"alpha_host_scalar": {"arguments": "--alpha 1_000"}}},
        "alpha_host_scalar",
        "--alpha 1_000 is not a value of the option",
    ),
    # a value the client's single-precision scalar turns into the base request
    (
        {"conditions": {"alpha_host_scalar": {"arguments": "--alpha 1.00000001"}}},
        "alpha_host_scalar",
        "alpha is 1.0: it must be not 1",
    ),
    (
        {"conditions": {"beta": {"arguments": "--beta 1e-60 --c_equal_d"}}},
        "beta",
        "beta is 0.0: it must be nonzero",
    ),
    # the condition stated twice, or the command restating it after the arguments
    (
        {"steps": {"timing": {"command": TIMING + " {condition}"}}},
        "beta",
        "the timing command holds {condition} 2 times: once places it",
    ),
    (
        {"steps": {"timing": {"command": TIMING.replace(" --beta 0", "") + " --beta 0"}}},
        "beta",
        "--beta is stated again after the condition's arguments: the client reads the later",
    ),
]


@pytest.mark.generator
@pytest.mark.parametrize("call, name, words", CHANGED)
def test_a_command_the_client_would_read_otherwise_is_named(
    tmp_path, monkeypatch, call, name, words
):
    overrides = {**STATED, **call}
    if "conditions" in call:
        overrides["conditions"] = {**STATED["conditions"], **call["conditions"]}
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, methodology_overrides=overrides)
    assert plan["label"] == "diagnostic"
    assert any(
        reason.startswith(f"methodology: {name}: ") and words in reason
        for reason in plan["diagnostic_reasons"]
    ), plan["diagnostic_reasons"]
    assert _rows_of(document, "NN")[name]["cases"] == 0
    assert not [e for e in document["steps"]["timing"] if e.get("condition") == name]


@pytest.mark.generator
def test_an_exponent_and_a_sign_are_numbers_to_the_plan_too(tmp_path, monkeypatch):
    call = {**STATED["conditions"], "beta": {"arguments": "--beta -1E+2 --c_equal_d"}}
    _, _, _, plan, document = _planned(
        tmp_path, monkeypatch, methodology_overrides={"conditions": call}
    )
    assert plan["label"] == "acceptance"
    beta = next(e for e in document["steps"]["timing"] if e.get("condition") == "beta")
    assert beta["request"] == {"beta": -100.0, "c_equals_d": True}


@pytest.mark.generator
def test_both_sides_of_a_case_must_state_one_request(tmp_path, monkeypatch):
    call = {
        "settings": {"library_dirs": {"value": {"zero-shot": "1", "baseline": "0"}}},
        "conditions": {
            **STATED["conditions"],
            "beta": {"arguments": "--beta {library_dir} --c_equal_d"},
        },
    }
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, methodology_overrides=call)
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"] == [
        "methodology: beta: baseline side: beta is 0.0: it must be nonzero",
        "methodology: beta: the two sides state different requests (beta)",
        f"methodology: beta: {APART} (1 and 0)",
    ]
    assert _rows_of(document, "NN")["beta"]["cases"] == 0


APART = "the two sides differ in more than the library they load"
SIDE_DIRS = {"library_dirs": {"value": {"zero-shot": "1", "baseline": "0"}}}


@pytest.mark.generator
def test_the_sides_of_a_case_run_one_command_but_for_the_library(tmp_path, monkeypatch):
    # a value the dispatch does not read differs between the sides, and no request field shows it
    arguments = "--activation_type {activation} --activation_arg1 {library_dir}"
    call = {
        "settings": SIDE_DIRS,
        "conditions": {**STATED["conditions"], "activation": {"arguments": arguments}},
    }
    _, _, _, plan, document = _planned(tmp_path / "value", monkeypatch, methodology_overrides=call)
    names = ("activation_gelu", "activation_relu", "activation_silu", "activation_clamp")
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == [
        f"methodology: {name}: {APART} (1 and 0)" for name in names
    ]
    assert not {name for name in _arguments(document) if name.startswith("activation")}
    # an option of the timing command differs in every case of the plan, its base cases too
    command = TIMING.replace(" {condition}", " --device {library_dir} {condition}")
    call = {**STATED, "settings": SIDE_DIRS, "steps": {"timing": {"command": command}}}
    _, _, _, plan, document = _planned(tmp_path / "device", monkeypatch, methodology_overrides=call)
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"][: len(fakes.LAYOUTS)] == [
        f"base cases: {LABEL} {layout}: {APART} (1 and 0)" for layout in fakes.LAYOUTS
    ]
    assert not [e for e in document["steps"]["timing"] if e.get("condition")]
    # an environment variable other than the library's differs, which is another selector
    command = TIMING.replace("-u TENSILE_PREDICTION_LIB", "TENSILE_PREDICTION_LIB={library_dir}")
    assert command != TIMING
    call = {**STATED, "settings": SIDE_DIRS, "steps": {"timing": {"command": command}}}
    _, _, _, plan, document = _planned(
        tmp_path / "selector", monkeypatch, methodology_overrides=call
    )
    selector = "(TENSILE_PREDICTION_LIB=1 and TENSILE_PREDICTION_LIB=0)"
    assert plan["label"] == "diagnostic"
    assert plan["diagnostic_reasons"][: len(fakes.LAYOUTS)] == [
        f"base cases: {LABEL} {layout}: {APART} {selector}" for layout in fakes.LAYOUTS
    ]
    assert not [e for e in document["steps"]["timing"] if e.get("condition")]
    one = evaluation._one_experiment

    def bench(*environments):
        commands = (f"env {words} ./hipblaslt-bench -m 1" for words in environments)
        return dict(zip(methodology.SIDES, commands))

    path = methodology.RUNNERS["hipblaslt-bench"].library
    assert one(bench(f"{path}=a", f"{path}=b")) is None  # the variable that names the library
    assert one(bench("L=a", "L=b")) == f"{APART} (L=a and L=b)"
    assert one(bench(f"L=a {path}=a", f"L=b {path}=b")) == f"{APART} (L=a and L=b)"
    sides = dict(zip(methodology.SIDES, ("mybench --lib a -m 1", "mybench --lib b -m 1")))
    assert one(sides) is None  # another runner binds it in one word
    sides = dict(zip(methodology.SIDES, ("mybench --lib a --dev a", "mybench --lib b --dev b")))
    assert one(sides) == f"{APART} (a and b)"
    sides = dict(zip(methodology.SIDES, ("mybench --lib a", "mybench --lib b --fast")))
    assert one(sides) == "the two sides' commands differ in more than the library they load"


@pytest.mark.generator
def test_the_earlier_spelling_of_the_batch_count_is_read(tmp_path, monkeypatch):
    readme = DOCUMENTS["clients/bench/README.md"]
    if readme is None:
        pytest.skip("the bench sources are not checked out")
    assert "\n--batch " not in readme  # the help lists the option it is rewritten to
    command = TIMING.replace("--batch_count {batch}", "--batch {batch}")
    call = {**STATED, "steps": {"timing": {"command": command}}}
    _, _, _, plan, document = _planned(
        tmp_path, monkeypatch, methodology_overrides=call, bench_help=readme
    )
    assert plan["label"] == "acceptance" and plan["flags_validated"] is True
    timing = document["steps"]["timing"]
    assert all(" --batch " in entry["options"] for entry in timing)
    strided = next(e for e in timing if e.get("condition") == "padded_batch_strides")
    assert evaluation._case_fields(strided)[2]["batch"] > 1
    assert fakes.rewrites(CLIENT, "--batch", "--batch_count")


@pytest.mark.generator
def test_a_condition_the_command_cancels_in_part_is_named(tmp_path, monkeypatch):
    rich = dict(fakes.HEADER, UseScaleAB="Vector", UseScaleCD=True)
    call = {**STATED, "steps": {"timing": {"command": TIMING + " --scaleA 0 --scaleD 0"}}}
    _, _, _, plan, document = _planned(
        tmp_path,
        monkeypatch,
        libraries={(LABEL, "TN"): {"header": rich}},
        methodology_overrides=call,
    )
    words = "is stated again after the condition's arguments: the client reads the later value"
    assert plan["diagnostic_reasons"] == [
        f"methodology: scale_ab_vector: --scaleA {words}",
        "methodology: scale_ab_vector: scale_a is none: it must be vector",
        f"methodology: scale_cd: --scaleD {words}",
        "methodology: scale_cd: scale_d is none: it must be scalar",
    ]
    assert "scale_cd" not in _arguments(document, "TN")


@pytest.mark.generator
@pytest.mark.parametrize("source", "AB")
def test_a_bias_that_follows_a_or_b_is_named_not_planned(tmp_path, monkeypatch, source):
    header = dict(fakes.HEADER, Gradient=True, Activation=False, BiasSrc=source)
    libraries = {(LABEL, "NT"): {"header": header}}
    lower = source.lower()
    # the default states the documented bias, which follows D
    _, _, _, plan, document = _planned(
        tmp_path / "default", monkeypatch, libraries=libraries, methodology_overrides=STATED
    )
    refused = (
        f"the library refuses the request: BiasSrcWhiteList refuses bias source d: the header "
        f"has {lower}"
    )
    assert plan["label"] == "diagnostic" and plan["diagnostic_reasons"] == [
        f"methodology: bias_f32_r: bias_source is d: it must be {lower}",
        f"methodology: bias_f32_r: {refused}",
        f"methodology: bias_f16_r: bias_source is d: it must be {lower}",
        f"methodology: bias_f16_r: {refused}",
    ]
    assert not {name for name in _arguments(document, "NT") if name.startswith("bias")}
    assert "bias_f32_r" in _arguments(document, "NN")  # the libraries whose bias follows D
    # an override that names the source is not a plan either, because the client would refuse it
    bias = {"arguments": "--bias_vector --bias_type {bias_type} --bias_source {bias_source}"}
    call = {"conditions": {**STATED["conditions"], "bias": bias}}
    _, _, _, plan, _ = _planned(
        tmp_path / "stated", monkeypatch, libraries=libraries, methodology_overrides=call
    )
    assert plan["label"] == "diagnostic"
    assert (
        all(
            f"a bias from source {lower} needs the client's gradient mode and a bias stride"
            in reason
            for reason in plan["diagnostic_reasons"]
        )
        and len(plan["diagnostic_reasons"]) == 2
    )


@pytest.mark.generator
def test_condition_sizes_is_a_maximum(tmp_path, monkeypatch):
    call = {**STATED, "settings": {"condition_sizes": {"value": 999}}}
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, methodology_overrides=call)
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    fresh = [
        evaluation._case_fields(entry)[2]
        for entry in document["steps"]["timing"]
        if entry["sample"] == "fresh" and entry["layout"] == "NN" and entry["side"] == "zero-shot"
    ]
    batched = [size for size in fresh if size["batch"] > 1]
    rows = _rows_of(document, "NN")
    # every fresh size that fits and no more, so fewer for a condition on a batch
    assert rows["beta"]["cases"] == len(fresh) < 999
    assert rows["padded_batch_strides"]["cases"] == len(batched)
    assert 0 < len(batched) < len(fresh)
    assert "at most" in DEFAULT["settings"]["condition_sizes"]["note"]


@pytest.mark.generator
def test_the_capture_holds_the_flags_of_the_cases_a_plan_renders(tmp_path, monkeypatch):
    from kintsugi.mcp.tools import InvalidArguments

    readme = DOCUMENTS["clients/bench/README.md"]
    if readme is None:
        pytest.skip("the bench sources are not checked out")
    capture = "".join(line for line in readme.splitlines(True) if "--workspace" not in line)
    assert capture != readme
    # no fixture library splits a kernel, so no case states a workspace
    _, _, _, plan, _ = _planned(
        tmp_path / "unused", monkeypatch, methodology_overrides=STATED, bench_help=capture
    )
    assert plan["label"] == "acceptance" and plan["flags_validated"] is True
    split = {(LABEL, "NT"): {"solutions": [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]}}
    call = {**STATED["conditions"], "workspace": {"parameters": {"workspace_bytes": 1 << 20}}}
    with pytest.raises(InvalidArguments, match="flags absent .*--workspace"):
        _planned(
            tmp_path / "split",
            monkeypatch,
            libraries=split,
            methodology_overrides={"conditions": call},
            bench_help=capture,
        )
    _, _, _, plan, document = _planned(
        tmp_path / "listed",
        monkeypatch,
        libraries=split,
        methodology_overrides={"conditions": call},
        bench_help=readme,
    )
    assert plan["label"] == "acceptance" and plan["flags_validated"] is True
    assert _arguments(document, "NT")["workspace"] == "--workspace 1048576"
