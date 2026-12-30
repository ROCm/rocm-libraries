# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import hashlib
import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace

import pytest

from .. import (
    Fingerprint,
    automatic,
    canonical_json,
    fingerprint_groups,
    load_logic,
    parameters,
    plan_candidates,
    solution_fingerprints,
)
from ..__main__ import main
from ..planner import _names, _source
from ..schema import edit_id


def test_exact_edits_contract(logic_file, incumbents):
    plan = plan_candidates(logic_file)
    encoded = canonical_json(plan).encode()
    assert encoded == canonical_json(plan_candidates(logic_file)).encode()
    assert encoded == (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()
    assert plan["schema"] == "kintsugi.candidates/1" and plan["arch"] == "gfx942"
    assert plan["compute_units"] is None
    problem = plan["problem_type"]
    assert (problem["DataTypeA"], problem["DataTypeB"], problem["DestDataType"]) == ("B", "B", "B")
    assert problem["ComputeDataType"] == "S" and problem["BiasDataTypeList"] == ["S", "B"]
    assert problem["TransposeA"] is False and problem["TransposeB"] is False
    assert not plan["unresolved"]
    source = plan["source"]
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=logic_file.parent, text=True
    ).strip()
    assert source["logic_file"] == logic_file.relative_to(root).as_posix()
    assert source["logic_sha256"] == hashlib.sha256(logic_file.read_bytes()).hexdigest()
    assert re.fullmatch("[0-9a-f]{40}", source["tensilelite_git"])
    assert type(source["tensilelite_dirty"]) is bool
    assert source["library_type"] == "Equality"
    assert source["legality_scope"] == "generator_only"
    assert source["edit_id_scheme"] == "logic-row-v1"
    edits = plan["edits"]
    assert len({row["id"] for row in edits}) == 4
    assert [(row["param"], row["from"], row["to"], row["direction"]) for row in edits] == [
        ("GlobalSplitU", 2, 1, "removal"),
        ("WorkGroupMapping", 8, 1, "change"),
        ("GlobalSplitU", 1, 2, "addition"),
        ("WorkGroupMapping", 8, 1, "change"),
    ]
    for ordinal, row in enumerate(edits):
        index = ordinal // 2
        assert row["solution_index"] == row["exact_index"] == index
        assert row["solution_name"] == incumbents[index]["SolutionNameMin"]
        assert row["kernel_name"] == incumbents[index]["KernelNameMin"]
        assert row["solution_id"] == incumbents[index]["SolutionUID"]
        assert row["problem"] == dict(
            m=[4096, 6144][index], n=1024, batch=1, k=[16384, 24576][index]
        )
        assert row["runtime_expressible"] is True and row["legal"] is True
        assert row["reject_reasons"] == []
        assert isinstance(row["derived_changes"], dict)
        assert row["code_object_sha256"] is None and row["code_object_reason"]
        assert re.fullmatch("[0-9a-f]{64}", row["active_signature"])
        assert re.fullmatch("[0-9a-f]{64}", row["id"])
    assert edits[0]["active_signature"] == edits[1]["active_signature"]
    assert all(group["level"] == "active_signature" for group in plan["equivalence"])


def test_auto_gsu_requires_a_cu_count(logic_file, auto_logic):
    plan = plan_candidates(logic_file)
    assert plan["source"]["library_type"] == "GridBased"
    assert [row["solution_index"] for row in plan["unresolved"]] == [0, 1, 0]
    for entry in plan["unresolved"]:
        assert "pass --compute-units N" in entry["reasons"]["GlobalSplitU"]
    assert [row["param"] for row in plan["edits"]] == ["WorkGroupMapping"] * 3


def test_missing_origami_package_does_not_guess(logic_file, auto_logic, monkeypatch):
    monkeypatch.setattr(automatic, "_origami", lambda: None)
    plan = plan_candidates(logic_file, compute_units=304)
    assert len(plan["unresolved"]) == len(auto_logic["ExactLogic"])
    for entry in plan["unresolved"]:
        reason = entry["reasons"]["GlobalSplitU"]
        assert "pip install" in reason and "rocm-origami" in reason
    assert {edit["param"] for edit in plan["edits"]} == {"WorkGroupMapping"}


def test_shipped_automatic_resolvers_are_registered():
    for parameter in parameters.tunable_parameters().values():
        if parameter.automatic_resolver is not None:
            assert parameter.automatic_resolver in automatic.AUTOMATIC_RESOLVERS


def test_unknown_resolver_is_a_planning_error_even_for_fixed_values(logic_file, monkeypatch):
    table = dict(parameters.tunable_parameters())
    table["GlobalSplitU"] = replace(table["GlobalSplitU"], automatic_resolver="missing")
    monkeypatch.setattr(parameters, "tunable_parameters", lambda: table)
    with pytest.raises(ValueError, match="unknown automatic_resolver 'missing'"):
        plan_candidates(logic_file)


def test_automatic_value_without_a_resolver_stays_unresolved(logic_file, auto_logic, monkeypatch):
    table = {
        name: replace(parameter, automatic_resolver=None)
        for name, parameter in parameters.tunable_parameters().items()
    }
    monkeypatch.setattr(parameters, "tunable_parameters", lambda: table)
    plan = plan_candidates(logic_file, compute_units=304)
    assert len(plan["unresolved"]) == len(auto_logic["ExactLogic"])
    for row in plan["unresolved"]:
        assert "Cannot resolve automatic" in row["reasons"]["GlobalSplitU"]
    assert {edit["param"] for edit in plan["edits"]} == {"WorkGroupMapping"}


@pytest.mark.parametrize("file_units", [None, 228, 38])
def test_auto_gsu_is_resolved_on_each_exact_key(
    logic_file, auto_logic, origami_package, file_units
):
    auto_logic["CUCount"] = file_units
    units = file_units or 304
    plan = plan_candidates(logic_file, compute_units=304)
    assert plan["compute_units"] == units
    assert not plan["unresolved"]
    assert [row["param"] for row in plan["edits"]] == ["GlobalSplitU", "WorkGroupMapping"] * 3
    splits = plan["edits"][::2]
    assert [(row["solution_index"], row["from"], row["to"]) for row in splits] == [
        (0, 1, 2),
        (1, units, 1),
        (0, 1, 2),
    ]
    for split, mapping in zip(splits, plan["edits"][1::2], strict=True):
        assert split["active_signature"] == mapping["active_signature"]
        assert "AutoGSU" not in mapping["derived_changes"]
        assert split["derived_changes"]["AutoGSU"] == [-1, split["from"]]
        assert split["id"] == edit_id(plan["source"]["logic_sha256"], split)
    assert canonical_json(plan) == canonical_json(plan_candidates(logic_file, compute_units=304))


def test_one_auto_slot_can_add_and_remove_without_rebinding(
    logic_file, auto_logic, origami_package
):
    auto_logic["CUCount"] = 304
    # Origami keeps eight DepthU steps per split. K 960 is 15 steps of 64 and K 961 is 16.
    auto_logic["ExactLogic"] = [
        [[16, 32, batch, depth], [1, 1.0]]
        for batch, depth in [(1, 960), (1, 961), (2, 2048), (1, 961), (0, 384)]
    ]
    plan = plan_candidates(logic_file)
    splits = [row for row in plan["edits"] if row["param"] == "GlobalSplitU"]
    assert [(row["from"], row["to"], row["direction"]) for row in splits] == [
        (1, 2, "addition"),
        (2, 1, "removal"),
        (4, 1, "removal"),
        (2, 1, "removal"),
    ]
    assert len({row["id"] for row in splits}) == 4
    assert len({row["active_signature"] for row in plan["edits"]}) == 1
    for row in splits:
        assert row["legal"] and row["runtime_expressible"]
        assert row["derived_changes"] == {
            "AutoGSU": [-1, row["from"]],
            "WorkspaceCheck": [[4, 0, row["from"]], [4, 0, row["to"]]],
        }
    (gap,) = plan["unresolved"]
    assert gap["exact_index"] == 4 and "positive" in gap["reasons"]["problem"]


@pytest.mark.parametrize("units", [0, -1, 2**31, 2.5, True, "4"])
def test_invalid_compute_units(logic_file, logic_data, units):
    with pytest.raises(ValueError, match="--compute-units"):
        plan_candidates(logic_file, compute_units=units)
    logic_data["CUCount"] = units
    with pytest.raises(ValueError, match="CUCount"):
        plan_candidates(logic_file, compute_units=304)


@pytest.mark.parametrize("status", ["", " M modified.py\n", "A  added.py\n", "?? untracked.py\n"])
def test_source_records_dirty_flag_not_file_names(logic_file, monkeypatch, status):
    check_output = subprocess.check_output

    def git_output(command, **kwargs):
        if "status" in command:
            return status
        return check_output(command, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", git_output)
    source = _source(logic_file)
    assert source["tensilelite_dirty"] is bool(status)
    assert ".py" not in canonical_json(source)


@pytest.mark.parametrize("layout", ["projects/hipblaslt", ".", "vendor/hip library [local]"])
def test_receipts_do_not_change_generator_provenance(logic_file, tmp_path, monkeypatch, layout):
    from .. import planner

    project = tmp_path / layout
    module = project / "tensilelite/tensilelite/Kintsugi/planner.py"
    module.parent.mkdir(parents=True)
    module.write_text("pass\n")
    logic = project / "logic.yaml"
    logic.write_bytes(logic_file.read_bytes())
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Kintsugi", "-c", "user.email=fixture", "commit", "-qm", "Add fixture")
    monkeypatch.setattr(planner, "__file__", str(module))
    with pytest.raises(ValueError, match="inside the TensileLite Git checkout"):
        plan_candidates(logic_file)
    original = _source(logic)
    assert not original["tensilelite_dirty"]
    assert original["logic_file"] == logic.relative_to(tmp_path).as_posix()

    for name in (
        "utilities/receipts/attempt.json",
        "utilities/overlay.csv",
        "tensilelite/report.json",
    ):
        output = project / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}\n")
        assert _source(logic) == original

    extra = project / "tensilelite/include/Tensile/ContractionSolution.hpp"
    extra.parent.mkdir(parents=True)
    extra.write_text("pass\n")
    assert _source(logic) == dict(original, tensilelite_dirty=True)
    extra.unlink()
    module.write_text("changed = True\n")
    assert _source(logic) == dict(original, tensilelite_dirty=True)
    git("add", module)
    assert _source(logic) == dict(original, tensilelite_dirty=True)
    logic.write_bytes(logic.read_bytes() + b"\n")
    assert _source(logic)["logic_sha256"] != original["logic_sha256"]


def test_cli_outside_git_fails_with_input_error(logic_file, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(sys, "argv", ["Kintsugi", str(logic_file)])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "Git checkout" in output.err
    assert "Traceback" not in output.err and str(tmp_path) not in output.err


def test_zero_extent_preserves_row_without_an_edit(logic_file, logic_data):
    logic_data["ExactLogic"][0][0] = [0, 0, 1, 32]
    plan = plan_candidates(logic_file)
    assert [row["exact_index"] for row in plan["edits"]] == [1, 1]
    (gap,) = plan["unresolved"]
    assert gap["exact_index"] == gap["solution_index"] == 0
    assert gap["problem"] == dict(m=0, n=0, batch=1, k=32)
    assert "positive" in gap["reasons"]["problem"]


def test_repeated_rows_have_independent_evidence(logic_file, logic_data):
    logic_data["ExactLogic"].append(deepcopy(logic_data["ExactLogic"][0]))
    first, _, _, _, duplicate, _ = plan_candidates(logic_file)["edits"]
    assert first["id"] != duplicate["id"]
    assert first["derived_changes"] == duplicate["derived_changes"]
    first["derived_changes"].clear()
    assert duplicate["derived_changes"]


@pytest.mark.parametrize("slot", [True, -1, 2])
def test_invalid_slot_cannot_alias_an_incumbent(logic_file, logic_data, slot):
    logic_data["ExactLogic"][0][1][0] = slot
    with pytest.raises(ValueError, match=r"ExactLogic\[0\].*slot"):
        plan_candidates(logic_file)


@pytest.mark.parametrize("sizes", [[False, 2, 1, 4], [1, 2, 3.5, 4], [1, 2, 3]])
def test_invalid_exact_dimensions(tmp_path, sizes):
    path = tmp_path / "logic.yaml"
    path.write_text(
        "ArchitectureName: gfx942\nIndexOrder: [2, 3, 0, 1]\nSolutions: [{}]\n"
        f"ExactLogic: [[{sizes}, [0, 1.0]]]\n"
    )
    with pytest.raises(ValueError, match=r"ExactLogic\[0\]"):
        load_logic(path)


@pytest.mark.parametrize(
    "content, reason",
    [
        ("ArchitectureName: [", "Invalid logic"),
        ("[]", "rejected logic file"),
        ("42", "ArchitectureName"),
        ("ArchitectureName: gfx942\nExactLogic: false", "ExactLogic list"),
        ("ArchitectureName: gfx942\nSolutions: [1]", "Solutions list"),
    ],
)
def test_malformed_file_is_an_input_error(tmp_path, content, reason):
    path = tmp_path / "logic.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=reason):
        load_logic(path)


def test_invalid_plan_inputs_are_refused_before_loading(logic_file):
    with pytest.raises(ValueError, match="targets must map"):
        plan_candidates(logic_file, targets=[("GlobalSplitU", 2)])
    with pytest.raises(ValueError, match="YAML or JSON"):
        load_logic(logic_file.with_suffix(".csv"))


def test_duplicate_declared_index_preserves_exact_table_slot(logic_file, logic_data):
    first, second = logic_data["Solutions"]
    second["SolutionIndex"] = first["SolutionIndex"]
    logic_data["ExactLogic"].append([[32, 64, 1, 128], [1, 1.0]])
    rows = plan_candidates(logic_file)["edits"]
    splits = [row for row in rows if row["param"] == "GlobalSplitU"]
    assert [(row["exact_index"], row["solution_id"], row["from"]) for row in splits] == [
        (0, first["SolutionUID"], 2),
        (1, second["SolutionUID"], 1),
        (2, second["SolutionUID"], 1),
    ]


def test_no_reject_incumbent_cannot_be_checked(logic_file, logic_data):
    logic_data["Solutions"][0]["NoReject"] = True
    plan = plan_candidates(logic_file)
    (gap,) = plan["unresolved"]
    assert gap["solution_index"] == 0 and "NoReject" in gap["reasons"]["incumbent"]
    assert {row["solution_index"] for row in plan["edits"]} == {1}


def test_missing_kernel_symbol_uses_library_naming(logic_file, logic_data):
    del logic_data["Solutions"][0]["KernelNameMin"]
    logic = load_logic(logic_file)
    solution = logic.solutions[0]
    assert not solution.get("KernelNameMin")
    original = deepcopy(solution.getAttributes())
    name, symbol = _names(solution)
    assert solution.getAttributes() == original
    logic.library.applyNaming(False)
    expected = logic.library.solutions[0].kernelName
    assert name == original["SolutionNameMin"] and symbol == expected
    plan = plan_candidates(logic_file)
    rows = [row for row in plan["edits"] if row["solution_index"] == 0]
    assert rows and {row["kernel_name"] for row in rows} == {expected}
    assert {row["solution_name"] for row in rows} == {solution["SolutionNameMin"]}


def test_runtime_support_is_distinct_from_generator_legality(logic_file, logic_data):
    support = logic_data["DefaultSolution"]["InternalSupportParams"]
    support.update(SupportUserGSU=False, SupportCustomWGM=False)
    plan = plan_candidates(logic_file)
    assert [edit["param"] for edit in plan["edits"]] == ["GlobalSplitU"] * 2
    assert not any(edit["runtime_expressible"] for edit in plan["edits"])


def test_grouped_incumbent_does_not_allow_split_override(logic_file, logic_data):
    logic_data["ProblemType"]["GroupedGemm"] = True
    plan = plan_candidates(logic_file)
    assert [edit["param"] for edit in plan["edits"]] == ["WorkGroupMapping"] * 2
    assert all(edit["runtime_expressible"] for edit in plan["edits"])
    assert [row["exact_index"] for row in plan["unresolved"]] == [0, 1]
    for row in plan["unresolved"]:
        assert "problem_type.GroupedGemm" in row["reasons"]["GlobalSplitU"]


def test_targets_replace_only_the_requested_default(logic_file, logic_data):
    plan = plan_candidates(logic_file, targets={"GlobalSplitU": 3, "WorkGroupMapping": 4})
    assert [(row["to"], row["direction"]) for row in plan["edits"]] == [
        (3, "change"),
        (4, "change"),
        (3, "addition"),
        (4, "change"),
    ]
    plan = plan_candidates(logic_file, targets={"WorkGroupMapping": 8})
    assert [row["param"] for row in plan["edits"]] == ["GlobalSplitU"] * 2
    logic_data["Solutions"][0]["WorkGroupMapping"] = 1
    logic_data["Solutions"][1]["WorkGroupMapping"] = 0
    plan = plan_candidates(logic_file)
    assert plan["edits"][1]["to"] == 8
    assert "WorkGroupMapping" in plan["unresolved"][0]["reasons"]


@pytest.mark.parametrize("value", [False, 0, -1, 256, "4", 1.5, [2, 3]])
def test_invalid_targets(logic_file, value):
    with pytest.raises(ValueError, match="override"):
        plan_candidates(logic_file, targets={"WorkGroupMapping": value})


@pytest.mark.parametrize("flag, order", [(True, []), (False, [1])])
def test_packed_mapping_is_not_a_scalar_override(logic_file, logic_data, flag, order):
    logic_data["DefaultSolution"]["InternalSupportParams"]["UseSFC"] = flag
    logic_data["DefaultSolution"]["SpaceFillingAlgo"] = order
    plan = plan_candidates(logic_file, targets={"WorkGroupMapping": 4})
    assert [row["param"] for row in plan["edits"]] == ["GlobalSplitU"] * 2
    assert len(plan["unresolved"]) == 2
    for row in plan["unresolved"]:
        assert "internal_support.useSFC" in row["reasons"]["WorkGroupMapping"]


def test_code_object_grouping(logic_file, tmp_path):
    binary = tmp_path / "fixture.co"
    binary.write_bytes(b"shared object fixture")
    fingerprints = list(solution_fingerprints(logic_file, code_objects={0: binary, 1: binary}))
    expected = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert {row.code_object_sha256 for row in fingerprints} == {expected}
    assert all(row.code_object_reason is None for row in fingerprints)
    members = sorted(row.solution_id for row in fingerprints)
    assert {"level": "code_object", "members": members} in fingerprint_groups(fingerprints)


def test_edit_id_golden_vector():
    edit = {"exact_index": 3, "solution_index": 1, "param": "GlobalSplitU", "from": 4, "to": 1}
    assert edit_id("ab" * 32, edit) == (
        "f128c247ff848f52ea4f36a0d37294175ccf66db7488b4d62be22b0af586e031"
    )


def test_canonical_json_retains_unicode_and_refuses_nonfinite_numbers():
    written = canonical_json({"z": "\u03bc", "a": 3})
    assert written == '{\n  "a": 3,\n  "z": "\u03bc"\n}\n'
    with pytest.raises(ValueError):
        canonical_json({"value": float("nan")})


def test_logical_id_only_depends_on_identity():
    logic_hash = "a" * 64
    row = {"exact_index": 1, "solution_index": 2, "param": "GlobalSplitU", "from": 4, "to": 1}
    identity = edit_id(logic_hash, row)
    annotated = dict(
        row,
        active_signature="b" * 64,
        code_object_reason="not bound",
        reject_reasons=["example"],
        derived_changes={"example": [1, 2]},
    )
    assert edit_id(logic_hash, annotated) == identity
    assert edit_id("c" * 64, row) != identity
    for field in row:
        changed = "WorkGroupMapping" if field == "param" else row[field] + 1
        assert edit_id(logic_hash, {**row, field: changed}) != identity


def test_equivalence_order_and_optional_dominance():
    rows = [
        Fingerprint("b", "one", None),
        Fingerprint("a", "one", None),
        Fingerprint("c", "two", None),
    ]
    expected = [
        {"level": "active_signature", "members": ["a", "b"]},
        {"level": "active_signature", "members": ["c"]},
    ]
    assert fingerprint_groups(rows) == fingerprint_groups(reversed(rows)) == expected
    groups = fingerprint_groups(rows, lambda row: None if row.solution_id == "b" else "same")
    assert groups == expected + [{"level": "dominance", "members": ["a", "c"]}]


def test_fingerprints_without_exact_logic(logic_file, logic_data):
    original = list(solution_fingerprints(logic_file))
    logic_data.update(LibraryType="FreeSize", ExactLogic=None)
    plan = plan_candidates(logic_file)
    assert not plan["edits"]
    fingerprints = list(solution_fingerprints(logic_file))
    assert len(fingerprints) == 2
    assert fingerprint_groups(fingerprints) == plan["equivalence"]
    combined = fingerprints + original
    assert fingerprint_groups(combined) == fingerprint_groups(reversed(combined))


@pytest.mark.parametrize(
    "arch, units, operand, destination, compute",
    [("gfx950", 256, "F8", "B", "S"), ("gfx1201", None, "I8", "I", "I")],
)
def test_logic_drives_isa_and_serialized_problem_type(
    logic_file, arch, units, operand, destination, compute
):
    path = logic_file.with_name(f"{arch}.yaml")
    plan = plan_candidates(path)
    assert plan["arch"] == arch and plan["compute_units"] == units
    assert plan["source"]["library_type"] == "Equality"
    assert not plan["unresolved"]
    assert len(plan["edits"]) == 2 and all(row["legal"] for row in plan["edits"])
    problem = plan["problem_type"]
    assert problem["TransposeA"] is True and problem["TransposeB"] is False
    assert problem["DataTypeA"] == problem["DataTypeB"] == operand
    assert problem["DestDataType"] == destination and problem["ComputeDataType"] == compute
    assert json.loads(canonical_json(plan))["problem_type"] == problem


def test_missing_uid_cannot_bind_a_measured_edit(logic_file, logic_data):
    del logic_data["Solutions"][0]["SolutionUID"]
    plan = plan_candidates(logic_file)
    (gap,) = plan["unresolved"]
    assert gap["solution_index"] == 0 and "SolutionUID" in gap["reasons"]["incumbent"]
    assert {row["solution_index"] for row in plan["edits"]} == {1}


def test_reject_unknown_architecture(logic_file, logic_data):
    logic_data["ArchitectureName"] = "gfx9999"
    with pytest.raises(ValueError, match="TensileLite.*gfx9999"):
        load_logic(logic_file)


def test_compiler_must_support_requested_architecture(logic_file, monkeypatch):
    from .. import logic_loader

    monkeypatch.setattr(logic_loader, "makeIsaInfoMap", lambda *args: {})
    with pytest.raises(ValueError, match="compiler.*gfx942"):
        load_logic(logic_file)


def test_probe_failure_names_the_requested_architecture(logic_file, monkeypatch):
    from .. import logic_loader

    def fail_probe(*args):
        raise RuntimeError("missing assembler")

    monkeypatch.setattr(logic_loader, "makeIsaInfoMap", fail_probe)
    with pytest.raises(ValueError, match="probe gfx942.*missing assembler"):
        load_logic(logic_file)


def test_a_missing_rocm_installation_is_a_probe_failure(logic_file, monkeypatch):
    """A missing ROCm installation raises TensileLiteRuntimeError, an ImportError subclass."""
    from ..._rocm import TensileLiteRuntimeError
    from .. import logic_loader

    def no_rocm(*args):
        raise TensileLiteRuntimeError("ROCm installation not found.")

    monkeypatch.setattr(logic_loader, "validateToolchain", no_rocm)
    with pytest.raises(ValueError, match="probe gfx942.*ROCm installation not found"):
        load_logic(logic_file)


def test_reject_wrong_problem_order_or_library_type(tmp_path):
    path = tmp_path / "logic.yaml"
    path.write_text(
        "ArchitectureName: gfx942\nIndexOrder: [0, 1, 2, 3]\nExactLogic: [[[2, 4, 1, 8], [0, 1.0]]]\n"
    )
    with pytest.raises(ValueError, match="IndexOrder"):
        load_logic(path)
    path.write_text("ArchitectureName: gfx942\nSolutions: []\nLibraryType: Matching\n")
    with pytest.raises(ValueError, match="matching distance"):
        load_logic(path)


def test_cli_stdout_file_and_error(logic_file, tmp_path, capsysbinary, monkeypatch):
    argv = ["Kintsugi", str(logic_file), "--compute-units", "38", "--target", "WorkGroupMapping=4"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    stdout = capsysbinary.readouterr().out
    plan = json.loads(stdout)
    assert plan["compute_units"] == 38
    assert plan["source"]["edit_id_scheme"] == "logic-row-v1"
    assert plan["edits"][1]["to"] == 4
    output = tmp_path / "edits.json"
    monkeypatch.setattr(sys, "argv", [*argv, "-o", str(output)])
    main()
    assert not capsysbinary.readouterr().out
    assert stdout == output.read_bytes()
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "WorkGroupMapping=256"])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert b"WorkGroupMapping override" in capsysbinary.readouterr().err


def test_cli_never_writes_over_its_logic_file(logic_file, tmp_path, capsys, monkeypatch):
    """An output that names the input, directly or through a symbolic or a hard link, is
    refused before anything is planned or written."""
    # A copy stands in for the input, so a regression here cannot damage the fixture.
    logic = tmp_path / "logic.yaml"
    logic.write_bytes(logic_file.read_bytes())
    (tmp_path / "symbolic.yaml").symlink_to(logic)
    os.link(logic, tmp_path / "hard.yaml")
    for output in ("logic.yaml", "symbolic.yaml", "hard.yaml"):
        monkeypatch.setattr(sys, "argv", ["Kintsugi", str(logic), "-o", str(tmp_path / output)])
        with pytest.raises(SystemExit) as failure:
            main()
        assert failure.value.code == 2, output
        assert "cannot overwrite the input logic file" in capsys.readouterr().err
        assert logic.read_bytes() == logic_file.read_bytes()


@pytest.mark.parametrize(
    "target", ["BadName=3", "=4", "GlobalSplitU", "WorkGroupMapping=two", "GlobalSplitU=3"]
)
def test_cli_rejects_bad_or_duplicate_targets(logic_file, capsys, monkeypatch, target):
    monkeypatch.setattr(
        sys, "argv", ["Kintsugi", str(logic_file), "--target", "GlobalSplitU=4", "--target", target]
    )
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "error:" in output.err and "Traceback" not in output.err


def test_new_parameter_reaches_planning_and_live_replay(tmp_path, logic_file, monkeypatch):
    from ..parameters import TABLE, tunable_parameters

    document = json.loads(TABLE.read_text())
    document["parameters"].append(
        {
            "name": "StaggerU",
            "label": "Stagger",
            "description": "Offset the start of the summation loop.",
            "support_flag": "SupportCustomStaggerU",
            "range": [2, 64],
            "neutral": 2,
            "alternative": 4,
            "automatic": None,
            "directional": False,
            "cache_column": "stagger",
            "bench_option": "--stagger",
            "runtime": {
                "tuning_field": "staggerU",
                "problem_setter": "setStaggerU",
                "support_field": "staggerU",
            },
        }
    )
    table = tmp_path / "parameters.json"
    table.write_text(json.dumps(document))
    monkeypatch.setattr(parameters, "tunable_parameters", lambda: tunable_parameters(table))
    plan = plan_candidates(logic_file)
    (edit,) = [row for row in plan["edits"] if row["param"] == "StaggerU"]
    assert edit["legal"] and edit["runtime_expressible"]
    assert (edit["from"], edit["to"], edit["direction"]) == (16, 2, "change")
    with pytest.raises(ValueError, match="StaggerU override"):
        plan_candidates(logic_file, targets={"StaggerU": 1})

    document["parameters"][-1]["blocked_by"] = {"problem_type": ["Batched"]}
    table = tmp_path / "blocked.json"
    table.write_text(json.dumps(document))
    plan = plan_candidates(logic_file)
    assert all(edit["param"] != "StaggerU" for edit in plan["edits"])
    assert len(plan["unresolved"]) == 2
    for row in plan["unresolved"]:
        assert "problem_type.Batched" in row["reasons"]["StaggerU"]

    document["parameters"][-1]["blocked_by"] = {"problem_type": ["Typo"]}
    table = tmp_path / "unknown.json"
    table.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="StaggerU: unknown problem_type flag Typo"):
        plan_candidates(logic_file)
