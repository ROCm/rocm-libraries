# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The benchmark-config profile, a tuning config's region and the witnesses of permutations."""

import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
from copy import deepcopy

import pytest
import yaml

from ... import BenchmarkProblems, LibraryIO
from ...BenchmarkStructs import BenchmarkProcess, constructForkPermutations
from ...Common.GlobalParameters import (
    assignGlobalParameters,
    globalParameters,
    restoreDefaultGlobalParameters,
)
from ...Common.Types import makeDebugConfig
from ...Common.TypeValidationErrors import ConfigTypeError
from ...Common.ValidParameters import validParameters
from ..logic_loader import toolchain
from ..space import activate_config, region
from ..space.activate import _plain, activate
from ..space.catalog import CONTAINERS, FieldIndex
from ..space.config import MI_REFUSED, permutations_at
from ..space.schema import (
    CONFIG,
    ORIGINS,
    SpaceError,
    decode_column,
    identity,
    light,
    section_fields,
    slot_states,
    strokes,
    support,
    typed,
    validate,
    value_key,
    witness_ids,
    witness_rows,
)
from .space_cases import FIXTURES, space_cli

GFX942 = FIXTURES / "config_gfx942.yaml"
GFX1201 = FIXTURES / "config_gfx1201.yaml"
# (config, architecture, problem, size group) of each case the fixtures hold.
CASES = {
    "9-element MI": (GFX942, "gfx942", 0, 0),
    "MI": (GFX942, "gfx942", 0, 1),
    "non-MI": (GFX942, "gfx942", 0, 2),
    "joint groups": (GFX942, "gfx942", 0, 3),
    "wave32 9-element MI": (GFX1201, "gfx1201", 0, 0),
}


def generator_run(config_file, arch, problem, group):
    """What a benchmark run derives for one size group, every permutation in its order.

    This follows the run's own path, independently of the activation under test, with global
    parameters from the config, ``BenchmarkProcess``, ``constructForkPermutations`` and
    ``_generate_single_solution``. The caller's global parameters are put back after.
    """
    held, listed = deepcopy(dict(globalParameters)), validParameters["ISA"]
    try:
        restoreDefaultGlobalParameters()
        config = LibraryIO.read(str(config_file))
        with contextlib.redirect_stdout(io.StringIO()):
            assembler, capabilities = toolchain(arch)
            assignGlobalParameters(config["GlobalParameters"], capabilities)
            debug = makeDebugConfig(config["GlobalParameters"])
            entry = config["BenchmarkProblems"][problem]
            process = BenchmarkProcess(entry[0], entry[1 + group], False, gfxName=arch)
            step = process[0]
            forks = list(constructForkPermutations(step.forkParams, step.paramGroups))
            solutions = [
                BenchmarkProblems._generate_single_solution(
                    fork, process.problemType, step.constantParams, assembler, debug, capabilities
                )
                for fork in forks
            ]
        return step, forks, solutions
    finally:
        globalParameters.clear()
        globalParameters.update(held)
        validParameters["ISA"] = listed


@pytest.fixture(scope="module")
def runs():
    """Every case activated with all its permutations, beside the generator's own run."""
    found = {}
    for name, (config, arch, problem, group) in CASES.items():
        step, forks, solutions = generator_run(config, arch, problem, group)
        document = activate_config(
            config, arch=arch, problem=problem, group=group, permutations=list(range(len(forks)))
        )
        found[name] = {"step": step, "forks": forks, "solutions": solutions, "document": document}
    return found


def effective(document, slot):
    """What one witness binds, as the effective typed-value key of each field."""
    return {
        cell["field"]: value_key(cell["effective"])
        for cell in light(document, slot)["fields"]
        if "effective" in cell and not cell["field"].startswith("target/")
    }


def requested(document, slot):
    return {
        cell["field"]: cell["requested"]
        for cell in light(document, slot)["fields"]
        if "requested" in cell
    }


def expected(solution, index):
    """The state of a derived solution, as field and typed-value key, read independently."""
    state = solution.getAttributes()
    found = {
        index.of(key): value_key(typed(_plain(value)))
        for key, value in state.items()
        if key not in CONTAINERS
    }
    for key, value in state["ProblemType"].getAttributes().items():
        found[index.of(key, "ProblemType")] = value_key(typed(_plain(value)))
    for key, value in (state.get("InternalSupportParams") or {}).items():
        found[index.of(key, "InternalSupportParams")] = value_key(typed(_plain(value)))
    return found


# A selected permutation is the generator's own derivation ------------------------------


def test_every_case_activates_and_validates(runs):
    for name, run in runs.items():
        validate(run["document"])
        section = run["document"]["witnesses"][0]
        assert section["profile"] == CONFIG == section["context"]["profile"], name
        assert section["unclassified"] == [] and section["fields"] == [], name
        assert section["slots"] == len(run["forks"]) == section["region"]["permutations"], name
        assert section["rows"]["count"] == 0


def test_permutation_n_is_the_generators_permutation_n(runs):
    for name, run in runs.items():
        step = run["step"]
        for ordinal, fork in enumerate(run["forks"]):
            _, chosen = permutations_at(step.forkParams, step.paramGroups, [ordinal])[ordinal]
            assert list(chosen.items()) == list(fork.items()), (name, ordinal)
        with pytest.raises(ValueError, match="no permutation"):
            permutations_at(step.forkParams, step.paramGroups, [len(run["forks"])])


@pytest.mark.parametrize("case", list(CASES))
def test_a_selected_permutation_state_equals_the_generators(runs, case):
    """The witness binds exactly the state ``_build_and_validate_solution`` returns."""
    run = runs[case]
    document = run["document"]
    index = FieldIndex(document["catalog"])
    states = slot_states(document["witnesses"][0])
    for slot, solution in enumerate(run["solutions"]):
        if solution is None:
            assert states[slot] in ("refused", "indeterminate"), (case, slot)
            continue
        assert states[slot] == "accepted", (case, slot)
        assert effective(document, slot) == expected(solution, index), (case, slot)


def test_each_case_derives_the_states_it_covers(runs):
    counts = {
        name: {
            state: slot_states(run["document"]["witnesses"][0]).count(state)
            for state in ("accepted", "refused", "indeterminate")
        }
        for name, run in runs.items()
    }
    assert counts["9-element MI"] == {"accepted": 12, "refused": 4, "indeterminate": 0}
    assert counts["non-MI"] == {"accepted": 4, "refused": 4, "indeterminate": 0}
    assert counts["MI"] == {"accepted": 0, "refused": 0, "indeterminate": 2}
    assert counts["wave32 9-element MI"]["accepted"] == 3


def test_a_9_element_mi_is_requested_as_written_and_converted_by_the_step(runs):
    document = runs["9-element MI"]["document"]
    asked, bound = requested(document, 0), light(document, 0)["fields"]
    cells = {cell["field"]: cell for cell in bound}
    assert asked["solution/MatrixInstruction"] == [16, 16, 4, 1, 1, 4, 4, 2, 2]
    assert cells["solution/MatrixInstruction"]["effective"] == [16, 16, 4, 1]
    assert cells["solution/MatrixInstruction"]["differs"]
    # The converted geometry is the step's derivation, never a request of the config.
    for name in ("mi/MIWaveTile", "mi/MIWaveGroup", "mi/MIBlock"):
        assert cells[name]["origin"] == "derived" and "requested" not in cells[name]
    assert cells["mi/MIWaveTile"]["effective"] == [4, 4]


def test_a_wave32_target_resolves_the_automatic_wavefront(runs):
    cells = {
        cell["field"]: cell for cell in light(runs["wave32 9-element MI"]["document"], 0)["fields"]
    }
    assert cells["solution/WavefrontSize"]["requested"] == -1
    assert cells["solution/WavefrontSize"]["effective"] == 32
    assert cells["mi/EnableMatrixInstruction"]["effective"] is True


def test_no_matrix_instruction_disables_it(runs):
    cells = {cell["field"]: cell for cell in light(runs["non-MI"]["document"], 0)["fields"]}
    assert cells["solution/MatrixInstruction"]["effective"] == []
    assert cells["mi/EnableMatrixInstruction"]["effective"] is False


def test_origins_say_who_asked(runs):
    cells = {cell["field"]: cell for cell in light(runs["9-element MI"]["document"], 0)["fields"]}
    assert cells["solution/DepthU"]["origin"] == "stored"  # a fork parameter
    assert cells["solution/KernelLanguage"]["origin"] == "stored"  # a common parameter
    assert cells["solution/LdsPadA"]["origin"] == "stored"  # a group entry
    assert cells["solution/ISA"]["origin"] == "file-default"  # supplied by the step
    assert cells["problem/DataType"]["origin"] == "stored"
    assert cells["derived/MacroTile0"]["origin"] == "derived"


# Exceptions are indeterminate, refusals are refused ------------------------------------


def test_a_refusal_is_refused_with_the_generators_message(runs):
    section = runs["9-element MI"]["document"]["witnesses"][0]
    states = slot_states(section)
    assert {slot for slot, state in enumerate(states) if state == "refused"} == {12, 13, 14, 15}
    assert all("bytes of LDS" in cause for cause in section["refused"].values())
    assert section["indeterminate"] == {} and section["unchecked"] == {}
    # A refused permutation still carries the state the generator refused.
    assert effective(runs["9-element MI"]["document"], 12)["derived/MacroTile0"]


def test_a_swallowed_exception_is_indeterminate_not_refused(runs):
    """The MI check raises on a 4-element MI. The step returns None for it, as for a
    refusal; the profile records the exception and never calls the permutation refused."""
    assert runs["MI"]["solutions"] == [None, None]
    section = runs["MI"]["document"]["witnesses"][0]
    assert slot_states(section) == ["indeterminate", "indeterminate"]
    assert section["refused"] == {} and section["unchecked"] == {}
    for cause in section["indeterminate"].values():
        assert cause.startswith("TensileLite raised AssertionError")
        assert "missing EnableMatrixInstruction" in cause
    record = light(runs["MI"]["document"], 0)["witness"]
    assert record["state"] == "indeterminate" and record["refused"] is None
    assert record["indeterminate"].startswith("TensileLite raised")


def test_an_injected_exception_is_indeterminate(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("the derivation broke")

    monkeypatch.setattr(BenchmarkProblems, "Solution", broken)
    document = activate_config(GFX942, arch="gfx942", permutations=[0])
    section = document["witnesses"][0]
    assert slot_states(section) == ["indeterminate"] and section["refused"] == {}
    assert section["indeterminate"] == {
        "0": "TensileLite raised RuntimeError: the derivation broke"
    }
    validate(document)


def test_a_type_error_is_refused(monkeypatch):
    def mistyped(*args, **kwargs):
        raise ConfigTypeError("DepthU is str, where TensileLite expects int")

    monkeypatch.setattr(BenchmarkProblems, "Solution", mistyped)
    section = activate_config(GFX942, arch="gfx942", permutations=[1])["witnesses"][0]
    assert slot_states(section) == ["refused"] and section["indeterminate"] == {}
    assert "DepthU is str" in section["refused"]["0"]


def test_an_mi_check_that_returns_false_is_refused(monkeypatch):
    monkeypatch.setattr(BenchmarkProblems, "validateMIParameters", lambda *args: False)
    section = activate_config(GFX942, arch="gfx942", permutations=[0])["witnesses"][0]
    assert slot_states(section) == ["refused"]
    assert section["refused"] == {"0": MI_REFUSED}


def test_the_outcome_separates_what_none_hides(runs):
    """``_build_and_validate_solution`` fills ``outcome`` and keeps its return value."""
    step = runs["MI"]["step"]
    held, listed = deepcopy(dict(globalParameters)), validParameters["ISA"]
    try:
        restoreDefaultGlobalParameters()
        assembler, capabilities = toolchain("gfx942")
        debug = makeDebugConfig({})
        request = {"ProblemType": {}, "ISA": next(iter(capabilities))}
        request.update(step.constantParams)
        request.update(runs["MI"]["forks"][0])
        outcome = {}
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            got = BenchmarkProblems._build_and_validate_solution(
                deepcopy(request), assembler, debug, capabilities, outcome=outcome
            )
            again = BenchmarkProblems._build_and_validate_solution(
                deepcopy(request), assembler, debug, capabilities
            )
    finally:
        globalParameters.clear()
        globalParameters.update(held)
        validParameters["ISA"] = listed
    assert got is None and again is None
    assert outcome["error"].startswith("AssertionError: ") and "check" not in outcome
    # The step prints its own report of the error both times.
    assert printed.getvalue().count("Error processing permutation") == 2


def test_a_bypassed_permutation_is_unchecked(tmp_path):
    config = LibraryIO.read(str(GFX942))
    config["BenchmarkProblems"][0][1]["BenchmarkCommonParameters"].append({"NoReject": [True]})
    path = tmp_path / "noreject.yaml"
    path.write_text(yaml.safe_dump(config))
    section = activate_config(path, arch="gfx942", permutations=[0, 12])["witnesses"][0]
    assert slot_states(section) == ["indeterminate", "indeterminate"]
    assert set(section["unchecked"]) == {"0", "1"} and section["indeterminate"] == {}
    assert all("NoReject" in cause for cause in section["unchecked"].values())


# Groups stay joint ---------------------------------------------------------------------


def group_values(document, slot):
    """The values the group entries of one witness's permutation set together."""
    section = document["witnesses"][0]
    groups = section["region"]["groups"]
    together = {}
    for group, entry in zip(groups, section["permutations"][slot]["groups"]):
        together.update(group["entries"][entry]["values"])
    return together


@pytest.mark.parametrize("case", ["9-element MI", "joint groups"])
def test_groups_stay_joint(runs, case):
    """No value combination outside a group's entries is lit as a witness."""
    document = runs[case]["document"]
    section = document["witnesses"][0]
    groups = section["region"]["groups"]
    allowed = [
        {
            tuple(sorted((name, value_key(value)) for name, value in entry["values"].items()))
            for entry in group["entries"]
        }
        for group in groups
    ]
    seen = [set() for _ in groups]
    for slot in range(section["slots"]):
        asked = requested(document, slot)
        for place, group in enumerate(groups):
            names = {name for entry in group["entries"] for name in entry["values"]}
            combination = tuple(sorted((name, value_key(asked[name])) for name in names))
            assert combination in allowed[place], (case, slot, combination)
            seen[place].add(combination)
        for name, value in group_values(document, slot).items():
            assert value_key(asked[name]) == value_key(value)
    assert seen == allowed  # every entry is taken by some permutation, and nothing else


def test_a_group_entry_with_a_list_expands_into_entries(runs):
    groups = runs["joint groups"]["document"]["witnesses"][0]["region"]["groups"]
    pads = [entry["values"] for entry in groups[1]["entries"]]
    assert pads == [
        {"solution/LdsPadA": 0, "solution/LdsPadB": 0},
        {"solution/LdsPadA": 4, "solution/LdsPadB": 0},
        {"solution/LdsPadA": 4, "solution/LdsPadB": 4},
    ]
    assert [entry["permutations"] for entry in groups[0]["entries"]] == [6, 6]
    assert [entry["permutations"] for entry in groups[1]["entries"]] == [4, 4, 4]


def test_the_validator_refuses_a_witness_outside_its_group_entry(runs):
    document = deepcopy(runs["9-element MI"]["document"])
    section = document["witnesses"][0]
    section["permutations"][0]["groups"] = [1]  # the entry with padding 4; slot 0 binds 0
    with pytest.raises(SpaceError, match="names entries its permutation lacks"):
        validate(document)
    document = deepcopy(runs["9-element MI"]["document"])
    document["witnesses"][0]["region"]["groups"][0]["entries"][0]["permutations"] += 1
    with pytest.raises(SpaceError, match="not taken as counted"):
        validate(document)


# A region shows counts and never a polyline -------------------------------------------


def test_an_unexpanded_config_lights_a_region():
    document = activate_config(GFX942, arch="gfx942")
    validate(document)
    section = document["witnesses"][0]
    assert section["slots"] == 0 and section["ids"] == [] and section["columns"] == {}
    record = region(document)
    assert record["kind"] == "region" and record["witnesses"] == []
    assert record["permutations"] == 16
    cells = {cell["field"]: cell for cell in record["fields"]}
    counts = lambda name: {
        value_key(item["value"]): item["count"] for item in cells[name]["values"]
    }
    assert counts("solution/DepthU") == {"16": 8, "32": 8}
    assert counts("solution/PrefetchGlobalRead") == {"1": 8, "2": 8}
    assert counts("solution/LdsPadA") == {"0": 8, "4": 8}
    assert counts("solution/KernelLanguage") == {'"Assembly"': 16}
    assert cells["solution/DepthU"]["origin"] == "stored"
    assert cells["solution/ISA"]["origin"] == "file-default"
    for cell in record["fields"]:
        assert sum(item["count"] for item in cell["values"]) == 16, cell["field"]
    assert record["free"] == [
        "solution/DepthU",
        "solution/MatrixInstruction",
        "solution/PrefetchGlobalRead",
    ]
    # A region is a set. No witness binds it and nothing draws a stroke through it.
    rows = witness_rows(section)
    order = [cell["field"] for cell in record["fields"]]
    assert rows == [] and strokes(rows, [], order) == []
    assert "ids" not in record and "segments" not in json.dumps(record)


def test_a_region_is_the_same_with_or_without_witnesses(runs):
    expanded = runs["9-element MI"]["document"]
    alone = activate_config(GFX942, arch="gfx942")
    assert alone["witnesses"][0]["region"] == expanded["witnesses"][0]["region"]
    assert region(alone)["fields"] == region(expanded)["fields"]
    assert [item["permutation"] for item in region(expanded)["witnesses"]] == list(range(16))


def test_only_selected_witnesses_draw_strokes(runs):
    document = runs["9-element MI"]["document"]
    section = document["witnesses"][0]
    rows = witness_rows(section)
    order = list(section["columns"])
    drawn = strokes(rows, [section["ids"][3]], order)
    assert drawn and {segment["witness"] for segment in drawn} == {section["ids"][3]}
    assert strokes(rows, [], order) == []


# Profiles never share a support set ---------------------------------------------------


def as_logic_load(section):
    """The same columns, slots and states, claimed by the other profile."""
    copy = deepcopy(section)
    context = {key: value for key, value in copy["context"].items() if key not in ("id", "target")}
    context["profile"] = "logic-load"
    copy["context"] = {
        "id": identity("context", context),
        **context,
        "target": section["context"]["target"],
    }
    copy["profile"] = "logic-load"
    copy["ids"] = witness_ids(copy)
    return copy


def test_equal_values_in_two_profiles_do_not_share_a_support_set(runs):
    """A benchmark-config and a logic-load witness with equal values stay apart."""
    config = runs["9-element MI"]["document"]["witnesses"][0]
    logic = as_logic_load(config)
    assert not set(config["ids"]) & set(logic["ids"])
    rows = witness_rows(config) + witness_rows(logic)
    pins = [("solution/DepthU", "effective", 16), ("solution/LdsPadA", "effective", 0)]
    found = support(rows, pins, profile=CONFIG, context=config["context"]["id"])
    other = support(rows, pins, profile="logic-load", context=logic["context"]["id"])
    assert found and other
    assert {row["profile"] for row in found} == {CONFIG}
    assert {row["profile"] for row in other} == {"logic-load"}
    assert not {row["id"] for row in found} & {row["id"] for row in other}
    # The same values in the other profile's context have no support at all.
    assert support(rows, pins, profile=CONFIG, context=logic["context"]["id"]) == []
    assert support(rows, pins, profile="logic-load", context=config["context"]["id"]) == []


def test_a_shipped_logic_witness_and_a_config_witness_stay_apart(runs):
    logic = activate(FIXTURES / "gfx942.yaml")["witnesses"][0]
    config = runs["9-element MI"]["document"]["witnesses"][0]
    logic_rows, config_rows = witness_rows(logic), witness_rows(config)
    accepted = lambda rows: [row for row in rows if row["state"] == "accepted"]
    shared = [
        (name, key)
        for name, key in accepted(config_rows)[0]["effective"].items()
        if not name.startswith("target/")
        and any(row["effective"].get(name) == key for row in accepted(logic_rows))
    ]
    assert shared  # values both profiles bind
    pins = [(name, "effective", json.loads(key)) for name, key in shared[:3]]
    rows = logic_rows + config_rows
    found = support(rows, pins, profile=CONFIG, context=config["context"]["id"])
    other = support(rows, pins, profile="logic-load", context=logic["context"]["id"])
    assert found and all(row["profile"] == CONFIG for row in found)
    assert all(row["profile"] == "logic-load" for row in other)
    assert config["context"]["id"] != logic["context"]["id"]
    assert not set(config["ids"]) & set(logic["ids"])


def test_the_validator_keeps_regions_to_their_profile(runs):
    logic = activate(FIXTURES / "gfx942.yaml")
    logic["witnesses"][0]["region"] = deepcopy(runs["MI"]["document"]["witnesses"][0]["region"])
    with pytest.raises(SpaceError, match="only a benchmark-config section has a region"):
        validate(logic)
    document = deepcopy(runs["MI"]["document"])
    del document["witnesses"][0]["region"]
    with pytest.raises(SpaceError, match="has a region"):
        validate(document)


# Activation stays on the CPU and leaves the generator as it found it ------------------


def test_activation_restores_the_global_parameters():
    before = deepcopy(dict(globalParameters))
    listed = validParameters["ISA"]
    activate_config(GFX1201, arch="gfx1201", permutations=[0])
    assert dict(globalParameters) == before and validParameters["ISA"] is listed


def test_activation_never_builds_or_benchmarks(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a config's region and witnesses must not build or run anything")

    for name in (
        "runClient",
        "writeClientConfig",
        "prepareBenchmarkFiles",
        "benchmarkKernelStages",
    ):
        monkeypatch.setattr(BenchmarkProblems, name, forbidden)
    monkeypatch.setattr(BenchmarkProblems, "main", forbidden)
    document = activate_config(GFX942, arch="gfx942", permutations=[0, 13])
    assert slot_states(document["witnesses"][0]) == ["accepted", "refused"]


def test_bad_indexes_are_errors_not_states():
    with pytest.raises(ValueError, match="one architecture"):
        activate_config(GFX942, arch="")
    with pytest.raises(ValueError, match="no problem 1"):
        activate_config(GFX942, arch="gfx942", problem=1)
    with pytest.raises(ValueError, match="no 4"):
        activate_config(GFX942, arch="gfx942", group=4)
    with pytest.raises(ValueError, match="16 permutations; no 16"):
        activate_config(GFX942, arch="gfx942", permutations=[16])
    with pytest.raises(ValueError, match="chosen once"):
        activate_config(GFX942, arch="gfx942", permutations=[1, 1])
    with pytest.raises(ValueError, match="integer ordinal"):
        activate_config(GFX942, arch="gfx942", permutations=[True])
    with pytest.raises(ValueError, match="does not support"):
        activate_config(GFX942, arch="gfx000")


@pytest.mark.parametrize(
    "config, message",
    [
        ({}, "BenchmarkProblems list"),
        ({"BenchmarkProblems": [[]]}, "has no problem type"),
        ({"BenchmarkProblems": [[{}, []]]}, "is not a mapping"),
        ({"BenchmarkProblems": [[{}, {}]], "GlobalParameters": [1]}, "GlobalParameters must be"),
    ],
)
def test_malformed_json_config_identifies_the_bad_section(tmp_path, config, message):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        activate_config(path, arch="gfx942")


def test_witnesses_keep_the_order_they_were_asked_in(runs):
    section = activate_config(GFX942, arch="gfx942", permutations=[13, 2])["witnesses"][0]
    full = runs["9-element MI"]["document"]["witnesses"][0]
    assert [record["permutation"] for record in section["permutations"]] == [13, 2]
    assert section["ids"] == [full["ids"][13], full["ids"][2]]
    assert slot_states(section) == ["refused", "accepted"]


# Command line --------------------------------------------------------------------------


def test_region_and_light_commands(runs, tmp_path):
    result = space_cli("region", "--config", GFX942, "--arch", "gfx942", "--group", "3")
    assert result.returncode == 0, result.stderr.decode()
    record = json.loads(result.stdout)
    assert record["kind"] == "region" and record["permutations"] == 12
    assert len(record["groups"]) == 2

    result = space_cli("light", "--config", GFX942, "--arch", "gfx942", "--permutation", "13")
    assert result.returncode == 0, result.stderr.decode()
    record = json.loads(result.stdout)
    full = runs["9-element MI"]["document"]
    assert record["witness"]["permutation"] == 13 and record["witness"]["state"] == "refused"
    assert record["witness"]["id"] == full["witnesses"][0]["ids"][13]
    assert record["fields"] == json.loads(json.dumps(light(full, 13)["fields"]))

    output = tmp_path / "space.json"
    result = space_cli(
        "witnesses",
        "--config",
        GFX942,
        "--arch",
        "gfx942",
        "--group",
        "1",
        "--permutation",
        "0",
        "--permutation",
        "1",
        "-o",
        output,
    )
    assert result.returncode == 0, result.stderr.decode()
    document = json.loads(output.read_bytes())
    validate(document)
    assert slot_states(document["witnesses"][0]) == ["indeterminate", "indeterminate"]


@pytest.mark.parametrize(
    "arguments, message",
    [
        (("light", "--config", GFX942, "--permutation", "0"), b"needs --arch"),
        (("light", "--config", GFX942, "--arch", "gfx942"), b"exactly one --permutation"),
        (
            (
                "light",
                "--config",
                GFX942,
                "--arch",
                "gfx942",
                "--permutation",
                "-1",
                "--permutation",
                "0",
            ),
            b"exactly one --permutation",
        ),
        (
            ("light", "--logic", FIXTURES / "gfx942.yaml", "--slot", "0", "--permutation", "0"),
            b"--permutation reads a --config",
        ),
        (("witnesses", "--logic", FIXTURES / "gfx942.yaml", "--problem", "0"), b"--problem reads"),
        (
            ("light", "--logic", FIXTURES / "gfx942.yaml", "--slot", "0", "--group", "42"),
            b"--group reads",
        ),
        (("light", "--config", GFX942, "--arch", "gfx942", "--slot", "0"), b"--slot selects"),
        (("witnesses",), b"either --logic or --config"),
        (("region", "--config", GFX942, "--arch", "gfx942", "--group", "9"), b"no 9"),
        (
            ("light", "--logic", FIXTURES / "gfx942.yaml", "--config", GFX942, "--arch", "gfx942"),
            b"either --logic or --config",
        ),
    ],
)
def test_the_command_refuses_unclear_requests(arguments, message):
    result = space_cli(*arguments)
    assert result.returncode == 2 and message in result.stderr, result.stderr.decode()


def test_the_command_refuses_to_overwrite_its_config(tmp_path):
    config = tmp_path / "config.yaml"
    shutil.copyfile(GFX942, config)
    before = config.read_bytes()
    result = space_cli("region", "--config", config, "--arch", "gfx942", "-o", config)
    assert result.returncode == 2 and b"cannot overwrite --config" in result.stderr
    assert config.read_bytes() == before


def test_the_package_exports_the_profile():
    from .. import space
    from ..space import schema

    assert space.activate_config is activate_config
    assert space.region is schema.region is region
    assert "activate_config" in space.__all__ and "region" in space.__all__


# Shipped configs with groups that set different keys, overlapping groups, no forks -----

SHIPPED = FIXTURES.parents[2] / "Tests/common/gemm"


def native_step(config_file, arch, problem, group):
    """A benchmark run's step for one size group and every fork permutation it yields.

    ``forkParametersEnabled`` is the size group's own ``ForkParameters``. Empty or null
    means the run derives no fork permutation at all.
    """
    held, listed = deepcopy(dict(globalParameters)), validParameters["ISA"]
    try:
        restoreDefaultGlobalParameters()
        config = LibraryIO.read(str(config_file))
        settings = config.get("GlobalParameters") or {}
        with contextlib.redirect_stdout(io.StringIO()):
            assembler, capabilities = toolchain(arch)
            assignGlobalParameters(settings, capabilities)
            debug = makeDebugConfig(settings)
            entry = config["BenchmarkProblems"][problem]
            process = BenchmarkProcess(entry[0], entry[1 + group], False, gfxName=arch)
            step = process[0]
            enabled = entry[1 + group].get("ForkParameters")
            forks = (
                list(constructForkPermutations(step.forkParams, step.paramGroups))
                if enabled
                else []
            )
        return {
            "step": step,
            "forks": forks,
            "process": process,
            "derive": lambda fork: BenchmarkProblems._generate_single_solution(
                fork, process.problemType, step.constantParams, assembler, debug, capabilities
            ),
        }
    finally:
        globalParameters.clear()
        globalParameters.update(held)
        validParameters["ISA"] = listed


def native_counts(document, native):
    """Per field, how many of the run's permutations request each typed value."""
    index = FieldIndex(document["catalog"])
    counts = {}
    for fork in native["forks"]:
        request = {k: v for k, v in native["step"].constantParams.items() if k not in CONTAINERS}
        request.update(fork)
        for key, value in request.items():
            found = counts.setdefault(index.of(key), {})
            key = value_key(typed(_plain(value)))
            found[key] = found.get(key, 0) + 1
    return counts


def assert_region_is_native(document, native):
    held = document["witnesses"][0]["region"]
    total = len(native["forks"])
    assert held["permutations"] == total
    expected = native_counts(document, native)
    listed = {
        name: entry
        for name, entry in held["fields"].items()
        if name != "solution/ISA" and not name.startswith(("problem/", "derived/ProblemType."))
    }
    assert set(listed) == set(expected)
    for name, entry in listed.items():
        got = {value_key(value): count for value, count in zip(entry["values"], entry["counts"])}
        assert got == expected[name], name
        assert entry["absent"] == total - sum(expected[name].values()), name


def assert_requests_are_native(document, native):
    """Each chosen witness requests exactly the run's permutation at its ordinal."""
    section = document["witnesses"][0]
    index = FieldIndex(document["catalog"])
    for slot, record in enumerate(section["permutations"]):
        asked = requested(document, slot)
        for key, value in native["forks"][record["permutation"]].items():
            assert value_key(asked[index.of(key)]) == value_key(typed(_plain(value))), (slot, key)


@pytest.mark.parametrize(
    "config, arch, permutations",
    [
        (SHIPPED / "agntab_coverage_gfx942.yaml", "gfx942", [0, 31, 32, 63]),
        (SHIPPED / "gfx950/agntab_coverage_gfx950.yaml", "gfx950", [0, 63, 64, 127]),
    ],
)
def test_a_policy_key_one_group_entry_sets_is_absent_from_the_others(config, arch, permutations):
    """One entry sets WorkAssignment and the other leaves it to the candidate's policy
    default. The permutations of the second request no WorkAssignment at all."""
    native = native_step(config, arch, 0, 0)
    document = activate_config(config, arch=arch, permutations=permutations)
    validate(document)
    assert_region_is_native(document, native)
    assert_requests_are_native(document, native)
    held = document["witnesses"][0]["region"]
    assignment = held["fields"]["solution/WorkAssignment"]
    assert sum(assignment["counts"]) == assignment["absent"] == held["permutations"] // 2
    section = document["witnesses"][0]
    origins = decode_column(section["columns"]["solution/WorkAssignment"]["o"], section["slots"])
    for slot, record in enumerate(section["permutations"]):
        sets = "WorkAssignment" in native["step"].paramGroups[0][record["groups"][0]]
        assert (ORIGINS[origins[slot]] == "stored") == sets, slot


def test_overlapping_groups_merge_as_the_generator_merges_them():
    """Two groups both set SourceSwap; the later one wins. A witness requests what the
    run requests at its ordinal, and names the earlier value as overridden, never as
    a value it requests."""
    config = SHIPPED / "gfx12/bf16_gfx1250.yaml"
    native = native_step(config, "gfx1250", 0, 0)
    chosen = [0, 1, 17, 40, 79]
    document = activate_config(config, arch="gfx1250", permutations=chosen)
    validate(document)
    assert_region_is_native(document, native)
    assert_requests_are_native(document, native)
    states = slot_states(document["witnesses"][0])
    for slot, ordinal in enumerate(chosen):
        solution = native["derive"](native["forks"][ordinal])
        assert (states[slot] == "accepted") == (solution is not None), ordinal
    record = light(document, 0)["witness"]
    assert record["groups"] == [0, 0]
    assert record["overridden"] == [[0, "solution/SourceSwap"]]
    assert value_key(requested(document, 0)["solution/SourceSwap"]) == "false"


def write_config(tmp_path, change, name="config.yaml"):
    config = LibraryIO.read(str(GFX942))
    change(config["BenchmarkProblems"][0])
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    return path


def test_a_later_group_that_overrides_one_value_of_a_joint_entry(tmp_path):
    def change(problem):
        problem[1]["ForkParameters"][-1]["Groups"].append([{"LdsPadA": 4}])

    path = write_config(tmp_path, change)
    native = native_step(path, "gfx942", 0, 0)
    document = activate_config(path, arch="gfx942", permutations=list(range(16)))
    validate(document)
    assert_region_is_native(document, native)
    assert_requests_are_native(document, native)
    pads = {
        (
            value_key(requested(document, slot)["solution/LdsPadA"]),
            value_key(requested(document, slot)["solution/LdsPadB"]),
        )
        for slot in range(16)
    }
    assert pads == {("4", "0"), ("4", "4")}
    overridden = [light(document, slot)["witness"]["overridden"] for slot in range(16)]
    assert all(found == [[0, "solution/LdsPadA"]] for found in overridden)


def test_a_fork_parameter_every_entry_sets_is_not_free(tmp_path):
    def change(problem):
        problem[1]["ForkParameters"][-1]["Groups"] = [[{"DepthU": 16}, {"DepthU": 32}]]

    path = write_config(tmp_path, change)
    document = activate_config(path, arch="gfx942")
    validate(document)
    held = document["witnesses"][0]["region"]
    assert "solution/DepthU" not in held["free"] and "solution/PrefetchGlobalRead" in held["free"]
    assert_region_is_native(document, native_step(path, "gfx942", 0, 0))


@pytest.mark.parametrize("forks", [[], None])
def test_a_size_group_without_fork_parameters_has_no_permutation(tmp_path, forks):
    def change(problem):
        problem[1]["BenchmarkCommonParameters"].append(
            {"MatrixInstruction": [[16, 16, 4, 1, 1, 4, 4, 2, 2]]}
        )
        problem[1]["ForkParameters"] = forks

    path = write_config(tmp_path, change)
    document = activate_config(path, arch="gfx942")
    validate(document)
    held = document["witnesses"][0]["region"]
    assert held["forks"] is False and held["permutations"] == 0 and held["fields"] == {}
    with pytest.raises(ValueError, match="0 permutations; no 0"):
        activate_config(path, arch="gfx942", permutations=[0])


def test_a_custom_kernel_config_has_its_kernels_and_no_fork_permutation():
    config = SHIPPED / "gemm_ck_gfx942.yaml"
    document = activate_config(config, arch="gfx942")
    validate(document)
    held = document["witnesses"][0]["region"]
    assert held["permutations"] == 0 and held["custom_kernels"] == 4 and held["fields"] == {}
    with pytest.raises(ValueError, match="0 permutations; no 0"):
        activate_config(config, arch="gfx942", permutations=[0])


def test_a_permutation_the_step_would_search_is_indeterminate(tmp_path, monkeypatch):
    """A benchmark step replaces a ``LoopModelAutoSelect`` fork with the candidates its
    search keeps. TensileLite refuses the fork when it is derived as written, and the step
    never derives it that way."""
    from ...Components.LoopModel.Auto import expand
    from ..space import config

    def change(problem):
        problem[1]["ForkParameters"].append({"LoopModelAutoSelect": [0, 2]})

    path = write_config(tmp_path, change)
    native = native_step(path, "gfx942", 0, 0)
    forks = native["forks"]
    assert expand.wanted(native["step"].constantParams, forks)
    stated = next(
        ordinal
        for ordinal, fork in enumerate(forks)
        if not expand.count(fork) and native["derive"](fork) is not None
    )
    # The same permutation with a search asked for.
    searched = forks.index({**forks[stated], "LoopModelAutoSelect": 2})
    assert expand.count(forks[searched])
    assert native["derive"](forks[searched]) is None
    derived, derive = [], config._derive

    def spy(request, *rest):
        derived.append(request["LoopModelAutoSelect"])
        return derive(request, *rest)

    monkeypatch.setattr(config, "_derive", spy)
    document = activate_config(path, arch="gfx942", permutations=[stated, searched])
    # The profile derives the stated permutation and never the searched one.
    assert derived == [0]
    validate(document)
    assert_region_is_native(document, native)
    assert_requests_are_native(document, native)
    section = document["witnesses"][0]
    assert slot_states(section) == ["accepted", "indeterminate"]
    assert section["refused"] == {} and section["unchecked"] == {}
    assert list(section["indeterminate"]) == ["1"]
    assert "LoopModelAutoSelect" in section["indeterminate"]["1"]
    assert value_key(requested(document, 1)["solution/LoopModelAutoSelect"]) == "2"
    assert all("effective" not in cell for cell in light(document, 1)["fields"])


# An exception is indeterminate and draws nothing ------------------------------------------


def test_a_request_that_raised_draws_no_line_and_lights_no_fact(runs):
    document = runs["MI"]["document"]
    section = document["witnesses"][0]
    rows = witness_rows(section, section_fields(document, section))
    assert all(row["effective"] == {} and not row["unchecked"] for row in rows)
    order = [field["id"] for field in document["catalog"]["fields"]]
    assert strokes(rows, section["ids"], order) == []
    assert all("effective" not in cell for cell in light(document, 0)["fields"])


def test_an_unchecked_declaration_still_draws(tmp_path):
    def change(problem):
        problem[1]["BenchmarkCommonParameters"].append({"NoReject": [True]})

    document = activate_config(write_config(tmp_path, change), arch="gfx942", permutations=[0])
    section = document["witnesses"][0]
    rows = witness_rows(section, section_fields(document, section))
    assert rows[0]["unchecked"]
    assert strokes(rows, section["ids"], list(section["columns"]))


def test_without_a_compiler_the_region_stays_and_permutations_are_indeterminate(monkeypatch):
    from .. import logic_loader

    def missing(*args, **kwargs):
        raise FileNotFoundError("amdclang++ is not installed")

    monkeypatch.setattr(logic_loader, "validateToolchain", missing)
    document = activate_config(GFX942, arch="gfx942", permutations=[0, 13])
    validate(document)
    section = document["witnesses"][0]
    assert section["region"]["permutations"] == 16
    assert slot_states(section) == ["indeterminate", "indeterminate"]
    assert section["refused"] == {} and section["unchecked"] == {}
    assert all(
        "amdclang++ is not installed" in cause for cause in section["indeterminate"].values()
    )
    assert section["context"]["target"] == {}
    with pytest.raises(ValueError, match="does not support"):
        activate_config(GFX942, arch="gfx000")


# Witness records are what the validator checked -------------------------------------------


def test_a_permutation_record_carries_its_ordinal_and_entries_and_nothing_else(runs):
    document = deepcopy(runs["9-element MI"]["document"])
    section = document["witnesses"][0]
    forged = {"state": "accepted", "id": "0" * 32, "profile": "logic-load", "refused": None}
    section["permutations"][12].update(forged)
    # The reader refuses it, and light never lets it stand for the witness.
    with pytest.raises(SpaceError, match="names no permutation"):
        validate(document)
    record = light(document, 12)["witness"]
    assert record["state"] == "refused" and record["id"] == section["ids"][12]
    assert record["profile"] == CONFIG and record["refused"]


def test_the_context_identifier_is_checked(runs):
    document = deepcopy(runs["9-element MI"]["document"])
    context = document["witnesses"][0]["context"]
    context["flags"]["splitGSU"] = not context["flags"]["splitGSU"]
    with pytest.raises(SpaceError, match="context identifier"):
        validate(document)
    document = deepcopy(runs["9-element MI"]["document"])
    target = document["witnesses"][0]["context"]["target"]
    target[next(iter(target))] = "forged"
    with pytest.raises(SpaceError, match="capability hash"):
        validate(document)


def test_a_section_claimed_by_the_other_profile_keeps_no_identity(runs):
    document = deepcopy(runs["9-element MI"]["document"])
    section = document["witnesses"][0]
    section["profile"] = section["context"]["profile"] = "logic-load"
    section["attestation"]["derives"]["profile"] = "logic-load"
    with pytest.raises(SpaceError, match="context identifier"):
        validate(document)


def swap_ordinals(section):
    first, second = section["permutations"][0], section["permutations"][1]
    first["permutation"], second["permutation"] = second["permutation"], first["permutation"]


@pytest.mark.parametrize(
    "tamper, message",
    [
        (lambda s: s["permutations"].__setitem__(1, deepcopy(s["permutations"][0])), "one slot"),
        (swap_ordinals, "not the value"),
        (
            lambda s: s["region"]["fields"]["solution/DepthU"].update(
                values=[81, 92], counts=[6, 6]
            ),
            "counts of solution/DepthU",
        ),
        (
            lambda s: s["region"]["fields"]["solution/DepthU"].update(counts=[1, 11]),
            "counts of solution/DepthU",
        ),
        (lambda s: s["region"]["groups"][0]["entries"][0].update(permutations=0), "not taken"),
        (lambda s: s["region"].update(permutations=13), "not those counted"),
        (lambda s: s["region"]["fields"]["solution/LdsPadA"].update(absent=1), "absent"),
    ],
)
def test_the_validator_counts_the_region_again(runs, tamper, message):
    document = deepcopy(runs["joint groups"]["document"])
    tamper(document["witnesses"][0])
    with pytest.raises(SpaceError, match=message):
        validate(document)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda s: s["region"]["fields"].__setitem__("solution/DepthU", None),
        lambda s: s["region"]["groups"].__setitem__(0, None),
        lambda s: s["region"]["groups"][0]["entries"].__setitem__(0, None),
        lambda s: s["region"]["fields"]["solution/DepthU"]["values"].__setitem__(0, {"v": 7}),
        lambda s: next(iter(s["columns"].values()))["values"].__setitem__(0, {"v": 7}),
        lambda s: s["source"].pop("config_file"),
        lambda s: s["region"]["axes"].__setitem__(0, None),
    ],
)
def test_a_malformed_document_is_a_schema_error(runs, tamper):
    document = deepcopy(runs["joint groups"]["document"])
    tamper(document["witnesses"][0])
    with pytest.raises(SpaceError):
        validate(document)


# Activation leaves the process as it found it -------------------------------------------


def generator_globals():
    import rocisa

    from ...SolutionStructs.Solution import _stinkyTuneAnnounced

    return (
        deepcopy(dict(globalParameters)),
        list(validParameters["ISA"]),
        sorted(map(str, rocisa.rocIsa.getInstance().getData())),
        set(_stinkyTuneAnnounced),
    )


def test_sequential_activations_restore_the_isa_cache_and_notices(tmp_path):
    def change(problem):
        problem[1]["BenchmarkCommonParameters"].append(
            {"StinkyTofuParameters": [{"DsReadCyclesPerLoad": 4}]}
        )

    path = write_config(tmp_path, change)
    before = generator_globals()
    activate_config(path, arch="gfx942", permutations=[0])
    activate_config(GFX1201, arch="gfx1201", permutations=[0])
    assert generator_globals() == before


def test_overlapping_activations_take_turns_and_restore_everything(monkeypatch):
    import threading

    from ...SolutionStructs import Utilities
    from ..space import config as module

    real, entered, release = (
        module.toolchain,
        [threading.Event(), threading.Event()],
        threading.Event(),
    )
    calls = []

    def gated(arch):
        place = len(calls)
        calls.append(arch)
        entered[place].set()
        if place == 0:
            assert release.wait(60)
        return real(arch)

    serial = {
        "a": activate_config(GFX942, arch="gfx942", permutations=[0, 13]),
        "b": activate_config(GFX1201, arch="gfx1201", permutations=[0]),
    }
    monkeypatch.setattr(module, "toolchain", gated)
    before, stdout, reject = generator_globals(), sys.stdout, Utilities.reject
    found, failures = {}, []

    def run(name, path, arch, chosen):
        try:
            found[name] = activate_config(path, arch=arch, permutations=chosen)
        except Exception as error:  # surfaced below
            failures.append(error)

    first = threading.Thread(target=run, args=("a", GFX942, "gfx942", [0, 13]))
    first.start()
    assert entered[0].wait(60)
    second = threading.Thread(target=run, args=("b", GFX1201, "gfx1201", [0]))
    second.start()
    # The second activation waits for the first to finish with the generator.
    assert not entered[1].wait(1.0)
    release.set()
    first.join(120)
    second.join(120)
    assert not failures and entered[1].is_set()
    assert generator_globals() == before and sys.stdout is stdout
    assert all(
        getattr(module_, "reject", reject) is reject
        for name, module_ in list(sys.modules.items())
        if name.startswith("tensilelite.")
    )
    for name in ("a", "b"):
        assert found[name]["witnesses"][0]["ids"] == serial[name]["witnesses"][0]["ids"]


def test_another_threads_output_is_kept_while_a_config_activates(monkeypatch, capsys):
    import threading

    from ..space import config as module

    real, inside, done = module.toolchain, threading.Event(), threading.Event()

    def gated(arch):
        inside.set()
        assert done.wait(60)
        return real(arch)

    monkeypatch.setattr(module, "toolchain", gated)
    worker = threading.Thread(target=activate_config, args=(GFX942,), kwargs={"arch": "gfx942"})
    worker.start()
    assert inside.wait(60)
    print("printed by another thread")
    done.set()
    worker.join(120)
    assert "printed by another thread" in capsys.readouterr().out


# The derivation hook ------------------------------------------------------------------------


def test_the_hook_keeps_nothing_unasked_and_forgets_its_last_result(monkeypatch):
    import gc
    import weakref

    live = weakref.WeakSet()

    class Broken(RuntimeError):
        def __init__(self, *args):
            super().__init__(*args)
            live.add(self)

    def broken(*args, **kwargs):
        raise Broken("the derivation broke")

    held, listed = deepcopy(dict(globalParameters)), validParameters["ISA"]
    try:
        restoreDefaultGlobalParameters()
        assembler, capabilities = toolchain("gfx942")
        debug = makeDebugConfig({})
        native = native_step(GFX942, "gfx942", 0, 0)
        request = {"ProblemType": deepcopy(native["process"].problemType.state)}
        request["ISA"] = next(iter(capabilities))
        request.update(native["step"].constantParams)
        request.update(native["forks"][0])
        build = BenchmarkProblems._build_and_validate_solution
        outcome = {}
        with contextlib.redirect_stdout(io.StringIO()):
            monkeypatch.setattr(BenchmarkProblems, "Solution", broken)
            gc.disable()
            try:
                for _ in range(20):
                    assert build(deepcopy(request), assembler, debug, capabilities) is None
                assert len(live) == 0
                for _ in range(20):
                    build(deepcopy(request), assembler, debug, capabilities, outcome=outcome)
                assert len(live) == 0
            finally:
                gc.enable()
            assert outcome == {"error": "Broken: the derivation broke"}
            monkeypatch.undo()
            # A reused outcome says only what the latest call found.
            assert build(deepcopy(request), assembler, debug, capabilities, outcome=outcome)
            assert outcome == {}
    finally:
        globalParameters.clear()
        globalParameters.update(held)
        validParameters["ISA"] = listed


# Reading the config ---------------------------------------------------------------------


def test_the_config_is_parsed_once_from_the_fingerprinted_bytes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the config is parsed from the bytes it was fingerprinted from")

    monkeypatch.setattr(LibraryIO, "read", forbidden)
    monkeypatch.setattr(LibraryIO, "readYAML", forbidden)
    document = activate_config(GFX942, arch="gfx942")
    assert (
        document["witnesses"][0]["source"]["config_sha256"]
        == hashlib.sha256(GFX942.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("config.yml", lambda problem: None, b"Expected a .yaml or .json"),
        (
            "config.yaml",
            lambda problem: problem[1]["BenchmarkCommonParameters"].append({"NotAParameter": [1]}),
            b"Invalid parameter name",
        ),
        (
            "config.yaml",
            lambda problem: problem[1]["BenchmarkCommonParameters"].append(
                {"KernelLanguage": ["Nonsense"]}
            ),
            b"Invalid parameter value",
        ),
        (
            "config.yaml",
            lambda problem: problem[1].update(ForkParameters=[1]),
            b"list of one-key mappings",
        ),
        (
            "config.yaml",
            lambda problem: problem[1]["ForkParameters"][-1].update(Groups=[{"LdsPadA": 0}]),
            b"Groups must be lists of mappings",
        ),
    ],
)
def test_an_unreadable_config_is_a_usage_error(tmp_path, name, change, message):
    path = write_config(tmp_path, change, name)
    result = space_cli("region", "--config", path, "--arch", "gfx942")
    assert result.returncode == 2 and message in result.stderr, result.stderr.decode()


# Enumeration is lazy ----------------------------------------------------------------------


def test_permutations_are_found_without_listing_the_combinations():
    import tracemalloc

    groups = [[{f"G{place}": 0}, {f"G{place}": 1}] for place in range(14)]
    tracemalloc.start()
    try:
        found = permutations_at({"DepthU": [16, 32]}, groups, [0, 2**15 - 1])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert found[0][0] == [0] * 14 and found[2**15 - 1][0] == [1] * 14
    assert peak < 256 * 1024
    with pytest.raises(ValueError, match="at most"):
        permutations_at({}, [[{"A": 0}, {"A": 1}]] * 17, [0])


# The package keeps its public callables ------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "from tensilelite.Kintsugi.space import activate_config, activate",
        "from tensilelite.Kintsugi.space import activate, activate_config",
        "import tensilelite.Kintsugi.space.config; from tensilelite.Kintsugi.space import activate",
        "import tensilelite.Kintsugi.space.probe; import tensilelite.Kintsugi.space as space; activate = space.activate",
    ],
)
def test_activate_stays_the_function_in_any_import_order(statement):
    code = f"{statement}\nimport inspect, sys\nsys.exit(0 if inspect.isfunction(activate) else 1)"
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=FIXTURES.parents[3],
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_the_catalog_of_a_config_is_the_catalog_of_its_target():
    config = activate_config(GFX942, arch="gfx942")
    logic = activate(FIXTURES / "gfx942.yaml")
    assert config["catalog"]["id"] == logic["catalog"]["id"]
