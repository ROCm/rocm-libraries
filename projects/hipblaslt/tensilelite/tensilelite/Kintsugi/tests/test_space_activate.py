# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Witnesses of a logic file, with every slot, what it asked for and what the generator derived."""

import csv
import json
import lzma
import shutil
import sys
from copy import deepcopy

import pytest
import yaml

from ... import LibraryIO
from ...Common.GlobalParameters import defaultInternalSupportParams, defaultSolution
from ...SolutionStructs.Problem import _defaultProblemType
from .. import load_logic
from ..space.activate import PROFILE, SCOPE, _plain, activate, activate_files
from ..space.catalog import CONTAINERS, FieldIndex, build_catalog, generator_fingerprint
from ..space.schema import (
    CONTEXT_ORIGIN,
    ORIGINS,
    SpaceError,
    decode_column,
    light,
    row_index,
    row_key,
    section_fields,
    slot_states,
    strokes,
    support,
    typed,
    validate,
    value_key,
    witness_rows,
)
from ..structure import stored_solutions
from .space_cases import (
    ARCHITECTURES,
    BYPASS,
    BYPASS_SLOT,
    FIXTURES,
    RANGE,
    ROWLESS,
    SHIPPED_SAMPLES,
    shipped,
    space_cli,
)


@pytest.fixture(scope="module")
def spaces():
    return {arch: activate(FIXTURES / f"{arch}.yaml") for arch in ARCHITECTURES}


def cells(document, slot):
    return {cell["field"]: cell for cell in light(document, slot)["fields"]}


def state_fields(solution, index):
    """The field of every state key of one loaded solution, found independently of activation."""
    state = solution.getAttributes()
    found = [index.of(key) for key in state if key not in CONTAINERS]
    found += [index.of(key, "ProblemType") for key in state["ProblemType"].getAttributes()]
    found += [index.of(key, "InternalSupportParams") for key in state["InternalSupportParams"]]
    return found


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_state_key_of_the_fixtures_has_exactly_one_field(spaces, arch):
    document = spaces[arch]
    validate(document)
    section = document["witnesses"][0]
    assert section["unclassified"] == [] and section["fields"] == []
    index = FieldIndex(document["catalog"])
    solutions = load_logic(FIXTURES / f"{arch}.yaml").solutions
    assert section["slots"] == len(solutions)
    for slot, solution in enumerate(solutions):
        expected = state_fields(solution, index)
        assert len(set(expected)) == len(expected)  # no two keys share a field
        assert not [name for name in expected if name.startswith("unclassified/")]
        lit = cells(document, slot)
        bound = {name for name, cell in lit.items() if "effective" in cell}
        facts = {name for name in bound if name.startswith("target/")}
        assert bound - facts == set(expected)
        assert facts and all(lit[name]["origin"] == CONTEXT_ORIGIN for name in facts)
        state = solution.getAttributes()
        for key in ("DepthU", "WorkGroup", "ISA", "MacroTile0"):
            assert value_key(lit[index.of(key)]["effective"]) == value_key(
                typed(_plain(state[key]))
            )
    lanes = {field["lane"] for field in section_fields(document, section).values()}
    assert (
        "unclassified"
        not in {section_fields(document, section)[name]["lane"] for name in section["columns"]}
        and lanes
    )


@pytest.mark.parametrize("sample", sorted(SHIPPED_SAMPLES))
def test_every_state_key_of_shipped_logic_has_exactly_one_field(sample):
    document = activate(shipped(SHIPPED_SAMPLES[sample]))
    validate(document)
    section = document["witnesses"][0]
    assert section["unclassified"] == [], "a state key no source explains"
    library, _, layout = sample.partition("-")
    assert section["source"]["layout"] == layout
    assert section["mismatched"] == {} and section["attestation"]["type_mismatches"] == 0
    expected = {"StreamK": "Prediction"}.get(library, library)
    assert section["source"]["library_type"] == expected
    fields = section_fields(document, section)
    assert set(section["columns"]) <= set(fields)
    for extra in section["fields"]:
        # A key the file stores and the generator's sources never name is carried, not derived.
        assert extra["namespace"] == "carried" and extra["lane"] == "carried"
        origins = set(decode_column(section["columns"][extra["id"]]["o"], section["slots"]))
        assert origins <= {-1, ORIGINS.index("stored"), ORIGINS.index("file-default")}
    assert len(section["ids"]) == section["slots"] > 0


def stored_entries(path):
    """The entries and file defaults the generator's reader delivers, parsed again here."""
    data = LibraryIO.read(str(path), customizedLoader=True)
    if isinstance(data, list):
        defaults = data[12] if len(data) > 12 and isinstance(data[12], dict) else {}
        return data[5], defaults
    defaults = data.get("DefaultSolution")
    return data["Solutions"], defaults if isinstance(defaults, dict) else {}


def stored_entry_checks(path, document):
    entries, defaults = stored_entries(path)
    index = FieldIndex(document["catalog"])
    section = document["witnesses"][0]
    local = section_fields(document, section)

    def field(key, container=None):
        name = index.of(key, container)
        return name if name in local else "carried/" + name.partition("/")[2]

    for slot, entry in enumerate(entries):
        lit = cells(document, slot)
        stored = {name for name, cell in lit.items() if cell["origin"] == "stored"}
        expected = set()
        for key, value in entry.items():
            if key in CONTAINERS:
                continue
            name = field(key)
            expected.add(name)
            assert lit[name]["origin"] == "stored", (slot, key)
            assert value_key(lit[name]["requested"]) == value_key(typed(value)), (slot, key)
        support_params = entry.get("InternalSupportParams")
        for key, value in (support_params if isinstance(support_params, dict) else {}).items():
            name = field(key, "InternalSupportParams")
            expected.add(name)
            assert value_key(lit[name]["requested"]) == value_key(typed(value))
        solution_level = {
            name for name in stored if not name.startswith(("problem/", "derived/ProblemType."))
        }
        solution_level -= {name for name in stored if name.startswith("carried/ProblemType.")}
        assert solution_level == expected, slot  # no field outside the entry claims to be stored
        for key, value in defaults.items():
            if key in entry or key in CONTAINERS:
                continue
            assert lit[field(key)]["origin"] == "file-default"
            assert value_key(lit[field(key)]["requested"]) == value_key(typed(value))
        for key, value in defaultSolution.items():
            if key in entry or key in defaults:
                continue
            assert lit[field(key)]["origin"] == "generator-default", key
            assert value_key(lit[field(key)]["requested"]) == value_key(typed(value))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_stored_values_reproduce_the_stored_entry_with_presence(spaces, arch):
    stored_entry_checks(FIXTURES / f"{arch}.yaml", spaces[arch])


def test_stored_values_of_a_shipped_list_layout_file():
    path = shipped(SHIPPED_SAMPLES["GridBased-list"])
    stored_entry_checks(path, activate(path))


def test_a_request_is_what_the_generators_reader_delivers():
    """The generator's reader drops YAML quoting, so a stored '4' reaches it as the number 4."""
    path = shipped(SHIPPED_SAMPLES["GridBased-list"])
    as_text, _, _ = stored_solutions(path)
    assert as_text[0]["CodeObjectVersion"] == "4"
    cell = cells(activate(path), 0)["record/CodeObjectVersion"]
    assert cell["origin"] == "stored" and cell["requested"] == 4 and type(cell["requested"]) is int


def test_requested_and_effective_values_and_origins(spaces):
    document = spaces["gfx942"]
    lit = cells(document, 0)
    origins = {cell["origin"] for cell in lit.values()}
    assert origins == {*ORIGINS, CONTEXT_ORIGIN}
    automatic = lit["solution/InitCIterWmma"]
    assert automatic["requested"] == -1 and automatic["effective"] == 0 and automatic["differs"]
    assert automatic["origin"] == "generator-default"
    derived = lit["derived/MacroTile0"]
    assert derived["origin"] == "derived" and "requested" not in derived
    assert lit["solution/DepthU"]["requested"] == lit["solution/DepthU"]["effective"] == 64
    assert lit["solution/DepthU"]["differs"] is False
    # The file writes a data type as a number; the generator holds the same value by name.
    data_type = lit["problem/DataType"]
    assert data_type["origin"] == "stored" and data_type["requested"] != data_type["effective"]
    assert data_type["differs"] is False
    problem = {name for name in lit if name.startswith("problem/")}
    assert problem == {f"problem/{name}" for name in _defaultProblemType}
    assert {name for name in lit if name.startswith("support/")} == {
        f"support/{name}" for name in defaultInternalSupportParams
    }
    assert lit["record/SolutionIndex"]["origin"] == "stored"


def test_section_names_profile_scope_and_context(spaces):
    contexts = set()
    for arch, document in spaces.items():
        section = document["witnesses"][0]
        assert (section["profile"], section["scope"]) == (PROFILE, SCOPE) == ("logic-load", "full")
        assert section["attestation"] == {
            "derives": {"profile": "logic-load", "scope": "full"},
            "type_mismatches": 0,
        }
        context = section["context"]
        assert context["arch"] == arch and context["profile"] == "logic-load"
        assert context["generator"] == generator_fingerprint()
        assert len(context["capabilities"]) == 64 and context["target"]
        target = [f for f in document["catalog"]["fields"] if f["namespace"] == "target"]
        probed = {field["name"] for field in target if "unprobed" not in field["facets"]}
        assert set(context["target"]) == probed
        assert section["mismatched"] == {} and section["refused"] == {}
        contexts.add(context["id"])
        source = section["source"]
        assert source["logic_file"] == f"{arch}.yaml" and "/" not in source["logic_file"]
        assert source["aliases"] == ["logic-row-v1", "logic-solution-v1"]
        assert source["companions"] == [] and len(source["sha256"]) == 64
        assert document["queries"] == document["evidence"] == []
        assert slot_states(section) == ["accepted"] * section["slots"]
    assert len(contexts) == 3


def test_witnesses_of_two_architectures_never_intersect(spaces):
    rows = [row for document in spaces.values() for row in witness_rows(document["witnesses"][0])]
    pins = [("solution/KernelLanguage", "effective", "Assembly")]
    seen = []
    for document in spaces.values():
        section = document["witnesses"][0]
        found = support(rows, pins, profile="logic-load", context=section["context"]["id"])
        assert len(found) == section["slots"]
        seen.append({row["id"] for row in found})
    assert not seen[0] & seen[1] and not seen[1] & seen[2] and not seen[0] & seen[2]
    assert support(rows, pins, profile="benchmark-config", context=section["context"]["id"]) == []


def test_equal_payloads_are_one_witness_and_every_occurrence_is_kept(logic_data):
    twin = deepcopy(logic_data["Solutions"][0])
    twin["SolutionIndex"] = len(logic_data["Solutions"])
    logic_data["Solutions"].append(twin)
    section = activate(FIXTURES / "gfx942.yaml")["witnesses"][0]
    assert section["slots"] == 3
    assert section["ids"][0] == section["ids"][2] != section["ids"][1]
    indexes = decode_column(section["columns"]["record/SolutionIndex"]["e"], 3)
    assert len(set(indexes)) == 3  # three occurrences, two witnesses


def test_strokes_of_a_duplicated_witness_follow_the_selected_occurrence(logic_data):
    """Slots 0 and 2 are one witness. Selecting slot 2 draws slot 2's own bookkeeping."""
    twin = deepcopy(logic_data["Solutions"][0])
    twin["SolutionIndex"] = len(logic_data["Solutions"])
    logic_data["Solutions"].append(twin)
    document = activate(FIXTURES / "gfx942.yaml")
    validate(document)
    section = document["witnesses"][0]
    rows = witness_rows(section)
    order = list(section["columns"])
    witness = section["ids"][2]
    assert witness == section["ids"][0]
    name = "record/SolutionIndex"

    def index_values(drawn):
        ends = [end for stroke in drawn for end in (stroke["from"], stroke["to"])]
        return {end["value"] for end in ends if end["field"] == name}

    bound = len([field for field in order if field in rows[0]["effective"]])
    for slot in (0, 2):
        drawn = strokes(rows, [(witness, slot)], order)
        assert len(drawn) == bound - 1 > 400
        assert {stroke["slot"] for stroke in drawn} == {slot}
        assert index_values(drawn) == {rows[slot]["effective"][name]}
    assert rows[0]["effective"][name] != rows[2]["effective"][name]
    # The identifier alone names both occurrences; each keeps its own polyline.
    both = strokes(rows, [witness], order)
    assert {stroke["slot"] for stroke in both} == {0, 2}
    assert len(both) == 2 * (bound - 1)
    for stroke in both:
        row = rows[stroke["slot"]]
        for end in (stroke["from"], stroke["to"]):
            assert row["effective"][end["field"]] == end["value"]
    assert strokes(rows, [(witness, 1)], order) == []  # slot 1 is another witness


def test_a_witness_identity_follows_its_request_and_state(logic_data, spaces):
    logic_data["Solutions"][0]["PrefetchLocalRead"] = 1
    changed = activate(FIXTURES / "gfx942.yaml")["witnesses"][0]
    original = spaces["gfx942"]["witnesses"][0]
    assert changed["ids"][0] != original["ids"][0] and changed["ids"][1] == original["ids"][1]
    assert changed["context"]["id"] == original["context"]["id"]


def test_strokes_of_a_loaded_kernel_stay_on_one_witness(spaces):
    document = spaces["gfx942"]
    section = document["witnesses"][0]
    rows = witness_rows(section)
    order = list(section["columns"])
    first, second = section["ids"]
    drawn = strokes(rows, [first], order)
    assert len(drawn) == len([name for name in order if name in rows[0]["effective"]]) - 1
    assert len(drawn) > 400
    assert {stroke["witness"] for stroke in drawn} == {first}
    assert all(stroke["from"]["witness"] == stroke["to"]["witness"] == first for stroke in drawn)
    both = strokes(rows, [first, second], order)
    assert {stroke["witness"] for stroke in both} == {first, second}
    assert all(stroke["from"]["witness"] == stroke["to"]["witness"] for stroke in both)


def test_rows_select_a_kernel_without_changing_it(spaces):
    document = spaces["gfx942"]
    plain = light(document, 0)
    with_row = light(document, 0, row=0)
    assert with_row["fields"] == plain["fields"] and with_row["witness"] == plain["witness"]
    assert with_row["row"] == {
        "ordinal": 0,
        "state": "accepted",
        "sizes": [4096, 1024, 1, 16384],
        "launch": {"launch/M": 4096, "launch/N": 1024, "launch/Batch": 1, "launch/K": 16384},
    }
    assert plain["witness"]["movable"] is True and plain["witness"]["moves"] == []
    with pytest.raises(ValueError, match="selects slot 1"):
        light(document, 0, row=1)
    with pytest.raises(ValueError, match="no slot 9"):
        light(document, 9)


@pytest.mark.slow
@pytest.mark.timing
def test_grid_activates_within_budget(grid):
    """Every slot of the largest shipped file is a witness, in under a minute and 1.5 GB."""
    document = grid["document"]
    section = document["witnesses"][0]
    assert section["slots"] == 8192 and section["rows"]["count"] == 374016
    assert slot_states(section) == ["accepted"] * 8192 and section["unclassified"] == []
    assert grid["seconds"] < 60, f"cold activation took {grid['seconds']:.1f} s"
    assert grid["peak_mb"] < 1500, f"peak memory was {grid['peak_mb']:.0f} MB"
    validate(document)


@pytest.mark.slow
@pytest.mark.resource
def test_grid_slots_without_a_row_light_like_any_other(grid):
    document = grid["document"]
    section = document["witnesses"][0]
    index = row_index(section)
    assert tuple(sorted(set(range(section["slots"])) - set(index["slot"]))) == ROWLESS
    with_rows = len(light(document, 0)["fields"])
    for slot in ROWLESS:
        record = light(document, slot)
        assert record["witness"]["rows"] == 0 and record["witness"]["state"] == "accepted"
        assert record["witness"]["movable"] and len(record["fields"]) > 400
        assert abs(len(record["fields"]) - with_rows) < 20
        assert all("effective" in cell or "requested" in cell for cell in record["fields"])


@pytest.mark.slow
@pytest.mark.resource
def test_grid_stores_each_pair_and_never_the_triple(grid):
    """Slots 10, 56 and 0 cover every pair of (8, 16, 64). No slot holds all three."""
    section = grid["document"]["witnesses"][0]
    rows = witness_rows(section)
    names = ("derived/ThreadTile0", "derived/SubGroup0", "derived/MacroTile0")
    triple = dict(zip(names, (8, 16, 64)))
    context = section["context"]["id"]

    def held(*fields):
        pins = [(name, "effective", triple[name]) for name in fields]
        return {row["slot"] for row in support(rows, pins, profile="logic-load", context=context)}

    assert 10 in held(names[0], names[1])
    assert 56 in held(names[0], names[2])
    assert 0 in held(names[1], names[2])
    assert held(*names) == set()


def test_bypassed_slots_light_as_unchecked_with_no_moves():
    document = activate(shipped(BYPASS))
    section = document["witnesses"][0]
    states = slot_states(section)
    assert states[BYPASS_SLOT] == "indeterminate" and states[0] == "accepted"
    assert "NoReject" in section["unchecked"][str(BYPASS_SLOT)]
    record = light(document, BYPASS_SLOT)
    witness = record["witness"]
    assert witness["state"] == "indeterminate" and witness["unchecked"]
    assert witness["movable"] is False and witness["moves"] == []
    lit = {cell["field"]: cell for cell in record["fields"]}
    assert lit["solution/NoReject"]["effective"] is True and len(lit) > 300
    # An unchecked declaration supports nothing, whatever it declares.
    rows = witness_rows(section)
    pins = [("solution/NoReject", "effective", True)]
    assert support(rows, pins, profile="logic-load", context=section["context"]["id"]) == []
    assert light(document, 0)["witness"]["movable"] is True


def test_a_range_file_activates_and_its_rows_are_indeterminate():
    path = shipped(RANGE)
    with pytest.raises(ValueError, match="IndexOrder"):
        load_logic(path)  # the planners refuse to read these rows as sizes
    document = activate(path)
    validate(document)
    section = document["witnesses"][0]
    assert section["source"]["library_type"] == "Range" and section["slots"] == 10
    rows = section["rows"]
    assert rows["state"] == "indeterminate" and rows["count"] == 51
    assert "IndexOrder" in rows["cause"] and rows["index_order"] != [2, 3, 0, 1]
    index = row_index(section)
    assert len(index["sizes"]) == 8 and len(index["slot"]) == 51
    slot = index["slot"][0]
    record = light(document, slot, row=0)
    assert record["row"]["state"] == "indeterminate" and "launch" not in record["row"]
    assert "IndexOrder" in record["row"]["cause"] and len(record["row"]["sizes"]) == 8
    # Every kernel of this file is handwritten, so each is a declaration, lit and unchecked.
    assert slot_states(section) == ["indeterminate"] * 10
    assert all("Handwritten" in cause for cause in section["unchecked"].values())
    assert record["witness"]["movable"] is False and record["witness"]["moves"] == []
    assert len(record["fields"]) > 200


def test_a_fresh_process_gives_the_same_document(spaces, tmp_path):
    """Generator state left by earlier loads does not reach a later activation."""
    for arch in ("gfx1201", "gfx942"):  # after the other fixtures were loaded here
        output = tmp_path / f"{arch}.json"
        result = space_cli(
            "witnesses", "--logic", FIXTURES / f"{arch}.yaml", "-o", output, seed="7"
        )
        assert result.returncode == 0, result.stderr.decode()
        again = activate(FIXTURES / f"{arch}.yaml")
        assert json.loads(output.read_bytes()) == json.loads(json.dumps(again))
        assert again == spaces[arch]
    several = activate_files([FIXTURES / "gfx950.yaml", FIXTURES / "gfx942.yaml"])
    assert several == [spaces["gfx950"], spaces["gfx942"]]


def test_light_command_prints_what_one_kernel_binds(spaces, tmp_path):
    result = space_cli("light", "--logic", FIXTURES / "gfx942.yaml", "--slot", "1", "--row", "1")
    assert result.returncode == 0, result.stderr.decode()
    record = json.loads(result.stdout)
    assert record == json.loads(json.dumps(light(spaces["gfx942"], 1, 1)))
    assert record["kind"] == "light" and record["witness"]["slot"] == 1
    refused = space_cli("light", "--logic", FIXTURES / "gfx942.yaml", "--slot", "5")
    assert refused.returncode == 2 and b"no slot 5" in refused.stderr


def test_activation_needs_no_planner_scorer_or_bench(monkeypatch):
    """With both planners and the oracle disabled, activation still lights a kernel."""
    from .. import planner, structure

    def forbidden(*args, **kwargs):
        raise AssertionError("selecting a kernel must not plan, score or measure")

    monkeypatch.setattr(planner, "plan_candidates", forbidden)
    monkeypatch.setattr(structure, "plan_structure", forbidden)
    monkeypatch.setattr(structure, "evaluate_edit", forbidden)
    monkeypatch.setattr(structure.Incumbent, "evaluate", forbidden)
    monkeypatch.setattr(structure.Incumbent, "__init__", forbidden)
    document = activate(FIXTURES / "gfx950.yaml")
    assert len(light(document, 0)["fields"]) > 400
    assert build_catalog("gfx950")["id"] == document["catalog"]["id"]


@pytest.mark.parametrize("edit", [{"BufferLoad": 1}, {"PrefetchGlobalRead": True}])
def test_a_slot_with_a_type_mismatch_is_never_a_witness(logic_data, edit):
    """Library creation is fatal on a type mismatch, so the slot is refused, not certified."""
    logic_data["Solutions"][0].update(edit)
    document = activate(FIXTURES / "gfx942.yaml")
    validate(document)
    section = document["witnesses"][0]
    (name,) = edit
    assert slot_states(section) == ["refused", "accepted"]
    assert section["attestation"]["type_mismatches"] == 1
    assert list(section["mismatched"]) == ["0"] and name in section["mismatched"]["0"][0]
    assert "type mismatch" in section["refused"]["0"] and name in section["refused"]["0"]
    record = light(document, 0)["witness"]
    assert record["state"] == "refused" and record["movable"] is False and record["refused"]
    rows = witness_rows(section)
    found = support(rows, [], profile="logic-load", context=section["context"]["id"])
    assert [row["slot"] for row in found] == [1]
    # The request is kept as written, so the mismatch stays visible.
    cell = cells(document, 0)[f"solution/{name}"]
    assert value_key(cell["requested"]) == value_key(typed(edit[name]))
    # A document that calls the mismatched slot accepted breaks the contract.
    forged = deepcopy(document)
    forged["witnesses"][0].update(states=0, refused={})
    with pytest.raises(SpaceError, match="type mismatch"):
        validate(forged)


def test_an_unchecked_slot_stays_unchecked_when_it_is_also_invalid(logic_data, monkeypatch):
    """Bypassed checks come first. An invalid flag nothing derived is not a refusal."""
    logic_data["Solutions"][0]["NoReject"] = True
    activation = sys.modules[activate.__module__]  # the package's ``activate`` is the function
    parse = activation._parse_logic

    def invalid(*args, **kwargs):
        logic, library_type, units = parse(*args, **kwargs)
        logic.solutions[0].getAttributes()["Valid"] = False
        logic.solutions[1].getAttributes()["Valid"] = False
        return logic, library_type, units

    monkeypatch.setattr(activation, "_parse_logic", invalid)
    document = activate(FIXTURES / "gfx942.yaml")
    validate(document)
    section = document["witnesses"][0]
    assert slot_states(section) == ["indeterminate", "refused"]
    assert "NoReject" in section["unchecked"]["0"] and list(section["refused"]) == ["1"]


def test_problem_type_origins_follow_the_file_not_the_entry(logic_data, spaces):
    """The loader replaces an entry's own ProblemType with the file's, so the file is the origin."""
    logic_data["Solutions"][0]["ProblemType"] = {}
    logic_data["Solutions"][1]["ProblemType"] = {"DataType": 0}
    document = activate(FIXTURES / "gfx942.yaml")
    validate(document)
    for slot in (0, 1):
        lit, original = cells(document, slot), cells(spaces["gfx942"], slot)
        for name in (f"problem/{key}" for key in _defaultProblemType):
            assert lit[name] == original[name], (slot, name)
        data_type = lit["problem/DataType"]
        assert data_type["origin"] == "stored" and data_type["differs"] is False
        assert data_type["requested"] == logic_data["ProblemType"]["DataType"] != 0


@pytest.mark.parametrize(
    "row, reason",
    [
        ([[8, 16], [True, 1.0]], r"ExactLogic\[0\].*invalid solution slot"),
        ([[8, 1.5], [0, 1.0]], r"Invalid ExactLogic\[0\] row"),
    ],
)
def test_raw_rows_still_require_integer_sizes_and_valid_slots(logic_data, logic_file, row, reason):
    logic_data["ExactLogic"] = [row]
    with pytest.raises(ValueError, match=reason):
        activate(logic_file)


def test_activation_refuses_unknown_input_formats(logic_file, tmp_path):
    path = tmp_path / "library.csv"
    path.write_bytes(logic_file.read_bytes())
    with pytest.raises(ValueError, match="YAML or JSON"):
        activate(path)


def test_rows_of_different_widths_keep_every_component(logic_data):
    wide = [3, 5, 7, 11, 13, 2**40]
    logic_data["ExactLogic"] = [[[4096, 1024, 1, 16384], [0, 1.0]], [wide, [1, 1.0]]]
    document = activate(FIXTURES / "gfx942.yaml")
    validate(document)
    section = document["witnesses"][0]
    index = row_index(section)
    assert index["width"] == [4, 6] and len(index["sizes"]) == 6
    assert row_key(index, 0) == [4096, 1024, 1, 16384] and row_key(index, 1) == wide
    first, second = light(document, 0, row=0)["row"], light(document, 1, row=1)["row"]
    assert first["sizes"] == [4096, 1024, 1, 16384] and first["launch"]["launch/K"] == 16384
    assert second["sizes"] == wide and second["launch"]["launch/K"] == 11
    # Rows of one width store the width as one number.
    logic_data["ExactLogic"] = [[[1, 2, 3, 4, 5], [0, 1.0]], [[6, 7, 8, 9, 10], [1, 1.0]]]
    uniform = activate(FIXTURES / "gfx942.yaml")["witnesses"][0]
    assert uniform["rows"]["width"] == 5
    assert row_key(row_index(uniform), 1) == [6, 7, 8, 9, 10]
    # A size no reader can hold exactly is refused, never rounded.
    logic_data["ExactLogic"] = [[[2**53, 1, 1, 1], [0, 1.0]]]
    with pytest.raises(ValueError, match="beyond"):
        activate(FIXTURES / "gfx942.yaml")


def test_source_identity_covers_the_companion_table(tmp_path):
    """A MeshBased library may keep its table beside the logic file, and that file is identity."""
    shipped_file = shipped(SHIPPED_SAMPLES["MeshBased-dict"])
    stored = yaml.load(shipped_file.read_bytes(), Loader=yaml.CSafeLoader)
    table, stored["ExactLogic"] = stored["ExactLogic"], []
    logic = tmp_path / shipped_file.name
    logic.write_text(yaml.dump(stored, Dumper=yaml.CSafeDumper), encoding="utf-8")
    companion = tmp_path / (logic.name + ".csv.xz")

    def write(rows):
        with lzma.open(companion, "wt", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["M", "N", "batch", "K", "solutionIdx", "speed"])
            writer.writerows([*key[:4], selection[0], selection[1]] for key, selection in rows)

    write(table)
    document = activate(logic)
    validate(document)
    first = document["witnesses"][0]
    assert first["rows"]["count"] == len(table) > 0
    (listed,) = first["source"]["companions"]
    assert listed["file"] == companion.name and listed["bytes"] == companion.stat().st_size
    other = next(row[1][0] for row in table if row[1][0] != table[0][1][0])
    write([[table[0][0], [other, table[0][1][1]]], *table[1:]])
    second = activate(logic)["witnesses"][0]
    assert second["rows"]["slot"] != first["rows"]["slot"]  # the row index changed
    assert second["source"]["logic_sha256"] == first["source"]["logic_sha256"]
    assert second["source"]["sha256"] != first["source"]["sha256"]
    assert second["source"]["companions"][0]["sha256"] != listed["sha256"]


def test_a_document_with_columns_removed_is_not_valid(spaces):
    """A witness is a complete assignment. The contract refuses a section that is not."""
    document = spaces["gfx942"]
    context = document["witnesses"][0]["context"]["id"]

    def broken(change, match):
        changed = deepcopy(document)
        change(changed["witnesses"][0])
        with pytest.raises(SpaceError, match=match):
            validate(changed)
        return changed

    stripped = broken(lambda section: section.update(columns={}), "has a default")
    # Without the completeness check, these empty rows would count as two witnesses.
    rows = witness_rows(stripped["witnesses"][0])
    assert all(name.startswith("target/") for row in rows for name in row["effective"])
    assert len(support(rows, [], profile="logic-load", context=context)) == 2
    broken(lambda section: section["columns"].pop("solution/DepthU"), "solution/DepthU")
    broken(lambda section: section["columns"].pop("derived/LdsNumBytes"), "identifiers")
    broken(lambda section: section["columns"]["derived/MacroTile0"].update(e=-1), "origin")
    broken(lambda section: section["columns"]["solution/DepthU"].update(e=-1, r=0), "accepted slot")
    broken(lambda section: section.pop("attestation"), "attestation")
    broken(lambda section: section["attestation"].update(type_mismatches=1), "type-mismatch")
    broken(
        lambda section: section["attestation"].update(derives={"profile": "x", "scope": "full"}),
        "attestation",
    )
    broken(lambda section: section.update(states=1), "refused")
    broken(lambda section: section["rows"].update(slot=""), "one slot per row")
    broken(lambda section: section["rows"].update(sizes=section["rows"]["sizes"][:2]), "wider")
    broken(lambda section: section["rows"].update(count=3), "row")
    validate(document)


def test_light_is_exported_by_the_package():
    from .. import space
    from ..space import light as exported
    from ..space import schema

    assert exported is schema.light is light
    for name in space.__all__:
        assert getattr(space, name) is not None


def test_the_command_refuses_to_overwrite_its_logic_file(tmp_path):
    logic = tmp_path / "gfx942.yaml"
    shutil.copyfile(FIXTURES / "gfx942.yaml", logic)
    before = logic.read_bytes()
    for command in (("witnesses",), ("light", "--slot", "0")):
        result = space_cli(command[0], "--logic", logic, *command[1:], "-o", logic)
        assert result.returncode == 2 and b"cannot overwrite --logic" in result.stderr
        assert logic.read_bytes() == before
