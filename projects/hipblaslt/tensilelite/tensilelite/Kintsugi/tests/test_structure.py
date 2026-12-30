# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Structural edits are judged by loading them as library creation loads a patched logic file."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from ...Common.ValidParameters import validParameters
from .. import (
    canonical_json,
    check_patched,
    evaluate_edit,
    load_logic,
    plan_structure,
    structural_parameter,
    structural_parameters,
    structure,
    trace_derivation,
    tunable_parameters,
)
from ..legality import _replay
from ..schema import digest
from ..structure import (
    GEOMETRY,
    ID_SCHEME,
    MI_FAMILY,
    NEIGHBORS,
    SCHEMA,
    Incumbent,
    Library,
    StructuralParameter,
    neighbors,
    stored_solutions,
    structural_table,
)

FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture(scope="module")
def plan(logic_file):
    return plan_structure(logic_file)


def parameter(plan, slot, name):
    solution = next(item for item in plan["solutions"] if item["solution_index"] == slot)
    return next(item for item in solution["parameters"] if item["name"] == name)


def candidate(plan, slot, name, value):
    return next(item for item in parameter(plan, slot, name)["candidates"] if item["to"] == value)


def test_table_names_stored_parameters_that_no_launch_overrides():
    table = structural_table()
    assert table.parameters.keys().isdisjoint(tunable_parameters())
    assert {group for group, _ in table.groups} == {
        entry.group for entry in table.parameters.values()
    }
    assert [entry["key"] for entry in table.quantities][:2] == ["MacroTile0", "MacroTile1"]
    for name, entry in structural_parameters().items():
        assert isinstance(entry, StructuralParameter) and entry.neighbors in NEIGHBORS
        assert structural_parameter(name) is entry
        if name not in GEOMETRY:
            assert isinstance(validParameters[name], list), name
    with pytest.raises(ValueError, match="runtime-tunable, not structural"):
        structural_parameter("GlobalSplitU")
    with pytest.raises(ValueError, match="not a structural parameter; supported: MIWaveTile"):
        structural_parameter("LoopIters")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda table: table.update(schema="other"), "is not a"),
        (lambda table: table["groups"].append("other"), "Each group must be a JSON object"),
        (lambda table: table["parameters"][0].update(group="nowhere"), "unknown group"),
        (lambda table: table["parameters"][0].update(neighbors="all"), "unknown neighbors"),
        (lambda table: table["parameters"][0].update(name="GlobalSplitU"), "runtime-tunable"),
        (lambda table: table["parameters"].append(table["parameters"][0]), "duplicate name"),
        (lambda table: table["parameters"][1].update(label="MIWT"), "unique labels"),
        (lambda table: table["parameters"][0].pop("description"), "needs non-empty"),
        (lambda table: table.update(parameters=[]), "unique labels"),
        (lambda table: table["quantities"].append(table["quantities"][0]), "duplicate quantity"),
    ],
)
def test_table_rejects_what_it_cannot_plan(tmp_path, change, message):
    table = json.loads(Path(structural_table.__wrapped__.__defaults__[0]).read_text())
    change(table)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match=message):
        structural_table.__wrapped__(path)


def test_neighbors_come_from_the_registry_one_step_away():
    values = structural_parameters()
    assert neighbors(values["PrefetchGlobalRead"], 2) == [1, 3]
    assert neighbors(values["PrefetchLocalRead"], 0) == [1]
    assert neighbors(values["DepthU"], 64) == [32, 48, 96, 128]
    assert neighbors(values["DirectToLds"], 0) == [1, 2, 3]
    assert neighbors(values["SourceSwap"], True) == [False]
    assert neighbors(values["WorkGroupMappingXCC"], 1) == [-1, 2]
    assert neighbors(values["WorkGroupMappingXCCGroup"], -1) == []
    assert neighbors(values["MIWaveTile"], [4, 3]) == [
        [2, 3],
        [3, 3],
        [5, 3],
        [8, 3],
        [4, 2],
        [4, 4],
        [4, 6],
    ]
    assert neighbors(values["MIWaveGroup"], [4, 1]) == [[2, 1], [8, 1], [4, 2], [1, 4], [2, 2]]
    assert neighbors(values["MIWaveGroup"], [1, 1]) == [[2, 1], [1, 2]]


def test_plan_describes_each_exact_row_kernel(plan, logic_file):
    assert plan["schema"] == SCHEMA and plan["arch"] == "gfx942"
    assert plan == plan_structure(logic_file)
    assert canonical_json(plan) == canonical_json(json.loads(canonical_json(plan)))
    source = plan["source"]
    assert source["logic_format"] == "dict" and source["structure_id_scheme"] == ID_SCHEME
    assert source["legality_scope"] == "generator_only" and source["library_type"] == "Equality"
    assert [row["solution_index"] for row in plan["rows"]] == [0, 1]
    assert plan["rows"][0]["problem"] == dict(m=4096, n=1024, batch=1, k=16384)
    assert [item["name"] for item in plan["parameters"]] == list(structural_parameters())
    registry = {item["name"]: item["values"] for item in plan["parameters"]}
    assert registry["MIWaveTile"] is None and registry["DirectToLds"] == [0, 1, 2, 3]
    first, second = plan["solutions"]
    assert (first["solution_index"], first["rows"], first["reason"]) == (0, [0], None)
    assert first["solution_id"] == "0uR2vpfGHFS8"
    assert first["quantities"] == dict(
        MacroTile0=256, MacroTile1=128, DepthU=64, NumThreads=256, LdsNumBytes=49664, LoopIters=4
    )
    assert first["lds"] == dict(used=49664, limit=65536)
    assert second["quantities"]["MacroTile0"] == 192
    assert [item["name"] for item in first["parameters"]] == list(structural_parameters())
    assert parameter(plan, 0, "MIWaveTile")["stored"] == [4, 8]
    assert parameter(plan, 0, "SourceSwap")["stored"] is True
    for solution in plan["solutions"]:
        for entry in solution["parameters"]:
            assert entry["reason"] is None
            for item in entry["candidates"]:
                identity = dict(
                    logic_sha256=source["logic_sha256"],
                    solution_index=solution["solution_index"],
                    param=entry["name"],
                    to=item["to"],
                )
                assert item["id"] == digest({**identity, "from": entry["stored"]})
                assert item["legal"] == (not item["reject_reasons"])
                assert bool(item["changes"]) == item["legal"]


def test_generator_reasons_and_device_limits_come_with_each_refusal(plan):
    refused = candidate(plan, 0, "PrefetchGlobalRead", 3)
    assert not refused["legal"] and refused["kernel_changed"] is None
    assert refused["reject_reasons"] == ["Kernel Uses 148992 > 65536 bytes of LDS"]
    assert refused["lds"] == dict(used=148992, limit=65536)
    assert not refused["changes"] and not refused["quantities"]
    for value in (1, 2, 3):
        item = candidate(plan, 0, "DirectToLds", value)
        assert item["reject_reasons"][0] == "b128 DirectToLds not supported"
        assert item["lds"] is None
    coupled = candidate(plan, 0, "DirectToVgprA", True)["reject_reasons"][0]
    assert "VectorWidthA" in coupled and "GlobalReadVectorWidth" in coupled
    wider = candidate(plan, 0, "GlobalReadVectorWidthA", 16)
    assert wider["reject_reasons"] == ["GRVWA * DataTypeA.numBytes() > 24"]


def test_legal_edits_carry_the_state_the_generator_derives_again(plan):
    fewer = candidate(plan, 0, "PrefetchGlobalRead", 1)
    assert fewer["legal"] and fewer["kernel_changed"] is True and not fewer["closure"]
    assert fewer["changes"]["PrefetchGlobalRead"] == [2, 1]
    assert fewer["lds"]["used"] <= fewer["lds"]["limit"] == 65536

    waves = candidate(plan, 0, "MIWaveGroup", [2, 1])
    assert waves["legal"] and waves["quantities"] == dict(
        MacroTile0=128, NumThreads=128, LdsNumBytes=waves["lds"]["used"]
    )
    assert waves["changes"]["MIWaveGroup"] == [[4, 1], [2, 1]]
    assert waves["changes"]["WorkGroup"] == [[64, 4, 1], [32, 4, 1]]
    # Eight waves along M outgrow the LDS at the stored depth. The generator accepts the
    # group only once it may choose the depth again. The fixed answer is the refusal.
    wide = candidate(plan, 0, "MIWaveGroup", [8, 1])
    assert wide["legal"] and wide["closure"] == {"DepthU": [64, 32]}
    assert any("bytes of LDS" in reason for reason in wide["pinned_reject_reasons"])
    assert wide["lds"]["used"] <= 65536

    stagger = candidate(plan, 0, "StaggerU", 2)
    assert stagger["legal"] and stagger["kernel_changed"] is False
    assert stagger["changes"]["StaggerU"] == [0, 2] and not stagger["quantities"]
    for name in ("WorkGroupMappingXCC", "GlobalSplitUCoalesced"):
        legal = [item for item in parameter(plan, 0, name)["candidates"] if item["legal"]]
        assert legal and all(item["kernel_changed"] is False for item in legal)


def test_refused_edit_is_legal_once_companions_are_derived_again(plan, incumbents, logic_file):
    narrow = candidate(plan, 0, "MIWaveTile", [2, 8])
    assert narrow["legal"] and narrow["closure"]
    assert narrow["pinned_reject_reasons"] == [
        "MIWaveTile0(2) should be multiple of VectorWidthA(4)"
    ]
    assert narrow["closure"]["VectorWidthA"] == [4, 2]
    assert set(narrow["closure"]) <= set(narrow["changes"])
    assert narrow["changes"]["VectorWidthA"] == [4, 2]
    assert narrow["quantities"]["MacroTile0"] == 128

    solution = plan["solutions"][0]
    assert {"VectorWidthA", "StoreVectorWidth", "GlobalReadVectorWidthA"} <= set(
        solution["companions"]
    )
    # The matrix-instruction family is decided together and never released; the depth
    # is the generator's to choose again, as it would choose it for an automatic one.
    assert "DepthU" in solution["companions"]
    assert not set(solution["companions"]) & MI_FAMILY
    # The fixture stores no LDS padding. The generator already chooses it at every load.
    assert "LdsPadB" not in solution["companions"]
    assert parameter(plan, 0, "LdsPadB")["stored"] == 16
    geometry = sorted(MI_FAMILY)
    entries, defaults, _ = stored_solutions(logic_file)
    library = Library(logic_file, incumbents)
    incumbent = Incumbent(library, incumbents[0], 0, entries[0], defaults)
    assert incumbent.companions == solution["companions"]
    kept = incumbent._companions([*geometry, "VectorWidthA"])
    assert "VectorWidthA" not in kept and kept.items() <= solution["companions"].items()
    # A companion is a value the file stores, and the one the kernel uses.
    stored = {**defaults, **entries[0]}
    assert all(stored[key] == value for key, value in solution["companions"].items())
    assert all(incumbents[0][key] == value for key, value in solution["companions"].items())
    # Storing the values the generator chose loads as the kernel the plan reports.
    closed = {"MIWaveTile": [2, 8], **{key: pair[1] for key, pair in narrow["closure"].items()}}
    loaded = library.load({**library.entries[0], **closed})
    assert loaded["Valid"] and loaded["MacroTile0"] == 128


def test_values_the_generator_replaces_are_not_candidates(plan):
    assert [item["to"] for item in parameter(plan, 0, "1LDSBuffer")["candidates"]] == [0]
    assert not parameter(plan, 0, "WorkGroupMappingXCCGroup")["candidates"]
    automatic = candidate(plan, 0, "WorkGroupMappingXCC", -1)
    assert automatic["reject_reasons"] == ["Auto WGMXCC requires persistent execution."]


@pytest.mark.parametrize(
    "name, layout, limit", [("gfx1201", "list", 65536), ("gfx950", "dict", 163840)]
)
def test_layout_and_lds_limit_follow_the_logic_file(name, layout, limit):
    result = plan_structure(FIXTURES / f"{name}.yaml")
    assert result["arch"] == name and result["source"]["logic_format"] == layout
    solution = result["solutions"][0]
    assert solution["lds"]["limit"] == limit and solution["reason"] is None
    legal = [
        item for entry in solution["parameters"] for item in entry["candidates"] if item["legal"]
    ]
    assert legal and all(item["lds"]["limit"] == limit for item in legal)


@pytest.mark.parametrize(
    "content, reason",
    [
        ("[]", "expected TensileLite library logic"),
        ("Solutions: [0]", "Solutions list of mappings"),
    ],
)
def test_malformed_stored_solutions_identify_the_input(tmp_path, content, reason):
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=reason) as error:
        stored_solutions(path)
    assert str(path) in str(error.value)


def test_an_edit_cannot_pair_stored_and_loaded_slots_of_different_tables(logic_file, logic_data):
    logic_data["Solutions"].pop()
    logic_data["ExactLogic"].pop()
    with pytest.raises(ValueError, match="different number of solutions"):
        plan_structure(logic_file)
    with pytest.raises(ValueError, match="different number of solutions"):
        evaluate_edit(logic_file, 0, {"DepthU": 32})
    with pytest.raises(ValueError, match="stores no solution"):
        Library(logic_file, [])


def test_an_edit_updates_names_generated_by_library_creation(logic_file, logic_data):
    logic = load_logic(logic_file)
    logic.library.applyNaming(False)
    original = logic.library.solutions[0]
    entry = logic_data["Solutions"][0]
    entry.update(SolutionNameMin=original.name, KernelNameMin=original.kernelName)
    incumbent = Incumbent(
        Library(logic_file, logic.solutions),
        logic.solutions[0],
        0,
        entry,
        logic_data["DefaultSolution"],
    )
    verdict = incumbent.evaluate({"DepthU": 32})
    assert verdict["legal"]
    entry["DepthU"] = 32
    patched = load_logic(logic_file)
    patched.library.applyNaming(False)
    current = patched.library.solutions[0]
    assert verdict["changes"]["SolutionNameMin"] == [original.name, current.name]
    assert verdict["changes"]["KernelNameMin"] == [original.kernelName, current.kernelName]


def test_type_mismatch_blocks_the_incumbent_before_replay(logic_file, logic_data):
    logic_data["Solutions"][0]["BufferLoad"] = 1
    with pytest.raises(ValueError, match="refuses the incumbent's types: .*bool for BufferLoad"):
        evaluate_edit(logic_file, 0, {"DepthU": 32})


def test_unsupported_incumbent_keeps_its_reason(logic_data, logic_file):
    logic_data["Solutions"][1]["NoReject"] = True
    first, second = plan_structure(logic_file)["solutions"]
    assert first["reason"] is None and first["parameters"]
    assert "NoReject" in second["reason"] and not second["parameters"] and not second["quantities"]


def test_evaluate_edit_replays_chosen_values_together(logic_file, plan):
    verdict = evaluate_edit(logic_file, 0, {"PrefetchGlobalRead": 1})
    planned = candidate(plan, 0, "PrefetchGlobalRead", 1)
    assert verdict["schema"] == "kintsugi.structural-edit/1" and verdict["rows"] == [0]
    assert verdict["edits"] == {"PrefetchGlobalRead": [2, 1]}
    assert verdict["source"] == plan["source"] and verdict["solution_id"] == "0uR2vpfGHFS8"
    for key in ("legal", "reject_reasons", "closure", "kernel_changed", "lds", "changes"):
        assert verdict[key] == planned[key], key

    both = evaluate_edit(logic_file, 0, {"MIWaveGroup": [2, 1], "PrefetchLocalRead": 2})
    assert both["legal"] and both["edits"]["MIWaveGroup"] == [[4, 1], [2, 1]]
    assert both["changes"]["PrefetchLocalRead"] == [1, 2] and "WorkGroup" in both["changes"]

    refused = evaluate_edit(logic_file, 0, {"PrefetchGlobalRead": 3})
    assert not refused["legal"] and "bytes of LDS" in refused["reject_reasons"][0]
    assert not refused["changes"] and refused["lds"]["used"] > refused["lds"]["limit"]
    replaced = evaluate_edit(logic_file, 0, {"1LDSBuffer": -1})
    assert replaced["reject_reasons"] == ["TensileLite normalized 1LDSBuffer to 1"]


@pytest.mark.parametrize(
    "slot, edits, message",
    [
        (0, {}, "at least one"),
        (0, {"GlobalSplitU": 1}, "runtime-tunable, not structural: a launch overrides it"),
        (0, {"PrefetchGlobalRead": 99}, "not a registered"),
        (0, {"SourceSwap": 1}, "not a registered"),
        (0, {"MIWaveTile": [4]}, "two positive integers"),
        (0, {"MIWaveTile": [0, 8]}, "two positive integers"),
        (0, {"PrefetchGlobalRead": 2}, "already 2"),
        (5, {"PrefetchGlobalRead": 1}, "no solution 5"),
        (True, {"PrefetchGlobalRead": 1}, "no solution"),
    ],
)
def test_evaluate_edit_rejects_requests_it_cannot_replay(logic_file, slot, edits, message):
    with pytest.raises(ValueError, match=message):
        evaluate_edit(logic_file, slot, edits)


def test_patched_logic_is_derived_like_library_creation(logic_file):
    text = logic_file.read_text()
    marker = "- SolutionIndex: 0\n"

    def patched(line):
        assert text.count(marker) == 1
        return text.replace(marker, marker + line).encode()

    check_patched(patched("  PrefetchGlobalRead: 1\n"), 0, {"PrefetchGlobalRead": 1})
    check_patched(patched("  PrefetchLocalRead: 2\n"), 0, {"PrefetchLocalRead": 2, "DepthU": 64})
    with pytest.raises(ValueError, match="invalidates"):
        check_patched(patched("  PrefetchGlobalRead: 3\n"), 0, {"PrefetchGlobalRead": 3})
    with pytest.raises(ValueError, match="derives PrefetchGlobalRead = 1, not 2"):
        check_patched(patched("  PrefetchGlobalRead: 1\n"), 0, {"PrefetchGlobalRead": 2})
    with pytest.raises(ValueError):
        check_patched(b"not: logic\n", 0, {})


def stored_alone(logic_file, slot, fields, removed=()):
    """The logic file with these fields stored in one solution, as a patch would leave it."""
    document = yaml.safe_load(logic_file.read_text())
    entry = document["Solutions"][slot]
    entry.update(fields)
    for key in removed:
        del entry[key]
    return yaml.safe_dump(document, default_flow_style=None, sort_keys=False).encode()


def test_library_creation_derives_what_each_legal_verdict_promises(plan, logic_file):
    """One legal value of every parameter, stored with the fields it rewrites and loaded."""
    solution = plan["solutions"][0]
    checked = []
    for entry in solution["parameters"]:
        legal = next((item for item in entry["candidates"] if item["legal"]), None)
        if legal is None:
            continue
        after = {key: pair[1] for key, pair in legal["changes"].items()}
        expected = {entry["name"]: legal["to"], **legal["quantities"]}
        expected.update({key: pair[1] for key, pair in legal["closure"].items()})
        check_patched(stored_alone(logic_file, 0, after, legal["removed"]), 0, expected)
        checked.append(entry["name"])
    assert len(checked) >= 15 and {"MIWaveTile", "MIWaveGroup", "DepthU", "LdsPadA"} <= set(checked)


def test_library_creation_fails_on_each_refused_value(plan, logic_file):
    refused = [
        (entry["name"], item)
        for entry in plan["solutions"][0]["parameters"]
        if entry["name"] not in GEOMETRY
        for item in entry["candidates"][:2]
        if not item["legal"]
    ]
    assert len(refused) >= 8
    for name, item in refused:
        with pytest.raises(ValueError):
            check_patched(stored_alone(logic_file, 0, {name: item["to"]}), 0, {name: item["to"]})


def test_values_the_file_does_not_store_follow_the_edit(plan, logic_file, incumbents):
    """The file stores one read width; TensileLite derives the per-operand widths from it.

    Replaying the loaded solution would keep those at their old value and accept an
    edit that library creation refuses.
    """
    entries, defaults, _ = stored_solutions(logic_file)
    assert "LocalReadVectorWidthA" not in {**defaults, **entries[0]}
    assert incumbents[0]["LocalReadVectorWidthA"] == incumbents[0]["LocalReadVectorWidth"] == 8
    wider = candidate(plan, 0, "LocalReadVectorWidth", 16)
    assert wider["reject_reasons"] == [
        "LocalReadVectorWidth results in attempting to read LDS larger than b192, reject"
    ]
    kept, _ = _replay(incumbents[0], {"LocalReadVectorWidth": 16}, reads=False)
    assert kept["Valid"] and kept["LocalReadVectorWidthA"] == 8
    narrower = candidate(plan, 0, "LocalReadVectorWidth", 4)
    assert narrower["legal"] and narrower["changes"] == {"LocalReadVectorWidth": [8, 4]}


def test_reasons_survive_a_generator_that_stops_or_fails_after_refusing(plan):
    # A rejection that always prints stops library creation with an error.
    assert candidate(plan, 0, "LocalReadVectorWidth", 16)["reject_reasons"][0].startswith(
        "LocalReadVectorWidth results in"
    )
    # The derivation refuses, then fails on the state it left half-derived.
    schedule = candidate(plan, 0, "ScheduleIterAlg", 4)["reject_reasons"]
    assert len(schedule) == 1 and schedule[0].startswith("ScheduleIterAlg=4 is not supported")
    # The derivation refuses early, and the library cannot be built from the rest.
    automatic = candidate(plan, 0, "WorkGroupMappingXCC", -1)
    assert automatic["reject_reasons"] == ["Auto WGMXCC requires persistent execution."]
    for solution in plan["solutions"]:
        for entry in solution["parameters"]:
            for item in entry["candidates"]:
                assert all(item["reject_reasons"]), (entry["name"], item["to"])
                assert not [
                    reason for reason in item["reject_reasons"] if "TensileLite raised" in reason
                ]


def test_patch_is_loaded_with_the_derived_fields_it_stores(logic_file, logic_data, monkeypatch):
    """A tuned logic file stores derived state too; the fixture is given one such field."""
    entries, defaults, layout = stored_solutions(logic_file)
    entries[0]["MacroTile0"] = logic_data["Solutions"][0]["MacroTile0"] = 256
    monkeypatch.setattr(structure, "stored_solutions", lambda path: (entries, defaults, layout))
    loads = []
    load = Library.load
    monkeypatch.setattr(
        Library, "load", lambda self, entry: loads.append(entry) or load(self, entry)
    )

    verdict = evaluate_edit(logic_file, 0, {"MIWaveGroup": [2, 1]})
    assert verdict["legal"] and verdict["changes"]["MacroTile0"] == [256, 128]
    # First the request against the stale macro tile, then everything the patch stores.
    asked, stored = loads[-2:]
    assert (asked["MIWaveGroup"], asked["MacroTile0"]) == ([2, 1], 256)
    assert (stored["MIWaveGroup"], stored["MacroTile0"]) == ([2, 1], 128)

    same = Incumbent._same
    monkeypatch.setattr(
        Incumbent,
        "_same",
        lambda self, first, second, written=(): not written and same(self, first, second),
    )
    refused = evaluate_edit(logic_file, 0, {"MIWaveGroup": [2, 1]})
    assert not refused["legal"] and not refused["changes"]
    assert refused["reject_reasons"] == [
        "The fields this edit stores do not load as derived: "
        "TensileLite derives another kernel from them"
    ]
    # An edit that stores only its own value has been loaded exactly as stored.
    count = len(loads)
    assert evaluate_edit(logic_file, 0, {"StaggerU": 2})["legal"]
    assert [entry["StaggerU"] for entry in loads[count:]][-1] == 2


def test_solution_that_loads_differently_alone_is_not_analysed(logic_file, monkeypatch):
    load = Library.load

    def other(self, entry):
        solution = load(self, entry)
        solution._state["DepthU"] += 1
        return solution

    monkeypatch.setattr(Library, "load", other)
    for solution in plan_structure(logic_file)["solutions"]:
        assert solution["reason"] == (
            "The solution loads differently on its own than in its logic file"
        )
        assert not solution["parameters"]


def test_replays_without_read_tracking_keep_the_reasons(incumbents):
    state = deepcopy(incumbents[0].getAttributes())
    full, traced = _replay(incumbents[0], {"PrefetchGlobalRead": 3})
    fast, untraced = _replay(incumbents[0], {"PrefetchGlobalRead": 3}, reads=False)
    assert not full["Valid"] and not fast["Valid"]
    assert untraced.terminal_reject_reasons == traced.terminal_reject_reasons
    assert traced.reads and traced.legality
    assert not untraced.reads and not untraced.derivations and not untraced.legality
    assert fast.getAttributes() == full.getAttributes()
    assert incumbents[0].getAttributes() == state
    with trace_derivation(deepcopy(state), reads=False) as (tracked, trace):
        assert tracked["DepthU"] == 64 and "DepthU" in tracked and tracked.get("DepthU") == 64
        tracked["WorkGroupMapping"] = 1
    assert not trace.reads and type(tracked["ProblemType"].state) is dict
