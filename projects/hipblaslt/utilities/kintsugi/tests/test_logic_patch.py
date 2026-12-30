# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A structural edit rewrites only the lines of its fields, in the file's own layout."""

import subprocess
import sys
from copy import deepcopy

import pytest

from .. import logic_patch
from ..logic_patch import CONTEXT, LogicText, canonical, new_uid, parse, uid_operation, unified_diff
from ..schema import SchemaError
from .cases import STRUCTURAL_LOGIC, logic_text

PATH = "library/Logic/gfx1201/Equality/example.yaml"


@pytest.fixture(params=["dict", "list"])
def logic(request):
    return LogicText(logic_text(layout=request.param))


def solutions(document):
    return document["Solutions"] if isinstance(document, dict) else document[5]


def applied(logic, operations):
    return logic.text(logic.apply(operations))


def test_index_finds_every_field_of_every_solution(logic):
    assert len(logic.blocks) == 2 and logic.newline
    assert logic.text(logic.lines) == logic.data
    for block, entry in zip(logic.blocks, logic.entries):
        assert [name for name, _, _ in block.fields] == list(entry)
        for name, first, count in block.fields:
            lines = logic.lines[first : first + count]
            assert lines[0][block.column :].startswith(name + ":")
            assert block.start <= first and first + count <= block.end
    first = logic.blocks[0]
    assert logic.lines[first.start][first.column :].split(":")[0] == list(logic.entries[0])[0]
    if logic.layout == "dict":
        assert logic.defaults["PrefetchLocalRead"] == 1 and first.column == 2
        assert logic.lines[first.start] == "- SolutionIndex: 0"
    else:
        assert not logic.defaults and first.column == 4
        assert logic.lines[first.start].startswith("- - ")
        assert logic.lines[logic.blocks[1].start].startswith("  - ")


def test_edit_rewrites_inserts_and_drops_like_the_writer(logic):
    changes = {
        "MIWaveTile": [1, 2],
        "MacroTile0": 32,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 2,
        "NewDerivedField": {"nested": [1, 2]},
        "_staggerStrideShift": 3,  # sorts after every stored field
    }
    assign, drop = logic.edit(0, changes, ["VectorWidthA", "NeverStored"])
    if logic.layout == "dict":
        # 1 is the file's default, so the writer does not store it in the solution.
        assert drop == ["PrefetchGlobalRead", "VectorWidthA"]
        assert "PrefetchGlobalRead" not in assign and assign["PrefetchLocalRead"] == 2
    else:
        assert drop == ["VectorWidthA"] and assign["PrefetchGlobalRead"] == 1
    assert logic.edit(0, {"MacroTile0": 64, "DepthU": 32}) == ({}, [])

    data, operations = logic.patched(0, changes, ["VectorWidthA", "NeverStored"])
    assert operations == sorted(operations) and data == applied(logic, operations)
    entry = solutions(parse(data))[0]
    assert entry["MIWaveTile"] == [1, 2] and entry["MacroTile0"] == 32
    assert entry["PrefetchLocalRead"] == 2 and entry["NewDerivedField"] == {"nested": [1, 2]}
    assert "VectorWidthA" not in entry
    assert ("PrefetchGlobalRead" in entry) == (logic.layout == "list")
    other = solutions(parse(data))[1]
    assert other == solutions(logic.document)[1]
    lead = [name for name in ("SolutionIndex", "SolutionUID") if logic.layout == "dict"]
    names = list(entry)
    assert names[: len(lead)] == lead
    tail = [name for name in names if name not in ("KernelNameMin", "SolutionNameMin", *lead)]
    assert tail == sorted(tail)
    assert tail[-1] == "_staggerStrideShift" and entry["_staggerStrideShift"] == 3
    # The same edit, rendered again from the patched text, changes nothing more.
    again = LogicText(data)
    assert again.operations(0, changes, ["VectorWidthA", "NeverStored"]) == []


def test_edit_compares_values_with_their_types(logic):
    """``True`` is not the default ``1`` and replaces a stored ``32`` that ``32.0`` would not."""
    assign, drop = logic.edit(0, {"PrefetchGlobalRead": True, "MacroTile0": 64.0})
    assert assign["PrefetchGlobalRead"] is True and drop == []
    assert type(assign["MacroTile0"]) is float
    data, _ = logic.patched(0, {"PrefetchGlobalRead": True})
    assert solutions(parse(data))[0]["PrefetchGlobalRead"] is True
    assert logic.edit(0, {"MIWaveTile": tuple(solutions(logic.document)[0]["MIWaveTile"])}) == (
        {},
        [],
    )


def test_patch_touches_only_the_lines_of_its_fields(logic):
    data, operations = logic.patched(0, {"MacroTile0": 32, "StaggerU": 16})
    block = logic.blocks[0]
    indent = " " * block.column
    tile, _ = block.find("MacroTile0")
    assert operations[0] == (tile, 1, [indent + "MacroTile0: 32"])
    assert logic.lines[tile] == indent + "MacroTile0: 64"
    line, count, added = operations[1]
    assert added == [indent + "StaggerU: 16"] and len(operations) == 2
    if logic.layout == "dict":
        # The field was inherited from DefaultSolution, so the edit adds a line, in sorted
        # position.
        assert count == 0 and logic.lines[line - 1] == indent + "PrefetchGlobalRead: 2"
        assert logic.lines[line] == indent + "VectorWidthA: 2"
    else:
        assert count == 1 and logic.lines[line] == indent + "StaggerU: 32"
    after = data.decode().splitlines()
    assert len(after) == len(logic.lines) + (1 if logic.layout == "dict" else 0)
    untouched = set(range(len(logic.lines))) - {tile, line}
    assert all(logic.lines[place] in after for place in untouched)


def test_first_field_keeps_the_sequence_marker():
    logic = LogicText(logic_text(layout="list"))
    first = list(logic.entries[1])[0]
    data, operations = logic.patched(1, {first: 128})
    line, count, added = operations[0]
    assert (line, count) == (logic.blocks[1].start, 1)
    assert added == [f"  - {first}: 128"]
    assert solutions(parse(data))[1][first] == 128
    with pytest.raises(SchemaError, match="opens the solution"):
        logic.operations(1, {}, [first])
    with pytest.raises(SchemaError, match="before the solution"):
        logic.operations(1, {"0First": 1})


def test_unified_diff_applies_with_git_and_patch(logic, tmp_path):
    changes = {"MIWaveTile": [1, 2], "MacroTile0": 32, "PrefetchLocalRead": 2, "DepthU": 16}
    data, operations = logic.patched(0, changes)
    diff = unified_diff(PATH, logic.lines, operations, newline=logic.newline)
    assert diff.startswith(f"--- a/{PATH}\n+++ b/{PATH}\n@@ -")
    assert diff == unified_diff(PATH, logic.lines, list(reversed(operations)))
    body = [line for line in diff.splitlines()[2:] if not line.startswith("@@")]
    assert sum(line.startswith("-") for line in body) == sum(op[1] for op in operations)
    assert sum(line.startswith("+") for line in body) == sum(len(op[2]) for op in operations)
    for header in (line for line in diff.splitlines() if line.startswith("@@")):
        old, new = header.split()[1:3]
        start, count = map(int, old[1:].split(","))
        assert start >= 1 and count >= 1 and new.startswith("+")
    assert unified_diff(PATH, logic.lines, []) == ""

    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    patch = tmp_path / "edit.patch"
    patch.write_text(diff)
    for tool in (["git", "apply", "edit.patch"], ["patch", "-p1", "-i", "edit.patch"]):
        target.write_bytes(logic.data)
        if tool[0] == "git":
            subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(tool, cwd=tmp_path, check=True, capture_output=True)
        assert target.read_bytes() == data, tool


def test_neighbouring_operations_share_a_hunk_and_far_ones_do_not():
    lines = [f"line {place}" for place in range(40)]
    near = [(5, 1, ["five"]), (5 + 2 * CONTEXT + 1, 1, ["near"])]
    far = [(5, 1, ["five"]), (5 + 2 * CONTEXT + 2, 0, ["far"])]
    assert unified_diff("f", lines, near).count("@@ -") == 1
    text = unified_diff("f", lines, far)
    assert text.count("@@ -") == 2
    assert "@@ -3,7 +3,7 @@" in text and "@@ -11,6 +11,7 @@" in text
    edge = unified_diff("f", lines, [(0, 1, []), (39, 1, ["end"])])
    assert "@@ -1,4 +1,3 @@" in edge and "@@ -37,4 +36,4 @@" in edge
    bare = unified_diff("f", lines, [(39, 1, ["end"])], newline=False)
    assert bare.endswith("+end\n\\ No newline at end of file\n")


def test_new_uid_replaces_only_the_uid_line(logic):
    uid = new_uid(logic)
    taken = {entry["SolutionUID"] for entry in logic.entries}
    assert uid.startswith("0u") and uid not in taken and uid != new_uid(logic)
    operation = uid_operation(logic, 1, uid)
    data, operations = logic.patched(1, {"DepthU": 128}, extra=[operation])
    entry = solutions(parse(data))[1]
    assert entry["SolutionUID"] == uid and entry["DepthU"] == 128
    assert solutions(parse(data))[0] == solutions(logic.document)[0]
    assert len(operations) == 2 and operation in operations
    with pytest.raises(SchemaError, match="unsupported extra"):
        logic.patched(1, {"DepthU": 128}, extra=[(operation[0], 2, ["a", "b"])])
    # A solution that stores no UID reserves none and has no UID line to replace.
    document = deepcopy(STRUCTURAL_LOGIC)
    del document["Solutions"][0]["SolutionUID"]
    bare = LogicText(logic_text(document, layout=logic.layout))
    assert new_uid(bare).startswith("0u")
    with pytest.raises(SchemaError, match="stores no SolutionUID"):
        uid_operation(bare, 0, uid)


def test_patch_of_no_solution_or_of_an_unwritable_field_is_refused(logic):
    with pytest.raises(SchemaError, match="no solution 7"):
        logic.patched(7, {"DepthU": 16})
    with pytest.raises(SchemaError, match="cannot patch field"):
        logic.patched(0, {"Bad Key": 1})


@pytest.mark.parametrize(
    "written, changes, error, message",
    [
        ("99", {"DepthU": 16}, SchemaError, "does not parse to the requested edit"),
        ("[", {"DepthU": 16}, ValueError, "invalid YAML"),
        # ``1`` where ``True`` was asked.
        ("1", {"PrefetchGlobalRead": True}, SchemaError, "does not parse to the requested edit"),
    ],
)
def test_patch_that_does_not_parse_to_the_edit_is_refused(
    logic, monkeypatch, written, changes, error, message
):
    """A renderer that writes another value, or text that is not YAML, never reaches a file."""
    lines = list(logic.lines)
    monkeypatch.setattr(
        logic_patch, "_rendered", lambda layout, key, frozen: (f"{key}: {written}",)
    )
    with pytest.raises(error, match=message):
        logic.patched(0, changes)
    assert logic.lines == lines


@pytest.mark.parametrize(
    "text, message",
    [
        (b"- not logic\n", "expected TensileLite library logic"),
        (b"Solutions: 3\n", "Solutions list of mappings"),
        (b"Solutions:\n- {SolutionIndex: 0, DepthU: 8}\n", "solution's first field"),
        (b"Solutions:\n- A: 1\n  'B C': 2\n", "does not list each solution"),
        (b"a: [unclosed\n", "invalid YAML"),
    ],
)
def test_layouts_the_writer_does_not_produce_are_not_patched(text, message):
    with pytest.raises(ValueError, match=message):
        LogicText(text)


def test_context_gives_a_viewer_the_lines_around_a_solution(logic):
    context = logic.context(1)
    block = logic.blocks[1]
    assert context["line"] == block.start + 1
    assert context["text"] == logic.lines[block.start : block.end]
    assert context["before"] == logic.lines[block.start - CONTEXT : block.start]
    assert context["after"] == logic.lines[block.end : block.end + CONTEXT]
    operations = logic.operations(1, {"DepthU": 128})
    assert operations  # the stored 64 changes, so the comparison below is not of two empty lists
    assert logic.relative(1, operations) == [
        [first - block.start, count, added] for first, count, added in operations
    ]
    assert STRUCTURAL_LOGIC["Solutions"][1]["DepthU"] == 64


def unterminated(*last):
    """The logic with the named sections moved to its end, and no final newline."""
    document = {key: value for key, value in STRUCTURAL_LOGIC.items() if key not in last}
    document.update((key, STRUCTURAL_LOGIC[key]) for key in last)
    return LogicText(logic_text(document).rstrip(b"\n"))


def test_file_without_a_final_newline_keeps_its_diffs_exact(tmp_path):
    # The last solution ends the file, so a patch of it would add or remove the last line.
    logic = unterminated("Solutions")
    assert not logic.newline and logic.blocks[1].end == len(logic.lines)
    assert logic.context(0) is not None and logic.context(1) is None
    with pytest.raises(SchemaError, match="no final newline"):
        logic.operations(1, {"DepthU": 128})
    data, _ = logic.patched(0, {"DepthU": 64})
    assert not data.endswith(b"\n") and parse(data)["Solutions"][0]["DepthU"] == 64

    # Two lines follow the last solution. A hunk reaches the end without changing it, so
    # the marker follows its last context line, and a viewer is not given the lines.
    logic = unterminated("Solutions", "PerfMetric", "LibraryType")
    assert logic.context(1) is None
    data, operations = logic.patched(1, {"NoReject": False})
    diff = unified_diff(PATH, logic.lines, operations, newline=False)
    assert diff.endswith("\n LibraryType: Equality\n\\ No newline at end of file\n")
    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(logic.data)
    (tmp_path / "edit.patch").write_text(diff)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "apply", "edit.patch"], cwd=tmp_path, check=True)
    assert target.read_bytes() == data


def test_typed_comparison_reaches_map_keys_and_the_render_cache():
    """The map key ``1`` is not ``True`` or ``"1"``; each renders, and is compared, as itself."""
    assert not logic_patch._same({1: 64}, {True: 64})
    assert not logic_patch._same({1: 64}, {"1": 64})
    assert logic_patch._same({1: [2, 8]}, {1: (2, 8)})
    assert logic_patch._same({1: 2, "1": 3}, {"1": 3, 1: 2})  # mixed keys raise no TypeError
    # A value of any other YAML type keeps its type and its value. A date is not its text.
    day = parse(b"2026-01-02")
    assert canonical(day) != canonical("2026-01-02")
    assert canonical(day) != canonical(parse(b"2026-01-03"))
    assert logic_patch._Frozen({1: 64}) != logic_patch._Frozen({"1": 64})
    assert logic_patch._Frozen({1: 64}) != logic_patch._Frozen({True: 64})
    assert logic_patch._rendered("dict", "AssertSizeEqual", logic_patch._Frozen({1: 64})) != (
        logic_patch._rendered("dict", "AssertSizeEqual", logic_patch._Frozen({"1": 64}))
    )


def test_reading_a_logic_file_names_the_package_it_needs(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)  # as where PyYAML is not installed
    with pytest.raises(ValueError, match="Reading a logic file requires PyYAML"):
        parse(b"DepthU: 8\n")
