# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The oracle's answers from ``space moves``, ``space slice`` and ``space why``."""

import json

import pytest

from ..cli import main
from ..schema import SchemaError, decode, encode
from ..space import reader
from .space_cases import BYPASS, BYPASS_SLOT, FIXTURE, FIXTURES, kintsugi, requires_generator

QUERIES = FIXTURES / "phase3_queries_gfx942.json"
SLICE = ("slice", "--logic", FIXTURE, "--slot", 0)
WHY = ("why", "--logic", FIXTURE, "--slot", 0)


def cli(capsys, *args):
    code = main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture(scope="module")
def star(tmp_path_factory):
    """The default star of the fixture's first kernel, from a fresh CPU-only process."""
    requires_generator()
    output = tmp_path_factory.mktemp("moves") / "moves.json"
    result = kintsugi("space", "moves", "--logic", FIXTURE, "--slot", 0, "--output", output)
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode(), decode(output.read_bytes())


def test_moves_command_prints_the_star(star):
    summary, record = star
    reader.load_query(encode(record))
    assert record["kind"] == "moves" and record["scope"] == "isolated"
    assert record["profile"] == "logic-load" and record["base"]["isolated"] is True
    assert len(record["requests"]) == sum(record["counts"].values())
    fixed = sum(1 for move in record["moves"] if move["mode"] == "fixed")
    released = record["released"]
    assert released == len(record["moves"]) - fixed > 0
    lines = summary.splitlines()
    assert lines[0].startswith(f"slot 0: {len(record['requests'])} requests (")
    assert f"{fixed} moves with every other input held, {released} more" in lines[0]
    assert sum(1 for line in lines if line.startswith("  released: ")) == released
    assert (
        "  released: mi/MIWaveTile = [2, 8] with solution/StoreVectorWidth 4 -> 2, "
        "solution/VectorWidthA 4 -> 2\n"
    ) in summary


def test_every_refused_request_is_a_record_and_never_a_move(star):
    _, record = star
    for item in record["requests"]:
        if item["state"] != "accepted":
            move = item["move"]
            assert move is None or move["mode"] == "released"
        if item["state"] == "refused":
            assert item["reasons"] and item["result"] is None


def test_moves_of_one_field_with_every_registered_value(capsys):
    requires_generator()
    code, out, _ = cli(
        capsys,
        "space",
        "moves",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--field",
        "1LDSBuffer",
        "--complete",
        "--json",
    )
    assert code == 0
    record = reader.load_query(out.encode())
    assert record["field"] == "solution/1LDSBuffer" and record["policy"] == "complete"
    states = {
        json.dumps(item["request"]["solution/1LDSBuffer"]): item["state"]
        for item in record["requests"]
    }
    assert states == {"-1": "normalized", "0": "refused"}
    coverage = record["coverage"]["solution/1LDSBuffer"]
    assert coverage["domain"] == 3 and coverage["accepted"] == 1 and coverage["unprobed"] == 0


def test_slice_command(capsys):
    requires_generator()
    code, out, _ = cli(
        capsys,
        "space",
        "slice",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--fields",
        "DepthU,1LDSBuffer",
        "--values",
        "DepthU=32,64",
        "--json",
    )
    assert code == 0
    record = reader.load_query(out.encode())
    cells = {tuple(cell["values"]): cell["state"] for cell in record["cells"]}
    assert cells[(64, 0)] == "refused" and cells[(32, 0)] == "accepted"
    assert cells[(64, 1)] == "accepted" and cells[(64, -1)] == "normalized"
    assert record["closed"] is False  # DepthU covers 2 of its values
    code, out, _ = cli(
        capsys,
        "space",
        "slice",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--fields",
        "1LDSBuffer",
        "--set",
        "DepthU=32",
    )
    assert code == 0
    assert out == "slot 0: solution/1LDSBuffer (3): 3 cells, 2 accepted, 1 normalized; closed\n"
    code, out, _ = cli(
        capsys,
        "space",
        "slice",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--fields",
        "MIWaveTile",
        "--values",
        "MIWaveTile=[[2, 8], [4, 8]]",
    )
    assert code == 0 and "2 cells, 1 accepted, 1 refused; open" in out
    # The JSON of a slice holds the patch of each accepted cell.
    one = ("--fields", "DepthU,PrefetchGlobalRead", "--values", "DepthU=32")
    code, out, _ = cli(capsys, "space", *SLICE, *one, "--values", "PrefetchGlobalRead=1", "--json")
    (cell,) = reader.load_query(out.encode())["cells"]
    patch = {(op["op"], op["key"]) for op in cell["move"]["patch"]}
    assert code == 0 and cell["state"] == "accepted"
    assert {("set", "DepthU"), ("set", "PrefetchGlobalRead")} <= patch


@pytest.mark.parametrize(
    "arguments, message",
    [
        # A slice is bounded to registered or listed values, a few axes and stored parameters.
        ((*SLICE, "--fields", "MIWaveTile"), "open domain"),
        ((*SLICE, "--fields", "ThreadTile"), "cells"),
        ((*SLICE, "--fields", "A,B,C,D"), "one to 3 axes"),
        ((*SLICE, "--fields", "DepthU", "--values", "StaggerU=0"), "not --fields axes"),
        ((*SLICE, "--fields", "problem/DataType"), "not a stored solution parameter"),
        # An axis is named once, by either of its names, and so are its values.
        ((*SLICE, "--fields", "1LDSBuffer,1LDSBuffer"), "twice"),
        ((*SLICE, "--fields", "1LDSBuffer,solution/1LDSBuffer"), "twice"),
        (
            (*SLICE, "--fields", "1LDSBuffer", "--values", "1LDSBuffer=0,1")
            + ("--values", "1LDSBuffer=1"),
            "twice",
        ),
        # Why needs a request of stored inputs.
        (WHY, "--set"),
        ((*WHY, "--set", "Nope=1"), "not a stored solution parameter"),
        ((*WHY, "--set", "DepthU"), "NAME=VALUE"),
        # An unchecked kernel is a declaration, so the oracle has no moves of it.
        pytest.param(
            ("moves", "--logic", BYPASS, "--slot", BYPASS_SLOT),
            "declaration with no moves",
            marks=pytest.mark.skipif(
                not BYPASS.is_file(), reason=f"requires the shipped logic file {BYPASS.name}"
            ),
        ),
    ],
)
def test_requests_the_oracle_cannot_answer_are_usage_errors(capsys, arguments, message):
    requires_generator()
    code, _, err = cli(capsys, "space", *arguments)
    assert code == 2 and message in err


def test_why_command(capsys):
    requires_generator()
    code, out, _ = cli(
        capsys, "space", "why", "--logic", FIXTURE, "--slot", 0, "--set", "PrefetchGlobalRead=3"
    )
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "slot 0: solution/PrefetchGlobalRead = 3 is refused (isolated)"
    assert lines[1] == "  Kernel Uses 148992 > 65536 bytes of LDS"
    assert (
        lines[2].startswith("  rule: SolutionStructs/Solution.py:")
        and "depthUIteration" in lines[2]
    )
    assert lines[3] == "  0 stored witnesses of the file bind these values"
    code, out, _ = cli(
        capsys, "space", "why", "--logic", FIXTURE, "--slot", 0, "--set", "MIWaveTile=[2, 8]"
    )
    assert code == 0 and "is refused" in out
    assert "accepted with companions released: solution/StoreVectorWidth 4 -> 2" in out
    code, out, _ = cli(
        capsys,
        "space",
        "why",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--set",
        "NoReject=true",
        "--set",
        "PrefetchGlobalRead=3",
        "--json",
    )
    record = reader.load_query(out.encode())
    assert code == 0 and record["state"] == "indeterminate" and "NoReject" in record["cause"]
    code, out, _ = cli(
        capsys, "space", "why", "--logic", FIXTURE, "--slot", 0, "--set", "BufferLoad=1", "--json"
    )
    record = reader.load_query(out.encode())
    assert record["state"] == "refused" and record["type_mismatches"]
    # A value outside its field's domain is never asked. It is unprobed, and not an error.
    code, out, _ = cli(
        capsys, "space", "why", "--logic", FIXTURE, "--slot", 0, "--set", "PrefetchGlobalRead=999"
    )
    assert code == 0 and out.splitlines() == [
        "slot 0: solution/PrefetchGlobalRead = 999 is unprobed (isolated)",
        "  solution/PrefetchGlobalRead registers no such value for gfx942",
        "  0 stored witnesses of the file bind these values",
    ]


# What contradicts itself when a refused request is given a move, whichever move it is.
NOT_A_MOVE = (
    "a fixed move of a request not accepted|a released move without an accepted released answer"
)


def test_a_query_record_is_checked_without_the_generator(star):
    _, record = star
    broken = json.loads(json.dumps(record))
    refused = next(
        item for item in broken["requests"] if item["state"] == "refused" and not item["move"]
    )
    refused["move"] = broken["moves"][0]
    with pytest.raises(SchemaError, match=NOT_A_MOVE):
        reader.load_query(encode(broken))
    broken = dict(record, kind="outcome")
    with pytest.raises(SchemaError, match="unknown query kind"):
        reader.load_query(encode(broken))


def test_a_saved_query_record_is_checked_with_no_generator_at_all():
    """The oracle's saved star of one field is read back whole and refused once it is changed."""
    record = decode(QUERIES.read_bytes())[1]
    assert reader.load_query(encode(record)) == record
    broken = json.loads(json.dumps(record))
    refused = next(item for item in broken["requests"] if item["state"] == "refused")
    refused["move"] = broken["moves"][0]
    with pytest.raises(SchemaError, match="a fixed move of a request not accepted"):
        reader.load_query(encode(broken))
    with pytest.raises(SchemaError, match="a query's identifier is not what it asked"):
        reader.load_query(encode(dict(record, field="solution/DepthU")))
    with pytest.raises(SchemaError, match="duplicate JSON field 'kind'"):
        reader.load_query(b'{"kind": "moves", "kind": "why"}')


def test_contradictory_query_records_are_schema_errors(star):
    """The reader refuses what the generator never writes, such as a malformed move, graph
    vocabulary and a request whose types changed."""
    _, record = star
    move = next(item for item in record["requests"] if item["move"])
    broken = json.loads(json.dumps(record))
    for item in broken["requests"]:
        if item["move"] and item["move"]["id"] == move["move"]["id"]:
            del item["move"]["mode"]
    with pytest.raises(SchemaError, match="a move has its mode"):
        reader.load_query(encode(broken))
    with pytest.raises(SchemaError, match="not part of the space"):
        reader.load_query(encode(dict(record, edges=[])))
    broken = json.loads(json.dumps(record))
    flag = next(
        item
        for item in broken["requests"]
        if item["move"] and json.dumps(list(item["request"].values())[0]) == "true"
    )
    ((field, _),) = flag["request"].items()
    flag["request"] = {field: 1}
    with pytest.raises(SchemaError, match="the move answers another request"):
        reader.load_query(encode(broken))


def test_a_slice_with_a_repeated_cell_is_a_schema_error(capsys):
    requires_generator()
    code, out, _ = cli(
        capsys,
        "space",
        "slice",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--fields",
        "1LDSBuffer",
        "--json",
    )
    assert code == 0
    record = reader.load_query(out.encode())
    record["cells"][1] = dict(record["cells"][0])
    with pytest.raises(SchemaError, match="a combination asked twice"):
        reader.load_query(encode(record))


def test_why_labels_a_diagnostic_request(capsys):
    requires_generator()
    code, out, _ = cli(
        capsys,
        "space",
        "why",
        "--logic",
        FIXTURE,
        "--slot",
        0,
        "--set",
        "DebugDisableInstrMask=1",
        "--json",
    )
    assert code == 0 and reader.load_query(out.encode())["probe"] == "diagnostic"


def test_parity_command_exits_by_what_it_measured(capsys, tmp_path):
    requires_generator()
    code, _, err = cli(
        capsys, "space", "parity", "--logic", tmp_path / "missing.yaml", "--kernels", -1
    )
    assert code == 2
    output = tmp_path / "parity.json"
    code, out, _ = cli(
        capsys, "space", "parity", "--logic", tmp_path / "missing.yaml", "--output", output
    )
    report = decode(output.read_bytes())
    assert code == 3 and not report["gate"]["complete"] and "gate incomplete" in out
    code, out, _ = cli(
        capsys,
        "space",
        "parity",
        "--logic",
        FIXTURE,
        "--per-stratum",
        2,
        "--per-type",
        6,
        "--kernels",
        1,
        "--output",
        output,
    )
    report = decode(output.read_bytes())
    assert report["schema"] == "kintsugi.space-parity/1" and report["disagreements"] == []
    assert code == (0 if report["gate"]["complete"] else 3)
    assert out.splitlines()[0].startswith("Equality: ")


# Shortfalls as the sweep's gate writes them. One is of a stratum the corpus exhausted, the
# other of a library type whose sampling stopped early, which leaves the gate incomplete.
STRATUM = "Equality|dict|released"
EXHAUSTED = dict(stratum=STRATUM, checked=3, target=200, pool=3, reason="exhausted")
STOPPED = dict(
    type="Equality", checked=7, target=2000, pool=90, reason="sampling stopped before the target"
)


@pytest.mark.parametrize(
    "disagreements, shortfalls, code, lines",
    [
        (0, [], 0, ["gate passed: 0 disagreements, 0 shortfalls"]),
        # One disagreement fails a gate that is complete, and quarantines its stratum.
        (
            2,
            [EXHAUSTED],
            1,
            [
                "gate complete: 2 disagreements, 1 shortfall",
                f"  {STRATUM}: 3 of 200 (exhausted)",
                f"  quarantined: {STRATUM}",
            ],
        ),
        (
            0,
            [STOPPED],
            3,
            [
                "gate incomplete: 0 disagreements, 1 shortfall",
                "  Equality: 7 of 2000 (sampling stopped before the target)",
            ],
        ),
    ],
    ids=["passed", "disagreeing", "incomplete"],
)
def test_parity_summary_names_the_gate_its_shortfalls_and_quarantine(
    capsys, monkeypatch, disagreements, shortfalls, code, lines
):
    """The sweep is the generator's; the exit code and the lines a reader acts on are ours."""
    requires_generator()
    from tensilelite.Kintsugi.space import parity

    complete = STOPPED not in shortfalls
    gate = dict(passed=complete and not disagreements, complete=complete)
    gate.update(disagreements=disagreements, shortfalls=shortfalls)
    counts = dict(checked=7, refused=2, disagree=disagreements, indeterminate=1, kernels=1)
    quarantine = [STRATUM] if disagreements else []
    report = dict(types={"Equality": counts}, gate=gate, quarantine=quarantine)
    monkeypatch.setattr(parity, "sweep", lambda *args, **options: dict(report))
    returned, out, _ = cli(capsys, "space", "parity", "--logic", FIXTURE)
    counted = f"7 reloads checked (2 refusals), {disagreements} disagreeing, 1 indeterminate"
    assert returned == code
    assert out.splitlines() == [f"Equality: {counted}, 1 kernel starred", *lines]
