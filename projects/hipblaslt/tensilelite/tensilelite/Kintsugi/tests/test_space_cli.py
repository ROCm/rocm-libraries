# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What ``python -m tensilelite.Kintsugi space`` prints, writes and exits with.

The commands run in this process, on the small fixture, so their output can be compared with
the functions they call. ``hipblaslt-kintsugi space`` has its own parser over the same
functions; ``utilities/kintsugi/tests/test_seams.py`` compares the two.
"""

import json
import os

import pytest

from ..schema import canonical_json
from ..space import __main__ as cli
from ..space import parity, query
from ..space.activate import activate
from ..space.catalog import build_catalog
from ..space.schema import light


def run(capsysbinary, *arguments):
    """Run one command; return what it printed to stdout, which must be its whole output."""
    cli.main([str(argument) for argument in arguments])
    return capsysbinary.readouterr().out


def refused(capsysbinary, *arguments):
    """Run a command that the parser refuses; return its message."""
    with pytest.raises(SystemExit) as stopped:
        cli.main([str(argument) for argument in arguments])
    assert stopped.value.code == 2
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    return captured.err.decode()


def test_commands_print_the_canonical_document(logic_file, capsysbinary):
    document = activate(logic_file)
    assert (
        run(capsysbinary, "witnesses", "--logic", logic_file) == canonical_json(document).encode()
    )
    lit = run(capsysbinary, "light", "--logic", logic_file, "--slot", 1)
    assert lit == canonical_json(light(document, 1)).encode()
    catalog = run(capsysbinary, "catalog", "--arch", "gfx942")
    assert catalog == canonical_json(build_catalog("gfx942")).encode()


def test_output_is_published_whole_and_never_over_an_input(
    logic_file, tmp_path, capsysbinary, monkeypatch
):
    saved = tmp_path / "light.json"
    printed = run(capsysbinary, "light", "--logic", logic_file, "--slot", 0)
    assert run(capsysbinary, "light", "--logic", logic_file, "--slot", 0, "-o", saved) == b""
    assert saved.read_bytes() == printed
    assert [path.name for path in tmp_path.iterdir()] == ["light.json"]  # no temporary left

    # A copy stands in for the input, so a regression here cannot damage the fixture.
    logic = tmp_path / "logic.yaml"
    logic.write_bytes(logic_file.read_bytes())
    for flag in ("-o", "--output"):
        message = refused(capsysbinary, "witnesses", "--logic", logic, flag, logic)
        assert "cannot overwrite --logic input" in message
        assert logic.read_bytes() == logic_file.read_bytes()

    # A write that fails at the last step leaves the earlier output and no temporary.
    def fail(source, target):
        raise OSError("the disk is full")

    monkeypatch.setattr("os.replace", fail)
    message = refused(capsysbinary, "light", "--logic", logic, "--slot", 1, "-o", saved)
    assert "the disk is full" in message and saved.read_bytes() == printed
    assert sorted(path.name for path in tmp_path.iterdir()) == ["light.json", "logic.yaml"]


def test_output_is_never_the_input_by_another_name(logic_file, tmp_path, capsysbinary):
    """A symbolic or a hard link to the input names the input."""
    logic = tmp_path / "logic.yaml"
    logic.write_bytes(logic_file.read_bytes())
    (tmp_path / "symbolic.yaml").symlink_to(logic)
    os.link(logic, tmp_path / "hard.yaml")
    for output in ("symbolic.yaml", "hard.yaml"):
        message = refused(capsysbinary, "witnesses", "--logic", logic, "-o", tmp_path / output)
        assert "cannot overwrite --logic input" in message, output
        assert logic.read_bytes() == logic_file.read_bytes()


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["witnesses"], "give either --logic or --config"),
        (["light", "--logic", "LOGIC"], "light --logic needs --slot"),
        (
            ["light", "--logic", "LOGIC", "--slot", "0", "--arch", "gfx942"],
            "--arch reads a --config",
        ),
        (["light", "--config", "LOGIC", "--arch", "gfx942"], "needs exactly one --permutation"),
        (
            ["light", "--config", "LOGIC", "--arch", "gfx942", "--permutation", "0", "--row", "0"],
            "a config permutation has no exact rows",
        ),
        (["region", "--config", "LOGIC"], "--config needs --arch"),
        (
            ["witnesses", "--config", "LOGIC", "--arch", "gfx942", "--reads"],
            "attach to the kernels",
        ),
        (
            ["slice", "--logic", "LOGIC", "--slot", "0", "--fields", ","],
            "one or more comma-separated",
        ),
        (["slice", "--logic", "LOGIC", "--slot", "0", "--fields", "DepthU,DepthU"], "named twice"),
        (["parity", "--logic", "LOGIC", "--per-stratum", "0"], "expected a positive integer"),
        (["parity", "--logic", "LOGIC", "--budget", "inf"], "expected a positive, finite time"),
        (["parity", "--logic", "LOGIC", "--budget", "soon"], "expected a number of seconds"),
        (["why", "--logic", "LOGIC", "--slot", "0"], "why needs at least one --set"),
        (["moves", "--logic", "LOGIC", "--slot", "-1"], "no slot -1"),
        (["light", "--logic", "LOGIC", "--slot", "9"], "slot"),
        (["export", "--logic", "LOGIC"], "invalid choice"),
    ],
)
def test_an_invalid_invocation_exits_with_2(logic_file, capsysbinary, arguments, message):
    arguments = [str(logic_file) if argument == "LOGIC" else argument for argument in arguments]
    assert message in refused(capsysbinary, *arguments)


def test_empty_names_between_commas_are_dropped():
    assert cli._names("DepthU, ,GlobalSplitU,") == ["DepthU", "GlobalSplitU"]


def test_why_hides_disputed_answers_in_a_saved_parity_report(logic_file, tmp_path, capsysbinary):
    path = tmp_path / "parity.json"
    args = ("why", "--logic", logic_file, "--slot", 0, "--set", "DepthU=32")
    path.write_text('{"disagreements": 1}')
    assert "not a parity report" in refused(capsysbinary, *args, "--parity-report", path)

    disputed, prior = "Equality|dict|large", "Equality|dict|released"
    report = {"disagreements": [{"stratum": disputed}] * 2, "quarantine": [prior]}
    path.write_text(json.dumps(report))
    try:
        answer = json.loads(run(capsysbinary, *args, "--parity-report", path))
        assert answer["quarantine"] == [disputed, prior]
        assert answer["state"] == "indeterminate" and answer["move"] is None
        assert disputed in answer["cause"]
    finally:
        query.quarantine_clear()
    assert json.loads(run(capsysbinary, *args))["state"] == "accepted"


def test_saved_evidence_must_be_a_list_of_records(logic_file, tmp_path, capsysbinary):
    saved = tmp_path / "evidence.json"
    for content, message in (
        ("not JSON", "is not JSON"),
        ('{"evidence": 1}', "has no evidence list"),
        ("3", "neither a list of records nor a document"),
        ("[1]", "record 0 is not a mapping"),
    ):
        saved.write_text(content, encoding="utf-8")
        assert message in refused(
            capsysbinary, "witnesses", "--logic", logic_file, "--evidence", saved
        )
    saved.write_text('{"evidence": []}', encoding="utf-8")
    plain = run(capsysbinary, "witnesses", "--logic", logic_file)
    assert run(capsysbinary, "witnesses", "--logic", logic_file, "--evidence", saved) == plain


@pytest.mark.parametrize(
    "gate, code",
    [
        ({"disagreements": 0, "complete": True, "shortfalls": []}, 0),
        ({"disagreements": 2, "complete": True, "shortfalls": []}, 1),
        ({"disagreements": 2, "complete": False, "shortfalls": ["Equality"]}, 1),
        ({"disagreements": 0, "complete": False, "shortfalls": ["Equality"]}, 3),
    ],
)
def test_parity_exits_with_its_gate(logic_file, capsysbinary, monkeypatch, gate, code):
    report = {"gate": gate}
    monkeypatch.setattr(parity, "sweep", lambda *args, **options: report)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["parity", "--logic", str(logic_file)])
    assert stopped.value.code == code
    captured = capsysbinary.readouterr()
    assert json.loads(captured.out) == report
    assert (b"parity:" in captured.err) == bool(code)
