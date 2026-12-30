# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What a library's record keeps of TensileLite's build check. When the check rejects a file,
the record keeps the checker's own lines that name the solution and the validator. The first
tests run a child process that writes the checker's two streams; the last one runs the checker
itself."""

import re
import subprocess
import sys

import pytest
from kintsugi.advisor.zeroshot import oracle

from .advisor_cases import needs_generator
from .test_forms import small_library
from .test_zeroshot import needs_scorer

ARCH = "gfx950"
SUMMARY = "Total  162 solutions\nKeep   161 solutions\nReject 1 solutions\n"
CLEARED = "\r" + " " * 50 + "\r"  # the checker clears its own progress line before the summary
BAR = "\r  0%|          | 0/1 [00:00<?, ?it/s]\r100%|##########| 1/1 [00:01<00:00,  1.03s/it]\n"
# The work-group validator on the solution of index 128, as TensileLite prints it for a file
# that is checked by its own path.
REFUSED = "Error: Validation failed: WorkGroup.py:31 (file: ., index: 128)"
WRITES = (
    "import sys; sys.stdout.write({!r}); sys.stdout.flush(); sys.stderr.write({!r}); sys.exit({})"
)


RUN = subprocess.run


def check(monkeypatch, path, stdout, stderr=BAR, code=1):
    """``oracle.logic_check`` of ``path`` with a checker that writes these streams and exits
    with ``code``. The checker is a child process, read the way the real one is."""

    def stand_in(command, **options):
        assert str(path) in command and "--check-all" in command
        return RUN([sys.executable, "-c", WRITES.format(stdout, stderr, code)], **options)

    monkeypatch.setattr(subprocess, "run", stand_in)
    return oracle.logic_check(path, ARCH)


def test_a_rejected_check_keeps_the_line_that_names_the_solution(monkeypatch, tmp_path):
    found = check(monkeypatch, tmp_path / "x.yaml", REFUSED + "\n" + CLEARED + SUMMARY)
    assert (found["status"], found["exit"], found["keep"], found["reject"]) == (
        "rejected",
        1,
        161,
        1,
    )
    assert found["rejections"] == [REFUSED] and found["rejections_omitted"] == 0
    # The six last lines alone do not say it, because the counts and the bar fill them.
    assert len(found["tail"]) == 6 and not any("index" in line for line in found["tail"])


def test_an_accepted_check_has_no_rejection_line(monkeypatch, tmp_path):
    summary = "Total  162 solutions\nKeep   162 solutions\nReject 0 solutions\n"
    found = check(monkeypatch, tmp_path / "x.yaml", CLEARED + summary, code=0)
    assert (found["status"], found["keep"], found["reject"]) == ("accepted", 162, 0)
    assert found["rejections"] == [] and found["rejections_omitted"] == 0


def test_progress_output_on_the_line_of_a_rejection_is_left_out(monkeypatch, tmp_path):
    # A check that takes long draws its progress without ending the line; the validator's
    # line follows it.
    slow = "\rValidating library logic... 5s elapsed    " + REFUSED + "\n"
    found = check(monkeypatch, tmp_path / "x.yaml", slow + CLEARED + SUMMARY)
    assert found["rejections"] == [REFUSED]
    quick = check(monkeypatch, tmp_path / "x.yaml", REFUSED + "\n" + CLEARED + SUMMARY)
    assert quick["rejections"] == found["rejections"]


def test_a_rejection_of_the_file_names_it_as_the_command_does(monkeypatch, tmp_path):
    # The chip-ID validator rejects the file, on the standard error, with the path it was
    # given, which is a staged copy in a directory with a random name.
    path = tmp_path / ".staging-k3_9zq0a" / "x.yaml"
    said = f"Error: Chip ID validation failed: no device listed (file: {path})\n"
    summary = SUMMARY.replace("Reject 1", "Reject 0") + "Chip-ID failures  1 files\n"
    found = check(monkeypatch, path, CLEARED + summary, stderr=said + BAR)
    assert (found["status"], found["chip_id_failures"]) == ("rejected", 1)
    assert found["rejections"] == [
        "Error: Chip ID validation failed: no device listed (file: FILE)"
    ]
    assert "FILE" in found["command"] and str(tmp_path) not in str(found["rejections"])


@pytest.mark.parametrize(
    "bar",
    [
        "\r  0%|          | 0/1 [00:00<?, ?it/s]",  # the default bar ends with a bracket
        "\r0/1",  # a bar format of the counts alone ends with a digit
        "\r0/1 ?it/s",  # one with the rate ends with a letter
        "\rfile0",  # and one that reads like the start of a name
    ],
)
def test_a_progress_bar_before_a_rejection_does_not_hide_it(monkeypatch, tmp_path, bar):
    # The bar is drawn on the standard error before the checks run and its line is not
    # ended, so the chip-ID validator's line follows it.
    path = tmp_path / "x.yaml"
    said = f"Error: ValidChipId failed (ValueError): no device (file: {path})\n"
    summary = SUMMARY.replace("Reject 1", "Reject 0") + "Chip-ID failures  1 files\n"
    found = check(monkeypatch, path, CLEARED + summary, stderr=bar + said)
    assert (found["status"], found["chip_id_failures"]) == ("rejected", 1)
    assert found["rejections"] == ["Error: ValidChipId failed (ValueError): no device (file: FILE)"]
    assert found["rejections_omitted"] == 0


def printed(index, uid, fill=2000):
    """A solution as the generator prints it with its reason, which is the whole mapping."""
    return (
        "Invalid MFMA configuration: "
        f"{{'SolutionIndex': {index}, 'SolutionUID': '{uid}', 'ProblemType': '{'x' * fill}'}}"
    )


RAISED = "Exception: !! Warning: Any rejection of a LibraryLogic is not expected"
TRACE = 'Traceback (most recent call last):\n  File "run.py", line 190, in _runChecks\n'


def test_the_generators_reason_is_kept_without_the_solutions_uid(monkeypatch, tmp_path):
    # A validator that prints the generator's reason raises for a library solution, and the
    # checker ends with a traceback and without counts. The reason comes with the solution,
    # whose SolutionUID holds the time and random bits of its build.
    kept = []
    for uid in ("0ucpzz8528Qx", "0ud1Aa77kLmN"):
        reason = f"reject: {printed(3, uid)}"
        found = check(monkeypatch, tmp_path / "x.yaml", f"\n{reason}\n", TRACE + RAISED)
        assert (found["status"], found["keep"], found["reject"]) == ("rejected", None, None)
        assert found["rejections"] == [reason.replace(f"'{uid}'", "UID")[:400]]
        assert found["rejections_omitted"] == 0 and found["tail"][-1] == RAISED
        kept.append(found["rejections"])
    assert kept[0] == kept[1] and len(kept[0][0]) == 400
    assert kept[0][0].startswith(
        "reject: Invalid MFMA configuration: {'SolutionIndex': 3, 'SolutionUID': UID, 'Pro"
    )


@pytest.mark.parametrize("elapsed", ["5s", "125s", "-1s"])  # the wall clock can be set back
def test_progress_drawn_inside_the_generators_reason_does_not_split_it(
    monkeypatch, tmp_path, elapsed
):
    # The generator writes "reject: " and its reason apart, and the checker's progress thread
    # can draw its line between the two.
    progress = f"\rValidating library logic... {elapsed} elapsed    "
    reason = printed(3, "0ucpzz8528Qx", fill=20)
    whole = check(monkeypatch, tmp_path / "x.yaml", f"\nreject: {reason}\n", TRACE + RAISED)
    split = check(
        monkeypatch, tmp_path / "x.yaml", f"\nreject: {progress}{reason}\n", TRACE + RAISED
    )
    assert (
        whole["rejections"]
        == split["rejections"]
        == [f"reject: {reason}".replace("'0ucpzz8528Qx'", "UID")]
    )
    # So with the line the checker clears its progress with, drawn inside a validator's line.
    cut = len("Error: Validation")
    cleared = check(
        monkeypatch,
        tmp_path / "x.yaml",
        REFUSED[:cut] + CLEARED + REFUSED[cut:] + "\n" + SUMMARY,
    )
    assert cleared["rejections"] == [REFUSED]


def test_a_traceback_is_no_rejection(monkeypatch, tmp_path):
    # A checker that could not run rejects nothing, with frames or without.
    for trace in (TRACE, "Traceback (most recent call last):\n"):
        died = check(monkeypatch, tmp_path / "x.yaml", "", trace + "RuntimeError: no checker\n")
        assert (died["status"], died["rejections"]) == ("rejected", [])
        assert died["rejections_omitted"] == 0 and died["tail"][-1] == "RuntimeError: no checker"
    # A validator fails while it writes its line. The traceback quotes the source line,
    # which spells the marker, and the validator printed nothing.
    quoted = (
        "Traceback (most recent call last):\n"
        '  File "valid_work_group.py", line 45, in _validateWorkGroup\n'
        "    f\"Error: Validation failed: {e} (file: {filepath}, index: {solution['SolutionIndex']})\"\n"
        "                                                           ~~~~~~~~^^^^^^^^^^^^^^^^^\n"
        "KeyError: 'SolutionIndex'\n"
    )
    failed = check(monkeypatch, tmp_path / "x.yaml", "", BAR + quoted)
    assert (failed["status"], failed["rejections"]) == ("rejected", [])
    assert failed["tail"][-1] == "KeyError: 'SolutionIndex'"
    # So with a source the interpreter could not read, which gives frames without a header.
    unread = (
        '  File "valid_work_group.py", line 45\n'
        '    print(f"Error: Validation failed: {e}"\n'
        "         ^\n"
        "SyntaxError: '(' was never closed\n"
    )
    assert check(monkeypatch, tmp_path / "x.yaml", "", BAR + unread)["rejections"] == []
    # A line the checker printed before it died is still one, also where the bar of the
    # standard error was not ended before the traceback.
    both = check(monkeypatch, tmp_path / "x.yaml", REFUSED + "\n", BAR + quoted)
    assert both["rejections"] == [REFUSED]
    glued = check(monkeypatch, tmp_path / "x.yaml", REFUSED + "\n", BAR.rstrip("\n") + quoted)
    assert glued["rejections"] == [REFUSED]


def test_of_many_rejections_the_first_are_kept_and_the_rest_counted(monkeypatch, tmp_path):
    lines = [REFUSED.replace("128", str(index)) for index in range(37)]
    summary = "Total  162 solutions\nKeep   125 solutions\nReject 37 solutions\n"
    found = check(monkeypatch, tmp_path / "x.yaml", "\n".join(lines) + "\n" + CLEARED + summary)
    assert found["reject"] == 37
    assert found["rejections"] == lines[:32]
    assert found["rejections_omitted"] == 5


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_the_checker_itself_names_the_solution_it_rejects(tmp_path):
    import yaml

    arch = "gfx1201"
    _, _, target, _ = small_library(arch, "f16->f16/f32", "NN", tmp_path)
    logic = yaml.safe_load(target.read_text())
    count = len(logic["Solutions"])
    accepted = oracle.logic_check(target, arch)
    assert (accepted["status"], accepted["keep"], accepted["reject"]) == ("accepted", count, 0)
    assert accepted["rejections"] == [] and accepted["rejections_omitted"] == 0
    # The last solution gets a work group that TensileLite's registry does not list, since
    # none splits the summation by three.
    wrong = logic["Solutions"][-1]
    held = wrong.get("WorkGroup") or logic["DefaultSolution"]["WorkGroup"]
    wrong["WorkGroup"] = [held[0], held[1], 3]
    target.write_text(yaml.safe_dump(logic, default_flow_style=None, sort_keys=False))
    found = oracle.logic_check(target, arch)
    assert (found["status"], found["exit"]) == ("rejected", 1)
    assert (found["keep"], found["reject"]) == (count - 1, 1)
    assert found["rejections_omitted"] == 0 and len(found["rejections"]) == 1
    # The validator, by the place of its failed check, and the solution, by its index.
    said = re.fullmatch(
        r"Error: Validation failed: (.+) \(file: \., index: (\d+)\)", found["rejections"][0]
    )
    assert said and said[1].startswith("WorkGroup.py:"), found["rejections"]
    assert int(said[2]) == wrong["SolutionIndex"] == count - 1
