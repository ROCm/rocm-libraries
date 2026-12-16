# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cross-artifact contract tests for the hipdnn-deep-review capture-coverage pointers: the
section a TESTQ packet points to, the TESTB dimension EXEC's handoff cites, the harness
flags EXEC names, and the TheRock rules AUTH cites. The lane rules themselves are checked
by trial runs, not by these tests.
"""

import importlib.util
import re
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / "skills" / "hipdnn-deep-review"
REPO_ROOT = Path(__file__).resolve().parents[5]


def section(path: Path, heading: str) -> str:
    """The text under `## <heading>`, up to the next `## ` heading."""
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)",
        path.read_text(encoding="utf-8"),
        re.M | re.S,
    )
    assert match, f"## {heading} section not found in {path.name}"
    return match.group(1)


def test_testq_packet_points_to_an_existing_capture_harness_section(tmp_path):
    # catches: the TESTQ section or the packet text renamed, so the packet points at a
    # section the lane file does not have
    script = SKILL / "scripts" / "partition.py"
    spec = importlib.util.spec_from_file_location(
        "hipdnn_deep_review_partition", script
    )
    assert spec and spec.loader, f"could not load {script}"
    part = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(part)

    path = "dnn-providers/integration-tests/src/harness/GraphCapture.hpp"
    (tmp_path / "numstat.txt").write_text(f"5\t1\t{path}\n")
    (tmp_path / "files.txt").write_text(f"{path}\n")
    part.main(["areas", "--round-dir", str(tmp_path)])
    (tmp_path / "owners.tsv").write_text(f"CORR1\t{path}\n")
    part.main(["packets", "--round-dir", str(tmp_path), "--lanes", "TESTQ"])

    packet = (tmp_path / "packets" / "TESTQ.md").read_text(encoding="utf-8")
    pointer = re.search(r"^Check them per (\S+) \*([^*]+)\*\.$", packet, re.M)
    assert pointer, f"TESTQ packet names no lane section:\n{packet}"
    lane_file, name = SKILL / pointer.group(1), pointer.group(2)
    assert (
        lane_file.is_file()
    ), f"TESTQ packet names a missing lane file {pointer.group(1)}"
    assert (
        f"## {name}" in lane_file.read_text(encoding="utf-8").splitlines()
    ), f"{pointer.group(1)} has no `## {name}` section"


def test_exec_capture_handoff_cites_an_existing_testb_dimension():
    # catches: the EXEC handoff and the TESTB dimension drifting apart, or the handoff
    # losing its target or its dimension
    handoffs = " ".join(
        section(SKILL / "lanes" / "execution-contract.md", "Handoffs").split()
    )
    bullet = re.search(r"- Missing capture tests: (.*?)(?= - |\Z)", handoffs)
    assert (
        bullet
    ), "execution-contract.md Handoffs has no `Missing capture tests:` bullet"
    cite = re.match(r"`([A-Z]+)` \*([^*]+)\* dimension", bullet.group(1))
    assert (
        cite
    ), f"Missing capture tests handoff names no dimension: {bullet.group(1)!r}"
    assert cite.group(1) == "TESTB", f"handoff targets `{cite.group(1)}`, not `TESTB`"
    dims = section(SKILL / "lanes" / "test-breadth.md", "Dimensions").splitlines()
    assert any(
        ln.startswith(f"- **{cite.group(2)}.**") for ln in dims
    ), f"test-breadth.md Dimensions has no `- **{cite.group(2)}.**` bullet"


MAIN_CPP = REPO_ROOT / "dnn-providers" / "integration-tests" / "src" / "main.cpp"


@pytest.mark.skipif(
    not (REPO_ROOT / "dnn-providers").is_dir(), reason="needs the rocm-libraries tree"
)
def test_exec_names_only_harness_flags_the_integration_tests_define():
    # catches: the EXEC lane naming a harness flag the integration tests no longer define,
    # including a misspelt suffix (`--graph-capture2`, `--graph-capture-First`), a
    # flag registered only inside a `//` or `/* ... */` comment or under an alias the
    # test did not expect, and main.cpp moved or deleted in a full tree
    lane = (SKILL / "lanes" / "execution-contract.md").read_text(encoding="utf-8")
    flags = set(re.findall(r"--graph-capture[A-Za-z0-9_-]*", lane))
    assert flags, "execution-contract.md names no --graph-capture flag"
    assert MAIN_CPP.is_file(), f"{MAIN_CPP} is missing; repoint MAIN_CPP"
    code = re.sub(r"/\*.*?\*/", "", MAIN_CPP.read_text(encoding="utf-8"), flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    registered = {
        name
        for args in re.findall(r"\badd_argument\(([^)]*)\)", code)
        for name in re.findall(r'"(--[^"]+)"', args)
    }
    assert registered, "found no add_argument flag in main.cpp; the parse is broken"
    missing = sorted(flags - registered)
    assert not missing, f"integration-tests main.cpp defines no {missing}"


def test_author_testing_therock_pointers_name_existing_run_in_headings():
    # catches: a `therock.md` run-in heading (for example **Families.**) renamed or moved to
    # another section, so an AUTH pointer cites a rule the ROCK lane no longer states,
    # and a `therock.md` link the pointer pattern no longer reads, so it goes unchecked
    lanes = SKILL / "lanes"
    auth = " ".join((lanes / "author-testing.md").read_text(encoding="utf-8").split())
    matches = re.findall(r"\]\(therock\.md\)(?: section (\d+))? \*\*([^*]+)\*\*", auth)
    links = auth.count("](therock.md)")
    assert links == len(matches), (
        f"{links - len(matches)} of {links} `](therock.md)` links in author-testing.md"
        " lack a `[section N] **Name**` pointer the test can check"
    )
    pointers = set(matches)
    assert pointers, "author-testing.md makes no `[...](therock.md) **Name**` pointer"
    therock = (lanes / "therock.md").read_text(encoding="utf-8")
    for number, name in sorted(pointers):
        scope = therock
        if number:
            match = re.search(
                rf"^## {number}\. [^\n]*\n(.*?)(?=^## |\Z)", therock, re.M | re.S
            )
            assert match, f"therock.md has no `## {number}.` section"
            scope = match.group(1)
        where = f"section {number} of therock.md" if number else "therock.md"
        assert re.search(
            rf"^\*\*{re.escape(name)}\.\*\*", scope, re.M
        ), f"{where} has no `**{name}.**` run-in heading"
