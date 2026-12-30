#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for seed_fast_accum_logic.py."""

import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

import seed_fast_accum_logic as seed

HEAD = """MinimumRequiredVersion: 5.0.0
ArchitectureName: gfx1250
ProblemType:
  DataTypeA: 16
  DataTypeB: %d
DefaultSolution:
  MIWaveTile: [4, 4]
  WmmaHiPrec: 0
Solutions:
"""
SOLUTION = """- SolutionIndex: %d
  SolutionUID: 0uZr0vpIhoqo
  KernelNameMin: K%d
  CustomKernel:
    generated: true
    name: Cijk_%d
  MIWaveTile: [1, %d]
"""


def write(tmp_path, typeB=16, tiles=(4, 19, 8), libraryType="Prediction"):
    path = tmp_path / "f.yaml"
    path.write_text(HEAD % typeB + "".join(SOLUTION % (i, i, i, t) for i, t in enumerate(tiles))
                    + f"LibraryType: {libraryType}\n")
    return path


def test_seeds_both_variants_and_leaves_out_unsupported_kernels(tmp_path):
    written, dropped, _ = seed.seedFile(write(tmp_path))
    assert (len(written), dropped) == (2, 1)
    uids = {"0uZr0vpIhoqo"}
    for variant, tag in (("FlipNegate", "_WHPFN"), ("DoubleStep", "_WHPDS")):
        solutions = yaml.safe_load((tmp_path / f"f{tag}.yaml").read_text())["Solutions"]
        assert [s["SolutionIndex"] for s in solutions] == [0, 1]
        assert [s["KernelNameMin"] for s in solutions] == [f"K0{tag}", f"K2{tag}"]
        assert [s["CustomKernel"]["name"] for s in solutions] == [f"Cijk_0{tag}", f"Cijk_2{tag}"]
        assert {s["WmmaHiPrec"] for s in solutions} == {variant}
        uids |= {s["SolutionUID"] for s in solutions}
    assert len(uids) == 5  # the original one and a new one per kernel


def run(monkeypatch, tmp_path, *options):
    monkeypatch.setattr(seed, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(sys, "argv", ["seed", str(tmp_path), "--jobs", "1", *options])
    seed.main()


@pytest.mark.parametrize("tune", [
    lambda text: "tuned\n",                                             # a tuning run writes a new file
    lambda text: text.replace("MIWaveTile: [1, 4]", "MIWaveTile: [1, 8]"),  # an edit leaves the last line
], ids=["new file", "edited copy"])
def test_an_update_replaces_only_untouched_copies(tmp_path, monkeypatch, capsys, tune):
    path = write(tmp_path)
    tuned, copy = tmp_path / "f_WHPFN.yaml", tmp_path / "f_WHPDS.yaml"
    run(monkeypatch, tmp_path)
    tuned.write_text(tune(tuned.read_text()))
    before = tuned.read_text(), copy.read_text()
    run(monkeypatch, tmp_path, "--update")  # the Default file is as before
    assert (tuned.read_text(), copy.read_text()) == before

    path.write_text(path.read_text().replace("[1, 8]", "[1, 12]"))
    capsys.readouterr()
    run(monkeypatch, tmp_path)
    assert (tuned.read_text(), copy.read_text()) == before
    out = capsys.readouterr().out
    assert f"tuned or edited: {tuned}" in out and f"Default file changed (see --update): {copy}" in out

    run(monkeypatch, tmp_path, "--update")
    assert tuned.read_text() == before[0]
    assert "[1, 12]" in copy.read_text() and "[1, 8]" not in copy.read_text()
    assert seed.state(copy.read_text(), path.read_text()) == "current"
    run(monkeypatch, tmp_path, "--overwrite")
    assert "[1, 12]" in tuned.read_text()


def test_a_missing_final_newline_does_not_join_the_marker_to_a_value(tmp_path):
    path = write(tmp_path)
    path.write_text(path.read_text().rstrip("\n"))
    seed.seedFile(path)
    text = (tmp_path / "f_WHPFN.yaml").read_text()
    assert yaml.safe_load(text)["LibraryType"] == "Prediction"
    assert seed.state(text, path.read_text()) == "current"


def test_new_uids_and_line_ends_leave_a_copy_a_copy(tmp_path):
    path = write(tmp_path)
    copy = tmp_path / "f_WHPFN.yaml"
    seed.seedFile(path)
    text = re.sub(r"SolutionUID: \S+", "SolutionUID: 0uZr0vpIhoqo", copy.read_text())
    assert text != copy.read_text()
    assert seed.state(text, path.read_text()) == "current"
    assert seed.state(text.replace("\n", "\r\n"), path.read_text()) == "current"


def test_other_types_and_seeded_files_are_ignored(tmp_path):
    assert seed.seedFile(write(tmp_path, typeB=4)) is None
    assert seed.seedFile(tmp_path / "f_WHPFN.yaml") is None


def test_a_size_table_cannot_lose_a_kernel(tmp_path):
    with pytest.raises(ValueError, match="size table"):
        seed.seedFile(write(tmp_path, libraryType="Matching"))


def test_colliding_uids_are_replaced_in_the_new_files(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, tiles=(4,))
    before = path.read_text()
    monkeypatch.setattr(seed, "generate_solution_id", lambda: 7)
    run(monkeypatch, tmp_path)
    uids = [yaml.safe_load(f.read_text())["Solutions"][0]["SolutionUID"] for f in tmp_path.glob("*.yaml")]
    assert len(set(uids)) == 3
    assert path.read_text() == before
    assert "2 files written, 1 colliding" in capsys.readouterr().out


@pytest.mark.parametrize("options", [(), ("--update",)], ids=["plain", "update"])
def test_existing_files_keep_colliding_uids(tmp_path, monkeypatch, capsys, options):
    path = write(tmp_path, tiles=(4,))
    run(monkeypatch, tmp_path)
    tuned = tmp_path / "f_WHPFN.yaml"
    tuned.write_text(path.read_text().replace("K0", "K0_WHPFN"))  # has the UID of the Default file
    other = tmp_path / "g.yaml"  # of another type, with the same UID and CRLF line ends
    other.write_bytes(path.read_bytes().replace(b"DataTypeB: 16", b"DataTypeB: 4").replace(b"\n", b"\r\n"))
    before = {f: f.read_bytes() for f in tmp_path.iterdir()}
    capsys.readouterr()
    run(monkeypatch, tmp_path, *options)
    assert {f: f.read_bytes() for f in tmp_path.iterdir()} == before
    out = capsys.readouterr().out
    assert f"SolutionUID 0uZr0vpIhoqo is used 3 times: {path}, {tuned}, {other}" in out
    assert "0 files written, 0 colliding SolutionUIDs replaced" in out


def test_new_files_avoid_the_uids_of_existing_files(tmp_path, monkeypatch):
    path = write(tmp_path, tiles=(4,))
    before = path.read_bytes()
    monkeypatch.setattr(seed, "encode_solution_uid", lambda uid: "0uZr0vpIhoqo")  # the UID of the Default file
    run(monkeypatch, tmp_path)
    uids = {yaml.safe_load(f.read_text())["Solutions"][0]["SolutionUID"] for f in tmp_path.glob("*.yaml")}
    assert len(uids) == 3
    assert path.read_bytes() == before
