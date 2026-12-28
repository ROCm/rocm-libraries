#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for seed_fast_accum_logic.py."""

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
    written, dropped = seed.seedFile(write(tmp_path))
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


def test_tuned_files_are_kept_unless_told_otherwise(tmp_path):
    path = write(tmp_path)
    tuned = tmp_path / "f_WHPFN.yaml"
    tuned.write_text("tuned")
    assert seed.seedFile(path)[0] == [str(tmp_path / "f_WHPDS.yaml")]
    assert tuned.read_text() == "tuned"
    assert len(seed.seedFile(path, overwrite=True)[0]) == 2
    assert tuned.read_text() != "tuned"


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
    monkeypatch.setattr(seed, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(sys, "argv", ["seed", str(tmp_path), "--jobs", "1"])
    seed.main()
    uids = [yaml.safe_load(f.read_text())["Solutions"][0]["SolutionUID"] for f in tmp_path.glob("*.yaml")]
    assert len(set(uids)) == 3
    assert path.read_text() == before
    assert "2 files written, 1 colliding" in capsys.readouterr().out
