# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pathlib import Path

from geko.config_generator.buildability import codegen, verdict
from geko.config_generator.buildability.measurement import Measurement
from geko.config_generator.buildability.search import SettingSearch


# gfx942 BBS TT DepthU 128 built only through a neighbor repair had already measured; the fix for that lost 44
# gfx950 pairs that build only through a neighbor the walk measures itself.
@pytest.mark.parametrize("winning_widths", [(4, 2), (2, 4)], ids=["via-repaired-neighbor", "via-new-neighbor"])
def test_classify_follows_both_kinds_of_improving_neighbor(monkeypatch, winning_widths) -> None:
    mi = (4, 4, 4, 16, 1, 12, 1, 1, 1)
    group = "group_MatrixInstruction"
    space = SimpleNamespace(
        wavefront=64, mi_group=group, groups={},
        fork={"GlobalReadVectorWidthA": [1, 2, 4], "GlobalReadVectorWidthB": [2, 4], "1LDSBuffer": [0, 1],
              "DepthU": [128]},
    )
    cfg = {"ARCH": "gfx942", "GemmProblems": [SimpleNamespace(gemm_type=SimpleNamespace(data_type="B"))]}
    search = SettingSearch(space, cfg)
    seed = {group: {"MatrixInstruction": list(mi)}, "DepthU": 128, "1LDSBuffer": 0,
            "GlobalReadVectorWidthA": 2, "GlobalReadVectorWidthB": 2}
    refused = {**seed, "GlobalReadVectorWidthA": 1}  # repair measures {A: 4} before the walk
    witness = {**seed, "GlobalReadVectorWidthA": winning_widths[0], "GlobalReadVectorWidthB": winning_widths[1],
               "1LDSBuffer": 1}
    monkeypatch.setattr(search, "presets", lambda _mi, entry: [refused] if entry == seed[group] else [])
    monkeypatch.setattr(search, "core", lambda _mi, entry: [seed] if entry == seed[group] else [])
    monkeypatch.setattr(verdict, "MULTI_STARTS", 1)  # walk from the seed only
    lds = {(2, 2): 120, (4, 2): 110, (2, 4): 115}  # the repaired neighbor improves most

    def measure(setting):
        if setting == witness:
            return Measurement(err=0)
        widths = (setting["GlobalReadVectorWidthA"], setting["GlobalReadVectorWidthB"])
        if setting["1LDSBuffer"] == 0 and widths in lds:
            return Measurement(err=8, lds=lds[widths], lds_cap=100)
        return Measurement(err=-1, reason="invalid GlobalReadVectorWidthA")

    checker = SimpleNamespace(measure=measure, accepts=lambda setting: setting["GlobalReadVectorWidthA"] != 1)
    assert verdict.classify(checker, search, mi).witness == witness


def test_space_lifts_source_swap_and_depthu_from_mi_group() -> None:
    """gfx1250's SourceSwap/ClusterDim split moves SourceSwap into the MI group; _space keeps it in fork."""
    checker = object.__new__(codegen.CodegenChecker)
    checker.constant = {"SourceSwap": False, "WavefrontSize": 32}
    step = SimpleNamespace(
        forkParams={"HalfPLR": [0, 1]},
        paramGroups=[[
            {"MatrixInstruction": [32, 16, 128, 1, 1, 8, 4, 2, 2], "SourceSwap": False, "DepthU": 128},
            {"MatrixInstruction": [32, 16, 128, 1, 1, 8, 4, 2, 2], "SourceSwap": True, "DepthU": 256},
            {"MatrixInstruction": [32, 16, 128, 1, 1, 8, 4, 2, 2], "UseCustomMainLoopSchedule": 1, "DepthU": 512},
        ]],
    )
    space = checker._space(Path("probe.yaml"), step)
    assert space.fork["SourceSwap"] == [False, True]
    assert space.fork["DepthU"] == [128, 256]
    assert "SourceSwap" not in checker.constant
