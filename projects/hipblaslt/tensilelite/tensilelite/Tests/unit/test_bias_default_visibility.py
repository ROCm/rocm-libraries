# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Bespoke generation refusal when nominal bias facts are unobservable by the host.

The refusal applies only to BespokeNarrowing solutions, generated or handwritten
(Solution construction calls bespokeProblemTypeRefusal); the ProblemType itself
parses as on develop.
"""
from pathlib import Path

import pytest
import yaml

from tensilelite.SolutionStructs.Problem import ProblemType, bespokeProblemTypeRefusal

LOGIC = Path(__file__).resolve().parent / "test_data/single_activation_gfx950_bbs_sk5.yaml"
HANDWRITTEN = {"name": "handwritten_bias_kernel", "macrotile": [256, 256, 64], "threads": [256, 1, 1],
               "grid": ["TilesX", "TilesY", "Batch"], "args": []}


def request():
    return {"DataType": 4, "MacDataTypeA": 7, "MacDataTypeB": 7,
            "ComputeDataType": 0, "DestDataType": 0, "HighPrecisionAccumulate": True,
            "UseBias": 1, "BiasDataTypeList": [0, 7]}


def test_stock_problem_type_accepts_omitted_nominal_bias_type():
    """Preservation: the ProblemType parse is develop's; no stock refusal."""
    problem = ProblemType(request(), False)
    assert [t.value for t in problem["BiasDataTypeList"]] == [0, 7]


def test_bespoke_refuses_unobservable_nominal_bias_type():
    """Feature: a bespoke solution cannot omit a nominal Half type the host cannot recover."""
    assert "omits DataType" in bespokeProblemTypeRefusal(ProblemType(request(), False))


@pytest.mark.parametrize("visible", ["whitelisted", "mac"], ids=["nominal-in-list", "nominal-is-mac"])
def test_bespoke_preserves_host_visible_nominal_bias_type(visible):
    """Preservation: do not reject lists the existing host predicates can enforce."""
    config = request()
    if visible == "whitelisted":
        config["BiasDataTypeList"] = [0, 4]
    else:
        config["MacDataTypeA"] = config["MacDataTypeB"] = 4
    problem = ProblemType(config, False)
    assert problem["UseBias"] == 1
    assert problem["DataType"].isHalf()
    assert [t.value for t in problem["BiasDataTypeList"]] == config["BiasDataTypeList"]
    assert bespokeProblemTypeRefusal(problem) is None


def library_solutions(tmp_path, monkeypatch, *, bespoke, handwritten):
    """Solutions of a real logic file whose ProblemType omits the nominal bias type."""
    import tensilelite.LibraryIO as LibraryIO
    from codegen_harness import solutions_from_logic
    doc = yaml.safe_load(LOGIC.read_text())
    doc["ProblemType"].update(request(), DataTypeA=7, DataTypeB=7)
    for solution in doc["Solutions"]:
        solution.update(GlobalSplitU=1, BespokeNarrowing=bespoke)
        if handwritten:
            solution["CustomKernel"] = dict(HANDWRITTEN)
    # The handwritten kernel's custom.config is the CustomKernel block itself.
    monkeypatch.setattr(LibraryIO, "readCustomKernelConfig", lambda name: {})
    monkeypatch.setattr(LibraryIO, "getCustomKernelConfig", lambda name, isp, **_: {})
    path = tmp_path / "bias.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return solutions_from_logic(path)


@pytest.mark.parametrize("handwritten", [False, True], ids=["generated", "handwritten"])
def test_bespoke_solution_refuses_unobservable_nominal_bias_type(tmp_path, monkeypatch, handwritten):
    """Feature: library construction refuses the bespoke solution, generated or handwritten."""
    with pytest.raises(RuntimeError, match="omits DataType H"):
        library_solutions(tmp_path, monkeypatch, bespoke=True, handwritten=handwritten)


@pytest.mark.parametrize("handwritten", [False, True], ids=["generated", "handwritten"])
def test_stock_solution_accepts_omitted_nominal_bias_type(tmp_path, monkeypatch, handwritten):
    """Preservation: the same stock solution constructs as on develop."""
    solution, = library_solutions(tmp_path, monkeypatch, bespoke=False, handwritten=handwritten)
    assert solution["Valid"]
    assert (solution.getAttributes().get("CustomKernel", {}).get("name") == HANDWRITTEN["name"]) == handwritten
