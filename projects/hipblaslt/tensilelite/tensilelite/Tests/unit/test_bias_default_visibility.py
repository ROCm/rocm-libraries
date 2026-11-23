# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Bespoke generation refusal when nominal bias facts are unobservable by the host.

The refusal applies only to BespokeNarrowing solutions (Solution derivation calls
bespokeProblemTypeRefusal); the ProblemType itself parses as on develop.
"""
import pytest

from tensilelite.SolutionStructs.Problem import ProblemType, bespokeProblemTypeRefusal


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
