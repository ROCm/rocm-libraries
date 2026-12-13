# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Problem and solution guards for ``ProblemType["FusedA2A"] = "GemmRS"``."""

import pytest

from tensilelite.SolutionStructs.Problem import ProblemSizes, ProblemType
from test_fused_a2a_rejects import _GFX1250, _derive, _gp_gfx942  # noqa: F401

pytestmark = pytest.mark.unit

_RS_CONFIG = {
    "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
    "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
    "UseBeta": False, "Batched": True, "FusedA2A": "GemmRS",
}


def _rsType(**overrides):
    return ProblemType({**_RS_CONFIG, **overrides}, False)


def _derive_rs(request, assembler, capsys, arch="gfx1250", mode="GemmRS", **overrides):
    iim = request.getfixturevalue(f"{arch}_iim")
    params = dict(_GFX1250) if arch == "gfx1250" else {"arch": arch, "PrefetchLocalRead": 1}
    params.update(overrides, arch=arch)
    params["ProblemType"] = {"UseBeta": False, **overrides.get("ProblemType", {})}
    return _derive(iim, assembler, capsys, mode=mode, **params)


@pytest.mark.parametrize("cluster", [[1, 1], [2, 2], [4, 2], [2, 4]])
def test_gemm_rs_gfx1250_is_accepted(_gp_gfx942, request, assembler, capsys, cluster):
    sol, out = _derive_rs(request, assembler, capsys, ClusterDim=cluster)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["InternalSupportParams"]["SupportUserGSU"] is False


@pytest.mark.parametrize("overrides, msg", [
    ({"arch": "gfx950"}, "a gfx1250 ISA"),
    ({"ClusterAIDMapping": -2, "ClusterDim": [4, 2]}, "ClusterAIDMapping=-1"),
    ({"WorkGroupMapping": 2}, "WorkGroupMapping=1"),
    ({"WorkGroupMappingXCC": 2}, "WorkGroupMappingXCC=1"),
    ({"SpaceFillingAlgo": [0]}, "SpaceFillingAlgo=[]"),
    ({"UseSubtileImpl": True}, "UseSubtileImpl=0"),
    ({"ClusterDim": [3, 2]}, "a power-of-two ClusterDim"),
    ({"ProblemType": {"HighPrecisionAccumulate": False}}, "HighPrecisionAccumulate"),
    ({"ProblemType": {"DestDataType": "s"}}, "a bf16 D"),
    ({"InterleaveAlpha": 2}, "InterleaveAlpha != 2"),
    ({"CompactLoopStore": True}, "CompactLoopStore=False"),
    ({"StoreRemapVectorWidth": 4}, "StoreRemapVectorWidth=0"),
])
def test_gemm_rs_rejects(_gp_gfx942, request, assembler, capsys, overrides, msg):
    sol, out = _derive_rs(request, assembler, capsys, **overrides)
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmRS requires " + msg in out


def test_gemm_rs_problem_type():
    assert "_GemmRS" in str(_rsType())
    with pytest.raises(Exception, match="FusedA2A=GemmRS does not support .*UseBeta"):
        _rsType(UseBeta=True)


@pytest.mark.parametrize("exact, error", [
    ({"sizes": [8192, 16384, 1, 2048], "world": 4}, None),
    ({"sizes": [8192, 16384, 1, 2048], "world": 4, "a2aExtent": 8192}, None),
    ({"sizes": [8192, 16384, 1, 2048], "world": 4, "a2aExtent": 2048}, "a2aExtent=2048 must equal M=8192"),
    ({"sizes": [8192, 16386, 1, 2048], "world": 4}, "N=16386 is not a multiple of world=4"),
    ({"sizes": [8192, 16384, 1, 2048]}, "must set 'world'"),
    ({"sizes": [8192, 0, 1, 2048], "world": 4}, "N=0 must be positive"),
])
def test_gemm_rs_exact_sizes(exact, error):
    if error:
        with pytest.raises(RuntimeError, match=error):
            ProblemSizes(_rsType(), [{"Exact": exact}])
    else:
        assert ProblemSizes(_rsType(), [{"Exact": exact}]).exacts[0].a2aExtent == 8192
