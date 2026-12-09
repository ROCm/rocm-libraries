# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Filler SWMMACs of sparse single-tile kernels on gfx1250.

A sparse kernel with MIWaveTile [1,1] issues every SWMMAC of an unrolled loop
body onto one accumulator. In kernels that read A and B along K (TN) with
ClusterLocalRead, a filler SWMMAC, which repeats the next SWMMAC into a second
accumulator that nothing reads, goes between two consecutive SWMMACs of a body,
so no SWMMAC writes the accumulator of the SWMMAC right before it. A body with
one SWMMAC, the body shape whose operand reads fall between its two SWMMACs
(LoopIters 2, InnerUnroll 1, PrefetchLocalRead 1, no ExpandPointerSwap), other
layouts, ClusterLocalRead 0 and the tail loop get no filler.

pytestmark = pytest.mark.unit. CPU-only; no GPU.
"""

import re
from typing import List, Tuple

import pytest
import yaml

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_SWMMAC = re.compile(r"^\s*v_swmmac_\S+\s+([^/]*?)\s*(?://(.*))?$")
_TAIL_BEGIN = re.compile(r"^label_TailLoopBegin\w*:")
_TAIL_END = re.compile(r"^label_TailLoopEnd\w*:")
# A label or a branch: control may leave or enter the straight-line code here.
_BOUNDARY = re.compile(r"^\s*(label_\w+:|s_branch\b|s_cbranch_\w+)")

# (destination, source registers, is a filler, in the tail loop) of a SWMMAC
Swmmac = Tuple[str, Tuple[str, ...], bool, bool]


def _operands(text: str) -> List[str]:
    """Top-level comma-separated operands of an instruction, without operand modifiers."""
    ops, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            ops.append(cur)
            cur = ""
        else:
            cur += ch
    return [op.split()[0] for op in ops + [cur] if op.strip()]


def _segments(src: str) -> List[List[Swmmac]]:
    """The SWMMACs of src in program order, split at every label and branch."""
    out, cur, inTail = [], [], False
    for line in src.splitlines():
        if _TAIL_BEGIN.match(line):
            inTail = True
        elif _TAIL_END.match(line):
            inTail = False
        m = _SWMMAC.match(line)
        if m:
            ops = _operands(m.group(1))
            cur.append((ops[0], tuple(ops[1:]), "filler" in (m.group(2) or ""), inTail))
        elif _BOUNDARY.match(line) and cur:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


def _isValuC(operand: str) -> bool:
    return operand.startswith("v[vgprValuC")


def _config(depthU: int, prefetchLocalRead: int, transposeA: bool, clusterLocalRead: int) -> dict:
    # FP8 kernel with sparse B, MIWaveTile [1,1], MatrixInstK 128: LoopIters = depthU / 128.
    # TransposeA True (with TransposeB False) reads A and B along K.
    fork = [
        {"MatrixInstruction": [[16, 16, 128, 1, 1, 1, 1, 1, 1]]},
        {"PrefetchGlobalRead": [2]},
        {"PrefetchLocalRead": [prefetchLocalRead]},
        {"ExpandPointerSwap": [False]},
        {"ClusterLocalRead": [clusterLocalRead]},
        {"DepthU": [depthU]},
        {"WavefrontSize": [32]},
        {"ScheduleIterAlg": [4]},
        {"TDMInst": [3]},
        {"TransposeLDS": [-1]},
        {"SourceSwap": [True]},
        {"LdsPadA": [-1]},
        {"LdsPadB": [-1]},
        {"LdsPadMetadata": [-1]},
        {"GlobalSplitU": [1]},
        {"GlobalSplitUAlgorithm": ["MultipleBuffer"]},
        {"1LDSBuffer": [0]},
        {"VectorWidthA": [1]},
        {"VectorWidthB": [1]},
        {"GlobalReadVectorWidthA": [-1]},
        {"GlobalReadVectorWidthB": [-1]},
        {"LDSTrInst": [True]},
    ]
    problem = {
        "OperationType": "GEMM", "DataType": "f8", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": transposeA, "TransposeB": False, "UseBeta": True,
        "UseBias": 3, "Batched": True, "Activation": True, "ActivationType": "all",
        "UseScaleAlphaVec": 3, "Sparse": 2, "MetadataLayout": 1,
    }
    final = [
        {"ProblemSizes": [{"Exact": [128, 128, 1, 128]}]},
        {"BiasTypeArgs": ["s"]},
        {"FactorDimArgs": [0]},
        {"ActivationArgs": [[{"Enum": "none"}]]},
    ]
    return {
        "GlobalParameters": {"PrintLevel": 0},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": fork,
            "BenchmarkFinalParameters": final,
        }]],
    }


def _emit(tmp_path, depthU: int, prefetchLocalRead: int, transposeA: bool = True,
          clusterLocalRead: int = 1) -> str:
    path = tmp_path / "sparse_single_tile.yaml"
    path.write_text(yaml.safe_dump(_config(depthU, prefetchLocalRead, transposeA, clusterLocalRead)))
    results = emit_kernels_from_config(path, limit=1, arch="gfx1250", canonical=False,
                                       expected_fork_count=1)
    assert len(results) == 1
    name, src, err = results[0]
    assert err == 0, name
    return src


def test_filler_between_consecutive_swmmacs(tmp_path):
    # LoopIters 2: two SWMMACs per unrolled loop body.
    segments = _segments(_emit(tmp_path, depthU=256, prefetchLocalRead=0))
    unrolled = [[w for w in seg if not w[3]] for seg in segments]
    fillers = [w for seg in unrolled for w in seg if w[2]]
    assert fillers
    assert not any(_isValuC(w[0]) for w in fillers)
    for seg in unrolled:
        for prev, cur in zip(seg, seg[1:]):
            assert cur[0] != prev[0], "a SWMMAC writes the accumulator of the SWMMAC before it"
            if prev[2]:
                assert cur[1] == prev[1] and _isValuC(cur[0]) and not cur[2], \
                    "a filler does not repeat the SWMMAC after it"
        assert not seg or not seg[-1][2], "a filler is not followed by its SWMMAC"
    tail = [w for seg in segments for w in seg if w[3]]
    assert all(_isValuC(w[0]) and not w[2] for w in tail), "the tail loop does not accumulate in ValuC in place"


@pytest.mark.parametrize("depthU, prefetchLocalRead, transposeA, clusterLocalRead", [
    (128, 0, True, 1),   # one SWMMAC per body
    (256, 1, True, 1),   # operand reads between the two SWMMACs
    (256, 0, False, 1),  # A read along M
    (256, 0, True, 0),   # no ClusterLocalRead
])
def test_no_filler_without_consecutive_swmmacs(tmp_path, depthU, prefetchLocalRead, transposeA, clusterLocalRead):
    swmmacs = [w for seg in _segments(_emit(tmp_path, depthU, prefetchLocalRead, transposeA, clusterLocalRead))
               for w in seg]
    assert swmmacs
    assert all(_isValuC(w[0]) and not w[2] for w in swmmacs)
