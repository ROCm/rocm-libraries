# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx11: tile-major LDS reads wider than one element are reordered.

With A or B tile-major in LDS, a VectorWidth above 1 makes each LDS read return
several tile elements for one K. The WMMA needs consecutive K for one tile
element in each register, so the kernel reorders the registers with v_perm_b32
after the read. gfx12 and targets with ECC always did this; gfx11 (WMMA_V1, no
ECC) only did it for one-element 8-bit reads, and 16-bit kernels computed wrong
results.

``Tests/common/gemm/gfx11/tile_major_vector_width_gfx11.yaml`` checks the
results on a GPU. This file checks the generated assembly and which solutions
are accepted; it needs no GPU.
"""

import copy
from pathlib import Path

import pytest
import yaml

from tensilelite import run
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution
from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

_BF16_TN = {
    "OperationType": "GEMM",
    "DataType": "b",
    "DestDataType": "b",
    "ComputeDataType": "s",
    "HighPrecisionAccumulate": True,
    "TransposeA": True,
    "TransposeB": False,
    "UseBeta": True,
    "Batched": True,
}


@pytest.fixture(scope="module")
def gfx1151_iim():
    return shared_isa_info_map_or_skip("gfx1151")


# --------------------------------------------------------------------------- #
# Generated assembly
# --------------------------------------------------------------------------- #


def _codegen_config(vector_width_a, vector_width_b):
    fork = {
        "MatrixInstruction": [[16, 16, 16, 1, 1, 2, 2, 2, 2]],
        "PrefetchGlobalRead": [2],
        "PrefetchLocalRead": [1],
        "DepthU": [16],
        "WavefrontSize": [32],
        "LocalReadVectorWidth": [16],
        "ScheduleIterAlg": [3],
        "ExpandPointerSwap": [False],
        "TransposeLDS": [0],
        "LdsBlockSizePerPadA": [0],
        "VectorWidthA": [vector_width_a],
        "VectorWidthB": [vector_width_b],
        "SourceSwap": [True],
        "GlobalSplitU": [1],
        "GlobalSplitUAlgorithm": ["MultipleBuffer"],
    }
    return {
        "GlobalParameters": {"MinimumRequiredVersion": "5.0.0", "PrintSolutionRejectionReason": True},
        "BenchmarkProblems": [[
            dict(_BF16_TN),
            {
                "InitialSolutionParameters": None,
                "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
                "ForkParameters": [{k: v} for k, v in fork.items()],
                "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [64, 64, 1, 64]}]}],
            },
        ]],
    }


def _generate(tensile_args, tmp_path, vector_width_a, vector_width_b):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(_codegen_config(vector_width_a, vector_width_b)))
    output_dir = tmp_path / "output"
    run.main([
        str(config), str(output_dir), "--build-only",
        "--global-parameters", "KeepBuildTmp=True",
        *tensile_args,
        "--gpu-targets", "gfx1151",
    ])
    asm_files = list(output_dir.rglob("Cijk_*.s"))
    assert len(asm_files) == 1, f"expected one kernel, got {len(asm_files)}"
    return asm_files[0].read_text()


def _pack_lines(text, tc):
    return [line for line in text.splitlines()
            if line.startswith("v_perm_b32 v[vgprValu%s_" % tc) and "select K=" in line]


# One v_perm_b32 per pair of K for every tile element of the read: WMMA on gfx11
# takes 16 K per thread, so 8 pairs per tile element.
@pytest.mark.parametrize("vector_width_a, vector_width_b", [(2, 1), (1, 2), (2, 2)])
def test_wide_tile_major_read_is_reordered(
    gfx1151_iim, tensile_args, tmp_path, vector_width_a, vector_width_b
):
    text = _generate(tensile_args, tmp_path, vector_width_a, vector_width_b)
    for tc, vector_width in (("A", vector_width_a), ("B", vector_width_b)):
        lines = _pack_lines(text, tc)
        if vector_width == 1:
            assert not lines, f"{tc} is read one element at a time and needs no reorder"
        else:
            assert lines, f"{tc} is read {vector_width} tile elements at a time without a reorder"
            assert len(lines) % (8 * vector_width) == 0


def test_one_element_tile_major_read_is_not_reordered(gfx1151_iim, tensile_args, tmp_path):
    text = _generate(tensile_args, tmp_path, 1, 1)
    assert "v_perm_b32" not in text


# --------------------------------------------------------------------------- #
# Sub-iterations
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def _gp_gfx1151(gfx1151_iim):
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, copy.deepcopy(dict(params)))
             for params in (globalParameters, validParameters, defaultSolution)]
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx1151_iim)
    yield
    for params, snapshot in saved:
        params.clear()
        params.update(snapshot)


def _derive(iim, assembler, capsys, **overrides):
    """i8 TN GEMM, MT128x128 (MIWaveTile [4, 4]), which enables sub-iterations."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1151")
    mi = [16, 16, 16, 1, 1, 4, 4, 2, 2]
    problem_type = dict(_BF16_TN, DataType="i8", DestDataType="i", ComputeDataType="i")
    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [16, 8, 1],
        "WavefrontSize": 32,
        "DepthU": 16,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ClusterLocalRead": 1,
        "LocalReadVectorWidth": 16,
        "ScheduleIterAlg": 3,
        "ExpandPointerSwap": False,
        "TransposeLDS": 0,
        "LdsBlockSizePerPadA": 0,
        "1LDSBuffer": 0,
        "VectorWidthA": 1,
        "VectorWidthB": 1,
        "StoreVectorWidth": -1,
        "SourceSwap": False,
        "GlobalSplitU": 1,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim
    ))
    sol = Solution(params, False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


# With sub-iterations the wave tile is split in two halves. A read wider than a
# half is reordered after the first half's WMMAs have used its registers.
@pytest.mark.parametrize("tc", ["A", "B"])
def test_sub_iterations_reject_read_wider_than_half_tile(
    _gp_gfx1151, gfx1151_iim, assembler, capsys, tc
):
    sol, out = _derive(gfx1151_iim, assembler, capsys, **{"VectorWidth%s" % tc: 4})
    assert sol["numSubTiles"] == 2
    assert sol.get("Valid") is False
    assert "sub-iterations need VectorWidth%s(4)" % tc in out, out


@pytest.mark.parametrize("vector_width", [1, 2])
def test_sub_iterations_accept_read_within_half_tile(
    _gp_gfx1151, gfx1151_iim, assembler, capsys, vector_width
):
    sol, out = _derive(gfx1151_iim, assembler, capsys,
                       VectorWidthA=vector_width, VectorWidthB=vector_width)
    assert sol["numSubTiles"] == 2
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"


# Without sub-iterations the whole tile is read before the first WMMA.
def test_wide_read_is_accepted_without_sub_iterations(_gp_gfx1151, gfx1151_iim, assembler, capsys):
    sol, out = _derive(gfx1151_iim, assembler, capsys, VectorWidthA=4, **{"1LDSBuffer": 1})
    assert sol["numSubTiles"] == 1
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
