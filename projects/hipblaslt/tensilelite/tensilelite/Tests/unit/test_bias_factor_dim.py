# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A bias vector along N (UseBias: 2) is staged into LDS like one along M.

globalWriteElements loops over the factor dimensions of the bias. With UseBias: 2 the
only factor dimension is N (1), so the bias data type has to be set on bias(1), not on
the bias of the loop index (0). Otherwise generation fails with
``RegisterPool::checkOutAligned(0,2,store tmps)``, or, when ScaleAlphaVec along N also
needs temporaries, the kernel is generated without loading the bias at all.
"""

import pytest
import yaml

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit


def _config(use_bias, use_scale_alpha_vec, bias_types):
    problem = {
        "OperationType": "GEMM",
        "DataType": "s",
        "DestDataType": "s",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "UseBias": use_bias,
        "BiasDataTypeList": bias_types,
    }
    if use_scale_alpha_vec:
        problem["UseScaleAlphaVec"] = use_scale_alpha_vec
    return {
        "GlobalParameters": {"CpuThreads": 1, "PrintSolutionRejectionReason": True},
        "BenchmarkProblems": [[
            problem,
            {
                "InitialSolutionParameters": None,
                "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
                "ForkParameters": [
                    {"MatrixInstruction": [[16, 16, 4, 1, 1, 4, 4, 2, 2]]},
                    {"PrefetchGlobalRead": [2]},
                    {"PrefetchLocalRead": [1]},
                    {"DepthU": [32]},
                    {"ScheduleIterAlg": [3]},
                ],
                "BenchmarkJoinParameters": None,
                "BenchmarkFinalParameters": [
                    {"ProblemSizes": [{"Exact": [512, 512, 1, 512]}]},
                    {"BiasTypeArgs": ["s"]},
                ],
            },
        ]],
    }


def _emit(tmp_path, use_bias, use_scale_alpha_vec, bias_types):
    path = tmp_path / ("bias%d_sav%d.yaml" % (use_bias, use_scale_alpha_vec))
    path.write_text(yaml.safe_dump(_config(use_bias, use_scale_alpha_vec, bias_types)))
    results = emit_kernels_from_config(path, limit=1, arch="gfx950")
    assert len(results) == 1
    _, assembly, error = results[0]
    assert error == 0
    return assembly


@pytest.mark.parametrize("with_scale_alpha_vec", [False, True])
@pytest.mark.parametrize("bias_types", [["s"], ["s", "h"]])
def test_bias_along_n_is_staged_like_bias_along_m(with_scale_alpha_vec, bias_types, tmp_path):
    # UseBias: 1 (M) and UseBias: 2 (N) each have one factor dimension, so they stage
    # the same number of bias (and ScaleAlphaVec) vectors into LDS.
    along_m = _emit(tmp_path, 1, 1 if with_scale_alpha_vec else 0, bias_types)
    along_n = _emit(tmp_path, 2, 2 if with_scale_alpha_vec else 0, bias_types)

    assert along_m.count("// store bias") > 0
    assert along_n.count("// store bias") == along_m.count("// store bias")
    assert along_n.count("// store scaleAlpha") == along_m.count("// store scaleAlpha")
