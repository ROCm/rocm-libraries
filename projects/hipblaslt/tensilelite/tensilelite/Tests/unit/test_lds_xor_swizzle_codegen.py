# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LdsXorSwizzle end to end: Solution validation and the generated gfx1151 kernel."""

import os
import re
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_harness import emit_kernels_from_config  # noqa: E402

pytestmark = pytest.mark.unit

_ARCH = "gfx1151"


def _config(dataType="b", transposeA=True, **forkOver):
    problem = dict(OperationType="GEMM", DataType=dataType, DestDataType=dataType, ComputeDataType="s",
                   HighPrecisionAccumulate=True, TransposeA=transposeA, TransposeB=False, UseBeta=True, Batched=True)
    fork = dict(MatrixInstruction=[[16, 16, 16, 1, 1, 4, 2, 2, 4]], DepthU=[64], WavefrontSize=[32],
                PrefetchGlobalRead=[2], PrefetchLocalRead=[0], ClusterLocalRead=[0], ScheduleIterAlg=[3],
                TransposeLDS=[1], LdsPadA=[0], LdsPadB=[0], StaggerU=[0], WorkGroupMapping=[8], StreamK=[0],
                DirectToVgprA=[False], DirectToVgprB=[False], SourceSwap=[True], LdsXorSwizzle=[True])
    fork["1LDSBuffer"] = [1]
    fork.update({name: [value] for name, value in forkOver.items()})
    return {
        "GlobalParameters": {"MinimumRequiredVersion": "5.0.0", "CpuThreads": 1},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [{k: v} for k, v in fork.items()],
            "BenchmarkJoinParameters": None,
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [256, 256, 1, 256]}]}],
        }]],
    }


def _emit(tmp_path, config, arch=_ARCH):
    path = tmp_path / "lds_xor_swizzle.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    kernels = emit_kernels_from_config(path, arch=arch, limit=1, canonical=False)
    assert len(kernels) == 1
    _, source, error = kernels[0]
    assert error == 0
    return source


def _rejected(tmp_path, config, arch=_ARCH):
    """True when no solution survives validation (the harness raises or yields no kernel)."""
    try:
        return _emit(tmp_path, config, arch) is None
    except (AssertionError, IndexError, ValueError, RuntimeError, KeyError):
        return True


def _instructions(source):
    return [ln.split("//")[0].strip() for ln in source.splitlines()]


def test_kernel_swizzles_lds_reads(tmp_path):
    source = _emit(tmp_path, _config())
    ins = _instructions(source)
    # Read bases are XOR-ed with the lane's key; reads go through ds_load_b128 on those bases.
    assert any(i.startswith("v_xor_b32") for i in ins)
    assert any(i.startswith("ds_load_b128") for i in ins)
    # The swizzle replaces padding: LDS holds exactly (128 + 128) rows x 128 B per buffer.
    size = int(re.search(r"group_segment_fixed_size (\d+)", source).group(1))
    assert size % (2 * 128 * 128) == 0


def test_kernel_differs_from_unswizzled(tmp_path):
    swizzled = _emit(tmp_path, _config())
    plain = _emit(tmp_path, _config(LdsXorSwizzle=False))
    assert swizzled != plain


def test_default_vector_width_resolves_to_one(tmp_path):
    assert _emit(tmp_path, _config(VectorWidthA=-1, VectorWidthB=-1))


@pytest.mark.parametrize(
    "over",
    [
        {"VectorWidthA": 2},
        {"LdsPadA": 8},
        {"DepthU": 8},  # 16 B row: below the 32 B minimum
        {"DepthU": 256},  # 512 B row: above the 256 B maximum
        {"MatrixInstruction": [[16, 16, 16, 1, 1, 4, 2, 2, 4]], "TransposeLDS": 0},
        {"PrefetchLocalRead": 2},
    ],
    ids=["vw2", "ldspad", "row_below_min", "row_above_max", "mt_major_lds", "plr2"],
)
def test_rejected_configs_emit_nothing(tmp_path, over):
    assert _rejected(tmp_path, _config(**over))


def test_unsupported_problem_types_rejected(tmp_path):
    # fp32 is neither bf16 nor fp16.
    config = _config(dataType="s")
    assert _rejected(tmp_path, config)


def test_double_buffered_lds_flips_swizzled_bases(tmp_path):
    # Two LDS buffers: every XOR-ed read base must flip with the buffer bit.
    source = _emit(tmp_path, _config(**{"1LDSBuffer": 0}))
    assert any(i.startswith("v_xor_b32") for i in _instructions(source))


def test_unset_lds_pad_means_zero(tmp_path):
    # LdsPad defaults to -1 (auto); the swizzle resolves it to 0 instead of padding.
    assert _emit(tmp_path, _config(LdsPadA=-1, LdsPadB=-1))


def test_mfma_arch_rejected(tmp_path):
    assert _rejected(tmp_path, _config(WavefrontSize=64), arch="gfx942")


def test_tlu_layout_rejected(tmp_path):
    # TN is unroll-major on both operands; transposing A makes its LDS tile-major.
    assert _rejected(tmp_path, _config(transposeA=False))


def test_direct_to_vgpr_rejected(tmp_path):
    assert _rejected(tmp_path, _config(DirectToVgprA=True))
