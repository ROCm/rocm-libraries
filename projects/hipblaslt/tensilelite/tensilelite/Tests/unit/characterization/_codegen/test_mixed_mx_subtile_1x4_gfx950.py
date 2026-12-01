# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDS swizzle of 1x4-wave MX subtile kernels (gfx950).

When A and B are both K-contiguous, the two operands share one LDS swizzle,
and the LR offsets pick it from A's type: the FP4 family exchanges colOffset
between lanes with v_permlane16_swap_b32, the FP8 family does not. With one
wave along M and four along N, each B load fills eight rows of a 16-row tile,
so B's second load (rows 8 to 15) reads its 16-byte column through a rotation
that has to match those LR offsets: (col + 4) % 8 in the FP4 family, and
col ^ 2 (K group + 2, block bit kept) in the FP8 family. Mixed FP4 x FP8
kernels used to take that rotation from B's own type, which read K off by 96
elements in rows 8 to 15. Each case emits one kernel, works out the rotation
from its instructions and checks it against the family of its LR offsets.
"""

import re

import pytest
import yaml

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_GR_SECTION = "/* GR Offset Calculation for Subtile Based Tiling */"
_LR_SECTION = "/* LR Offset Calculation for Subtile Based Tiling */"
_LR_SCALE_SECTION = "/* LR Offset Calculation for Scale Tensors */"
_ADVANCE_B = re.compile(r"^v_add_u32 (v\d+), \d+, \1\s+// B: advance row for GR offset 1$", re.M)
_SCALE_COL = re.compile(r"^v_lshlrev_b32 v\d+, 0x4, (v\d+)\s+// scale col_id by load_width$", re.M)
_VALU = re.compile(r"^(v_and_b32|v_add_u32|v_mov_b32) ([^/]+?)\s*(?://.*)?$")

# A 128-byte K row holds eight 16-byte columns; the expected column of the
# second B load for each column of the first.
_EXPECTED_ROTATION = {
    "fp4": [(col + 4) % 8 for col in range(8)],
    "fp8": [col ^ 2 for col in range(8)],
}


def _config(dataTypes, glvwA, glvwB):
    problemType = {
        "OperationType": "GEMM",
        "DestDataType": "s",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
    }
    problemType.update(dataTypes)
    parameters = {
        "KernelLanguage": ["Assembly"],
        "MatrixInstruction": [[16, 16, 128, 1, 1, 2, 2, 1, 4]],
        "DepthU": [256],
        "PrefetchGlobalRead": [2],
        "PrefetchLocalRead": [1],
        "DirectToLds": [0],
        "GlobalReadVectorWidthA": [glvwA],
        "GlobalReadVectorWidthB": [glvwB],
        "LocalReadVectorWidth": [-1],
        "VectorWidthA": [1],
        "VectorWidthB": [1],
        "ClusterLocalRead": [1],
        "1LDSBuffer": [0],
        "GlobalSplitU": [1],
        "ScheduleIterAlg": [3],
        "LdsPadA": [0],
        "LdsPadB": [0],
        "WorkGroupMapping": [8],
        "UseSubtileImpl": [True],
    }
    return {
        "GlobalParameters": {"MXScaleFormat": 1},
        "BenchmarkProblems": [[problemType, {
            "ForkParameters": [{key: values} for key, values in parameters.items()],
        }]],
    }


def _section(source, start, end):
    begin = source.index(start)
    return source[begin:source.index(end, begin)]


def _secondLoadColumns(grSection):
    """Run B's GR offset 1 column rotation on every first-load column."""
    advance = _ADVANCE_B.search(grSection)
    assert advance, "no second GR offset for B"
    scale = _SCALE_COL.search(grSection, advance.end())
    assert scale, "no column scaling after B's second row advance"
    instructions = []
    for line in grSection[advance.end():scale.start()].strip().splitlines():
        match = _VALU.match(line)
        assert match, "unexpected instruction in B's column rotation: %r" % line
        instructions.append((match.group(1), [o.strip() for o in match.group(2).split(",")]))
    written = set()
    inputs = set()
    for _op, (dst, *srcs) in instructions:
        inputs.update(s for s in srcs if s.startswith("v") and s not in written)
        written.add(dst)
    assert len(inputs) == 1, "expected one input column register, got %s" % sorted(inputs)
    (colReg,) = inputs

    def value(regs, operand):
        return regs[operand] if operand.startswith("v") else int(operand, 0)

    columns = []
    for col in range(8):
        regs = {colReg: col}
        for op, (dst, *srcs) in instructions:
            if op == "v_mov_b32":
                regs[dst] = value(regs, srcs[0])
            elif op == "v_and_b32":
                regs[dst] = value(regs, srcs[0]) & value(regs, srcs[1])
            else:
                regs[dst] = value(regs, srcs[0]) + value(regs, srcs[1])
        columns.append(regs[scale.group(1)])
    return columns


@pytest.mark.parametrize(
    "dataTypes, glvwA, glvwB, family",
    [
        ({"DataType": "F4", "DataTypeB": "F8"}, 32, 16, "fp4"),
        ({"DataType": "F4", "DataTypeA": "F8"}, 16, 32, "fp8"),
        ({"DataType": "F4"}, 32, 32, "fp4"),
        ({"DataType": "F8"}, 16, 16, "fp8"),
    ],
    ids=["F4xF8", "F8xF4", "F4xF4", "F8xF8"],
)
def test_second_b_load_follows_shared_swizzle(tmp_path, dataTypes, glvwA, glvwB, family):
    configPath = tmp_path / "mixed_mx_subtile_1x4.yaml"
    configPath.write_text(yaml.safe_dump(_config(dataTypes, glvwA, glvwB)))
    results = emit_kernels_from_config(configPath, arch=_ARCH, expected_fork_count=1)
    assert len(results) == 1
    _base, source, error = results[0]
    assert error == 0

    grSection = _section(source, _GR_SECTION, _LR_SECTION)
    lrSection = _section(source, _LR_SECTION, _LR_SCALE_SECTION)
    lrFamily = "fp4" if "v_permlane16_swap_b32" in lrSection else "fp8"
    assert lrFamily == family
    grFamily = "fp4" if "quad_perm:[1,0,3,2]" in grSection else "fp8"
    assert grFamily == family, "GR base swizzle is %s, LR offsets are %s" % (grFamily, family)
    assert _secondLoadColumns(grSection) == _EXPECTED_ROTATION[family]
