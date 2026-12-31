# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDS swizzle of MX subtile kernels in which B takes two loads per tile (gfx950).

When A and B are both K-contiguous, the two operands share one LDS swizzle,
and the LR offsets pick it from A's type: the FP4 family exchanges colOffset
between lanes with v_permlane16_swap_b32, the FP8 family does not. With one
wave along M (1x4 and 1x2 here), each B load fills eight rows of a 16-row
tile, so B's second load (rows 8 to 15) reads its 16-byte column through a
rotation that has to match those LR offsets: (col + 4) % 8 in the FP4 family,
and col ^ 2 (K group + 2, block bit kept) in the FP8 family. Mixed FP4 x FP8
kernels used to take that rotation from B's own type, which read K off by 96
elements in rows 8 to 15.

Each case emits one kernel and checks its GR offsets: B's column is a copy of
A's column made after A's base swizzle, both of B's load offsets read that
copy, and the second load's rotation matches the family of the LR offsets.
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
_INSTRUCTION = re.compile(r"^(v_\w+)\s+([^/]*?)\s*(?://\s*(.*))?$")
_MODIFIER = re.compile(r"\s+(\w+:(?:\[[^\]]*\]|\S+))")

# A 128-byte K row holds eight 16-byte columns; the expected column of the
# second B load for each column of the first.
_EXPECTED_ROTATION = {
    "fp4": [(col + 4) % 8 for col in range(8)],
    "fp8": [col ^ 2 for col in range(8)],
}

# Both layouts give a 32x128 macro tile with B's loadRatioGR at 0.5.
_MATRIX_INSTRUCTION = {
    "1x4": [16, 16, 128, 1, 1, 2, 2, 1, 4],
    "1x2": [16, 16, 128, 1, 1, 2, 4, 1, 2],
}


def _config(dataTypes, glvwA, glvwB, matrixInstruction):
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
        "MatrixInstruction": [matrixInstruction],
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


def _instructions(section):
    """(op, dst, srcs, modifiers, comment) of every VALU line, in order."""
    instructions = []
    for line in section.splitlines():
        match = _INSTRUCTION.match(line.strip())
        if not match:
            continue
        operands = match.group(2)
        modifiers = _MODIFIER.findall(operands)
        dst, *srcs = [o.strip() for o in _MODIFIER.sub("", operands).split(",")]
        instructions.append((match.group(1), dst, srcs, modifiers, (match.group(3) or "").strip()))
    return instructions


def _bColumnFromCopy(grSection):
    """B's column register, checked to hold a copy of A's swizzled column.

    Walks back from the column term of B's first load offset. B's column may be
    updated in place on the way, but its value has to come from one v_mov_b32
    of A's column made after A's base swizzle, and nothing may write it again
    before B's second load reads it.
    """
    instructions = _instructions(grSection)
    comments = [instruction[-1] for instruction in instructions]
    colA = next(dst for _op, dst, _srcs, _mods, comment in instructions
                if comment.startswith("get col_id in wave"))
    baseSwizzle = [i for i, (_op, dst, _srcs, _mods, comment) in enumerate(instructions)
                   if dst == colA and ("swap colId pairs" in comment or "block-swap" in comment)]
    assert baseSwizzle, "no base swizzle of A's column %s" % colA
    firstLoad = comments.index("B: GR row_offset")
    scale = max(i for i in range(firstLoad) if comments[i] == "scale col_id by load_width")
    colB = instructions[scale][2][-1]
    source = scale - 1
    while source >= 0:
        _op, dst, srcs, _mods, _comment = instructions[source]
        if dst == colB and colB not in srcs:
            break
        source -= 1
    assert source >= 0, "nothing sets B's column %s before its first load offset" % colB
    op, _dst, srcs, modifiers, _comment = instructions[source]
    assert (op, srcs, modifiers) == ("v_mov_b32", [colA], []), \
        "B's column %s is set by %s %s, not copied from A's column %s" % (colB, op, srcs, colA)
    assert source > baseSwizzle[-1], "B copies A's column before A's base swizzle"
    secondLoad = comments.index("B: advance row for GR offset 1")
    assert all(dst != colB for _op, dst, *_rest in instructions[scale:secondLoad]), \
        "B's column changes between its two load offsets"
    return colB


def _secondLoadColumns(grSection):
    """Run B's GR offset 1 column rotation on every first-load column.

    Returns the columns and the register the rotation reads.
    """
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
    return columns, colReg


@pytest.mark.parametrize("layout", sorted(_MATRIX_INSTRUCTION))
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
def test_second_b_load_follows_shared_swizzle(tmp_path, dataTypes, glvwA, glvwB, family, layout):
    configPath = tmp_path / "mixed_mx_subtile_b_second_load.yaml"
    configPath.write_text(yaml.safe_dump(_config(dataTypes, glvwA, glvwB,
                                                 _MATRIX_INSTRUCTION[layout])))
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
    colB = _bColumnFromCopy(grSection)
    columns, rotationInput = _secondLoadColumns(grSection)
    assert rotationInput == colB, \
        "B's second load rotates %s, not B's column %s" % (rotationInput, colB)
    assert columns == _EXPECTED_ROTATION[family]
