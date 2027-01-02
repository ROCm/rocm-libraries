# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""BufferLoadOffsetLimitCheck_Beta is attached with BufferStore, not with BufferLoad.

The predicate bounds the 32-bit offset of the C read of the beta path. It
requires c.strides()[1] * min(MacroTile1, N) * bytes < 2^32. That read is a
buffer load through the store descriptor SrdC (KernelWriterAssembly.readInput
takes useBuffer from BufferStore), whatever BufferLoad says. A kernel that reads
A and B with flat loads therefore needs the predicate as much as one that reads
them with buffer loads, and a kernel without buffer stores reads C with a 64-bit
address and needs none.
"""

import re

import pytest

pytestmark = pytest.mark.unit

LOAD = 'BufferLoadOffsetLimitCheck'
BETA = 'BufferLoadOffsetLimitCheck_Beta'
STORE = 'BufferStoreOffsetLimitCheck'


def _problem_type():
    from types import SimpleNamespace

    # Minimal problem type (need aType.isInt8x4() method and MX block flags)
    return SimpleNamespace(
        aType=SimpleNamespace(isInt8x4=lambda: False),
        mxBlockA=False,
        mxBlockB=False,
    )


def _state(buffer_load, buffer_store, **more):
    """Minimal state dict for the buffer offset blocks of CompoundPredicates."""
    state = {
        'BufferLoad': buffer_load,
        'BufferStore': buffer_store,
        'ProblemType': {
            'TLUA': False,
            'TLUB': False,
            'DataType': 0,
            'DestDataType': 0,
            'ComputeDataType': 0,
            'SwizzleTensorA': False,
            'SwizzleTensorB': False,
            'FusedGemmA2A': False,
        },
        'AssertFree0ElementMultiple': 1,
        'AssertFree1ElementMultiple': 1,
        'GlobalReadVectorWidthA': 4,
        'GlobalReadVectorWidthB': 4,
        'DepthU': 16,
        'MacroTile0': 128,
        'MacroTile1': 256,
        'InternalSupportParams': {'KernArgsVersion': 0},
        'GlobalSplitU': 1,
        'PackedC0IndicesX': [0],
    }
    state.update(more)
    return state


@pytest.mark.parametrize(
    "buffer_load, buffer_store, expected",
    [
        pytest.param(True, True, [LOAD, BETA, STORE], id="buffer-loads-and-stores"),
        pytest.param(False, True, [BETA, STORE], id="flat-loads"),
        pytest.param(True, False, [LOAD], id="flat-stores"),
        pytest.param(False, False, [], id="flat-loads-and-stores"),
    ],
)
def test_beta_offset_check_follows_buffer_store(buffer_load, buffer_store, expected):
    """The offset checks of each load and store mode, in the order they are attached."""
    from tensilelite.Contractions import ProblemPredicate

    preds = ProblemPredicate.CompoundPredicates(_state(buffer_load, buffer_store), _problem_type())
    checks = [p for p in preds if p.tag in (LOAD, BETA, STORE)]
    assert [p.tag for p in checks] == expected
    for check in checks:
        if check.tag == BETA:
            assert check.value == 256, "the C read spans MacroTile1 columns"


def test_buffer_load_kernel_keeps_its_predicates_and_their_order():
    """The full predicate list of a kernel with buffer loads and stores, in order.

    The order is part of the serialized library. The three offset checks sit
    between KernelLanguageCompatible and GlobalSplitUCheckMinK.
    """
    from tensilelite.Contractions import ProblemPredicate

    state = _state(
        True,
        True,
        InternalSupportParams={'KernArgsVersion': 1},
        KernelLanguage='Assembly',
        _GlobalAccumulation='MultipleBuffer',
        WorkGroupMappingXCC=1,
        WorkGroupMappingXCCGroup=-1,
    )
    preds = ProblemPredicate.CompoundPredicates(state, _problem_type())
    assert [p.tag for p in preds] == [
        'WorkgroupNumberCheck',
        'LeadingFree0SizesGreaterOrEqual',
        'LeadingFree1SizesGreaterOrEqual',
        'KernelLanguageCompatible',
        LOAD,
        BETA,
        STORE,
        'GlobalSplitUCheckMinK',
        'WorkgroupMappingXCCCheck',
    ]
    by_tag = {p.tag: p.value for p in preds}
    assert by_tag[LOAD] == {'ShiftPtrElemB': 0, 'ShiftPtrElemA': 0, 'DUorMT1': 256, 'DUorMT0': 128}
    assert by_tag[BETA] == 256
    assert by_tag[STORE] == 256


def _flat_load_params(iim):
    """An fp32 NN gfx950 kernel with beta that reads A and B with flat loads."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa, mi = gfxToIsa("gfx950"), [16, 16, 4, 1, 1, 2, 2, 2, 2]
    problemType = {
        "OperationType": "GEMM", "DataType": "s", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": False, "TransposeA": False, "TransposeB": False, "UseBeta": True,
        "Batched": True, "UseBias": 0,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1],
        "WavefrontSize": 64, "DepthU": 16, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1,
        "GlobalSplitU": 1, "BufferLoad": False, "SourceSwap": False,
    }
    params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType,
                                                  params["WorkGroup"], iim))
    return params


def test_flat_load_kernel_reads_c_with_buffer_loads_and_carries_their_check(
    gp_gfx950, gfx950_iim, assembler, capsys
):
    """What a derived kernel without buffer loads emits for C, and what the library asks of C.

    Its A and B reads are flat, its C reads are buffer loads through SrdC with a
    32-bit offset, so its predicates hold the check of that offset and not the
    one of the A and B offsets.
    """
    import tensilelite.Contractions as C
    from emit_test_helpers import emit_asm

    sol, asm = emit_asm(gfx950_iim, assembler, _flat_load_params(gfx950_iim))
    assert sol.get("Valid"), capsys.readouterr().out
    assert not sol["BufferLoad"] and sol["BufferStore"]

    lines = [line.strip() for line in asm.splitlines()]
    c_reads = [line for line in lines if line.endswith("// load C")]
    assert c_reads, "the kernel reads C on its beta path"
    for line in c_reads:
        assert line.startswith("buffer_load_") and "s[sgprSrdC:sgprSrdC+3]" in line, line
    # Nothing else in the kernel is a buffer load, because A and B are read with flat loads.
    assert [line for line in lines if line.startswith("buffer_load_")] == c_reads

    # Every load of A and B into an operand's staging registers is a global load
    # through a 64-bit address pair.
    for tc in "AB":
        flat = re.compile(
            r"global_load_\w+ v\[vgprG2L%s\+[^\]]*\], "
            r"v\[vgprGlobalReadAddr%s\+(\d+):vgprGlobalReadAddr%s\+\1\+1\], off\b" % (tc, tc, tc)
        )
        reads = [line for line in lines if re.match(r"\w+load\w* v\[vgprG2L%s\+" % tc, line)]
        assert reads, "the kernel reads %s" % tc
        for line in reads:
            assert flat.match(line), line

    problemType = C.ProblemType.FromOriginalState(sol["ProblemType"])
    preds = C.ProblemPredicate.CompoundPredicates(sol, problemType)
    checks = [p for p in preds if p.tag in (LOAD, BETA, STORE)]
    assert [p.tag for p in checks] == [BETA, STORE]
    assert checks[0].value == sol["MacroTile1"]
