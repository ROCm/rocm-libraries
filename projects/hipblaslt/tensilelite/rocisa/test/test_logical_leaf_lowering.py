# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

import rocisa
from rocisa.code import LogicalLeaf, Module, SignatureBase
from rocisa.container import vgpr
from rocisa.instruction import SEndpgm, VMulF32


_ISA = (12, 5, 0)


@pytest.mark.skipif(not rocisa.isSupportedByStinkyTofu(_ISA),
                    reason="gfx1250 backend unavailable")
@pytest.mark.parametrize("eager", [False, True], ids=["lazy", "eager"])
def test_repeated_logical_lowering_preserves_multiply_coefficients(use_isa, eager):
    use_isa(_ISA, wave=32)
    body = Module("repeat_lower")
    for inst in (VMulF32(vgpr(0), 2.0, vgpr(1)), VMulF32(vgpr(0), 3.0, vgpr(0))):
        if eager:
            inst = rocisa.makeLogicalLeaf(inst, _ISA, "")
            assert isinstance(inst, LogicalLeaf)
        body.add(inst)
    body.add(SEndpgm())
    body.setParent()
    signature = SignatureBase(
        kernelName="repeat_lower", kernArgsVersion=1, codeObjectVersion="4",
        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
        flatWorkGroupSize=32, numSgprPreload=0,
    )

    def lower():
        return rocisa.toStinkyTofuModule(
            body, _ISA, "repeat_lower", signature=signature,
            options={"OptLevel": 0, "wavefrontSize": 32, "LowerViaLogicalIR": True},
        ).emitAssembly()

    # Reuse the same tree. If fusion writes 6 into the first leaf, the next
    # lowering folds it with the original 3 and emits 18.
    first, second = lower(), lower()
    for assembly in (first, second):
        muls = [
            line.split("//", 1)[0].strip() for line in assembly.splitlines()
            if line.lstrip().startswith("v_mul_f32 ")
        ]
        assert muls == ["v_mul_f32 v0, 6.0, v1"]
    assert first == second
