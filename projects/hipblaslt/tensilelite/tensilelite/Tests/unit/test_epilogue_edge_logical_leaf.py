# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest

import rocisa
from rocisa.code import LogicalLeaf
from rocisa.container import sgpr
from rocisa.instruction import SAndMask, SMovMask, VCmpLtU32
from tensilelite import ir
from tensilelite.AsmAddressCalculation import AddrCalculation
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit

_ISA = (12, 5, 0)
_ROCISA_CHECKS = (VCmpLtU32, VCmpLtU32, SAndMask)


@pytest.mark.parametrize(
    "route, expected",
    [
        ("trial", (LogicalLeaf,) * 3),
        ("lazy", _ROCISA_CHECKS),
        ("direct", _ROCISA_CHECKS),
        ("subtile", _ROCISA_CHECKS),
        ("flat", (*_ROCISA_CHECKS, SMovMask)),
    ],
)
def test_epilogue_edge_instruction_types(monkeypatch, route, expected):
    if route == "trial" and not rocisa.isSupportedByStinkyTofu(_ISA):
        pytest.skip("gfx1250 StinkyTofu backend unavailable")

    if route == "lazy":
        monkeypatch.delenv("TENSILELITE_LOGICALIR_TRIAL", raising=False)
    else:
        monkeypatch.setenv("TENSILELITE_LOGICALIR_TRIAL", "1")

    kernel = dict(
        BufferStore=route != "flat",
        UseSubtileImpl=route == "subtile",
        WavefrontSize=32,
        StoreRemapVectorWidth=0,
        PackedC0IndicesX=[0],
        PackedC1IndicesX=[1],
        ProblemType={"Index0": 0, "Index1": 1},
    )
    addr = AddrCalculation.__new__(AddrCalculation)
    addr.kernelWriter = SimpleNamespace(
        states=SimpleNamespace(laneSGPRCount=1), sizeRef=lambda index: sgpr(4 + index)
    )
    addr.coord0Vgpr = 0
    addr.coord1Vgpr = 1

    use_isa(_ISA, 32)
    version_token = ir.set_active_version(_ISA)
    arch_token = ir.set_active_arch_name("gfx1250")
    disabled_token = ir.set_kernel_logical_disabled(route == "direct")
    try:
        module = addr.edgeProtectCode(kernel, edge=True, beta=True, atomic=False, mask=6, tmpSgpr=7)
    finally:
        ir.reset_kernel_logical_disabled(disabled_token)
        ir.reset_active_arch_name(arch_token)
        ir.reset_active_version(version_token)

    assert tuple(type(inst) for inst in module.flatitems()) == expected
