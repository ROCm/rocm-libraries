# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx1250 non-returning SADDR atomic add: global_atomic_add_u32 vaddr, vdata, saddr.

With no vdst and no th:TH_ATOMIC_RETURN the atomic has a store's operands and, like a
store, completes on STOREcnt, so StinkyTofu gives it the global_store format. These tests
check its text and VGPR banks, and that StinkyTofu emits the same code around it as around
global_store_b32 (STOREcnt/LOADcnt, vm_vsrc, XCNT).
"""

import copy
import os
import re
import shutil

import pytest
import rocisa
from rocisa.code import Module, SignatureBase
from rocisa.container import GLOBALModifiers, HWRegContainer, sgpr, vgpr
from rocisa.enum import CacheScope, TemporalHint
from rocisa.instruction import (
    BufferLoadB32,
    GlobalAtomicAddU32SaddrNoRet,
    GlobalAtomicIncU32Saddr,
    GlobalLoadB32,
    GlobalStoreB32,
    SBarrier,
    SEndpgm,
    SGetRegB32,
    SLoadB32,
    SMovB32,
    SSetRegIMM32B32,
    SSleep,
    VAddU32,
    VMovB32,
)

_ISA = (12, 5, 0)

pytestmark = pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_ISA),
    reason=f"gfx{''.join(str(v) for v in _ISA)} not registered in StinkyTofu BackendRegistry",
)


@pytest.fixture(scope="module", autouse=True)
def _isa_context():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    assembler = shutil.which("amdclang++", path=search_path) or "amdclang++"
    rocisa.rocIsa.getInstance().init(_ISA, assembler, False)
    rocisa.rocIsa.getInstance().setKernel(_ISA, 32)


def _atomic(vaddr=1, data=2, saddr=4, modifier=None):
    return GlobalAtomicAddU32SaddrNoRet(vaddr=vgpr(vaddr), data=vgpr(data), saddr=sgpr(saddr, 2),
                                        modifier=modifier)


def _store(vaddr=1, data=2, saddr=4, modifier=None):
    return GlobalStoreB32(vaddr=vgpr(vaddr), src=vgpr(data), saddr=sgpr(saddr, 2),
                          modifier=modifier)


def _from_low_bank(inst):
    """Print ``inst`` with every VGPR bank slot starting at 0."""
    rocisa.rocIsa.getInstance().setVgprMsb(0)
    return str(inst)


def _stinkytofu_asm(insts, *, opt=0, logical=True, region=None, esm2=False):
    mod = Module("k")
    body = Module(region) if region else mod
    for inst in insts:
        body.add(inst)
    if region:
        mod.add(body)
    mod.setParent()
    sig = SignatureBase(kernelName="k", kernArgsVersion=1, codeObjectVersion="4",
                        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
                        flatWorkGroupSize=64, numSgprPreload=0)
    st = rocisa.toStinkyTofuModule(mod, _ISA, "k", signature=sig, options={
        "OptLevel": opt, "LowerViaLogicalIR": logical, "EnableWaitCntInsertion": True,
        "EnableESM2": esm2, "RequiresXCntForVolatileVMEM": True, "EnableXnackReplay": True,
        "wavefrontSize": 32, "TileA0": 4, "TileB0": 4, "TileM0": 16})
    st.runOptimizationPipeline()
    return st.emitAssembly()


@pytest.mark.parametrize("modifier, text", [
    (None, "global_atomic_add_u32 v1, v2, s[4:5]"),
    (GLOBALModifiers(scope=CacheScope.SCOPE_SE), "global_atomic_add_u32 v1, v2, s[4:5] scope:SCOPE_SE"),
    (GLOBALModifiers(offset=64, scope=CacheScope.SCOPE_DEV),
     "global_atomic_add_u32 v1, v2, s[4:5] offset:64 scope:SCOPE_DEV"),
], ids=["plain", "scope", "offset_scope"])
def test_rocisa_text(modifier, text, assemble):
    # No vdst and no th:TH_ATOMIC_RETURN: the assembler encodes the non-returning form.
    inst = _atomic(modifier=modifier)
    assert _from_low_bank(inst).strip() == text
    dup = copy.deepcopy(inst)
    assert type(dup) is GlobalAtomicAddU32SaddrNoRet and str(dup) == str(inst)
    result = assemble(text, "gfx1250")
    assert result.returncode == 0, result.stderr


def test_rocisa_rejects_temporal_hint():
    # GLOBALModifiers spells a hint as TH_LOAD_*; an atomic reads those bits as TH_ATOMIC_*,
    # where TH_NT is TH_ATOMIC_RETURN.
    with pytest.raises(ValueError, match="temporal hint"):
        _atomic(modifier=GLOBALModifiers(th=TemporalHint.TH_NT))


def _msb_before(asm, mnemonic):
    """The s_set_vgpr_msb value in force at the first ``mnemonic`` line (0 if none is set)."""
    value = 0
    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        m = re.match(r"s_set_vgpr_msb (\d+)$", line)
        if m:
            value = int(m.group(1))
        elif line.startswith(mnemonic + " "):
            return value
    raise AssertionError(f"{mnemonic} not found in:\n{asm}")


# s_set_vgpr_msb = src0 + (src1 << 2) + (src2 << 4) + (dst << 6); vaddr is source 0 and the
# data source 1, as for a store.
@pytest.mark.parametrize("vaddr, data, msb", [(1, 2, 0), (300, 2, 1), (1, 301, 4), (300, 301, 5)],
                         ids=["low", "vaddr_high", "data_high", "both_high"])
@pytest.mark.parametrize("logical", [True, False], ids=["logical", "direct"])
def test_vgpr_msb_matches_global_store(vaddr, data, msb, logical, assemble):
    text = _from_low_bank(_atomic(vaddr, data))
    assert _msb_before(text, "global_atomic_add_u32") == msb
    # StinkyTofu selects the same banks for global_store_b32 and for the atomic.
    store_asm = _stinkytofu_asm([_store(vaddr, data)], logical=logical)
    atomic_asm = _stinkytofu_asm([_atomic(vaddr, data)], logical=logical)
    assert _msb_before(store_asm, "global_store_b32") == msb
    assert _msb_before(atomic_asm, "global_atomic_add_u32") == msb
    result = assemble(text, "gfx1250")
    assert result.returncode == 0, result.stderr


# Code sequences around one memory op, built once with global_store_b32 and once with the
# atomic. Each names a wait the sequence must get (with ESM2, in a wait-count region), so the
# comparison below is not vacuous.
_SEQUENCES = {
    # STOREcnt / LOADcnt: neither is a LOADcnt producer.
    "loads_around": ((lambda op: [
        GlobalLoadB32(dst=vgpr(10), vaddr=vgpr(0), saddr=sgpr(4, 2)), op(),
        GlobalLoadB32(dst=vgpr(11), vaddr=vgpr(0), saddr=sgpr(4, 2),
                      modifier=GLOBALModifiers(offset=4)),
        VAddU32(dst=vgpr(12), src0=vgpr(10), src1=vgpr(10)),
        VAddU32(dst=vgpr(13), src0=vgpr(11), src1=vgpr(11))]), "s_wait_loadcnt 1"),
    "run_then_barrier": ((lambda op: [op(), op(), SBarrier(), SEndpgm()]), None),
    # vm_vsrc: overwriting vaddr / vdata right after the op; va_vdst for a VALU-written source.
    "valu_raw_war": ((lambda op: [
        VMovB32(dst=vgpr(1), src=sgpr(10)), VMovB32(dst=vgpr(2), src=sgpr(11)), op(),
        VMovB32(dst=vgpr(1), src=0), VMovB32(dst=vgpr(2), src=0)]), "depctr_vm_vsrc(0)"),
    "war_vaddr": ((lambda op: [op(), VAddU32(dst=vgpr(1), src0=vgpr(3), src1=vgpr(4))]),
                  "depctr_vm_vsrc(0)"),
    "war_vdata": ((lambda op: [op(), VAddU32(dst=vgpr(2), src0=vgpr(3), src1=vgpr(4))]),
                  "depctr_vm_vsrc(0)"),
    # XCNT: s_getreg / s_setreg, SMEM and SALU overwriting saddr, VGPR-bank switches, sleep.
    "getreg_setreg": ((lambda op: [
        op(), SGetRegB32(dst=sgpr(8), src=HWRegContainer(reg="HW_REG_HW_ID", value=[8, 8])),
        SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0, 2]), src=0)]), None),
    "smem_over_saddr": ((lambda op: [op(), SLoadB32(dst=sgpr(4), base=sgpr(0, 2), soffset=0)]),
                        None),
    "salu_over_saddr": ((lambda op: [op(), SMovB32(dst=sgpr(5), src=0)]), None),
    "msb_switch_after": ((lambda op: [op(300, 2), VAddU32(dst=vgpr(5), src0=vgpr(6), src1=vgpr(7))]),
                         "s_wait_xcnt 0"),
    "msb_operands": ((lambda op: [op(300, 301), VMovB32(dst=vgpr(300), src=0),
                                  VMovB32(dst=vgpr(301), src=0)]), "depctr_vm_vsrc(0)"),
    "forever_sleep": ((lambda op: [op(), SSleep(0x8000)]), "s_wait_xcnt 0"),
    # Rule 4(a) site: a returning atomic would get s_wait_xcnt 0 here (see below).
    "after_buffer_load": ((lambda op: [
        BufferLoadB32(dst=vgpr(10), vaddr=vgpr(0), saddr=sgpr(12, 4), soffset=0), op(),
        VAddU32(dst=vgpr(12), src0=vgpr(10), src1=vgpr(10))]), "s_wait_loadcnt 0"),
}

_CONFIGS = [(opt, logical, region, esm2)
            for opt in (0, 3) for logical in (True, False)
            for region in ("noLoadLoopBody", "globalWriteEpilogue") for esm2 in (False, True)]


@pytest.mark.parametrize("name", _SEQUENCES.keys())
def test_stinkytofu_treats_it_as_global_store(name):
    build, expected_wait = _SEQUENCES[name]
    for opt, logical, region, esm2 in _CONFIGS:
        config = f"O{opt} {'logical' if logical else 'direct'} {region} esm2={esm2}"
        rocisa.rocIsa.getInstance().setVgprMsb(0)
        store = _stinkytofu_asm(build(lambda a=1, d=2: _store(a, d, modifier=GLOBALModifiers(
            scope=CacheScope.SCOPE_SE))), opt=opt, logical=logical, region=region, esm2=esm2)
        rocisa.rocIsa.getInstance().setVgprMsb(0)
        atomic = _stinkytofu_asm(build(lambda a=1, d=2: _atomic(a, d, modifier=GLOBALModifiers(
            scope=CacheScope.SCOPE_SE))), opt=opt, logical=logical, region=region, esm2=esm2)
        assert "global_atomic_add_u32" in atomic and "TH_ATOMIC_RETURN" not in atomic, config
        assert atomic.replace("global_atomic_add_u32", "global_store_b32") == store, config
        if expected_wait and esm2 and region == "noLoadLoopBody":
            assert expected_wait in store, f"{config}: no {expected_wait!r} in\n{store}"


@pytest.mark.parametrize("opt", [0, 3])
def test_returning_atomic_gets_the_xcnt_drain_the_store_form_does_not(opt):
    # Contrast for the after_buffer_load case: Gfx1250XnackHazardPass drains XCNT before the
    # first atomic after other memory (Rule 4(a)), which it does not see in the store form.
    def asm(op):
        rocisa.rocIsa.getInstance().setVgprMsb(0)
        return _stinkytofu_asm(
            [BufferLoadB32(dst=vgpr(10), vaddr=vgpr(0), saddr=sgpr(12, 4), soffset=0), op],
            opt=opt, region="noLoadLoopBody")

    returning = asm(GlobalAtomicIncU32Saddr(dst=vgpr(20), vaddr=vgpr(1), data=vgpr(2),
                                            saddr=sgpr(4, 2)))
    assert re.search(r"s_wait_xcnt 0\s*\n\s*global_atomic_inc_u32", returning), returning
    assert "s_wait_xcnt" not in asm(_atomic())
    assert "s_wait_xcnt" not in asm(_store())
