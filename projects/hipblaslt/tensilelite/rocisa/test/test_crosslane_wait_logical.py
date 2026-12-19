# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CrosslaneWait composite lowers through the logicalir (StinkyTofu) path.

VReadfirstlaneB32Crosslane is registered in BOTH composite engines:
  * rocisa `compositeToInstruction` (non-gfx1250 path) -- covered by the
    tensilelite unit/char tests, where gfx942/950 expand to [s_nop, readfirstlane].
  * stinkytofu `CompositeInstructionLoweringPass` (logicalir path) -- covered HERE.

The logicalir path only runs on gfx1250 (HasSchedMode: the scoreboard interlocks
the VGPR -> v_readfirstlane_b32 dependency), so the pass is a deliberate
do-nothing seam: it lowers the composite to a bare v_readfirstlane_b32 with NO
preceding "1 wait states required before reading vgpr by lane" s_nop. This test
is the only automated check that actually exercises that seam (the rocisa-path
tests never reach the StinkyTofu pass).
"""

import os
import shutil

import pytest
import rocisa
from rocisa.code import Module, SignatureBase
from rocisa.container import sgpr, vgpr
from rocisa.instruction import BufferStoreB128, VMovB32, VReadfirstlaneB32Crosslane

_ISA = (12, 5, 0)
pytestmark = pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_ISA), reason="gfx1250 backend unavailable")

_CROSSLANE_NOP = "reading vgpr by lane"


@pytest.fixture(autouse=True)
def _isa_context():
    isa = rocisa.rocIsa.getInstance()
    previous = isa.getKernel()
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    search = os.pathsep.join([os.path.join(rocm, "bin"),
                              os.path.join(rocm, "lib", "llvm", "bin")])
    assembler = shutil.which("amdclang++", path=search) or "amdclang++"
    isa.init(_ISA, assembler, False)
    isa.setKernel(_ISA, 32)
    try:
        yield
    finally:
        isa.setKernel(tuple(previous.isa), previous.wavefrontSize)


@pytest.mark.parametrize("opt_level", [0, 2])
def test_crosslane_composite_lowers_to_bare_readfirstlane(opt_level, capfd):
    module = Module("crosslane_wait_seam")
    # The composite carries dst=SGPR, src=VGPR; its logical node must survive the
    # rocisa->logical conversion with the right operand (src is in the base srcs).
    module.add(VReadfirstlaneB32Crosslane(
        dst=sgpr(8), src=vgpr(10),
        comment="Copy lds write address VGPR to SGPR"))
    # Make the readfirstlane result observable so no pass drops it before emit.
    for i in range(4):
        module.add(VMovB32(dst=vgpr(1 + i), src=sgpr(8)))
    module.add(BufferStoreB128(src=vgpr(1, 4), vaddr=vgpr("off", isOff=True),
                               saddr=sgpr(20, 4), soffset=0))
    module.setParent()

    signature = SignatureBase(
        kernelName="crosslane_wait_seam", kernArgsVersion=1, codeObjectVersion="4",
        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
        flatWorkGroupSize=32, numSgprPreload=0)
    # LowerViaLogicalIR=True routes through lowerRocisaModuleViaLogical ->
    # createLogicalFromRocisa -> CompositeInstructionLoweringPass (the seam under
    # test). WITHOUT it, toStinkyTofuModule takes the native path (rocisa -> asm
    # directly), which has no logical composite handling and segfaults on an
    # unexpanded composite -- so this flag is load-bearing for this test.
    native = rocisa.toStinkyTofuModule(
        module, _ISA, "crosslane_wait_seam", signature=signature,
        options={"OptLevel": opt_level, "wavefrontSize": 32,
                 "TileA0": 4, "TileB0": 4, "TileM0": 16,
                 "LowerViaLogicalIR": True})
    native.runOptimizationPipeline()
    assembly = native.emitAssembly()

    diagnostics = capfd.readouterr()
    assert "StinkyIRVerifier" not in diagnostics.err, diagnostics.err

    lines = [line.split("//", 1)[0].strip() for line in assembly.splitlines()]
    reads = [i for i, line in enumerate(lines)
             if line.startswith("v_readfirstlane_b32 ")]
    # The composite expanded to exactly one real readfirstlane.
    assert len(reads) == 1, assembly
    # Do-nothing seam on gfx1250: no "1 wait states" s_nop was packed in front of
    # it (that s_nop only exists on the CDNA rocisa path).
    assert _CROSSLANE_NOP not in assembly, assembly
    preceding = next((line for line in reversed(lines[:reads[0]]) if line), "")
    assert not preceding.startswith("s_nop"), assembly
