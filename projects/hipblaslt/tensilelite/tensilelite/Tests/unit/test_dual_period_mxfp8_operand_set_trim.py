# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A dual-period MXFP8 kernel over the VGPR cap is generated again with trimmed operand sets (gfx950, DepthU 128).

MIWaveTile 8x10, 10x8 and 9x9 on 2x2 waves split a dimension unevenly (10 -> [6, 4], 9 -> [5, 4]).  With
both operand sets sized to the larger piece the Stream-K kernels need 257, 257 and 268 VGPRs with the fused
store.  A kernel that fits is generated once and is not touched.
"""

import re
import shutil

import pytest

from subtile_mxfp8_odd_test_helpers import solve

pytestmark = pytest.mark.unit

MAX_VGPR = 256
_8X8 = [16, 16, 128, 1, 1, 8, 8, 2, 2]
_6X10 = [16, 16, 128, 1, 1, 6, 10, 2, 2]
_OVER_THE_CAP = {"8x10": [16, 16, 128, 1, 1, 8, 10, 2, 2],
                 "10x8": [16, 16, 128, 1, 1, 10, 8, 2, 2],
                 "9x9": [16, 16, 128, 1, 1, 9, 9, 2, 2]}


def _generate(gfx950_iim, assembler, monkeypatch, mi, trimFromTheStart=False, debug=None, **over):
    """(error code, assembly text, the trim setting of every generation pass) of a Stream-K kernel."""
    from tensilelite.Toolchain.Validators import validateToolchain
    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")

    import rocisa
    from rocisa_test_state import preserve_rocisa_kernel_state
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource

    passes = []
    generate = KernelWriterAssembly._getKernelSource

    def recorded(self, kernel):
        if trimFromTheStart:
            self._trimOperandSets = True
        passes.append(self._trimOperandSets)
        return generate(self, kernel)

    monkeypatch.setattr(KernelWriterAssembly, "_getKernelSource", recorded)
    sol = solve(gfx950_iim, assembler, mi, depth_u=128, PrefetchGlobalRead=2, StreamK=3, **over)
    assert sol.get("Valid") and sol.get("_DualPeriodMXFP8")
    assert sol["PostLoopStoreInNll"] == over.get("PostLoopStoreInNll", True)
    with preserve_rocisa_kernel_state():
        kernel = generateKernelObjectsFromSolutions([sol])[0]
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "operand_set_trim_probe"
        kernel.duplicate = False
        res = processKernelSource(KernelWriterAssembly(assembler, DebugConfig(**(debug or {}))), ri.getData(),
                                  ri.getOutputOptions(), False, kernel)
    src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    return res.err, src, passes


def _vgprs(src):
    return int(re.search(r"\.vgpr_count:\s*(\d+)", src).group(1))


@pytest.mark.parametrize("plsin", [True, False])
@pytest.mark.parametrize("tile", sorted(_OVER_THE_CAP))
def test_tiles_over_the_cap_generate_with_trimmed_operand_sets(gfx950_iim, assembler, monkeypatch, tile, plsin):
    err, src, passes = _generate(gfx950_iim, assembler, monkeypatch, _OVER_THE_CAP[tile], PostLoopStoreInNll=plsin)
    assert err == 0
    assert _vgprs(src) <= MAX_VGPR
    # 8x10 and 10x8 fit without the fused store, and are then generated once, untrimmed.
    assert passes == ([False] if not plsin and tile != "9x9" else [False, True])


@pytest.mark.parametrize("mi", [_8X8, _6X10], ids=["8x8-even-split", "6x10-uneven-split"])
def test_a_kernel_that_fits_is_generated_once_untrimmed(gfx950_iim, assembler, monkeypatch, mi):
    err, src, passes = _generate(gfx950_iim, assembler, monkeypatch, mi)
    assert err == 0
    assert passes == [False]
    if mi == _6X10:
        # Trimming would change this kernel: its B sets hold 6 and 4 tiles.
        trimmed = _generate(gfx950_iim, assembler, monkeypatch, mi, trimFromTheStart=True)[1]
        assert trimmed != src


@pytest.mark.parametrize("plsin", [True, False])
def test_the_second_pass_equals_a_single_trimmed_pass(gfx950_iim, assembler, monkeypatch, plsin):
    """Nothing of the discarded pass reaches the kernel, on the fused-store exit and on the rejection path."""
    mi = _OVER_THE_CAP["9x9"]
    err, retried, passes = _generate(gfx950_iim, assembler, monkeypatch, mi, PostLoopStoreInNll=plsin)
    assert err == 0 and passes == [False, True]
    with pytest.MonkeyPatch.context() as mp:
        err, single, passes = _generate(gfx950_iim, assembler, mp, mi, trimFromTheStart=True, PostLoopStoreInNll=plsin)
    assert err == 0 and passes == [True]
    assert retried == single


def test_the_rejection_reason_waits_for_the_trimmed_pass(gfx950_iim, assembler, monkeypatch, capsys):
    """With PrintSolutionRejectionReason a kernel the second pass fits must not be reported as rejected."""
    err, _, passes = _generate(gfx950_iim, assembler, monkeypatch, _OVER_THE_CAP["9x9"],
                               debug={"printSolutionRejectionReason": True}, PostLoopStoreInNll=False)
    assert err == 0 and passes == [False, True]
    assert "overflowed resources" not in capsys.readouterr().out
