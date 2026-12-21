################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# SPDX-License-Identifier: MIT
################################################################################
import pytest

# MatrixInstK the tile-major sweeps use, per read path. The tail loop advances
# mtBytes * MatrixInstK per pass, and that step decides which block sizes the
# search may offer.
_K_B64  = 128   # FP4 / FP8  ds_load_tr*_b64
_K_B128 = 32    # FP16       ds_load_tr16_b128
_K_B32  = 4     # FP32       ds_load_b32
_K_XF32 = 32    # XF32       ds_load_b32, MatrixInstruction [16,16,32,1]

# The sweeps are TDM, where the hardware writes LDS itself and no per-thread
# ds_write constrains the block from below.
_TDM = True


import tensilelite.SolutionStructs.LdsPadding as _L
from tensilelite.SolutionStructs.LdsPadding import (
    get_fp4_mt_config,
    get_fp8_mt_config,
    get_fp16_mt_config,
    get_fp32_mt_config,
    get_metadata_mt_config,
    get_mxs_mt_config,
)


# FP4
#   MT=32  from [16,16,128,1,1,1,1,2,2]
#   MT=64  from [16,16,128,1,1,2,2,2,2]
#   MT=128 from [16,16,128,1,1,4,4,2,2]
#   MT=256 from [16,16,128,1,1,8,8,2,2]
@pytest.mark.parametrize(
    "mt, miWaveTile, miWaveGroup, perBlock, pad",
    [
        ( 32, 1, 2,  512, 16),
        ( 64, 2, 2, 1024, 16),
        (128, 4, 2,  128, 16),
        (256, 8, 2,  512, 16),
    ],
)
def test_fp4(mt, miWaveTile, miWaveGroup, perBlock, pad):
    assert get_fp4_mt_config(mt, "perBlock", miWaveTile, miWaveGroup, _K_B64, _TDM) == perBlock
    assert get_fp4_mt_config(mt, "pad",      miWaveTile, miWaveGroup, _K_B64, _TDM) == pad


# FP8
# Yaml shapes:
#   MT=32  from [16,16,128,1,1,1,1,2,2]
#   MT=64  from [16,16,128,1,1,2,2,2,2]
#   MT=128 from [16,16,128,1,1,4,4,2,2]
#   MT=256 from [16,16,128,1,1,8,8,2,2]
@pytest.mark.parametrize(
    "mt, miWaveTile, miWaveGroup, perBlock, pad",
    [
        ( 32, 1, 2, 512, 16),
        ( 64, 2, 2, 128, 16),
        (128, 4, 2, 512, 16),
        (256, 8, 2, 512, 16),
    ],
)
def test_fp8(mt, miWaveTile, miWaveGroup, perBlock, pad):
    assert get_fp8_mt_config(mt, "perBlock", miWaveTile, miWaveGroup, _K_B64, _TDM) == perBlock
    assert get_fp8_mt_config(mt, "pad",      miWaveTile, miWaveGroup, _K_B64, _TDM) == pad


# FP16 / BF16
#   MT=16  from [16,16,32,1,1,1,1,1,1]
#   MT=32  from [16,16,32,1,1,1,1,2,2]
#   MT=64  from [16,16,32,1,1,2,2,2,2]
#   MT=256 from [16,16,32,1,1,8,8,2,2]
@pytest.mark.parametrize(
    "mt, miWaveGroup, miWaveTile, perBlock, pad",
    [
        ( 16, 1, 1,   0,  0),
        ( 32, 2, 1, 256, 16),
        ( 64, 2, 2, 256, 16),
        (256, 2, 8, 512, 16),
    ],
)
def test_fp16(mt, miWaveGroup, miWaveTile, perBlock, pad):
    assert get_fp16_mt_config(mt, "perBlock", miWaveGroup, 16, 8, miWaveTile, 1, _K_B128, _TDM) == perBlock
    assert get_fp16_mt_config(mt, "pad",      miWaveGroup, 16, 8, miWaveTile, 1, _K_B128, _TDM) == pad


# FP32
#   MT=32  from [16,16,4,1,1,1,1,2,2]
#   MT=64  from [16,16,4,1,1,2,2,2,2]
#   MT=128 from [16,16,4,1,1,4,4,2,2]
#   MT=256 from [16,16,4,1,1,8,8,2,2]
@pytest.mark.parametrize(
    "mt, vw, lrvw, miWaveGroup, miInputPerThread, miWaveTile, perBlock, pad",
    [
        ( 32, 1, 2, 2, 2, 1,  256, 16),
        ( 64, 2, 2, 2, 2, 2,  512, 32),
        (128, 4, 2, 2, 2, 4, 1024,  2),
        (256, 4, 2, 2, 2, 8,  128,  2),
    ],
)
def test_fp32(mt, vw, lrvw, miWaveGroup, miInputPerThread, miWaveTile,
              perBlock, pad):
    assert get_fp32_mt_config(mt, "perBlock", vw, lrvw, miWaveGroup,
                              miInputPerThread, miWaveTile,
                              matrixInstK=_K_B32,
                              usesTDM=_TDM,
                              xf32EmuPack=False, lrvwTile=1) == perBlock
    assert get_fp32_mt_config(mt, "pad", vw, lrvw, miWaveGroup,
                              miInputPerThread, miWaveTile,
                              matrixInstK=_K_B32,
                              usesTDM=_TDM,
                              xf32EmuPack=False, lrvwTile=1) == pad


@pytest.mark.parametrize(
    "mt, miWaveGroup, miWaveTile, componentBytes, oldBlock, perBlock, pad",
    [
        (320, 4, 5, 1280, 512, 256, 2),
        ( 96, 2, 3,  384, 256, 128, 4),
    ],
)
def test_fp32_wave_separated_tdm_component_phase(
        mt, miWaveGroup, miWaveTile, componentBytes, oldBlock, perBlock, pad):
    kwargs = {"tdmComponentBytes": componentBytes, "tdmNumComponents": 4}
    assert get_fp32_mt_config(
        mt, "perBlock", 1, 2, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1) == perBlock
    assert get_fp32_mt_config(
        mt, "pad", 1, 2, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1) == pad
    assert oldBlock not in _L.get_fp32_valid_blocks(
        mt, 1, 2, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1)


@pytest.mark.parametrize(
    "mt, miWaveGroup, miWaveTile, componentBytes, numComponents, "
    "oldBlock, perBlock, pad",
    [
        # NN: A is tile-major.
        ( 48, 1, 3,  3072, 2,  256, 128, 4),
        (320, 4, 5, 10240, 4, 1024, 512, 4),
        # TT: B is tile-major.
        (192, 4, 3, 12288, 2, 1024, 512, 6),
        ( 96, 2, 3,  3072, 4,  512, 256, 6),
    ],
)
def test_fp32_tile_major_tail_padding_phase(
        mt, miWaveGroup, miWaveTile, componentBytes, numComponents,
        oldBlock, perBlock, pad):
    """LRVW=4 main and MIInputPerThread=2 tail must both be valid."""
    kwargs = {
        "tdmComponentBytes": componentBytes,
        "tdmNumComponents": numComponents,
    }
    assert get_fp32_mt_config(
        mt, "perBlock", 1, 4, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1) == perBlock
    assert get_fp32_mt_config(
        mt, "pad", 1, 4, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1) == pad
    assert oldBlock not in _L.get_fp32_valid_blocks(
        mt, 1, 4, miWaveGroup, 2, miWaveTile, _K_B32, _TDM,
        False, **kwargs, lrvwTile=1)


def test_fp32_tile_major_main_and_tail_bases_match_codegen():
    """LraTileAssignment uses LRVW in main and MIInputPerThread in tail."""
    main, tail = _L._fp32_shapes(
        48, 1, 4, 1, 2, 3, _K_B32, _TDM, False, lrvwTile=1)
    assert main.rawAddrs[16] == 48 * 4 * 4
    assert tail.rawAddrs[16] == 48 * 2 * 4


def test_fp32_tile_major_instruction_offsets_match_codegen():
    """Model every rIdx/eIdx/vIdx emitted by the standard FP32 path."""
    assert _L._build_fp32_instOffs(
        48, 1, 4, 2, 3, 1, False, lrvwTile=1) == (
            0, 64, 128, 192, 256, 320)


def test_xf32_tile_major_rejects_incompatible_read_width():
    with pytest.raises(ValueError, match="VectorWidth 2 is not divisible by lrvwTile 4"):
        _L._build_fp32_instOffs(128, 2, 4, 16, 4, 2, xf32EmuPack=True, lrvwTile=4)


# XF32 (xf32EmuPack=True)
#   MT=32  from [16,16,32,1,1,1,1,2,2]
#   MT=64  from [16,16,32,1,1,2,2,2,2]
#   MT=128 from [16,16,32,1,1,4,4,2,2]
#   MT=256 from [16,16,32,1,1,8,8,2,2]   (solver rejects: VGPR > 1024)
@pytest.mark.parametrize(
    "mt, vw, lrvw, miWaveGroup, miInputPerThread, miWaveTile, perBlock, pad",
    [
        ( 32, 1, 4, 2, 16, 1,  512, 16),
        ( 64, 2, 4, 2, 16, 2, 1024, 32),
        (128, 2, 4, 2, 16, 4, 1024, 16),
        (128, 4, 4, 2, 16, 4,    0,  0),
    ],
)
def test_xf32(mt, vw, lrvw, miWaveGroup, miInputPerThread, miWaveTile,
              perBlock, pad):
    assert get_fp32_mt_config(mt, "perBlock", vw, lrvw, miWaveGroup,
                              miInputPerThread, miWaveTile,
                              matrixInstK=_K_XF32,
                              usesTDM=_TDM,
                              xf32EmuPack=True, lrvwTile=vw) == perBlock
    assert get_fp32_mt_config(mt, "pad", vw, lrvw, miWaveGroup,
                              miInputPerThread, miWaveTile,
                              matrixInstK=_K_XF32,
                              usesTDM=_TDM,
                              xf32EmuPack=True, lrvwTile=vw) == pad


@pytest.mark.parametrize("lrvwTile", [2, 4])
@pytest.mark.parametrize("entry", ["config", "valid_blocks"])
def test_native_fp32_padding_rejects_unvalidated_tile_width(lrvwTile, entry):
    kwargs = dict(mt=128, vw=4, lrvw=2, miWaveGroup=2,
                  miInputPerThread=2, miWaveTile=4, matrixInstK=4,
                  usesTDM=True, xf32EmuPack=False, lrvwTile=lrvwTile)
    with pytest.raises(RuntimeError, match="native FP32.*lrvwTile=1.*LdsPadding.py"):
        if entry == "config":
            get_fp32_mt_config(key="pad", **kwargs)
        else:
            _L.get_fp32_valid_blocks(**kwargs)


@pytest.fixture
def fp32_lds_kernel(assembler, gfx1250_iim):
    import copy
    from codegen_harness import _init_rocisa_for, _prepare_kernel
    from config_harness import _isolated_globals_with_isa
    from tensilelite.Common.GlobalParameters import defaultSolution
    from tensilelite.Common.Types import DebugConfig, IsaVersion
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Problem import ProblemType
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    def make(*, xf32=False, vw=4, waveTile=(4, 4), pad=-1, block=-1):
        isa = IsaVersion(12, 5, 0)
        mi = [16, 16, 32 if xf32 else 4, 1, 1, *waveTile, 2, 2]
        problem = dict(OperationType="GEMM", DataType="S", DestDataType="S",
                       ComputeDataType="S", F32XdlMathOp="X" if xf32 else "S",
                       TransposeA=False, TransposeB=True, Batched=True)
        problem = ProblemType(problem, False).state
        params = copy.deepcopy(defaultSolution)
        params.update(ProblemType=problem, ISA=isa, MatrixInstruction=mi,
                      KernelLanguage="Assembly", WavefrontSize=32, DepthU=64,
                      TDMInst=3, TransposeLDS=-1, SourceSwap=True,
                      VectorWidthA=vw, VectorWidthB=vw, LocalReadVectorWidth=-1,
                      GlobalReadVectorWidthA=1, GlobalReadVectorWidthB=1,
                      LdsPadA=pad, LdsPadB=pad,
                      LdsBlockSizePerPadA=block, LdsBlockSizePerPadB=block,
                      PrefetchGlobalRead=2, PrefetchLocalRead=1,
                      ScheduleIterAlg=4, StaggerU=0, GlobalSplitU=1)
        params.update({"1LDSBuffer": 0})
        params.update(matrixInstructionToMIParameters(
            mi, isa, 32, problem, params["WorkGroup"], gfx1250_iim, True))
        solution = Solution(params, False, True, False, assembler, gfx1250_iim)
        assert solution["Valid"]
        kernel, = generateKernelObjectsFromSolutions([solution])
        _init_rocisa_for(kernel)
        _prepare_kernel(kernel)
        writer = KernelWriterAssembly(assembler, DebugConfig())
        tPA, tPB = {}, {}
        writer._initKernel(kernel, tPA, tPB)
        return writer, kernel, {"A": tPA, "B": tPB}

    with _isolated_globals_with_isa(gfx1250_iim):
        yield make


@pytest.mark.parametrize(
    "xf32, waveTile, vw, expectedPadding",
    [
        pytest.param(False, (1, 1), 1, ((256, 16), (256, 16)), id="fp32-mt32-vw1"),
        pytest.param(False, (2, 2), 2, ((512, 32), (512, 32)), id="fp32-mt64-vw2"),
        pytest.param(False, (4, 4), 1, ((1024, 16), (1024, 16)), id="fp32-mt128-vw1"),
        pytest.param(False, (4, 4), 2, ((1024, 32), (1024, 32)), id="fp32-mt128-vw2"),
        pytest.param(False, (4, 4), 4, ((1024, 2), (1024, 2)), id="fp32-mt128-vw4"),
        pytest.param(False, (8, 4), 4, ((128, 2), (1024, 2)), id="fp32-mt256x128-vw4"),
        pytest.param(True, (1, 1), 1, ((512, 16), (512, 16)), id="xf32-mt32-vw1"),
        pytest.param(True, (2, 2), 2, ((1024, 32), (1024, 32)), id="xf32-mt64-vw2"),
        pytest.param(True, (4, 4), 1, ((1024, 8), (1024, 8)), id="xf32-mt128-vw1"),
        pytest.param(True, (4, 4), 2, ((1024, 16), (1024, 16)), id="xf32-mt128-vw2"),
        pytest.param(True, (4, 4), 4, ((0, 0), (0, 0)), id="xf32-mt128-vw4"),
    ],
)
def test_fp32_padding_supported_codegen_widths(
        fp32_lds_kernel, assembler, xf32, waveTile, vw, expectedPadding):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    writer, kernel, tensors = fp32_lds_kernel(xf32=xf32, vw=vw, waveTile=waveTile)
    expected = vw if xf32 else 1
    assert kernel["UseF32XEmulation"] == xf32
    assert (kernel["MacroTile0"], kernel["MacroTile1"]) == tuple(32 * wt for wt in waveTile)
    for (tc, tensor), padding in zip(tensors.items(), expectedPadding):
        assert kernel[f"enableTDM{tc}"]
        assert not kernel[f"UnrollMajorLDS{tc}"]
        assert kernel[f"VectorWidth{tc}"] == vw
        assert kernel[f"MIInputPerThread{tc}"] == (16 if xf32 else 2)
        assert kernel[f"LocalReadVectorWidth{tc}"] == (4 if xf32 else 2)
        assert (kernel[f"LdsBlockSizePerPad{tc}"], kernel[f"LdsPad{tc}"]) == padding
        assert getattr(writer.states, f"lrvwTile{tc}") == expected
        assert tensor["localReadInstruction"].inst.__name__ == f"DSLoadB{32 * expected}"

    kernel.duplicate = False
    _, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()), kernel)
    assert error == 0
    assert f"ds_load_b{32 * expected} " in source


@pytest.mark.parametrize("lrvwTile", [2, 4])
def test_native_fp32_solution_rejects_widened_read_policy(
        fp32_lds_kernel, monkeypatch, lrvwTile):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    monkeypatch.setattr(solution_module, "effective_lrvw_tile", lambda **kwargs: lrvwTile)
    with pytest.raises(RuntimeError, match="native FP32.*lrvwTile=1.*LdsPadding.py"):
        fp32_lds_kernel()


@pytest.mark.parametrize("lrvwTile", [2, 4])
def test_native_fp32_codegen_rejects_matching_wide_instruction(
        fp32_lds_kernel, lrvwTile):
    writer, kernel, tensors = fp32_lds_kernel()
    for tc, tensor in tensors.items():
        assert kernel[f"LdsPad{tc}"] > 0
        setattr(writer.states, f"lrvwTile{tc}", lrvwTile)
        with pytest.raises(RuntimeError, match="native FP32.*lrvwTile=1.*LdsPadding.py"):
            writer.initLocalReadMemoryInstruction(
                writer.memoryInstructions, kernel, tensor, writer.states.bpr)
        actual = tensor["localReadInstruction"]
        assert actual.inst.__name__ == f"DSLoadB{32 * lrvwTile}", tc
        assert actual.blockWidth == lrvwTile, tc


@pytest.mark.parametrize("lrvwTile", [2, 4])
@pytest.mark.parametrize("block", [-1, 0])
def test_native_fp32_zero_padding_allows_matching_wide_instruction(
        fp32_lds_kernel, monkeypatch, lrvwTile, block):
    import importlib
    solution_module = importlib.import_module("tensilelite.SolutionStructs.Solution")
    monkeypatch.setattr(solution_module, "effective_lrvw_tile", lambda **kwargs: lrvwTile)
    writer, kernel, tensors = fp32_lds_kernel(pad=0, block=block)
    for tc, tensor in tensors.items():
        assert kernel[f"LdsPad{tc}"] == 0
        assert kernel[f"LdsBlockSizePerPad{tc}"] == 0
        setattr(writer.states, f"lrvwTile{tc}", lrvwTile)
        writer.initLocalReadMemoryInstruction(
            writer.memoryInstructions, kernel, tensor, writer.states.bpr)
        actual = tensor["localReadInstruction"]
        assert actual.inst.__name__ == f"DSLoadB{32 * lrvwTile}", tc
        assert actual.blockWidth == lrvwTile, tc


def test_zero_padding_still_rejects_instruction_width_mismatch(
        fp32_lds_kernel, monkeypatch):
    writer, kernel, tensors = fp32_lds_kernel(pad=0)
    b32_index = next(i for i, instruction in enumerate(writer.memoryInstructions["LocalRead"])
                     if instruction.inst.__name__ == "DSLoadB32")
    monkeypatch.setattr(writer, "selectMemoryInstruction", lambda *args: b32_index)
    for tc, tensor in tensors.items():
        setattr(writer.states, f"lrvwTile{tc}", 4)
        with pytest.raises(RuntimeError, match=f"FP32 LDS padding/read instruction mismatch for {tc}"):
            writer.initLocalReadMemoryInstruction(
                writer.memoryInstructions, kernel, tensor, writer.states.bpr)


# MX
@pytest.mark.parametrize(
    "mxBlock, vw, perBlock, pad",
    [
        (32,  8, 256, 16),  # mxBlock=32: needs vw multiple of 8
        (16,  4, 256, 16),  # mxBlock=16: needs vw multiple of 4
        (32,  4,   0,  0),  # d/16 odd -> no padding
        (32,  1,   0,  0),  # vw < 4 -> no padding
        (16,  1,   0,  0),  # vw < 4 -> no padding
    ],
)
def test_mxs(mxBlock, vw, perBlock, pad):
    assert get_mxs_mt_config(128, mxBlock, vw, "perBlock") == perBlock
    assert get_mxs_mt_config(128, mxBlock, vw, "pad")      == pad


@pytest.mark.parametrize("matrixInstK", [0, -1, -64])
def test_mxs_rejects_non_positive_matrix_inst_k(matrixInstK):
    assert get_mxs_mt_config(matrixInstK, 32, 8, "perBlock") == 0
    assert get_mxs_mt_config(matrixInstK, 32, 8, "pad")      == 0


# Every public entry point must return a pad whose byte size is an even number
# of dwords. Odd-dword padding puts the gfx1250 LDS hardware in a state that is
# not understood, so it is never emitted.
_WAVE_GROUPS = (1, 2, 4)
_WAVE_TILES = tuple(range(1, 21))


def _pad_bytes_x2(pad, bpeDS):
    """Pad size in half-bytes, so FP4 (bpeDS 0.5) stays an exact integer."""
    return int(round(pad * bpeDS * 2))


def test_fp4_pad_is_even_dwords():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            pad = get_fp4_mt_config(mt, "pad", wt, wg, _K_B64, _TDM)
            assert _pad_bytes_x2(pad, 0.5) % 16 == 0, (mt, wt, wg, pad)


def test_fp8_pad_is_even_dwords():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            pad = get_fp8_mt_config(mt, "pad", wt, wg, _K_B64, _TDM)
            assert _pad_bytes_x2(pad, 1.0) % 16 == 0, (mt, wt, wg, pad)


def test_fp16_pad_is_even_dwords():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            pad = get_fp16_mt_config(mt, "pad", wg, 16, 8, wt, 1, _K_B128, _TDM)
            assert _pad_bytes_x2(pad, 2.0) % 16 == 0, (mt, wt, wg, pad)


def test_fp32_pad_is_even_dwords():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for vw in (1, 2, 4):
                if wt % vw:
                    continue
                pad = get_fp32_mt_config(mt, "pad", vw, 2, wg, 2, wt, _K_B32, _TDM, lrvwTile=1)
                assert _pad_bytes_x2(pad, 4.0) % 16 == 0, (mt, wt, wg, vw, pad)


def test_even_dword_filter_rejects_an_odd_dword_pad():
    assert _L._even_dword_only({"perBlock": 64, "pad": 1}, 4.0) == {
        "perBlock": 0,
        "pad": 0,
    }
    assert _L._even_dword_only({"perBlock": 64, "pad": 2}, 4.0) == {
        "perBlock": 64,
        "pad": 2,
    }


def test_fp32_search_without_a_candidate_uses_no_padding(monkeypatch):
    _L._compute_fp32_config.cache_clear()
    monkeypatch.setattr(_L, "_search_padding", lambda *_args, **_kwargs: None)
    assert _L._compute_fp32_config(32, 1, 2, 2, 2, 1, _K_B32, _TDM, lrvwTile=1) == {
        "perBlock": 0,
        "pad": 0,
    }
    _L._compute_fp32_config.cache_clear()


def test_metadata_pad_is_even_dwords():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            pad = get_metadata_mt_config(mt, "pad", wt, wg, 16, 64, _K_B64, _TDM)
            assert _pad_bytes_x2(pad, 1.0) % 16 == 0, (mt, wt, wg, pad)


def test_mxs_pad_is_even_dwords():
    for matrixInstK in (32, 64, 128):
        for mxBlock in (16, 32):
            for vw in (1, 2, 4, 8):
                pad = get_mxs_mt_config(matrixInstK, mxBlock, vw, "pad")
                assert _pad_bytes_x2(pad, 1.0) % 16 == 0, (matrixInstK, mxBlock, vw, pad)


def test_max_threads_per_bank_counts_each_bank_a_thread_touches():
    # Two threads, 2 banks each, starting at byte 0 and byte 4: banks
    # {0,1} and {1,2}. Bank 1 carries two threads.
    assert _L._max_threads_per_bank([0, 4], 2) == 2
    # Same two threads 8 bytes apart: banks {0,1} and {2,3}, no sharing.
    assert _L._max_threads_per_bank([0, 8], 2) == 1


def test_even_dword_only_rejects_an_odd_dword_pad():
    cfg = {"perBlock": 256, "pad": 4}

    assert _L._even_dword_only(cfg, 1.0) == {"perBlock": 0, "pad": 0}


@pytest.mark.parametrize("banksPerThread", [3, 5, 6])
def test_wave_costs_rejects_a_width_that_does_not_divide_the_banks(banksPerThread):
    # The aligned shortcut counts start banks only, which undercounts when a
    # group of banks wraps around the last bank.
    with pytest.raises(AssertionError):
        _L._wave_costs([0, 4 * banksPerThread], 0, 0, [0], [0], banksPerThread)


def test_search_padding_stops_when_no_cost_floor_exists():
    candidates_seen = []

    def costFn(candidate):
        candidates_seen.append(candidate)
        return None

    assert _L._search_padding([16, 32], 8, lambda: None, costFn) is None
    assert candidates_seen == [(0, 0)]


def test_fp32_config_falls_back_when_search_finds_no_legal_candidate(monkeypatch):
    monkeypatch.setattr(_L, "_search_padding", lambda *args: None)
    _L._compute_fp32_config.cache_clear()
    try:
        config = _L._compute_fp32_config(32, 1, 2, 1, 2, 2, _K_B32, _TDM, lrvwTile=1)
    finally:
        _L._compute_fp32_config.cache_clear()

    assert config == {"perBlock": 0, "pad": 0}


def test_xf32_config_rejects_misaligned_read_offsets():
    shape = _L._fp32_shape(
        33, 2, 4, 1, 16, 2, _K_XF32, _TDM, xf32EmuPack=True, lrvwTile=2)
    assert shape.instOffs[1] == 132
    assert _L._fp32_wave_costs(
        shape.rawAddrs, 0, 0, shape.wOffsets, shape.instOffs, lrvwTile=2) is None
    assert _L._compute_fp32_config(
        33, 2, 4, 1, 16, 2, _K_XF32, _TDM, xf32EmuPack=True, lrvwTile=2) == {
            "perBlock": 0, "pad": 0}


def test_no_block_carry_detects_a_carrying_pair():
    # base 256 and instOffs 256, B=512: (256 % 512) + (256 % 512) == 512,
    # which is not less than B, so the pair carries and the base/instOffs
    # padded independently disagrees with padding the combined offset.
    assert _L._no_block_carry([256], [256], 512) is False
    # Same base and instOffs at B=1024: (256 % 1024) + (256 % 1024) == 512,
    # which is less than B, so the pair does not carry.
    assert _L._no_block_carry([256], [256], 1024) is True


def test_b64_wave_costs_counts_two_banks_per_thread():
    # 32 threads, 8 bytes apart, no padding: each thread owns 2 banks and all
    # 64 bank slots are distinct, so the cost is 1.
    addrs = [8 * i for i in range(32)]
    assert _L._b64_wave_costs(addrs, 0, 0, (0,), (0,)) == [1]
    # Every thread 256 bytes apart lands on the same pair of banks.
    addrs = [256 * i for i in range(32)]
    assert _L._b64_wave_costs(addrs, 0, 0, (0,), (0,)) == [32]


def test_b64_wave_costs_rejects_addresses_below_8_byte_alignment():
    # The cost model describes a wave the hardware takes in one batch, which
    # it only does when every address is 8-byte aligned.
    assert _L._b64_wave_costs([4] * 32, 256, 8, (0,), (0,)) is None


def test_b64_config_is_legal_over_the_reachable_shapes():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for getter, bpeDS in ((get_fp8_mt_config, 1.0), (get_fp4_mt_config, 0.5)):
                perBlock = getter(mt, "perBlock", wt, wg, _K_B64, _TDM)
                pad = getter(mt, "pad", wt, wg, _K_B64, _TDM)
                if perBlock == 0:
                    assert pad == 0, (mt, wt, wg, pad)
                    continue
                assert perBlock in _L._LDS_PAD_BLOCK_BYTES, (mt, wt, wg, perBlock)
                padBytes = int(round(pad * bpeDS))
                assert padBytes % 8 == 0, (mt, wt, wg, padBytes)
                assert 0 < padBytes <= _L._LDS_MAX_PAD_BYTES, (mt, wt, wg, padBytes)


def test_b128_wave_costs_pads_the_instruction_offset_on_its_own():
    # Instruction offset 16 is not a multiple of the block size, so padding it
    # on its own is not the same as padding it together with the base address.
    # Padded on its own it is added as a constant and every bank stays
    # distinct, giving cost 1. Folded into the base it would push two threads
    # onto one bank, giving cost 2, so this value pins the address expression.
    half = _L._b128_base_addrs_fp16(16)
    assert _L._b128_wave_costs(half, 256, 16, (0,), (16,)) == [1]


def test_b128_wave_costs_rejects_addresses_below_16_byte_alignment():
    half = [0, 16, 32, 48, 64, 80, 96, 112]
    # P = 8 breaks 16-byte alignment for every address past the first block.
    assert _L._b128_wave_costs(half, 16, 8, (0,), (0,)) is None


def test_fp16_config_is_legal_over_the_reachable_shapes():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for mipt, lrvw in ((16, 8), (16, 16), (32, 8)):
                perBlock = get_fp16_mt_config(mt, "perBlock", wg, mipt, lrvw, wt, 1, _K_B128, _TDM)
                pad = get_fp16_mt_config(mt, "pad", wg, mipt, lrvw, wt, 1, _K_B128, _TDM)
                if perBlock == 0:
                    assert pad == 0, (mt, wt, wg, pad)
                    continue
                assert perBlock in _L._LDS_PAD_BLOCK_BYTES, (mt, wt, wg, perBlock)
                padBytes = pad * 2
                assert padBytes % 8 == 0, (mt, wt, wg, padBytes)
                assert 0 < padBytes <= _L._LDS_MAX_PAD_BYTES, (mt, wt, wg, padBytes)


def test_b32_wave_costs_counts_one_bank_per_thread():
    # 32 threads, 4 bytes apart, no padding: banks 0..31, all distinct.
    raw = [4 * i for i in range(32)]
    assert _L._fp32_wave_costs(raw, 0, 0, (0,), (0,), lrvwTile=1) == [1]
    # Every thread 256 bytes apart lands on bank 0.
    raw = [256 * i for i in range(32)]
    assert _L._fp32_wave_costs(raw, 0, 0, (0,), (0,), lrvwTile=1) == [32]


def test_b32_wave_costs_rejects_addresses_below_dword_alignment():
    assert _L._fp32_wave_costs([1] * 32, 0, 0, (0,), (0,), lrvwTile=1) is None


def test_ordinary_b128_wave_costs_sum_both_service_groups():
    lower = [16 * (i % 8) + 256 * (i // 8) for i in range(16)]
    upper = [128 + 16 * (i % 6) + 256 * (i // 6) for i in range(16)]
    assert _L._fp32_wave_costs(
        lower + upper, 0, 0, (0,), (0,), lrvwTile=4) == [5]


def test_fp32_config_is_legal_over_the_reachable_shapes():
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for vw in (1, 2, 4):
                if wt % vw:
                    continue
                perBlock = get_fp32_mt_config(mt, "perBlock", vw, 2, wg, 2, wt, _K_B32, _TDM, lrvwTile=1)
                pad = get_fp32_mt_config(mt, "pad", vw, 2, wg, 2, wt, _K_B32, _TDM, lrvwTile=1)
                if perBlock == 0:
                    assert pad == 0, (mt, wt, wg, vw, pad)
                    continue
                assert perBlock in _L._LDS_PAD_BLOCK_BYTES, (mt, wt, wg, vw, perBlock)
                padBytes = pad * 4
                assert padBytes % 8 == 0, (mt, wt, wg, vw, padBytes)
                assert 0 < padBytes <= _L._LDS_MAX_PAD_BYTES, (mt, wt, wg, vw, padBytes)


def test_pick_best_ranks_cost_over_overhead():
    # A candidate with lower cost but higher LDS overhead (P / B) must win
    # over one with higher cost but lower overhead. If the key tuple were
    # ever reordered so overhead came before cost, this would flip.
    high_cost_low_overhead = (64, 8)
    low_cost_high_overhead = (16, 8)
    candidates = [high_cost_low_overhead, low_cost_high_overhead]

    def costFn(cand):
        return [5] if cand == high_cost_low_overhead else [1]

    assert _L._pick_best(candidates, costFn) == low_cost_high_overhead


def test_valid_blocks_divide_the_tail_loop_step():
    # The tail loop advances the local read address by one compile-time
    # constant per pass. How much padding a step of incBytes skips is the
    # same from every starting offset only when the block divides incBytes,
    # so a block that does not is never offered.
    for incBytes in (256, 768, 1024, 2048, 192):
        blocks = _L._valid_blocks(incBytes, readBases=(0,), readOffs=(0,),
                                  writeMinBytes=0, writeRowBytes=0)
        for b in blocks:
            assert incBytes % b == 0, (incBytes, b)
        for b in _L._LDS_PAD_BLOCK_BYTES:
            if incBytes % b:
                assert b not in blocks, (incBytes, b)


def test_valid_blocks_preserve_wave_separated_tdm_component_phase():
    blocks = _L._valid_blocks(
        5120, readBases=(0,), readOffs=(0,), writeMinBytes=0,
        writeRowBytes=0, tdmComponentBytes=1280, tdmNumComponents=4)
    assert 256 in blocks
    assert 512 not in blocks

    # A non-aligned component is still safe when it ends before the next
    # tensor-relative block boundary, so the exact check keeps this case.
    blocks = _L._valid_blocks(
        512, readBases=(0,), readOffs=(0,), writeMinBytes=0,
        writeRowBytes=0, tdmComponentBytes=64, tdmNumComponents=4)
    assert 512 in blocks


def test_chosen_block_divides_the_tail_loop_step():
    # Same property, but on what the entry points actually return.
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for getter, bpeDS, k in ((get_fp8_mt_config, 1.0, _K_B64),
                                     (get_fp4_mt_config, 0.5, _K_B64)):
                perBlock = getter(mt, "perBlock", wt, wg, k, _TDM)
                if perBlock:
                    assert int(mt * bpeDS) * k % perBlock == 0, (mt, wt, wg, perBlock)
            perBlock = get_fp16_mt_config(mt, "perBlock", wg, 16, 8, wt, 1,
                                          _K_B128, _TDM)
            if perBlock:
                assert mt * 2 * _K_B128 % perBlock == 0, (mt, wt, wg, perBlock)
            for vw in (1, 2, 4):
                if wt % vw:
                    continue
                perBlock = get_fp32_mt_config(mt, "perBlock", vw, 2, wg, 2, wt, _K_B32, _TDM, lrvwTile=1)
                if perBlock:
                    assert mt * 4 * _K_B32 % perBlock == 0, (mt, wt, wg, vw, perBlock)


def test_chosen_block_is_one_the_validator_accepts():
    # The search picks from _valid_blocks_for and Solution.py holds a
    # hand-written block to the same list. If the two ever read different
    # shapes, a config the solver produced would be rejected as unusable.
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for tdm in (True, False):
                for getter, blocksFn, args in (
                        (get_fp8_mt_config, _L.get_fp8_valid_blocks, (wt, wg, _K_B64, tdm)),
                        (get_fp4_mt_config, _L.get_fp4_valid_blocks, (wt, wg, _K_B64, tdm))):
                    perBlock = getter(mt, "perBlock", *args)
                    if perBlock:
                        assert perBlock in blocksFn(mt, *args), (mt, wt, wg, tdm, perBlock)

                perBlock = get_fp16_mt_config(mt, "perBlock", wg, 16, 8, wt, 1, _K_B128, tdm)
                if perBlock:
                    assert perBlock in _L.get_fp16_valid_blocks(
                        mt, wg, 16, 8, wt, 1, _K_B128, tdm), (mt, wt, wg, tdm, perBlock)

                for vw in (1, 2, 4):
                    if wt % vw:
                        continue
                    perBlock = get_fp32_mt_config(mt, "perBlock", vw, 2, wg, 2, wt, _K_B32, tdm, lrvwTile=1)
                    if perBlock:
                        assert perBlock in _L.get_fp32_valid_blocks(
                            mt, vw, 2, wg, 2, wt, _K_B32, tdm, lrvwTile=1), (mt, wt, wg, vw, tdm, perBlock)


def test_chosen_pad_and_block_are_a_legal_pair():
    # A pad shifts every address past the first block, so it has to carry the
    # load's own alignment: 16 bytes for ds_load_tr16_b128, 8 for the rest.
    # Checking pad and block apart misses a pair that breaks it.
    for wg in _WAVE_GROUPS:
        for wt in _WAVE_TILES:
            mt = 16 * wt * wg
            for tdm in (True, False):
                sh = _L._fp16_shape(mt, wg, 16, 8, wt, 1, _K_B128, tdm)
                block = get_fp16_mt_config(mt, "perBlock", wg, 16, 8, wt, 1, _K_B128, tdm)
                pad = get_fp16_mt_config(mt, "pad", wg, 16, 8, wt, 1, _K_B128, tdm) * 2
                assert _L._b128_wave_costs(sh.rawAddrs, block, pad,
                                           sh.wOffsets, sh.instOffs) is not None, \
                    (mt, wt, wg, tdm, block, pad)

                sh = _L._fp8_shape(mt, wt, wg, _K_B64, tdm)
                block = get_fp8_mt_config(mt, "perBlock", wt, wg, _K_B64, tdm)
                pad = get_fp8_mt_config(mt, "pad", wt, wg, _K_B64, tdm)
                assert _L._b64_wave_costs(sh.rawAddrs, block, pad,
                                          sh.instOffs, sh.wOffsets) is not None, \
                    (mt, wt, wg, tdm, block, pad)


def test_a_pad_below_the_load_alignment_is_illegal():
    # 8 bytes is an even number of dwords, so the even-dword rule lets it
    # through, but ds_load_tr16_b128 needs 16.
    sh = _L._fp16_shape(128, 2, 16, 8, 4, 1, _K_B128, True)
    assert _L._b128_wave_costs(sh.rawAddrs, 256, 8, sh.wOffsets, sh.instOffs) is None
    assert _L._b128_wave_costs(sh.rawAddrs, 256, 16, sh.wOffsets, sh.instOffs) is not None


def _reference_wave_costs(rawAddrs, B, P, wOffsets, instOffs, banksPerThread):
    """_wave_costs by the definition: count every instruction, check every address."""
    align = 4 * banksPerThread

    def pad(x):
        return x + (x // B) * P if B else x

    perWave = []
    for wOff in wOffsets:
        base = [pad(a + wOff) for a in rawAddrs]
        total = 0
        for instOff in instOffs:
            addrs = [a + pad(instOff) for a in base]
            if any(a % align for a in addrs):
                return None
            total += _L._max_threads_per_bank(addrs, banksPerThread)
        perWave.append(total)
    return perWave


@pytest.mark.parametrize("banksPerThread", [1, 2, 4])
def test_wave_costs_match_counting_every_instruction(banksPerThread):
    # Aligned, cancelling, arbitrary and offset-only inputs, with empty lists.
    import random
    rng = random.Random(banksPerThread)
    align = 4 * banksPerThread
    for case in range(800):
        mode = ("aligned", "cancelling", "arbitrary", "offset only")[case % 4]
        B = rng.choice((0, 16, 32, 64, 256, 1024))
        P = rng.choice((0, 8, 16, 32, 64))
        rawAddrs = [align * rng.randrange(0, 256) for _ in range(rng.choice((4, 16, 32)))]
        wOffsets = tuple(align * rng.randrange(0, 16) for _ in range(rng.choice((0, 1, 3))))
        instOffs = tuple(align * rng.randrange(0, 256) for _ in range(rng.choice((0, 1, 4))))
        if mode == "cancelling":
            # Misaligned base + misaligned offset = aligned address.
            B, P = 0, 0
            shift = rng.randrange(1, align) if align > 1 else 0
            rawAddrs = [a + shift for a in rawAddrs]
            instOffs = tuple(i + align - shift for i in instOffs)
        elif mode == "arbitrary":
            rawAddrs = [a + rng.randrange(0, align) for a in rawAddrs]
            instOffs = tuple(i + rng.randrange(0, align) for i in instOffs)
            P = rng.choice((0, 4, 8, 16, 32))
        elif mode == "offset only":
            # Aligned bases, misaligned offset.
            instOffs = tuple(i + rng.randrange(1, align) for i in instOffs)
        assert (_L._wave_costs(rawAddrs, B, P, wOffsets, instOffs, banksPerThread)
                == _reference_wave_costs(rawAddrs, B, P, wOffsets, instOffs,
                                         banksPerThread)), \
            (mode, banksPerThread, B, P, wOffsets, instOffs)


def test_wave_costs_misaligned_base_and_offset_that_cancel_are_accepted():
    # Base 4 and offset 4 are misaligned alone but add up to 8.
    assert _L._wave_costs([4] * 8, 0, 0, (0,), (4,), 2) == [8]
    assert _reference_wave_costs([4] * 8, 0, 0, (0,), (4,), 2) == [8]
