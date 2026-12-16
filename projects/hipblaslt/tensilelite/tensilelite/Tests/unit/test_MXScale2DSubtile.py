# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of the gfx950 subtile 2D A scale (MXBlockA [32, 32]).

One e8m0 scale covers 32 rows x 32 K. The LR subtile still spans one 32-row group x 256 K, but
holds its 8 scales in 8 bytes that the host interleaves by MFMA K step: [S0,S4,S1,S5,S2,S6,S3,S7].
The DTL loads aligned dwords and one aligned ds_read_u16 per lane and group leaves the lane's scale
dword [s(step 0), s(step 1), 0, 0] in its register, with no permute.
"""

import contextlib
import functools
import pathlib
import re
from types import SimpleNamespace

import pytest
import yaml

from config_harness import (
    benchmark_problem_fingerprints, emit_kernels_from_config, solutions_from_config,
)
from rocisa.code import Module
from rocisa.instruction import BufferLoadB128, BufferLoadB32, DSLoadB32, DSLoadU16

from tensilelite.Common.MxScaleLayout import (
    isMx2DSubtileScale, isMxScaleLimitTracked, mxHostScaleRowsPerGroup,
)
from tensilelite.Components.Subtile.Kernel import (
    MXSA_B8, MXSA_B8_2D, MXSB_B8, _emitMultiDUTailSrdRewind, selectMXScaleGeometry,
)
from tensilelite.Components.Subtile.SubtileScaleEmit import (
    emitScaleDsRead, emitScaleDtlLoad, emitScaleGRPtrUpdate, scaleOpSel, scalePhaseShiftBits,
)
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Solution import _validateMX2DFreeTile

pytestmark = pytest.mark.unit

_GFX950 = (9, 5, 0)


def _kernel(freeA=32, isa=_GFX950, subtile=True, dualPeriod=False):
    kernel = {
        "UseSubtileImpl": subtile,
        "ISA": isa,
        "ProblemType": {"MXBlockFreeA": freeA, "MXBlockFreeB": 1},
    }
    if dualPeriod:
        kernel["_DualPeriodMXFP8"] = True
    return kernel


def _tileInfo(is2D, scaleMode=None):
    """Stub with the TileInfo fields the scale emitters read."""
    return SimpleNamespace(
        tc="MXSA",
        scaleRowsPerGroup=1 if is2D else 32,
        sharedVgprGROffset=[3],
        mmaTileShape=(16, 4),
        bpe=1,
        lrSubtileShape=(2, 2),
        scaleMode=scaleMode,
    )


# ===========================================================================
# Helpers
# ===========================================================================
class TestHelpers:
    def test_2d_requires_gfx950_subtile_and_32_rows(self):
        assert isMx2DSubtileScale(_kernel(), "MXSA")
        assert not isMx2DSubtileScale(_kernel(freeA=1), "MXSA")
        assert not isMx2DSubtileScale(_kernel(subtile=False), "MXSA")
        assert not isMx2DSubtileScale(_kernel(isa=(9, 4, 2)), "MXSA")

    def test_2d_is_a_only(self):
        kernel = _kernel()
        kernel["ProblemType"]["MXBlockFreeB"] = 32
        assert not isMx2DSubtileScale(kernel, "MXSB")
        assert not isMx2DSubtileScale(kernel, "A")

    def test_helpers_tolerate_a_minimal_state(self):
        assert not isMx2DSubtileScale({}, "MXSA")
        assert not isMxScaleLimitTracked({}, "MXSA")
        assert mxHostScaleRowsPerGroup({}, "MXSA") == 32

    def test_rows_per_group(self):
        assert mxHostScaleRowsPerGroup(_kernel(), "MXSA") == 1
        assert mxHostScaleRowsPerGroup(_kernel(freeA=1), "MXSA") == 32

    def test_limit_tracked_for_2d_a_and_dual_period(self):
        assert isMxScaleLimitTracked(_kernel(), "MXSA")
        assert not isMxScaleLimitTracked(_kernel(), "MXSB")
        assert not isMxScaleLimitTracked(_kernel(freeA=1), "MXSA")
        dual = _kernel(freeA=1, dualPeriod=True)
        assert isMxScaleLimitTracked(dual, "MXSA")
        assert isMxScaleLimitTracked(dual, "MXSB")
        assert not isMxScaleLimitTracked(dual, "A")


# ===========================================================================
# Geometry
# ===========================================================================
class TestGeometry:
    def test_selection(self):
        from rocisa.enum import DataTypeEnum
        from tensilelite.Common.DataType import DataType
        kernel = _kernel()
        kernel["ProblemType"]["DataTypeA"] = DataType(DataTypeEnum.Float8)
        kernel["ProblemType"]["DataTypeB"] = DataType(DataTypeEnum.Float8)
        assert selectMXScaleGeometry(kernel, "MXSA") is MXSA_B8_2D
        assert selectMXScaleGeometry(kernel, "MXSB") is MXSB_B8
        kernel["ProblemType"]["MXBlockFreeA"] = 1
        assert selectMXScaleGeometry(kernel, "MXSA") is MXSA_B8

    def test_2d_lr_subtile_holds_8_scales_in_8_bytes(self):
        assert MXSA_B8_2D.lr.subtileSizeBytes() == 8
        assert MXSA_B8.lr.subtileSizeBytes() == 256

    def test_2d_loads_a_dword_per_lane_and_reads_a_u16(self):
        assert MXSA_B8_2D.gr.loadWidth == 4
        assert MXSA_B8_2D.lr.loadWidth == 2
        assert MXSA_B8.gr.loadWidth == 16

    def test_2d_subtile_keeps_one_register(self):
        assert MXSA_B8_2D.gr.mmaTileRegCount == MXSA_B8.gr.mmaTileRegCount == 0.25


# ===========================================================================
# Emitters
# ===========================================================================
class TestEmitters:
    def test_dtl_load_width(self):
        kernel = {"NonTemporalMXSA": 0}
        assert isinstance(emitScaleDtlLoad(_tileInfo(True), kernel), BufferLoadB32)
        assert isinstance(emitScaleDtlLoad(_tileInfo(False), kernel), BufferLoadB128)

    def test_1d_read_is_an_aligned_b32(self):
        read = emitScaleDsRead(_tileInfo(False), 20, 5, 256, "c")
        assert isinstance(read, DSLoadB32)
        assert "offset:256" in str(read)

    def test_2d_read_is_an_aligned_u16_into_the_scale_dword(self):
        read = emitScaleDsRead(_tileInfo(True), 20, 5, 24, "c")
        assert isinstance(read, DSLoadU16)
        assert str(read.dst) == "v20"
        assert "offset:24" in str(read)

    def test_2d_read_rejects_misaligned_requests(self):
        with pytest.raises(AssertionError):
            emitScaleDsRead(_tileInfo(True), 20, 5, 25, "c")

    def test_op_sel_1d_selects_tile_and_step(self):
        ti = _tileInfo(False)
        assert [scaleOpSel(ti, a, k) for a in (0, 1) for k in (0, 1)] == [0, 2, 1, 3]

    def test_op_sel_2d_selects_byte_0_or_1_by_step(self):
        ti = _tileInfo(True)
        assert [scaleOpSel(ti, a, k) for a in (0, 1, 2, 3) for k in (0, 1)] == [0, 1] * 4

    def test_op_sel_2d_perm_dimension_selects_the_pair_byte_by_tile_parity(self):
        ti = _tileInfo(True, "perm")
        assert [scaleOpSel(ti, a, k) for a in (0, 1, 2, 3) for k in (0, 1)] == [0, 1, 2, 3, 0, 1, 2, 3]

    def test_op_sel_2d_modtile_dimension_selects_by_step_only(self):
        ti = _tileInfo(True, "modtile")
        assert [scaleOpSel(ti, a, k) for a in (0, 1, 2, 3) for k in (0, 1)] == [0, 1] * 4

    def test_phase_shift_moves_the_next_step_byte_to_byte_0(self):
        assert scalePhaseShiftBits(_tileInfo(True)) == 8
        assert scalePhaseShiftBits(_tileInfo(False)) == 16


# ===========================================================================
# Layout model: the interleaved host order gives each lane group its two scales in one u16
# ===========================================================================
def _hostOrder(scales):
    """The 8 K-block scales of one (row group, K group) in the host byte order."""
    out = [0] * 8
    for kb, scale in enumerate(scales):
        out[2 * (kb % 4) + kb // 4] = scale
    return out


def test_host_order_is_s0_s4_s1_s5_s2_s6_s3_s7():
    assert _hostOrder(range(8)) == [0, 4, 1, 5, 2, 6, 3, 7]


def test_u16_read_gives_each_lane_group_its_two_k_steps():
    scales = [0x40 + kb for kb in range(8)]
    block = bytes(_hostOrder(scales))
    for lane in range(64):
        c = lane // 16
        dword = int.from_bytes(block[2 * c:2 * c + 2], "little")
        assert dword == scales[c] | (scales[4 + c] << 8), "step 0 in byte 0, step 1 in byte 1"


# Byte position of K blocks 0..7 (and 8..15 shifted by 8): the table pinned by the host gtest
# (clients/tests/unit/mxdatagen_a32x32_gtest.cpp, shared header
# clients/common/include/mxScaleSwizzle.hpp) and by scripts/compare_mx_a32x32.py.
_GOLDEN_SWIZZLED_KB = [0, 2, 4, 6, 1, 3, 5, 7]


def _kernelBytePosition(kb):
    """Byte of K block kb that the kernel reads: the lane group's u16 offset plus the op_sel byte."""
    ti = SimpleNamespace(scaleRowsPerGroup=1, scaleMode=None, lrSubtileShape=(2, 2))
    c, phase = kb % 4, (kb % 8) // 4
    return kb // 8 * 8 + 2 * c + scaleOpSel(ti, 0, phase)


def test_kernel_read_follows_the_shared_swizzle():
    assert [_kernelBytePosition(kb) for kb in range(8)] == _GOLDEN_SWIZZLED_KB
    assert [_kernelBytePosition(kb) for kb in range(8, 16)] == [8 + p for p in _GOLDEN_SWIZZLED_KB]
    for kb in range(64):
        assert _kernelBytePosition(kb) == (kb & ~7) + 2 * (kb % 4) + (kb % 8) // 4


# ===========================================================================
# Generated assembly
# ===========================================================================
_GFX950_TESTS = pathlib.Path(__file__).resolve().parents[1] / "common" / "gemm" / "gfx950"


def _asm(yamlName):
    results = emit_kernels_from_config(str(_GFX950_TESTS / yamlName), limit=1, arch="gfx950")
    assert results and not results[0][2], "kernel generation failed"
    return results[0][1]


def _scaleReads(asm):
    """(offset, address register) of every MXSA ds_read of the asm."""
    reads = []
    for line in asm.splitlines():
        if "scaleMXSA[" not in line or not line.startswith("ds_read"):
            continue
        match = re.match(r"ds_read_u16 v\d+, v(\d+) offset:(\d+)", line)
        assert match, "the 2D scale read is a ds_read_u16: " + line
        reads.append((int(match.group(2)), int(match.group(1))))
    return reads


def _lines(asm, comment):
    return [line for line in asm.splitlines() if comment in line]


def _immediate(line):
    return int(line.split(",")[1].split("//")[0].strip(), 0)


def test_2d_kernel_reads_the_scale_with_aligned_u16_reads():
    asm = _asm("subtile_mxfp8_tail_loop_smoke_a32x32.yaml")
    reads = _scaleReads(asm)
    assert reads
    assert all(offset % 2 == 0 for offset, _ in reads)
    assert len({address for _, address in reads}) == 1, "one LR offset register, no new address register"


def test_2d_kernel_has_no_unaligned_scale_access():
    asm = _asm("subtile_mxfp8_tail_loop_smoke_a32x32.yaml")
    # DTL: aligned dword loads at vaddr = group * span + 4 * thread, no immediate offset.
    loads = _lines(asm, "scaleMXSA: DTL b32 load")
    assert loads and all("buffer_load_dword " in l and " offset:0 " in l for l in loads)
    start = asm.index("// Computing GR Offset for MXSA")
    gr = asm[start:asm.index("// Computing GR Offset for MXSB")]
    assert "v_lshlrev_b32 v" in gr and "0x2, v" in gr, "thread * 4"
    assert not re.search(r"v_(sub|min|max)_", gr), "no byte fix-up of the global address"
    # LR address = partition stride + LDS start + 2 * (lane / 16) (+ the buffer swap): every term
    # is a multiple of the 2-byte read.
    regions = _lines(asm, "scaleMXSA: scale region")
    starts = _lines(asm, "scale: LDS offset for A scale")
    swaps = _lines(asm, "scale: total LDS size for swap")
    assert regions and starts and swaps
    assert all(_immediate(l) % 2 == 0 for l in regions + starts + swaps)
    assert re.search(r"v_lshl_add_u32 v\d+, v\d+, 0x1, v\d+ +// scaleA: lrOffset = c \* 2", asm)
    assert not _lines(asm, "scaleA: lrOffset = laneId * 4")


_2D_YAMLS = [
    "subtile_mxfp8_tail_loop_smoke_a32x32.yaml",
    "subtile_mxfp8_multi_du_multi_partition_a32x32.yaml",
    "mxfp8_dual_period_mt256_du128_pgr2_partition_plr_2x2_4wave_a32x32_verify.yaml",
]


@pytest.mark.parametrize("yamlName", _2D_YAMLS)
def test_2d_kernel_has_no_permute_or_selector(yamlName):
    results = emit_kernels_from_config(str(_GFX950_TESTS / yamlName), limit=3, arch="gfx950")
    kernels = [src for _, src, err in results if not err and src]
    assert kernels
    for asm in kernels:
        assert "v_perm_b32" not in asm
        assert "perm selector" not in asm
        assert "wait for the scale vgpr before matrix inst" not in asm
        assert "Wait for the scale reads only" not in asm


_MFMA_OP_SEL = re.compile(r"v_mfma_scale\S+ .* op_sel:\[(\d),(\d)\] op_sel_hi:\[(\d),(\d)\]")


@pytest.mark.parametrize("yamlName", _2D_YAMLS)
def test_2d_a_scale_op_sel_selects_byte_0_or_1(yamlName):
    results = emit_kernels_from_config(str(_GFX950_TESTS / yamlName), limit=3, arch="gfx950")
    kernels = [src for _, src, err in results if not err and src]
    assert kernels
    selected = set()
    for asm in kernels:
        for line in asm.splitlines():
            match = _MFMA_OP_SEL.match(line)
            if not match:
                continue
            assert match.group(3) == "0", "A scale op_sel_hi picks bytes 2 and 3: " + line
            selected.add(match.group(1))
    assert selected == {"0", "1"}


def test_2d_dual_period_tail_advances_the_a_scale_by_one_byte_and_the_b_scale_by_two():
    asm = _asm("mxfp8_dual_period_mt256_du128_pgr2_partition_plr_2x2_4wave_a32x32_verify.yaml")
    shifts = {int(m.group(1), 0) for m in re.finditer(
        r"v_lshrrev_b32 v\d+, (0x\w+|\d+), v\d+ +// odd count: advance scale dword", asm)}
    assert shifts == {8, 16}


def test_1d_kernel_keeps_the_aligned_wide_load_and_no_perm():
    asm = _asm("subtile_mxfp8_tail_loop_smoke.yaml")
    assert "buffer_load_dwordx4" in asm
    assert "v_perm_b32" not in asm


# ===========================================================================
# Register budget: the 2D A scale costs no more registers than the 1D scale
# ===========================================================================
_STREAMK_TESTS = _GFX950_TESTS.parents[1] / "streamk" / "gfx950"
_ALL_2D_YAMLS = sorted(_GFX950_TESTS.glob("*a32x32*.yaml")) + sorted(_STREAMK_TESTS.glob("*a32x32*.yaml"))


def _kernelKey(asm):
    """The kernel's long name without the tokens that tell the 2D scale from the 1D one."""
    name = re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)
    return re.sub(r"_AFEM\d+", "", name.replace("MXAE8B32x32", "MXAE8B32"))


def _registers(asm):
    """(arch VGPRs, total VGPRs incl. AGPRs) the kernel allocates."""
    archVgprs = int(re.search(r"\.amdhsa_accum_offset (\d+)", asm).group(1))
    total = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", asm).group(1))
    return archVgprs, total


def _registersByConfig(path):
    """{(problem group, kernel key): (arch VGPRs, total VGPRs)} of every kernel of the yaml."""
    registers = {}
    for index, _ in benchmark_problem_fingerprints(str(path)):
        results = emit_kernels_from_config(str(path), limit=None, arch="gfx950", problem_index=index)
        for _, asm, err in results:
            assert not err and asm, f"kernel generation failed in {path.name} group {index}"
            registers[(index, _kernelKey(asm))] = _registers(asm)
    return registers


@pytest.mark.parametrize("path", _ALL_2D_YAMLS, ids=lambda p: p.name)
def test_2d_kernel_uses_no_more_registers_than_its_1d_twin(path, tmp_path):
    twin = tmp_path / path.name
    twin.write_text(path.read_text().replace("MXBlockA: [32, 32]", "MXBlockA: 32"))
    registers2D = _registersByConfig(path)
    registers1D = _registersByConfig(twin)
    assert registers2D
    assert registers2D.keys() == registers1D.keys(), "every 2D config needs a 1D twin"
    for key, (arch2D, total2D) in registers2D.items():
        arch1D, total1D = registers1D[key]
        assert arch2D <= arch1D and total2D <= total1D, f"{key}: 2D {arch2D}/{total2D} vs 1D {arch1D}/{total1D}"


@pytest.mark.parametrize("yamlName,tile", [
    ("mxfp8_dual_period_mt256_du128_pgr2_partition_plr_2x2_8wave_a32x32_verify.yaml", "_MT256x256x128_"),
    ("subtile_mxfp8_multi_du_multi_partition_a32x32.yaml", "_MT256x320x256_"),
])
def test_2d_yaml_generates_the_tile_that_needed_a_register_pair_per_scale_tile(yamlName, tile):
    results = emit_kernels_from_config(str(_GFX950_TESTS / yamlName), limit=None, arch="gfx950")
    assert results and all(not err and src for _, src, err in results)
    assert any(tile in _kernelKey(src) for _, src, _ in results)


# ===========================================================================
# Any M: the 2D A scale keeps the 1D alignment rules
# ===========================================================================
_GFX1250_TESTS = _GFX950_TESTS.parent / "gfx12"


def _subtileStates(tmp_path, mxBlockA, matrixInstruction, assertFree0=None, extraForks=None, allowEmpty=False):
    """Derived states of the 2D tail-loop config with the given A scale block and tile.

    extraForks replaces the forks of the same parameter names; allowEmpty accepts a config with no valid solution.
    """
    config = yaml.safe_load((_GFX950_TESTS / "subtile_mxfp8_tail_loop_smoke_a32x32.yaml").read_text())
    problem = config["BenchmarkProblems"][0]
    problem[0]["MXBlockA"] = mxBlockA
    forks = problem[1]["ForkParameters"]
    for fork in forks:
        if "MatrixInstruction" in fork:
            fork["MatrixInstruction"] = [matrixInstruction]
    if assertFree0 is not None:
        forks.append({"AssertFree0ElementMultiple": [assertFree0]})
    for name, values in (extraForks or {}).items():
        forks[:] = [fork for fork in forks if name not in fork]
        forks.append({name: values})
    path = tmp_path / "subtile.yaml"
    path.write_text(yaml.safe_dump(config))
    states = [sol._state for sol in solutions_from_config(str(path), arch="gfx950")]
    assert allowEmpty or states, "the config must produce a valid solution"
    return states


# MacroTile0 128, 64, 128 (4x1 waves), 32 (1x4 waves) and 256.
_TILES = [
    [16, 16, 128, 1, 1, 4, 4, 2, 2],
    [16, 16, 128, 1, 1, 2, 2, 2, 2],
    [16, 16, 128, 1, 1, 2, 2, 4, 1],
    [16, 16, 128, 1, 1, 2, 2, 1, 4],
    [16, 16, 128, 1, 1, 8, 8, 2, 2],
]


@pytest.mark.parametrize("assertFree0", [None, 8])
@pytest.mark.parametrize("matrixInstruction", _TILES)
def test_2d_a_scale_gets_the_assert_free0_of_the_1d_scale(tmp_path, matrixInstruction, assertFree0):
    states2D = _subtileStates(tmp_path, [32, 32], matrixInstruction, assertFree0)
    states1D = _subtileStates(tmp_path, 32, matrixInstruction, assertFree0)
    assert states2D[0]["ProblemType"]["MXBlockFreeA"] == 32
    assert states1D[0]["ProblemType"]["MXBlockFreeA"] == 1
    assert [s["MacroTile0"] for s in states2D] == [s["MacroTile0"] for s in states1D]
    af0em2D = [s["AssertFree0ElementMultiple"] for s in states2D]
    assert af0em2D == [s["AssertFree0ElementMultiple"] for s in states1D]
    assert set(af0em2D) == {assertFree0 or 1}


def test_2d_tile_scale_off_the_subtile_path_still_forces_free0_alignment(tmp_path):
    """A gfx1250 128x128 scale needs a tile-aligned M: only the gfx950 subtile scale is exempt."""
    config = yaml.safe_load((_GFX1250_TESTS / "mxf8_block128_gfx1250.yaml").read_text())
    problem = config["BenchmarkProblems"][1]
    assert problem[0]["MXBlockA"] == [128, 128]
    forks = problem[1]["ForkParameters"]
    problem[1]["ForkParameters"] = [f for f in forks if "AssertFree0ElementMultiple" not in f]
    path = tmp_path / "block128.yaml"
    path.write_text(yaml.safe_dump(config))
    states = [sol._state for sol in solutions_from_config(str(path), arch="gfx1250", problem_index=1)]
    assert states
    assert all(s["ProblemType"]["MXBlockFreeA"] == 128 for s in states)
    assert all(s["AssertFree0ElementMultiple"] >= 128 for s in states)


def _tileState(macroTile0, freeA):
    """Minimal state for _validateMX2DFreeTile: the gfx950 fp8 TN subtile config of the 2D scale."""
    from rocisa.enum import DataTypeEnum
    from tensilelite.Common.DataType import DataType
    return {
        "UseSubtileImpl": True,
        "ISA": _GFX950,
        "MXScaleFormat": "HostPreSwizzle",
        "MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstK": 128,
        "MacroTile0": macroTile0,
        "MIWaveTile": [2, 2], "LocalSplitU": 1,
        "ProblemType": {
            "MXBlockA": 32, "MXBlockB": 32,
            "MXBlockFreeA": freeA, "MXBlockFreeB": 1,
            "DataTypeA": DataType(DataTypeEnum.Float8),
            "DataTypeB": DataType(DataTypeEnum.Float8),
            "TransposeA": True, "TransposeB": False,
        },
    }


@pytest.mark.parametrize("macroTile0", [16, 32, 48, 64, 80, 96, 112, 256])
def test_2d_a_scale_accepts_any_macro_tile0(macroTile0):
    assert _validateMX2DFreeTile(_tileState(macroTile0, freeA=32), False)


@pytest.mark.parametrize("miWaveTile0,localSplitU", [(1, 1), (3, 1), (5, 1), (2, 2), (1, 2), (2, 4)])
def test_2d_a_scale_accepts_odd_tiles_and_local_split_u(miWaveTile0, localSplitU):
    state = _tileState(16 * miWaveTile0, freeA=32)
    state["MIWaveTile"] = [miWaveTile0, 2]
    state["LocalSplitU"] = localSplitU
    assert _validateMX2DFreeTile(state, False)


# ---------------------------------------------------------------------------
# The scale SRD limit in the emitted asm, evaluated for M values with a partial last group.
# ---------------------------------------------------------------------------
_U32 = 0xFFFFFFFF
_SRD_LIMIT_START = "/* global read addresses: addresses mxsa */"
_SRD_LIMIT_END = "buffer_load limit for MXSA"


def _scaleSrdLimitLines(asm):
    """Scalar instructions that compute Srd+2 of the A scale, up to the limit itself."""
    lines = asm.splitlines()
    start = lines.index(_SRD_LIMIT_START)
    end = next(i for i in range(start, len(lines)) if _SRD_LIMIT_END in lines[i])
    return [l.split("//")[0].strip() for l in lines[start + 1:end + 1] if l.startswith("s_")]


def _evaluateScaleSrdLimit(lines, workGroup, sizeM, span):
    """Run the limit computation of the asm; 32-bit, the high halves of the products are zero."""
    symbols = {"sgprWorkGroup0": workGroup, "sgprSizeI": sizeM, "sgprStrideMXSA0I": span}
    regs = {}

    def read(operand):
        operand = operand.strip()
        if operand.startswith("s[sgpr"):
            return symbols[operand[2:-1]]
        return regs[operand] if operand.startswith("s") else int(operand, 0)

    ops = {
        "s_mul_i32": lambda a, b: a * b,
        "s_add_u32": lambda a, b: a + b,
        "s_sub_u32": lambda a, b: a - b,
        "s_min_u32": min,
        "s_lshr_b32": lambda a, b: a >> b,
    }
    for line in lines:
        name, operands = line.split(None, 1)
        if name == "s_mul_hi_u32":
            continue
        dst, *srcs = [o.strip() for o in operands.split(",")]
        assert name in ops, "unexpected instruction in the scale limit computation: " + line
        key = dst[2:-1] if dst.startswith("s[sgpr") else dst
        regs[key] = ops[name](*[read(o) for o in srcs]) & _U32
    return regs["sgprSrdMXSA+2"]


@pytest.mark.parametrize("yamlName,limit", [
    ("subtile_mxfp8_tail_loop_smoke_a32x32.yaml", 1),
    ("subtile_mxfp8_multi_du_multi_partition_a32x32.yaml", 3),
])
def test_2d_scale_srd_limit_ends_at_the_last_existing_group(yamlName, limit):
    """limit = min(ceil(M/32) - WG*MT0/32, MT0/32) groups, so a partial group is kept whole."""
    span = 1024
    results = emit_kernels_from_config(str(_GFX950_TESTS / yamlName), limit=limit, arch="gfx950")
    kernels = [(name, src) for name, src, err in results if not err and src]
    assert kernels
    for name, asm in kernels:
        macroTile0 = int(re.search(r"_MT(\d+)x", asm).group(1))
        groupsPerTile = macroTile0 // 32
        lines = _scaleSrdLimitLines(asm)
        for sizeM in (1, 33, 100, 4095):
            groups = -(-sizeM // 32)
            for workGroup in range(-(-sizeM // macroTile0)):
                expected = min(groups - workGroup * groupsPerTile, groupsPerTile) * span
                assert _evaluateScaleSrdLimit(lines, workGroup, sizeM, span) == expected, \
                    f"{name} M={sizeM} WG={workGroup}"


# ---------------------------------------------------------------------------
# Only the 2D A scale gets the tracked-limit handling in the tail; 32x1 dual-period keeps the delta_K
# tighten and the unrestored limit it always had.
# ---------------------------------------------------------------------------
def _tailKernel(freeA):
    kernel = _kernel(freeA=freeA, dualPeriod=True)
    kernel.update({"DepthU": 512, "MXScaleFormat": "HostPreSwizzle"})
    kernel["ProblemType"].update({"MXBlockA": 32, "MXBlockB": 32})
    return kernel


# ---------------------------------------------------------------------------
# The tail does not tighten the 2D A scale limit, so on a scale row that is not the last of the tile the
# tail's scale load reaches past the row's own K span (at DepthU >= 512) into the next row's scales. The
# K mask the tail applies to the scale registers is what zeroes those lanes; these tests pin it.
# ---------------------------------------------------------------------------
_TAIL_ROWS_YAML = _GFX950_TESTS / "subtile_mxfp8_2d_scale_tail_rows.yaml"


@functools.lru_cache(maxsize=None)
def _tailRowsKernels(problemIndex):
    results = emit_kernels_from_config(
        str(_TAIL_ROWS_YAML), limit=None, arch="gfx950", problem_index=problemIndex)
    assert results and all(not err and src for _, src, err in results), "kernel generation failed"
    return [src for _, src, _ in results]


def _tailRegion(asm):
    return _region(asm, "label_SkipToEnd:", "label_SkipTailLoopL:")


def _scaleLoadVgprs(tail, tc):
    """Registers the tail reads the scale dwords of tc into."""
    return set(re.findall(rf"^ds_read_\w+ (v\d+), v\d+ offset:\d+ +// scale{tc}\[", tail, re.M))


def _maskedScaleVgprs(tail, subIterK):
    """Registers ANDed with a K mask of the given step, and whether that mask is the lane's K-range one."""
    masked = {}
    for dst, mask in re.findall(
            rf"^v_and_b32 (v\d+), v\d+, (v\d+) +// mask scale vgpr \(reuse A/B mask, subIterK={subIterK}\)", tail, re.M):
        masked[dst] = mask
    return masked


@pytest.mark.parametrize("problemIndex,kernelIndex", [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)],
                         ids=["du512_a", "du512_b", "du512_c", "du512_d", "du1024"])
def test_2d_a_scale_tail_masks_the_scale_registers_of_every_k_step(problemIndex, kernelIndex):
    asm = _tailRowsKernels(problemIndex)[kernelIndex]
    tail = _tailRegion(asm)
    loaded = _scaleLoadVgprs(tail, "MXSA")
    assert loaded, "the tail reads no 2D A scale"
    # A LocalSplitU group's tail covers its own slice of DepthU.
    numK = len(re.findall(r"^v_cmp_\w+ s\[\d+:\d+\], v\d+, \S+ +// mask: diff <", tail, re.M))
    assert numK >= 2, "the tail has too few K steps to pin"
    for subIterK in range(numK):
        masked = _maskedScaleVgprs(tail, subIterK)
        assert loaded <= set(masked), (subIterK, loaded, masked)
        for mask in {masked[v] for v in loaded}:
            # The mask register holds 0 for the lanes whose K is at or past the tail's end.
            assert re.search(rf"^v_cndmask_b32 {mask}, -1, 0, s\[\d+:\d+\] +// mask = \(diff < \d+\) \? 0 : -1", tail, re.M)


def test_2d_a_scale_tail_limit_is_left_to_the_mask():
    for asm in _tailRowsKernels(0) + _tailRowsKernels(1):
        assert "SrdMXSA+2 -= delta_bytes" not in _tailRegion(asm) + asm[:asm.index("label_SkipToEnd:")]


def _tmpSgprs(num, tag=None):
    return contextlib.nullcontext(SimpleNamespace(idx=40))


def _tailWriter():
    return SimpleNamespace(
        states=SimpleNamespace(groOffsetInMacroTile=1, unrollIdx=0),
        strideRef=lambda tc, dim: "Stride" + tc,
        isConstUnitStride=lambda stride: False,
        loopCounterName=lambda kernel, loopIdx: "LoopCounterL",
        allocTmpSgpr=_tmpSgprs,
    )


def _tightenedScales(freeA):
    tPs = [{"tensorChar": tc, "tileIdx": 0} for tc in ("MXSA", "MXSB")]
    module = KernelWriterAssembly.computeTailLoopSrdLimit(_tailWriter(), _tailKernel(freeA), tPs)
    asm = str(module)
    return [tc for tc in ("MXSA", "MXSB") if f"Srd{tc}+2 -= delta_bytes" in asm]


def test_32x1_dual_period_scales_keep_the_delta_k_tighten():
    assert _tightenedScales(freeA=1) == ["MXSA", "MXSB"]


def test_2d_a_scale_skips_the_delta_k_tighten_and_the_b_scale_keeps_it():
    assert _tightenedScales(freeA=32) == ["MXSB"]


def _restoredScales(freeA):
    tileInfo = SimpleNamespace(
        depthUBytes=128, loopDepthUBytes=128, mmaTileShape=(16, 4), isPreShuffled=False,
        lrSubtileSize=8, lrGlobalSubtileGrid=(1, 1),
    )
    module = _emitMultiDUTailSrdRewind(
        _tailWriter(), _tailKernel(freeA), {}, tileInfo, tileInfo, tileInfo, tileInfo, 7)
    asm = str(module)
    return [tc for tc in ("MXSA", "MXSB") if f"{tc}: restore the limit" in asm]


def test_32x1_dual_period_rewind_does_not_restore_the_scale_limit():
    assert _restoredScales(freeA=1) == []


def test_2d_a_scale_rewind_restores_the_limit_and_the_b_scale_does_not():
    assert _restoredScales(freeA=32) == ["MXSA"]


# ---------------------------------------------------------------------------
# The unsigned Srd+2 shrink of the tracked A scale limit never reaches a load as a wrapped value.
# A load of epoch j follows j advances, and the limit starts at one span, so a tile with one scale
# group (M <= 32) has no slack beyond the epochs it reads.
# ---------------------------------------------------------------------------
_SCALE_UPDATE_TILE = SimpleNamespace(tc="MXSA", lrSubtileSize=8, lrGlobalSubtileGrid=(1, 1))
_SIGN_BIT = 1 << 31


def _emittedShrink():
    asm = str(emitScaleGRPtrUpdate(_SCALE_UPDATE_TILE, None, _kernel()))
    assert re.search(r"s_add_u32 s\[sgprSrdMXSA\], s\[sgprSrdMXSA\], 8\b", asm)
    return int(re.search(r"s_sub_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], (\d+)", asm).group(1))


def test_2d_scale_limit_shrinks_by_the_base_advance():
    assert _emittedShrink() == 8


def _scaleKernelAsm(problemIndex):
    results = emit_kernels_from_config(
        str(_GFX950_TESTS / "subtile_mxfp8_a32x32.yaml"), limit=1, arch="gfx950",
        problem_index=problemIndex)
    assert results and not results[0][2], "kernel generation failed"
    return results[0][1]


@pytest.mark.parametrize("problemIndex", [0, 1, 3], ids=["pgr0", "pgr2", "pgr1_multi_du"])
def test_2d_kernel_pairs_every_scale_base_advance_with_the_same_shrink(problemIndex):
    asm = _scaleKernelAsm(problemIndex)
    advances = re.findall(r"s_add_u32 s\[sgprSrdMXSA\], s\[sgprSrdMXSA\], (\d+) +// MXSA: advance", asm)
    shrinks = re.findall(r"s_sub_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], (\d+) +// shrink num_records in lock-step", asm)
    assert advances and advances == shrinks


def test_2d_multi_du_rewind_returns_the_limit_by_the_amount_it_rewinds_the_base():
    asm = _scaleKernelAsm(3)
    rewind = re.search(r"s_sub_u32 s\[sgprSrdMXSA\+0\], s\[sgprSrdMXSA\+0\], (s\d+) +// MXSA: undo", asm)
    restore = re.search(r"s_add_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], (s\d+) +// MXSA: restore", asm)
    assert rewind and restore and rewind.group(1) == restore.group(1)


def _limitsAtLoads(epochs, start, prefetch):
    """Srd+2 seen by each load of one work item reading epochs [start, epochs) of a one-group tile."""
    inc = _emittedShrink()
    limit = epochs * inc - start * inc
    reads = epochs - start
    # PGR >= 1 also issues the prefetch one past the last epoch, which must clamp at exactly 0.
    loads = reads + (1 if prefetch else 0)
    return [(limit - j * inc) & 0xFFFFFFFF for j in range(loads)]


@pytest.mark.parametrize("prefetch", [0, 1])
@pytest.mark.parametrize("epochs", range(1, 7))
def test_2d_scale_limit_does_not_wrap_before_any_load(prefetch, epochs):
    for start in range(epochs):
        limits = _limitsAtLoads(epochs, start, prefetch)
        assert all(limit < _SIGN_BIT for limit in limits), (epochs, start, limits)
        assert limits[-1] == (0 if prefetch else _emittedShrink()), (epochs, start, limits)


# ---------------------------------------------------------------------------
# The same invariant on the emitted asm: the scale A loads and base advances of the PGR2 kernel and of
# the PGR1 multi-DU kernel are replayed in program order for every iteration count, tail and start.
# ---------------------------------------------------------------------------
_SCALE_EVENT = re.compile(
    r"^(?:(buffer_load_dword v\d+, s\[sgprSrdMXSA:)|s_add_u32 s\[sgprSrdMXSA\], .*// MXSA: advance)", re.M)
# Clones and the fused/plain store variants of NGLL and NLL are exclusive paths, not a sequence.
_EXCLUSIVE_PATHS = re.compile(
    r"^(?:s_branch label_NGLL_C\d_PostInitNGLL|label_NGLL_C\d_(?:PlainNGLL|PostInitNGLL):|label_ExitC0:).*$", re.M)


def _region(asm, begin, end):
    return asm[asm.index(begin):asm.index(end)]


def _events(text):
    """Scale A loads (L) and base advances (A) of a code region, in program order."""
    return "".join("L" if m.group(1) else "A" for m in _SCALE_EVENT.finditer(text))


def _pathEvents(text):
    paths = {_events(piece) for piece in _EXCLUSIVE_PATHS.split(text)} - {""}
    assert len(paths) <= 1, f"exclusive paths disagree on the scale events: {paths}"
    return paths.pop() if paths else ""


def _programOfAsm(asm):
    """Scale A events of each part of a kernel and the loop-counter thresholds that select them."""
    loop = _events(_region(asm, "label_LoopBeginL:", "label_SkipMainloop:"))
    half = len(loop) // 2
    assert loop[:half] == loop[half:], "the two unrolled loop copies differ"
    tail = _region(asm, "label_SkipToEnd:", "label_SkipTailLoopL:")
    hasNgll = "label_SkipToNGLL:" in asm
    return SimpleNamespace(
        pre1=_events(_region(asm, "/* PRELOOP start */", "label_SkipPreloopGR:")),
        pre2=_events(_region(asm, "label_SkipPreloopGR:", "/* PRELOOP end */")),
        body=loop[:half],
        ngll=_pathEvents(_region(asm, "label_SkipToNGLL:", "label_SkipToNLL:")) if hasNgll else "",
        nll=_pathEvents(_region(asm, "label_SkipToNLL:", "label_SkipToEnd:")),
        tail=_events(tail),
        restoresOverAdvance="// MXSA: restore" in tail,
        skipNllBelow=int(re.search(r"s_cmp_le_u32 s\[sgprLoopCounterL\], (\d+) +// LoopCounter LE", asm).group(1)),
        loopExitCount=int(re.search(r"// counterL == (\d+)\? \(copy 0 exit\)", asm).group(1)))


@functools.lru_cache(maxsize=None)
def _scaleProgram(problemIndex):
    return _programOfAsm(_scaleKernelAsm(problemIndex))


def _replayLimits(program, fullIters, hasTail, limit, inc=None):
    """Srd+2 (as an unsigned dword) seen by each scale A load of a work item that starts at `limit`."""
    inc = inc or _emittedShrink()
    seen = []

    def run(events):
        nonlocal limit
        for event in events:
            if event == "L":
                seen.append(limit & 0xFFFFFFFF)
                continue
            limit -= inc

    if fullIters >= 1:
        run(program.pre1)
    if fullIters > program.skipNllBelow:
        run(program.pre2)
    for _ in range(max(fullIters - program.loopExitCount, 0)):
        run(program.body)
    if fullIters > program.skipNllBelow:
        run(program.ngll)
    if fullIters >= 1:
        run(program.nll)
        if program.restoresOverAdvance:
            limit += inc
    if hasTail:
        run(program.tail)
    return seen


@pytest.mark.parametrize("problemIndex", [1, 3], ids=["pgr2", "pgr1_multi_du"])
@pytest.mark.parametrize("fullIters", range(8))
@pytest.mark.parametrize("hasTail", [0, 1])
def test_2d_scale_limit_seen_by_every_emitted_load_is_the_epochs_left(problemIndex, fullIters, hasTail):
    program = _scaleProgram(problemIndex)
    inc = _emittedShrink()
    reads = fullIters + hasTail
    # Only the work item that owns the last epoch runs the tail, the others stop short of the tile end.
    for epochsAfter in ([0] if hasTail else [0, 1, 2]):
        epochsLeft = reads + epochsAfter
        limits = _replayLimits(program, fullIters, hasTail, epochsLeft * inc)
        assert limits == [(epochsLeft - j) * inc for j in range(reads)], (epochsAfter, limits)
        assert all(inc <= limit < _SIGN_BIT for limit in limits)


def _streamKStartShrink():
    asm = _scaleKernelAsm(1)
    match = re.search(
        r"s_mul_i32 s\d+, s\[sgprStreamKLocalStart\], (\d+) +// StreamK tile start offset\n"
        r"(?:[^\n]*\n){1,6}?s_sub_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], s\d+ +"
        r"// shrink num_records by the SK K-start", asm)
    assert match, "no StreamK start shrink of the scale A limit"
    return int(match.group(1))


def test_streamk_start_offset_is_the_per_epoch_advance():
    assert _streamKStartShrink() == _emittedShrink()


def test_streamk_start_shrink_never_exceeds_the_limit_of_a_one_group_tile():
    inc = _streamKStartShrink()
    for k in range(1, 2049):
        epochs = -(-k // 256)
        # One scale group (numLine = 0): the limit is the K scale span, Kbp = roundUp(ceil(K / 32), inc).
        span = -(-(-(-k // 32)) // inc) * inc
        assert span == epochs * inc
        for start in range(epochs):
            assert span - start * inc == (epochs - start) * inc >= inc, (k, start)


def test_prefetch_across_persistent_is_rejected_for_subtile(tmp_path):
    forks = {"PrefetchAcrossPersistent": [1], "PrefetchGlobalRead": [2],
             "TileProcessingStrategy": ["StreamK"], "GlobalSplitU": [0]}
    offForks = dict(forks, PrefetchAcrossPersistent=[0])
    tile = [16, 16, 128, 1, 1, 2, 2, 1, 1]
    for scaleA in (32, [32, 32]):
        assert not _subtileStates(tmp_path, scaleA, tile, extraForks=forks, allowEmpty=True), scaleA
        assert _subtileStates(tmp_path, scaleA, tile, extraForks=offForks), scaleA
