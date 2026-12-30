# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compile-time folds of the gfx950 MXFP8 subtile prologue.

Covered here:

  * computeLoadSrd: a macrotile that is one block of a swizzled tensor (MT 16 pre-shuffled A,
    scale tiles of one 32-row group) has num_line == 0, so its SRD limit is a constant; larger
    macrotiles keep the size-dependent sequence;
  * the pre-shuffled A tile start of the folded path is a 64-bit shift of the 64-bit tile offset;
  * s_mul_u64_u32 emits only the low product on request and is unchanged by default;
  * the MXSB group span is derived from MXSA's when the K block counts agree;
  * the one-wave gates: no lane mask, zero row offsets, LDS write base and DTV lane offset;
  * the folded SRD limits and workgroup counts, replayed against their closed forms.

CPU-only. No GPU and no hardware access.
"""
import re
from collections import defaultdict
from types import SimpleNamespace

import pytest

from rocisa.code import TextBlock
from rocisa.container import sgpr
from rocisa.instruction import SLShiftLeftB32, SMovB32, SMulHIU32, SMulI32

import subtile_fp6_test_helpers
from subtile_mxfp8_odd_test_helpers import code_lines, emit_solution, make_params
from tensilelite.SolutionStructs.Solution import Solution
from test_subtile_dtva_gate import dtvaParams

pytestmark = pytest.mark.unit

_WG_ONE_WAVE = [16, 4, 1]
# MIWaveTile 1x1, 2x2 and 4x1 on one wave: MT 16x16, 32x32 and 64x16.
_MI_MT16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MI_MT32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_MI_MT64 = [16, 16, 128, 1, 1, 4, 1, 1, 1]
# MT 32x32 on four waves.
_MI_MT32_W4 = [16, 16, 128, 1, 1, 1, 1, 2, 2]
# MT16x48 on one wave: three tiles along N make it a dual-period kernel at DepthU 128 and PGR 2.
_MI_MT16X48 = [16, 16, 128, 1, 1, 1, 3, 1, 1]


def _solution(gfx950_iim, assembler, params):
    params.pop("StreamK", None)
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid")
    return emit_solution(assembler, sol)


def _swizzled_a(gfx950_iim, mi, work_group, **over):
    params = make_params(gfx950_iim, mi, 512, 1, PrefetchLocalRead=1, WorkGroup=work_group, **over)
    params["ProblemType"]["SwizzleTensorA"] = True
    return params


@pytest.fixture(scope="module")
def kernels(gp_gfx950, gfx950_iim, assembler):
    def swizzled(mi, work_group):
        return _solution(gfx950_iim, assembler, _swizzled_a(gfx950_iim, mi, work_group))

    def dtva(scale2D, **over):
        return _solution(gfx950_iim, assembler, dtvaParams(
            gfx950_iim, scale2D, mi=_MI_MT16, WorkGroup=_WG_ONE_WAVE, depthU=512,
            AssertSummationElementMultiple=512, **over))

    def dual_period():
        params = make_params(gfx950_iim, _MI_MT16X48, 128, 2, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE)
        return _solution(gfx950_iim, assembler, params)

    def mt48x16():
        params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 3, 1, 1, 1], 256, 1, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE)
        return _solution(gfx950_iim, assembler, params)

    def tlu1_fp4():
        params = make_params(gfx950_iim, _MI_MT32, 256, 1, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE)
        params["ProblemType"].update(DataType="F4", TransposeA=False, TransposeB=True)
        return _solution(gfx950_iim, assembler, params)

    return {
        "dual-period": dual_period(),
        "mt48x16": mt48x16(),
        "tlu1-fp4": tlu1_fp4(),
        "mt16": swizzled(_MI_MT16, _WG_ONE_WAVE),
        "mt32": swizzled(_MI_MT32, _WG_ONE_WAVE),
        "mt64": swizzled(_MI_MT64, _WG_ONE_WAVE),
        "mt32w4": swizzled(_MI_MT32_W4, [16, 16, 1]),
        "dtva-1001": dtva(False),
        "dtva-1020": dtva(True),
        "dtva-multiwave": _solution(gfx950_iim, assembler, dtvaParams(gfx950_iim, False)),
    }


def _between(src, start):
    """Assembly text of one tensor's SRD set-up, from its comment to the SRD upper dword."""
    a = src.index("/* global read addresses: addresses %s */" % start)
    return src[a:src.index("Srd127_96", a)]


def _code(src, start):
    return code_lines(_between(src, start))


def _any(lines, pattern):
    return any(re.search(pattern, line) for line in lines)


# --- computeLoadSrd -------------------------------------------------------------------------


def test_single_block_a_limit_is_a_constant(kernels):
    lines = _code(kernels["mt16"], "a")
    assert "s_mov_b32 s[sgprSrdA+2], 8192" in lines
    assert not _any(lines, r"s_sub_u32 s\d+, s\d+, 1$"), "num_line sequence is still emitted"
    assert not _any(lines, r"s_min_u32")


def test_single_block_scale_limits_are_constants(kernels):
    for tc in ("mxsa", "mxsb"):
        lines = _code(kernels["mt16"], tc)
        assert _any(lines, r"s_mov_b32 s\[sgprSrd%s\+2\], 512$" % tc.upper()), tc
        # The mid-group tile start is one shift of WG, not a multiply, a shift and a size test.
        assert _any(lines, r"s_lshr_b32 s\d+, s\[sgprWorkGroup[01]\], 1$"), tc
        assert not _any(lines, r"s_min_u32"), tc


def test_whole_group_scale_tile_folds_without_a_shift(kernels):
    lines = _code(kernels["mt32"], "mxsa")
    assert _any(lines, r"s_mov_b32 s\[sgprSrdMXSA\+2\], 512$")
    assert _any(lines, r"s_mul_i32 s\d+, s\[sgprWorkGroup0\], s\[sgprStrideMXSA0I\]$")


def test_data_limit_with_one_byte_elements_skips_the_bpe_shift(kernels):
    lines = _code(kernels["mt16"], "b")
    assert _any(lines, r"s_add_u32 s\[sgprSrdB\+2\], s\d+, 512$")
    assert not _any(lines, r"s_lshl_b32 s\[sgprSrdB\+2\]")


def _run_tile_start(lines, regs):
    """Tiny SALU model of the three instructions that build the pre-shuffled tile start."""
    mask = (1 << 32) - 1
    for line in lines:
        op, _, rest = line.partition(" ")
        ops = [o.strip() for o in rest.split(",")]
        if op in ("s_mul_hi_u32", "s_mul_i32"):
            a, b = (regs[o] if o in regs else int(o, 0) for o in ops[1:])
            regs[ops[0]] = (a * b) >> 32 if op == "s_mul_hi_u32" else (a * b) & mask
        elif op == "s_lshl_b64":
            lo, hi = re.match(r"s\[(\d+):(\d+)\]", ops[0]).groups()
            value = (regs["s" + lo] | regs["s" + hi] << 32) << int(ops[2], 0)
            regs["s" + lo], regs["s" + hi] = value & mask, (value >> 32) & mask
    return regs


def test_folded_preshuffled_tile_start_keeps_the_high_word(kernels):
    lines = _code(kernels["mt16"], "a")
    start = next(i for i, line in enumerate(lines) if re.match(r"s_mul_hi_u32 s\d+, s\[sgprWorkGroup0\], s\[sgprStrideA0I\]", line))
    shift = re.fullmatch(r"s_lshl_b64 s\[(\d+):(\d+)\], s\[\1:\2\], 0x4", lines[start + 2])
    assert shift
    lo, hi = shift.groups()
    work_group, stride = 700000, 1 << 24
    regs = _run_tile_start(lines[start:start + 3], {"s[sgprWorkGroup0]": work_group, "s[sgprStrideA0I]": stride})
    tile_start = regs["s" + lo] | regs["s" + hi] << 32
    assert tile_start == (work_group * stride) << 4
    assert tile_start >= 1 << 32, "the case must exercise the high word"


def test_unfolded_preshuffled_tile_start_is_unchanged(kernels):
    lines = _code(kernels["mt32"], "a")
    assert _any(lines, r"s_mul_hi_u32 s\d+, s\d+, 16$")
    assert not _any(lines, r"s_lshl_b64")


# --- s_mul_u64_u32 ---------------------------------------------------------------------------


class _Pool:
    def checkOut(self, size, tag=None):
        return 40

    def checkIn(self, idx):
        pass


def _mul(src1, **kwargs):
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    stub = SimpleNamespace(vgprPool=_Pool(), states=SimpleNamespace(asmCaps={"HasSMulHi": True}))
    module = KernelWriterAssembly.s_mul_u64_u32(stub, sgpr(10), sgpr(11), sgpr(12), src1, **kwargs)
    return list(module.flatitems())


def test_mul_defaults_to_the_full_product():
    items = _mul(sgpr(7))
    assert [type(i) for i in items] == [SMulHIU32, SMulI32]


def test_low_only_mul_drops_the_high_word():
    items = _mul(sgpr(7), lowOnly=True)
    assert [type(i) for i in items] == [SMulI32]
    assert "s11" not in str(items[0])


def test_low_only_mul_by_a_power_of_two_is_a_shift():
    items = _mul(16, lowOnly=True)
    assert [type(i) for i in items] == [SLShiftLeftB32]
    assert "0x4" in str(items[0])
    assert [type(i) for i in _mul(48, lowOnly=True)] == [SMulI32]


# --- group span ------------------------------------------------------------------------------


def _span(monkeypatch, mxBlockA, mxBlockB, rowsA, rowsB):
    from tensilelite import KernelWriter
    rows = {"MXSA": rowsA, "MXSB": rowsB}
    monkeypatch.setattr(KernelWriter, "mxHostScaleRowsPerGroup", lambda kernel, tc: rows[tc])
    kernel = {"ProblemType": {"MXBlockA": mxBlockA, "MXBlockB": mxBlockB}}
    module = KernelWriter.KernelWriter.scaleGroupSpan(None, kernel)
    return [i for i in module.flatitems() if not isinstance(i, TextBlock) and "MXSB" in str(i)]


def test_equal_rows_copy_the_first_span(monkeypatch):
    items = _span(monkeypatch, 32, 32, 32, 32)
    assert [type(i) for i in items] == [SMovB32]
    assert "StridesMXSA" in str(items[0])


def test_wider_second_rows_shift_the_first_span(monkeypatch):
    items = _span(monkeypatch, 32, 32, 1, 32)
    assert [type(i) for i in items] == [SLShiftLeftB32]
    assert "s[sgprStridesMXSA], 5" in str(items[0])


@pytest.mark.parametrize("mxBlockB, rowsA, rowsB", [(16, 32, 32), (32, 32, 1)], ids=["other-block", "narrower-rows"])
def test_other_spans_are_recomputed(monkeypatch, mxBlockB, rowsA, rowsB):
    items = _span(monkeypatch, 32, mxBlockB, rowsA, rowsB)
    assert len(items) == 5
    assert not any("StridesMXSA" in str(i) for i in items)


# --- one-wave gates --------------------------------------------------------------------------


def _lane_masks(lines):
    return [line for line in lines if re.fullmatch(r"v_and_b32 v\d+, v\[vgprSerial\], 63", line)]


def _gr_offsets(src):
    start = src.index("GR Offset Calculation for Subtile")
    return code_lines(src[start:src.index("PRELOOP start", start)])


def test_one_wave_kernel_skips_the_lane_mask_of_the_gr_offsets(kernels):
    assert not _lane_masks(_gr_offsets(kernels["mt16"]))
    assert _lane_masks(_gr_offsets(kernels["mt32w4"]))


def _row_offset_ops(src):
    """Opcodes of the instructions that form the tiles' row offsets, from their comments."""
    start = src.index("GR Offset Calculation for Subtile")
    text = src[start:src.index("PRELOOP start", start)]
    return [line.split()[0] for line in text.splitlines() if re.search(r"// [AB]: row offset$", line)]


def test_one_wave_row_offsets_are_copies(kernels):
    assert not _any(_gr_offsets(kernels["mt16"]), r"v_mov_b32 v\d+, 0$"), "a zero row offset is still materialised"
    assert _row_offset_ops(kernels["mt16"]) == ["v_mov_b32", "v_mov_b32"]
    assert "v_add_u32" in _row_offset_ops(kernels["mt32w4"])


def test_one_wave_lds_write_base_is_one_move(kernels):
    lines = code_lines(kernels["mt16"])
    assert "s_mov_b32 s[sgprLocalWriteBaseAddrB], 0x2000" in lines
    assert not _any(lines, r"s_add_u32 s\[sgprLocalWriteBaseAddr(B|MXSA|MXSB)\], s\[sgprLocalWriteBaseAddr")
    multi = code_lines(kernels["mt32w4"])
    assert _any(multi, r"s_add_u32 s\[sgprLocalWriteBaseAddrB\], s\[sgprLocalWriteBaseAddrB\], 0x")


def test_one_wave_scale_lds_write_bases_are_the_local_read_offsets(kernels):
    src = kernels["mt16"]
    for tc in ("A", "B"):
        write = re.search(r"s_mov_b32 s\[sgprLocalWriteBaseAddrMXS%s\], (0x[0-9a-f]+)" % tc, src)
        read = re.search(r"s_mov_b32 s\d+, (0x[0-9a-f]+)\s+// scale: LDS offset for %s scale" % tc, src)
        assert write and read, tc
        assert int(write.group(1), 16) == int(read.group(1), 16), tc
    assert "s_mov_b32 s[sgprLocalWriteBaseAddrA], 0 " in src


def test_scale_group_span_feeds_the_offset_multiply_directly(kernels):
    lines = code_lines(kernels["mt16"])
    assert _any(lines, r"v_mul_lo_u32 v\d+, s\[sgprScaleGroupSpanMXSA\], v\d+$")
    assert not _any(lines, r"s_lshl_b32 s\d+, s\[sgprScaleGroupSpanMXS[AB]\], 0$")


@pytest.mark.parametrize("name", ["dtva-1001", "dtva-1020"])
def test_one_wave_dtv_offset_is_the_lane_shift(kernels, name):
    src = kernels[name]
    lines = code_lines(src[src.index("GR Offset Calculation for Subtile"):])
    assert _any(lines, r"v_lshlrev_b32 v\d+, 0x4, v\[vgprSerial\]$")
    assert "A DTV: lane id" not in src
    assert "A DTV: tile 0 row offset" not in src
    assert "A DTV: bytes per tile row block" not in src


def test_one_wave_dtv_rows_are_read_from_the_serial_id(kernels):
    lines = _gr_offsets(kernels["dtva-1001"])
    assert not _lane_masks(lines)
    assert not _any(lines, r"v_lshrrev_b32 v\d+, 0x6, v\[vgprSerial\]$"), "a wave id is still computed"
    # The B row id is the serial id divided by the 8 lanes of a row.
    assert _any(lines, r"v_lshrrev_b32 v\d+, 0x3, v\[vgprSerial\]$")
    assert _lane_masks(_gr_offsets(kernels["dtva-multiwave"]))


# --- entry ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mt16", "mt32", "mt32w4"])
def test_stagger_and_workgroup_counts_are_folded(kernels, name):
    lines = code_lines(kernels[name])
    assert _any(lines, r"s_lshr_b32 s\[sgprStaggerU\], s\d+, 0x10$")
    assert not _any(lines, r"s_and_b32 s\[sgprStaggerU\]")
    assert _any(lines, r"s_add_u32 s\[sgprNumWorkGroups0\], s\[sgprSizesFree\+0\], (15|31)$")
    assert not _any(lines, r"s_addc_u32 s\[sgprNumWorkGroups[01]\]")


# --- SRD limit and workgroup count replay -----------------------------------------------------

_U32 = (1 << 32) - 1
_SIZES = [1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 1000]
_STRIDE = 2048


class _Regs(defaultdict):
    """Scalar registers by name; workgroup ids, free sizes and strides are set from the case."""

    def __init__(self, work_group, size, stride):
        super().__init__(int)
        self.update({"s[sgprWorkGroup0]": work_group, "s[sgprWorkGroup1]": work_group,
                     "s[sgprSizesFree+0]": size, "s[sgprSizesFree+1]": size,
                     "s[sgprSizeI]": size, "s[sgprSizeJ]": size})
        self.stride = stride

    def __missing__(self, name):
        return self.stride if "Stride" in name else int(name, 0) if name[0].isdigit() else 0


_SALU = {
    "s_add_u32": lambda a, b: a + b,
    "s_sub_u32": lambda a, b: a - b,
    "s_min_u32": min,
    "s_mul_i32": lambda a, b: a * b,
    "s_lshl_b32": lambda a, b: a << b,
    "s_lshr_b32": lambda a, b: a >> b,
    "s_mov_b32": lambda a: a,
}


def _run_salu(lines, regs):
    """Run scalar instructions up to the tile-offset multiply."""
    for line in lines:
        name, _, operands = line.partition(" ")
        if name == "s_mul_hi_u32":
            break
        dst, *sources = [o.strip() for o in operands.split(",")]
        if "Stride" in dst:
            # The stride is derived from K in the section itself; the case supplies it instead.
            continue
        regs[dst] = _SALU[name](*[regs[source] for source in sources]) & _U32
    return regs


def _replay(lines, regs):
    """Srd+2 after the SRD set-up of a tensor."""
    _run_salu(lines, regs)
    return next(value for key, value in regs.items() if key.startswith("s[sgprSrd") and key.endswith("+2]"))


def _limit(group, macro_tile, work_group, size, extra, row_scale):
    """Closed form of the tile-boundary limit: num_line rows of stride, in groups, plus one K step."""
    tile_start = work_group * macro_tile // group
    num_line = min(-(-size // group) - tile_start, -(-macro_tile // group)) - 1
    return (num_line * _STRIDE * row_scale + extra) & _U32


def _work_groups(size, macro_tile):
    return range(-(-size // macro_tile))


# MT -> (kernel, tensor section, rows per group, DepthU K step in bytes, row scaling of the stride).
_LIMIT_CASES = [
    pytest.param("mt16", "mxsa", 32, 16, 512, 1, id="scale-mt16"),
    pytest.param("mt32", "mxsa", 32, 32, 512, 1, id="scale-mt32"),
    pytest.param("mt64", "mxsa", 32, 64, 512, 1, id="scale-mt64"),
    pytest.param("mt16", "a", 16, 16, 8192, 16, id="a-mt16"),
    pytest.param("mt32", "a", 16, 32, 8192, 16, id="a-mt32"),
    pytest.param("mt64", "a", 16, 64, 8192, 16, id="a-mt64"),
]


@pytest.mark.parametrize("name, tensor, group, macro_tile, extra, row_scale", _LIMIT_CASES)
def test_srd_limit_is_the_closed_form_for_every_workgroup(kernels, name, tensor, group, macro_tile, extra, row_scale):
    lines = _code(kernels[name], tensor)
    for size in _SIZES:
        for work_group in _work_groups(size, macro_tile):
            regs = _Regs(work_group, size, _STRIDE)
            assert _replay(lines, regs) == _limit(group, macro_tile, work_group, size, extra, row_scale), \
                (size, work_group)


def test_dual_period_single_block_limit_is_the_group_span(kernels):
    lines = _code(kernels["dual-period"], "mxsa")
    assert "s_mov_b32 s[sgprSrdMXSA+2], s[sgprStrideMXSA0I]" in lines
    assert not _any(lines, r"s_min_u32")
    # The wider scale tile of the same kernel keeps its size-dependent limit.
    assert _any(_code(kernels["dual-period"], "mxsb"), r"s_min_u32 s\d+, s\d+, 2$")


def test_non_unit_stride_data_keeps_the_high_word_of_the_tile_start(kernels):
    # The unit-stride tile start feeds the SRD base as a 64-bit value, so its high word is not dead.
    assert _any(_code(kernels["tlu1-fp4"], "a"), r"s_mul_hi_u32 s\d+, s\[sgprWorkGroup0\], 32$")


@pytest.mark.parametrize("name, macro_tile", [("mt16", 16), ("mt32", 32)])
def test_workgroup_count_is_the_ceiling_for_every_size(kernels, name, macro_tile):
    lines = [line for line in code_lines(kernels[name]) if line.startswith("s_") and "sgprNumWorkGroups0" in line]
    assert len(lines) >= 2
    for size in _SIZES + [macro_tile * 5, (1 << 32) - macro_tile]:
        regs = _run_salu(lines[:2], _Regs(0, size, 0))
        assert regs["s[sgprNumWorkGroups0]"] == -(-size // macro_tile), size
    # The add wraps for a size within MT - 1 of 2^32, the bound shared with the SRD limit math.
    regs = _run_salu(lines[:2], _Regs(0, (1 << 32) - macro_tile + 1, 0))
    assert regs["s[sgprNumWorkGroups0]"] != -(-((1 << 32) - macro_tile + 1) // macro_tile)


@pytest.mark.parametrize("name, divided", [("dual-period", 1), ("mt48x16", 0)])
def test_workgroup_count_of_a_non_power_of_two_macrotile_keeps_the_division(kernels, name, divided):
    # The shift only holds for power-of-two macrotiles, so both dimensions fall back together.
    lines = code_lines(kernels[name])
    assert not _any(lines, r"s_lshr_b32 s\[sgprNumWorkGroups[01]\], s\[sgprNumWorkGroups[01]\], 0x[0-9a-f]+$")
    assert _any(lines, r"s_addc_u32 s\[sgprNumWorkGroups%d\]" % divided)


# --- one-wave fp6 -------------------------------------------------------------------------------


def test_one_wave_fp6_keeps_the_zero_row_offset(gp_gfx950, gfx950_iim, assembler):
    # The fp6 row offsets are read by their own emitter, so the zero is not folded away there.
    src = subtile_fp6_test_helpers.emit(gfx950_iim, assembler, _MI_MT32, 256, WorkGroup=_WG_ONE_WAVE)
    for tc in "AB":
        assert "%s: single wave, row offset 0" % tc in src
