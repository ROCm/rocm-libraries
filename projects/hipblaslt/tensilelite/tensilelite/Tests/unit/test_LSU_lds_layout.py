# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the LDS layout of the LocalSplitU reduction."""
import re

import numpy as np
import pytest

from tensilelite.Components.LSU import LSUOn
from tensilelite.SolutionStructs.segment_interleave import SEG
from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401
from test_PrefetchAcrossPersistent import _emit_asm

GFX1250 = (12, 5, 0)
KIB = 1024
BIG_LDS = 256 * KIB


def _store_ranges(isa, dataPerWave, numWaves, lsu, ldsNumBytes=BIG_LDS, ldsOffset=0):
    """{(wave_id, writer lsu_id, reader lsu_id): (begin, end)} of every written block."""
    mode, waveStride, lsuStride = LSUOn.ldsLayout(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset)
    size = dataPerWave // lsu
    out = {}
    for w in range(numWaves):
        for src in range(lsu):
            for dst in range(lsu):
                if mode == "lsu4":
                    base = ((src ^ dst) & 1) * SEG + (src >> 1) * dataPerWave
                else:
                    base = ldsOffset + w * waveStride + src * lsuStride
                begin = base + dst * size
                out[w, src, dst] = (begin, begin + size)
    return mode, out


@pytest.mark.parametrize("isa", [GFX1250, (9, 5, 0)])
@pytest.mark.parametrize("lsu", [2, 4])
@pytest.mark.parametrize("numWaves", [1, 2, 4])
@pytest.mark.parametrize("dataPerWave", [8 * KIB, 16 * KIB, 24 * KIB, 32 * KIB])
def test_blocks_do_not_overlap_and_stay_within_lds(isa, lsu, numWaves, dataPerWave):
    lds = max(BIG_LDS, dataPerWave * numWaves * lsu)
    _, ranges = _store_ranges(isa, dataPerWave, numWaves, lsu, ldsNumBytes=lds)
    blocks = sorted(ranges.values())
    assert all(prev[1] <= cur[0] for prev, cur in zip(blocks, blocks[1:]))
    assert blocks[-1][1] <= lds


@pytest.mark.parametrize("dataPerWave", [8 * KIB, 12 * KIB, 16 * KIB])
def test_lsu2_small_scratch_separates_even_and_odd_waves_across_segments(dataPerWave):
    mode, ranges = _store_ranges(GFX1250, dataPerWave, 2, 2)
    assert mode == "wave"
    segs = {0: set(), 1: set()}
    for (w, _, _), (begin, end) in ranges.items():
        segs[w].update(range(begin // SEG, (end - 1) // SEG + 1))
    assert not segs[0] & segs[1]


@pytest.mark.parametrize("dataPerWave", [8 * KIB, 16 * KIB])
def test_lsu4_small_scratch_separates_ports_for_both_store_and_load(dataPerWave):
    mode, ranges = _store_ranges(GFX1250, dataPerWave, 1, 4)
    assert mode == "lsu4"

    def segments(blocks):
        return {seg for begin, end in blocks for seg in range(begin // SEG, (end - 1) // SEG + 1)}

    for step in range(4):
        # Store: every writer stores the piece of reader `step`.
        even, odd = (segments(ranges[0, src, step] for src in port) for port in ((0, 2), (1, 3)))
        assert not even & odd
        # Load: every reader loads its piece from writer `step`.
        even, odd = (segments(ranges[0, step, dst] for dst in port) for port in ((0, 2), (1, 3)))
        assert not even & odd


@pytest.mark.parametrize("isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset", [
    ((9, 5, 0), 8 * KIB, 2, 2, BIG_LDS, 0),        # non-gfx1250
    (GFX1250, 18 * KIB, 2, 2, BIG_LDS, 0),         # total 72K > 64K
    (GFX1250, 32 * KIB, 2, 2, BIG_LDS, 0),         # total 128K > 64K
    (GFX1250, 24 * KIB, 1, 4, BIG_LDS, 0),         # total 96K > 64K
    (GFX1250, 16 * KIB, 2, 2, 80 * KIB, 0),        # seg1 would exceed ldsNumBytes (64K+32K > 80K)
    (GFX1250, 16 * KIB, 1, 4, 80 * KIB, 0),        # seg1 would exceed ldsNumBytes (64K+32K > 80K)
    (GFX1250, 8 * KIB, 2, 2, BIG_LDS, 16 * KIB),   # nonzero ldsOffset (PAP)
])
def test_default_layout_is_kept_when_relayout_does_not_apply(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset):
    assert LSUOn.ldsLayout(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset) == (
        "default", dataPerWave, dataPerWave * numWaves
    )


# ---- the reduction itself: run the emitted LSU code of every wave and look at the FP32 sums ----

LANES = 32

_LSU_KERNELS = {
    "lsu4_mt64x32": ("lsu4", dict(mi=[16, 16, 128, 1, 1, 4, 2, 1, 1], WorkGroup=[4, 4, 4], LocalSplitU=4)),
    "lsu4_mt64x64": ("lsu4", dict(mi=[16, 16, 128, 1, 1, 4, 4, 1, 1], WorkGroup=[4, 4, 4], LocalSplitU=4)),
    "lsu2_mt64x64": ("wave", dict(mi=[16, 16, 128, 1, 1, 4, 2, 1, 2], WorkGroup=[4, 8, 2], LocalSplitU=2)),
}


class _LsuReduction:
    """Interpreter for the LocalSplitU write/read/reduction code of one emitted kernel."""

    def __init__(self, asm):
        begin = asm.index(".set vgprLsuReduction,")
        end = asm.index(".set vgprValuC,", begin)
        self.symbols = {}
        for name, value in re.findall(r"^\s*\.set\s+(\w+),\s*(\S+)\s*$", asm[:begin], re.M):
            if value != "UNDEF":
                self.symbols[name] = value
        size = int(re.search(r"Size of vgprLsuReduction is (\d+)", asm[begin:end])[1])
        self.code = []
        for line in asm[begin:end].splitlines():
            line = line.split("//")[0].strip()
            if line.startswith(".set"):
                name, value = re.fullmatch(r"\.set\s+(\w+),\s*(\S+)", line).groups()
                self.symbols[name] = value
            elif re.match(r"[vs]_|ds_", line):
                self.code.append(line)
        self.numAcc = 1 + max(int(n) for n in re.findall(r"copy acc\[(\d+)\]", asm[begin:end]))
        self.acc = self._number("vgprValuC")
        self.out = slice(self._number("vgprLsuReduction"), self._number("vgprLsuReduction") + size)

    def _number(self, expr):
        # "N-256" is register N reached through s_set_vgpr_msb; the text already has the full index.
        expr = re.sub(r"-(?:256|512|768)$", "", expr)
        return sum(int(t, 0) if t[0].isdigit() else self._number(self.symbols[t]) for t in expr.split("+"))

    def _regs(self, operand):
        m = re.fullmatch(r"([vs])(?:(\d+)|\[([^:\]]+)(?::([^\]]+))?\])", operand)
        assert m, operand
        first = self._number(m[2] or m[3])
        return m[1], first, (self._number(m[4]) if m[4] else first) - first + 1

    def run(self, partials):
        """partials[wave, acc, lane] (float32) -> reduced [wave, reg, lane] (float32)."""
        numWaves = len(partials)
        vgprs = np.zeros((numWaves, 1024, LANES), np.uint32)
        sgprs = np.zeros((numWaves, 128), np.uint32)
        lds = np.full(BIG_LDS // 4, 0x7fc00000, np.uint32)  # NaN: reading an unwritten word shows
        written = np.zeros(BIG_LDS // 4, bool)
        serial = self._regs("v[vgprSerial]")[1]
        for w in range(numWaves):
            vgprs[w, serial] = w * LANES + np.arange(LANES)
            vgprs[w, self.acc:self.acc + self.numAcc] = partials[w].view(np.uint32)
        for line in self.code:
            op, _, rest = line.partition(" ")
            offset = re.search(r"\s+offset:(\d+)", rest)
            args = [a.strip() for a in (rest[:offset.start()] if offset else rest).split(",")]
            for w in range(numWaves):
                self._step(op, args, int(offset[1]) if offset else 0, vgprs[w], sgprs[w], lds, written)
        return vgprs[:, self.out].view(np.float32)

    def _step(self, op, args, offset, v, s, lds, written):
        def src(operand):
            if not re.match(r"[vs](\d|\[)", operand):
                return np.uint32(int(operand, 0))
            kind, reg, _ = self._regs(operand)
            return v[reg] if kind == "v" else s[reg]

        if op.startswith(("ds_store_b", "ds_load_b")):
            store = op.startswith("ds_store")
            addr, data = args if store else reversed(args)
            _, reg, count = self._regs(data)
            words = (src(addr) + offset) // 4
            for r in range(count):
                if store:
                    assert not written[words + r].any(), "LDS word stored twice"
                    lds[words + r], written[words + r] = v[reg + r], True
                else:
                    v[reg + r] = lds[words + r]
        elif op.startswith("v_"):
            op = re.sub(r"_e(?:32|64)$", "", op)
            a = [src(x) for x in args[1:]]
            v[self._regs(args[0])[1]] = {
                "v_mov_b32": lambda x: x,
                "v_and_b32": lambda x, y: x & y,
                "v_xor_b32": lambda x, y: x ^ y,
                "v_lshrrev_b32": lambda n, x: x >> n,
                "v_mul_lo_u32": lambda x, y: x * y,
                "v_add_nc_u32": lambda x, y: x + y,
                "v_lshl_add_u32": lambda x, n, y: (x << n) + y,
                "v_add_f32": lambda x, y: (x.view(np.float32) + y.view(np.float32)).view(np.uint32),
            }[op](*a)
        elif op == "s_mov_b32":
            s[self._regs(args[0])[1]] = src(args[1])
        else:
            assert re.match(r"s_(nop|wait|barrier|set_vgpr_msb|delay_alu)", op), op


@pytest.fixture(params=sorted(_LSU_KERNELS))
def lsu_reduction(request, _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):  # noqa: F811
    """(LocalSplitU, relayout kernel, the same kernel with the default layout)."""
    expectedMode, params = _LSU_KERNELS[request.param]
    layout, modes = LSUOn.ldsLayout, []

    def emit(ldsLayout):
        monkeypatch.setattr(LSUOn, "ldsLayout", staticmethod(ldsLayout))
        sol, asm = _emit_asm(gfx1250_iim, assembler, DepthU=1024, StreamK=0, StreamKForceDPOnly=0, **params)
        assert sol["Valid"] and asm, capsys.readouterr().out
        return _LsuReduction(asm)

    def recorded(*args):
        modes.append(layout(*args)[0])
        return layout(*args)

    relayout = emit(recorded)
    assert set(modes) == {expectedMode}
    default = emit(lambda isa, dataPerWave, numWaves, *_: ("default", dataPerWave, dataPerWave * numWaves))
    return params["LocalSplitU"], relayout, default


def test_reduction_adds_the_writers_in_order(lsu_reduction):
    """FP32 addition is not associative: any other order than 0, 1, 2, 3 overflows to +-Inf here."""
    lsu, relayout, _ = lsu_reduction
    big = np.float32(2.0 ** 127)
    writers = np.array([big, -big, big, -big], np.float32)[:lsu]
    waves = np.repeat(writers, 4 // lsu)
    partials = np.broadcast_to(waves[:, None, None], (4, relayout.numAcc, LANES)).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        assert (relayout.run(partials) == 0).all()


def test_reduction_is_bitwise_identical_to_the_default_layout(lsu_reduction):
    _, relayout, default = lsu_reduction
    rng = np.random.default_rng(0)
    shape = (4, relayout.numAcc, LANES)
    partials = np.ldexp(rng.uniform(-1, 1, shape), rng.integers(-12, 12, shape)).astype(np.float32)
    result = relayout.run(partials)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result.view(np.uint32), default.run(partials).view(np.uint32))
