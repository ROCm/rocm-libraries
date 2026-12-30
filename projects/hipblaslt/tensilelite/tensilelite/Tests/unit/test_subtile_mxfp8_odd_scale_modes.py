# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Scale schemes for odd MIWaveTile on the mxfp8 subtile path (gfx950).

An odd per-wave MMA-tile count lets a wave or workgroup start in the second
half of a 32-row scale swizzle group (start parity p).  The kernel reads the
aligned group dwords of its tiles and resolves p with the scheme its tile and
wave counts give (SubtileScaleEmit.oddScaleScheme), decided once per kernel;
a kernel the scheme cannot serve is rejected by Solution validation or is an
error (OddScaleSchemeError), never another scheme.

  perm     one aligned ds_read_b32 per tile pair, then one in-place v_perm_b32
           per register; tile t then uses register t//2, byte t%2 + 2*phase.
           One wave in the dimension, or one tile per wave.
  modtile  wave w owns tiles w*(n-1) .. w*(n-1)+n-2 and the mod tile W*(n-1)+w;
           only the mod tile's dword is fixed up.  Several waves, 3+ tiles.

These tests pin:
  * a pure-Python model of the permute: for every odd tile count and both
    parities each tile ends up at the byte the even operand rule selects;
  * the selector constants and the scheme rule, and that Solution validation
    rejects what the rule's schemes refuse;
  * the emitted structure: aligned group reads through one address register,
    exactly one fix-up per register read, none in loop copies that do not
    read, the MFMA operand rule, the two parity sources (per-wave vgpr,
    workgroup sgpr), the placement at the first consumer, and the even cut of
    a partitioned odd dimension;
  * the errors: a schedule or a global-read path that cannot serve the decided
    scheme (hard errors), and the register limits only the emission knows,
    which drop the kernel with error code -2 like any register overflow.
"""

import re
import types

import pytest

from subtile_mxfp8_odd_test_helpers import (
    BOTH_PATHS as _BOTH_PATHS, DUAL_PERIOD as _DU128, SINGLE_PERIOD as _DU256,
    emit as _base_emit, loop_regions as _regions, make_params as _make_params, solve as _solve)
from tensilelite.Components.Subtile import SubtileModTileStore as MTS
from tensilelite.Components.Subtile import SubtileScaleEmit as SSE

pytestmark = pytest.mark.unit

_ODD_M5_2W = [16, 16, 128, 1, 1, 5, 4, 2, 2]   # MT160x128: 5 A tiles per wave, two waves in M
_ODD_M5_1W = [16, 16, 128, 1, 1, 5, 4, 1, 2]   # MT80x128: one wave in M (workgroup parity)
_BOTH_ODD_2W = [16, 16, 128, 1, 1, 5, 5, 2, 2]  # MT160x160
_SKINNY_M = [16, 16, 128, 1, 1, 1, 4, 1, 4]    # MT16x256: one tile in M
_ODD_M9_2W = [16, 16, 128, 1, 1, 9, 8, 2, 2]   # MT288x256: partitioned at 4+5, D accumulators spill
_ODD_M9_1W = [16, 16, 128, 1, 1, 9, 8, 1, 2]   # MT144x256: one wave in M, partitioned
_BOTH_ODD_1W = [16, 16, 128, 1, 1, 5, 5, 1, 1]  # MT80x80: one wave in both dimensions


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _perm_selector(parity):
    """v_perm_b32 selector of the "perm" fix-up for start parity 0 or 1."""
    return SSE.SCALE_PERM_SEL_IDENTITY + parity * SSE.SCALE_PERM_SEL_DELTA


def _mod_owned_tiles(waves, waveTiles, wave):
    """Macrotile tile indices wave `wave` owns under "modtile", in slot order (pair part, then the mod tile)."""
    return [wave * (waveTiles - 1) + i for i in range(waveTiles - 1)] + [waves * (waveTiles - 1) + wave]


def _mod_valid_rows(waves, waveTiles, wave, valid, tileRows):
    """Rows of a wave's slots that are in range when `valid` rows of the macrotile are, counted in slot order."""
    pair = min(max(valid - wave * (waveTiles - 1) * tileRows, 0), (waveTiles - 1) * tileRows)
    mod = min(max(valid - (waves * (waveTiles - 1) + wave) * tileRows, 0), tileRows)
    return pair + mod


def _perm_b32(src0, src1, sel):
    """v_perm_b32: selector byte 0..3 picks a byte of src1, 4..7 of src0."""
    data = src1.to_bytes(4, "little") + src0.to_bytes(4, "little")
    return int.from_bytes(bytes(data[b & 7] for b in sel.to_bytes(4, "little")), "little")


def _group_dword(scale, group):
    """LDS dword of one swizzle group: [tile0 K0, tile1 K0, tile0 K1, tile1 K1]."""
    return int.from_bytes(bytes([scale(2 * group, 0), scale(2 * group + 1, 0),
                                 scale(2 * group, 1), scale(2 * group + 1, 1)]), "little")


def _scale(tile, phase):
    """A distinct byte per (macrotile tile, K phase)."""
    return (17 * tile + 101 * phase + 3) & 0xFF


@pytest.mark.parametrize("parity", [0, 1])
def test_selector_constants(parity):
    assert SSE.SCALE_PERM_SEL_IDENTITY == 0x03020100
    assert SSE.SCALE_PERM_SEL_DELTA == 0x03010301
    assert _perm_selector(parity) == (0x03020100, 0x06030401)[parity]
    # identity for a start on a group boundary
    assert _perm_b32(0xAABBCCDD, 0x11223344, _perm_selector(0)) == 0x11223344


@pytest.mark.parametrize("numTiles", [1, 3, 5, 7, 9, 11, 13, 15])
@pytest.mark.parametrize("firstTile", [0, 1, 6, 7, 9, 18])
def test_perm_model_gives_the_even_operand_rule(numTiles, firstTile):
    """Aligned group reads + ascending in-place permute put tile t at register t//2, byte t%2 + 2*phase."""
    parity, firstGroup = firstTile & 1, firstTile >> 1
    sel = _perm_selector(parity)
    numRegs = (numTiles + 1) // 2
    regs = [_group_dword(_scale, firstGroup + i) for i in range(numRegs)]
    for i in range(numRegs):
        nxt = regs[i + 1] if i + 1 < numRegs else regs[i]
        regs[i] = _perm_b32(nxt, regs[i], sel)
    for t in range(numTiles):
        for phase in (0, 1):
            got = regs[t // 2].to_bytes(4, "little")[t % 2 + 2 * phase]
            assert got == _scale(firstTile + t, phase), (numTiles, firstTile, t, phase)


def test_perm_applied_twice_corrupts_a_mid_group_start():
    """Why the fix-up must run exactly once per read."""
    sel = _perm_selector(1)
    regs = [_group_dword(_scale, g) for g in range(2)]
    once = [_perm_b32(regs[1], regs[0], sel), _perm_b32(regs[1], regs[1], sel)]
    twice = [_perm_b32(once[1], once[0], sel), _perm_b32(once[1], once[1], sel)]
    assert once[0].to_bytes(4, "little")[0] == _scale(1, 0)
    assert twice[0] != once[0]
    # ... and is harmless (identity) for a start on a group boundary
    sel0 = _perm_selector(0)
    assert _perm_b32(regs[1], _perm_b32(regs[1], regs[0], sel0), sel0) == regs[0]


# ---------------------------------------------------------------------------
# The scheme rule
# ---------------------------------------------------------------------------
def _kernel(waveTile, pt=None, waveGroup=(1, 1)):
    return {"MIWaveTile": list(waveTile), "MIWaveGroup": list(waveGroup), "UseSubtileImpl": True,
            "ISA": (9, 5, 0), "MXScaleFormat": "HostPreSwizzle",
            "ProblemType": pt or {"TransposeA": True, "TransposeB": False, "MXBlockA": 32, "MXBlockB": 32},
            # what the "modtile" rule reads of a kernel (as an mxfp8 TN kernel has them)
            "_ABTilePairA": "AB_B8", "_ABTilePairB": "AB_B8", "PackedC1IndicesX": [1], "CompactLoopStore": False}


def _writer(kernel):
    """What the readers of the decision need of a kernel writer: its per-kernel state."""
    return types.SimpleNamespace(states=types.SimpleNamespace(kernel=kernel, oddScaleScheme=SSE.oddScaleSchemes(kernel)))


@pytest.mark.parametrize("waveTile,waveGroup,schemes", [
    ((5, 4), (2, 2), ("modtile", None)),          # several waves, 3+ tiles; an even dimension has no scheme
    ((5, 5), (2, 2), ("modtile", "modtile")),
    ((3, 15), (2, 4), ("modtile", "modtile")),
    ((5, 5), (1, 1), ("perm", "perm")),           # one wave: the mod tiles are what several waves share
    ((5, 5), (1, 4), ("perm", "modtile")),
    ((5, 5), (4, 1), ("modtile", "perm")),
    ((1, 4), (1, 4), ("perm", None)),             # one tile per wave: the one-register "perm" ...
    ((1, 1), (1, 1), ("perm", "perm")),
    ((1, 9), (2, 2), ("perm", "modtile")),        # ... on several waves as well
    ((4, 4), (2, 2), (None, None)),
])
def test_scheme_rule(waveTile, waveGroup, schemes):
    from tensilelite.Common.DataType import DataType
    kernel = _kernel(waveTile, {"TransposeA": True, "TransposeB": False, "DestDataType": DataType("b"),
                                "MXBlockA": 32, "MXBlockB": 32}, waveGroup)
    assert SSE.oddScaleSchemes(kernel) == schemes
    for dim, scheme in enumerate(schemes):
        assert SSE.isOddScaleDim(kernel, dim) == (scheme is not None)
        if scheme is not None:
            assert SSE.oddScaleScheme(kernel, dim) == scheme and SSE.oddScaleSchemeRefusal(kernel, dim) is None


# ---------------------------------------------------------------------------
# Emitted structure
# ---------------------------------------------------------------------------
#
# The structure is read from the instructions: which registers are scale
# registers follows from the MFMAs' scale operands, a scale read is a
# ds_read_b32 through an address register such a read uses, a fix-up is a
# v_perm_b32 on a scale register, and the tile of an MFMA follows from its
# accumulator.  Comments are not looked at.  (The loop bodies are found by the
# markers the writer brackets them with, subtile_mxfp8_odd_test_helpers.loop_regions.)
_MFMA_RE = re.compile(r"^v_mfma_scale\S* (\S+), \S+, \S+, \S+, (v\d+), (v\d+) op_sel:\[(\d),(\d)\] op_sel_hi:\[(\d),(\d)\]", re.M)
_READ_RE = re.compile(r"^ds_read_b32 (v\d+), (v\d+) offset:(\d+)", re.M)
_PERM_RE = re.compile(r"^v_perm_b32 (v\d+), (v\d+), (v\d+), (v\d+)", re.M)
_WAIT_LR = "s_waitcnt lgkmcnt(0)"
_KERNELS = []     # (source, MatrixInstruction) of the kernels emitted last, newest first


def _emit(gfx950_iim, assembler, mi, **over):
    src = _base_emit(gfx950_iim, assembler, mi, **over)
    _KERNELS.insert(0, (src, list(mi)))
    del _KERNELS[12:]
    return src


def _dropped(gfx950_iim, assembler, mi, errorTolerant=False, **over):
    """(error code, source) of one kernel on a fresh writer, for kernels that are expected not to generate."""
    import tensilelite.KernelWriterAssembly as KWA
    from tensilelite.Common.Types import DebugConfig
    writer = KWA.KernelWriterAssembly(assembler, DebugConfig(), errorTolerant=errorTolerant)
    return _generate_on(writer, gfx950_iim, assembler, mi, **over)


class _Mfma:
    """One MFMA: scale registers, byte selects, K phases and the MMA tile (a, b) its accumulator belongs to."""
    def __init__(self, m, tilesM):
        self.pos, self.sa, self.sb = m.start(), m.group(2), m.group(3)
        self.selA, self.selB, self.hiA, self.hiB = (int(m.group(i)) for i in (4, 5, 6, 7))
        acc = re.match(r"acc\[(\d+):", m.group(1))
        # a D tile that spilled into the vgprs has no accumulator to tell its index by
        self.a, self.b = divmod(int(acc.group(1)) // 4, tilesM)[::-1] if acc else (None, None)

    def scale(self, tc):
        """(register, byte select, K phase, tile along the tensor's dimension)"""
        return (self.sa, self.selA, self.hiA, self.a) if tc == "MXSA" else (self.sb, self.selB, self.hiB, self.b)


class _Scale:
    """The scale path of one tensor (MXSA / MXSB) of a kernel.

    A register is the tensor's where an MFMA of the same loop body takes it as that tensor's scale operand
    (registers are reassigned between the main loop and the tail).  The address registers of its reads and the
    selector of its fix-ups follow from those and hold for the whole kernel.
    """
    def __init__(self, src, mi, tc):
        self.tc, self.tilesM = tc, mi[5]
        self.addrs, self.selectors, self.loopRegs = set(), set(), set()
        offsets = {}
        for name, text in _regions(src).items():
            mine = self.operands(text)
            if not name.startswith("TAILLOOP"):
                self.loopRegs |= mine
            self.addrs |= {m.group(2) for m in _READ_RE.finditer(text) if m.group(1) in mine}
            self.selectors |= {m.group(4) for m in _PERM_RE.finditer(text) if m.group(1) in mine}
        for m in _READ_RE.finditer(src):
            if m.group(2) in self.addrs:
                offsets.setdefault(m.group(2), set()).add(int(m.group(3)))
        # the pair dwords are read at successive offsets through one register; a wave's mod tile through its own
        self.pairAddr = max(sorted(offsets), key=lambda a: len(offsets[a])) if offsets else None
        self.modAddr = next((a for a in sorted(offsets) if a != self.pairAddr), None)
        self.offsets = sorted(offsets.get(self.pairAddr, ()))

    def mfmas(self, text):
        return [_Mfma(m, self.tilesM) for m in _MFMA_RE.finditer(text)]

    def operands(self, text):
        """Registers the MFMAs of `text` take as this tensor's scale operand and not as the other tensor's."""
        mf = self.mfmas(text)
        mine, other = {m.sa for m in mf}, {m.sb for m in mf}
        return mine - other if self.tc == "MXSA" else other - mine

    def reads(self, text):
        """[(position, destination, address register, pair index or None for the mod tile)]"""
        return [(m.start(), m.group(1), m.group(2), self.offsets.index(int(m.group(3))) if m.group(2) == self.pairAddr else None)
                for m in _READ_RE.finditer(text) if m.group(2) in self.addrs]

    def fixes(self, text):
        """[(position, destination, src0, src1, selector)]"""
        return [(m.start(),) + m.groups() for m in _PERM_RE.finditer(text) if m.group(4) in self.selectors]

    def index(self, text, reg):
        """Pair index of a scale register: the rank of the offset its dword is read at (by the read nearest before `text` ends)."""
        return [i for _, dst, addr, i in self.reads(text) if dst == reg and addr == self.pairAddr][-1]


def _scale_path(text, tc):
    """(the scale path of the kernel `text` is (a part of), the kernel's source)"""
    src, mi = next((src, mi) for src, mi in _KERNELS if text in src)
    return _Scale(src, mi, tc), src


def _uses_mod_tile(src, tc):
    """Does the kernel read a mod tile of tc: one scale dword through an address register of its own?"""
    return _scale_path(src, tc)[0].modAddr is not None


def _mod_fixups(text, tc):
    """[(destination, src0, src1)] of the fix-ups of a "modtile" tensor."""
    sc, _ = _scale_path(text, tc)
    return [f[1:4] for f in sc.fixes(text)] if sc.modAddr is not None else []


def _gr_follows_ownership(src, tc, waves, waveTiles):
    """Is the last global-read strip of a wave its mod tile: a per-wave strip offset W*(n-1) - p*(n-2) tiles, times the row stride?"""
    base, perWave = SSE.modTileDistance(waves, waveTiles)
    stride = "A0I" if tc == "MXSA" else "B1J"
    return bool(re.search(r"^s_mul_i32 (s\d+), \1, 0x%x\b[^\n]*\ns_sub_u32 \1, 0x%x, \1\b[^\n]*\n(?:s_mul_i32 s\d+, \1, s\[sgprStride%s\][^\n]*\n)+"
                          % (perWave * 16, (base + waveTiles - 1) * 16, stride), src, re.M))


def _guard_counts_slots(src, tc, waveTiles):
    """Does the edge guard of the dimension count a wave's valid rows / columns in slot order: pair part (clamped) + mod tile?"""
    guard = r"s\[sgprSubtile%sGuard\]" % ("M" if tc == "MXSA" else "N")
    return bool(re.search(r"^s_min_u32 %s, %s, %d\b[^\n]*\ns_add_u32 %s, %s, s\d+\b" % (guard, guard, (waveTiles - 1) * 16, guard, guard), src, re.M))


def _dist_entries(text, waves, waveTiles):
    """[(sgpr, "rows" | "columns", end position)] of the computations of a mod tile's per-wave distance (W-1)*(n-1) - w*(n-2) tiles."""
    base, perWave = SSE.modTileDistance(waves, waveTiles)
    pat = re.compile(r"^v_readfirstlane_b32 (s\d+), v\[vgprSerial\][^\n]*\ns_lshr_b32 \1, \1, \d+\b[^\n]*\n(s_and_b32 \1, \1, \d+\b[^\n]*\n)?"
                     r"s_mul_i32 \1, \1, %d\b[^\n]*\ns_sub_u32 \1, %d, \1\b[^\n]*\n" % (perWave * 16, base * 16), re.M)
    return [(m.group(1), "rows" if m.group(2) else "columns", m.end()) for m in pat.finditer(text)]


def _address_moves(text):
    """[(address vgpr, sgpr)] of the "v_add_u32 a, a, s ... v_sub_u32 a, a, s" pairs: an address moved onto a mod tile and back."""
    return [(m.group(1), m.group(2)) for m in
            re.finditer(r"^v_add_u32 (v\d+), \1, (s\d+)\b[^\n]*\n(?:(?!v_add_u32 \1, \1,)[^\n]*\n)*?v_sub_u32 \1, \1, \2\b", text, re.M)]


def _scale_reads(text, tc):
    """Sorted [(pair index, address register)] of the pair-dword reads of tc."""
    sc, _ = _scale_path(text, tc)
    return sorted({(i, addr) for _, _, addr, i in sc.reads(text) if i is not None and addr == sc.pairAddr})


def _fixups(text, tc):
    """[(pair index, destination, src0, src1, selector)] of the "perm" fix-ups of tc, in emission order."""
    sc, src = _scale_path(text, tc)
    if sc.modAddr is not None:
        return []
    return [(sc.index(src[:src.index(text) + pos], dst), dst, src0, src1, sel) for pos, dst, src0, src1, sel in sc.fixes(text)]


def _check_region(text, tc, numTiles):
    """A region that reads tc's scales fixes each register once, after the reads; one that does not, never."""
    sc, _ = _scale_path(text, tc)
    reads = [(i, dst, addr) for _, dst, addr, i in sc.reads(text)]
    fixes = _fixups(text, tc)
    numRegs = (numTiles + 1) // 2
    if not reads:
        return 0, fixes
    assert len(reads) % numRegs == 0
    assert len({r[2] for r in reads}) == 1, "one address register"
    assert len(fixes) == len(reads), "one fix-up per scale register read"
    for i in range(0, len(reads), numRegs):
        regs = [r[1] for r in reads[i:i + numRegs]]
        assert [r[0] for r in reads[i:i + numRegs]] == list(range(numRegs))
        chunk = fixes[i:i + numRegs]
        assert [f[0] for f in chunk] == list(range(numRegs)), "ascending pair order"
        for j, (_, dst, src0, src1, _sel) in enumerate(chunk):
            assert dst == src1 == regs[j]
            assert src0 == (regs[j + 1] if j + 1 < numRegs else regs[j])
    return len(reads) // numRegs, fixes


def _first_use(sc, text):
    """{scale register: (position, tile) of the first MFMA of `text` that uses it}"""
    out = {}
    for m in sc.mfmas(text):
        reg, _, _, tile = m.scale(sc.tc)
        out.setdefault(reg, (m.pos, tile))
    return out


@_BOTH_PATHS
def test_even_dimensions_emit_no_fixup(gp_gfx950, gfx950_iim, assembler, path):
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], **path)
    assert "v_perm_b32" not in src


def test_perm_structure_dual_period(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W, **_DU128)
    # three aligned group reads through one address register; the even N dim is untouched
    assert [i for i, _ in _scale_reads(src, "MXSA")] == [0, 1, 2]
    assert len({r for _, r in _scale_reads(src, "MXSA")}) == 1
    assert _scale_reads(src, "MXSB") and not _fixups(src, "MXSB")
    regions = _regions(src)
    counts = {name: _check_region(text, "MXSA", 5)[0] for name, text in regions.items()}
    # one scale epoch = two data iterations: read (and fix) in the first body only
    assert counts["MAINLOOP_C0"] == 1 and counts["MAINLOOP_C1"] == 0, counts
    assert not _fixups(regions["MAINLOOP_C1"], "MXSA")
    for name, text in regions.items():
        if counts[name] == 0:
            assert not _fixups(text, "MXSA"), "fix-up in %s, which reads no scales" % name
    assert counts["TAILLOOP"] == 1
    assert sum(counts.values()) >= 4      # main loop, two exit paths, tail
    # selector: the workgroup's parity (one wave in M), identity + p * delta, in a vgpr
    assert re.search(r"v_mov_b32 v\d+, s\[sgprScaleStartParityMXSA\]", src)
    assert re.search(r"v_mov_b32 v\d+, 0x3010301\s", src) and re.search(r"v_mov_b32 v\d+, 0x3020100\s", src)
    sels = {f[4] for f in _fixups(src, "MXSA")}
    assert len(sels) == 1


def test_perm_fixup_precedes_the_first_use_and_operands_follow_the_even_rule(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W, **_DU128)
    regions = _regions(src)
    body = regions["MAINLOOP_C0"]
    sc, _ = _scale_path(body, "MXSA")
    reads, fixes, mfmas = sc.reads(body), sc.fixes(body), sc.mfmas(body)
    waits = [m.start() for m in re.finditer(re.escape(_WAIT_LR), body)]
    assert max(r[0] for r in reads) < min(f[0] for f in fixes)
    assert any(max(r[0] for r in reads) < w < min(f[0] for f in fixes) for w in waits), "reads must have returned"
    pairReg = {g: dst for g, dst, _, _, _ in _fixups(body, "MXSA")}
    # each register is fixed in front of its first use, with only MFMAs of other registers' tiles and fix-ups
    # before it since the wait: the pairs of the first partition (tiles 0..2) at the top of the loop, the last
    # pair where a later partition first uses tile 4
    firstUse = _first_use(sc, body)
    fixAt = {dst: pos for pos, dst, _, _, _ in fixes}
    assert set(fixAt) == set(pairReg.values())
    for reg, at in fixAt.items():
        assert at < firstUse[reg][0], "%s is fixed before its first use" % reg
    assert max(fixAt[pairReg[0]], fixAt[pairReg[1]]) < mfmas[0].pos == firstUse[pairReg[0]][0]
    assert fixAt[pairReg[2]] > firstUse[pairReg[1]][0] and firstUse[pairReg[2]][1] == 4, "the last pair waits for a later partition"
    assert not [m for m in mfmas if fixAt[pairReg[2]] < m.pos < firstUse[pairReg[2]][0] and m.a is not None and m.a < 3], \
        "nothing of the first partition between the fix-up and the first use"
    # ... and its source register is still as read: no fix-up of a later pair comes first
    assert [g for g, *_ in _fixups(body, "MXSA")] == [0, 1, 2]
    seen = set()
    for phase, region in enumerate(("MAINLOOP_C0", "MAINLOOP_C1")):
        for m in sc.mfmas(regions[region]):
            reg, sel, hi, a = m.scale("MXSA")
            assert reg == pairReg[a // 2], "tile %d reads the pair register" % a
            assert sel == a % 2 and hi == phase
            seen.add(a)
    assert seen == set(range(5))


def test_perm_structure_single_wave_uses_the_workgroup_parity(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W, **_DU128)
    assert re.search(r"v_mov_b32 v\d+, s\[sgprScaleStartParityMXSA\]", src)
    for name, text in _regions(src).items():
        _check_region(text, "MXSA", 5)
    assert _fixups(src, "MXSA")


def test_perm_both_dimensions(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_1W, **_DU128)
    for name, text in _regions(src).items():
        nA, _ = _check_region(text, "MXSA", 5)
        nB, _ = _check_region(text, "MXSB", 5)
        assert nA == nB
    assert {f[4] for f in _fixups(src, "MXSA")}.isdisjoint({f[4] for f in _fixups(src, "MXSB")}), "a selector per dimension"


def test_perm_partitioned_dimension_dual_period(gp_gfx950, gfx950_iim, assembler):
    """Nine tiles are computed in two partitions (5 + 4).  The registers of
    partition 0's tiles and the one behind them (pairs 0..3) are read in the
    tail of C1 for the next epoch, the last pair at the epoch start in C0, and
    C0 fixes all five once, in ascending order, each from the next as read."""
    src = _emit(gfx950_iim, assembler, _ODD_M9_1W, **_DU128)
    regions = _regions(src)
    sc, _ = _scale_path(src, "MXSA")
    readIn = {name: {i: dst for _, dst, _addr, i in sc.reads(regions[name])} for name in ("MAINLOOP_C0", "MAINLOOP_C1")}
    assert sorted(readIn["MAINLOOP_C1"]) == [0, 1, 2, 3] and sorted(readIn["MAINLOOP_C0"]) == [4]
    regs = {**readIn["MAINLOOP_C1"], **readIn["MAINLOOP_C0"]}
    fixes = _fixups(regions["MAINLOOP_C0"], "MXSA")
    assert [f[0] for f in fixes] == [0, 1, 2, 3, 4] and not _fixups(regions["MAINLOOP_C1"], "MXSA")
    for g, dst, src0, src1, _sel in fixes:
        assert dst == src1 == regs[g] and src0 == regs[min(g + 1, 4)]
    pairReg = {g: dst for g, dst, _, _, _ in fixes}
    sc, _ = _scale_path(src, "MXSA")
    used = set()
    for m in sc.mfmas(regions["MAINLOOP_C0"]):
        reg, sel, _, a = m.scale("MXSA")
        if a is not None:       # (the D tiles that spilled into the vgprs have no accumulator to tell their tile by)
            assert reg == pairReg[a // 2] and sel == a % 2
            used.add(a)
    assert used == set(range(9))


# ---------------------------------------------------------------------------
# Single-period path (DepthU=256, PGR1): the scale read is a prefetch issued in
# one loop copy and consumed from the top of the next.
# ---------------------------------------------------------------------------
_ODD_M7_2W = [16, 16, 128, 1, 1, 7, 8, 2, 2]     # MT224x256: M in one partition
_ODD_M7_1W = [16, 16, 128, 1, 1, 7, 8, 1, 2]     # MT112x256: one wave in M, M in one partition
_ODD_M13 = [16, 16, 128, 1, 1, 13, 4, 1, 4]      # MT208x256: M partitioned


def test_perm_single_period_fixes_at_the_first_consumer(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M7_1W, **_DU256)
    regions = _regions(src)
    sc, _ = _scale_path(src, "MXSA")
    numRegs = 4
    bodies = [n for n in regions if n.startswith(("MAINLOOP_C", "NLL_C"))]
    assert len([n for n in bodies if n.startswith("MAINLOOP_C")]) >= 2
    fixedIn = {}
    for name in bodies:
        text = regions[name]
        fixes, mfmas = sc.fixes(text), sc.mfmas(text)
        assert len(fixes) == numRegs, "%s: one fix-up of the dimension per body" % name
        assert max(f[0] for f in fixes) < mfmas[0].pos
        assert _WAIT_LR in text[:min(f[0] for f in fixes)]
        # the registers fixed are the ones this body's MFMAs read ...
        fixedIn[name] = {f[1] for f in fixes}
        assert {m.sa for m in mfmas} == fixedIn[name]
        # ... and not the ones the body prefetches for the next one (main loop only)
        prefetched = {dst for _, dst, _, _ in sc.reads(text)}
        if name.startswith("MAINLOOP_C"):
            assert prefetched and prefetched.isdisjoint(fixedIn[name])
    # consecutive main-loop copies alternate the register set
    assert fixedIn["MAINLOOP_C0"].isdisjoint(fixedIn["MAINLOOP_C1"])
    assert _check_region(regions["TAILLOOP"], "MXSA", 7)[0] == 1


def _piece_events(text, tc):
    """Scale read events of tc in emission order: [(pair registers, register of the group behind the piece or None)].

    The reads of one event come in ascending group order (other instructions may sit between them).  A read into
    a register that is no MFMA operand is that of the group behind a piece; it ends its event.
    """
    sc, _ = _scale_path(text, tc)
    marks = sorted([(pos, "read", dst, i) for pos, dst, _, i in sc.reads(text)] + [(f[0], "fix", f[1], None) for f in sc.fixes(text)])
    events, cur, lastGroup = [], None, -1
    for _, kind, reg, group in marks:
        if kind == "fix":
            cur = None
            continue
        if cur is None or group <= lastGroup:
            cur = [[], None]
            events.append(cur)
        lastGroup = group
        if reg not in sc.loopRegs:
            cur[1] = reg
            cur = None
        else:
            cur[0].append(reg)
    return [(tuple(regs), behind) for regs, behind in events]


@pytest.mark.parametrize("mi,tc,numTiles", [
    (_ODD_M13, "MXSA", 13),                                   # MT208x256, one wave in M
    ([16, 16, 128, 1, 1, 11, 4, 1, 2], "MXSA", 11),           # MT176x128, one wave in M
    ([16, 16, 128, 1, 1, 4, 11, 2, 1], "MXSB", 11),           # MT128x176, one wave in N
])
def test_perm_on_a_partitioned_dimension_single_period(gp_gfx950, gfx950_iim, assembler, mi, tc, numTiles):
    """The dimension is cut at an even tile; the first piece also reads the dword of the group behind it."""
    src = _emit(gfx950_iim, assembler, mi, **_DU256)
    assert _scale_reads(src, tc) and not _uses_mod_tile(src, tc)
    regions = _regions(src)
    loops = {n: t for n, t in regions.items() if n != "TAILLOOP"}
    sizes = set()
    for name, text in loops.items():
        fixes = {dst: (src0, src1) for _, dst, src0, src1, _sel in _fixups(text, tc)}
        for regs, behind in _piece_events(text, tc):
            if behind is not None:
                # a piece that ends inside the dimension: its pair dwords and the dword of the next group,
                # which is only read (never a fix-up's destination)
                assert behind not in regs and behind not in fixes
                chain = list(regs) + [behind]
                sizes.add(("first", 2 * len(regs)))
            else:
                # the last piece: the usual chain, the last register with itself
                chain = list(regs) + [regs[-1]]
                sizes.add(("last", 2 * len(regs) - 1))
            for j, r in enumerate(regs):
                # (a piece read at the end of a body is fixed at the top of the next one, in another region)
                if r in fixes:
                    assert fixes[r] == (chain[j + 1], r), (name, regs, behind)
    # one cut, at an even tile, the same in every loop body
    assert len(sizes) == 2 and sum(n for _, n in sizes) == numTiles, sizes
    first = dict(sizes)["first"]
    assert first % 2 == 0 and first >= 2
    # in the loop each piece is fixed once per read: a first piece by first/2 fix-ups, a last one by (last+1)/2
    body = regions["MAINLOOP_C0"]
    events = _piece_events(body, tc)
    assert len(_fixups(body, tc)) == sum(len(regs) for regs, _ in events)
    assert sum(behind is not None for _, behind in events) == sum(behind is None for _, behind in events) >= 1
    # the tail reads the whole dimension per K step and fixes it as one chain over all pair registers
    assert len(_fixups(regions["TAILLOOP"], tc)) % ((numTiles + 1) // 2) == 0 and _fixups(regions["TAILLOOP"], tc)


@pytest.mark.parametrize("numTiles", [3, 5, 7, 9, 11, 13, 15])
@pytest.mark.parametrize("parity", [0, 1])
def test_perm_piece_model(numTiles, parity):
    """Every cut at an even tile: pieces fixed separately give the even operand rule for the whole dimension.

    Registers are per tile (the pair dword in the even tile's); a piece that ends inside the dimension reads the
    next group's dword into its last (odd) tile's register and the last pair takes its second tile from there.
    """
    sel = _perm_selector(parity)
    dword = lambda g: _group_dword(lambda t, ph: _scale(t - parity, ph) if 0 <= t - parity < numTiles else 0xEE, g)
    for cut in range(2, numTiles, 2):
        for cuts in ([cut], list(range(cut, numTiles, cut))):
            bounds = [0] + cuts + [numTiles]
            reg = {}
            for lo, hi in zip(bounds, bounds[1:]):
                pair = list(range(lo, hi, 2))
                for t in pair:
                    reg[t] = dword(t // 2)
                if hi < numTiles:
                    reg[hi - 1] = dword(hi // 2)
                chain = pair + ([hi - 1] if hi < numTiles else [pair[-1]])
                for j, t in enumerate(pair):
                    reg[t] = _perm_b32(reg[chain[j + 1]], reg[t], sel)
            for t in range(numTiles):
                for phase in (0, 1):
                    assert reg[t - t % 2].to_bytes(4, "little")[t % 2 + 2 * phase] == _scale(t, phase), (cuts, t, phase)


def test_perm_is_an_error_when_the_schedule_cannot_serve_it(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A schedule that reports the dimension as unsupported is not a candidate; with none left the kernel is an error."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    real = LS.LogicalScheduler._attach_scale_fix_ops
    def refuse(self):
        real(self)
        self.scaleSchemeUnserved.update(self.config.scaleGroupReadTensors)
    monkeypatch.setattr(LS.LogicalScheduler, "_attach_scale_fix_ops", refuse)
    with pytest.raises(SSE.OddScaleSchemeError) as err:
        _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)
    msg = str(err.value)
    assert "no partition of the 13x4 MFMA tiles per wave serves the odd-tile scale scheme" in msg
    assert '"perm" on SA' in msg and "its scale reads do not serve" in msg
    assert "Cijk_" in msg, "the kernel is named"


# ---------------------------------------------------------------------------
# One-tile dimensions (16-wide tiles): the aligned read plus one self-permute,
# placed like the other fix-ups.
# ---------------------------------------------------------------------------
_SKINNY_SQ = [16, 16, 128, 1, 1, 1, 1, 1, 1]   # MT16x16, single-period only
_SKINNY_MWG = [16, 16, 128, 1, 1, 1, 4, 2, 2]  # MT32x128: one tile per wave, two waves in M


def test_one_tile_perm_dual_period(gp_gfx950, gfx950_iim, assembler):
    for mi, workgroupParity in ((_SKINNY_M, True), (_SKINNY_MWG, False)):
        src = _emit(gfx950_iim, assembler, mi, **_DU128)
        # the parity is the workgroup's (an sgpr) with one wave in M, the wave's with several
        assert bool(re.search(r"v_mov_b32 v\d+, s\[sgprScaleStartParityMXSA\]", src)) == workgroupParity
        assert ("sgprScaleStartParityMXSA" in src) == workgroupParity
        regions = _regions(src)
        counts = {name: _check_region(text, "MXSA", 1)[0] for name, text in regions.items()}
        assert counts["MAINLOOP_C0"] == 1 and counts["MAINLOOP_C1"] == 0 and counts["TAILLOOP"] == 1, counts
        for _, dst, src0, src1, _sel in _fixups(src, "MXSA"):
            assert dst == src0 == src1, "self-permute"
        # the tile's byte select stays 0 / phase
        sc, _ = _scale_path(src, "MXSA")
        assert {(m.selA, m.hiA) for m in sc.mfmas(regions["MAINLOOP_C0"])} == {(0, 0)}


def test_one_tile_perm_single_period_16x16(gp_gfx950, gfx950_iim, assembler):
    """The scale dword is prefetched in one loop copy, fixed once at the top of the next and reused for the second K phase."""
    src = _emit(gfx950_iim, assembler, _SKINNY_SQ, **_DU256)
    regions = _regions(src)
    bodies = [n for n in regions if n.startswith(("MAINLOOP_C", "NLL_C"))]
    assert bodies
    for name in bodies:
        text = regions[name]
        for tc in ("MXSA", "MXSB"):
            sc, _ = _scale_path(src, tc)
            mfmas = sc.mfmas(text)
            assert len(mfmas) == 2, "two K phases per body"
            fix = sc.fixes(text)
            assert len(fix) == 1 and fix[0][0] < mfmas[0].pos, "%s %s: one fix-up, ahead of the first K phase" % (name, tc)
            ops = [m.scale(tc) for m in mfmas]
            assert ops[0][0] == ops[1][0], "same dword for both K phases"
            assert (ops[0][2], ops[1][2]) == (0, 1)


# ---------------------------------------------------------------------------
# "modtile": wave w owns tiles w*(n-1) .. w*(n-1)+n-2 and the mod tile
# W*(n-1)+w.  Model of the ownership, of the guard count and of the mod tile's
# byte selection, then the emitted structure.
# ---------------------------------------------------------------------------
_MOD_SHAPES = [(w, n) for w in (2, 4) for n in (3, 5, 7, 9, 11, 13, 15)]


@pytest.mark.parametrize("waves,n", _MOD_SHAPES)
def test_modtile_ownership_model(waves, n):
    owned = [_mod_owned_tiles(waves, n, w) for w in range(waves)]
    # every tile of the macrotile exactly once
    assert sorted(t for o in owned for t in o) == list(range(waves * n))
    for w, o in enumerate(owned):
        pair, mod = o[:-1], o[-1]
        assert pair == list(range(w * (n - 1), (w + 1) * (n - 1)))
        assert pair[0] % 2 == 0 and len(pair) % 2 == 0, "whole swizzle groups from a group boundary"
        assert mod == waves * (n - 1) + w
        # the scale read setup: pair base group, mod group and its half
        assert pair[0] // 2 == w * (n - 1) // 2
        assert mod // 2 == waves * (n - 1) // 2 + (w >> 1) and mod % 2 == w & 1
        # the global read: strip i of LDS partition w starts at (n-1)*w tiles, the last
        # strip register holds W*(n-1) - w*(n-2) tiles
        assert [(n - 1) * w + i for i in range(n - 1)] == pair
        assert (n - 1) * w + waves * (n - 1) - w * (n - 2) == mod
        # the store: the mod slot's static offset is n-1 tiles; the per-wave distance
        assert w * (n - 1) + (n - 1) + (waves - 1) * (n - 1) - w * (n - 2) == mod


@pytest.mark.parametrize("waves,n", _MOD_SHAPES)
def test_modtile_distance_is_inside_the_stored_extent(waves, n):
    """The distance onto a wave's mod tile is not more than the mod tile's first column, and less than the macrotile.

    The store's cursor step and row pointers scale it by bpe and the stride in
    32 bits.  A mod tile is stored only when its first column is inside the
    matrix, and a kernel is selected only when stride * min(MacroTile1, N) * bpe
    fits 32 bits (BufferStoreOffsetLimitCheck), so the scaled distance fits too.
    """
    base, perWave = SSE.modTileDistance(waves, n)
    macroTile = waves * n * 16
    for wave in range(waves):
        distance = (base - wave * perWave) * 16
        modTile = _mod_owned_tiles(waves, n, wave)[-1] * 16
        assert distance >= 0
        assert wave * (n - 1) * 16 + (n - 1) * 16 + distance == modTile, "the cursor behind the pair part + the distance = the mod tile"
        assert distance <= modTile < macroTile
        # the narrowest matrix that holds the mod tile's first column, at strides around the limit of the predicate
        cols = modTile + 1
        for bpe in (2, 4):
            for stride in (0xfffff000 // (cols * bpe) - 1, 0xfffff000 // (cols * bpe), 1 << 20, 5592406):
                if stride * min(macroTile, cols) * bpe < 0xfffff000:
                    assert distance * bpe * stride < 1 << 32


@pytest.mark.parametrize("waves,n", _MOD_SHAPES)
def test_modtile_guard_count_matches_slot_validity(waves, n):
    """One valid-row count per wave, in slot order, reproduces the validity of every row of every slot."""
    for valid in range(0, 16 * waves * n + 40):
        for w in range(waves):
            slots = _mod_owned_tiles(waves, n, w)
            rowsValid = [16 * t + r < valid for t in slots for r in range(16)]
            count = _mod_valid_rows(waves, n, w, valid, 16)
            assert count == sum(rowsValid)
            # monotonic: the valid rows are exactly the first `count` rows in slot order,
            # so "blocks = ceil(count/16)" and "partial rows = count % 16" describe them
            assert rowsValid == [i < count for i in range(16 * n)], (valid, w)
            # a mod tile in range implies every pair tile of every wave in range
            if rowsValid[16 * (n - 1)]:
                assert all(_mod_valid_rows(waves, n, v, valid, 16) >= 16 * (n - 1) for v in range(waves))


@pytest.mark.parametrize("waves,n", [(2, 3), (2, 9), (4, 3), (4, 7)])
def test_modtile_scale_bytes_model(waves, n):
    """Pair part: plain even rule.  Mod tile: aligned read of its group, self-permute for odd waves, byte 0."""
    for w in range(waves):
        tiles = _mod_owned_tiles(waves, n, w)
        regs = [_group_dword(_scale, tiles[0] // 2 + i) for i in range((n - 1) // 2)]
        mod = _group_dword(_scale, tiles[-1] // 2)
        mod = _perm_b32(mod, mod, _perm_selector(w & 1))
        for slot, tile in enumerate(tiles[:-1]):
            for phase in (0, 1):
                assert regs[slot // 2].to_bytes(4, "little")[slot % 2 + 2 * phase] == _scale(tile, phase)
        for phase in (0, 1):
            assert mod.to_bytes(4, "little")[2 * phase] == _scale(tiles[-1], phase)


def _mx_kernel(waveTile, waveGroup, dest="b", dual=True, **pt):
    from tensilelite.Common.DataType import DataType
    d = _kernel(waveTile, dict({"TransposeA": True, "TransposeB": False, "DestDataType": DataType(dest),
                                "MXBlockA": 32, "MXBlockB": 32}, **pt), waveGroup)
    d["_DualPeriodMXFP8"] = dual
    return d


def test_modtile_rule():
    """Several waves and 3+ tiles -> modtile; one wave -> perm.  Nothing else enters the rule."""
    k = _mx_kernel
    def dims(kernel):
        return tuple(SSE.modTileDim(_writer(kernel), d) for d in (0, 1))
    assert dims(k((5, 4), (2, 2))) == ((2, 5), None)
    assert dims(k((5, 5), (1, 4))) == (None, (4, 5))
    # the same on the single-period path and with PrefetchAcrossPersistent
    assert SSE.oddScaleSchemes(k((5, 4), (2, 2), dual=False)) == ("modtile", None)
    kp = k((5, 4), (2, 2))
    kp["PrefetchAcrossPersistent"] = 1
    assert SSE.oddScaleSchemes(kp) == ("modtile", None) and dims(kp) == ((2, 5), None)
    # the destinations whose stores address the mod tile
    for dest in ("b", "h", "s"):
        assert SSE.oddScaleScheme(k((5, 4), (2, 2), dest=dest), 0) == "modtile", dest
    # any other destination is refused where "modtile" would apply, not given another scheme ...
    for dest in ("F8", "d"):
        refusal = SSE.oddScaleSchemeRefusal(k((5, 4), (2, 2), dest=dest), 0)
        assert re.match(r"dimension 0 has 5 tiles on 2 waves, but the stores of the \S+ destination "
                        r"do not address a wave's mod tile", refusal), refusal
        with pytest.raises(SSE.OddScaleSchemeError, match="do not address a wave's mod tile"):
            SSE.oddScaleScheme(k((5, 4), (2, 2), dest=dest), 0)
        with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: dimension 0 has 5 tiles on 2 waves"):
            SSE.oddScaleSchemes(k((5, 4), (2, 2), dest=dest), "some_kernel")
        # ... and no concern of the dimensions the rule gives "perm" or nothing
        assert SSE.oddScaleSchemes(k((5, 4), (1, 2), dest=dest)) == ("perm", None)
        assert SSE.oddScaleSchemes(k((1, 4), (2, 2), dest=dest)) == ("perm", None)
        assert SSE.oddScaleSchemes(k((4, 4), (2, 2), dest=dest)) == (None, None)
    # no scheme without the subtile path or without MX scales
    plain = k((5, 5), (2, 2)); plain["UseSubtileImpl"] = False
    assert SSE.oddScaleSchemes(plain) == (None, None)
    noScaleB = k((5, 5), (2, 2)); noScaleB["ProblemType"]["MXBlockB"] = 0
    assert SSE.oddScaleSchemes(noScaleB) == ("modtile", None)


def test_decision_is_read_from_the_writer_state():
    """modTileDim answers from the per-kernel decision kept on the writer's state."""
    kernel = _mx_kernel((5, 4), (2, 2))
    writer = _writer(kernel)
    assert writer.states.oddScaleScheme == ("modtile", None)
    assert SSE.modTileDim(writer, 0) == (2, 5)
    writer.states.oddScaleScheme = ("perm", None)
    assert SSE.modTileDim(writer, 0) is None
    even = _writer(_mx_kernel((4, 4), (2, 2)))
    assert SSE.modTileDim(even, 0) is None
    # shared store paths ask for every kernel: a writer state without the decision (the
    # hand-built states of unrelated tests) is that of a kernel with no scheme
    bare = types.SimpleNamespace(states=types.SimpleNamespace())
    assert SSE.modTileDim(bare, 0) is None


def test_modtile_structure(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, **_DU128)
    regions = _regions(src)
    body, tail = regions["MAINLOOP_C0"], regions["MAINLOOP_C1"]
    sc, _ = _scale_path(src, "MXSA")
    # C0 reads the mod tile's dword only, through its own address register, at the wave's base
    reads = sc.reads(body)
    assert [i for _, _, _, i in reads] == [None], reads
    modReg = reads[0][1]
    assert reads[0][2] == sc.modAddr != sc.pairAddr
    assert re.search(r"^ds_read_b32 %s, %s offset:0\b" % (modReg, sc.modAddr), body, re.M)
    # the two pair dwords, through one address register, are the entry scales (partition 0 has tiles 0..2):
    # C1 reads them for the next epoch, each behind the last MFMA of C1 that takes its register
    ahead = sc.reads(tail)
    assert [i for _, _, _, i in ahead] == [0, 1], ahead
    assert ahead[0][2] == ahead[1][2] == sc.pairAddr
    pairRegs = [ahead[0][1], ahead[1][1]]
    for pos, reg, _, _ in ahead:
        assert pos > max(m.pos for m in sc.mfmas(tail) if m.scale("MXSA")[0] == reg), reg
    assert _mod_fixups(body, "MXSA") == [(modReg,) * 3], "one self-permute, on the mod tile's register"
    assert not _fixups(src, "MXSA")
    # ... in front of the first MFMA that uses the mod tile (tile 4, in a later partition), not at the loop top
    fixAt = sc.fixes(body)[0][0]
    mfmas = sc.mfmas(body)
    firstUse = _first_use(sc, body)
    assert mfmas[0].pos < fixAt < firstUse[modReg][0] and firstUse[modReg][1] == 4
    # even operand rule for the pair part, byte 0 of its own register for the mod tile
    regOf = {0: pairRegs[0], 1: pairRegs[0], 2: pairRegs[1], 3: pairRegs[1], 4: modReg}
    seen = set()
    for m in mfmas:
        reg, sel, _, a = m.scale("MXSA")
        assert reg == regOf[a] and sel == a % 2
        seen.add(a)
    assert seen == set(range(5))
    # the fix-up count follows the mod tile's reads in every region; none in the body that reads no scales
    for name, text in regions.items():
        nRead = len([r for r in sc.reads(text) if r[3] is None])
        assert len(sc.fixes(text)) == nRead, name
    assert not sc.fixes(tail), "a prefetched pair register takes no fix-up"
    # global read: the last strip register is per wave; guards count rows in slot order
    assert _gr_follows_ownership(src, "MXSA", 2, 5)
    assert _guard_counts_slots(src, "MXSA", 5)
    # the even N dimension is untouched
    assert not _uses_mod_tile(src, "MXSB") and not _gr_follows_ownership(src, "MXSB", 2, 4) and not _guard_counts_slots(src, "MXSB", 4)


@_BOTH_PATHS
def test_single_wave_dimension_takes_perm(gp_gfx950, gfx950_iim, assembler, path):
    # one wave in the odd dimension: fix-ups on every pair register, no mod tile
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W, **path)
    assert _fixups(src, "MXSA") and not _uses_mod_tile(src, "MXSA")
    assert [i for i, _ in _scale_reads(src, "MXSA")] == [0, 1, 2]
    # M on one wave, N on two: "perm" on M next to "modtile" on N
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 5, 5, 1, 2], **path)
    assert _fixups(src, "MXSA") and _uses_mod_tile(src, "MXSB") and _mod_fixups(src, "MXSB")
    # several waves: "modtile"
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, **path)
    assert _uses_mod_tile(src, "MXSA") and _mod_fixups(src, "MXSA")


def test_one_tile_dimension_takes_the_one_register_perm(gp_gfx950, gfx950_iim, assembler):
    for mi, over in ((_SKINNY_M, _DU128), (_SKINNY_M, _DU256), (_SKINNY_MWG, _DU128), (_SKINNY_MWG, _DU256),
                     (_SKINNY_SQ, _DU256)):
        src = _emit(gfx950_iim, assembler, mi, **over)
        fixes = _fixups(src, "MXSA")
        assert fixes and all(dst == src0 == src1 for _, dst, src0, src1, _sel in fixes), mi
    # one tile in M, "modtile" in N (two waves of 9 tiles)
    for path in (_DU128, _DU256):
        src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 1, 9, 2, 2], **path)
        assert _fixups(src, "MXSA") and _uses_mod_tile(src, "MXSB")


def test_modtile_is_an_error_when_the_schedule_cannot_serve_it(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A schedule that cannot serve "modtile" fails the kernel, naming it and the reason; the kernel body is generated once."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    import tensilelite.KernelWriterAssembly as KWA
    real = LS.LogicalScheduler._attach_scale_fix_ops
    def refuse(self):
        real(self)
        self.scaleSchemeUnserved.update(self.config.scaleModTensors)
    passes = []
    realBody = KWA.KernelWriterAssembly.kernelBodySubtile
    def countBody(self, *args, **kwargs):
        passes.append(self.states.oddScaleScheme)
        return realBody(self, *args, **kwargs)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "kernelBodySubtile", countBody)
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_attach_scale_fix_ops", refuse)
        with pytest.raises(SSE.OddScaleSchemeError) as err:
            _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    msg = str(err.value)
    assert "Cijk_" in msg and '"modtile" on SA' in msg and "its scale reads do not serve" in msg
    assert passes == [("modtile", None)], "one generation pass, with the decided scheme"
    # the same kernel is fine with the real schedule
    src = _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    assert _mod_fixups(src, "MXSA")
    assert passes[1:] == [("modtile", None)]


def test_single_wave_partitioned_dimension_takes_perm(gp_gfx950, gfx950_iim, assembler):
    # a single-wave dimension the single-period schedule reads in pieces: "perm", with the dimension cut at an even tile
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 1, 2], **_DU256)
    assert _fixups(src, "MXSA") and not _uses_mod_tile(src, "MXSA")


@_BOTH_PATHS
def test_modtile_needs_the_global_read_path_that_remaps_the_rows(gp_gfx950, gfx950_iim, assembler, monkeypatch, path):
    """The store and guard remaps are unconditional; a global read that does not follow the ownership is an error."""
    import tensilelite.Components.Subtile.SubtileGREmit as GR
    monkeypatch.setattr(GR, "_grModTile", lambda writer, tileInfo: None)
    with pytest.raises(SSE.OddScaleSchemeError, match='Cijk_.*: "modtile" on dimension 0, but its global read does not follow the ownership'):
        _emit(gfx950_iim, assembler, _ODD_M5_2W, **path)


def test_modtile_rule_needs_a_row_major_global_read():
    """Which global read a kernel takes is in its parameters: refused before anything is emitted."""
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    assert SSE.oddScaleSchemes(k((5, 5))) == ("modtile", "modtile")
    # a tensor read along its free dimension (TLU=1 geometry), on the dimension that would take "modtile"
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 0 has 5 tiles on 2 waves, but its global read does not follow "
                                                      "the ownership .A is read along the free dimension, AB_B16_TLU1."):
        SSE.oddScaleSchemes(k((5, 4), _ABTilePairA="AB_B16_TLU1"))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but its global read does not follow "
                                                      "the ownership .B is read along the free dimension"):
        SSE.oddScaleSchemes(k((4, 5), _ABTilePairB="AB_B16_TLU1"))
    # ... and no concern of the other dimension, or of a dimension the rule gives "perm"
    assert SSE.oddScaleSchemes(k((5, 4), _ABTilePairB="AB_B16_TLU1")) == ("modtile", None)
    assert SSE.oddScaleSchemes(dict(k((5, 4), _ABTilePairA="AB_B16_TLU1"), MIWaveGroup=[1, 2])) == ("perm", None)
    # TDM reads do not go through the per-strip offsets at all
    for tdm in ({"enableTDMA": True, "enableTDMB": True}, {"enableTDMA": True}):
        with pytest.raises(SSE.OddScaleSchemeError, match="its global read .TDM. does not follow the ownership"):
            SSE.oddScaleSchemes(k((5, 4), **tdm))
    assert SSE.oddScaleSchemes(k((5, 4), enableTDMA=False, enableTDMB=False)) == ("modtile", None)


def test_modtile_rule_needs_the_plain_column_cursor_on_n():
    """ "modtile" on N steps the store's column cursor onto the mod tile: one packed column index, no CompactLoopStore."""
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but its store walks 2 packed column indices"):
        SSE.oddScaleSchemes(k((4, 5), PackedC1IndicesX=[1, 2]))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but CompactLoopStore"):
        SSE.oddScaleSchemes(k((4, 5), CompactLoopStore=True))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 .* CompactLoopStore"):
        SSE.oddScaleSchemes(k((5, 5), CompactLoopStore=True))
    # the M ownership does not use the column cursor
    assert SSE.oddScaleSchemes(k((5, 4), PackedC1IndicesX=[1, 2], CompactLoopStore=True)) == ("modtile", None)
    assert SSE.oddScaleSchemes(k((5, 5), CompactLoopStore=True, MIWaveGroup=[2, 1])) == ("modtile", "perm")


def test_scale_schemes_are_refused_on_the_mxfp4_subtile_path(monkeypatch):
    """The MXFP4 path knows nothing of the schemes: refused (also under python -O), and only where a scheme would apply.

    Solution validation cannot reach this refusal (it admits an odd count for 8-bit float A and B only, and the MXFP4
    path needs fp4 inputs); it guards the kernel writer against a caller that skips validation.
    """
    monkeypatch.setattr(SSE, "isMxf4SubtilePath", lambda kernel: True)
    for waveTile, waveGroup, dim in (((5, 4), (2, 2), 0), ((5, 4), (1, 2), 0), ((4, 1), (2, 2), 1)):    # modtile, perm, one tile
        assert "do not apply to the MXFP4 subtile path" in SSE.oddScaleSchemeRefusal(_vector_kernel(waveTile, waveGroup), dim)
        with pytest.raises(SSE.OddScaleSchemeError, match="do not apply to the MXFP4 subtile path"):
            SSE.oddScaleSchemes(_vector_kernel(waveTile, waveGroup))
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: the odd MIWaveTile scale schemes"):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2)), "some_kernel")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 4), (2, 2))) == (None, None)


@pytest.mark.parametrize("over", [{"ISA": (12, 5, 0), "MXScaleFormat": "InMemorySwizzle"}, {"ISA": (12, 5, 0)},
                                  {"MXScaleFormat": "InMemorySwizzle"}, {"MXScaleFormat": "NoSwizzle"}])
def test_scale_schemes_are_refused_off_the_gfx950_host_pre_swizzled_scales(over):
    """Both schemes resolve the start parity of the gfx950 scale layout: any other architecture or scale format is refused."""
    for waveTile, waveGroup, dim in (((5, 4), (2, 2), 0), ((5, 4), (1, 2), 0), ((4, 1), (2, 2), 1)):    # modtile, perm, one tile
        kernel = dict(_vector_kernel(waveTile, waveGroup), **over)
        assert "are implemented for the gfx950 host-pre-swizzled MX scales only" in SSE.oddScaleSchemeRefusal(kernel, dim)
        with pytest.raises(SSE.OddScaleSchemeError, match="gfx950 host-pre-swizzled MX scales only"):
            SSE.oddScaleSchemes(kernel)
    assert SSE.oddScaleSchemes(dict(_vector_kernel((4, 4), (2, 2)), **over)) == (None, None)


@pytest.mark.parametrize("pt", [{"UseE": True}, {"UseGateResidual": True}])
def test_modtile_rule_refuses_e_and_gate_accesses(pt):
    """The E stores / loads and the gate loads have their own address registers, which are on the mod tile in neither dimension."""
    for waveTile, dim in (((5, 4), 0), ((4, 5), 1), ((5, 5), 0), ((5, 5), 1)):
        kernel = _vector_kernel(waveTile, (2, 2), **pt)
        assert "the E and gate-residual accesses of a wave's mod tile are not implemented" in SSE.oddScaleSchemeRefusal(kernel, dim)
        assert SSE.oddScaleSchemeRefusal(kernel, dim).startswith("dimension %d has 5 tiles on 2 waves, but the E and gate-residual" % dim)
        with pytest.raises(SSE.OddScaleSchemeError, match="the E and gate-residual accesses of a wave's mod tile are not implemented"):
            SSE.oddScaleSchemes(kernel)
    # "perm" has no mod tile
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (1, 2), **pt)) == ("perm", None)
    assert SSE.oddScaleSchemes(_vector_kernel((1, 5), (2, 1), **pt)) == ("perm", "perm")


@pytest.mark.parametrize("dim,waveTile", [(0, (5, 4)), (1, (4, 5))])
@pytest.mark.parametrize("useBias", [1, 2, 3])
def test_modtile_rule_refuses_the_gradient_bias_store(dim, waveTile, useBias):
    """The gradient's bias output is stored through its own address: not on a mod tile (wrong bias on the GPU for "modtile" on M and on N)."""
    kernel = _mx_kernel(waveTile, (2, 2), dest="s", Gradient=True, UseBias=useBias, BiasSrc="D")
    refusal = SSE.oddScaleSchemeRefusal(kernel, dim)
    assert refusal == ("dimension %d has 5 tiles on 2 waves, but the gradient's bias store of a wave's mod tile is not implemented "
                       "(Gradient=True, UseBias=%d)" % (dim, useBias))
    # a bias that is read, and "perm", are not concerned
    assert SSE.oddScaleSchemeRefusal(_mx_kernel((5, 4), (2, 2), dest="s", Gradient=False, UseBias=1), 0) is None
    assert SSE.oddScaleSchemeRefusal(_mx_kernel((5, 4), (1, 2), dest="s", Gradient=True, UseBias=1, BiasSrc="D"), 0) is None


def test_gradient_bias_with_modtile_is_rejected_by_validation(gp_gfx950, gfx950_iim, assembler, capsys):
    from tensilelite.SolutionStructs.Solution import Solution
    gradient = dict(_problem_type("s"), Gradient=True, UseBias=1, BiasSrc="D", BiasDataTypeList=["s"])
    for mi, valid in ((_ODD_M5_2W, False), (_ODD_N5_2W, False), (_ODD_M5_1W, True), ([16, 16, 128, 1, 1, 4, 4, 2, 2], True)):
        sol = Solution(_make_params(gfx950_iim, mi, 256, PrefetchGlobalRead=1, PrefetchLocalRead=1, ProblemType=gradient),
                       True, True, False, assembler, gfx950_iim)
        out = capsys.readouterr().out
        assert bool(sol["Valid"]) == valid, out[-300:]
        if not valid:
            assert "the gradient's bias store of a wave's mod tile is not implemented" in out


@pytest.mark.parametrize("fused", ["GemmA2A", "A2AGemm"])
def test_modtile_rule_refuses_fused_a2a(fused):
    """The fused all-to-all stores address D on their own; FusedA2A's macrotiles (128, 256) admit no "modtile" dimension, and the rule says so itself."""
    for dim, waveTile in ((0, (5, 4)), (1, (4, 5))):
        refusal = SSE.oddScaleSchemeRefusal(_mx_kernel(waveTile, (2, 2), FusedA2A=fused), dim)
        assert refusal == ("dimension %d has 5 tiles on 2 waves, but the fused all-to-all stores (FusedA2A=%s) do not address "
                           "a wave's mod tile" % (dim, fused))
    assert SSE.oddScaleSchemeRefusal(_mx_kernel((5, 4), (2, 2), FusedA2A="Disabled"), 0) is None
    assert SSE.oddScaleSchemeRefusal(_mx_kernel((1, 8), (8, 1), FusedA2A=fused), 0) is None      # "perm"
    # no macrotile FusedA2A accepts has an odd count of three or more tiles per wave
    assert not [(w, n) for w in (1, 2, 4, 8, 16) for n in range(3, 17, 2) if 16 * w * n in (128, 256)]


def test_modtile_checks_are_not_assertions():
    """The checks hold with assertions compiled out (python -O): the modules are compiled at optimisation level 1 and run."""
    import tensilelite.Components.Subtile.Kernel as SK
    namespace = {"__name__": SSE.__name__, "__package__": SSE.__package__}
    exec(compile(open(SSE.__file__).read(), SSE.__file__, "exec", optimize=1), namespace)
    refused = namespace["OddScaleSchemeError"]
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    assert namespace["oddScaleSchemes"](k((5, 4))) == ("modtile", None)
    for kernel in (k((5, 4), _ABTilePairA="AB_B16_TLU1"), k((4, 5), CompactLoopStore=True), k((4, 5), PackedC1IndicesX=[1, 2]),
                   _vector_kernel((4, 5), (2, 2), UseBias=2), _vector_kernel((4, 5), (2, 2), UseScaleAlphaVec=3)):
        with pytest.raises(refused):
            namespace["oddScaleSchemes"](kernel)
    namespace["isMxf4SubtilePath"] = lambda kernel: True
    with pytest.raises(refused, match="MXFP4"):
        namespace["oddScaleSchemes"](k((5, 4)))
    # an emission-time requirement raises as well
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="some_kernel"))
    namespace["modTileRequire"](writer, True, "holds")
    with pytest.raises(refused, match='^some_kernel: "modtile": does not hold$'):
        namespace["modTileRequire"](writer, False, "does not hold")
    assert SK.OddScaleSchemeError is SSE.OddScaleSchemeError


def _problem_type(dest):
    return {"OperationType": "GEMM", "DataType": "F8", "DestDataType": dest, "ComputeDataType": "s",
            "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
            "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32}


@pytest.mark.parametrize("dest", ["s", "h"])
@_BOTH_PATHS
def test_modtile_other_destinations(gp_gfx950, gfx950_iim, assembler, dest, path):
    """float32 and half destinations take the "modtile" ownership like bf16 (same loop, their own store)."""
    e = lambda mi, **over: _emit(gfx950_iim, assembler, mi, **dict(path, **over))
    pt = _problem_type(dest)
    for mi, tcs in ((_ODD_M5_2W, ["MXSA"]), ([16, 16, 128, 1, 1, 4, 5, 2, 2], ["MXSB"]), (_BOTH_ODD_2W, ["MXSA", "MXSB"])):
        src = e(mi, ProblemType=pt)
        regions = _regions(src)
        body = regions["MAINLOOP_C0"]
        for tc in ("MXSA", "MXSB"):
            sc, _ = _scale_path(src, tc)
            if tc in tcs:
                # dual-period: the pair dwords are prefetched in C1 and C0 reads the mod tile; single-period: all in C0
                inC0 = [0, 1, None] if path is _DU256 else [None]
                assert [i for _, _, _, i in sc.reads(body)] == inC0
                if path is not _DU256:
                    assert [i for _, _, _, i in sc.reads(regions["MAINLOOP_C1"])] == [0, 1]
                assert len(_mod_fixups(body, tc)) == 1
            # the global read follows the ownership of exactly the "modtile" dimensions
            assert _gr_follows_ownership(src, tc, 2, 5 if tc in tcs else 4) == (tc in tcs)
            assert not _fixups(src, tc)
        if "MXSA" in tcs and dest == "s":
            # ... and the float32 element stores of the last M slot are moved onto the wave's mod tile and back
            post = src[src.index("Start of post-loop code"):]
            held = {reg for reg, what, _ in _dist_entries(post, 2, 5) if what == "rows"}
            scaled = set(re.findall(r"^s_mul_i32 (s\d+), (?:%s), \d+\b" % "|".join(sorted(held)), post, re.M))
            assert [a for a, sreg in _address_moves(post) if sreg in scaled | held]
    # the loop is the bf16 kernel's: same scale reads and fix-ups
    def loop(src):
        body = _regions(src)["MAINLOOP_C0"]
        return [(tc, [r[1:] for r in sc.reads(body)], [f[1:] for f in sc.fixes(body)])
                for tc in ("MXSA", "MXSB") for sc in [_scale_path(src, tc)[0]]]
    assert loop(e(_BOTH_ODD_2W, ProblemType=pt)) == loop(e(_BOTH_ODD_2W))


# ---------------------------------------------------------------------------
# "modtile" and epilogue vectors (bias, ScaleAlphaVec) along M, N or both
_ODD_N5_2W = [16, 16, 128, 1, 1, 4, 5, 2, 2]    # MT128x160: 5 B tiles per wave, two waves in N
_VECTORS_M = {"UseBias": 1, "UseScaleAlphaVec": 1}
_VECTORS_N = {"UseBias": 2, "UseScaleAlphaVec": 2}
_VECTORS_MN = {"UseBias": 3, "UseScaleAlphaVec": 3}


def _vector_kernel(waveTile, waveGroup, **pt):
    from tensilelite.Common.DataType import DataType
    k = _kernel(waveTile, dict({"TransposeA": True, "TransposeB": False, "DestDataType": DataType("s"),
                                "MXBlockA": 32, "MXBlockB": 32}, **pt))
    k["MIWaveGroup"] = list(waveGroup)
    return k


@pytest.mark.parametrize("vectors", [_VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}, {"UseBias": 2},
                                     {"UseScaleAlphaVec": 6}, {"UseScaleAlphaVec": 7}])
def test_modtile_rule_with_a_vector_along_n(vectors):
    """The ownership of M does not enter a vector indexed along N; "modtile" on N with such a vector is refused."""
    # "modtile" on M only: the scheme stands
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2), **vectors)) == ("modtile", None)
    assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 1), **vectors)) == ("modtile", "perm")
    # "modtile" on N: refused, naming the dimension and the reason, for N alone and for both dimensions
    for waveTile in ((4, 5), (5, 5), (3, 15)):
        kernel = _vector_kernel(waveTile, (2, 2), **vectors)
        assert "an epilogue vector along N" in SSE.oddScaleSchemeRefusal(kernel, 1)
        with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has %d tiles on 2 waves, but the problem type "
                                                          "reads an epilogue vector along N" % waveTile[1]):
            SSE.oddScaleSchemes(kernel)
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: dimension 1 "):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), **vectors), "some_kernel")
    # where the rule does not give "modtile" on N there is nothing to refuse
    assert SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 1), **vectors)) == (None, "perm")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 1), (2, 2), **vectors)) == (None, "perm")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 4), (2, 2), **vectors)) == (None, None)


@pytest.mark.parametrize("vectors", [{}, _VECTORS_M, {"UseBias": 1}, {"UseScaleAlphaVec": 1}, {"UseScaleAlphaVec": 4},
                                     {"UseScaleAlphaVec": 5}, {"UseScaleAB": "Scalar"}])
def test_modtile_rule_without_a_vector_along_n(vectors):
    assert SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), **vectors)) == (None, "modtile")
    assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 2), **vectors)) == ("modtile", "modtile")


def test_modtile_rule_refuses_scale_ab_vectors():
    """ScaleAVec runs along M and ScaleBVec along N; neither read addresses a mod tile."""
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 0 .*UseScaleAB=Vector"):
        SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2), UseScaleAB="Vector"))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 .*an epilogue vector along N"):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), UseScaleAB="Vector"))
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (1, 2), UseScaleAB="Vector")) == ("perm", None)


def _vector_problem_type(vectors):
    return dict(_problem_type("s"), BiasDataTypeList=["s"], **vectors)


@pytest.mark.parametrize("vectors", [_VECTORS_M, _VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}])
@_BOTH_PATHS
def test_modtile_on_m_generates_with_epilogue_vectors(gp_gfx950, gfx950_iim, assembler, vectors, path):
    """A kernel with "modtile" on M is generated whatever the direction of its epilogue vectors."""
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, ProblemType=_vector_problem_type(vectors), **path)
    assert _uses_mod_tile(src, "MXSA")


@pytest.mark.parametrize("mi", [_ODD_N5_2W, _BOTH_ODD_2W])
@pytest.mark.parametrize("vectors", [_VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}])
@_BOTH_PATHS
def test_modtile_on_n_with_a_vector_along_n_is_rejected(gp_gfx950, gfx950_iim, assembler, mi, vectors, path):
    """Solution validation rejects it (a library build skips the solution); the kernel writer raises as the backstop."""
    pt = _vector_problem_type(vectors)
    sol = _solve(gfx950_iim, assembler, mi, ProblemType=pt, **path)
    assert not sol["Valid"]
    # the same tiles are valid with the vectors along M, and with one wave in N ("perm")
    assert _solve(gfx950_iim, assembler, mi, ProblemType=_vector_problem_type(_VECTORS_M), **path)["Valid"]
    assert _solve(gfx950_iim, assembler, mi[:8] + [1], ProblemType=pt, **path)["Valid"]


@_BOTH_PATHS
def test_modtile_on_n_generates_with_vectors_along_m(gp_gfx950, gfx950_iim, assembler, path):
    pt = _vector_problem_type(_VECTORS_M)
    for mi in (_ODD_N5_2W, _BOTH_ODD_2W):
        assert _uses_mod_tile(_emit(gfx950_iim, assembler, mi, ProblemType=pt, **path), "MXSB")


def test_modtile_single_period(gp_gfx950, gfx950_iim, assembler):
    src = _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    assert _mod_fixups(src, "MXSA")
    # M partitioned (MT352x128): the cut is at an even tile and only the piece with the mod tile is fixed up
    part = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 2, 2], **_DU256)
    body = _regions(part)["MAINLOOP_C0"]
    sc, _ = _scale_path(part, "MXSA")
    assert len(sc.fixes(body)) == len([r for r in sc.reads(body) if r[3] is None]) >= 1


def test_partition_candidate_that_does_not_converge(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys):
    """The scheduler says "no schedule for this candidate" with its own exception, and the search does not go on to the next candidate."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    assert not issubclass(LS.ScheduleNotConverged, (AssertionError, RuntimeError))
    mi = [16, 16, 128, 1, 1, 13, 5, 2, 2]
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_assign_vgpr_tiles_free_list_pass", lambda self, pad_short_partitions: False)
        # A tolerant writer (tuning) skips the kernel like any other codegen failure, not into the next candidate or the whole run.
        assert _dropped(gfx950_iim, assembler, mi, errorTolerant=True, **_DU256) == (-2, "")
        assert "Failed to generate assembly source code" in capsys.readouterr().out
        # A strict writer (library build) must not silently drop the solution.
        with pytest.raises(LS.ScheduleNotConverged):
            _dropped(gfx950_iim, assembler, mi, **_DU256)
    # an assertion inside a candidate is a failed assertion, not "next candidate"
    def broken(self, pad_short_partitions):
        raise AssertionError("broken scheduler")
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_assign_vgpr_tiles_free_list_pass", broken)
        with pytest.raises(AssertionError, match="broken scheduler"):
            _emit(gfx950_iim, assembler, mi, **_DU256)


def test_partition_candidates_are_sizes(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """Every candidate of the search is a pair of sizes: the whole dimension, then cuts in two from the most balanced one up."""
    import tensilelite.Components.Subtile.Kernel as SK
    tried = []
    real = SK.LogicalScheduler.getNumVgpr
    def need(self, *args, **kwargs):
        tried.append((self.config.partitionSizeM, self.config.partitionSizeN))
        return 10 ** 6
    monkeypatch.setattr(SK.LogicalScheduler, "getNumVgpr", need)
    assert _dropped(gfx950_iim, assembler, [16, 16, 128, 1, 1, 13, 5, 2, 2], **_DU256) == (-2, "")
    assert [t for i, t in enumerate(tried) if t not in tried[:i]] == [(13, 5), (8, 5), (10, 5), (12, 5)]


@pytest.mark.parametrize("mi,tc", [([16, 16, 128, 1, 1, 13, 5, 2, 2], "MXSA"), ([16, 16, 128, 1, 1, 5, 13, 2, 2], "MXSB")])
def test_modtile_single_period_cut_below_half(gp_gfx950, gfx950_iim, assembler, mi, tc):
    """13 tiles next to 5 (65 per wave) are cut at 8 + 5."""
    src = _emit(gfx950_iim, assembler, mi, **_DU256)
    assert not _fixups(src, "MXSA") and not _fixups(src, "MXSB")
    assert _mod_fixups(src, "MXSA") and _mod_fixups(src, "MXSB")
    body = _regions(src)["MAINLOOP_C0"]
    # two read events: six pair dwords and the mod tile in all
    sc, _ = _scale_path(src, tc)
    reads = sc.reads(body)
    assert sorted(i for _, _, _, i in reads if i is not None) == [0, 1, 2, 3, 4, 5] and len(reads) == 7
    assert len(sc.fixes(body)) == 1


# ---------------------------------------------------------------------------
# "modtile" store epilogue: the mod tile's per-wave distance

_SGPR_WRITE = re.compile(r"^\s*(?:s_(?!cmp|cbranch|branch|bitcmp|setpc|waitcnt|nop|barrier|endpgm)\w+|v_readfirstlane_b32) (s\d+),", re.M)


def _store_arms(src):
    return re.split(r"/\* edge=[01], allocate", src[src.index("Start of post-loop code"):])[1:]


@pytest.mark.parametrize("mi,dims", [(_ODD_M5_2W, ["rows"]), (_BOTH_ODD_2W, ["rows", "columns"])])
@_BOTH_PATHS
def test_modtile_distance_is_computed_once_per_store_arm(gp_gfx950, gfx950_iim, assembler, mi, dims, path):
    src = _emit(gfx950_iim, assembler, mi, **path)
    post = src[src.index("Start of post-loop code"):]
    armsWithEntry = 0
    for arm in _store_arms(src):
        entries = _dist_entries(arm, 2, 5)
        if not entries:
            continue
        armsWithEntry += 1
        assert sorted(e[1] for e in entries) == sorted(set(e[1] for e in entries)), "once per dimension"
        assert set(e[1] for e in entries) <= set(dims)
        assert len({e[0] for e in entries}) == len(entries), "one sgpr per dimension"
        for reg, _, end in entries:
            # the register is held from its entry on: it is read (scaled by a byte width, or added to a
            # coordinate or address as it is) before anything writes it again
            rewrite = next((m.start() for m in _SGPR_WRITE.finditer(arm[end:]) if m.group(1) == reg), len(arm) - end)
            held = arm[end:end + rewrite]
            uses = re.findall(r"^(?:s_mul_i32 s\d+, %s, \d+|v_(?:add|sub)_u32 (v\d+), \1, %s)\b" % (reg, reg), held, re.M)
            assert uses, "an entry is only emitted for an arm that uses it"
    assert armsWithEntry >= 2, "edge and non-edge arms"
    assert len(_dist_entries(post, 2, 5)) == sum(len(_dist_entries(arm, 2, 5)) for arm in _store_arms(src)), "only at a store arm's entry"
    # the uses scale the held distance instead of recomputing it: bias / ScaleAlphaVec / D addresses take 4 bytes per row
    held = {reg for reg, what, _ in _dist_entries(post, 2, 5) if what == "rows"}
    assert re.search(r"^s_mul_i32 s\d+, (?:%s), 4\b" % "|".join(sorted(held)), post, re.M)


@_BOTH_PATHS
def test_modtile_distance_sgpr_over_budget_drops_the_kernel(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys, path):
    """The held distance is the only form: a store arm that cannot spare the sgpr drops the kernel (error code -2)."""
    import tensilelite.KernelWriterAssembly as KWA
    hoisted = _emit(gfx950_iim, assembler, _BOTH_ODD_2W, **path)
    assert _dist_entries(hoisted, 2, 5)

    # Every sgpr up to the cap is in use when a store arm asks for the distance
    # register: holding it grows the pool past MaxSgpr.
    real = MTS.modTileDistHold
    passes = []
    def tight(self):
        passes.append(self.states.kernelName)
        cap = self.states.regCaps["MaxSgpr"]
        fill = []
        while self.sgprPool.size() < cap or self.sgprPool.available() > 0:
            fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
        try:
            real(self)
        finally:
            for f in fill:
                self.sgprPool.checkIn(f)
    monkeypatch.setattr(MTS, "modTileDistHold", tight)
    capsys.readouterr()
    assert _dropped(gfx950_iim, assembler, _BOTH_ODD_2W, **path) == (-2, "")
    assert len(passes) == 1, "no second generation pass"
    msg = capsys.readouterr().out
    assert "Tensile::WARNING: Failed to generate assembly source code" in msg
    assert passes[0] in msg and '"modtile" on dimension 0' in msg and "holding the mod-tile distance for a store arm needs" in msg
    # and the same kernel is generated as before when the pool has room
    monkeypatch.setattr(MTS, "modTileDistHold", real)
    assert _emit(gfx950_iim, assembler, _BOTH_ODD_2W, **path) == hoisted


@_BOTH_PATHS
def test_modtile_distance_hold_is_taken_before_the_batches_are_sized(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys, path):
    """The store sizes its batches from the sgprs left under the cap, so the hold is in the pool by then.

    With exactly as many sgprs left as the hold needs, the arm is generated (the batch is sized from what
    remains); with one fewer the kernel is dropped for the hold, by name, not for a batch that overflows.
    """
    import tensilelite.KernelWriterAssembly as KWA
    import tensilelite.AsmStoreState as ASS
    real = MTS.modTileDistHold
    order = []
    def hold(self):
        order.append("hold")
        real(self)
        order.append(sorted(self.states.modTileDist))
    realInit = ASS.StoreState.__init__
    def storeState(self, writer, *args, **kwargs):
        order.append("size")
        return realInit(self, writer, *args, **kwargs)
    monkeypatch.setattr(MTS, "modTileDistHold", hold)
    monkeypatch.setattr(ASS.StoreState, "__init__", storeState)
    _emit(gfx950_iim, assembler, _BOTH_ODD_2W, **path)
    arms = [order[i:i + 3] for i in range(0, len(order), 3)]
    assert arms and all(arm == ["hold", [0, 1], "size"] for arm in arms), arms

    def leave(spare):
        def tight(self):
            cap = self.states.regCaps["MaxSgpr"]
            fill = []
            while self.sgprPool.size() < cap - spare or self.sgprPool.available() > spare:
                fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
            try:
                real(self)
            finally:
                for f in fill:
                    self.sgprPool.checkIn(f)
        return tight
    monkeypatch.setattr(ASS.StoreState, "__init__", realInit)
    monkeypatch.setattr(MTS, "modTileDistHold", leave(1))
    capsys.readouterr()
    assert _dropped(gfx950_iim, assembler, _BOTH_ODD_2W, **path) == (-2, "")
    assert '"modtile" on dimension 1: holding the mod-tile distance for a store arm needs' in capsys.readouterr().out
    monkeypatch.setattr(MTS, "modTileDistHold", leave(2))
    assert _dist_entries(_emit(gfx950_iim, assembler, _BOTH_ODD_2W, **path), 2, 5)


@_BOTH_PATHS
def test_modtile_distance_is_not_available_outside_a_store_arm(gp_gfx950, gfx950_iim, assembler, monkeypatch, path):
    """There is no recompute-at-each-use form to fall into."""
    import tensilelite.KernelWriterAssembly as KWA
    monkeypatch.setattr(MTS, "modTileDistHold", lambda self: None)
    with pytest.raises(SSE.OddScaleSchemeError, match="mod-tile distance of dimension 0 used outside a store arm"):
        _emit(gfx950_iim, assembler, _ODD_M5_2W, **path)


@_BOTH_PATHS
def test_perm_kernel_holds_no_mod_tile_distance(gp_gfx950, gfx950_iim, assembler, path):
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_1W, **path)
    assert not _uses_mod_tile(src, "MXSA") and not _uses_mod_tile(src, "MXSB")
    # nothing reads the wave's Serial into an sgpr for a distance, whatever its constants
    post = src[src.index("Start of post-loop code"):]
    assert not re.search(r"^v_readfirstlane_b32 (s\d+), v\[vgprSerial\][^\n]*\ns_lshr_b32 \1, \1, \d+\b[^\n]*\n(?:s_and_b32[^\n]*\n)?s_mul_i32 \1, \1, \d+\b[^\n]*\ns_sub_u32 \1, \d+, \1\b",
                         post, re.M)


# ---------------------------------------------------------------------------
# LDS: the scale region of an odd dimension needs no allocation behind it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi,over,tc", [
    ([16, 16, 128, 1, 1, 4, 7, 1, 1], _DU128, "MXSB"),    # 7 tiles on one wave: 4 swizzle groups fill the region
    ([16, 16, 128, 1, 1, 4, 7, 1, 1], _DU256, "MXSB"),
    ([16, 16, 128, 1, 1, 7, 7, 1, 1], _DU128, "MXSB"),
    ([16, 16, 128, 1, 1, 2, 15, 2, 1], _DU256, "MXSB"),   # 15 tiles on one wave: 8 groups
])
def test_odd_scale_region_ends_at_the_lds_allocation(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over, tc):
    """The aligned group reads end inside the scale region, so the LDS allocation ends with the last region."""
    import tensilelite.Components.Subtile.SubtileLdsLayout as SL
    import tensilelite.KernelWriter as KW
    seen = []
    real = SL.applyLdsLayout
    def apply(writer, kernel):
        layout = real(writer, kernel)
        ti = SL.tileInfoOf(writer, tc)
        seen.append((layout, int(kernel["LdsNumBytes"]), int(kernel["NumLdsBlk"]),
                     int(ti.lrGlobalSubtileGrid[0]), int(ti.lrGlobalSubtileGrid[1]) * int(ti.lrSubtileSize)))
        return layout
    for module in (SL, KW):
        if getattr(module, "applyLdsLayout", None) is real:
            monkeypatch.setattr(module, "applyLdsLayout", apply)
    src = _emit(gfx950_iim, assembler, mi, **over)
    layout, ldsNumBytes, numLdsBlk, groups, groupBytes = seen[-1]
    assert max(layout.offsets, key=layout.offsets.get) == tc, "the case is the last region"
    regionBytes = layout.totalSize - layout.offsets[tc]
    assert groups * groupBytes == regionBytes, "the case is a region its swizzle groups fill"
    # nothing is allocated behind the last region ...
    assert ldsNumBytes == layout.totalSize * numLdsBlk
    assert re.search(r"^\s*\.amdhsa_group_segment_fixed_size %u\b" % ldsNumBytes, src, re.M)
    # ... and the highest group dword the kernel reads is the region's last group
    sc, _ = _scale_path(src, tc)
    assert sc.modAddr is None and sc.offsets[-1] == (groups - 1) * groupBytes


# ---------------------------------------------------------------------------
# The partition the main loop is scheduled with
# ---------------------------------------------------------------------------
def test_partition_candidates_cut_one_dimension_and_block_scheduling_has_no_odd_dimension(monkeypatch):
    """What the rebuild of an odd dimension's cuts in mainLoop relies on."""
    from tensilelite.Common import Utilities
    from tensilelite.Components.Subtile.LogicalScheduler import SchedulerConfig
    for M in range(1, 17):
        for N in range(1, 17):
            tiles = [types.SimpleNamespace(localMMATileGrid=[t, 1]) for t in (M, N)]
            candidates = SchedulerConfig.get_partition_candidates(*tiles)
            assert candidates[0] == (M, N)
            # one dimension is cut, the other is whole in every candidate
            assert all(c[0] == M for c in candidates) or all(c[1] == N for c in candidates)
    # block scheduling (the filter "wider") is a tile of the MXFP4 subtile path, where the odd schemes are refused
    kernel = _vector_kernel((5, 4), (2, 2))
    kernel.update(PostLoopStoreInNll=True, MacroTile0=256, MacroTile1=256)
    assert not Utilities.plsinBlockSchedTile(kernel)
    monkeypatch.setattr(SSE, "isMxf4SubtilePath", lambda kernel: True)
    monkeypatch.setattr(Utilities, "isMxf4SubtilePath", lambda kernel: True)
    assert Utilities.plsinBlockSchedTile(kernel)
    assert "do not apply to the MXFP4 subtile path" in SSE.oddScaleSchemeRefusal(kernel, 0)


def _partition_of(monkeypatch, gfx950_iim, assembler, mi, **over):
    """(chosen partition, candidates passed over) of the kernel's main loop, from the writer's state.

    The partition is chosen when the loop is scheduled; whether the rest of the kernel (the store) then fits
    this test template's registers is not what is pinned here, so a later error code is let through.
    """
    import tensilelite.KernelWriterAssembly as KWA
    seen = []
    real = KWA.KernelWriterAssembly.kernelBodySubtile
    def body(self, *args, **kwargs):
        try:
            return real(self, *args, **kwargs)
        finally:
            seen.append((self.states.subtilePartition, self.states.subtilePartitionsPassedOver))
    with monkeypatch.context() as m:
        m.setattr(KWA.KernelWriterAssembly, "kernelBodySubtile", body)
        try:
            _emit(gfx950_iim, assembler, mi, **over)
        except AssertionError as ex:
            assert "codegen failed (err=-2)" in str(ex)
    assert len(seen) == 1
    return seen[0]


_T13x5 = [16, 16, 128, 1, 1, 13, 5, 2, 2]     # MT416x160
_T5x13 = [16, 16, 128, 1, 1, 5, 13, 2, 2]     # MT160x416


@pytest.mark.parametrize("mi,over,partition,passedOver", [
    # 13 tiles on two waves next to 5 (DepthU 256): 8 + 5, the first cut tried
    (_T13x5, _DU256, (8, 5), ["13 x 5: 308 vgprs + 2 for the tail's iteration count, 229 available"]),
    (_T5x13, _DU256, (5, 8), ["5 x 13: 308 vgprs + 2 for the tail's iteration count, 229 available"]),
    # ordinary cases: an even kernel, a dimension in one piece, "perm" in pieces, the dual-period forced split
    # (an even kernel is searched on its tiles alone: the tail's scratch is not part of its budget)
    ([16, 16, 128, 1, 1, 8, 8, 2, 2], _DU256, (8, 4), ["8 x 8: 272 vgprs, 239 available"]),
    (_ODD_M7_2W, _DU256, (7, 4), ["7 x 8: 256 vgprs + 2 for the tail's iteration count, 236 available"]),
    # 13 tiles are 8 + 5 with and without GlobalSplitU (10 + 3 would fit the Stream-K kernel as well)
    (_ODD_M13, dict(_DU256, StreamK=3, GlobalSplitU=0), (8, 4), ["13 x 4: 290 vgprs, 237 available"]),
    (_ODD_M13, _DU256, (8, 4), ["13 x 4: 290 vgprs + 2 for the tail's iteration count, 237 available"]),
    (_ODD_M5_2W, _DU128, (3, 2), []),
    (_ODD_M9_2W, _DU128, (5, 4), []),
])
def test_chosen_partition_is_recorded(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over, partition, passedOver):
    """The partition a kernel is scheduled with, and every candidate passed over on the way, are on the writer's state."""
    chosen, skipped = _partition_of(monkeypatch, gfx950_iim, assembler, mi, **over)
    assert chosen == partition
    assert list(skipped) == passedOver


def test_tail_scratch_is_in_the_budget_of_odd_scale_dimensions_only(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The search adds the tail's scratch for a kernel with an odd scale dimension, and never for an even one."""
    import tensilelite.KernelWriterAssembly as KWA
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    asked = []
    real = KWA.KernelWriterAssembly.tailLoopNumIterVgprs
    def count(self, kernel):
        asked.append(real(self, kernel))
        # what the count is made of: nothing without a tail loop, LocalSplitU's three or the GSU component's, whichever is larger
        gsu = asked[-1]
        assert real(self, {"NoTailLoop": True, "LocalSplitU": 2}) == 0
        assert real(self, {"NoTailLoop": False, "LocalSplitU": 1}) == gsu
        assert real(self, {"NoTailLoop": False, "LocalSplitU": 2}) == max(3, gsu)
        return asked[-1]
    monkeypatch.setattr(KWA.KernelWriterAssembly, "tailLoopNumIterVgprs", count)
    def stop(self, writer, *args, **kwargs):
        raise _PartitionChosen()
    monkeypatch.setattr(LS.LogicalScheduler, "allocVgprTiles", stop)
    for mi, over, scratch in (([16, 16, 128, 1, 1, 8, 8, 2, 2], _DU256, []),
                              ([16, 16, 128, 1, 1, 4, 4, 2, 2], _DU128, []), ([16, 16, 128, 1, 1, 4, 4, 2, 2], _DU256, []),
                              (_ODD_M13, _DU256, [2]), (_ODD_M13, dict(_DU256, StreamK=3, GlobalSplitU=0), [0]),
                              (_ODD_M7_2W, _DU256, [2]), (_ODD_M5_2W, _DU128, [2]), (_ODD_M5_2W, _DU256, [2])):
        del asked[:]
        with pytest.raises(_PartitionChosen):
            _emit(gfx950_iim, assembler, mi, **over)
        assert asked == scratch, (mi, over)


# The partition of every DepthU 256 kernel with an odd dimension whose main loop
# is not scheduled in one piece: all valid MIWaveTile up to 16 x 16 on the 1x2,
# 2x1, 2x2, 1x4, 4x1, 2x4 and 4x2 wave layouts (single-period kernels search
# the partition; the dual-period DepthU 128 kernels have a forced split), and
# the four kernels of test_large_odd_tile_count_emits_single_period.
#
# Columns: waves, tiles per wave, the partition (M x N tiles).  A dimension
# that is cut takes the most balanced cut at an even tile, so the cut of an odd
# scale dimension follows from its tile count (7: 4 + 3, 9: 6 + 3, 11: 6 + 5,
# 13: 8 + 5, 15: 8 + 7) and is the same for a Stream-K kernel (the shipped
# DepthU 256 parameters: the tail's iteration count takes no vgpr) and for a
# GlobalSplitU kernel (two scratch vgprs while the loop holds its tiles): both
# are checked against the one column.  A change of any cut changes generated
# kernels: update the row together with a verification of the kernel.
_PINNED_CUTS = """
    1x2 7x7   7x4
    1x2 7x8   7x4
    1x2 8x7   4x7
    1x2 9x5   6x5
    1x2 9x6   6x6
    1x2 9x7   6x7
    1x2 10x5  5x5
    1x2 10x7  5x7
    1x2 11x3  6x3
    1x2 11x4  6x4
    1x2 11x5  6x5
    1x2 11x6  6x6
    1x2 12x3  6x3
    1x2 12x5  6x5
    1x2 13x1  8x1
    1x2 13x2  8x2
    1x2 13x3  8x3
    1x2 13x4  8x4
    1x2 14x1  7x1
    1x2 14x3  7x3
    1x2 15x1  8x1
    1x2 15x2  8x2
    1x2 16x1  8x1
    1x4 8x7   4x7
    1x4 10x5  5x5
    1x4 12x3  6x3
    1x4 12x5  6x5
    1x4 13x4  8x4
    1x4 14x1  7x1
    1x4 14x3  7x3
    1x4 14x5  7x5
    1x4 15x4  8x4
    1x4 16x1  8x1
    1x4 16x3  8x3
    2x1 1x13  1x8
    2x1 1x14  1x7
    2x1 1x15  1x8
    2x1 1x16  1x8
    2x1 2x13  2x8
    2x1 2x15  2x8
    2x1 3x11  3x6
    2x1 3x12  3x6
    2x1 3x13  3x8
    2x1 3x14  3x7
    2x1 4x11  4x6
    2x1 4x13  4x8
    2x1 5x9   5x6
    2x1 5x10  5x5
    2x1 5x11  5x6
    2x1 5x12  5x6
    2x1 6x9   6x6
    2x1 6x11  6x6
    2x1 7x7   7x4
    2x1 7x8   7x4
    2x1 7x9   7x6
    2x1 7x10  7x5
    2x1 8x7   4x7
    2x2 1x13  1x8
    2x2 1x14  1x7
    2x2 1x15  1x8
    2x2 1x16  1x8
    2x2 2x13  2x8
    2x2 2x15  2x8
    2x2 3x11  3x6
    2x2 3x12  3x6
    2x2 3x13  3x8
    2x2 3x14  3x7
    2x2 3x15  3x8
    2x2 4x11  4x6
    2x2 4x13  4x8
    2x2 5x9   5x6
    2x2 5x10  5x5
    2x2 5x11  5x6
    2x2 5x12  5x6
    2x2 5x13  5x8
    2x2 6x9   6x6
    2x2 6x11  6x6
    2x2 7x7   7x4
    2x2 7x8   7x4
    2x2 7x9   7x6
    2x2 7x10  7x5
    2x2 8x7   4x7
    2x2 9x5   6x5
    2x2 9x6   6x6
    2x2 9x7   6x7
    2x2 10x5  5x5
    2x2 10x7  5x7
    2x2 11x3  6x3
    2x2 11x4  6x4
    2x2 11x5  6x5
    2x2 11x6  6x6
    2x2 12x3  6x3
    2x2 12x5  6x5
    2x2 13x1  8x1
    2x2 13x2  8x2
    2x2 13x3  8x3
    2x2 13x4  8x4
    2x2 13x5  8x5
    2x2 14x1  7x1
    2x2 14x3  7x3
    2x2 15x1  8x1
    2x2 15x2  8x2
    2x2 15x3  8x3
    2x2 16x1  8x1
    2x4 14x1  7x1
    4x1 1x14  1x7
    4x1 1x16  1x8
    4x1 3x12  3x6
    4x1 3x14  3x7
    4x1 3x16  3x8
    4x1 4x13  4x8
    4x1 4x15  4x8
    4x1 5x10  5x5
    4x1 5x12  5x6
    4x1 5x14  5x7
    4x1 7x8   7x4
    4x2 1x14  1x7
"""


def _pinned_cuts():
    for line in _PINNED_CUTS.split("\n"):
        if line.strip():
            waves, tiles, cut = line.split()
            pair = lambda text: tuple(int(x) for x in text.split("x"))
            mi = [16, 16, 128, 1, 1, *pair(tiles), *pair(waves)]
            yield pytest.param(mi, dict(StreamK=3, GlobalSplitU=0), pair(cut), id="%s:%s-streamk" % (waves, tiles))
            yield pytest.param(mi, {}, pair(cut), id="%s:%s-gsu" % (waves, tiles))


class _PartitionChosen(BaseException):
    """Stops a kernel's generation once its partition is chosen (not an Exception: the writer does not catch it)."""


@pytest.mark.parametrize("mi,over,cut", list(_pinned_cuts()))
def test_partition_cut_is_pinned(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over, cut):
    """The cut of the main loop's tiles, for every odd configuration that is not scheduled in one piece."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    def stop(self, writer, *args, **kwargs):
        raise _PartitionChosen(writer.states.subtilePartition, writer.states.subtilePartitionsPassedOver)
    monkeypatch.setattr(LS.LogicalScheduler, "allocVgprTiles", stop)
    with pytest.raises(_PartitionChosen) as chosen:
        _emit(gfx950_iim, assembler, mi, **dict(_DU256, **over))
    partition, passedOver = chosen.value.args
    assert partition == cut
    assert passedOver, "a kernel scheduled in one piece does not belong in the table"


def test_unsupported_marks_of_an_abandoned_register_assignment_are_dropped():
    """The free-list assignment is tried twice; a mark made by the abandoned first attempt does not survive it."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    sched = LS.LogicalScheduler.__new__(LS.LogicalScheduler)
    sched._partitions = []
    sched.scaleSchemeUnserved = {"SB"}
    calls = []
    def attempt(pad_short_partitions):
        calls.append(pad_short_partitions)
        if not pad_short_partitions:
            sched.scaleSchemeUnserved.add("SA")     # what the attempt that does not converge leaves behind
            return False
        return True
    sched._assign_vgpr_tiles_free_list_pass = attempt
    sched._assign_vgpr_tiles_free_list()
    assert calls == [False, True]
    assert sched.scaleSchemeUnserved == {"SB"}


# ---------------------------------------------------------------------------
# Scale registers of a group-read dimension: one per tile pair
# ---------------------------------------------------------------------------
def _scale_register_peaks(monkeypatch, gfx950_iim, assembler, mi, **over):
    """{tensor: number of scale register tiles the main loop's schedule allocates}."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    real = LS.LogicalScheduler.allocVgprTiles
    def alloc(self, *args, **kwargs):
        seen.append({t: self.tile_peaks.get(t, 0) for t in ("SA", "SB")})
        return real(self, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "allocVgprTiles", alloc)
        src = _emit(gfx950_iim, assembler, mi, **over)
    assert len(seen) == 1
    return seen[0], src


@pytest.mark.parametrize("mi,over,peaks", [
    (_ODD_M5_1W, _DU128, {"SA": 3, "SB": 2}),        # "perm", 5 tiles: three pair dwords; the even N side: two
    (_ODD_M5_2W, _DU128, {"SA": 3, "SB": 2}),        # "modtile": two pair dwords (prefetched in C1) and the mod tile
    (_BOTH_ODD_2W, _DU128, {"SA": 3, "SB": 3}),
    (_ODD_M9_1W, _DU128, {"SA": 5, "SB": 4}),        # two partitions, one read event: one set
])
def test_odd_dimension_has_one_scale_register_per_pair(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over, peaks):
    got, src = _scale_register_peaks(monkeypatch, gfx950_iim, assembler, mi, **over)
    assert got == peaks
    # every register the loop's reads fill is an MFMA operand: none is idle.  The loop is C0 and C1: a
    # "modtile" kernel reads its entry scales in C1, for the C0 that follows.
    regions = _regions(src)
    sc, _ = _scale_path(src, "MXSA")
    filled = {dst for name in ("MAINLOOP_C0", "MAINLOOP_C1") for _, dst, _, _ in sc.reads(regions[name])}
    used = {m.sa for m in sc.mfmas(regions["MAINLOOP_C0"])}
    assert len(filled) == peaks["SA"] and filled <= used


def test_piece_end_keeps_a_register_for_the_group_behind_it(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """ "perm" on a dimension read in pieces: the odd tile that ends the first piece has its own register (LogicalScheduler._reg_tile)."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    real = LS.LogicalScheduler.allocVgprTiles
    def alloc(self, *args, **kwargs):
        seen.append((self.config.partitionSizeM, sorted(self.config.scalePieceEndTiles("SA")),
                     sorted({self._reg_tile("SA", t) for t in range(self.config.numMFMATilesM)})))
        return real(self, *args, **kwargs)
    monkeypatch.setattr(LS.LogicalScheduler, "allocVgprTiles", alloc)
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 1, 2], **_DU256)
    (cut, ends, keys), = seen
    assert cut == 6 and ends == [5] and keys == [0, 2, 4, 5, 6, 8, 10]      # 11 tiles: 6 + 5
    body = _regions(src)["MAINLOOP_C0"]
    events = _piece_events(body, "MXSA")
    behind = [b for _, b in events if b is not None]
    assert behind and all(b not in regs for regs, b in events if b is not None)


# ---------------------------------------------------------------------------
# Solution validation rejects what the schemes refuse (the predicate of oddScaleScheme)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi,pt,valid", [
    (_ODD_M5_2W, {}, True),
    (_ODD_M5_2W, {"DestDataType": "F8"}, False),                   # "modtile" and an 8-bit float destination
    (_ODD_M5_1W, {"DestDataType": "F8"}, True),                    # "perm": any destination
    (_SKINNY_MWG, {"DestDataType": "F8"}, True),                   # one tile per wave: "perm"
    ([16, 16, 128, 1, 1, 4, 4, 2, 2], {"DestDataType": "F8"}, True),
    (_ODD_N5_2W, {"UseBias": 2, "BiasDataTypeList": ["s"], "DestDataType": "s"}, False),     # "modtile" on N, a vector along N
    (_ODD_M5_2W, {"UseBias": 2, "BiasDataTypeList": ["s"], "DestDataType": "s"}, True),
    (_ODD_M5_2W, {"UseE": True, "Activation": True, "ActivationType": "hipblaslt_all", "DestDataType": "s"}, False),   # "modtile" and an E output
    (_ODD_N5_2W, {"UseE": True, "Activation": True, "ActivationType": "hipblaslt_all", "DestDataType": "s"}, False),
    (_ODD_M5_1W, {"UseE": True, "Activation": True, "ActivationType": "hipblaslt_all", "DestDataType": "s"}, True),    # "perm": no mod tile
])
@_BOTH_PATHS
def test_solution_validation_follows_the_refusal_predicate(gp_gfx950, gfx950_iim, assembler, mi, pt, valid, path):
    problemType = dict(_problem_type("b"), **pt)
    sol = _solve(gfx950_iim, assembler, mi, ProblemType=problemType, **path)
    assert bool(sol["Valid"]) == valid
    if valid:
        refusals = [SSE.oddScaleSchemeRefusal(sol, d) for d in (0, 1) if SSE.isOddScaleDim(sol, d)]
        assert not any(refusals)


def test_refused_solution_names_the_reason(gp_gfx950, gfx950_iim, assembler, capsys):
    from tensilelite.SolutionStructs import Solution
    params = _make_params(gfx950_iim, _ODD_M5_2W, 128, PrefetchGlobalRead=2, ProblemType=dict(_problem_type("b"), DestDataType="F8"))
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    assert not sol["Valid"]
    assert "odd MIWaveTile=[5, 4] MX scale: dimension 0 has 5 tiles on 2 waves" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Store arms of a "modtile" kernel: epilogue vectors, beta, Stream-K, and the
# writer after a kernel that failed
# ---------------------------------------------------------------------------
def _moves_with(text, mnemonic):
    """Address vgprs moved onto a mod tile and back around an instruction that starts with `mnemonic`."""
    return [m.group(1) for m in re.finditer(
        r"^v_add_u32 (v\d+), \1, (s\d+)\b[^\n]*\n((?:(?!v_add_u32 \1, \1,)[^\n]*\n)*?)v_sub_u32 \1, \1, \2\b", text, re.M)
        if re.search(r"^%s" % mnemonic, m.group(3), re.M)]


@pytest.mark.parametrize("vectors,loads", [({}, 0), ({"UseBias": 1}, 1), ({"UseScaleAlphaVec": 1}, 1), (_VECTORS_M, 2)])
@_BOTH_PATHS
def test_modtile_vector_loads_address_the_mod_tile(gp_gfx950, gfx950_iim, assembler, vectors, loads, path):
    """Bias and ScaleAlphaVec along M sit in LDS by row: the load for a wave's mod tile is moved by its distance and back."""
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, ProblemType=_vector_problem_type(vectors), **path)
    arms = _store_arms(src)
    perArm = [len(_moves_with(arm, "ds_read_")) for arm in arms]
    # in an arm that holds the row distance, every mod-tile element loads each of its vectors through a moved address
    withDist = [n for arm, n in zip(arms, perArm) if any(what == "rows" for _, what, _ in _dist_entries(arm, 2, 5))]
    assert withDist or not loads
    if loads:
        assert max(perArm) > 0 and all(n % loads == 0 for n in perArm), perArm
        assert any(n >= loads for n in withDist)
    else:
        assert not any(perArm)
    # an arm without the distance moves nothing
    assert not [n for arm, n in zip(arms, perArm) if n and not _dist_entries(arm, 2, 5)]


@_BOTH_PATHS
def test_modtile_beta_arm_loads_c_at_the_mod_tile(gp_gfx950, gfx950_iim, assembler, path):
    """The float32 store of the last M slot and the load of C for it (beta) go to the wave's mod tile."""
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, ProblemType=_problem_type("s"), **path)
    arms = _store_arms(src)
    stores = [len(_moves_with(arm, "buffer_store_")) for arm in arms]
    loads = [len(_moves_with(arm, "buffer_load_")) for arm in arms]
    assert any(stores), "the element stores of D"
    assert any(loads) and not all(loads), "C is loaded in the beta arms only"
    assert all(s_ > 0 for s_, l_ in zip(stores, loads) if l_), "an arm that loads C at the mod tile stores D there"
    # without beta nothing loads C
    noBeta = _emit(gfx950_iim, assembler, _ODD_M5_2W, ProblemType=dict(_problem_type("s"), UseBeta=False), **path)
    assert not any(_moves_with(arm, "buffer_load_") for arm in _store_arms(noBeta))


def test_stream_k_kernel_with_an_odd_dimension(gp_gfx950, gfx950_iim, assembler):
    """Stream-K arms of a "modtile" kernel: the loop keeps the scheme and every arm that addresses a mod tile holds the distance."""
    even = [16, 16, 128, 1, 1, 4, 4, 2, 2]
    # PrefetchAcrossPersistent is rejected for every subtile kernel (test_subtile_pap_reject.py).
    over = {"StreamK": 3}
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W, **dict(_DU128, **over))
    ref = _emit(gfx950_iim, assembler, even, **dict(_DU128, **over))
    assert len(_store_arms(src)) == len(_store_arms(ref)) > len(_store_arms(_emit(gfx950_iim, assembler, _ODD_M5_2W, **_DU128)))
    # the loop is the plain kernel's scheme
    assert _uses_mod_tile(src, "MXSA") and _mod_fixups(_regions(src)["MAINLOOP_C0"], "MXSA")
    # every arm that addresses a mod tile computes the distance at its entry, once
    post = src[src.index("Start of post-loop code"):]
    perArm = [_dist_entries(arm, 2, 5) for arm in _store_arms(src)]
    assert sum(len(e) for e in perArm) == len(_dist_entries(post, 2, 5)) >= 2
    assert all(len(e) <= 1 for e in perArm)
    assert not _dist_entries(ref, 2, 5)


@_BOTH_PATHS
def test_modtile_guard_is_the_only_guard_of_its_dimension(gp_gfx950, gfx950_iim, assembler, path):
    """An arm computes the valid rows / columns of a "modtile" dimension once, in slot order, not after the contiguous count."""
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_2W, **path)
    even = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], **path)
    guarded = 0
    for text, slots in ((src, True), (even, False)):
        for arm in _store_arms(text):
            for tc, guard, size in (("MXSA", "M", "SizeI"), ("MXSB", "N", "SizeJ")):
                valid = re.findall(r"^s_sub_u32 s\[sgprSubtile%sGuard\], s\[sgpr%s\], " % (guard, size), arm, re.M)
                assert len(valid) <= 1, "the rows inside the matrix are taken once per arm"
                assert _guard_counts_slots(arm, tc, 5) == (slots and bool(valid))
                guarded += slots and bool(valid)
            # one read of the wave's Serial serves both guards
            assert len(re.findall(r"^v_readfirstlane_b32 s\d+, v\[vgprSerial\][^\n]*\ns_lshr_b32 (s\d+), \1, 6\b", arm, re.M)) <= 1 + 2 * slots
    assert guarded >= 2


@_BOTH_PATHS
def test_modtile_vector_load_is_not_split_over_a_batch(gp_gfx950, gfx950_iim, assembler, monkeypatch, path):
    """The address is on the mod tile for one load only: a vector along M whose loads were split over a batch is an error, not a wrong read."""
    from tensilelite.Components import GlobalWriteBatch as GWB
    real = GWB.GlobalWriteBatchWriter._emitElt0EpilogueLoads
    split = []
    def narrow(self, module, addrCalc, mask, elementIdx, bufferOOB, loadInputCode, factor_gwvw, preamble=False):
        # what a vector along N gets: width 1, the rest of the batch loaded separately
        if not self.factorDim and self.ss.cfg.gwvw > 1:
            split.append(factor_gwvw)
            factor_gwvw = 1
        return real(self, module, addrCalc, mask, elementIdx, bufferOOB, loadInputCode, factor_gwvw, preamble)
    monkeypatch.setattr(GWB.GlobalWriteBatchWriter, "_emitElt0EpilogueLoads", narrow)
    with pytest.raises(SSE.OddScaleSchemeError, match="the Bias loads of a mod tile's rows are split over a batch"):
        _emit(gfx950_iim, assembler, _ODD_M5_2W, ProblemType=_vector_problem_type({"UseBias": 1}), **path)
    assert split
    # a "perm" kernel has no mod tile: the same split is not its concern
    _emit(gfx950_iim, assembler, _ODD_M5_1W, ProblemType=_vector_problem_type({"UseBias": 1}), **path)


def _generate_on(writer, gfx950_iim, assembler, mi, **over):
    """processKernelSource of one kernel on a given kernel writer (as _emit does on a fresh one)."""
    import shutil
    import rocisa
    from tensilelite.Toolchain.Validators import validateToolchain
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource
    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    sol = _solve(gfx950_iim, assembler, mi, **over)
    assert sol["Valid"]
    kernel = next(iter(generateKernelObjectsFromSolutions([sol])))
    ri = rocisa.rocIsa.getInstance()
    ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
    ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
    kernel["BaseName"] = "odd_mxfp8_probe"
    res = processKernelSource(writer, ri.getData(), ri.getOutputOptions(), False, kernel)
    return res.err, (res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src)


@pytest.mark.parametrize("failure", ["scheme error", "runtime error"])
@_BOTH_PATHS
def test_writer_is_reusable_after_a_failed_kernel(gp_gfx950, gfx950_iim, assembler, monkeypatch, failure, path):
    """A kernel that fails in the middle of a store arm leaves nothing behind: the same writer generates the next kernels as a fresh one does."""
    import tensilelite.KernelWriterAssembly as KWA
    from tensilelite.Common.Types import DebugConfig
    f32 = _problem_type("s")
    kernels = [(_BOTH_ODD_2W, dict(path, ProblemType=f32)), (_ODD_M5_1W, path), ([16, 16, 128, 1, 1, 4, 4, 2, 2], path),
               (_ODD_M7_2W, _DU256), (_BOTH_ODD_2W, path)]
    fresh = []
    for mi, over in kernels:
        err, src = _generate_on(KWA.KernelWriterAssembly(assembler, DebugConfig()), gfx950_iim, assembler, mi, **over)
        assert err == 0
        fresh.append(src)

    writer = KWA.KernelWriterAssembly(assembler, DebugConfig())
    assert _generate_on(writer, gfx950_iim, assembler, kernels[0][0], **kernels[0][1]) == (0, fresh[0])
    # fail in the middle of the epilogue: the third use of a held distance, an sgpr and a scratch checked out
    real = MTS.modTileDistScaled
    calls = []
    def failing(self, module, kernel, dim, unit, tmpS):
        calls.append(dim)
        if len(calls) == 3:
            if failure == "scheme error":
                raise SSE.OddScaleSchemeError("injected")
            raise RuntimeError("injected")
        return real(self, module, kernel, dim, unit, tmpS)
    with monkeypatch.context() as m:
        m.setattr(MTS, "modTileDistScaled", failing)
        if failure == "scheme error":
            with pytest.raises(SSE.OddScaleSchemeError, match="injected"):
                _generate_on(writer, gfx950_iim, assembler, kernels[0][0], **kernels[0][1])
        else:
            # the kernel writer turns a RuntimeError into an error code and no source
            assert _generate_on(writer, gfx950_iim, assembler, kernels[0][0], **kernels[0][1]) == (-2, "")
    assert len(calls) == 3
    assert writer.states.modTileDist, "the failed kernel left its store arm open"
    # the same writer afterwards: every kernel as from a fresh writer, the failed one included
    for (mi, over), ref in zip(kernels, fresh):
        assert _generate_on(writer, gfx950_iim, assembler, mi, **over) == (0, ref)


# ---------------------------------------------------------------------------
# Register limits only the emission knows: the kernel is dropped with error
# code -2 and a warning, as develop drops a kernel that overflows its
# registers, so that a tuning run or a library build continues.
# ---------------------------------------------------------------------------
# a Stream-K kernel (as the shipped DepthU 256 solutions are) without a prefetched global read
_PGR0_DU256 = dict(depth_u=256, PrefetchGlobalRead=0, PrefetchLocalRead=1, StreamK=3, GlobalSplitU=0)
# (on 2x2 waves, MT480x224, the same tiles do not fit the LDS and the kernel is dropped for that first)
_M15_N7_1W = [16, 16, 128, 1, 1, 15, 7, 1, 2]    # MT240x224: 15 + 7 global-read strips
_M13_N7_1W = [16, 16, 128, 1, 1, 13, 7, 1, 2]    # MT208x224


def _no_partition_fits(m):
    """Every partition of the loop's tiles exceeds the register budget."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    m.setattr(LS.LogicalScheduler, "getNumVgpr", lambda self, *args, **kwargs: 10 ** 6)


def _no_sgpr_for_the_distance(m):
    """Every sgpr up to the cap is in use when a store arm takes the mod tile's distance."""
    import tensilelite.KernelWriterAssembly as KWA
    real = MTS.modTileDistHold
    def tight(self):
        cap = self.states.regCaps["MaxSgpr"]
        fill = []
        while self.sgprPool.size() < cap or self.sgprPool.available() > 0:
            fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
        try:
            real(self)
        finally:
            for f in fill:
                self.sgprPool.checkIn(f)
    m.setattr(MTS, "modTileDistHold", tight)


# (simulation, MatrixInstruction, the kernel's path or None for the one the test runs on, reason)
_DROPS = {
    # a validator-accepted solution that needs more sgprs than there are: no simulation
    "strip offsets": (None, _M15_N7_1W, _PGR0_DU256, "no sgpr left for the global read's strip offset of B's mod tile"),
    "partition": (_no_partition_fits, _ODD_M13, _DU256, "no partition of the 13x4 MFMA tiles per wave serves the odd-tile scale scheme"),
    "distance": (_no_sgpr_for_the_distance, _BOTH_ODD_2W, None, "holding the mod-tile distance for a store arm needs"),
}


@pytest.mark.parametrize("mi", [_M15_N7_1W, _M13_N7_1W])
def test_strip_offsets_without_an_sgpr_drop_a_valid_solution(gp_gfx950, gfx950_iim, assembler, capsys, mi):
    """MIWaveTile 15x7 and 13x7 on 1x2 waves, DepthU 256, PrefetchGlobalRead 0 pass validation; their strips leave no sgpr for the mod tile's."""
    assert _solve(gfx950_iim, assembler, mi, **_PGR0_DU256)["Valid"]
    capsys.readouterr()
    assert _dropped(gfx950_iim, assembler, mi, **_PGR0_DU256) == (-2, "")
    out = capsys.readouterr().out
    assert "Tensile::WARNING: Failed to generate assembly source code" in out
    assert '"modtile": no sgpr left for the global read\'s strip offset of B\'s mod tile (strip 6 of 7' in out


@pytest.mark.parametrize("drop", sorted(_DROPS))
@_BOTH_PATHS
def test_register_limit_of_a_scheme_drops_the_kernel_and_the_writer_goes_on(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys, drop, path):
    """Each emission-only register limit: error code -2 with a warning naming it, and the same writer then generates as a fresh one."""
    import tensilelite.KernelWriterAssembly as KWA
    from tensilelite.Common.Types import DebugConfig
    simulate, mi, over, reason = _DROPS[drop]
    over = path if over is None else over
    following = [(_BOTH_ODD_2W, path), (_ODD_M7_2W, _DU256), ([16, 16, 128, 1, 1, 4, 4, 2, 2], path), (mi, over)]
    fresh = [_generate_on(KWA.KernelWriterAssembly(assembler, DebugConfig()), gfx950_iim, assembler, m_, **o_)
             for m_, o_ in (following if simulate else following[:-1])]
    assert all(err == 0 and src for err, src in fresh)

    writer = KWA.KernelWriterAssembly(assembler, DebugConfig())
    with monkeypatch.context() as m:
        if simulate:
            simulate(m)
        capsys.readouterr()
        assert _generate_on(writer, gfx950_iim, assembler, mi, **over) == (-2, "")
    out = capsys.readouterr().out
    assert "Tensile::WARNING: Failed to generate assembly source code" in out and reason in out
    for (m_, o_), ref in zip(following, fresh):
        assert _generate_on(writer, gfx950_iim, assembler, m_, **o_) == ref


def test_a_schedule_that_cannot_serve_the_scheme_is_not_a_register_limit():
    """The two error types: only the register limits are RuntimeErrors (which the kernel writer turns into an error code)."""
    assert issubclass(SSE.OddScaleResourceError, RuntimeError)
    assert not issubclass(SSE.OddScaleSchemeError, RuntimeError)
    assert not issubclass(SSE.OddScaleResourceError, SSE.OddScaleSchemeError)


# ---------------------------------------------------------------------------
# The emitted order of a loop section is checked when the kernel is generated:
# read, wait, fix-up, use (LogicalScheduler.checkScaleFixOrder).
# ---------------------------------------------------------------------------
def _order_items():
    """Instruction builders for a section with two scale registers (v3, v5), selector v9."""
    from rocisa.code import Label
    from rocisa.container import DSModifiers, SMEMModifiers, VOP3PModifiers, sgpr, vgpr
    from rocisa.enum import InstType
    from rocisa.instruction import DSLoadB32, MXMFMAInstruction, SLoadB32, SWaitCnt, VPermB32
    return {
        "wait1": lambda: SWaitCnt(dscnt=1, vlcnt=-1, vscnt=-1, comment=""),
        "wait2": lambda: SWaitCnt(dscnt=2, vlcnt=-1, vscnt=-1, comment=""),
        "wait15": lambda: SWaitCnt(dscnt=15, vlcnt=-1, vscnt=-1, comment=""),
        "scalar": lambda: SLoadB32(dst=sgpr(40), base=sgpr(42, 2), soffset=0, smem=SMEMModifiers(glc=True), comment=""),
        "read3": lambda: DSLoadB32(dst=vgpr(3), src=vgpr(20), ds=DSModifiers(offset=0), comment=""),
        "read5": lambda: DSLoadB32(dst=vgpr(5), src=vgpr(20), ds=DSModifiers(offset=4), comment=""),
        "data": lambda: DSLoadB32(dst=vgpr(30), src=vgpr(21), ds=DSModifiers(offset=0), comment=""),
        "wait": lambda: SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment=""),
        "wait_gr": lambda: SWaitCnt(vlcnt=0, comment=""),
        "fix3": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(3), src2=vgpr(9), comment=""),
        "fix5": lambda: VPermB32(dst=vgpr(5), src0=vgpr(5), src1=vgpr(5), src2=vgpr(9), comment=""),
        "other_perm": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(3), src2=vgpr(10), comment=""),
        # v_perm_b32 of other code: a literal selector, and an sgpr selector with the index of the selector vgpr
        "literal_perm": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(5), src2="0x00000000", comment=""),
        "sgpr_perm": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(5), src2=sgpr(9), comment=""),
        "plainfix3": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(3), src2=vgpr(10), comment=""),
        "plainfix5": lambda: VPermB32(dst=vgpr(5), src0=vgpr(5), src1=vgpr(5), src2=vgpr(10), comment=""),
        "bad_fix": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(5), src2=vgpr(9), comment=""),
        "mfma3": lambda: MXMFMAInstruction(instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
                                           acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(3), mxsb=vgpr(7),
                                           vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment=""),
        "mfma5": lambda: MXMFMAInstruction(instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
                                           acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(5), mxsb=vgpr(7),
                                           vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment=""),
        "label": lambda: Label("join", ""),
    }


def _order_check(names):
    from rocisa.code import Module
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    items = _order_items()
    module = Module("section")
    for name in names.split():
        module.add(items[name]())
    LS.checkScaleFixOrder(module, {9}, "some_kernel: MAINLOOP_C0")


@pytest.mark.parametrize("order", [
    "read3 read5 wait fix3 fix5 mfma3 mfma5",              # an event read in its consumer's slot
    "read3 read5 data wait fix3 mfma3 fix5 mfma5",         # each fix-up at its register's first consumer
    "wait fix3 fix5 mfma3 mfma5 read3 read5",              # a prefetched event: read at the end of the previous body
    "wait fix3 mfma3 read3 fix5 mfma5 read5",              # a register is read again behind its last consumer
    "read3 read5 wait fix3 fix5 mfma3 label mfma5",
    "read3 read5 wait other_perm mfma3 mfma5",             # a v_perm_b32 with another selector is not a fix-up
    "read3 read5 wait literal_perm mfma3 mfma5",           # ... nor one without a selector register
    "read3 read5 sgpr_perm wait fix3 fix5 mfma3 mfma5",    # ... nor one whose selector is an sgpr of the same index
    "read3 read5 wait mfma3 mfma5",                        # no fix-up in this section (a copy that reuses the fixed dwords)
])
def test_scale_fix_order_check_accepts(order):
    _order_check(order)


@pytest.mark.parametrize("order,message", [
    ("read3 read5 fix3 wait fix5 mfma3 mfma5", "a scale fix-up comes before the read of v3 has been waited for"),
    ("read3 wait read5 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v5 has been waited for"),
    ("read3 read5 wait_gr fix3 fix5 mfma3", "a scale fix-up comes before the read of v3 has been waited for"),
    ("wait fix3 fix5 read5 mfma5 wait mfma3", "an MFMA comes before the read of its scale register v5 has been waited for"),
    ("read3 read5 wait mfma3 fix3 fix5 mfma5", "an MFMA comes before the fix-up of its scale register v3"),
    ("read3 read5 wait fix5 fix3 mfma3 mfma5", "a scale fix-up takes its upper bytes from v5, which is already fixed"),
    ("read3 read5 wait fix3 fix5 mfma3 fix5 mfma5", "a scale register is fixed twice without a read in between"),
    ("read3 read5 wait bad_fix mfma3", "a scale fix-up does not keep its own register's lower bytes"),
])
def test_scale_fix_order_check_refuses_a_broken_order(order, message):
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: MAINLOOP_C0: " + message + ": v_"):
        _order_check(order)


# A wait for N covers a read once at least N lgkm ops followed it: LDS ops
# return in order, so the N that can still be in flight are the N issued last
# (the half-disjoint schedule relaxes a cell's leading drain to such a count,
# InstructionScheduler._relaxCrossedFences).
@pytest.mark.parametrize("order", [
    "read3 read5 data wait1 fix3 fix5 mfma3 mfma5",        # only the data read can still be in flight
    "read3 read5 data data wait2 fix3 fix5 mfma3 mfma5",
    "read3 read5 data wait2 data wait1 fix3 fix5 mfma3 mfma5",   # two relaxed waits in a row
    "label read3 read5 data wait1 fix3 fix5 mfma3 mfma5",  # nothing known ahead of the label
    "read3 read5 scalar wait fix3 fix5 mfma3 mfma5",       # a full drain covers reads whatever else is in flight
])
def test_scale_fix_order_check_accepts_a_relaxed_wait(order):
    _order_check(order)


@pytest.mark.parametrize("order,message", [
    # the wait leaves the last read in flight
    ("read3 read5 wait1 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v5 has been waited for"),
    ("read3 read5 data wait2 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v5 has been waited for"),
    ("read3 read5 wait1 fix3 mfma3 wait fix5 mfma5", "a scale fix-up comes before the read of v5 has been waited for"),
    # a scalar load may return out of order: a relaxed wait behind one covers nothing
    ("read3 read5 scalar data data data wait1 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v3 has been waited for"),
    ("scalar read3 read5 data wait1 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v3 has been waited for"),
    # lgkmcnt(15) is the saturated counter: not a wait
    ("read3 read5 data wait15 fix3 fix5 mfma3 mfma5", "a scale fix-up comes before the read of v3 has been waited for"),
])
def test_scale_fix_order_check_refuses_what_a_relaxed_wait_leaves_in_flight(order, message):
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: MAINLOOP_C0: " + message + ": v_"):
        _order_check(order)


@pytest.mark.parametrize("mi,over", [(_BOTH_ODD_1W, _DU128), (_BOTH_ODD_2W, _DU128), (_ODD_M7_2W, _DU256), (_ODD_M13, _DU256)])
def test_scale_fix_order_is_checked_for_every_loop_section(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over):
    """Every loop section of a kernel with an odd scale dimension goes through the check; a section without its lgkmcnt(0) wait fails the kernel."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    import tensilelite.Components.Subtile.InstructionEmitter as IE
    seen = []
    real = LS.checkScaleFixOrder
    def check(module, selectorVgprs, where):
        seen.append(where.rsplit(": ", 1)[-1])
        return real(module, selectorVgprs, where)
    monkeypatch.setattr(LS, "checkScaleFixOrder", check)
    src = _emit(gfx950_iim, assembler, mi, **over)
    assert {name for name in _regions(src)} <= set(seen), "every emitted loop body was checked"
    assert any(name.startswith("MAINLOOP") for name in seen)
    # the same kernel with every wait for the local reads left out
    monkeypatch.setattr(IE.InstructionEmitter, "emit_wait_lr", lambda self: [])
    with pytest.raises(SSE.OddScaleSchemeError, match=r"Cijk_\S+: \w+: (a scale fix-up|an MFMA) comes before the read of (its scale register )?v\d+ has been waited for"):
        _emit(gfx950_iim, assembler, mi, **over)


@_BOTH_PATHS
def test_scale_fix_order_is_not_checked_for_even_kernels(gp_gfx950, gfx950_iim, assembler, monkeypatch, path):
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    def check(module, selectorVgprs, where):
        raise AssertionError("checked " + where)
    monkeypatch.setattr(LS, "checkScaleFixOrder", check)
    _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], **path)


# ---------------------------------------------------------------------------
# gfx950: a scale fix-up is a VALU write; the MFMA that reads the register
# needs two instructions after it (WaitAluInsertion.insertScaleFixMfmaWait).
# ---------------------------------------------------------------------------
def _fix_wait(names):
    """Mnemonics (s_nop with its operand) of a section after the pass, and whether the module was rebuilt."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.WaitAluInsertion import insertScaleFixMfmaWait
    items = _order_items()
    module = Module("section")
    for name in names.split():
        module.add(items[name]())
    out = insertScaleFixMfmaWait(module, {9})
    text = []
    for inst in out.flatitems():
        words = str(inst).split("//")[0].split()
        if words:
            text.append(" ".join(words[:2]) if words[0] == "s_nop" else words[0].rstrip(":"))
    return text, out is not module


@pytest.mark.parametrize("order,nops", [
    ("read3 read5 wait fix5 mfma5", ["s_nop 1"]),                          # nothing in between: two slots
    ("read3 read5 wait fix3 data mfma3", ["s_nop 0"]),                     # one instruction in between: one slot
    ("read3 read5 wait fix3 data data mfma3", []),                         # far enough
    ("read3 read5 wait fix3 label mfma3", ["s_nop 1"]),                    # a label is not an instruction
    # fix5 is the one instruction between fix3 and mfma3: one slot is missing.
    # That nop and mfma3 are then the two instructions between fix5 and mfma5.
    ("read3 read5 wait fix3 fix5 mfma3 mfma5", ["s_nop 0"]),
    ("read3 read5 wait fix3 fix5 mfma5 mfma3", ["s_nop 1"]),               # the later fix-up is consumed first
    ("read3 read5 wait fix3 mfma5 mfma3", ["s_nop 0"]),                    # an MFMA of another register counts as an instruction
    ("read3 read5 wait other_perm mfma3", []),                             # a v_perm_b32 with another selector is not tracked
    ("read3 read5 wait literal_perm mfma3", []),                           # ... nor one without a selector register
    ("read3 read5 wait sgpr_perm mfma3", []),                              # ... nor one whose selector is an sgpr
    ("read3 read5 wait fix5 literal_perm sgpr_perm mfma5", []),            # they count as instructions
    ("read3 read5 wait mfma3 mfma5", []),                                  # a section without a fix-up is returned as it is
])
def test_scale_fix_keeps_two_instructions_ahead_of_its_mfma(order, nops):
    text, rebuilt = _fix_wait(order)
    assert [t for t in text if t.startswith("s_nop")] == nops
    assert rebuilt == bool(nops)
    assert [t for t in text if not t.startswith("s_nop")] == _fix_wait(order.replace("fix", "plainfix"))[0], "nothing else moved"
    for i, t in enumerate(text):
        if t.startswith("s_nop"):
            assert text[i + 1].startswith(("v_mfma", "v_wmma")), "the nop sits directly in front of the MFMA"


def _hazard_distances(src):
    """(slots between, line) of every v_perm_b32 fix-up that an MFMA reads as a scale operand within two instructions."""
    insts = []
    for line in src.splitlines():
        code = line.split("//")[0].strip()
        if not code or code.startswith((".", "/*")) or code.endswith(":"):
            continue
        insts.append(code)
    bad = []
    for i, code in enumerate(insts):
        if not code.startswith("v_mfma_scale"):
            continue
        scales = set(re.findall(r"\bv(\d+)\b", code.split("op_sel")[0].split("],")[-1]))
        slots, j = 0, i - 1
        while j >= 0 and slots < 2:
            prev = insts[j]
            m = re.match(r"v_perm_b32 v(\d+),", prev)
            if m and m.group(1) in scales:
                bad.append((slots, prev))
            m = re.match(r"s_nop (\d+)", prev)
            slots += int(m.group(1)) + 1 if m else 1
            j -= 1
    return bad


@pytest.mark.parametrize("mi,over", [
    ([16, 16, 128, 1, 1, 1, 1, 1, 1], dict(depth_u=512, PrefetchGlobalRead=2)),
    ([16, 16, 128, 1, 1, 3, 1, 1, 1], dict(depth_u=512, PrefetchGlobalRead=2)),
    (_BOTH_ODD_1W, _DU128),
    (_BOTH_ODD_1W, _DU256),
    (_BOTH_ODD_2W, _DU128),
    (_BOTH_ODD_2W, _DU256),
    (_ODD_M7_2W, _DU256),
])
def test_no_scale_fix_directly_ahead_of_its_mfma_in_a_kernel(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, over):
    """The emitted kernel has no fix-up within two instructions of an MFMA that reads it; without the pass it has."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    import tensilelite.Components.Subtile.WaitAluInsertion as WAI
    src = _emit(gfx950_iim, assembler, mi, **over)
    assert _hazard_distances(src) == []
    monkeypatch.setattr(WAI, "insertScaleFixMfmaWait", lambda module, selectorVgprs: module)
    plain = _emit(gfx950_iim, assembler, mi, **over)
    marker = WAI.SCALE_FIX_MFMA_WAIT_COMMENT
    kept = [l for l in src.splitlines() if marker not in l]
    assert kept == plain.splitlines(), "the pass only adds s_nop lines"
    assert (len(kept) != len(src.splitlines())) == bool(_hazard_distances(plain))


@_BOTH_PATHS
def test_scale_fix_wait_is_not_run_for_even_kernels(gp_gfx950, gfx950_iim, assembler, monkeypatch, path):
    import tensilelite.Components.Subtile.WaitAluInsertion as WAI
    def run(module, selectorVgprs):
        raise AssertionError("ran on an even kernel")
    monkeypatch.setattr(WAI, "insertScaleFixMfmaWait", run)
    _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], **path)


# ---------------------------------------------------------------------------
# One scale load per wave and epoch: the validator sizes it with the scale
# period the kernel really has (DepthU, or 256 K only on the dual-period path).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi,depth_u,valid", [
    ([16, 16, 128, 1, 1, 3, 1, 1, 1], 1024, False),   # 2 groups x 1024 bytes > 1024 loaded
    ([16, 16, 128, 1, 1, 1, 3, 1, 1], 1024, False),
    ([16, 16, 128, 1, 1, 5, 1, 1, 1], 512, False),    # 3 groups x 512 bytes
    ([16, 16, 128, 1, 1, 1, 5, 1, 1], 512, False),
    ([16, 16, 128, 1, 1, 6, 1, 1, 1], 512, False),    # the same with 6 tiles in the dimension
    # Even tiles, which validated before this check looked at DepthU: 3 groups x 512 bytes
    # of scales against the 1024 one load brings in.
    ([16, 16, 128, 1, 1, 6, 2, 1, 1], 512, False),
    ([16, 16, 128, 1, 1, 2, 6, 1, 1], 512, False),
    ([16, 16, 128, 1, 1, 3, 1, 1, 1], 512, True),     # 2 x 512 = 1024: fits
    ([16, 16, 128, 1, 1, 5, 1, 1, 1], 256, True),
    ([16, 16, 128, 1, 1, 2, 2, 1, 1], 1024, True),    # one group
    ([16, 16, 128, 1, 1, 5, 5, 1, 1], 128, True),     # dual-period: 3 groups x 256 bytes
    ([16, 16, 128, 1, 1, 7, 7, 1, 1], 128, True),     # 4 x 256 = 1024
    ([16, 16, 128, 1, 1, 9, 1, 1, 1], 128, False),    # 5 x 256
])
def test_scale_load_capacity_uses_the_real_scale_period(gp_gfx950, gfx950_iim, assembler, capsys, mi, depth_u, valid):
    params = _make_params(gfx950_iim, mi, depth_u, PrefetchGlobalRead=2)
    from tensilelite.SolutionStructs.Solution import Solution
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    out = capsys.readouterr().out
    assert bool(sol["Valid"]) == valid, out[-400:]
    if not valid:
        assert re.search(r"Unable to load MXS[AB] scales using one load per wave", out)


@pytest.mark.parametrize("depth_u,finer", [(64, True), (128, True), (256, False), (512, False), (96, False), (0, False), (-1, False)])
def test_depth_u_finer_than_the_scale_swizzle_tile(depth_u, finer):
    """The DepthU condition of the dual-period path, shared by the scale-load check and depthUIteration."""
    from tensilelite.SolutionStructs.Solution import mxDepthUFinerThanScaleSwizzleTile
    assert mxDepthUFinerThanScaleSwizzleTile(depth_u) == finer


# ---------------------------------------------------------------------------
# Tile start of the global reads (computeLoadSrd)
# ---------------------------------------------------------------------------
# The low-only products (a left shift for a power-of-two multiplier), the single shift of a one-group
# macrotile that starts mid-group, and a whole-group tile start of 1 that feeds the stride multiply directly.
_TILE_START_RE = re.compile(
    r"^(?:s_mul_i32 (?P<mulDst>s\d+), s\[sgprWorkGroup(?P<mulWg>[01])\], (?P<mul>\d+)[^\n]*\n"
    r"|s_lshl_b32 (?P<shlDst>s\d+), s\[sgprWorkGroup(?P<shlWg>[01])\], 0x(?P<shl>[0-9a-f]+)[^\n]*\n)"
    r"(?:s_lshr_b32 (?:(?P=mulDst)|(?P=shlDst)), (?:(?P=mulDst)|(?P=shlDst)), (?P<shift>\d+)\b)?"
    r"|^s_lshr_b32 s\d+, s\[sgprWorkGroup(?P<foldWg>[01])\], (?P<foldShift>\d+)\b"
    r"|^s_mul_hi_u32 s\d+, s\[sgprWorkGroup(?P<groupWg>[01])\], s\[sgprStrideMXS", re.M)


def _tile_starts(src):
    """(workgroup index, multiplier, shift or None) of every workgroup tile start, in emission order."""
    starts = []
    # Only the SRD set-up of each tensor: a shift of the workgroup id is common elsewhere.
    sections = [m.group(0) for m in re.finditer(r"/\* global read addresses: addresses \w+ \*/.*?Srd127_96", src, re.S)]
    for m in (m for section in sections for m in _TILE_START_RE.finditer(section)):
        shift = int(m.group("shift")) if m.group("shift") else None
        if m.group("mul"):
            starts.append((int(m.group("mulWg")), int(m.group("mul")), shift))
        elif m.group("shl"):
            starts.append((int(m.group("shlWg")), 1 << int(m.group("shl"), 16), shift))
        elif m.group("foldWg"):
            # floor(WG * MT / 32) of a macrotile below one group, as a single shift.
            starts.append((int(m.group("foldWg")), 32 >> int(m.group("foldShift")), 5))
        else:
            starts.append((int(m.group("groupWg")), 1, None))
    return starts


@pytest.mark.parametrize("mi,macroTile", [
    ([16, 16, 128, 1, 1, 2, 4, 1, 4], (32, 256)),
    ([16, 16, 128, 1, 1, 4, 4, 2, 2], (128, 128)),
])
@_BOTH_PATHS
def test_tile_start_of_whole_swizzle_groups_is_one_multiply(gp_gfx950, gfx950_iim, assembler, mi, macroTile, path):
    """A macrotile of whole 32-row scale groups: WorkGroup * (MT/32), with no shift behind it (the form of every shipped kernel)."""
    starts = _tile_starts(_emit(gfx950_iim, assembler, mi, **path))
    assert all(shift is None for _, _, shift in starts), starts
    for wg, mt in enumerate(macroTile):
        assert (wg, mt, None) in starts          # data tensor, in elements
        assert (wg, mt // 32, None) in starts    # scale tensor, in swizzle groups
        assert {m for w, m, _ in starts if w == wg} == {mt, mt // 32}


@pytest.mark.parametrize("mi,macroTile", [
    (_ODD_M5_1W, (80, 128)),     # odd in M only: the scale of B keeps the one-multiply form
    (_SKINNY_M, (16, 256)),      # a macrotile smaller than a group
    (_BOTH_ODD_2W, (160, 160)),  # 10 tiles a macrotile: whole groups again, although MIWaveTile is odd
    (_BOTH_ODD_1W, (80, 80)),
])
@_BOTH_PATHS
def test_tile_start_of_a_part_group_macrotile_is_multiply_then_shift(gp_gfx950, gfx950_iim, assembler, mi, macroTile, path):
    """A macrotile that is not whole groups (an odd number of 16-row tiles): floor(WorkGroup * MT / 32), multiply then shift."""
    starts = _tile_starts(_emit(gfx950_iim, assembler, mi, **path))
    for wg, mt in enumerate(macroTile):
        assert (wg, mt, None) in starts          # data tensor, in elements
        scale = (wg, mt, 5) if mt % 32 else (wg, mt // 32, None)
        assert scale in starts
        other = (wg, mt // 32, None) if mt % 32 else (wg, mt, 5)
        assert other not in starts
        assert {(m, s) for w, m, s in starts if w == wg} == {(mt, None), scale[1:]}


# ---------------------------------------------------------------------------
# LocalSplitU with an odd dimension
# ---------------------------------------------------------------------------
#
# LocalSplitU stacks its group index above the wave index: wave id = w + W * g
# for wave w (of the W of the M x N grid) of group g.  The groups do not share
# a tile, each covers the whole tile over its own K slice, so whatever a
# "modtile" kernel derives from a wave's index (the strip its mod tile is read
# from, where the mod tile is stored, the wave's valid columns) is derived from
# w, not from the wave id.
_LSU2 = dict(depth_u=512, PrefetchGlobalRead=2, WorkGroup=[16, 16, 2])
_LSU_MODTILE_N = [
    [16, 16, 128, 1, 1, 2, 3, 1, 2],   # MT32x96, waves 1x2
    [16, 16, 128, 1, 1, 1, 3, 1, 2],   # MT16x96, waves 1x2
    [16, 16, 128, 1, 1, 1, 3, 2, 2],   # MT32x96, waves 2x2
]
_LSU_SOURCES = {}
# scalar instructions that leave SCC alone (the ones a guard may have between a subtraction and the select on its borrow)
_KEEPS_SCC = re.compile(r"^(?:s_mul_i32|s_mul_hi_u32|s_mov_b32|s_cselect_b32|s_nop|v_\w+) ")


def _lsu_modtile(gfx950_iim, assembler, mi, **over):
    """Source of a LocalSplitU 2 kernel with "modtile" on N (emitted once per shape)."""
    key = (tuple(mi), repr(sorted(over.items())))
    if key not in _LSU_SOURCES:
        _LSU_SOURCES[key] = _emit(gfx950_iim, assembler, mi, **dict(_LSU2, **over))
    src = _LSU_SOURCES[key]
    if not any(src is s for s, _ in _KERNELS):
        _KERNELS.insert(0, (src, list(mi)))    # (_scale_path looks a source up among the kernels emitted last)
    assert _uses_mod_tile(src, "MXSB")
    return src


def _instructions(text):
    """The instruction lines of `text`: no comments, labels, directives or empty lines."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = (l.split("//")[0].strip() for l in text.splitlines())
    return [l for l in lines if l and not l.endswith(":") and not l.startswith(".")]


@pytest.mark.parametrize("mi", _LSU_MODTILE_N)
def test_lsu_modtile_global_read_takes_the_partition_within_the_group(gp_gfx950, gfx950_iim, assembler, mi):
    """The strip offset of B's mod tile, W*(n-1) - p*(n-2) tiles: p is the wave's LDS partition within its LocalSplitU group."""
    src = _lsu_modtile(gfx950_iim, assembler, mi)
    wavesPerGroup = mi[7] * mi[8]
    base, perWave = SSE.modTileDistance(2, 3)
    strips = re.findall(r"^v_readfirstlane_b32 (s\d+), v\[vgprSerial\][^\n]*\ns_lshr_b32 \1, \1, (\d+)\b[^\n]*\n(?:s_and_b32 \1, \1, (\d+)\b[^\n]*\n)?"
                        r"s_mul_i32 \1, \1, 0x%x\b[^\n]*\ns_sub_u32 \1, 0x%x, \1\b[^\n]*\ns_mul_i32 s\d+, \1, s\[sgprStrideB1J\]"
                        % (perWave * 16, (base + 2) * 16), src, re.M)
    assert len(strips) == 1, "one mod-tile strip offset, B's"
    _, shift, mask = strips[0]
    assert mask, "the wave index of the strip offset keeps the LocalSplitU group bits"
    wavesPerPartition = 1 << (int(shift) - 6)
    assert (int(mask) + 1) * wavesPerPartition == wavesPerGroup
    # the same partition for the same wave of every group, as the per-lane base has it (waveIdInLsuGroup)
    for group in range(2):
        for wave in range(wavesPerGroup):
            waveId = wave + wavesPerGroup * group
            assert (waveId >> (int(shift) - 6)) & int(mask) == wave // wavesPerPartition
    assert re.search(r"^v_and_b32 v\d+, 0x%x, v\d+\s+// LSU: B row partition wave id within its group" % (wavesPerGroup - 1), src, re.M)


def test_lsu_modtile_on_m_global_read_takes_the_partition_within_the_group(gp_gfx950, gfx950_iim, assembler):
    """The same along M (3 tiles on 2 waves in M): the partition of A's mod-tile strip offset is taken within the LocalSplitU group."""
    mi = [16, 16, 128, 1, 1, 3, 2, 2, 1]
    src = _emit(gfx950_iim, assembler, mi, **_LSU2)
    assert _uses_mod_tile(src, "MXSA") and not _uses_mod_tile(src, "MXSB")
    base, perWave = SSE.modTileDistance(2, 3)
    strips = re.findall(r"^v_readfirstlane_b32 (s\d+), v\[vgprSerial\][^\n]*\ns_lshr_b32 \1, \1, (\d+)\b[^\n]*\n(?:s_and_b32 \1, \1, (\d+)\b[^\n]*\n)?"
                        r"s_mul_i32 \1, \1, 0x%x\b[^\n]*\ns_sub_u32 \1, 0x%x, \1\b[^\n]*\ns_mul_i32 s\d+, \1, s\[sgprStrideA0I\]"
                        % (perWave * 16, (base + 2) * 16), src, re.M)
    assert len(strips) == 1, "one mod-tile strip offset, A's"
    _, shift, mask = strips[0]
    wavesPerGroup = mi[7] * mi[8]
    wavesPerPartition = 1 << (int(shift) - 6)
    assert mask and (int(mask) + 1) * wavesPerPartition == wavesPerGroup
    assert re.search(r"^v_and_b32 v\d+, 0x%x, v\d+\s+// LSU: A row partition wave id within its group" % (wavesPerGroup - 1), src, re.M)


@pytest.mark.parametrize("mi", _LSU_MODTILE_N)
def test_lsu_modtile_store_distance_takes_the_n_index_within_the_group(gp_gfx950, gfx950_iim, assembler, mi):
    """The distance onto a wave's mod tile along N, (W-1)*(n-1) - w*(n-2) tiles: w is the wave's N index, without the group bits."""
    base, perWave = SSE.modTileDistance(2, 3)
    pat = re.compile(r"^v_readfirstlane_b32 (s\d+), v\[vgprSerial\][^\n]*\ns_lshr_b32 \1, \1, (\d+)\b[^\n]*\n(?:s_and_b32 \1, \1, (\d+)\b[^\n]*\n)?"
                     r"s_mul_i32 \1, \1, %d\b[^\n]*\ns_sub_u32 \1, %d, \1\b" % (perWave * 16, base * 16), re.M)
    for over in ({}, {"ProblemType": _problem_type("s")}, {"StreamK": 3}):
        src = _lsu_modtile(gfx950_iim, assembler, mi, **over)
        entries = [m.groups() for arm in _store_arms(src) for m in pat.finditer(arm)]
        assert len(entries) >= 2, "edge and non-edge arms"
        assert len(entries) == len(pat.findall(src[src.index("Start of post-loop code"):]))
        for _, shift, mask in entries:
            assert int(shift) == 6 + mi[7].bit_length() - 1, "the N index is the wave id over the M waves"
            assert mask is not None and int(mask) == mi[8] - 1, "the N index of the distance keeps the LocalSplitU group bits"
        # without LocalSplitU there are no group bits, and no mask
        plain = _emit(gfx950_iim, assembler, mi, **dict(_LSU2, **dict(over, WorkGroup=[16, 16, 1])))
        assert [m.group(3) for m in pat.finditer(plain)].count(None) == len(pat.findall(plain)) >= 2


@pytest.mark.parametrize("mi", _LSU_MODTILE_N)
def test_lsu_modtile_guard_selects_on_the_borrow_of_its_subtraction(gp_gfx950, gfx950_iim, assembler, mi):
    """emitModTileGuard's SCC contract: nothing that writes SCC between "valid = size - workgroup * macrotile" and the select on its borrow."""
    guards = 0
    for over in ({}, {"ProblemType": _problem_type("s")}):
        src = _lsu_modtile(gfx950_iim, assembler, mi, **over)
        for arm in _store_arms(src):
            lines = _instructions(arm)
            for guard, size in (("M", "SizeI"), ("N", "SizeJ")):
                reg = "s[sgprSubtile%sGuard]" % guard
                subs = [i for i, l in enumerate(lines) if l.startswith("s_sub_u32 %s, s[sgpr%s], " % (reg, size))]
                assert len(subs) <= 1
                if not subs:
                    continue
                select = next(i for i in range(subs[0] + 1, len(lines)) if lines[i].startswith("s_cselect_b32 %s, 0, %s" % (reg, reg)))
                between = lines[subs[0] + 1:select]
                assert all(_KEEPS_SCC.match(l) for l in between), "%s guard: %s between the subtraction and its select" % (guard, between)
                if guard == "N":
                    guards += 1
                    assert _guard_counts_slots(arm, "MXSB", 3)
                    # the LocalSplitU group split of the N index is there, ahead of the subtraction
                    head = "\n".join(lines[:subs[0]])
                    assert re.search(r"^s_lshr_b32 s\d+, (s\d+), %d\ns_and_b32 \1, \1, %d$" % (mi[8].bit_length() - 1, mi[8] - 1), head, re.M)
    assert guards >= 2


def test_lsu_contiguous_guard_keeps_its_order(gp_gfx950, gfx950_iim, assembler):
    """Without "modtile" on N the group split stays behind the subtraction, where the contiguous guard has it (its own subtraction sets SCC)."""
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 2, 1, 2], **_LSU2)
    arms = [_instructions(arm) for arm in _store_arms(src)]
    guarded = [lines for lines in arms if any(l.startswith("s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], ") for l in lines)]
    assert guarded
    for lines in guarded:
        i = next(i for i, l in enumerate(lines) if l.startswith("s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], "))
        assert lines[i + 1].startswith("s_lshr_b32 ") and lines[i + 2].startswith("s_and_b32 ")
        tail = lines[i + 3:]
        j = next(k for k, l in enumerate(tail) if l.startswith("s_cselect_b32 s[sgprSubtileNGuard], 0, "))
        assert tail[j - 1].startswith("s_sub_u32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], ")


@pytest.mark.parametrize("mi,over,valid,schemes", [
    # "modtile" on N: 3 tiles on 2 waves at DepthU 512 is what fits in LDS
    ([16, 16, 128, 1, 1, 2, 3, 1, 2], dict(_LSU2), True, (None, "modtile")),
    ([16, 16, 128, 1, 1, 1, 3, 1, 2], dict(_LSU2), True, ("perm", "modtile")),
    ([16, 16, 128, 1, 1, 1, 3, 2, 2], dict(_LSU2), True, ("perm", "modtile")),
    ([16, 16, 128, 1, 1, 2, 3, 1, 2], dict(_LSU2, PrefetchGlobalRead=1), True, (None, "modtile")),
    ([16, 16, 128, 1, 1, 1, 3, 2, 2], dict(_LSU2, PrefetchGlobalRead=1, PrefetchLocalRead=1), True, ("perm", "modtile")),
    ([16, 16, 128, 1, 1, 2, 3, 1, 2], dict(_LSU2, StreamK=3), True, (None, "modtile")),
    ([16, 16, 128, 1, 1, 2, 5, 1, 2], dict(_LSU2), False, None),                      # LDS
    ([16, 16, 128, 1, 1, 2, 3, 1, 2], dict(depth_u=1024, PrefetchGlobalRead=2, WorkGroup=[16, 16, 4]), False, None),   # LDS
    ([16, 16, 128, 1, 1, 4, 5, 2, 2], dict(depth_u=128, PrefetchGlobalRead=2, WorkGroup=[16, 16, 2]), False, None),    # dual-period
    # "perm" on N
    ([16, 16, 128, 1, 1, 2, 3, 1, 1], dict(_LSU2), True, (None, "perm")),
    ([16, 16, 128, 1, 1, 1, 5, 2, 1], dict(_LSU2), True, ("perm", "perm")),
    ([16, 16, 128, 1, 1, 2, 7, 1, 1], dict(_LSU2), True, (None, "perm")),
    ([16, 16, 128, 1, 1, 4, 5, 1, 1], dict(_LSU2, PrefetchGlobalRead=1), True, (None, "perm")),
    ([16, 16, 128, 1, 1, 1, 3, 1, 1], dict(depth_u=1024, WorkGroup=[16, 16, 4], PrefetchGlobalRead=1), True, ("perm", "perm")),
    # an odd count of 3 or more on M: a macrotile that does not divide the thread count (that rule is for
    # the LocalSplitU store of kernels without a matrix instruction)
    ([16, 16, 128, 1, 1, 3, 2, 2, 1], dict(_LSU2), True, ("modtile", None)),
    ([16, 16, 128, 1, 1, 3, 1, 2, 2], dict(_LSU2), True, ("modtile", "perm")),
    ([16, 16, 128, 1, 1, 3, 2, 1, 1], dict(_LSU2), True, ("perm", None)),
    ([16, 16, 128, 1, 1, 5, 2, 1, 2], dict(_LSU2), True, ("perm", None)),
    ([16, 16, 128, 1, 1, 3, 3, 1, 2], dict(_LSU2, PrefetchGlobalRead=1), True, ("perm", "modtile")),
    ([16, 16, 128, 1, 1, 3, 1, 1, 1], dict(depth_u=1024, PrefetchGlobalRead=2, WorkGroup=[16, 16, 4]), True, ("perm", "perm")),
    ([16, 16, 128, 1, 1, 5, 2, 2, 1], dict(_LSU2), False, None),                      # LDS
])
def test_lsu_with_an_odd_dimension_validates(gp_gfx950, gfx950_iim, assembler, mi, over, valid, schemes):
    """Which LocalSplitU solutions with an odd dimension validate: "modtile" (3 tiles on 2 waves, on N or on M) or "perm"."""
    depth_u = over.pop("depth_u")
    sol = _solve(gfx950_iim, assembler, mi, depth_u=depth_u, **over)
    assert bool(sol["Valid"]) == valid
    if valid:
        assert SSE.oddScaleSchemes(sol) == schemes
        assert sol["LocalSplitU"] == over["WorkGroup"][2] and not sol["_DualPeriodMXFP8"]


def test_modtile_rule_refuses_a_split_lsu_store_on_n():
    """LocalSplitU groups that store slices of a wave's columns (an odd group count dividing the tiles) are refused "modtile" on N."""
    def kernel(waveTile, waveGroup, lsu):
        k = _mx_kernel(waveTile, waveGroup, dual=False)
        k.update(LocalSplitU=lsu, MatrixInstN=16, MatrixInstBN=1)
        return k
    refusal = SSE.oddScaleSchemeRefusal(kernel((2, 3), (1, 2), 3), 1)
    assert refusal == ("dimension 1 has 3 tiles on 2 waves, but LocalSplitU=3 splits the store into slices of 16 columns per group, "
                       "which the ownership's column guard and store do not offset by")
    with pytest.raises(SSE.OddScaleSchemeError, match="slices of 16 columns per group"):
        SSE.oddScaleSchemes(kernel((2, 3), (1, 2), 3))
    # groups that all store the whole tile, "modtile" on M, and "perm" on N have no such slice to place
    for k, dim in ((kernel((2, 3), (1, 2), 2), 1), (kernel((2, 3), (1, 2), 4), 1), (kernel((2, 9), (1, 2), 2), 1),
                   (kernel((3, 3), (2, 1), 3), 0), (kernel((2, 3), (1, 1), 3), 1)):
        assert SSE.oddScaleSchemeRefusal(k, dim) is None
