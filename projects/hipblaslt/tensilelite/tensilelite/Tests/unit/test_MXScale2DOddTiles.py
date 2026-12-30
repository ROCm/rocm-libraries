# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of the gfx950 subtile 2D A scale (MXBlockA [32, 32]) with small and odd tiles and LocalSplitU.

One e8m0 covers 32 rows x 32 K, so every row of a 32-row group shares a lane's scale. An odd MIWaveTile
or a LocalSplitU group starts a wave or workgroup in the second half of a group; the odd-tile schemes of
the 32x1 scale are reused with 2D values:

  perm     the pair register of tiles 2j, 2j + 1 is [S_g(ph0), S_g(ph1), S_g'(ph0), S_g'(ph1)] with
           g' = g + p, so a tile reads byte 2 * (t % 2) + phase % 2;
  modtile  whole groups plus a mod tile, every tile reads byte phase % 2.

The kernels are emitted and compared with their 32x1 twins: the A scale is only read by ds_read_u16 at
even offsets, the fix-up selectors are the 2D ones, the MFMA byte selects follow the scheme, and the SRD
limit ends at the tile's last existing scale row.
"""

import re

import pytest
import yaml

from config_harness import emit_kernels_from_config

from tensilelite.Components.Subtile import SubtileScaleEmit as SSE

pytestmark = pytest.mark.unit

_COMMON = {
    "KernelLanguage": ["Assembly"], "PrefetchLocalRead": [1], "ScheduleIterAlg": [3],
    "ExpandPointerSwap": [True], "TransposeLDS": [1], "StaggerU": [0], "SourceSwap": [True],
    "WorkAssignment": ["StaticGrid"], "GlobalSplitU": [1], "UseSubtileImpl": [True],
}


def _config(mxBlockA, matrixInstruction, depthU, pgr, workGroup, plr=1):
    problemType = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "MXBlockA": mxBlockA, "MXBlockB": 32,
        "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True,
    }
    forks = [{"MatrixInstruction": [matrixInstruction]}, {"DepthU": [depthU]}, {"PrefetchGlobalRead": [pgr]}]
    if workGroup:
        forks.append({"WorkGroup": [workGroup]})
    forks += [{k: v} for k, v in {**_COMMON, "PrefetchLocalRead": [plr]}.items()]
    return {
        "GlobalParameters": {"MinimumRequiredVersion": "5.0.0", "MXScaleFormat": 1},
        "BenchmarkProblems": [[problemType, {
            "InitialSolutionParameters": None, "BenchmarkCommonParameters": [], "ForkParameters": forks,
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [256, 256, 1, 1024]}]}]}]],
    }


def _emit(tmp_path, mxBlockA, matrixInstruction, depthU, pgr, workGroup, plr=1):
    path = tmp_path / "odd.yaml"
    path.write_text(yaml.safe_dump(_config(mxBlockA, matrixInstruction, depthU, pgr, workGroup, plr)))
    results = emit_kernels_from_config(str(path), limit=1, arch="gfx950")
    assert results, "the config must produce a kernel"
    name, asm, err = results[0]
    assert not err and asm, f"kernel generation failed: {matrixInstruction}"
    return asm


def _mi(tilesM, tilesN, wavesM, wavesN):
    return [16, 16, 128, 1, 1, tilesM, tilesN, wavesM, wavesN]


# (id, MatrixInstruction, DepthU, PrefetchGlobalRead, WorkGroup, A scheme)
_CASES = [
    ("3x4_1x2_dual", _mi(3, 4, 1, 2), 128, 2, None, "perm"),
    ("5x4_1x2_dual", _mi(5, 4, 1, 2), 128, 2, None, "perm"),
    ("1x4_1x4_dual", _mi(1, 4, 1, 4), 128, 2, None, "perm"),
    ("1x4_2x2_du256", _mi(1, 4, 2, 2), 256, 1, None, "perm"),
    ("5x4_2x2_dual", _mi(5, 4, 2, 2), 128, 2, None, "modtile"),
    ("5x5_2x2_du256", _mi(5, 5, 2, 2), 256, 1, None, "modtile"),
    ("13x4_1x2_du256", _mi(13, 4, 1, 2), 256, 1, None, "perm"),
    ("1x1_1x1_du256", _mi(1, 1, 1, 1), 256, 1, None, "perm"),
    ("lsu2_2x2", _mi(2, 2, 1, 1), 512, 1, [16, 16, 2], None),
    ("lsu2_1x2", _mi(1, 2, 1, 1), 512, 1, [16, 16, 2], "perm"),
    ("lsu4_2x2", _mi(2, 2, 1, 1), 1024, 1, [16, 16, 4], None),
]
_IDS = [c[0] for c in _CASES]
_cache = {}


def _kernels(tmp_path_factory, case):
    """(2D asm, 1D twin asm) of one case."""
    name, mi, depthU, pgr, workGroup, _ = case
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        _cache[name] = (_emit(tmp, [32, 32], mi, depthU, pgr, workGroup), _emit(tmp, 32, mi, depthU, pgr, workGroup))
    return _cache[name]


@pytest.fixture(params=_CASES, ids=_IDS)
def kernels(request, tmp_path_factory):
    return request.param, _kernels(tmp_path_factory, request.param)


# The dual-period schedule names a scale read "SA MT=n tile=0 K=0"; the others "scaleMXSA[group0,K=0]: ...".
_SCALE_READ_COMMENT = r"(?:scaleMXS|S)([AB])(?:\[| MT=)"
_READ = re.compile(r"^ds_read_(\w+) v\d+, v\d+ offset:(\d+) +// " + _SCALE_READ_COMMENT, re.M)
_MFMA = re.compile(r"^v_mfma_scale\S* (\S+), \S+, \S+, \S+, v\d+, v\d+ op_sel:\[(\d),(\d)\] op_sel_hi:\[(\d),(\d)\]", re.M)


def _reads(asm, tc):
    return [(m.group(1), int(m.group(2))) for m in _READ.finditer(asm) if "MXS" + m.group(3) == tc]


def test_the_a_scale_is_only_read_as_aligned_u16_and_b_is_unchanged(kernels):
    _, (asm2d, asm1d) = kernels
    reads2d, reads1d = _reads(asm2d, "MXSA"), _reads(asm1d, "MXSA")
    assert reads2d, "the A scale is read"
    assert {kind for kind, _ in reads2d} == {"u16"}
    assert all(offset % 2 == 0 for _, offset in reads2d)
    assert len(reads2d) == len(reads1d) and {kind for kind, _ in reads1d} == {"b32"}
    assert _reads(asm2d, "MXSB") == _reads(asm1d, "MXSB")


def _selector_constants(asm):
    return {int(m.group(1), 16) for m in re.finditer(r"^v_mov_b32 v\d+, (0x[0-9a-f]+) +// scaleMXSA: (?:selector delta|identity byte selector)", asm, re.M)}


def _vPermB32(src0, src1, sel):
    """Bytes of v_perm_b32: selector byte 0-3 picks a byte of src1, 4-7 a byte of src0."""
    pool = [(src1 >> (8 * i)) & 0xFF for i in range(4)] + [(src0 >> (8 * i)) & 0xFF for i in range(4)]
    return [pool[(sel >> (8 * i)) & 0xFF] for i in range(4)]


@pytest.mark.parametrize("parity", [0, 1])
def test_the_2d_fixup_selects_the_group_of_the_upper_tile(parity):
    # emit_scale_fix passes src0 = the next register and src1 = the register itself; the 2D read leaves
    # [b0, b1, 0, 0] in each.
    selector = SSE.SCALE_PERM_SEL_IDENTITY_2D + parity * SSE.SCALE_PERM_SEL_DELTA_2D
    own, own1, nxt0, nxt1 = 0x11, 0x22, 0x33, 0x44
    self_ = own | own1 << 8
    next_ = nxt0 | nxt1 << 8
    upper = [own, own1, own, own1] if parity == 0 else [own, own1, nxt0, nxt1]
    assert _vPermB32(next_, self_, selector) == upper
    # The last register (and a one-tile dimension) uses itself as the next one.
    assert _vPermB32(self_, self_, selector) == [own, own1, own, own1]


def _needsSelector(scheme, tilesM):
    """The 2D A scale keeps a fix-up only for a "perm" dimension of three or more tiles."""
    return scheme == "perm" and tilesM >= 3


def test_the_fixup_selectors_are_the_2d_ones(kernels):
    (_, mi, _, _, _, scheme), (asm2d, asm1d) = kernels
    constants = _selector_constants(asm2d)
    if not _needsSelector(scheme, mi[5]):
        assert not constants
    else:
        assert constants == {SSE.SCALE_PERM_SEL_DELTA_2D, SSE.SCALE_PERM_SEL_IDENTITY_2D}
    if scheme is not None:
        assert _selector_constants(asm1d) == {SSE.SCALE_PERM_SEL_DELTA, SSE.SCALE_PERM_SEL_IDENTITY}


_SCALE_PERM = re.compile(r"^v_perm_b32 (v\d+), (v\d+), (v\d+), v\d+ +// scale(MXS[AB])", re.M)


def _scalePerms(asm, tc):
    """(dst, src0, src1) of the scale v_perm_b32 of one tensor."""
    return [m.groups()[:3] for m in _SCALE_PERM.finditer(asm) if m.group(4) == tc]


def test_the_2d_a_scale_has_no_fixup_from_a_register_to_itself(kernels):
    (_, mi, _, _, _, scheme), (asm2d, asm1d) = kernels
    perms2d = _scalePerms(asm2d, "MXSA")
    assert all(dst != src0 for dst, src0, _ in perms2d)
    assert bool(perms2d) == _needsSelector(scheme, mi[5])
    # The 1D twin keeps the self-fix of its last register.
    assert any(dst == src0 for dst, src0, _ in _scalePerms(asm1d, "MXSA")) == (scheme is not None)


def test_the_selector_setup_of_the_a_scale_goes_with_its_fixups(kernels):
    (_, mi, _, _, _, scheme), (asm2d, asm1d) = kernels
    setup = ("scaleMXSA: p * delta", "scaleMXSA: v_perm selector")
    assert all((text in asm2d) == _needsSelector(scheme, mi[5]) for text in setup)
    assert all((text in asm1d) == (scheme is not None) for text in setup)


def test_the_b_scale_keeps_its_fixups(kernels):
    (_, mi, _, _, _, _), (asm2d, asm1d) = kernels
    # (the registers differ: the 2D A scale frees its selector register.)
    assert len(_scalePerms(asm2d, "MXSB")) == len(_scalePerms(asm1d, "MXSB"))
    assert ("scaleMXSB: v_perm selector" in asm2d) == (mi[6] % 2 == 1)


def test_the_fixup_helper_skips_only_the_2d_self_fixup():
    from types import SimpleNamespace
    ti2d, ti1d = SimpleNamespace(scaleRowsPerGroup=1), SimpleNamespace(scaleRowsPerGroup=32)
    assert SSE.scaleFixIsIdentity(ti2d, 4, 4)
    assert not SSE.scaleFixIsIdentity(ti2d, 4, 5)
    assert not SSE.scaleFixIsIdentity(ti1d, 4, 4)


@pytest.mark.parametrize("rows, scheme, tiles, expected", [
    (1, "perm", 1, False), (1, "perm", 3, True), (1, "perm", 5, True), (1, "modtile", 5, False), (1, None, 3, False),
    (32, "perm", 1, True), (32, "modtile", 5, True), (32, None, 4, False)])
def test_the_selector_predicate(rows, scheme, tiles, expected):
    from types import SimpleNamespace
    from tensilelite.Components.Subtile.Kernel import TileInfo
    ti = SimpleNamespace(scaleRowsPerGroup=rows, scaleMode=scheme, oddTileScale=scheme is not None, localMMATileGrid=[tiles, 1])
    assert TileInfo.scalePermNeedsSelector.fget(ti) == expected


def test_the_mod_tile_address_takes_the_2d_lane_term(kernels):
    (_, _, _, _, _, scheme), (asm2d, asm1d) = kernels
    assert ("scaleMXSA mod tile: lrOffset = c * 2" in asm2d) == (scheme == "modtile")
    assert "scaleMXSA mod tile: lrOffset = laneId * 4" not in asm2d
    assert ("scaleMXSA mod tile: lrOffset = laneId * 4" in asm1d) == (scheme == "modtile")


def _byte_selects_by_tile(asm, tilesM):
    selects = {}
    for m in _MFMA.finditer(asm):
        acc = re.match(r"acc\[(\d+):", m.group(1))
        if not acc:
            continue
        tile = (int(acc.group(1)) // 4) % tilesM
        selects.setdefault(tile, set()).add(int(m.group(2)) + 2 * int(m.group(4)))
    return selects


def test_the_mfma_byte_selects_follow_the_scheme(kernels):
    (_, mi, _, _, _, scheme), (asm2d, _) = kernels
    selects = _byte_selects_by_tile(asm2d, mi[5])
    assert set(selects) == set(range(mi[5])), "every tile of the wave has MFMAs"
    for tile, bytes_ in selects.items():
        expected = {2 * (tile % 2), 2 * (tile % 2) + 1} if scheme == "perm" else {0, 1}
        assert bytes_ == expected, (tile, bytes_)


def test_a_workgroup_starting_mid_group_reads_the_group_of_its_first_row(kernels):
    (_, mi, _, _, _, _), (asm2d, asm1d) = kernels
    # One wave in M with an odd tile count: MT0 is not a multiple of 32, so workgroups start mid-group.
    midGroup = mi[5] % 2 == 1 and mi[7] == 1
    # MT 16 is one shift of the workgroup id; other odd tile counts multiply, then shift.
    groupStart = (r"^(s_mul_i32 (s\d+), s\[sgprWorkGroup0\], \d+ .*\ns_lshr_b32 \2, \2, 5\b"
                  r"|s_lshr_b32 s\d+, s\[sgprWorkGroup0\], 1\b)")
    startParity = r"^s_and_b32 s\[sgprScaleStartParityMXSA\], s\[sgprWorkGroup0\], 1\b"
    for asm in (asm2d, asm1d):
        assert bool(re.search(groupStart, asm, re.M)) == midGroup
        assert bool(re.search(startParity, asm, re.M)) == midGroup


def test_every_base_advance_has_the_shrink_of_the_limit(kernels):
    (_, _, _, _, workGroup, _), (asm2d, _) = kernels
    advances = re.findall(r"s_add_u32 s\[sgprSrdMXSA\], s\[sgprSrdMXSA\], (\d+) +// MXSA: advance", asm2d)
    shrinks = re.findall(r"s_sub_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], (\d+) +// shrink num_records in lock-step", asm2d)
    assert advances and advances == shrinks
    if workGroup:
        # The advance spans every group's K slice, and each group's window ends where group 0's does.
        assert "MXSA: keep the window's end fixed across the group advance" in asm2d
        assert "MXSA: clamp to 0 when this group's slice is past the data" in asm2d


def test_the_a_scale_limit_is_not_tightened_for_the_tail(kernels):
    _, (asm2d, asm1d) = kernels
    assert "SrdMXSA+2 -= delta_bytes" not in asm2d


# ---------------------------------------------------------------------------
# The scale SRD of a tile off a group boundary: it starts at the group of the workgroup's first row and its
# limit ends at the tile's last existing scale row, whatever M is.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", [c for c in _CASES if c[1][5] % 2 == 1 and c[1][7] == 1 and c[4] is None], ids=lambda c: c[0])
def test_the_scale_srd_of_a_mid_group_tile_ends_at_the_last_existing_group(case, tmp_path_factory):
    from test_MXScale2DSubtile import _evaluateScaleSrdLimit, _scaleSrdLimitLines
    asm, _ = _kernels(tmp_path_factory, case)
    macroTile0 = int(re.search(r"_MT(\d+)x", asm).group(1))
    groupsPerTile = -(-macroTile0 // 32)
    lines = _scaleSrdLimitLines(asm)
    span = 1024
    for sizeM in (1, 16, 17, 33, 48, 80, 100, 1000, 4095):
        groups = -(-sizeM // 32)
        for workGroup in range(-(-sizeM // macroTile0)):
            first = workGroup * macroTile0 // 32
            expected = min(groups - first, groupsPerTile) * span
            assert _evaluateScaleSrdLimit(lines, workGroup, sizeM, span) == expected, (sizeM, workGroup)


# ---------------------------------------------------------------------------
# Dual-period tail: after an odd count of completed DepthU the tail owns scale phase 1, so the scale
# dwords are shifted down by one K-phase. The 2D A scale holds its two phases in adjacent bytes of the
# u16 read, the other scales in adjacent halves of the dword.
# ---------------------------------------------------------------------------
_DUAL_CASES = [c for c in _CASES if "dual" in c[0]]
_TAIL_SHIFT = re.compile(r"^v_lshrrev_b32 (v\d+), (\d+), \1 +// odd count: advance scale dword to phase 1", re.M)


def _tailPhaseShifts(asm):
    """Shift amounts of the tail phase advance, by the scale tensor whose read produced the register."""
    shifts = {"MXSA": set(), "MXSB": set()}
    for match in _TAIL_SHIFT.finditer(asm):
        reads = re.findall(rf"^ds_read_\w+ {match.group(1)}, v\d+ offset:\d+ +// {_SCALE_READ_COMMENT}", asm[:match.start()], re.M)
        assert reads, f"no scale read produces {match.group(1)}"
        shifts["MXS" + reads[-1]].add(int(match.group(2)))
    return shifts


@pytest.mark.parametrize("case", _DUAL_CASES, ids=lambda c: c[0])
def test_the_dual_period_tail_advances_the_2d_a_scale_by_one_byte(case, tmp_path_factory):
    asm2d, asm1d = _kernels(tmp_path_factory, case)
    assert _tailPhaseShifts(asm2d) == {"MXSA": {8}, "MXSB": {16}}
    assert _tailPhaseShifts(asm1d) == {"MXSA": {16}, "MXSB": {16}}


# ---------------------------------------------------------------------------
# LocalSplitU: group g starts at the limit of group 0 minus g * perGroup bytes, clamped at 0, and every
# group then shrinks by the whole epoch advance (perGroup * groups) with an unsigned subtract. A one-group
# tile has exactly the host row (K bytes rounded up to 8) of limit, so a load whose epoch lies beyond
# the group's data would see a wrapped limit. The main loop has no such load, and the tail loads of a
# group without tail K are closed by the tail clamp (emitLsuTailSrdClamp); the last model below shows the
# wrap is real without that clamp.
# ---------------------------------------------------------------------------
_LSU_CASES = [c for c in _CASES if c[4]]
_SIGN_BIT = 1 << 31


def _lsuKernel(tmp_path_factory, case, pgr):
    key = (case[0], "lsu", pgr)
    if key not in _cache:
        name, mi, depthU, _, workGroup, _ = case
        _cache[key] = _emit(tmp_path_factory.mktemp(f"{name}_pgr{pgr}"), [32, 32], mi, depthU, pgr, workGroup)
    return _cache[key]


def _wrappingLoads(asm, groups, depthU, checkEveryTail):
    """(K, group) pairs for which a scale A load sees a limit past the sign bit."""
    from test_MXScale2DSubtile import _programOfAsm, _replayLimits
    program = _programOfAsm(asm)
    inc = int(re.search(r"s_sub_u32 s\[sgprSrdMXSA\+2\], s\[sgprSrdMXSA\+2\], (\d+) +// shrink", asm).group(1))
    perGroup = int(re.search(r"MXSA: LSU K displacement = groupId \* (\d+) bytes", asm).group(1))
    assert inc == perGroup * groups and inc * 32 == depthU
    tailLoads = program.tail.count("L")
    wraps = []
    for k in range(1, 4 * depthU + 1):
        row = -(-(-(-k // 32)) // 8) * 8
        fullIters, tailK = divmod(k, depthU)
        for group in range(groups):
            seen = _replayLimits(program, fullIters, int(tailK > 0), max(0, row - group * perGroup), inc)
            hasTail = tailK > group * (depthU // groups)
            if tailK and not hasTail and not checkEveryTail:
                seen = seen[:len(seen) - tailLoads]
            if any(limit >= _SIGN_BIT for limit in seen):
                wraps.append((k, group))
    return wraps


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("case", _LSU_CASES, ids=lambda c: c[0])
def test_the_a_scale_limit_does_not_wrap_in_any_local_split_u_group(case, pgr, tmp_path_factory):
    asm = _lsuKernel(tmp_path_factory, case, pgr)
    assert _wrappingLoads(asm, case[4][2], case[2], checkEveryTail=False) == []


@pytest.mark.parametrize("case", [c for c in _LSU_CASES if c[4][2] == 4], ids=lambda c: c[0])
def test_the_local_split_u_tail_clamp_is_what_keeps_the_a_scale_limit_from_wrapping(case, tmp_path_factory):
    asm = _lsuKernel(tmp_path_factory, case, 1)
    assert "MXSA: no tail K for this group -> read zeros" in asm
    assert _wrappingLoads(asm, case[4][2], case[2], checkEveryTail=True)


def _tailClampAndFirstLoad(asm):
    tail = asm[asm.index("label_SkipToEnd:"):asm.index("label_SkipTailLoopL:")]
    clamp = re.search(r"^s_cselect_b32 s\[sgprSrdMXSA\+2\], 0, s\[sgprSrdMXSA\+2\] +// MXSA: no tail K for this group", tail, re.M)
    load = re.search(r"^buffer_load_dword v\d+, s\[sgprSrdMXSA:", tail, re.M)
    assert clamp and load, "the tail region has the scale A clamp and a scale A load"
    return clamp.start(), load.start()


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("case", _LSU_CASES, ids=lambda c: c[0])
def test_the_local_split_u_tail_clamp_precedes_the_first_tail_scale_a_load(case, pgr, tmp_path_factory):
    clamp, load = _tailClampAndFirstLoad(_lsuKernel(tmp_path_factory, case, pgr))
    assert clamp < load


def test_a_wait_deeper_than_lgkmcnt_can_count_still_waits(tmp_path):
    # lgkmcnt(15) never waits, so a counted wait behind 15 or more reads must stay at 14 or below.
    asm = _emit(tmp_path, [32, 32], _mi(3, 1, 1, 1), 1024, 1, [16, 4, 1], plr=3)
    assert not re.search(r"lgkmcnt\(15\)", asm)
