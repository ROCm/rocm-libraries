# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emitted gfx950 MXFP6 subtile kernels: how tiles are copied to LDS.

A 16x128 fp6 tile is 1536 B, its rows packed at 96 B.  A 64-lane load copies
1 KB, so a canonical tile is two loads, the second placed 512 B in so both
stay inside the tile (ldsLoadBackoff); where they overlap they copy the same
bytes.  Pre-shuffled tiles are copied in pairs, 1 KB chunks of two tiles.
At DepthU 512 PGR1 canonical operands are cacheline images and pre-shuffled ones
a two-slot K-step ring, which also allow a K tail.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit, solve

pytestmark = pytest.mark.unit

_MT32x32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]    # one wave, 2 tiles per operand
_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]    # 2x2 waves
_MT320x64 = [16, 16, 128, 1, 1, 10, 2, 2, 2]  # 2x2 waves, 20 tiles of A
_MT32x128 = [16, 16, 128, 1, 1, 2, 2, 1, 4]   # 1x4 waves, 2 tiles of A


def _ldsDests(src, tc):
    """LDS byte addresses (m0 plus the load immediate) of tc's direct-to-LDS
    loads, in emission order (other instructions may sit between a load and
    the m0 write it uses)."""
    m0 = None
    dests = []
    for l in src.splitlines():
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r"buffer_load_dwordx4 .*Srd%s.* offset:(\d+) lds" % tc, l)
        if m:
            assert m0 is not None and m0[0] == tc, l
            dests.append(m0[1] + int(m.group(1)))
    return dests


def test_tile_copies_as_two_overlapping_loads(gp_gfx950, gfx950_iim, assembler):
    # Without prefetch the kernel copies each of DepthU 256's two K steps once.
    src = emit(gfx950_iim, assembler, _MT32x32, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    for tc in "AB":
        assert "%s: fp6 packed-row GR offsets" % tc in src
        # K step k's tiles at 3 KB * k; a tile's loads at +0 and +512.
        assert sorted(_ldsDests(src, tc)) == [3072 * k + 1536 * t + 512 * i
                                              for k in (0, 1) for t in (0, 1) for i in (0, 1)]


@pytest.mark.parametrize("mi", [_MT32x32, _MT64x64, _MT320x64])
def test_prefetched_kernels_emit(gp_gfx950, gfx950_iim, assembler, mi):
    src = emit(gfx950_iim, assembler, mi)
    for tc in "AB":
        assert "%s: fp6 packed-row GR offsets" % tc in src


@pytest.mark.parametrize("problem,cbsz,blgp", [
    ({}, 2, 2),                                                              # E2M3
    ({"DataType": "B6"}, 3, 3),                                              # E3M2
    ({"DataType": "B6", "MacDataTypeA": "F6", "MacDataTypeB": "B6"}, 2, 3),  # E2M3 A x E3M2 B
    ({"DataType": "F6", "MacDataTypeA": "B6", "MacDataTypeB": "F6"}, 3, 2),  # E3M2 A x E2M3 B
])
def test_e3m2_and_mixed_types(gp_gfx950, gfx950_iim, assembler, problem, cbsz, blgp):
    # E3M2 shares E2M3's 6-bit layout, so its tiles copy and read the same
    # way; only the MFMA's A and B formats (cbsz, blgp) follow each operand.
    src = emit(gfx950_iim, assembler, _MT64x64, problem=problem)
    assert "A: fp6 packed-row GR offsets" in src and "B: fp6 packed-row GR offsets" in src
    formats = set(re.findall(r"v_mfma_scale_f32_16x16x128_f8f6f4 .* cbsz:(\d) blgp:(\d)", src))
    assert formats == {(str(cbsz), str(blgp))}


_STA = {"SwizzleTensorA": True}
_STB = {"SwizzleTensorB": True}


def _dtlLoads(src, tc):
    return [l for l in src.splitlines() if re.search(r"buffer_load_dwordx4 .*Srd%s.* lds" % tc, l)]


@pytest.mark.parametrize("mi,problem,tc,other", [
    (_MT32x32, _STA, "A", "B"),
    (_MT64x64, _STB, "B", "A"),
])
def test_pre_shuffled_operand_reads_by_panel(gp_gfx950, gfx950_iim, assembler, mi, problem, tc, other):
    # A lane's global offset is its tile's panel plus its chunk.
    src = emit(gfx950_iim, assembler, mi, problem=problem)
    stride = "StrideA0I" if tc == "A" else "StrideB1J"
    panel = re.search(r"s_mul_i32 (s\d+), s\[sgpr%s\], 12 +// %s: bytes of a 16-row panel" % (stride, tc), src)
    assert panel
    assert re.search(r"v_mul_lo_u32 v\d+, %s, v\d+" % panel.group(1), src)
    assert "%s: bytes of a 16-row panel" % other not in src


def test_pre_shuffled_operand_reads_its_planes(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT32x32, problem=_STA)
    assert "A: 16 B plane = 16 * lane" in src
    assert "A: 8 B plane = 1024 + 8 * lane" in src
    assert "B: canonical operand" in src
    assert "A: canonical operand" not in src


@pytest.mark.parametrize("mi,chunks", [(_MT64x64, 6), (_MT320x64, 30), (_MT32x128, 3)],
                         ids=["MT64x64", "MT320x64", "MT32x128"])
def test_pre_shuffled_k_step_copies_every_chunk(gp_gfx950, gfx950_iim, assembler, mi, chunks):
    # 2n tiles are 3n whole 1 KB chunks.  Wave w's load lands w KB past the
    # destination below (LocalWriteBase), so a K step's rounds of 4 waves cover
    # each chunk, in a slot of just those chunks, or of one per wave when the
    # chunks are fewer.
    slot = max(chunks, 4)
    src = emit(gfx950_iim, assembler, mi, problem=_STA, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    dests = _ldsDests(src, "A")
    assert len(dests) == 2 * -(-chunks // 4) and all(d % 1024 == 0 for d in dests)
    for k in (0, 1):
        starts = [d // 1024 - slot * k for d in dests if d // 1024 // slot == k]
        assert {s + w for s in starts for w in range(4)} == set(range(slot))


@pytest.mark.parametrize("depth_u,valid", [(256, True), (512, True), (1024, False)])
def test_pre_shuffled_depth_u_stops_at_512(gfx950_iim, assembler, depth_u, valid):
    # A pre-shuffled K step is 1536 B; at DepthU 512 the fourth passes the 12-bit
    # load immediate and is copied through the address VGPR.
    assert bool(solve(gfx950_iim, assembler, _MT64x64, depth_u, _STA).get("Valid")) is valid


def _ldsDestsByKStep(src, tc):
    """LDS byte addresses (m0 plus the load immediate) of tc's chunk loads,
    by K step, from the main loop's 'fp6 K' load comments."""
    m0 = None
    dests = {}
    for l in src.splitlines():
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r"buffer_load_dwordx4 .*Srd%s.* offset:(\d+) lds // %s fp6 K (\d+)" % (tc, tc), l)
        if m:
            assert m0[0] == tc
            dests.setdefault(int(m.group(2)), set()).add(m0[1] + int(m.group(1)))
    return dests


_DU512_MT64x64 = dict(mi=_MT64x64, depth_u=512, PrefetchGlobalRead=1)


@pytest.mark.parametrize("plr", [1, 0])
def test_ring_slots_alternate_by_k_step(gp_gfx950, gfx950_iim, assembler, plr):
    # At DepthU 512 PGR1 the canonical operand is held as cacheline images and the
    # other one as a two-slot ring of K steps: K step k lands in slot k % 2.
    # A K step is 4 tiles = 6 chunks: two rounds of 4 waves, the second starting
    # at chunk 2 so the slot is just its 6 KB.
    src = emit(gfx950_iim, assembler, problem=_STA, PrefetchLocalRead=plr, **_DU512_MT64x64)
    assert "B: fp6 cacheline-image GR offsets" in src
    slot = 6 * 1024
    assert _ldsDestsByKStep(src, "A") == {k: {(k % 2) * slot, (k % 2) * slot + 2048} for k in range(4)}


@pytest.mark.parametrize("problem", [{}, _STB], ids=["cachelines", "cachelines_ring"])
def test_cacheline_images_follow_double_buffered_lds(gp_gfx950, gfx950_iim, assembler, problem):
    # A canonical operand in cacheline images keeps one LDS image, which goes after
    # the double-buffered regions, so its LDS addresses take a start offset.
    # With both in cacheline images, B's starts where A's 64 rows of 384 B end.
    src = emit(gfx950_iim, assembler, problem=problem, **_DU512_MT64x64)
    assert "A matrix offset in LDS" in src
    starts = {}
    for tc in "AB" if not problem else "A":
        assert "%s: fp6 cacheline-image GR offsets" % tc in src
        m = re.search(r"s\[sgprLocalWriteBaseAddr%s\], (0x[0-9a-f]+) // %s: \+ ldsStartOffset" % (tc, tc), src)
        starts[tc] = int(m.group(1), 16)
    if not problem:
        assert starts["B"] - starts["A"] == 64 * 384


def _mainLoopEvents(src):
    """The main loop as a string of events: R ds_read, L an A or B tile
    load, V a vmcnt wait, S s_barrier."""
    loop = src.split("label_LoopBeginL:")[1].split("s_cbranch_scc0 label_LoopBeginL")[0]
    patterns = [("R", r"ds_read"), ("L", r"buffer_load_dwordx4 .*s\[sgprSrd[AB]:"),
                ("V", r"s_waitcnt vmcnt"), ("S", r"s_barrier")]
    return "".join(next((e for e, p in patterns if re.match(p, l)), "")
                   for l in (l.strip() for l in loop.splitlines()))


@pytest.mark.parametrize("problem", [{}, _STA], ids=["cachelines", "cachelines_ring"])
def test_cacheline_and_ring_loads_issue_among_reads(gp_gfx950, gfx950_iim, assembler, problem):
    # A slot's tile loads that overwrite nothing it reads issue among its
    # reads; the rest wait for the reads behind a barrier.
    src = emit(gfx950_iim, assembler, problem=problem, **_DU512_MT64x64)
    events = _mainLoopEvents(src)
    assert re.search(r"VSR+L+R", events), events
    assert re.search(r"SR+L[RL]*SL", events), events
    # B's cacheline-image loads past row 0 add the row offset to the address
    # VGPR rather than taking it in soffset.
    lastWrite = {}
    baseVgprs, rowVgprs = set(), set()
    for l in src.splitlines():
        m = re.match(r"\s*buffer_load_dwordx4 v(\d+), s\[sgprSrdB:sgprSrdB\+3\], (\S+) offen", l)
        if m:
            vaddr, soffset = m.groups()
            assert soffset == "0", l
            add = re.match(r"v_add_u32 v%s, s\d+, v(\d+)" % vaddr, lastWrite.get(vaddr, ""))
            (rowVgprs if add else baseVgprs).add(vaddr)
            if add:
                baseVgprs.add(add.group(1))
            continue
        m = re.match(r"\s*(v_\w+|ds_read\w*) v(\d+),", l)
        if m:
            lastWrite[m.group(2)] = l.strip()
    assert rowVgprs and len(baseVgprs) == 1, (baseVgprs, rowVgprs)


@pytest.mark.parametrize("pgr", [0, 2])
@pytest.mark.parametrize("problem", [{}, _STA], ids=["canonical", "STA"])
def test_depth_u_512_keeps_k_step_images_off_pgr1(gp_gfx950, gfx950_iim, assembler, problem, pgr):
    # Cacheline images and rings are PGR1 only: canonical operands copy packed rows,
    # and each pre-shuffled K step has its own 6 KB rather than a ring slot.
    # A pre-shuffled K step is 1536 B: K steps 1 and 2 fit the 12-bit load
    # immediate, and K step 3 (4608 B) adds its offset into the load's address
    # VGPR instead.
    src = emit(gfx950_iim, assembler, _MT64x64, 512, problem, PrefetchGlobalRead=pgr)
    assert "cacheline-image" not in src
    assert "B: fp6 packed-row GR offsets" in src
    if not problem:
        assert "A: fp6 packed-row GR offsets" in src
        return
    assert "A: pre-shuffled fp6 paired GR offsets" in src
    assert _ldsDestsByKStep(src, "A") == {k: {6144 * k, 6144 * k + 2048} for k in range(4)}
    loads = _dtlLoads(src, "A")
    assert any("offset:1536 lds" in l for l in loads)
    assert any("offset:3072 lds" in l for l in loads)
    adds = re.findall(r"v_add_u32 (v\d+), 0x1200, v\d+ +// A: K step 3", src)
    assert adds
    assert any(re.search(r"buffer_load_dwordx4 %s, .* 0 offen offset:0 lds // A fp6 K 3" % adds[0], l)
               for l in loads)


@pytest.mark.parametrize("problem,mi,depth_u,pgr,asem,tail", [
    ({}, _MT64x64, 512, 1, 128, True),                         # cacheline images
    (_STA, _MT64x64, 512, 1, 128, True),                       # cacheline images and a ring
    ({**_STA, **_STB}, _MT64x64, 512, 1, 128, True),           # rings
    ({}, _MT64x64, 512, 1, 64, False),                         # partial MFMA K steps
    ({}, _MT64x64, 512, 2, 128, False),                        # generic images
    ({}, _MT64x64, 256, 1, 128, False),                        # generic images
    (_STA, [16, 16, 128, 1, 1, 2, 8, 4, 1], 512, 1, 128, True),   # canonical B cacheline images, 4 waves along M
], ids=["cachelines", "cachelines_ring", "rings", "asem64", "pgr2", "du256", "4x1_canonB"])
def test_k_tail_needs_cacheline_images_or_rings(gp_gfx950, gfx950_iim, assembler, problem, mi, depth_u, pgr, asem, tail):
    # Without a tail, K is raised to a whole number of DepthU.
    sol = solve(gfx950_iim, assembler, mi, depth_u, problem,
                PrefetchGlobalRead=pgr, AssertSummationElementMultiple=asem)
    assert sol.get("Valid")
    assert sol["AssertSummationElementMultiple"] == (asem if tail else depth_u)
    assert sol["NoTailLoop"] is not tail


@pytest.mark.parametrize("asem", [128, 64])
@pytest.mark.parametrize("problem", [{}, _STA], ids=["cachelines", "cachelines_ring"])
def test_k_tail_runs_whole_k_steps(gp_gfx950, gfx950_iim, assembler, problem, asem):
    # With ASEM a multiple of the MFMA K, the tail runs one to three whole K
    # steps, leaving after each once no K is left, and masks no K.  Otherwise
    # there is no tail.
    src = emit(gfx950_iim, assembler, problem=problem, AssertSummationElementMultiple=asem, **_DU512_MT64x64)
    exits = re.findall(r"early-exit tail after subIterK=(\d)", src)
    assert exits == (["0", "1", "2"] if asem == 128 else [])
    assert ("TAILLOOP" in src) is (asem == 128)
    assert "tail_kReg" not in src


@pytest.mark.parametrize("mi,problem", [
    ([16, 16, 128, 1, 1, 10, 2, 2, 2], _STA),
    ([16, 16, 128, 1, 1, 2, 10, 2, 2], _STB),
], ids=["MT320x64_A", "MT64x320_B"])
def test_pre_shuffled_uneven_last_round_fits_lds(gp_gfx950, gfx950_iim, assembler, mi, problem):
    # 20 tiles pair into 30 chunks over 4 waves: the last round starts early
    # rather than padding the slot, so the kernel fits LDS at DepthU 256.
    emit(gfx950_iim, assembler, mi, problem=problem)


@pytest.mark.parametrize("mi,problem,depth_u", [
    ([16, 16, 128, 1, 1, 2, 8, 4, 1], _STA, 512),  # canonical B, 4 waves along M: cacheline images
    ([16, 16, 128, 1, 1, 8, 2, 1, 4], _STB, 512),  # canonical A, 4 waves along N: cacheline images
    ([16, 16, 128, 1, 1, 2, 8, 4, 1], _STA, 256),  # no cacheline images at DepthU 256
    ([16, 16, 128, 1, 1, 2, 8, 4, 1], _STB, 512),  # B pre-shuffled, A's other axis has 1 wave
], ids=["4x1_canonB", "1x4_canonA", "4x1_du256", "4x1_canonA"])
def test_cacheline_or_k_step_images_for_any_waves_across(gfx950_iim, assembler, mi, problem, depth_u):
    assert solve(gfx950_iim, assembler, mi, depth_u, problem, PrefetchGlobalRead=1).get("Valid")


def test_canonical_operand_over_8_waves_rejected(gfx950_iim, assembler):
    # Canonical B's 4 tiles over 8 waves along M would take loadRatioGR 4,
    # which the GR row partition does not lay out.
    assert not solve(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 4, 8, 1], 512, _STA,
                     PrefetchGlobalRead=1).get("Valid")


def test_ring_beside_cacheline_images(gp_gfx950, gfx950_iim, assembler):
    # Pre-shuffled A with canonical B over 4 waves along M: A is a ring of two
    # 12 KB K-step slots and B is held as cacheline images; neither swaps LDS
    # buffers.
    src = emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 8, 4, 1], 512, _STA, PrefetchGlobalRead=1)
    assert "cacheline-image" in src
    slot = 12 * 1024
    assert _ldsDestsByKStep(src, "A") == {k: {(k % 2) * slot + 4096 * c for c in range(3)} for k in range(4)}
    assert "s_xor_b32 s[sgprLocalWriteBaseAddrA]" not in src
    assert "s_xor_b32 s[sgprLocalWriteBaseAddrB]" not in src


@pytest.mark.parametrize("mi", [
    [16, 16, 128, 1, 1, 8, 4, 4, 1],    # MT512x64, 4x1 waves: two whole scale loads per thread
    [16, 16, 128, 1, 1, 10, 2, 2, 2],   # MT320x64: a partial second load
])
def test_scale_tile_over_several_loads(gp_gfx950, gfx950_iim, assembler, mi):
    # A scale tile larger than one 16 B load per thread takes several: load j
    # copies chunk serial + j * NumThreads, with its own global offset and m0.
    # 256 threads load 4 KB at a time, 8 groups of 32 rows x 16 B, so A's 8 KB
    # (MT512x64) or 5 KB (MT320x64, a partial second load) of scales at
    # DepthU 512 is two loads: the second 8 groups on globally, 4 KB on in LDS.
    src = emit(gfx950_iim, assembler, mi, depth_u=512, problem=_STA, PrefetchGlobalRead=1)
    loads = [l for l in src.splitlines() if re.search(r"buffer_load_dwordx4 .*SrdMXSA.* lds", l)]
    addrs = {re.search(r"buffer_load_dwordx4 (v\d+),", l).group(1) for l in loads}
    assert len(addrs) == 2
    stride = re.search(r"s_mul_i32 (s\d+), s\d+, 8 +// MXSA: bytes of the 8 groups one load covers", src)
    assert stride
    second = re.search(r"v_add_u32 (v\d+), %s, (v\d+) +// MXSA: load 1 offset" % stride.group(1), src)
    assert second and {second.group(1), second.group(2)} == addrs
    assert "s_add_u32 m0, s[sgprLocalWriteBaseAddrMXSA], 4096 " in src


def test_gfx1250_scale_tile_keeps_one_load(gp_gfx1250, gfx1250_iim, assembler, capsys):
    # gfx1250 fp6 takes the fp4 tile geometry, whose scales stay one load per
    # thread: A's 8 tiles per wave at DepthU 256 would need two.
    from tensilelite.SolutionStructs.Solution import Solution
    from test_subtile_mxfp8_odd_wavetile_gfx1250 import _params
    params = _params(gfx1250_iim, (8, 2))
    params["ProblemType"]["DataType"] = "F6"
    sol = Solution(params, True, True, False, assembler, gfx1250_iim)
    assert sol["_ABTilePairA"] == "AB_B4" and not sol["Valid"]
    assert "Unable to load MXSA scales using one load per wave" in capsys.readouterr().out


def test_scale_loads_inside_a_32_row_group_are_rejected(gfx950_iim, assembler, capsys):
    # The scales are swizzled in 32-row groups. One wave loads 1 KB at a time,
    # half of a 2 KB group at DepthU 2048 (32 rows x 64 B).
    assert not solve(gfx950_iim, assembler, _MT32x32, 2048, PrefetchGlobalRead=1).get("Valid")
    out = capsys.readouterr().out
    for t in "AB":
        assert "fp6 MXS%s scale loads (1024 B) are not whole 32-row groups (2048 B)" % t in out
