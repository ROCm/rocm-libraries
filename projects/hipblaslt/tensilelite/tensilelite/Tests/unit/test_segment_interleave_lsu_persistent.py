# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDSSegmentInterleave with LocalSplitU>1 in persistent StaticGrid kernels on gfx1250.

DataParallel and StreamK kernels take the layouts of the non-persistent kernel. What a
persistent kernel adds is checked here on derived solutions and emitted assembly:

- every tile rebuilds the TDM component bases and each LSU group's read addresses;
- the LocalSplitU reduction scratch and the epilogue vectors start at LDS offset 0, over
  the interleaved components, so their use has to be ordered: last local read, reduction,
  vectors, tile-end barrier, next tile's first TDM load;
- StreamK reduces before it branches to the partial-tile store or the fixup;
- a kernel that keeps its tail loop resets every LDS pointer to the first buffer;
- interleave adds no SGPR unless the buffers are paired, which adds the swap masks.
"""

import importlib
import re

import pytest

from tensilelite.SolutionStructs.segment_interleave import (
    _footprint, _tensor_footprint, paired_buffer_layout_reason)
from test_segment_interleave_lsu import (
    _BF16, _LSU_CONFIGS, _MX_CONFIGS, _MXF8, _emit_read_addresses, _interleaved_address,
    _unpadded)
from test_segment_interleave_policy import _lds_configuration, derive  # noqa: F401
from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401

pytestmark = pytest.mark.unit

_MODES = {
    "DataParallel": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=1),
    "StreamK": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=0),
}
_NAMES = sorted(_LSU_CONFIGS)
_VECTORS = {"UseBias": 1, "BiasDataTypeList": ["s"], "UseScaleAlphaVec": 1}

# MXFP8 StreamK kernels with MIWaveGroup [1,2]/[2,1] and LSU=2 need 110 SGPRs against a
# limit of 106 with interleave off, so they do not generate with it on either.
# test_sgpr_overflow_is_not_caused_by_interleave pins that the two peaks are the same.
_SGPR_OVERFLOW = {("StreamK", name) for name in _MX_CONFIGS if "lsu2" in name}
_GENERATED = [(mode, name) for mode in _MODES for name in _NAMES
              if (mode, name) not in _SGPR_OVERFLOW]
# This one sits at the limit, and the tail loop of a kernel that cannot fold its K tail
# takes it over, again with interleave off as well.
_TAIL_SGPR_OVERFLOW = {("StreamK", "mx_1x1_lsu4")}


def _derive(derive, mode, lsi, name, vectors=False, **extra):
    params = dict(_LSU_CONFIGS[name])
    problemType = dict(params.pop("ProblemType", _BF16))
    if vectors:
        problemType.update(_VECTORS)
    params.update(_MODES.get(mode, {}))
    params.update(extra)
    return derive(lsi, HalfPLR=0, ProblemType=problemType, **params)


def _emit(sol, assembler, **debug):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig(**debug))
    _, source, error = emit_one_kernel(writer, kernel, canonical=False)
    return writer, source.splitlines(), error


def _first(lines, pattern, start=0):
    return next(i for i in range(start, len(lines)) if re.search(pattern, lines[i]))


def _all(lines, pattern):
    return [i for i, line in enumerate(lines) if re.search(pattern, line)]


def _is_paired(sol):
    return bool(sol["LDSSegInterleaveOffsets"].get("pairedBuffers"))


# ---- derivation: forced and auto, both modes ----

@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_forced_interleave_resolves_on(derive, mode, name):
    sol, out = _derive(derive, mode, 1, name)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == mode and sol["WorkAssignment"] == "StaticGrid"
    assert sol["LocalSplitU"] > 1 and sol["NumWaves"] == 4
    assert sol["LDSSegmentInterleave"] == 1 and sol["PrefetchAcrossPersistent"] == 0
    # Persistent MX kernels with shadow init keep separate ping/pong blocks.
    assert _is_paired(sol) is (name.endswith("_paired") and not name.startswith("mx_"))


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_auto_interleave_follows_the_non_persistent_choice(derive, mode, name):
    reference, out = _derive(derive, None, -1, name)
    assert reference["Valid"], out
    sol, out = _derive(derive, mode, -1, name)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == mode
    assert sol["LDSSegmentInterleave"] == reference["LDSSegmentInterleave"]
    # Auto takes the layouts that do not grow LDS.
    assert sol["LDSSegmentInterleave"] == int(name.endswith("_paired"))


@pytest.mark.parametrize("mode", _MODES)
def test_prefetch_across_persistent_stays_rejected(derive, mode):
    # A geometry whose PrefetchAcrossPersistent kernel is valid without interleave.
    overrides = dict(PrefetchAcrossPersistent=1, DepthU=64)
    base, out = _derive(derive, mode, 0, "1x2_lsu2", **overrides)
    assert base["Valid"] and base["PrefetchAcrossPersistent"] == 1, out
    forced, out = _derive(derive, mode, 1, "1x2_lsu2", **overrides)
    assert not forced["Valid"]
    assert "LocalSplitU>1 with PrefetchAcrossPersistent" in out
    auto, out = _derive(derive, mode, -1, "1x2_lsu2", **overrides)
    assert auto["Valid"] and auto["LDSSegmentInterleave"] == 0, out


# ---- layout: the non-persistent layout, and nothing overlapping in one buffer ----

@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_layout_matches_the_non_persistent_kernel(derive, mode, name):
    # ForceDisableShadowInit lets a persistent MX kernel pair, as the non-persistent one does.
    extra = dict(ForceDisableShadowInit=True) if name.startswith("mx_") else {}
    reference, out = _derive(derive, None, 1, name, **extra)
    assert reference["Valid"], out
    sol, out = _derive(derive, mode, 1, name, **extra)
    assert sol["Valid"], out
    assert _is_paired(sol) is _is_paired(reference)
    assert _lds_configuration(sol) == _lds_configuration(reference)
    for key in ("LocalSplitUReuseLDS", "LdsOffsetLSU", "LdsOffsetBias", "LdsNumBytes"):
        assert sol[key] == reference[key], key


def _component_regions(sol):
    """(start, end, name) of every A/B component and scale block, in both buffers."""
    state, o = dict(sol._state), sol["LDSSegInterleaveOffsets"]
    regions = []
    for tc in ("A", "B", "MXSA", "MXSB"):
        if tc in ("A", "B"):
            whole = o.get("aBaseline" if tc == "A" else "bBaseline", False)
            size = _tensor_footprint(state, tc) if whole else _footprint(state, tc)
            components = 1 if whole else 2
        elif "ldsBase" + tc in o:
            size, components = int(sol["LdsNumElementsAligned" + tc]), 1
        else:
            continue
        for comp in range(components):
            for buffer in (0, 1):
                start = (o.get("ldsBase" + tc, sol["LdsOffsetA"]) + comp * o["writeStrideBytes"]
                         + buffer * sol["LdsOffsetA_Blk"])
                regions.append((start, start + size, "%s%d buffer %d" % (tc, comp, buffer)))
    return sorted(regions)


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_lds_regions_fit_and_components_do_not_overlap(derive, mode, name, vectors):
    sol, out = _derive(derive, mode, 1, name, vectors=vectors)
    assert sol["Valid"], out
    o = sol["LDSSegInterleaveOffsets"]
    if o.get("pairedBuffers"):
        assert paired_buffer_layout_reason(dict(sol._state), o) is None
    else:
        regions = _component_regions(sol)
        for left, right in zip(regions, regions[1:]):
            assert left[1] <= right[0], (left, right)
        assert regions[-1][1] <= sol["LdsNumBytes"]
    # The reduction scratch and the epilogue vectors start at LDS 0 and reuse the component
    # storage in turn (test_reduction_and_vectors_take_lds_in_turn); both fit the allocation.
    reduction = (sol["LocalSplitU"] * sol["MacroTile0"] * sol["MacroTile1"]
                 * int(sol["ProblemType"]["ComputeDataType"].numBytes()))
    assert sol["LocalSplitUReuseLDS"] == 1 and sol["LdsOffsetLSU"] == 0
    assert reduction <= sol["LdsNumBytes"] <= sol["MaxLDS"]
    assert sol["_PersistentVectorEpilogueLds"] is vectors
    assert sol["LdsOffsetBias"] == 0 and not sol["_SeparateEpilogueLds"]


# ---- read side: every LSU group reads the interleaved element, as rebuilt per tile ----

@pytest.mark.parametrize("mode,name", _GENERATED)
def test_local_reads_hit_the_interleaved_element(derive, assembler, monkeypatch, mode, name):
    base, out = _derive(derive, mode, 0, name)
    assert base["Valid"] and base["LDSSegmentInterleave"] == 0, out
    sol, out = _derive(derive, mode, 1, name)
    assert sol["Valid"] and sol["LDSSegmentInterleave"] == 1, out

    baseReads = _emit_read_addresses(base, assembler, monkeypatch)
    monkeypatch.undo()
    # _run_lanes starts from the lane id alone, so an address that depended on the previous
    # tile's register contents would not evaluate.
    reads = _emit_read_addresses(sol, assembler, monkeypatch)
    monkeypatch.undo()
    assert reads and len(reads) == len(baseReads)
    for (tc, dest, lanes), (baseTc, baseDest, baseLanes) in zip(reads, baseReads):
        assert (tc, dest) == (baseTc, baseDest)
        assert lanes == [_interleaved_address(base, sol, tc, a) for a in baseLanes], (tc, dest)
    # LSU groups differ by their K slice.
    waves = sol["MIWaveGroup"][0] * sol["MIWaveGroup"][1]
    kSlice = sol["DepthU"] // sol["LocalSplitU"] * int(sol["ProblemType"]["DataType"].numBytes())
    tc, _, lanes = baseReads[0]
    first, other = (_unpadded(base, tc, lanes[w * 32] - base["LdsOffset%s" % tc]) for w in (0, waves))
    assert other - first == kSlice

    # Same parameters, non-persistent: identical addresses wherever the layouts are the same.
    reference, out = _derive(derive, None, 1, name)
    assert reference["Valid"], out
    if _lds_configuration(reference) == _lds_configuration(sol):
        assert reads == _emit_read_addresses(reference, assembler, monkeypatch)
    else:
        assert name.startswith("mx_") and _is_paired(reference) and not _is_paired(sol)


@pytest.mark.parametrize("mode,name", [case for case in _GENERATED if case[1] in _MX_CONFIGS])
def test_mx_scale_reads_keep_their_offset_from_the_scale_base(derive, assembler, monkeypatch,
                                                              mode, name):
    base, out = _derive(derive, mode, 0, name)
    assert base["Valid"], out
    sol, out = _derive(derive, mode, 1, name)
    assert sol["Valid"] and sol["LDSSegmentInterleave"] == 1, out
    scales = ("MXSA", "MXSB")
    baseReads = _emit_read_addresses(base, assembler, monkeypatch, scales)
    monkeypatch.undo()
    reads = _emit_read_addresses(sol, assembler, monkeypatch, scales)
    assert {tc for tc, _, _ in reads} == set(scales) and len(reads) == len(baseReads)
    o = sol["LDSSegInterleaveOffsets"]
    for (tc, dest, lanes), (baseTc, baseDest, baseLanes) in zip(reads, baseReads):
        assert (tc, dest) == (baseTc, baseDest)
        assert ([a - o["ldsBase" + tc] for a in lanes]
                == [a - base["LdsOffset" + tc] for a in baseLanes]), (tc, dest)


# ---- write side: the TDM component bases ----

def _tdm_component_addresses(sol, assembler, monkeypatch):
    """{tensor: [LDS address of component 0, component 1]} from the emitted TDM base code."""
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    recorded = {}
    original = KernelWriterAssembly.tdmWaveLdsAddr

    def record(self, kernel, tc, numComp, pieceBytes, ldsConstOffset, blockSize, padSize,
               offsetIdx, tmpIdx):
        module = original(self, kernel, tc, numComp, pieceBytes, ldsConstOffset, blockSize,
                          padSize, offsetIdx, tmpIdx)
        recorded.setdefault(tc, (numComp, "s%u" % offsetIdx, str(module)))
        return module

    monkeypatch.setattr(KernelWriterAssembly, "tdmWaveLdsAddr", record)
    _, _, error = _emit(sol, assembler)
    monkeypatch.undo()
    assert error == 0
    ops = {"s_mul_i32": lambda a, b: a * b, "s_add_u32": lambda a, b: a + b,
           "s_lshr_b32": lambda a, b: a >> b, "s_and_b32": lambda a, b: a & b}
    addresses = {}
    for tc, (numComp, offsetReg, text) in recorded.items():
        addresses[tc] = []
        for component in range(numComp):
            registers = {offsetReg: component}
            for line in text.splitlines():
                code = line.partition("//")[0].strip()
                if not code or code.startswith("/*"):
                    continue
                op, dst, *args = code.replace(",", " ").split()
                assert op in ops, line
                registers[dst] = ops[op](*(registers[a] if a in registers else int(a, 0)
                                           for a in args))
            addresses[tc].append(registers[offsetReg])
    return addresses


@pytest.mark.parametrize("mode,name", _GENERATED)
def test_tdm_writes_each_component_where_the_reads_expect_it(derive, assembler, monkeypatch,
                                                             mode, name):
    sol, out = _derive(derive, mode, 1, name)
    assert sol["Valid"], out
    o = sol["LDSSegInterleaveOffsets"]
    written = _tdm_component_addresses(sol, assembler, monkeypatch)
    assert {"A", "B"} <= set(written)
    for tc in ("A", "B"):
        base = o.get("ldsBase" + tc, sol["LdsOffset" + tc])
        assert written[tc][0] == base, tc
        if not o.get("aBaseline" if tc == "A" else "bBaseline"):
            assert written[tc] == [base, base + o["writeStrideBytes"]], tc
    for tc in ("MXSA", "MXSB"):
        if tc in written:
            assert written[tc][0] == o["ldsBase" + tc], tc

    reference, out = _derive(derive, None, 1, name)
    assert reference["Valid"], out
    if _lds_configuration(reference) == _lds_configuration(sol):
        assert written == _tdm_component_addresses(reference, assembler, monkeypatch)


# ---- emitted kernel: per-tile rebuild and LDS hand-offs ----

_LOOP_START = r"^label_PersistentLoopStart:"
_LOOP_CLOSE = r"^label_PersistentLoopClose:"
_MAIN_LOOP = r"^label_openLoopL:"
_TDM_LOAD = r"^tensor_load_to_lds "
_REDUCTION = r"^label_localSplitULocalWriteAndRead:"
_REDUCTION_READ = r"^ds_load_b\d+ .*// r=\d+ i=\d+, from acc\["
_VECTOR_STORE = r"^ds_store_b\d+ .*// store (bias|scaleAlpha)"
_BARRIER = r"^s_barrier_wait "
_DRAIN = r"^s_wait_dscnt 0\b"
_BRANCH = r"^(s_cbranch_\w+|s_branch|s_setpc_b64) "


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
@pytest.mark.parametrize("mode,name", _GENERATED)
def test_tile_setup_rebuilds_read_addresses_and_tdm_bases(derive, assembler, mode, name, vectors):
    sol, out = _derive(derive, mode, 1, name, vectors=vectors)
    assert sol["Valid"], out
    _, lines, error = _emit(sol, assembler)
    assert error == 0
    start, mainLoop, close = (_first(lines, p) for p in (_LOOP_START, _MAIN_LOOP, _LOOP_CLOSE))
    assert start < mainLoop < close
    o = sol["LDSSegInterleaveOffsets"]
    rebuilds = {
        "A read base": r"LocalReadAddrA\+0.*  \+= LdsOffsetA \(lower\)"
                       if o.get("ldsBaseA", sol["LdsOffsetA"]) else None,
        "B read base": r"LocalReadAddrB\+0.*  \+= LdsOffsetB \(lower\)"
                       if o.get("ldsBaseB", sol["LdsOffsetB"]) else None,
        # With MIWaveGroup [1,1] the component jump is a read immediate, not an address term.
        "component jump": r"// seg interleave" if sol["MIWaveGroup"] != [1, 1] else None,
        "TDM base": r"// ldsOffset = woffset \+ ldsConstOffset",
    }
    if _is_paired(sol):
        rebuilds["paired swap mask"] = r"// Per-wave paired TDM buffer swap mask"
    for what, pattern in rebuilds.items():
        if pattern is None:
            continue
        sites = _all(lines, pattern)
        assert sites, what
        # Set between the tile start and the main loop: once per tile, never before the loop.
        assert all(start < site < mainLoop for site in sites), (what, sites)
    # No TDM load of the tile is issued before its bases are rebuilt.
    assert _first(lines, _TDM_LOAD, start) > max(_all(lines, rebuilds["TDM base"]))


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
@pytest.mark.parametrize("mode,name", _GENERATED)
def test_reduction_and_vectors_take_lds_in_turn(derive, assembler, mode, name, vectors):
    sol, out = _derive(derive, mode, 1, name, vectors=vectors)
    assert sol["Valid"], out
    _, lines, error = _emit(sol, assembler)
    assert error == 0
    start, close = _first(lines, _LOOP_START), _first(lines, _LOOP_CLOSE)
    reduction = _first(lines, _REDUCTION)
    reads = _all(lines, _REDUCTION_READ)
    assert start < reduction < reads[0] and reads[-1] < close

    # Compute hands LDS to the reduction: all waves meet after the tile's last TDM load.
    tileLoads = [i for i in _all(lines, _TDM_LOAD) if start < i < close]
    assert tileLoads and tileLoads[-1] < reduction
    assert re.search(_BARRIER, lines[reduction - 1])
    # The partial sums are stored and drained by every wave before any is read back.
    firstStore = _first(lines, r"^ds_store_b\d+ ", reduction)
    assert firstStore < reads[0]
    drains = [i for i in _all(lines, _DRAIN) if firstStore < i < reads[0]]
    assert drains and any(drains[-1] < i < reads[0] for i in _all(lines, _BARRIER))
    reduced = _first(lines, _DRAIN, reads[-1])

    stores = _all(lines, _VECTOR_STORE)
    assert bool(stores) is vectors
    if vectors:
        # The vectors overwrite the reduction scratch after its last read has returned.
        assert reduced < stores[0] and stores[-1] < close
        assert any(reduced < i < stores[0] for i in _all(lines, _BARRIER))

    # The tile ends with every LDS read drained and a barrier, then the next tile's setup.
    tail = lines[close:]
    drain, barrier = _first(tail, _DRAIN), _first(tail, _BARRIER)
    branch = _first(tail, r"// branch to label_PersistentLoopStart")
    assert drain < barrier < branch
    assert not any(re.search(_TDM_LOAD, line) for line in lines[reduction:close + branch])


@pytest.mark.parametrize("name", ["1x2_lsu2", "1x1_lsu4", "mx_2x1_lsu2"])
def test_data_parallel_reduction_and_vectors_share_a_basic_block(derive, assembler, name):
    # No branch separates the reduction from the vector stores in a DataParallel tile, with
    # or without interleave. StinkyTofu aborts on a block that mixes LDS accesses with and
    # without a memory token, so the reduction carries the epilogue token here.
    sol, out = _derive(derive, "DataParallel", 0, name, vectors=True)
    assert sol["Valid"] and sol["_PersistentVectorEpilogueLds"], out
    _, lines, error = _emit(sol, assembler)
    assert error == 0
    reads, stores = _all(lines, _REDUCTION_READ), _all(lines, _VECTOR_STORE)
    assert reads and stores and reads[-1] < stores[0]
    between = lines[reads[-1]:stores[0]]
    assert not any(re.search(_BRANCH, line) or line.startswith("label_") for line in between)


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
@pytest.mark.parametrize("name", [name for mode, name in _GENERATED if mode == "StreamK"])
def test_streamk_reduces_before_partial_store_and_fixup(derive, assembler, name, vectors):
    sol, out = _derive(derive, "StreamK", 1, name, vectors=vectors)
    assert sol["Valid"], out
    _, lines, error = _emit(sol, assembler)
    assert error == 0
    reduction = _first(lines, _REDUCTION)
    reads = _all(lines, _REDUCTION_READ)
    reduced = _first(lines, _DRAIN, reads[-1])
    summationEnd = _first(lines, r"^label_Summation_End")
    assert summationEnd < reduction
    # Nothing between the end of the summation and the reduced values leaves that range.
    local = {line.split(":")[0] for line in lines[summationEnd:reduced] if line.startswith("label_")}
    for line in lines[summationEnd:reduced]:
        if re.search(_BRANCH, line):
            assert set(re.findall(r"label_\w+", line)) <= local and "label_" in line, line
    for label in ("label_SK_Partials", "label_SK_Fixup", "label_SK_Store", "label_GSU"):
        uses = _all(lines, r"\b%s" % label)
        assert uses, label
        assert min(uses) > reduced, label
    # The fixup adds the peers' partials to the registers the reduction left its sums in.
    assert _first(lines, r"^label_SK_Fixup:") < _first(lines, r"^label_SK_Store:")
    assert sol["StreamKAtomic"] == 0


# ---- tail loop: a kernel that cannot fold its K tail resets to the first buffer ----

@pytest.mark.parametrize("mode,name", [c for c in _GENERATED if c not in _TAIL_SGPR_OVERFLOW])
def test_tail_loop_resets_every_lds_pointer(derive, assembler, monkeypatch, mode, name):
    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                        "tailFoldable", lambda state: False)
    asem = 32 if name.startswith("mx_") else 1
    sol, out = _derive(derive, mode, 1, name, AssertSummationElementMultiple=asem)
    assert sol["Valid"] and not sol.get("_TailFolding") and not sol["NoTailLoop"], out
    reads = _emit_read_addresses(sol, assembler, monkeypatch)
    monkeypatch.undo()
    writer, lines, error = _emit(sol, assembler)
    assert error == 0
    start, close = _first(lines, _LOOP_START), _first(lines, _LOOP_CLOSE)
    mainLoopEnd = _first(lines, r"^label_LoopEndL:")
    reduction = _first(lines, _REDUCTION)

    def inTail(pattern):
        sites = [i for i in _all(lines, pattern) if mainLoopEnd < i < reduction]
        assert sites, pattern
        return sites

    o = sol["LDSSegInterleaveOffsets"]
    block = sol["LdsOffsetA_Blk"]
    if o.get("pairedBuffers"):
        # Ping is the lower address of each pair: min(address, address ^ mask).
        for site in inTail(r"^s_min_u32 s\[sgprtdm"):
            assert re.search(r"^s_xor_b32 .*s\[sgprPairedTDM(Scale)?Swap\]", lines[site - 1])
        for tc in "AB":
            inTail(r"^v_min_i32 v\[vgprLocalReadAddr%s\b.*// Set LRA to first buffer offset" % tc)
    else:
        # Unpaired buffers are `block` apart. The resets tell the buffers apart by comparing
        # with `block` (TDM bases) or by masking with block - 1 (read addresses), so every
        # component, read or written, has to lie inside the first block.
        for tc in "AB":
            if sol["StoreSwapAddr"]:
                inTail(r"^v_min_i32 v\[vgprLocalReadAddr%s\b.*// Set LRA to first buffer offset" % tc)
            else:
                assert block & (block - 1) == 0
                inTail(r"^v_and_b32 v\[vgprLocalReadAddr%s\b.*, 0x%x, .*// reset Red,Blk -> Red"
                       % (tc, block - 1))
        for site in inTail(r"^s_sub_u32 s\[sgprtdm\w+\+1\], s\[sgprtdm\w+\+1\], %u\b" % block):
            assert re.search(r"^s_cbranch_scc1 ", lines[site - 1])
            assert re.search(r"^s_cmp_lt_u32 s\[sgprtdm\w+\+1\], %u\b" % block, lines[site - 2])
        assert all(0 <= address < block for _, _, lanes in reads for address in lanes)
        for tc in "AB":
            whole = o.get("aBaseline" if tc == "A" else "bBaseline", False)
            state = dict(sol._state)
            end = (o.get("ldsBase" + tc, sol["LdsOffsetA"])
                   + (_tensor_footprint(state, tc) if whole
                      else o["writeStrideBytes"] + _footprint(state, tc)))
            assert end <= block, tc
    assert start < mainLoopEnd < reduction < close


@pytest.mark.parametrize("mode,name", sorted(_TAIL_SGPR_OVERFLOW))
def test_tail_loop_sgpr_overflow_is_not_caused_by_interleave(derive, assembler, monkeypatch,
                                                             mode, name):
    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                        "tailFoldable", lambda state: False)
    peaks = {}
    for lsi in (0, 1):
        sol, out = _derive(derive, mode, lsi, name, AssertSummationElementMultiple=32)
        assert sol["Valid"] and sol["LDSSegmentInterleave"] == lsi and not sol["NoTailLoop"], out
        writer, _, error = _emit(sol, assembler)
        assert error != 0 and writer.states.overflowedResources == 2
        forced, _, _ = _emit(sol, assembler, forceGenerateKernel=True)
        peaks[lsi] = forced.sgprPool.size()
    assert peaks[1] == peaks[0] > forced.states.regCaps["MaxSgpr"]


# ---- SGPR budget ----

@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
@pytest.mark.parametrize("mode,name", _GENERATED)
def test_sgpr_peak_stays_within_the_limit(derive, assembler, record_property, mode, name, vectors):
    base, out = _derive(derive, mode, 0, name, vectors=vectors)
    assert base["Valid"], out
    sol, out = _derive(derive, mode, 1, name, vectors=vectors)
    assert sol["Valid"], out
    baseWriter, _, error = _emit(base, assembler)
    assert error == 0
    writer, _, error = _emit(sol, assembler)
    assert error == 0 and writer.states.overflowedResources == 0
    peak, limit = writer.sgprPool.size(), writer.states.regCaps["MaxSgpr"]
    record_property("sgpr_peak", peak)
    record_property("sgpr_headroom", limit - peak)
    print("SGPR peak %s %s%s: %u of %u (interleave off: %u)"
          % (mode, name, " vectors" if vectors else "", peak, limit, baseWriter.sgprPool.size()))
    assert peak <= limit
    # Interleave itself needs no SGPR; only the paired swap masks can raise the peak.
    assert 0 <= peak - baseWriter.sgprPool.size() <= (2 if _is_paired(sol) else 0)


@pytest.mark.parametrize("mode,name", sorted(_SGPR_OVERFLOW))
def test_sgpr_overflow_is_not_caused_by_interleave(derive, assembler, record_property, mode, name):
    peaks = {}
    for lsi in (0, 1):
        sol, out = _derive(derive, mode, lsi, name)
        assert sol["Valid"] and sol["LDSSegmentInterleave"] == lsi, out
        writer, _, error = _emit(sol, assembler)
        # Generation refuses the kernel instead of emitting one with too few registers.
        assert error != 0 and writer.states.overflowedResources == 2
        forced, _, _ = _emit(sol, assembler, forceGenerateKernel=True)
        peaks[lsi] = forced.sgprPool.size()
        assert peaks[lsi] > forced.states.regCaps["MaxSgpr"]
    record_property("sgpr_peak", peaks[1])
    print("SGPR peak %s %s: %u with interleave, %u without" % (mode, name, peaks[1], peaks[0]))
    assert peaks[1] == peaks[0]


# ---- A and B segment rotation ([1,2] and [2,1] with LSU=2) ----

_MI_1X2 = [16, 16, 128, 1, 1, 8, 4, 1, 2]
_MI_2X1 = [16, 16, 128, 1, 1, 8, 4, 2, 1]
# name: (mi, VectorWidthA, VectorWidthB, LDSSegmentARotate, LDSSegmentBRotate, ProblemType)
_ROTATE_CONFIGS = {
    "a_only": (_MI_1X2, 4, 4, 1, 0, {}),
    "a_and_b": (_MI_1X2, 4, 1, 1, 1, {}),
    "b_only": (_MI_1X2, 4, 1, 0, 1, {}),
    "b_only_2x1": (_MI_2X1, 8, 1, 0, 1, {}),
    "a_only_odd": ([16, 16, 128, 1, 1, 10, 4, 1, 2], 2, 4, 1, 0, {}),
    "b_only_odd": ([16, 16, 128, 1, 1, 8, 5, 1, 2], 4, 1, 0, 1, {}),
    "mx_a_only": (_MI_1X2, 4, 4, 1, 0, _MXF8),
    "mx_a_and_b": (_MI_1X2, 4, 1, 1, 1, _MXF8),
    "mx_b_only_2x1": (_MI_2X1, 8, 1, 0, 1, _MXF8),
}
_ROTATE_NAMES = sorted(_ROTATE_CONFIGS)
_ROTATE_SETUP = r"-rotate: pair = wave id & 1|-rotate: wn = |-rotate: pair 1 reads"
_ROTATE_UNSWAP = r"-rotate: SIMD pair 1 \(odd wave\)\?"


# StreamK MX kernels with shadow init that do not generate: [2,1] needs 110 SGPRs with
# rotation and interleave off as well, and [1,2] A+B rotation's two delta SGPRs take a
# kernel at the limit of 106 to 108. Without shadow init both fit, so the MX cases here
# disable it, as the rotate GPU configs do (test_streamk_mx_rotation_sgpr_overflow).
_ROTATE_SGPR_OVERFLOW = ["mx_a_and_b", "mx_b_only_2x1"]


def _derive_rotate(derive, mode, name, **extra):
    mi, vwa, vwb, rotateA, rotateB, problemType = _ROTATE_CONFIGS[name]
    params = dict(mi=mi, WorkGroup=[16, 16, 2], VectorWidthA=vwa, VectorWidthB=vwb,
                  LDSSegmentARotate=rotateA, LDSSegmentBRotate=rotateB,
                  ProblemType=dict(problemType))
    if problemType:
        params["ForceDisableShadowInit"] = True
    params.update(_MODES.get(mode, {}))
    params.update(extra)
    return derive(1, HalfPLR=0, **params)


@pytest.mark.parametrize("name", _ROTATE_NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_rotation_resolves_with_the_non_persistent_layout(derive, mode, name):
    reference, out = _derive_rotate(derive, None, name)
    assert reference["Valid"], out
    sol, out = _derive_rotate(derive, mode, name)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == mode and sol["LocalSplitU"] == 2
    _, _, _, rotateA, rotateB, _ = _ROTATE_CONFIGS[name]
    assert (sol["LDSSegmentARotate"], sol["LDSSegmentBRotate"]) == (rotateA, rotateB)
    assert _lds_configuration(sol) == _lds_configuration(reference)


@pytest.mark.parametrize("mode", _MODES)
def test_auto_rotation_follows_the_non_persistent_choice(derive, mode):
    auto = dict(VectorWidthA=-1, VectorWidthB=-1, LDSSegmentARotate=-1, LDSSegmentBRotate=-1)
    reference, out = _derive_rotate(derive, None, "a_only", **auto)
    assert reference["Valid"], out
    sol, out = _derive_rotate(derive, mode, "a_only", **auto)
    assert sol["Valid"], out
    for key in ("LDSSegmentARotate", "LDSSegmentBRotate", "VectorWidthA", "VectorWidthB"):
        assert sol[key] == reference[key], key
    assert (sol["LDSSegmentARotate"], sol["LDSSegmentBRotate"]) == (1, 0)


@pytest.mark.parametrize("mode", _MODES)
def test_rotation_with_prefetch_across_persistent_stays_rejected(derive, mode):
    sol, out = _derive_rotate(derive, mode, "a_only", PrefetchAcrossPersistent=1)
    assert not sol["Valid"]
    assert "LocalSplitU>1 with PrefetchAcrossPersistent" in out


@pytest.mark.parametrize("name", _ROTATE_NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_rotated_reads_match_the_non_persistent_kernel(derive, assembler, monkeypatch, mode, name):
    reference, out = _derive_rotate(derive, None, name)
    assert reference["Valid"], out
    sol, out = _derive_rotate(derive, mode, name)
    assert sol["Valid"], out
    tensors = ("A", "B", "MXSA", "MXSB") if name.startswith("mx_") else ("A", "B")
    # The lanes run the tile's read-address setup, rotate deltas and pair offsets included.
    reads = _emit_read_addresses(sol, assembler, monkeypatch, tensors)
    monkeypatch.undo()
    assert reads == _emit_read_addresses(reference, assembler, monkeypatch, tensors)


@pytest.mark.parametrize("name", _ROTATE_NAMES)
@pytest.mark.parametrize("mode", _MODES)
def test_tile_rebuilds_rotation_and_unswaps_before_the_reduction(derive, assembler, record_property,
                                                                 mode, name):
    sol, out = _derive_rotate(derive, mode, name)
    assert sol["Valid"], out
    writer, lines, error = _emit(sol, assembler)
    assert error == 0 and writer.states.overflowedResources == 0
    record_property("sgpr_peak", writer.sgprPool.size())
    start, mainLoop, close = (_first(lines, p) for p in (_LOOP_START, _MAIN_LOOP, _LOOP_CLOSE))
    # The rotate deltas and the pair offsets are recomputed in every tile, with the read
    # addresses, and nowhere else.
    setup = _all(lines, _ROTATE_SETUP)
    assert setup and all(start < i < mainLoop for i in setup), setup
    # Odd waves swap their accumulators back at the end of the summation, after the tile has
    # set the wave parity they test, and before the LocalSplitU reduction reads them.
    unswap, = _all(lines, _ROTATE_UNSWAP)
    summationEnd = _first(lines, r"^label_Summation_End")
    reduction = _first(lines, _REDUCTION)
    assert summationEnd < unswap < reduction < close
    parity = _all(lines, r"// odd wave: ArgType bit 8 = 1|re-init WaveIdx for persistent loop")
    assert any(start <= i < unswap for i in parity)
    if mode == "StreamK":
        for label in ("label_SK_Fixup", "label_SK_Store"):
            assert _first(lines, r"^%s:" % label) > reduction, label


@pytest.mark.parametrize("name", _ROTATE_SGPR_OVERFLOW)
def test_streamk_mx_rotation_sgpr_overflow(derive, assembler, record_property, name):
    peaks = {}
    for rotate in (False, True):
        extra = dict(ForceDisableShadowInit=False)
        if not rotate:
            extra.update(LDSSegmentInterleave=0, LDSSegmentARotate=0, LDSSegmentBRotate=0)
        sol, out = _derive_rotate(derive, "StreamK", name, **extra)
        assert sol["Valid"], out
        assert bool(sol["LDSSegmentARotate"] or sol["LDSSegmentBRotate"]) is rotate
        writer, _, error = _emit(sol, assembler)
        forced, _, _ = _emit(sol, assembler, forceGenerateKernel=True)
        peaks[rotate] = forced.sgprPool.size()
        limit = forced.states.regCaps["MaxSgpr"]
        if rotate:
            # Generation refuses the kernel instead of emitting one with too few registers.
            assert error != 0 and writer.states.overflowedResources == 2
            assert peaks[rotate] > limit
    record_property("sgpr_peak", peaks[True])
    print("SGPR peak StreamK %s shadow init: %u rotated, %u with interleave off"
          % (name, peaks[True], peaks[False]))
    # At most one delta SGPR per rotated operand.
    assert 0 <= peaks[True] - peaks[False] <= 2
