# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Choose LDS layouts that reduce segment conflicts on gfx1250.

LDS has five 64 KiB segments and two read ports, one per SIMD pair. The ports
conflict when they read the same segment in a cycle. Interleaving separates
parts of an operand across segments to reduce these conflicts.

A0/A1 and B0/B1 denote parts of matrix data (components). Ping/pong denote the
two buffer copies of that data. All sizes and placement checks include padding.

Without TDMSplit: component order
--------------------------------
The ordinary order in one buffer is [A0][A1][B0][B1]. Interleaving uses:

  MIWaveGroup  Required vector width   Component order
  [2,2]        WaveTileA % VWA == 0    [A0][B0][A1][B1], if B reads fit each component
                                       [A0][B whole][A1], if B reads cross components
  [4,1]        VWA == WaveTileA        [A0][B whole][A1]
  [1,4]        VWB == WaveTileB        [B0][A whole][B1]

For [2,2], mode 1 and auto can select _WaveTileContiguousA (one M half per wave)
when VWA < WaveTileA. Mode 2 uses _WaveTileContiguousB (one N half per wave)
and requires VWB < WaveTileB and one or an even number of A vector groups.

For [2,2], B stays whole when splitting it would make a read cross a component
boundary; an odd WaveTileB can cause this. For [4,1]/[1,4], only the operand
spanning four waves is separated. The whole operand keeps its ordinary addressing.

Without TDMSplit: spacing and buffer copies
------------------------------------------
The component sizes and LDS base determine which of two layouts applies:

  Needs a gap to reach another segment ("aligned"):
    Insert a gap before component 1 to reach a 64 KiB boundary. Buffers are
    paired with WTCA or WTCB. Otherwise ping/pong remain separate.

  Packed order already reaches another segment ("tight"):
    Place each group's ping/pong copies together:
      split A/B: [A0 pair][B0 pair][gap if needed][A1 pair][B1 pair]
      B whole:   [A0 pair][B pair] [gap if needed][A1 pair]
      A whole:   [B0 pair][A pair] [gap if needed][B1 pair]
    Each pair is [ping][pong]. Recalculate spacing so A0/A1 (and split B0/B1)
    occupy disjoint segments in each phase: ping versus ping, pong versus pong.
    Different operands or phases may share segments.

For example, with [2,2] and split B, the first component spans fA + fB plus
MXSA0's slot when MXSA is M-split. The footprints include internal padding.
Insert a gap before A1 only if that complete span leaves A1 in A0's segment
(aligned). Otherwise the one-buffer order needs no gap (tight).
Pairing can still add gaps; "tight" describes the one-buffer order, not the final
ping/pong allocation. See paired_buffer_reason() for supported buffering settings.
StreamK and Persistent DataParallel, with or without prefetching across persistent
tiles, use paired placement when supported and keep separate ping/pong blocks
otherwise. Persistent MX kernels with shadow init keep separate blocks to avoid extra
SGPRs (see persistent_keeps_unpaired()).
WTCA and WTCB require paired buffers. Auto falls back to mode 0 if WTCA cannot pair.

Without MXSA M splitting, buffer placement for both MX scales is:
  With supported pairing:
    [all paired A/B data][MXSA ping][MXSA pong][MXSB ping][MXSB pong]
  Without pairing:
    ping: [interleaved A/B data][MXSA][MXSB]
    pong: [interleaved A/B data][MXSA][MXSB]

MXSA M splitting is optional for [2,2] InMemorySwizzle layouts. It requires two
TDM components and an M-half TDM row size divisible by 128 bytes. The halves
occupy separate segments, each with all K scale groups, after their B component
(or A when B stays whole). Keeping MXSA whole does not disable A/B interleave.

Paired layouts preserve 256-byte alignment for every group. Auto compares the complete
split candidate with the ordinary layout's LDS reservation and falls back to
ordinary placement if the candidate needs more LDS.

With TDMSplit
-------------
Ping/pong remain separate blocks. The diagrams below show the read groups for
one buffer; | separates groups placed in different LDS segments. They show only
the operand being separated, omitting the other operand and any spacing gaps.

  [2,2], VWA == WaveTileA:
    [A0]                         | [A1]
    B is split or kept whole according to the B-read condition above.

  [2,2], VWA == WaveTileA/2 (portSplitA):
    Name four consecutive slices along A's M dimension A00, A01, A10, A11:
      Matrix order: [A00][A01][A10][A11]
      LDS order:    [A00][A10]      | [A01][A11]
    A00/A01 form the first half of A; A10/A11 form the second half. TDMSplit
    loads both halves, placing A00 with A10 and A01 with A11. The names label
    matrix slices, not waves or ping/pong buffers. B placement is omitted here.

  [4,1], VWA == WaveTileA (portSplitA):
      Matrix order: [A00][A01][A10][A11]
      Read by:       W0   W1   W2   W3
      LDS order:    [A00][A10]      | [A01][A11]
      Read by:       W0   W2       |  W1   W3
    Each wave reads one slice. Even waves read the left group through one port;
    odd waves read the right group through the other port.

  [4,1], VWA == WaveTileA/2 (componentSplit):
      Matrix order: [A00][A01][A10][A11]
      Read by:      W0/W1 W2/W3 W0/W1 W2/W3
      LDS order:    [A00][A10]      | [A01][A11]
      Read by:         W0/W1       |    W2/W3
    W0/W1 each read a different portion of A00 and A10; W2/W3 each read a
    different portion of A01 and A11. The data order is the same as above, but
    the smaller vector width changes which waves read it. Each group now serves
    both read ports: W0/W2 use one port, W1/W3 the other.

For [1,4], use the last two diagrams with A replaced by B, VWA by VWB, and
WaveTileA by WaveTileB; portSplitA becomes portSplitB. W0-W3 are the four waves.
With TDMSplit, only the full and half WaveTile widths above are supported.

LocalSplitU
-----------
LocalSplitU waves read their own K slice of the same [MT x DepthU] tile, and TDM
still loads one component per wave pair, so the layouts above apply unchanged to
4-wave kernels. The wave id is (M/N position) + lsu_id * MIWaveGroup[0]*[1]:

  MIWaveGroup  LSU  Read port = wave & 1     Component order
  [2,1]        2    A component              [A0][B whole][A1]   (as [4,1])
  [1,2]        2    B component              [B0][A whole][B1]   (as [1,4])
  [1,1]        4    LSU id parity            [A0][B0][A1][B1]

With [1,1] every wave reads all of A and B, so neither operand has a per-wave
component; vIdx group v reads component v * nV // 2 through the read immediate
(MIWaveTile/VectorWidth must be even). MX scales stay whole after the A/B
components, as for LocalSplitU=1 [4,1]/[1,4]; each LSU group reads its K slice
from the relocated scale base. TDMSplit and swizzled TDM are not supported with
LocalSplitU>1.

Persistent DataParallel and StreamK kernels with StaticGrid work assignment take
the same layouts. Every tile rebuilds the TDM component bases, the paired swap
masks and each LSU group's read addresses from the tile-start values, so nothing
carries over from the previous tile's buffer swaps. The LocalSplitU reduction
scratch and the epilogue vectors start at LDS offset 0, over the components, as
in the non-persistent kernel: the reduction starts after the tile's last local
read, the vectors are stored after the reduction's last read, and the tile-end
barrier precedes the next tile's first TDM load. StreamK reduces before it
branches to the partial-tile store or the fixup. A and B segment rotation
([1,2] and [2,1] with LocalSplitU=2) carries over as well: the tile setup
recomputes the rotate deltas and the pair offsets with the read addresses, the
wave parity is set again in every tile, and the accumulators are swapped back at
the end of the summation, before the reduction, so the reduction, the StreamK
partials and the fixup see the unrotated order. PrefetchAcrossPersistent keeps
the next tile's components live through the epilogue, so the scratch has to sit
clear of the interleaved components; that placement is not validated, so the
combination is rejected. DynamicWorkQueue and Hybrid assignment are not supported.
"""

from ..Components.TDMFuse import tdmWaveComponents
from ..Components import TDMSplit
from ..ExecutionPolicy import hasStaticAssignment, isPersistent

# gfx1250 LDS segment size (5 x 64 KiB segments).
SEG = 65536

def num_components(state):
    """Interleaved LDS components per operand: TDM loads one per wave pair."""
    return state["NumWaves"] // 2

def _bpe(state, tc):
    # Float, not int -- fp4 is 0.5 B/elem; callers int() the byte counts.
    pt = state["ProblemType"]
    return pt.get("MacDataType%s" % tc, pt["DataType"]).numBytes()

def _pad(x, blk, padElems, bpe):
    if blk == 0 or padElems == 0:
        return 0
    return int((x // blk) * padElems * bpe)

def _data_bytes(state, tc):
    numComp = num_components(state)
    mt = state["MacroTile0"] if tc == "A" else state["MacroTile1"]
    return int((mt // numComp) * state["DepthU"] * _bpe(state, tc))

def _footprint(state, tc):
    d = _data_bytes(state, tc)
    blk = state["LdsBlockSizePerPad%s" % tc]
    padElems = state["LdsPad%s" % tc]
    return d + _pad(d, blk, padElems, _bpe(state, tc))

def _tensor_footprint(state, tc):
    """Full baseline span, whose padding phase does not reset per component."""
    mt = state["MacroTile0"] if tc == "A" else state["MacroTile1"]
    d = int(mt * state["DepthU"] * _bpe(state, tc))
    blk = state["LdsBlockSizePerPad%s" % tc]
    padElems = state["LdsPad%s" % tc]
    return d + _pad(d, blk, padElems, _bpe(state, tc))

def _mx_scale_bases(state, mxsaStart):
    """MX scale-block LDS bases, placed after the interleaved A/B region. Returns
    (ldsBaseMXSA, ldsBaseMXSB, end)."""
    pt = state["ProblemType"]
    hasA = bool(pt.get("MXBlockA")) and not state.get("DirectToVgprMXSA")
    hasB = bool(pt.get("MXBlockB")) and not state.get("DirectToVgprMXSB")
    if not (hasA or hasB):
        return None, None, mxsaStart
    baseA = mxsaStart
    szA = int(state.get("LdsNumElementsAlignedMXSA", 0)) if hasA else 0
    baseB = baseA + szA
    szB = int(state.get("LdsNumElementsAlignedMXSB", 0)) if hasB else 0
    return (baseA if hasA else None), (baseB if hasB else None), baseB + szB


def _mxsa_half_layout(state, paired=False):
    """Size the MXSA M halves before placing any A/B components."""
    pt = state["ProblemType"]
    if (state.get("MIWaveGroup") != [2, 2] or state.get("NumWaves") != 4
            or state.get("LDSSegmentInterleave", -1) == 0
            or not pt.get("MXBlockA") or pt.get("MXBlockFreeA", 1) != 1
            or state.get("MXScaleFormat") != "InMemorySwizzle"
            or state.get("TDMFuse") or state.get("TDMSplit")
            or state.get("DirectToVgprMXSA")
            or not (state.get("_WaveTileContiguousA") or _coarse(state, "A"))):
        return None
    # The TDM component IDs must map directly to the two reserved M-half slots.
    if tdmWaveComponents(state, "MXSA")[0] != 2:
        return None
    mxUnit = state["MatrixInstK"] // pt["MXBlockA"]
    halfRowBytes = (state["MacroTile0"] // 2) * mxUnit
    # Keep the ordinary scale layout if the M cut breaks 128-byte alignment.
    if halfRowBytes % 128:
        return None
    rawHalf = state["MacroTile0"] * (state["DepthU"] // pt["MXBlockA"]) // 2
    pad, block = state.get("LdsPadMXSA", 0), state.get("LdsBlockSizePerPadMXSA", 0)
    if pad < 0 or block < 0 or (pad > 0 and (block == 0 or rawHalf % block)):
        return None
    footprint = rawHalf + (rawHalf // block * pad if block else 0)
    if footprint <= 0:
        return None
    # Each new slot is aligned independently of the ordinary full MXSA buffer.
    slotBytes = _align_paired(footprint) if paired else ((footprint + 15) // 16) * 16
    return dict(mxsSplitA=True, mxsaHalfBytes=slotBytes,
                mxsaHalfFootprintBytes=footprint)


def _component_offsets(state, bWhole, portSplit):
    """Build final one-buffer A/B and scale positions together.

    With MXSA M splitting:
      Split B: [A0 B0 MXSA0] [A1 B1 MXSA1] [MXSB].
      Whole B: [A0 MXSA0 B]  [A1 MXSA1]    [MXSB].
    Otherwise, omit the MXSA0/1 slots and append the whole MXSA after A/B.
    Aligned placement inserts a segment gap before A1 in either case.
    """
    base = state["LdsOffsetA"]
    fA = _footprint(state, "A")
    fB = _tensor_footprint(state, "B") if bWhole else _footprint(state, "B")
    mxsa = _mxsa_half_layout(state)
    if mxsa and ((base + fA) % 16 or (fA + fB) % 16):
        mxsa = None
    half = mxsa["mxsaHalfBytes"] if mxsa else 0
    naturalStride = fA + fB + half
    # Use the complete first component for both selection and placement.
    aligned = (base + naturalStride) // SEG == base // SEG
    stride = _ceil_seg(base + naturalStride) - base if aligned else naturalStride
    offsets = dict(ldsBaseB=base + fA + (half if bWhole else 0),
                   writeStrideBytes=stride, footprintPacked=True)
    if bWhole:
        offsets["bBaseline"] = True
    if portSplit:
        offsets["portSplitA"] = True
    end = base + stride + fA + (0 if bWhole else fB)
    pt = state["ProblemType"]
    if mxsa:
        offsets.update(mxsa, ldsBaseMXSA=base + fA + (0 if bWhole else fB),
                       mxsaStrideBytes=stride)
        end += half
        if state.get("LDSSegmentBRotate"):
            # MXSA can change tight/aligned placement without changing B's DS halves.
            abStride = fA + fB
            abAligned = (base + abStride) // SEG == base // SEG
            offsets["readStrideBytesB"] = _ceil_seg(base + abStride) - base if abAligned else abStride
    elif pt.get("MXBlockA") and not state.get("DirectToVgprMXSA"):
        offsets["ldsBaseMXSA"] = end
        end += int(state.get("LdsNumElementsAlignedMXSA", 0))
    if pt.get("MXBlockB") and not state.get("DirectToVgprMXSB"):
        offsets["ldsBaseMXSB"] = end
        end += int(state.get("LdsNumElementsAlignedMXSB", 0))
    return offsets, end, aligned

def _wactive(state, tc):
    return state["MIWaveGroup"][0] if tc == "A" else state["MIWaveGroup"][1]

def wave_tile_span(state, tc, vectorWidth=None):
    """Free-dimension span of one wave's complete instruction tile, in elements."""
    dim = "M" if tc == "A" else "N"
    vw = state["VectorWidth" + tc] if vectorWidth is None else vectorWidth
    # A rectangular instruction has multiple min(M,N)-wide tiIdx subtiles.
    # All of them belong to the wave, as do its blocks along this operand's axis.
    return state["MatrixInst" + dim] * state.get("MatrixInstB" + dim, 1) * vw

def _coarse(state, tc):
    # coarse = VW == WaveTile (the complete wave tile covers its component). W = waves on this tensor's dim
    # (MIWaveGroup[dim]); for [2,2] W == 2.
    W = _wactive(state, tc)
    mt = state["MacroTile0"] if tc == "A" else state["MacroTile1"]
    return W > 0 and wave_tile_span(state, tc) >= mt // W

def _port_split(state, tc):
    # VW==WaveTile/2 (2 vIdx per port) with TDMSplit. A smaller VW would need a >2-way split.
    # Per operand: the two ports ARE this tensor's two split halves, so a kernel-wide reading
    # gives a one-region tile a within-port stride whenever the OTHER tensor is split.
    if _coarse(state, tc) or TDMSplit.split_of(state, tc)[0] <= 1:
        return False
    idx = 0 if tc == "A" else 1
    vw = state["VectorWidthA"] if tc == "A" else state["VectorWidthB"]
    wt = state["MIWaveTile"][idx]
    return vw > 0 and wt % vw == 0 and wt // vw == 2

def _port_split_a(state):
    return _port_split(state, "A")

def _b_rotate_1xn(state):
    wg = list(state["MIWaveGroup"])
    lsu = state.get("LocalSplitU", 1)
    return (wg == [1, 4] and lsu == 1) or (wg == [1, 2] and lsu == 2)

def _b_rotate_mx1(state):
    wg = list(state["MIWaveGroup"])
    lsu = state.get("LocalSplitU", 1)
    return (wg == [4, 1] and lsu == 1) or (wg == [2, 1] and lsu == 2)

def b_rotate_mid_group(state):
    if not state.get("LDSSegmentBRotate") or not (list(state["MIWaveGroup"]) == [2, 2] or _b_rotate_1xn(state)):
        return 0
    vw, wt = state["VectorWidthB"], state["MIWaveTile"][1]
    if vw <= 0 or wt % vw != 0:
        return 0
    nV = wt // vw
    return nV // 2 if nV % 2 == 1 and nV >= 3 else 0

def b_rotate_mid_half_cols(state):
    return state["MatrixInstN"] * state.get("MatrixInstBN", 1) * state["VectorWidthB"] * state["MIWaveGroup"][1] // 2

def b_rotate_col_bytes(state, cols):
    bpe = _bpe(state, "B")
    blk, pad = state["LdsBlockSizePerPadB"], state["LdsPadB"]
    stride = state.get("_DepthUB", state["DepthU"]) + (pad if blk == 0 else 0)
    x = int(cols * stride * bpe)
    return x + _pad(x, blk, pad, bpe)

def _b_readable(state):
    # True if B can be split across segments and still read correctly: either B covers a full
    # component (coarse), or its per-vIdx column span (vIdxColsB) divides compColsB evenly so no
    # single ds_load straddles the component boundary. WaveTileB=7 -> 112 % 32 != 0 -> False.
    if b_rotate_mid_group(state) or state.get("_bWaveSplit"):
        return True
    if state.get("_WaveTileContiguousB"):
        return True  # Each wave stays inside one N-half, including odd WaveTileB.
    numComp = num_components(state)
    if wave_tile_span(state, "B") >= state["MacroTile1"] // numComp:
        return True
    compColsB = state["MacroTile1"] // numComp
    vIdxColsB = state["MatrixInstN"] * state.get("MatrixInstBN", 1) * state["MIWaveGroup"][1] * state["VectorWidthB"]
    return vIdxColsB > 0 and compColsB % vIdxColsB == 0

def _vidx_cols(state, tc):
    # Columns between consecutive vIdx groups (LocalRead's MIWaveGroupShape).
    return wave_tile_span(state, tc) * _wactive(state, tc)

def _vidx_groups_fit_components(state, tc):
    # Each vIdx group must sit inside one component.
    compCols = (state["MacroTile0"] if tc == "A" else state["MacroTile1"]) // num_components(state)
    vIdxCols = _vidx_cols(state, tc)
    return vIdxCols > 0 and compCols % vIdxCols == 0

def read_immediate_component_reach(state, tc):
    """Last component a wave of split operand `tc` reaches through ds_load immediates.

    LocalRead adds (vCols // compCols) * readStride to each vIdx group (vCols = vIdx *
    MIWaveGroupShape). 0 when the component jump rides the address register instead.
    """
    o = state.get("LDSSegInterleaveOffsets") or {}
    if state.get("LDSSegmentInterleave") not in (1, 2) or not o.get("footprintPacked"):
        return 0
    if o.get("aBaseline" if tc == "A" else "bBaseline") or state.get("_WaveTileContiguous" + tc):
        return 0
    if o.get("portSplit" + tc) or (o.get("componentSplit") and o.get("activeTC") == tc):
        return 0
    idx = 0 if tc == "A" else 1
    vw = state["VectorWidth" + tc]
    numVectors = state["MIWaveTile"][idx] // vw if vw > 0 else 0
    compCols = (state["MacroTile0"] if tc == "A" else state["MacroTile1"]) // num_components(state)
    if numVectors <= 1 or compCols <= 0:
        return 0
    return ((numVectors - 1) * _vidx_cols(state, tc)) // compCols

def _no(reason):
    return {"applicable": False, "aligned": False, "offsets": None,
            "blockSpan": 0, "reason": reason}

def _ceil_seg(x):
    return ((x + SEG - 1) // SEG) * SEG

def _align_paired(x):
    # Preserve the 256-byte LDS bank phase when moving between copies.
    return ((x + 255) // 256) * 256

def aligned_budget_ok(blockSpan, numLdsBlk, naturalOffsetBlk, maxLDS):
    """Return (ok, per-buffer block) for the aligned branch: the block is the next power
    of two >= max(naturalOffsetBlk, blockSpan), valid only if double-buffering it fits MaxLDS."""
    if numLdsBlk != 2:
        return (False, None)
    offsetBlk = max(naturalOffsetBlk, blockSpan)
    if offsetBlk <= 0:
        return (False, None)
    roundup = 1 << (offsetBlk - 1).bit_length()   # next power of two
    if roundup * 2 > maxLDS:
        return (False, None)                      # total = roundup + blockSpan <= roundup*2
    return (True, roundup)

def _evaluate_asymmetric(state):
    # [4,1]/[1,4]: active tensor = the dim>1 one (A for [4,1], B for [1,4]); the other is shared.
    # split the active comps across segments; leave the shared one baseline (aBaseline/bBaseline).
    # numComp stays 2, so the load count is unchanged.
    activeTC = "A" if state["MIWaveGroup"][0] > 1 else "B"
    sharedTC = "B" if activeTC == "A" else "A"

    fAct     = _footprint(state, activeTC)
    fActData = _data_bytes(state, activeTC)
    sharedSpan = _tensor_footprint(state, sharedTC)
    base     = state["LdsOffsetA"]
    baselineKey = "bBaseline" if activeTC == "A" else "aBaseline"
    sharedBaseKey = "ldsBaseB" if activeTC == "A" else "ldsBaseA"

    def _build_offsets(stride):
        # active comp0 @ base, shared @ base+fAct; emit sites read ldsBase<tc>.
        o = {sharedBaseKey: base + fAct, "ldsBase%s" % activeTC: base,
             "writeStrideBytes": stride, "footprintPacked": True,
             baselineKey: True, "activeTC": activeTC}
        bMXSA, bMXSB, _ = _mx_scale_bases(state, base + 2 * fAct + sharedSpan)
        if bMXSA is not None: o["ldsBaseMXSA"] = bMXSA
        if bMXSB is not None: o["ldsBaseMXSB"] = bMXSB
        return o

    if TDMSplit.split_of(state, activeTC)[0] > 1:
        if not (_coarse(state, activeTC) or _port_split(state, activeTC)):
            return _no("TDMSplit asymmetric: active VW must be WaveTile or WaveTile/2")
        # VW==WaveTile splits by read port; VW==WaveTile/2 can't (needs >2-way) so it splits by component.
        useCompAxis = _port_split(state, activeTC) and not _coarse(state, activeTC)
        splitKey = "componentSplit" if useCompAxis else ("portSplitA" if activeTC == "A" else "portSplitB")
        strideAct = fAct + sharedSpan
        c0end = (base + fActData - 1) // SEG
        c1 = (base + strideAct) // SEG
        if c1 > c0end:
            # shared block already separates the two ports into different segments; free.
            o = _build_offsets(strideAct)
            o[splitKey] = True
            return {"applicable": True, "aligned": False, "offsets": o,
                    "blockSpan": 0, "reason": "compaxis-asym" if useCompAxis else "portaxis-asym"}
        # port1 still shares port0's segment: pad it to the next segment boundary. Grows LDS.
        if state.get("PrefetchGlobalRead") != 2:        return _no(("compaxis-asym" if useCompAxis else "portaxis-asym") + ": both components fit one segment, aligned layout (LDS grows) needs PGR=2")
        if state.get("LDSSegmentInterleave", -1) == -1: return _no("auto: skip aligned (LDS growth)")
        pre = _ceil_seg(base + strideAct) - base
        o = _build_offsets(pre)
        o[splitKey] = True
        blockSpan = base + pre + fAct
        bMXSA, bMXSB, mxEnd = _mx_scale_bases(state, blockSpan)
        if bMXSA is not None: o["ldsBaseMXSA"] = bMXSA
        if bMXSB is not None: o["ldsBaseMXSB"] = bMXSB
        blockSpan = max(blockSpan, mxEnd)
        return {"applicable": True, "aligned": True, "offsets": o,
                "blockSpan": blockSpan,
                "reason": "compaxis-asym-aligned" if useCompAxis else "portaxis-asym-aligned"}

    # active must be coarse (VW == WaveTile).
    if not _coarse(state, activeTC):
        return _no("%s active: VW must be WaveTile (coarse)" % activeTC)

    # A active only (baseline puts A at base, B after A+scales -> [1,4] can't shortcut): baseline
    # already splits A0/A1 when comp0 data fits one segment and comp1 lands in the next.
    if activeTC == "A" and (base % SEG) + fActData <= SEG and (base + fAct) // SEG != base // SEG:
        return _no("baseline already separates A0/A1 into different segments "
                   "(A active; comp0 data within one segment)")

    # put the shared tensor between the two active comps. bcontig if that stride already crosses a
    # segment; else aligned (pad to the boundary).
    #   A active: [A0][B][A1] bBaseline    B active: [B0][A][B1] aBaseline
    strideAct = fAct + sharedSpan            # comp0 -> comp1 gap

    # comp0 can span 2 segments (unaligned base); comp1 must start past its last one.
    c0end = (base + fActData - 1) // SEG
    c1 = (base + strideAct) // SEG
    if c1 > c0end:
        # shared block already pushed comp1 to a new segment; free.
        return {"applicable": True, "aligned": False, "offsets": _build_offsets(strideAct),
                "blockSpan": 0, "reason": "bcontig-asym"}

    # smaller: pad comp1 to the next segment. grows LDS -> PGR1/PGR2 + force only.
    if state.get("PrefetchGlobalRead") not in (1, 2):
        return _no("bcontig-asym: aligned layout needs PGR=1 or 2")
    if state.get("LDSSegmentInterleave", -1) == -1: return _no("auto: skip aligned (LDS growth)")
    pre = _ceil_seg(base + strideAct) - base
    offsets = _build_offsets(pre)
    blockSpan = base + pre + fAct
    bMXSA, bMXSB, mxEnd = _mx_scale_bases(state, blockSpan)
    if bMXSA is not None: offsets["ldsBaseMXSA"] = bMXSA
    if bMXSB is not None: offsets["ldsBaseMXSB"] = bMXSB
    blockSpan = max(blockSpan, mxEnd)
    return {"applicable": True, "aligned": True, "offsets": offsets,
            "blockSpan": blockSpan, "reason": "bcontig-asym-aligned"}


def _evaluate_whole_wave(state):
    # [1,1] (LSU=4): each wave reads every A and B column, so both tensors split into
    # [A0][B0][A1][B1] and every read takes the component jump from its vIdx group.
    if state.get("TDMSplit"):
        return _no("MIWaveGroup [1,1]: TDMSplit not supported")
    for tc in ("A", "B"):
        if not _vidx_groups_fit_components(state, tc):
            return _no("MIWaveGroup [1,1]: a %s vIdx group straddles an LDS component "
                       "(MIWaveTile/VectorWidth%s must be even)" % (tc, tc))
    offsets, end, aligned = _component_offsets(state, bWhole=False, portSplit=False)
    if aligned:
        if state.get("PrefetchGlobalRead") not in (1, 2):
            return _no("whole-wave aligned: needs PGR=1 or 2")
        if state.get("LDSSegmentInterleave", -1) == -1:
            return _no("auto: skip aligned (LDS growth)")
    return {"applicable": True, "aligned": aligned, "offsets": offsets,
            "blockSpan": end if aligned else 0,
            "reason": "whole-wave-aligned" if aligned else "whole-wave"}


def _evaluate_brotate_1x4(state):
    # [1,4] + B-rotate, aligned layout only: B (active, split across the 4 waves) is split into two
    # components by vIdx instead of by wave pair, and A (shared by all waves) stays one unsplit block:
    #   [B0][A][pad to 64K][B1]     S = 64K, so B0 and B1 sit in different segments.
    # Odd waves then read B from the other component (B-rotate). A is not rotated, so VWA is untouched.
    if state.get("PrefetchGlobalRead") != 2:
        return _no("[1,4] B-rotate: needs PGR=2 (aligned layout grows LDS)")
    vwb, wtb = state["VectorWidthB"], state["MIWaveTile"][1]
    if vwb <= 0 or wtb % vwb != 0 or ((wtb // vwb) % 2 != 0 and not b_rotate_mid_group(state)):
        return _no("[1,4] B-rotate: MIWaveTile[1]/VectorWidthB must be even or an odd count >= 3")
    if not _b_readable(state):
        return _no("[1,4] B-rotate: B cannot be split across segments")
    midGroup = b_rotate_mid_group(state)
    base = state["LdsOffsetA"]
    if midGroup:
        base += b_rotate_col_bytes(state, b_rotate_mid_half_cols(state))
    fB = _footprint(state, "B")                  # one B component
    aSpan = _tensor_footprint(state, "A")        # whole A, one block
    if (base % SEG) + fB + aSpan >= SEG:
        return _no("[1,4] B-rotate: tight layout (B component + A >= 64K) not supported")
    pre = SEG if midGroup else _ceil_seg(base + fB + aSpan) - base    # B0 -> B1 distance
    o = {"ldsBaseB": base, "ldsBaseA": base + fB, "writeStrideBytes": pre, "footprintPacked": True,
         "aBaseline": True, "activeTC": "B"}
    blockSpan = base + pre + fB
    bMXSA, bMXSB, mxEnd = _mx_scale_bases(state, blockSpan)
    if bMXSA is not None: o["ldsBaseMXSA"] = bMXSA
    if bMXSB is not None: o["ldsBaseMXSB"] = bMXSB
    blockSpan = max(blockSpan, mxEnd)
    return {"applicable": True, "aligned": True, "offsets": o, "blockSpan": blockSpan,
            "reason": "brotate-1x4-aligned",
            "segmentMap": "BROTATE-1x4-ALIGNED seg%d={B0,A} seg%d={B1}" % (base // SEG, (base + pre) // SEG)}


def _vidx_even(state, tc):
    idx = 0 if tc == "A" else 1
    vw = state["VectorWidth" + tc]
    wt = state["MIWaveTile"][idx]
    return vw > 0 and wt % vw == 0 and (wt // vw) % 2 == 0


def a_rotate_mid_group(state):
    if not state.get("LDSSegmentARotate") or not _b_rotate_1xn(state):
        return 0
    vw, wt = state["VectorWidthA"], state["MIWaveTile"][0]
    if vw <= 0 or wt % vw != 0:
        return 0
    nA = wt // vw
    return nA // 2 if nA % 2 == 1 and nA >= 3 else 0


def _rotate_tag(state):
    return "A+B" if state.get("LDSSegmentBRotate") else "A-only"


def _evaluate_rotate_ab_1x4_odd(state):
    h = a_rotate_mid_group(state)
    pt = state["ProblemType"]
    tag = _rotate_tag(state)
    if state["LdsOffsetA"] != 0:
        return _no("[1,4] %s rotate: odd MIWaveTile[0]/VectorWidthA needs LdsOffsetA == 0" % tag)
    if not _b_readable(state):
        return _no("[1,4] %s rotate: B cannot be split across segments" % tag)
    nA = state["MIWaveTile"][0] // state["VectorWidthA"]
    fB = _footprint(state, "B")
    aSpan = _tensor_footprint(state, "A")
    if aSpan % nA != 0:
        return _no("[1,4] %s rotate: A groups do not divide the padded A span" % tag)
    G = aSpan // nA
    rows = state["MatrixInstM"] * state.get("MatrixInstBM", 1) * state["VectorWidthA"]
    groupData = int(rows * state["DepthU"] * _bpe(state, "A"))
    blk, padElems = state["LdsBlockSizePerPadA"], state["LdsPadA"]
    if blk != 0 and padElems != 0 and groupData % blk != 0:
        return _no("[1,4] %s rotate: A group is not a whole number of padding blocks" % tag)
    if G != groupData + _pad(groupData, blk, padElems, _bpe(state, "A")):
        return _no("[1,4] %s rotate: A group bytes do not match the padded span" % tag)
    baseA = SEG - (h + 1) * G
    if baseA < fB:
        return _no("[1,4] %s rotate: odd nA: B component + A groups up to the middle one >= 64K" % tag)
    o = {"ldsBaseB": 0, "ldsBaseA": baseA, "writeStrideBytes": SEG + h * G, "readStrideBytesB": SEG,
         "footprintPacked": True, "aBaseline": True, "activeTC": "B", "rotateAB": True,
         "aMidGroup": h, "aGroupBytes": G}
    blockSpan = SEG + h * G + fB
    bMXSA, bMXSB, mxEnd = _mx_scale_bases(state, blockSpan)
    if bMXSA is not None: o["ldsBaseMXSA"] = bMXSA
    if bMXSB is not None: o["ldsBaseMXSB"] = bMXSB
    blockSpan = max(blockSpan, mxEnd)
    return {"applicable": True, "aligned": True, "offsets": o, "blockSpan": blockSpan,
            "reason": "rotate-ab-1x4-odd-aligned",
            "segmentMap": "AROTATE-1x4-ODD seg0={B0,A0..A%d} seg1={A%d..,B1}" % (h, h + 1)}


def _evaluate_rotate_ab_1x4(state):
    tag = _rotate_tag(state)
    aOnly = not state.get("LDSSegmentBRotate")
    if state.get("PrefetchGlobalRead") != 2:
        return _no("[1,4] %s rotate: needs PGR=2 (aligned layout grows LDS)" % tag)
    bMid = b_rotate_mid_group(state)
    if aOnly:
        if not _coarse(state, "B"):
            return _no("[1,4] A-only rotate: needs VectorWidthB == WaveTileB (B split by wave); "
                       "use LDSSegmentBRotate=1 for A+B")
        state = dict(state)
        state["_bWaveSplit"] = True
    elif not _vidx_even(state, "B") and not bMid:
        return _no("[1,4] A+B rotate: MIWaveTile[1]/VectorWidthB must be even or an odd count >= 3")
    if a_rotate_mid_group(state):
        if bMid:
            return _no("[1,4] A+B rotate: odd MIWaveTile[0]/VectorWidthA with odd MIWaveTile[1]/VectorWidthB is not supported")
        r = _evaluate_rotate_ab_1x4_odd(state)
        if aOnly and r["applicable"]:
            r["reason"] = "rotate-a-1x4-odd-aligned"
        return r
    if not _vidx_even(state, "A"):
        return _no("[1,4] %s rotate: MIWaveTile[0]/VectorWidthA must be even or an odd count >= 3" % tag)
    s2 = dict(state)
    s2["_abSplit"] = True
    r = evaluate(s2)
    if not (r["applicable"] and r["reason"] == "aligned"):
        return _no("[1,4] %s rotate: needs the aligned layout (A half + B half < 64K, PGR=2)" % tag)
    r["offsets"]["ldsBaseA"] = state["LdsOffsetA"]
    r["offsets"]["rotateAB"] = True
    r["reason"] = "rotate-a-1x4-aligned" if aOnly else "rotate-ab-1x4-aligned"
    return r


def evaluate(state):
    pt = state["ProblemType"]
    mode = state.get("LDSSegmentInterleave", -1)
    if mode == 0:                                              return _no("parameter off")
    # Swizzled reads select the component by wave (segWaveByteOff) or by vIdx.
    _swzB = bool(pt.get("SwizzleTensorB"))
    if tuple(state.get("ISA", ()))[:2] != (12, 5):             return _no("not gfx1250")
    if not (state.get("enableTDMA") and state.get("enableTDMB") and state["NumWaves"] > 1):
        return _no("not wave-separated TDM")
    lsu = state.get("LocalSplitU", 1)
    if lsu > 1:
        if state["MIWaveGroup"][0] * state["MIWaveGroup"][1] * lsu != 4:
            return _no("LocalSplitU>1: needs 4 waves (MIWaveGroup [1,1] with LSU=4, or [2,1]/[1,2] with LSU=2)")
        if state.get("TDMSplit"):                              return _no("LocalSplitU>1 with TDMSplit")
        if pt.get("SwizzleTensorA") or pt.get("SwizzleTensorB"):
            return _no("LocalSplitU>1 with swizzled TDM")
        if isPersistent(state):
            # See "LocalSplitU" in the module docstring for what a persistent tile rebuilds.
            if not hasStaticAssignment(state):
                return _no("LocalSplitU>1 with a persistent kernel needs WorkAssignment=StaticGrid")
            if state.get("PrefetchAcrossPersistent"):
                return _no("LocalSplitU>1 with PrefetchAcrossPersistent: the next tile's interleaved "
                           "components are live during the LocalSplitU reduction, and the reduction "
                           "scratch placement clear of them is not validated")
    if state.get("NumWaveSplitK", 1) > 1:
        return _no("NumWaveSplitK>1")
    if not state.get("UnrollMajorLDSA") or not state.get("UnrollMajorLDSB"):
        return _no("not unrollMajor")
    # DirectToVgpr operands are not in LDS, so segment placement does not apply.
    if state.get("DirectToVgprA") or state.get("DirectToVgprB"):
        return _no("DirectToVgpr operand not LDS-resident")
    # numComp==2 (NumWaves==4) restricts MIWaveGroup to {[2,2],[4,1],[1,4]} with LSU=1, plus
    # {[2,1],[1,2]} with LSU=2 and [1,1] with LSU=4. [2,2] interleaves both tensors; [4,1]/[1,4]
    # and [2,1]/[1,2] have one active + one shared tensor and are handled by _evaluate_asymmetric;
    # [1,1] splits both tensors and reads across components (_evaluate_whole_wave).
    if num_components(state) != 2:                              return _no("numComp!=2")
    if pt.get("Sparse"):
        return _no("sparse")
    # Subtile uses a separate codegen body; the emit path these offsets target runs only for
    # non-subtile kernels.
    if state.get("UseSubtileImpl"):                            return _no("subtile")
    # Needs double-buffering; 1LDSBuffer==1 breaks the assumed layout. Unresolved -1 is rejected too
    # (Solution.py resolves it later, then re-evaluates).
    if state.get("1LDSBuffer", 0) != 0:                         return _no("needs 1LDSBuffer==0")
    _dt = pt["DataType"]
    # fp8/fp4 cover mxf8/mxf4; scale placement is chosen separately from A/B.
    if not (_dt.isBFloat16() or _dt.isHalf() or _dt.is8bitFloat() or _dt.isFloat4()):
        return _no("bf16/fp16/fp8/fp4 only")

    # [4,1]/[1,4]: exactly one MIWaveGroup dim is 1 -> one active + one shared tensor.
    wgM, wgN = state["MIWaveGroup"][0], state["MIWaveGroup"][1]
    # [4,1] + B-rotate: B must be split into two components for the rotate, so reuse the [2,2]
    # [A0][B0][A1][B1] layout below (A is still split per wave pair by LocalRead/LraTileAssignment).
    bRotate41 = (mode == 1 and state.get("LDSSegmentBRotate") and ([wgM, wgN] == [4, 1] or _b_rotate_mx1(state))
                 and not state.get("TDMSplit"))
    abSplit = bool(state.get("_abSplit"))
    # [1,4] + B-rotate: split B by vIdx with A kept whole (see _evaluate_brotate_1x4).
    if mode == 1 and state.get("LDSSegmentBRotate") and _b_rotate_1xn(state) and not state.get("TDMSplit") \
            and not abSplit:
        if state.get("LDSSegmentARotate"):
            return _evaluate_rotate_ab_1x4(state)
        return _evaluate_brotate_1x4(state)
    if mode == 1 and state.get("LDSSegmentARotate") and _b_rotate_1xn(state) and not state.get("TDMSplit") \
            and not abSplit:
        return _evaluate_rotate_ab_1x4(state)
    if (wgM == 1) ^ (wgN == 1) and not bRotate41 and not abSplit:
        if _swzB:                                             return _no("swizzle-B LSI: only MIWaveGroup=[2,2] symmetric supported")
        return _evaluate_asymmetric(state)
    if [wgM, wgN] == [1, 1]:
        if _swzB:                                             return _no("swizzle-B LSI: only MIWaveGroup=[2,2] symmetric supported")
        return _evaluate_whole_wave(state)
    if [wgM, wgN] != [2, 2] and not bRotate41 and not abSplit:
        return _no("MIWaveGroup unsupported")

    # WTCB keeps A interleaved, so each A vIdx group must fit in one M half.
    _portSplit = _port_split_a(state)
    if not (_coarse(state, "A") or _portSplit or state.get("_WaveTileContiguousA") or abSplit
            or (state.get("_WaveTileContiguousB") and _vidx_groups_fit_components(state, "A"))):
        return _no("A: VWA must be WaveTileA, or WaveTileA/2 with TDMSplit")
    # Swizzle-B: either B spans its whole LDS component (the read's wtid0*strideWaveN term is a pure
    # REPLACE by wtid0*writeStrideBytes), or the vIdx groups split evenly over the components (the read
    # adds the component jump per vIdx, like the normal reader). portSplit needs TDMSplit; defer.
    if _swzB:
        if _portSplit:                                        return _no("swizzle-B LSI: portSplit (TDMSplit) path unsupported")
        _compColsB = state["MacroTile1"] // num_components(state)
        if not state.get("_WaveTileContiguousB") and wave_tile_span(state, "B") < _compColsB:
            _compNO = _compColsB // state["MatrixInstN"]
            if _compNO % (state["VectorWidthB"] * state["MIWaveGroup"][1]) != 0:
                return _no("swizzle-B LSI: a vIdx group straddles an LDS component (MIWaveTile[1]/VectorWidthB must be even)")

    bWhole = not _b_readable(state)
    if _swzB and bWhole:                                      return _no("swizzle-B LSI: B-not-readable (bcontig) path unsupported")
    offsets, end, aligned = _component_offsets(state, bWhole, _portSplit)
    if aligned:
        if (state.get("PrefetchGlobalRead") != 2
                and (state.get("TDMSplit") or state.get("PrefetchGlobalRead") != 1)):
            reason = "bcontig: aligned layout needs" if bWhole else "aligned: needs"
            return _no(reason + " PGR=2 with TDMSplit, otherwise PGR=1 or 2")
        # WTCA pairing can absorb the gap. Auto checks the final LDS usage.
        if mode == -1 and not state.get("_WaveTileContiguousA"):
            return _no("auto: skip aligned (LDS growth)")
    if bWhole:
        reason = "bcontig-aligned" if aligned else "bcontig"
    else:
        reason = "aligned" if aligned else "tight"
    return {"applicable": True, "aligned": aligned, "offsets": offsets,
            "blockSpan": end if aligned else 0, "reason": reason}


def contiguous_mi_supported(state):
    """Matrix instruction shapes supported by contiguous A and B waves."""
    rectangular = (16, 32) if state["SourceSwap"] else (32, 16)
    return ((state["MatrixInstM"], state["MatrixInstN"]) in ((16, 16), rectangular)
            and state["MatrixInstBM"] == state["MatrixInstBN"] == 1)


def b_contiguous_reason(state):
    """Support boundary of N-first waves with contiguous B and split A/B LDS."""
    pt = state["ProblemType"]
    if tuple(state["ISA"]) != (12, 5, 0):
        return "B-priority requires gfx1250"
    if not state["EnableMatrixInstruction"]:
        return "B-priority requires matrix instructions"
    if (list(state["MIWaveGroup"]) != [2, 2] or state["NumWaves"] != 4
            or state["WavefrontSize"] != 32 or state.get("LocalSplitU", 1) != 1):
        return "B-priority requires MIWaveGroup [2,2], four wave32 waves and LocalSplitU=1"
    if TDMSplit.any_split(state):
        return "B-priority does not support TDMSplit"
    wta, vwa = state["MIWaveTile"][0], state["VectorWidthA"]
    if wta != vwa and wta % (2 * vwa) != 0:
        return ("B-priority requires one or an even number of A vector groups "
                f"(MIWaveTile[0]={wta}, VectorWidthA={vwa})")
    if state["MIWaveTile"][1] <= state["VectorWidthB"]:
        return "B-priority requires VectorWidthB < MIWaveTile[1]"
    if not contiguous_mi_supported(state):
        return "B-priority requires 16x16 or SourceSwap-compatible rectangular WMMA with BM=BN=1"
    if state["TDMInst"] != 3:
        return "B-priority requires TDMInst=3"
    for tc in ("A", "B"):
        if pt.get("MXBlock" + tc) and (state.get("MXScaleFormat") != "InMemorySwizzle"
                                     or state.get("DirectToVgprMXS" + tc)):
            return "B-priority requires MX scales loaded through TDM"
    if pt.get("MXBlockB") and pt.get("MXBlockFreeB", 1) != 1:
        return "B-priority requires 1D B scales"
    if isPersistent(state) and (state.get("PrefetchAcrossPersistent") or persistent_keeps_unpaired(state)):
        return "B-priority persistent execution requires paired LDS buffers"
    for key in ("TDMFuse", "LDSSegmentBRotate", "LDSSegmentARotate", "LDSTrInst",
                "UseSubtileImpl"):
        if state.get(key, 0) > 0:
            return "B-priority does not support %s" % key
    return None


def _rotate_common_reason(state):
    pt = state["ProblemType"]
    if tuple(state.get("ISA", ()))[:2] != (12, 5):            return "not gfx1250"
    if state.get("LDSSegmentInterleave") != 1:                return "needs LDSSegmentInterleave=1"
    if state.get("NumLdsBlk") != 2 or state.get("1LDSBuffer") != 0:
        return "needs 2 LDS buffers"
    if state.get("NumWaves", 4) != 4 or state["WavefrontSize"] != 32:
        return "needs 4 waves, wave32"
    if not (state.get("enableTDMA") and state.get("enableTDMB")):
        return "needs wave-separated TDM for both operands"
    if state.get("PrefetchGlobalReadA", -1) != -1 or state.get("PrefetchGlobalReadB", -1) != -1:
        return "decoupled PrefetchGlobalReadA/B not supported"
    if state.get("PrefetchGlobalRead") not in (1, 2):          return "needs PrefetchGlobalRead=1 or 2"
    if state.get("ExpandPointerSwap"):                        return "needs ExpandPointerSwap=0"
    if pt.get("Sparse"):                                      return "sparse not supported"
    # Both spellings gate: `TDMSplit` is shorthand for TDMSplitA/B=1, and derivation leaves the scalar in place once
    # expanded, so testing only the shorthand is blind to every solution that got that far.
    if state.get("TDMSplit") or TDMSplit.any_split(state):    return "TDMSplit not supported"
    # Rows 0/1 give each data tensor a set of its own or share one pair-wise, which the
    # per-set swap masks carry.  2/3 share a BLOCK-layout set and collapse a scale onto one
    # wave; 4 stages a later region.  Neither is modelled by this two-component layout.
    if state.get("TDMFuse", 0) not in (0, 1):
        return "TDMFuse=%d is not supported" % state.get("TDMFuse", 0)
    for key in ("UseSubtileImpl", "DirectToVgprA", "DirectToVgprB", "DirectToLdsB",
                "enableLDSTrA", "enableLDSTrB", "UseDotInstruction", "UseCustomMainLoopSchedule",
                "PrefetchAcrossPersistent"):
        v = state.get(key)
        # -1 (auto) means unresolved/off for the tri-state knobs; only a positive value enables.
        if v is True or (isinstance(v, int) and v > 0):      return "%s not supported" % key
    if state.get("NumWaveSplitK", 1) > 1:                     return "NumWaveSplitK>1 not supported"
    return None


def a_rotate_reason(state):
    pt = state["ProblemType"]
    if not _b_rotate_1xn(state):                             return "supported on MIWaveGroup [1,4] only (or [1,2] with LocalSplitU=2)"
    common = _rotate_common_reason(state)
    if common is not None:
        return common
    if not state.get("LDSSegmentBRotate") and not _coarse(state, "B"):
        return "A-only rotation needs VectorWidthB == WaveTileB (use LDSSegmentBRotate=1 for A+B)"
    if pt.get("MXBlockA"):
        if tuple(state.get("ISA", ())) != (12, 5, 0):         return "MX: needs ISA (12, 5, 0)"
        if state.get("DirectToVgprMXSA"):                     return "MX: DirectToVgprMXSA not supported"
        if state.get("MXScaleFormat") != "InMemorySwizzle":   return "MX: needs MXScaleFormat InMemorySwizzle"
        nA = state["MIWaveTile"][0] // state["VectorWidthA"] if state["VectorWidthA"] > 0 else 0
        fullWave = state["MatrixInstM"] == state["WavefrontSize"]
        if nA % 2 == 0 and not fullWave and state["MatrixInstM"] != state["WavefrontSize"] // 2:
            return "MX: MXSA rotation needs MatrixInstM == WavefrontSize/2 or WavefrontSize"
        if (nA != 2 or fullWave) and (pt.get("MXBlockFreeA") or 1) > 1:
            return "MX: 2D MXSA scales need MIWaveTile[0]/VectorWidthA == 2 with MatrixInstM == WavefrontSize/2"
        mxFreeA = pt.get("MXBlockFreeA") or 1
        if mxFreeA > 1 and mxFreeA % state["MacroTile0"] != 0:
            return "MX: 2D MXSA rotation needs MacroTile0 to divide MXBlockFreeA (one scale row per tile)"
        if (nA != 2 or fullWave) and (state.get("LdsPadMXSA") or 0) > 0:
            return "MX: padded MXSA needs MIWaveTile[0]/VectorWidthA == 2 with MatrixInstM == WavefrontSize/2"
    if pt.get("SwizzleTensorA"):                              return "SwizzleTensorA not supported"
    o = state.get("LDSSegInterleaveOffsets") or {}
    h = a_rotate_mid_group(state)
    if h:
        if b_rotate_mid_group(state):                         return "odd MIWaveTile[0]/VectorWidthA with odd MIWaveTile[1]/VectorWidthB is not supported"
        if not o.get("rotateAB") or o.get("aMidGroup") != h:  return "needs the [1,4] odd A+B layout"
        G = o.get("aGroupBytes", 0)
        if G <= 0 or o.get("ldsBaseA") != SEG - (h + 1) * G:  return "odd A layout: A must end h groups past the 64K boundary"
        return None
    if not o.get("rotateAB"):                                 return "needs the [1,4] A+B layout [A0][B0][A1][B1]"
    if not _vidx_even(state, "A"):                            return "MIWaveTile[0]/VectorWidthA must be even or an odd count >= 3"
    S = o.get("readStrideBytesA", o.get("writeStrideBytes", 0))
    if not (SEG <= S < 2 * SEG):                              return "component stride must be in [64K, 128K)"
    fA = _footprint(state, "A")
    baseA = o.get("ldsBaseA", 0)
    if fA > SEG or S + fA > 2 * SEG:                          return "A component reach exceeds the two 64K local-read registers"
    if baseA < S - SEG:                                       return "ldsBaseA below S - 64K"
    if (baseA + fA - 1) // SEG >= (baseA + S) // SEG:         return "A components must lie in different 64K segments"
    return None


def b_rotate_reason(state):
    """LDSSegmentBRotate gate. Returns None when B-rotate can be applied, else the reject reason.

    Validate the logical [2,2] split layout used by aligned and paired tight kernels. MIWaveGroup [4,1]
    (non-TDMSplit) reuses the same layout: all four waves share B, which evaluate() splits
    into two components, and the pair is still wave id & 1. MIWaveGroup [1,4] (non-TDMSplit,
    aligned only) keeps A as one block and splits B by vIdx: [B0][A][pad][B1] with S == 64K.
    B's logical component stride stays in [64K, 128K), so LocalReadAddrB+h still selects
    half h. The physical component stride comes from the selected layout; a per-wave
    register delta bridges that distance and rotates odd waves' B reads. The accumulator halves are
    swapped back before the epilogue. Aligned kernels keep separate ping/pong
    blocks unless contiguous A selects paired placement.
    """
    pt = state["ProblemType"]
    common = _rotate_common_reason(state)
    if common is not None:
        return common
    o = state.get("LDSSegInterleaveOffsets") or {}
    is14 = _b_rotate_1xn(state)
    for key in ("aBaseline", "bBaseline", "portSplitA", "portSplitB", "componentSplit"):
        # [1,4] keeps A as one whole block (aBaseline) with B active and split by vIdx.
        if key == "aBaseline" and is14 and o.get("activeTC") == "B":
            continue
        if o.get(key):                                        return "LSI layout '%s' not supported" % key
    S = o.get("readStrideBytesB", o.get("writeStrideBytes", 0))
    if not (SEG <= S < 2 * SEG):                              return "component stride must be in [64K, 128K)"
    fB = _footprint(state, "B")
    baseB = o.get("ldsBaseB", 0)
    # LocalRead picks LocalReadAddrB+h by offset // 64K: half 0 must stay below 64K, half 1 below 128K.
    if fB > SEG or S + fB > 2 * SEG:                          return "B component reach exceeds the two 64K local-read registers"
    # pair 1's +1 = root - (S - 64K) must stay non-negative.
    if baseB < S - SEG:                                       return "ldsBaseB below S - 64K"
    if list(state["MIWaveGroup"]) not in ([2, 2], [4, 1], [1, 4], [1, 2], [2, 1]) or state["NumWaves"] != 4 or state["WavefrontSize"] != 32:
        return "needs MIWaveGroup [2,2], [4,1], [1,4], or [1,2] / [2,1] with LocalSplitU=2, 4 waves, wave32"
    if is14 and (baseB + fB - 1) // SEG >= (baseB + S) // SEG:
        return "[1,4]: B components must lie in different 64K segments"
    fA = _footprint(state, "A")
    if fA > SEG:
        return "A component exceeds 64K"
    vwb, wtb = state["VectorWidthB"], state["MIWaveTile"][1]
    if vwb <= 0 or wtb % vwb != 0 or ((wtb // vwb) % 2 != 0 and not b_rotate_mid_group(state)):
        return "MIWaveTile[1]/VectorWidthB must be even or an odd count >= 3"
    if b_rotate_mid_group(state):
        if pt.get("SwizzleTensorB"):                          return "SwizzleTensorB: odd MIWaveTile[1]/VectorWidthB not supported"
        if baseB < S - SEG + b_rotate_col_bytes(state, b_rotate_mid_half_cols(state)):
            return "ldsBaseB below S - 64K + half a B group"
    if pt.get("MXBlockB"):
        # MXSB must follow the rotation. MXSA needs nothing unless A is rotated (a_rotate_reason).
        # - TileSpan (MatrixInstN == wave/2, G = nV/2 groups): group g holds vIdx g / g + G in the
        #   lower/upper half-wave of one ds_load, so pair 1 flips the half-wave select in LRA.
        # - Full-wave tile (MatrixInstN == wave, e.g. 32x16 MI with SourceSwap) or odd nV (no TileSpan):
        #   one ds_load per vIdx; MXSB read addresses swap the vIdx halves per pair, like B data.
        # TileSpan (LocalRead.getMxsTileSpanInfo) is gated on exactly gfx1250.
        if tuple(state.get("ISA", ())) != (12, 5, 0):         return "MX: needs ISA (12, 5, 0)"
        if state.get("DirectToVgprMXSB"):                     return "MX: DirectToVgprMXSB not supported"
        if state.get("MXScaleFormat") != "InMemorySwizzle":   return "MX: needs MXScaleFormat InMemorySwizzle"
        if state["MatrixInstN"] == state["WavefrontSize"] // 2:
            if wtb // vwb != 2 and (pt.get("MXBlockFreeB") or 1) > 1:
                return "MX: 2D MXSB scales need MIWaveTile[1]/VectorWidthB == 2"
            if wtb // vwb != 2 and (state.get("LdsPadMXSB") or 0) > 0:
                return "MX: padded MXSB needs MIWaveTile[1]/VectorWidthB == 2"
        elif state["MatrixInstN"] == state["WavefrontSize"]:
            if list(state["MIWaveGroup"]) != [2, 2] and not is14:
                return "MX: full-wave MXSB rotation needs MIWaveGroup [2,2], [1,4] or [1,2] with LocalSplitU=2"
            if (pt.get("MXBlockFreeB") or 1) > 1:             return "MX: 2D MXSB scales not supported"
        else:
            return "MX: needs MatrixInstN == WavefrontSize/2 or WavefrontSize"
    # Swizzle-B: the swizzled read maps vIdx group h to component h through LocalReadAddrB+h
    # (LocalRead._localReadSwizzledTDM), so the register swap applies as is. Swizzle-A has no LSI.
    if pt.get("SwizzleTensorA"):                              return "SwizzleTensorA not supported"
    if list(state["MIWaveGroup"]) == [2, 1] and not _b_rotate_mx1(state): return "MIWaveGroup [2,1] needs LocalSplitU=2"
    if state.get("LocalSplitU", 1) > 1 and not is14 and not _b_rotate_mx1(state):          return "LocalSplitU>1 needs MIWaveGroup [1,2] or [2,1] with LocalSplitU=2"
    return None


def paired_buffer_reason(state):
    """Limit general pairing to the existing two-buffer TDM emit path."""
    if state.get("LDSSegmentInterleave") not in (1, 2):
        return "segment interleave is not active"
    if state.get("NumLdsBlk") != 2 or state.get("1LDSBuffer") != 0:
        return "needs two LDS buffers"
    if state.get("PrefetchGlobalRead") not in (1, 2):
        return "needs PrefetchGlobalRead=1 or 2"
    if state.get("WavefrontSize") != 32:
        return "needs wave32"
    if state.get("PrefetchGlobalReadA", -1) != -1 or state.get("PrefetchGlobalReadB", -1) != -1:
        return "decoupled prefetch is not supported"
    for key in ("ExpandPointerSwap", "TDMSplit", "UseSubtileImpl", "DirectToVgprA",
                "DirectToVgprB", "DirectToLdsA", "DirectToLdsB", "enableLDSTrA",
                "enableLDSTrB", "UseDotInstruction", "UseCustomMainLoopSchedule"):
        v = state.get(key)
        if v is True or (isinstance(v, int) and v > 0):
            return "%s is not supported" % key
    # Rows 0/1 give each data tensor a set of its own or share one pair-wise, which the
    # per-set swap masks carry.  2/3 share a BLOCK-layout set and collapse a scale onto one
    # wave; 4 stages a later region.  Neither is modelled by this two-component layout.
    # Only the loop model pairs a TDMFuse=1 kernel; the scaffold keeps develop's rule.
    tdmFuse = state.get("TDMFuse", 0)
    if tdmFuse not in (0, 1) or (tdmFuse == 1 and not state.get("UseLoopModel", False)):
        return "TDMFuse=%d is not supported" % tdmFuse
    # LocalSplitU only offsets each wave's read address by its K slice, which the paired
    # swap carries unchanged; evaluate() admits it for 4-wave kernels only.
    if state.get("NumWaveSplitK", 1) > 1:
        return "split-K LDS layout is not supported"
    return None


def persistent_keeps_unpaired(state):
    """Whether a persistent kernel keeps the interleave's separate ping/pong blocks.

    Pairing reserves a per-wave swap-mask SGPR for each descriptor set (A/B, and
    the MX scales). Persistent MX kernels with shadow init can already sit at the
    SGPR limit, so they keep the unpaired layout instead of failing code generation.
    """
    pt = state["ProblemType"]
    return bool(pt["MXBlockA"] or pt["MXBlockB"]) and not state["ForceDisableShadowInit"]


def paired_buffer_offsets(state, isolate_operands=False):
    """Pair existing read groups without changing their membership or read order.

    Separate corresponding component footprints in each buffer phase, equally for
    A and B. Cross-phase and cross-operand accesses may still share segments.
    A contiguous operand retains its original padding phase. Optional operand isolation
    adds segment gaps between every pair; reject it if the complete layout does not
    fit. The caller includes pairedUsedBytes in the normal LDS budget calculation.
    bufferStride<tensor> is the ping-to-pong distance within a pair;
    writeStrideBytes is the component-0-to-component-1 distance. Both distances
    and group bases are 256-byte aligned without changing internal padding.
    Include supported MXSA M-half placement before checking the final LDS size.
    """
    original = state["LDSSegInterleaveOffsets"]
    offsets = {key: original[key] for key in (
        "footprintPacked", "aBaseline", "bBaseline", "activeTC", "portSplitA",
        "portSplitB", "componentSplit") if key in original}
    base = _align_paired(state["LdsOffsetA"])
    shared = "A" if offsets.get("aBaseline") else ("B" if offsets.get("bBaseline") else None)
    active = "B" if shared == "A" else "A"
    fActive = _footprint(state, active)
    fOther = _tensor_footprint(state, shared) if shared else _footprint(state, "B")
    dActive = _align_paired(fActive)
    dOther = _align_paired(fOther)
    other = shared or "B"
    activeEnd = base + dActive + fActive
    mxsa = _mxsa_half_layout(state, paired=True) if active == "A" else None
    half = mxsa["mxsaHalfBytes"] if mxsa else 0
    # With whole B, place the scale pair immediately after A0, before B.
    # With split B, it follows B0. Both orders repeat at component stride S.
    mxsaBase = _align_paired(activeEnd) if mxsa and shared else None
    otherStart = mxsaBase + 2 * half if mxsa and shared else activeEnd
    otherBase = _ceil_seg(otherStart) if isolate_operands else _align_paired(otherStart)
    otherEnd = otherBase + dOther + fOther
    if mxsa and not shared:
        mxsaBase = _align_paired(otherEnd)
    componentEnd = mxsaBase + 2 * half if mxsa and not shared else otherEnd
    stride = _align_paired(componentEnd - base)
    if isolate_operands:
        stride = _ceil_seg(base + stride) - base
    else:
        # Use one component stride for both operands. Each component-1 ping/pong
        # copy must start past the last segment occupied by the matching
        # component-0 copy, including padding. The natural stride already keeps
        # the intervening pair out of the way; only add a gap if needed.
        splitPairs = [(base, fActive, dActive)]
        if not shared:
            splitPairs.append((otherBase, fOther, dOther))
        if mxsa:
            splitPairs.append((mxsaBase, mxsa["mxsaHalfFootprintBytes"], half))
        for pairBase, size, bufferStride in splitPairs:
            for buffer in (0, 1):
                start = pairBase + buffer * bufferStride
                end = start + size  # Exclusive: an exact segment boundary is reusable.
                nextSegmentStart = _ceil_seg(end)
                stride = max(stride, nextSegmentStart - start)
    stride = _align_paired(stride)
    offsets["ldsBase" + active] = base
    offsets["ldsBase" + other] = otherBase
    offsets["bufferStride" + active] = dActive
    offsets["bufferStride" + other] = dOther
    if state.get("LDSSegmentBRotate"):
        # Preserve logical DS half selection while VGPR bases bridge the common
        # physical stride. Rotation changes read order, never data placement.
        offsets["readStrideBytesB"] = original.get("readStrideBytesB", original["writeStrideBytes"])
    offsets["writeStrideBytes"] = stride
    end = base + stride + dActive + fActive if shared else otherBase + stride + dOther + fOther
    if mxsa:
        offsets.update(mxsa, ldsBaseMXSA=mxsaBase, bufferStrideMXSA=half,
                       mxsaStrideBytes=stride)
        end = mxsaBase + stride + 2 * half
    for tc in ("MXSA", "MXSB"):
        if "ldsBase" + tc in original and not (tc == "MXSA" and mxsa):
            size = int(state["LdsNumElementsAligned" + tc])
            scaleBase = _align_paired(end)
            offsets["ldsBase" + tc] = scaleBase
            offsets["bufferStride" + tc] = _align_paired(size)
            end = scaleBase + offsets["bufferStride" + tc] + size
    offsets["pairedBuffers"] = True
    offsets["pairedUsedBytes"] = end
    offsets["pairedOperandIsolation"] = isolate_operands
    # WTCB selects the component in the base address. Only interleaved B
    # needs DS offset windows for both components.
    if state.get("LDSSegmentBRotate"):
        # B rotation uses two logical halves, not the ordinary physical windows.
        offsets.pop("readAddressWindowsB", None)
    elif not shared and state["MIWaveGroup"] == [2, 2] and not _coarse(state, "B"):
        windows = set(range((fOther - 1)//SEG + 1))
        if not state.get("_WaveTileContiguousB"):
            windows.update(range(stride//SEG, (stride + fOther - 1)//SEG + 1))
        offsets["readAddressWindowsB"] = sorted(windows)
    return offsets if offsets["pairedUsedBytes"] <= state["MaxLDS"] else None


def paired_buffer_layout_reason(state, offsets):
    """Validate physical placement, independently of the read-conflict policy.

    Footprints retain their existing internal padding. This checks every ping/pong
    start (including MX scales), allocation overlap and the LDS budget;
    it does not replace the TDM padding-phase or per-instruction read checks.
    """
    regions = []
    for tc in ("A", "B", "MXSA", "MXSB"):
        if tc in ("A", "B"):
            shared = offsets.get("aBaseline" if tc == "A" else "bBaseline", False)
            size = _tensor_footprint(state, tc) if shared else _footprint(state, tc)
            components = 1 if shared else 2
        else:
            if "ldsBase" + tc not in offsets:
                continue
            split = tc == "MXSA" and offsets.get("mxsSplitA", False)
            size = offsets["mxsaHalfBytes"] if split else int(state["LdsNumElementsAligned" + tc])
            components = 2 if split else 1
        base = offsets.get("ldsBase" + tc, state["LdsOffsetA"])
        bufferStride = offsets["bufferStride" + tc]
        if size <= 0:
            return "%s has an empty paired footprint" % tc
        for component in range(components):
            for buffer in (0, 1):
                stride = offsets["mxsaStrideBytes"] if tc == "MXSA" and offsets.get("mxsSplitA") else offsets["writeStrideBytes"]
                start = base + component * stride + buffer * bufferStride
                name = "%s%d %s" % (tc, component, "pong" if buffer else "ping")
                if start < 0 or start % 256:
                    return "%s start %d is not a non-negative 256-byte-aligned address" % (name, start)
                regions.append((start, start + size, name))
    regions.sort()
    for left, right in zip(regions, regions[1:]):
        if left[1] > right[0]:
            return "%s overlaps %s" % (left[2], right[2])
    if regions[-1][1] > state["MaxLDS"]:
        return "paired layout exceeds MaxLDS"
    if regions[-1][1] > offsets["pairedUsedBytes"]:
        return "paired footprint exceeds pairedUsedBytes"
    return None
