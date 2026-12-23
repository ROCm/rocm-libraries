# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pure arithmetic for per-tile LDS addresses."""

from __future__ import annotations

from ..Common.MxScaleLayout import mxLdsKStride, mxTdmTileM
from ..Components.TDMSplit import AXIS_MT, split_packs_lds

# Bytes per register.
BPR = 4

# Lanes sharing one range of K positions in the unroll axis.
LANE_INTERLEAVE = 2


def read_fragments(blockWidth, bpeDS, blockElems: int, inputPerThUnroll: int, matrixInstK: int,
                   laneInterleave: int = LANE_INTERLEAVE) -> tuple:
    """Return ``(unroll_elements, register_offset)`` pairs for one local-read act.

    `blockElems` is the ELEMENT run a lane holds before the next thread group's range begins;
    `inputPerThUnroll // blockElems` such runs tile the lane's K span.
    """
    vwTrLoad = int(blockWidth * BPR / bpeDS)
    nInner = blockElems // vwTrLoad if vwTrLoad else 0
    nOuter = inputPerThUnroll // blockElems if blockElems else 0
    regSpan = int(inputPerThUnroll * bpeDS // BPR)
    if not (nInner and nOuter) or nOuter * nInner * int(blockWidth) != regSpan:
        raise NotImplementedError(
            "local-read fragments do not tile the tile's registers (%s x %s x blockWidth %s != "
            "%s; inputPerThUnroll=%s, blockElems=%s, vwTrLoad=%s, bpeDS=%s)"
            % (nOuter, nInner, blockWidth, regSpan, inputPerThUnroll, blockElems, vwTrLoad, bpeDS))
    if nOuter * nInner * vwTrLoad * laneInterleave != matrixInstK:
        raise NotImplementedError(
            "local-read fragments do not cover MatrixInstK (%s x %s x %s elems x %s lanes != %s; "
            "blockElems=%s, bpeDS=%s)"
            % (nOuter, nInner, vwTrLoad, laneInterleave, matrixInstK, blockElems, bpeDS))
    return tuple(((v + i * nInner * laneInterleave) * vwTrLoad,
                  int(blockWidth) * (v + nInner * i))
                 for i in range(nOuter) for v in range(nInner))


def region_split_is_packed(unrollMajor: bool, nsplit: int, axis=AXIS_MT) -> bool:
    """Return whether TDMSplit creates separately packed LDS regions."""
    return nsplit > 1 and split_packs_lds(axis, unrollMajor)


def region_row_elems(extent: int, ldsPad: int, unrollMajor: bool, nsplit: int, axis=AXIS_MT) -> int:
    """Row length, in elements, along the LDS image's INNER axis -- of ONE REGION when the split
    packs regions separately, of the whole tile otherwise.
    """
    packed = region_split_is_packed(unrollMajor, nsplit, axis)
    return (extent // max(1, nsplit) if packed else extent) + ldsPad


def gfx1250_lds_address(*,
                        r_idx: int,
                        ti_idx: int,
                        tile_offset: int,
                        local_read_offset: int,
                        local_read_vector_width: int,
                        num_element_per_read: int,
                        unroll_stride: int,
                        tile_stride: int,
                        matrix_inst_to: int,
                        vector_width: int,
                        bpe_ds: float,
                        unroll_major: bool,
                        is_mxs: bool = False,
                        split_inner_extent: int = 0,
                        nsplit: int = 1,
                        split_axis=AXIS_MT,
                        split_boundary_bytes: int = 0) -> tuple:
    """Return ``(byte_offset, region_jump)`` for one gfx1250 LDS read.

    With ``nsplit == 1`` the jump is 0 and the offset is the historical scalar.
    A packed split folds the inner coordinate and returns the padded-block jump
    separately so the caller can add it after LDS padding.
    """
    if is_mxs:
        inc = r_idx * num_element_per_read * unroll_stride
        return int((inc + tile_offset + local_read_offset) * bpe_ds), 0
    if unroll_major:
        inner_elems = (r_idx * num_element_per_read * unroll_stride * 2
                       + local_read_offset)
        region, inner = fold_inner_offset(
            inner_elems, split_inner_extent, True, nsplit, split_axis)
        inc = inner + ti_idx * matrix_inst_to * vector_width * tile_stride
        return (int((inc + tile_offset) * bpe_ds),
                region * split_boundary_bytes)
    inc = ((r_idx // local_read_vector_width)
           * unroll_stride * local_read_vector_width)
    inc += r_idx * num_element_per_read * unroll_stride
    region, inner = fold_inner_offset(
        tile_offset + local_read_offset, split_inner_extent,
        False, nsplit, split_axis)
    return int((inc + inner) * bpe_ds), region * split_boundary_bytes


def fold_inner_offset(innerElems: int, extent: int, unrollMajor: bool, nsplit: int,
                      axis=AXIS_MT) -> tuple:
    """`(region, innerInRow)` -- split an INNER-axis element offset into the region it lands in and
    its position inside that region.  The counterpart of `region_row_elems`: that shortens the row,
    this says which row-block a coordinate past the end belongs to.
    """
    if not region_split_is_packed(unrollMajor, nsplit, axis):
        return (0, innerElems)
    span = max(1, extent // max(1, nsplit))
    return (int(innerElems) // span, int(innerElems) % span)


def addr_coord_on_split_axis(within: int, flat: int, ctx) -> int:
    """Select the within-region or flat coordinate for a split axis."""
    return within if region_split_is_packed(
        ctx.unrollMajor, ctx.nsplit, getattr(ctx, "splitAxis", AXIS_MT)) else flat


def free_position(ctx, t: int) -> int:
    """This wave-tile's ELEMENT POSITION on the free axis -- the same in either layout.

    The distribution is BY VECTOR GROUP: `vw` adjacent tiles, then the next group starts one
    wave-group further along.  Where that position lands in the LDS image is the layout's
    business (`tile_row`); the position itself is not, which is why `wave_region_span`,
    `localReadDo` and this module can all ask for it and get one answer.

    A contiguous operand gives the wave its own run of instruction rows or columns instead of
    a share of each wave-group, which moves only the GROUP JUMP: the within-group step stays 1, so this
    is the same expression with `matrixInstT * vw` for the row shape.  That is `localReadDo`'s
    contiguous arm (`vCols = vIdx*matrixInstT*vw`, `offset_val = (eIdx + vCols)*tileStride`) and
    `localReadMX`'s (`mStep = matrixDim*vw`) stated once -- both take that arm BEFORE the
    segment-interleave ones, which is why the caller zeroes the seg terms alongside.
    """
    vw = max(1, ctx.vectorWidth)
    group = ctx.MIWaveGroupShape[ctx.tile01] if ctx.MIWaveGroupShape else vw
    rowShape = (getattr(ctx, "contiguousRowShape", 0)
                or getattr(ctx, "segRowShape", 0) or group)
    return (t // vw) * rowShape + (t % vw)


def macro_tile_extent(ctx) -> int:
    """The operand's free-axis extent, derived so a context need not carry it twice."""
    mt = getattr(ctx, "macroTile", 0)
    if mt:
        return int(mt)
    vw = max(1, ctx.vectorWidth)
    group = ctx.MIWaveGroupShape[ctx.tile01] if ctx.MIWaveGroupShape else vw
    return max(1, int(ctx.miWaveTileAxis) // vw) * int(group)


def tile_row(ctx, t: int) -> int:
    """Where wave-tile `t` sits along the LDS image's OUTER-indexed coordinate.

    unroll-major `[free][unroll]` : the free axis IS the outer one, so the row is the free
        position and the caller multiplies it by the row length.
    tile-major   `[unroll][free]` : the free axis is the INNER one and has stride 1, so the
        position folds into its region and the caller multiplies by 1.  The region term is
        `region_bytes`, exactly as `localReadDo`'s `splitRegionOfTile` computes it.

    Both arms return the free position; only the split fold differs, because only a packed
    split shortens the row this coordinate runs along.
    """
    pos = free_position(ctx, t)
    if ctx.unrollMajor:
        return pos
    _region, inRow = fold_inner_offset(pos, macro_tile_extent(ctx), False, ctx.nsplit,
                                       getattr(ctx, "splitAxis", AXIS_MT))
    return inRow


def mx_scale_segment_rows(macroTile: int, split: bool, mxTile: int = 1) -> int:
    """Free-axis SCALE rows that ONE SEGMENT of a scale tensor holds.

    A SUBSTEP STEPS THE SEGMENT, NOT THE MACRO TILE.  When `LDSSegmentInterleave` cuts MXSA into
    M-halves -- one per interleaved component, which the wave base jumps between -- a segment
    holds half the rows, and a substep stride taken from the whole tile lands the second substep
    at the END of the half instead of inside it.  `SolutionStructs.segment_interleave` sizes that
    half as `MacroTile0 * (DepthU // MXBlock) // 2`, so the halving has to appear here too.

    Rows are the SCALE's, not its parent's: a 2D tile packs `MacroTile / MXBlockFree` of them
    (`Solution._validateMX2DFreeTile`, and the TDM loads exactly that many), so stepping the
    macro tile overshoots by MXBlockFree.  1D is `mxTile == 1`, where the two agree.
    """
    return max(1, mxTdmTileM(int(macroTile), max(1, int(mxTile))) // (2 if split else 1))


def mx_scale_substep_stride(macroTile: int, mxUnit: int, bpeDS, split: bool,
                            mxTile: int = 1) -> int:
    """Bytes between one scale substep and the next, over the rows its segment holds.

    The row pitch is the scaffold's `mxLdsKStride`, so the reader and the writer cannot drift;
    only the segment halving is this side's.
    """
    rowPitch = mxLdsKStride(int(macroTile), max(1, int(mxTile)), int(mxUnit), swizzled=True)
    return int(max(1, rowPitch // (2 if split else 1)) * bpeDS)


def component_fold(ctx, row: int) -> tuple:
    """`(rowInComponent, componentBytes)` -- LDSSegmentInterleave stores an operand's two
    components `segWriteStrideBytes` apart, so a row past the end of component 0 belongs to
    component 1 and owes that jump.  Post-pad, exactly like `region_bytes`.
    """
    cols = getattr(ctx, "segCompCols", 0)
    if cols <= 0:
        return (row, 0)
    return (row % cols, (row // cols) * int(ctx.segWriteStrideBytes))


def tiles_per_region(ctx) -> int:
    """How many of this operand's wave tiles live in ONE TDMSplit region."""
    if getattr(ctx, "splitAxis", AXIS_MT) != AXIS_MT:
        return max(1, ctx.miWaveTileAxis)
    return max(1, ctx.miWaveTileAxis // max(1, ctx.nsplit))


def region_bytes(ctx, region: int) -> int:
    """Return the byte displacement from the LDS base to a split region."""
    if (not region_split_is_packed(ctx.unrollMajor, ctx.nsplit, getattr(ctx, "splitAxis", AXIS_MT))
            or not ctx.splitBoundaryBytes):
        return 0
    return int(region) * int(ctx.splitBoundaryBytes)


def seg_component_fold(waveCount: int, numComp: int, perWaveBytes: int, strideBytes: int):
    """`(wavesPerComp, withinBytes)` -- the write-side twin of `component_fold`.

    ``strideBytes`` is the jump between LDS components, so it is multiplied only by a component
    index. An operand carried by more waves than there are components has several waves inside
    one component; those step by ``withinBytes``. ``(1, 0)`` means one wave per component, where
    the flat ``wId * strideBytes`` is already correct.
    """
    del strideBytes
    wavesPerComp = max(1, int(waveCount) // max(1, int(numComp)))
    if wavesPerComp <= 1:
        return (1, 0)
    return (wavesPerComp, int(perWaveBytes))


def seg_interleave_row_shape(kernel, tc: str, tile01: int, groupShape: int) -> int:
    """The LDS row stride under ``LDSSegmentInterleave``, or 0 for the baseline layout.

    The interleave rides the segment jump on the wave stride, so a wave's tiles land on different
    rows than ``groupShape``, which decides whether its share crosses a TDMSplit region.
    """
    if kernel.get("LDSSegmentInterleave") not in (1, 2):
        return 0
    off = kernel.get("LDSSegInterleaveOffsets") or {}
    vw = int(kernel.get("VectorWidth%s" % tc) or 0)
    if vw <= 0 or int(kernel["MIWaveTile"][tile01]) // vw <= 1:
        return 0
    wg = max(1, int(kernel["MIWaveGroup"][tile01]))
    if off.get("portSplit%s" % tc, False):
        return groupShape // wg
    if off.get("componentSplit", False) and off.get("activeTC") == tc:
        return groupShape // max(1, wg // max(1, int(kernel["NumWaves"]) // 2))
    return 0
