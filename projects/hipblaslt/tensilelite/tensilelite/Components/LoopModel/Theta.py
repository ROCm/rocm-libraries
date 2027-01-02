# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build the LoopModel theta and target facts once per kernel."""

from contextlib import contextmanager

from ...Common.MxScaleLayout import mxFreeTile
from ...Component import Component
from ...ExecutionPolicy import isPersistent
from ...LoopModel import adapter as _adapter
from ...LoopModel.adapter import METADATA, params_to_theta
from ...LoopModel.quantities import build_S
from .. import TDMSplit as _tdm_split
from ..LocalRead import LocalReadMFMA
from ..TDMFuse import liveGroups, tdmWavePartition, tdmWaveSeparated
from .Order import axes as order_axes


def writer_facts(writer):
  """Plain values read off the writer. Does not assign writer fields."""
  if writer is None:
    states = debug = None
  else:
    states = getattr(writer, "states", None)
    debug = getattr(writer, "debugConfig", None)
  return {
      "kernel_name": getattr(states, "kernelName", None),
      "asm_caps": getattr(states, "asmCaps", {}) or {},
      "reg_caps": getattr(states, "regCaps", None),
      "valu_alloc": getattr(states, "loopModelValuAlloc", {}) or {},
      "inc_lds_buf_switch": bool(getattr(states, "IncLdsBufSwitch", False)),
      "force_generate": bool(getattr(debug, "forceGenerateKernel", False)),
  }


@contextmanager
def namingSolution(kernel_name, kernel=None):
  """Re-raise anything the model refuses with the SOLUTION it came from.

  θ and GIR are pure in the Solution and never learn its name, so a bare refusal costs a bisect
  to place.  Naming it at the two writer-facing entry points keeps the model ignorant and the
  message useful.  The flag makes it idempotent: the inner builder names it, the outer passes it
  through rather than saying it twice.

  NAMING ONLY -- THE CLASS IS THE RAISER'S.  A `ValueError` means the decoder and the traversal
  disagree, and it stops the run so the disagreement gets repaired; stating VgprGroup/VgprAlloc
  does not make it any less of a defect, so this must not downgrade one to a skip.  A site that
  genuinely refuses a request raises `RuntimeError` itself, where the reason is known.
  """
  try:
    yield
  except (ValueError, RuntimeError) as error:
    if getattr(error, "_ulmNamedSolution", False):
      raise
    # No parameter list appended: the refusals already name the operand and the value that could not
    # be met, and a kernel-wide roll-call next to a per-operand message reads as a contradiction.
    named = type(error)("%s\n  solution: %s" % (
        error, kernel_name or "<unnamed solution>"))
    named._ulmNamedSolution = True
    raise named from error


def _lookup_theta_cache(writer, key):
  cache = getattr(writer, "_loopModelThetaCache", None)
  if cache is not None and cache[0] == key:
    return cache[1]
  return None


def _store_theta_cache(writer, key, pair):
  writer._loopModelThetaCache = (key, pair)


def loopModelTheta(writer, kernel):
  """`(theta, S)` for this kernel, cached on the writer."""
  facts = writer_facts(writer)
  key = facts["kernel_name"] or id(kernel)
  cached = _lookup_theta_cache(writer, key)
  if cached is not None:
    return cached
  with namingSolution(facts["kernel_name"] or "<unnamed solution>", kernel):
    caps = facts["asm_caps"] or {}
    spans = _mxs_spans(writer, kernel, caps)
    pair = thetaFromState(kernel, {"asmCaps": caps}, mxsSpans=spans)
  _store_theta_cache(writer, key, pair)
  return pair


def _mxs_spans(writer, kernel, asmCaps):
  """The caller's half-wave spans. ``thetaFromState`` does not ask the writer."""
  pt = kernel.get("ProblemType") or {}
  wanted = [
      (tc, tile01) for tc, tile01, mx in (
          ("MXSA", 0, "MXBlockA"), ("MXSB", 1, "MXBlockB"))
      if int(pt.get(mx, 0) or 0)
  ]
  if not wanted:
    return {}
  try:
    reader = Component.LocalRead.find(writer)
  except (AttributeError, KeyError, TypeError):
    return {}
  return {
      tc: reader.getMxsTileSpanInfo(kernel, tc, tile01, asmCaps)
      for tc, tile01 in wanted
  }


def mxScaleUnit(kernel, tc) -> int:
  """Bytes of one scale block along K -- `MatrixInstK // MXBlock{A,B}`, 0 when undeclared."""
  mxBlock = int(kernel["ProblemType"].get("MXBlock%s" % tc[-1], 0) or 0)
  return int(kernel["MatrixInstK"]) // mxBlock if mxBlock > 0 else 0


def mxScaleBlockWidth(writer, kernel, tc, lrvw, asmCaps=None):
  """VGPRs one `ds_read` of `tc` writes, or None when the shape is not covered.

  The authority is the `localReadInstruction` that `initLocalReadMemoryInstruction` selects, and
  neither it nor `tP["MX"]` exists yet: both are assigned in `_initKernel` after θ is cached.
  The width is therefore reconstructed from the Solution keys that decide it, every one of which
  is itself a pure function of the Solution.
  """
  if not lrvw:
    return None
  parent = tc[-1]                                   # "MXSA" -> "A"
  pt = kernel["ProblemType"]
  try:
    bpeDS = int(pt["DataTypeMXS%s" % parent].numBytes())
  except Exception:
    return None                                     # unknown scale type -> no map, not a guess
  if bpeDS != 1:
    # Only E8M0 maps directly to a representable block width. A wider element
    # would require the real pool lookup.
    return None
  caps = asmCaps if asmCaps is not None else (writer_facts(writer)["asm_caps"] or {})
  # THE SCALE'S OWN READ WIDTH, which is what `localReadMX` and `getMxsTileSpanInfo` read.  It
  # equals the parent's by derivation (`VectorWidthMXSA = VectorWidthA`); naming the scale keeps
  # the modelled merge tied to the emitter that produces it rather than to a sibling tensor.
  vw = int(kernel["VectorWidth%s" % tc])
  if mxFreeTile(kernel, tc) > 1:
    # 2D: `localReadMX` reads ONE scale row -- `bytesThisLoad = mxUnit` into a single VGPR --
    # because the VectorWidth wave tiles in that MXBlockFree row group share that one E8.
    # It is NOT the 1D width below, which gives each tile its own byte.
    mxUnit = mxScaleUnit(kernel, tc)
    return min(mxUnit / 4.0, 4.0) if mxUnit > 0 else None
  if kernel.get("UnrollMajorLDS%s" % tc):
    width = lrvw * bpeDS / 4.0
    if caps.get("HasWMMA_V3") and kernel.get("MXScaleFormat") == "InMemorySwizzle":
      width *= vw
  else:
    width = vw * bpeDS / 4.0
  if width <= 0:
    return None
  return min(width, 4.0)                            # the pool's widest LocalRead is b128


def mxScaleTilesPerRead(writer, kernel, tc, lrvw, mxUnit, asmCaps=None) -> int:
  """Scale TILES one `ds_read` of `tc` covers -- `blockWidth * 4 // mxUnit`.

  A shape not covered returns 1, supplying no map, and `leaves.emitLdsReadTile` keeps its own
  coverage.
  """
  if mxFreeTile(kernel, tc) > 1:
    # 2D: the single scale row that read loads covers the whole VectorWidth of free tiles,
    # so the tile count comes from the group it serves, not from the bytes it moved.
    return max(1, int(kernel["VectorWidth%s" % tc]))
  blockWidth = mxScaleBlockWidth(writer, kernel, tc, lrvw, asmCaps=asmCaps)
  if mxUnit <= 0 or blockWidth is None:
    return 1
  return max(1, int(blockWidth * 4) // mxUnit)


def loopModelTarget(kernel, asmCaps, mxsSpans):
  """Target facts θ cannot see -- the domain its fields are chosen from.

    ReadVectorElems    elements one instruction moves per lane, per operand.
    ReadInstances      tiles one cooperative instruction merges, per operand.
    ReadAgentGroup     sub-agents those merged tiles are distributed over, per operand.
                       θ derives the carrier/slot map from the two.

  ``asmCaps`` and ``mxsSpans`` are the caller's. This function does not read a writer.
  """
  elems, instances, agentGroup, coverageStride = {}, {}, {}, {}
  pt = kernel["ProblemType"]
  spans = mxsSpans or {}
  for tc, tile01, mx in (("MXSA", 0, "MXBlockA"), ("MXSB", 1, "MXBlockB")):
    if not int(pt.get(mx, 0) or 0):
      continue
    mxUnit = int(kernel["MatrixInstK"]) // int(pt[mx])
    lrvw = int(kernel.get("LocalReadVectorWidthMXS", 0) or 0)
    if mxUnit <= 0 or lrvw <= 0:
      continue
    # Use the instruction width rather than lrvw. An InMemorySwizzle read is
    # VectorWidth times wider.
    blockWidth = mxScaleBlockWidth(None, kernel, tc, lrvw, asmCaps=asmCaps)
    elems[tc] = int(blockWidth * 4) if blockWidth is not None else lrvw
    tiles = mxScaleTilesPerRead(None, kernel, tc, lrvw, mxUnit, asmCaps=asmCaps)
    span = spans.get(tc)
    # TileSpan partitions the half-wave: one ds_load holds blocks 2g and
    # 2g+1, so the carrier group spans two sub-agents.
    if span:
      tiles *= 2
    partner = 2 if span else 0
    instances[tc] = int(tiles)
    agentGroup[tc] = int(partner)
    # `mxsTileSpanScaleSel` puts the partner block VectorWidth tiles away, not next door.
    coverageStride[tc] = max(1, int(span["vectorWidth"])) if span else 1
  return {"ReadVectorElems": elems, "ReadInstances": instances,
          "ReadAgentGroup": agentGroup, "ReadCoverageStride": coverageStride}

# --- solution vocabulary -------------------------------------------

def _shape_params(elem_bytes, kernel, mi, wt0, wt1):
    """The kernel's own shape: instruction, depth, fans, vector widths, prefetch depths."""
    return {
        "MatrixInstruction": mi,
        "DepthU": kernel["DepthU"],
        # Each group walks its own slice of the chunk, so the nest is that much shorter.
        "LocalSplitU": max(1, int(kernel.get("LocalSplitU", 1) or 1)),
        "MIWaveTile": [wt0, wt1],
        # A derived Solution spells the instruction [M,N,K,B], so `mi[7:9]` never fires.
        "MIWaveGroup": list(kernel.get("MIWaveGroup")
                            or (mi[7:9] if len(mi) >= 9 else [1, 1])),
        "ElemBytes": max(1, elem_bytes),
        "PrefetchGlobalRead": kernel.get("PrefetchGlobalRead", 2),
        # Both spellings: the solution keeps the pair only where the operands differ.
        "PrefetchLocalRead": kernel.get("PrefetchLocalRead", 1),
        "PrefetchLocalReadA": kernel.get("PrefetchLocalReadA", -1),
        "PrefetchLocalReadB": kernel.get("PrefetchLocalReadB", -1),
        "ClusterLocalRead": kernel.get("ClusterLocalRead", 0),
        "ClusterLocalReadA": kernel.get("ClusterLocalReadA", -1),
        "VgprGroupA": kernel.get("VgprGroupA", -1),
        "VgprGroupB": kernel.get("VgprGroupB", -1),
        "VgprAllocA": kernel.get("VgprAllocA", -1),
        "VgprAllocB": kernel.get("VgprAllocB", -1),
        "VgprAllocExplicitA": bool(kernel.get("VgprAllocExplicitA", False)),
        "VgprAllocExplicitB": bool(kernel.get("VgprAllocExplicitB", False)),
        "ClusterLocalReadB": kernel.get("ClusterLocalReadB", -1),
        # The BITMASK and its two bits. Always 0 under UseLoopModel: the request was already
        # spent on PrefetchLocalRead/VgprGroup/VgprAlloc.
        "HalfPLR": kernel.get("_HalfPLR", 0),
        "HalfPLRA": bool(kernel.get("HalfPLRA", int(kernel.get("_HalfPLR", 0) or 0) & 0x1)),
        "HalfPLRB": bool(kernel.get("HalfPLRB", int(kernel.get("_HalfPLR", 0) or 0) & 0x2)),
        # DERIVED by Solution, not asked for: HalfPLR and RAP both turn it on.
        "SuppressNoLoadLoop": bool(kernel.get("SuppressNoLoadLoop", False)),
        # Whether the modelled region is the WHOLE loop nest, or a tail runs past it.
        "NoTailLoop": bool(kernel.get("NoTailLoop", False)),
        # Persistent workgroup execution policy (outer tile loop around K).
        "Persistent": bool(isPersistent(kernel)),
        "PrefetchAcrossPersistent": bool(kernel.get("PrefetchAcrossPersistent", False)),
        "ReuseAcrossPersistent": int(kernel.get("ReuseAcrossPersistent", 0) or 0),
        "RAPNumResidentKTiles": int(kernel.get("_RAPNumResidentKTiles", 0) or 0),
        "GlobalReadVectorWidthA": kernel.get("GlobalReadVectorWidthA", 8) or 8,
        "GlobalReadVectorWidthB": kernel.get("GlobalReadVectorWidthB", 8) or 8,
        "VectorWidthA": kernel.get("VectorWidthA", 2) or 2,
        "VectorWidthB": kernel.get("VectorWidthB", 2) or 2,
        "LocalReadVectorWidth": kernel.get("LocalReadVectorWidth", 4) or 4,
        "DirectToVgprA": bool(kernel.get("DirectToVgprA", False)),
        "DirectToVgprB": bool(kernel.get("DirectToVgprB", False)),
        "WaveSeparateGlobalReadA": kernel.get("WaveSeparateGlobalReadA", 0),
        "WaveSeparateGlobalReadB": kernel.get("WaveSeparateGlobalReadB", 0),
        "InnerUnroll": kernel.get("InnerUnroll", 1) or 1,
        "NumLdsBlk": kernel.get("NumLdsBlk", 2),
        "1LDSBuffer": kernel.get("1LDSBuffer", 0),
        # A compressed (sparse) operand stores half the dense K, and SourceSwap has already
        # swapped the pair, so the stated count is the authority over the instruction shape.
        "MIInputPerThreadA": int(kernel.get("MIInputPerThreadA", 0) or 0),
        "MIInputPerThreadB": int(kernel.get("MIInputPerThreadB", 0) or 0),
        # Metadata's own shape.  Its tile is `MIInputPerThreadMetadata` bytes and its vector
        # width is the parent's, both already derived by `assignDerivedParameters`.
        "MIInputPerThreadMetadata": int(kernel.get("MIInputPerThreadMetadata", 0) or 0),
        "VectorWidthMetadata": int(kernel.get("VectorWidthMetadata", 1) or 1),
    }


def _movement_params(kernel, target):
    """What the target and the layout supply: fusion, agents, splits, the coverage."""
    return {
        "TDMFuse": int(kernel.get("TDMFuse", 0) or 0),
        # A fuse is a wave selection between the movements the TDM makes, so theta needs to know
        # which tensors it moves -- `enableTDM{A,B}` is the resolved form of `TDMInst`.
        "TDMInst": ((0x01 if kernel.get("enableTDMA") else 0)
                    | (0x02 if kernel.get("enableTDMB") else 0)
                    or int(kernel.get("TDMInst", 0) or 0)),
        "NumWaves": kernel.get("NumWaves", 1),
        "TDMSplit": _tdm_split.split_factors(kernel) or [1, 1, 1, 1],
        "TDMSplitA": int(kernel.get("TDMSplitA", 0) or 0),
        "TDMSplitB": int(kernel.get("TDMSplitB", 0) or 0),
        "TDMSplitWaveRegions": [_tdm_split.wave_region_span(kernel, "A"),
                                _tdm_split.wave_region_span(kernel, "B")],
        # The extra WMMA axes, which TDMSplit pins where it splits and leaves free where it does not.
        "WmmaFactorM": int(kernel.get("WmmaFactorM", -1) or -1),
        "WmmaFactorN": int(kernel.get("WmmaFactorN", -1) or -1),
        "WmmaFactorK": int(kernel.get("WmmaFactorK", -1) or -1),
        "MXBlockA": int(kernel["ProblemType"].get("MXBlockA", 0) or 0),
        "MXBlockB": int(kernel["ProblemType"].get("MXBlockB", 0) or 0),
        "Sparse": int(kernel["ProblemType"].get("Sparse", 0) or 0),
        "LoopOrder": kernel["LoopOrder"],
        "ReadVectorElems": _read_vector_elems(kernel, target),
        "ReadCoverage": _read_coverage(kernel, target),
        # The half-wave fold is LocalRead.getMxsTileSpanInfo. A target that already
        # states ReadInstances / ReadAgentGroup keeps those values.
        "ReadInstances": dict({tc: f[0] for tc in ("MXSA", "MXSB")
                         for f in (_mxs_fold(kernel, tc),) if f[0] > 1},
                        **((target or {}).get("ReadInstances", {}) or {})),
        "ReadAgentGroup": dict({tc: f[1] for tc in ("MXSA", "MXSB")
                         for f in (_mxs_fold(kernel, tc),) if f[1] > 1},
                        **((target or {}).get("ReadAgentGroup", {}) or {})),
        # How far the sub-agent partner is. The fold alone cannot say it, and at 1 -- every
        # shape before TileSpan at VectorWidth > 1 -- the derived coverage is unchanged.
        "ReadCoverageStride": dict((target or {}).get("ReadCoverageStride", {}) or {}),
    }


def kernel_to_params(kernel, target=None) -> dict:
    """Translate a TensileLite Solution dict into the decoder's TensileLite-param dict."""
    mi = list(kernel["MatrixInstruction"])
    wt0 = kernel.get("MIWaveTileA", kernel.get("MIWaveTile", [1, 1])[0])
    wt1 = kernel.get("MIWaveTileB", kernel.get("MIWaveTile", [1, 1])[1]
                     if isinstance(kernel.get("MIWaveTile"), (list, tuple)) else 1)

    try:
        elem_bytes = int(kernel["ProblemType"]["DataType"].numBytes())
    except Exception:
        elem_bytes = 2

    p = _shape_params(elem_bytes, kernel, mi, wt0, wt1)
    p.update(_movement_params(kernel, target))
    return p


def _mxs_fold(kernel, tc):
    """The MX scale read fold as `(merged, agents)`.

    CONTIGUOUS: ``VectorWidth{tc}`` adjacent tiles. DISTRIBUTED: the half-wave pair
    ``LocalReadMFMA.getMxsTileSpanInfo`` reports, block ``2g`` and ``2g+1``.
    """
    contiguous = max(1, int(kernel.get("VectorWidth%s" % tc, 1) or 1))
    tile01 = 0 if str(tc).endswith("A") else 1
    asked = kernel
    isa = kernel.get("ISA")
    if isinstance(isa, list):
        asked = dict(kernel)
        asked["ISA"] = tuple(isa)
    caps = asked.get("asmCaps") or {}
    try:
        info = LocalReadMFMA.getMxsTileSpanInfo(asked, tc, tile01, caps)
    except (KeyError, TypeError, ZeroDivisionError):
        info = None
    distributed = 2 if info else 1
    return (contiguous * distributed, distributed if distributed > 1 else 0)


def _read_coverage(kernel, target) -> dict:
    return dict((target or {}).get("ReadCoverage", {}) or {})


def _read_vector_elems(kernel, target) -> dict:
    """{operand: elements one shared->register instruction moves per lane} --'s coverage domain."""
    out = dict((target or {}).get("ReadVectorElems", {}) or {})
    pt = kernel.get("ProblemType", {})
    for operand_letter, mx in (("MXSA", "MXBlockA"), ("MXSB", "MXBlockB")):
        if operand_letter in out or not int(pt.get(mx, 0) or 0):
            continue
        if kernel.get("UnrollMajorLDS%s" % operand_letter, kernel.get("UnrollMajorLDSA", 1)):
            out[operand_letter] = int(kernel.get("LocalReadVectorWidthMXS", 0) or 0) or 1
        else:
            out[operand_letter] = 1
    # ONE TILE PER READ.  Metadata's element is a byte, so `MIInputPerThreadMetadata` bytes IS
    # one instruction tile; the wider `LocalReadVectorWidthMetadata` is the LDS layout's vector,
    # which the read may not exceed without folding tiles the loop order need not visit together.
    if METADATA not in out and int(pt.get("Sparse", 0) or 0):
        out[METADATA] = max(1, int(kernel.get("MIInputPerThreadMetadata", 0) or 0))
    return out


def apply_component_facts(kernel, *, fanM, fanN, substeps):
    """The order, fuse rows, and wave partitions ``params_to_theta`` consumes.

    Called with the same ``LoopIters`` and wave-tile keys ``_build_ord`` used to
    hand to ``Order.axes``.
    """
    facts = dict(kernel)
    params = dict(facts)
    params["LoopIters"] = substeps
    params["MIWaveTileA"] = fanM
    params["MIWaveTileB"] = fanN
    facts["OrderShape"] = order_axes(params)
    hasMXA = bool(int(facts.get("MXBlockA", 0) or 0))
    hasMXB = bool(int(facts.get("MXBlockB", 0) or 0))
    view = _adapter._fuse_view(hasMXA, hasMXB, facts)
    separated = bool(tdmWaveSeparated(view))
    facts["FuseView"] = view
    facts["WaveSeparated"] = separated
    facts["FuseRows"] = list(liveGroups(view) if separated else ())
    facts["WavePartitions"] = {
        name: len(tdmWavePartition(view, name)[1])
        for name in ("A", "B", "MXSA", "MXSB", "Metadata")
    }
    return facts


def thetaFromState(state, isaInfo=None, *, mxsSpans=None):
    """The only construction of ``(theta, S)`` from a solution state.

    ``isaInfo`` carries ``asmCaps`` when the caller has them. ``mxsSpans`` is
    the per-operand half-wave span the caller computed.
    """
    info = isaInfo or {}
    caps = info.get("asmCaps", info) if isinstance(info, dict) else {}
    if not isinstance(caps, dict):
        caps = {}
    target = loopModelTarget(state, caps, mxsSpans or {})
    theta = params_to_theta(kernel_to_params(state, target=target))
    S, _floor = build_S(theta)
    return theta, S


_adapter._component_facts.impl = apply_component_facts
_adapter.kernel_to_params = kernel_to_params
