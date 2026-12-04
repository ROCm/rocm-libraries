# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TensileLite Solution -> theta. The only place TensileLite vocabulary appears."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product as _product
from math import gcd as _gcd

from . import traversal as geometry
from .loopir import DS_LOAD, REGISTER, SHARED, Axis, Effect, Expr
from .theta import (AgentAssignment, AgentAxisAssignment, Fragment, Global,
                    RegionLayout, Shared, Trajectory, Operand, Theta, group_labels)
from .traversal import readahead_level
from ..Components import TDMSplit as _tdm_split
from ..Components.LoopModel import Order
from ..Components.TDMFuse import liveGroups, tdmWavePartition, tdmWaveSeparated
WAVE32 = 32  # gfx1250 wave width
REG_BYTES = 4  # gfx1250 register width in bytes

def _per_operand(kernel, base, operand, preset):
    value = kernel.get("%s%s" % (base, operand))
    return preset if value is None or value < 0 else int(value)


def _k_tiles(kernel):
    mi_k = kernel["MatrixInstruction"][2]
    return max(1, kernel["DepthU"] // mi_k) * kernel["InnerUnroll"]


def _frag_elems(kernel, free_mi, tc=None):
    """ELEMENTS one wave tile holds.  `MIInputPerThread{tc}` is the authority where it is stated:
    the shape below is the DENSE count, and a compressed operand stores half of it.
    """
    stated = int(kernel.get("MIInputPerThread%s" % tc, 0) or 0) if tc else 0
    if stated:
        return stated
    mi_k = kernel["MatrixInstruction"][2]
    mi_b = kernel["MatrixInstruction"][3] if len(kernel["MatrixInstruction"]) > 3 else 1
    return max(1, free_mi * mi_k * mi_b // WAVE32)


def _acc_frag_elems(kernel):
    mi_b = kernel["MatrixInstruction"][3] if len(kernel["MatrixInstruction"]) > 3 else 1
    return max(1, kernel["MatrixInstruction"][0] * kernel["MatrixInstruction"][1] * mi_b // WAVE32)


def _mx_frag_elems(kernel, free_mi, mxblock):
    data = _frag_elems(kernel, free_mi)
    dup = max(1, WAVE32 // max(1, kernel["MatrixInstruction"][0]))
    return max(1, data // max(1, mxblock) * dup)


#: Operands that ride a data tensor's walk rather than owning one: the MX scales, and a sparse
#: problem's metadata.  They share every structural rule -- never region-split, one fragment per
#: parent tile, a register ring derived from the parent's coverage -- and differ only in the
#: instruction the leaf finally emits.
COMPANIONS = ("MXSA", "MXSB", "Metadata")

METADATA = "Metadata"


def _is_companion(name) -> bool:
    return str(name) in COMPANIONS


def _metadata_parent(kernel) -> str:
    """The data tensor a sparse problem's metadata belongs to: B at `Sparse==2`, else A."""
    return "B" if int(kernel.get("Sparse", 0) or 0) == 2 else "A"


def _companion_parent(kernel, name) -> str:
    """The data tensor whose walk, regions and read parameters `name` rides."""
    return _metadata_parent(kernel) if str(name) == METADATA else str(name)[-1]


def _metadata_frag_elems(kernel) -> int:
    """Metadata ELEMENTS one wave tile holds.  `MIInputPerThreadMetadata` already counts the
    per-lane bytes of one instruction tile, and metadata's LDS element IS a byte.
    """
    return max(1, int(kernel.get("MIInputPerThreadMetadata", 0) or 0))


AXIS_NAMES = ["Ko", "Ki",
              "Mo", "Mi", "No", "Ni"]

# --- build -----------------------------------------------------------------


DEFAULTS = {
    "DepthU": 128, "MatrixInstruction": [16, 16, 64, 1], "MIWaveTile": [1, 2],
    "LoopOrder": "KMN",
    "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1, "HalfPLR": 0,
    "TDMInst": 3, "TDMSplit": [1, 1], "TDMSplitA": 0, "TDMSplitB": 0, "TDMIterateMode": 0,
    "WmmaFactorM": -1, "WmmaFactorN": -1, "WmmaFactorK": -1,
    "GlobalReadVectorWidthA": 8, "GlobalReadVectorWidthB": 8,
    "VectorWidthA": 2, "VectorWidthB": 2, "LocalReadVectorWidth": 4,
    "DirectToVgprA": False, "DirectToVgprB": False,
    "WaveSeparateGlobalReadA": 0, "WaveSeparateGlobalReadB": 0,
    "1LDSBuffer": 0, "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPad": 0,
    "InnerUnroll": 1, "ElemBytes": 2,
    "MXBlockA": 0, "MXBlockB": 0, "TDMFuse": 0,
    "NumWaves": 1,
    "PrefetchGlobalReadA": -1, "PrefetchGlobalReadB": -1,
    "PrefetchLocalReadA": -1, "PrefetchLocalReadB": -1,
    "ClusterLocalRead": 0, "ClusterLocalReadA": -1, "ClusterLocalReadB": -1,
    "VgprGroupA": -1, "VgprGroupB": -1, "VgprAllocA": -1, "VgprAllocB": -1,
    "VgprAllocExplicitA": False, "VgprAllocExplicitB": False,
    "LDSBufferA": -1, "LDSBufferB": -1,
    "LDSBufferMXSA": -1, "LDSBufferMXSB": -1, "LDSBufferMetadata": -1,
    "Sparse": 0, "MIInputPerThreadMetadata": 0, "VectorWidthMetadata": 1,
    "MIInputPerThreadA": 0, "MIInputPerThreadB": 0,
    "ReadVectorElems": {},
    "ReadCoverage": {},
    "PerRegionCompletion": False,
}


@dataclass(frozen=True)
class Splits:
    """TDMSplit axis factors plus the independent physical wave-to-region span."""
    aMT: int; bMT: int; aDU: int; bDU: int
    mSplit: int; nSplit: int  # the M/N region extent = that operand's MT split
    kSplit: int; kResA: int; kResB: int  # shared K link (gcd), then each operand's residual
    waveRegionsA: int; waveRegionsB: int  # regions one wave's read addresses may occupy


@dataclass(frozen=True)
class Ord:
    """The loop nest this LoopOrder gives: the axes in order, and each operand's regions."""
    ord_: list
    M_BCAST: set; N_BCAST: set
    aRegions: tuple; bRegions: tuple
    mInner: int; nInner: int
    #: {operand: {region axis: axis values ONE of its regions spans}} -- 1 when the axis value
    #: is the region index, >1 when the shared K walk steps finer than that operand splits.
    regionSpan: dict = None
    #: {operand: the extra axes its walk steps} -- its regions plus the factors with no storage.
    factorAxes: dict = None


@dataclass(frozen=True)
class OperandFragment:
    """One operand's register fragment, the elements it holds, and the LDS ring behind it."""
    fragment: object
    frag_elems: int
    regions: int          # how many storage regions its copy writes
    lds_buffers: int


@dataclass(frozen=True)
class Fragments:
    """The fragment of each operand, by name, plus the builder the MX scale rings reuse."""
    by_operand: dict
    reg_fragment: object

    def __getitem__(self, name) -> OperandFragment:
        return self.by_operand[name]


@dataclass(frozen=True)
class MovementInputs:
    """Target movement widths, grouping, and explicit coverage."""
    grvwA: int; grvwB: int; lrvw: int
    read_elements: dict; instances_per_instruction: dict; read_coverage: dict; agent_group_sizes: dict


def _read_params(p):
    """The Solution params this decode reads, with the defaults applied."""
    kernel = dict(DEFAULTS); kernel.update(p)
    matrix_instruction = kernel["MatrixInstruction"]
    substeps = _k_tiles(kernel)  # reduction substeps per kiter (DU/MI_K x InnerUnroll)
    elem_bytes = kernel["ElemBytes"]
    fanM, fanN = kernel["MIWaveTile"][0], kernel["MIWaveTile"][1]
    copy_depth = max(0, kernel["PrefetchGlobalRead"])
    read_depth = max(0, kernel["PrefetchLocalRead"])

    return copy_depth, read_depth, elem_bytes, fanM, fanN, kernel, substeps, matrix_instruction


def _read_splits(kernel):
    """TDMSplit region extents: per-operand MT, shared DU."""
    split_factors = kernel["TDMSplit"]
    if isinstance(split_factors, bool):
        split_factors = [2, 2] if split_factors else [1, 1]
    split_factors = list(split_factors) + [1] * (4 - len(split_factors))
    aMT, bMT, aDU, bDU = (max(1, split_factors[0]), max(1, split_factors[1]), max(1, split_factors[2]), max(1, split_factors[3]))
    mSplit, nSplit = aMT, bMT  # M region (A's fan), N region (B's fan)
    _split_wave_regions = list(kernel.get("TDMSplitWaveRegions", []) or []) + [0, 0]
    waveRegionsA = max(1, min(aMT, int(_split_wave_regions[0]) or aMT))
    waveRegionsB = max(1, min(bMT, int(_split_wave_regions[1]) or bMT))

    kSplit = _gcd(aDU, bDU)  # the shared link: both operands prefix it
    kResA = aDU // max(1, kSplit)  # A's own residual beyond the shared link
    kResB = bDU // max(1, kSplit)  # B's own residual

    return Splits(aMT, bMT, aDU, bDU, mSplit, nSplit, kSplit, kResA, kResB,
                  waveRegionsA, waveRegionsB)


def _build_ord(fanM, fanN, kernel, substeps, splits):
    """The six-mode loop order and each operand's regions."""
    params = dict(kernel)
    params["LoopIters"] = substeps
    params["MIWaveTileA"] = fanM
    params["MIWaveTileB"] = fanN
    shape = Order.axes(params)
    axis_values = shape["axes"]

    extents = {name: 1 for name in AXIS_NAMES}
    extents.update({
        str(name): max(1, int(extent))
        for name, extent in axis_values
    })
    axes = {name: Axis(name, extents[name]) for name in AXIS_NAMES}
    iter_mode = Axis("iter", 0)
    axes["iter"] = iter_mode
    ord_ = [iter_mode] + [
        axes[str(name)] for name, _extent in axis_values
    ]
    m_inner = extents["Mi"]
    n_inner = extents["Ni"]

    N_BCAST = {"No", "Ni"}  # A is broadcast over N modes
    M_BCAST = {"Mo", "Mi"}  # B is broadcast over M modes
    aRegions = shape["regions"]["A"]
    bRegions = shape["regions"]["B"]
    span = shape["span"]

    return Ord(ord_, M_BCAST, N_BCAST, aRegions, bRegions, m_inner, n_inner, span,
               shape.get("factor_axes") or {})


def _read_movements(kernel):
    """The per-hop payload the target supplies: vector widths, coverage, merge and span."""
    # --- hops (per-hop delta = retime) ------------------------------------------------
    grvwA, grvwB = kernel["GlobalReadVectorWidthA"], kernel["GlobalReadVectorWidthB"]
    lrvw = kernel["LocalReadVectorWidth"]

    read_elements = dict(kernel.get("ReadVectorElems", {}) or {})

    read_coverage = dict(kernel.get("ReadCoverage", {}) or {})

    instances_per_instruction = dict(kernel.get("ReadInstances", {}) or {})
    agent_group_sizes = dict(kernel.get("ReadAgentGroup", {}) or {})

    return MovementInputs(grvwA, grvwB, lrvw, read_elements,
                          instances_per_instruction, read_coverage, agent_group_sizes)


def _build_agent_assignment(movements, nest, kernel):
    """Build agent-axis assignments and adapter movement inputs."""

    def _partner(side, inner, outer, inner_extent):
        """The axis the HALF-WAVE PARTNER steps: the one at stride VectorWidthMXS in the walk.

        At width 1 that is the inner axis itself; once the width is the whole inner extent the
        partner is the axis outside it, and the inner axis stays entirely in the register file.
        """
        width = kernel.get("VectorWidthMXS" + side) or kernel.get("VectorWidth" + side) or 1
        width = max(1, int(width))
        return outer if width > 1 and width == int(inner_extent or 0) else inner

    agent_inputs = {
        "A": "Mi", "MXSA": _partner("A", "Mi", "Mo", nest.mInner),
        "B": "Ni", "MXSB": _partner("B", "Ni", "No", nest.nInner),
    }
    if int(kernel.get("Sparse", 0) or 0):
        # Metadata has no half-wave partner: one `ds_read` of it is one lane's own bytes, so it
        # steps its parent's inner free axis exactly as the parent does.
        agent_inputs[METADATA] = agent_inputs[_metadata_parent(kernel)]
    _by_mode = {}

    def _assign(axis, level, extent, origin):
        prev = _by_mode.get(axis)
        if prev is not None:
            if (prev.level, prev.extent) != (level, int(extent)):
                raise RuntimeError(
                    "axis %r assigned twice with different answers -- %s/%d from %s vs "
                    "%s/%d from %s. An axis has ONE agent level."
                    % (axis, prev.level, prev.extent, prev.origin, level, extent, origin))
            return
        _by_mode[axis] = AgentAxisAssignment(
            axis=axis, level=level, extent=int(extent), origin=origin)

    for _name, _free in agent_inputs.items():
        _sub = int(movements.agent_group_sizes.get(_name, 0) or 0)
        if _sub > 1 and _free:  # sub-wave: the distributed carrier coverage
            _assign(_free, "subwave", _sub, (_name, DS_LOAD))
    assignment = AgentAssignment(
        axis_assignments=tuple(_by_mode[m] for m in sorted(_by_mode)))

    def _configure_read(fragment, name, default):
        merged = max(1, int(movements.instances_per_instruction.get(name, 1) or 1))
        _free = agent_inputs.get(name)
        agent_group_size = (
            assignment.group_size_over({_free} if _free else set(), level="subwave")
            if int(movements.agent_group_sizes.get(name, 0) or 0) > 1 else 0)
        fragment.vector_elements = int(movements.read_elements.get(name, default) or default)
        fragment.instances_per_instruction = merged
        fragment.agent_group_size = agent_group_size
        fragment.agent_axis = _free if agent_group_size else None
        fragment.coverage = movements.read_coverage.get(name)
        if fragment.coverage is None:
            fragment.coverage = geometry.derive_transfer_coverage(fragment)
        return fragment

    return _configure_read, agent_inputs, assignment


def _build_fragments(kernel, matrix_instruction, nest, splits):
    """The operands: their paths, fragments, register widths and MX scale rings."""
    # --- register width: DERIVED, not a parameter
    def reg_fragment(bcast, grp_mode):
        return Fragment(broadcast_axes=set(bcast), parts=1, labels=group_labels(1),
                        grouping_mode=grp_mode, group_policy={"*": "pipeline"})

    fragA = reg_fragment(nest.N_BCAST, "Mi")
    fragB = reg_fragment(nest.M_BCAST, "Ni")

    fragElA = _frag_elems(kernel, matrix_instruction[0], "A")
    fragElB = _frag_elems(kernel, matrix_instruction[1], "B")
    splitA = splits.mSplit * splits.aDU
    splitB = splits.nSplit * splits.bDU

    numLdsBlk = kernel.get("NumLdsBlk", 2)
    ldsBufA = 0 if kernel["DirectToVgprA"] else _per_operand(kernel, "LDSBuffer", "A", numLdsBlk)
    ldsBufB = 0 if kernel["DirectToVgprB"] else _per_operand(kernel, "LDSBuffer", "B", numLdsBlk)
    ldsBufMXSA = _per_operand(kernel, "LDSBuffer", "MXSA", ldsBufA)
    ldsBufMXSB = _per_operand(kernel, "LDSBuffer", "MXSB", ldsBufB)
    metaParent = _metadata_parent(kernel)
    ldsBufMeta = _per_operand(kernel, "LDSBuffer", METADATA,
                              ldsBufB if metaParent == "B" else ldsBufA)
    for _name, _v in (("A", ldsBufA), ("B", ldsBufB),
                    ("MXSA", ldsBufMXSA), ("MXSB", ldsBufMXSB), (METADATA, ldsBufMeta)):
        if _v and _v > numLdsBlk:
            raise RuntimeError(
                "LDSBuffer%s=%d exceeds the kernel's allocated NumLdsBlk=%d -- the LDS allocation "
                "is sized by Solution.py against MaxLDS, so a deeper ring is an out-of-bounds LDS "
                "write, not a tighter schedule.  Raise 1LDSBuffer/DepthU so the allocation grows, "
                "or keep LDSBuffer%s <= %d." % (_name, _v, numLdsBlk, _name, numLdsBlk))
    return Fragments(reg_fragment=reg_fragment, by_operand={
        "A":    OperandFragment(fragA, fragElA, splitA, ldsBufA),
        "B":    OperandFragment(fragB, fragElB, splitB, ldsBufB),
        "MXSA": OperandFragment(None, 0, splitA, ldsBufMXSA),
        "MXSB": OperandFragment(None, 0, splitB, ldsBufMXSB),
        METADATA: OperandFragment(
            None, 0, splitB if metaParent == "B" else splitA, ldsBufMeta),
    })


def _build_operands(configure_read, elem_bytes, frags, movements, kernel, matrix_instruction,
                    nest, splits):
    """Build tensor identities and placement paths."""
    def region_layout(parent):
        is_a = parent == "A"
        return RegionLayout(
            axes=nest.aRegions if is_a else nest.bRegions,
            span=(nest.regionSpan or {}).get(parent, {}),
            free_split=max(1, splits.aMT if is_a else splits.bMT),
            wave_span=splits.waveRegionsA if is_a else splits.waveRegionsB,
            factor_axes=(nest.factorAxes or {}).get(parent, ()))

    def input_operand(name, free_mode, direct, copy_width, parent):
        spec = frags[name]
        fragment = spec.fragment
        fragment.fragment_elements = spec.frag_elems
        if direct:
            fragment.vector_elements = copy_width
            path = Trajectory(Global(), fragment)
        else:
            shared = Shared(vector_elements=copy_width, split=spec.regions,
                            ring_depth=spec.lds_buffers, regions=region_layout(parent))
            path = Trajectory(Global(), shared,
                              configure_read(fragment, name, movements.lrvw))
        return Operand(name, free_mode, trajectory=path, elem_bytes=elem_bytes)

    A = input_operand("A", "Mi", kernel["DirectToVgprA"], movements.grvwA, "A")
    B = input_operand("B", "Ni", kernel["DirectToVgprB"], movements.grvwB, "B")

    accumulator = Fragment(
        broadcast_axes={"Ko", "Ki"},
        fragment_elements=_acc_frag_elems(kernel))
    C = Operand("C", "Mi", trajectory=Trajectory(accumulator),
                elem_bytes=REG_BYTES, role="output")
    operands = [A, B, C]

    hasMXA, hasMXB = kernel["MXBlockA"] > 0, kernel["MXBlockB"] > 0

    def add_companion(name, free_mode, copy_width, broadcast, frag_elems, parent):
        fragment = frags.reg_fragment(broadcast, free_mode)
        fragment.fragment_elements = frag_elems
        # A COMPANION IS NEVER SPLIT, so it owns no STORAGE region axis -- but it rides its
        # parent's walk, so it steps the same FACTOR axis and its prefetch unit is cut the same way.
        shared = Shared(vector_elements=copy_width, ring_depth=frags[name].lds_buffers,
                        regions=RegionLayout(
                            factor_axes=(nest.factorAxes or {}).get(parent, ())))
        operands.append(Operand(
            name, free_mode,
            trajectory=Trajectory(Global(), shared,
                                  configure_read(fragment, name, movements.lrvw)),
            elem_bytes=1))

    if hasMXA:
        add_companion("MXSA", "Mi", movements.grvwA, nest.N_BCAST,
                      _mx_frag_elems(kernel, matrix_instruction[0], kernel["MXBlockA"]), "A")
    if hasMXB:
        add_companion("MXSB", "Ni", movements.grvwB, nest.M_BCAST,
                      _mx_frag_elems(kernel, matrix_instruction[1], kernel["MXBlockB"]), "B")
    if int(kernel.get("Sparse", 0) or 0):
        # THE METADATA IS ITS PARENT'S COMPANION, exactly as a scale is: one fragment per parent
        # tile, broadcast over the other tensor's free modes, riding the parent's factor walk.
        _parent = _metadata_parent(kernel)
        add_companion(
            METADATA, "Mi" if _parent == "A" else "Ni",
            movements.grvwA if _parent == "A" else movements.grvwB,
            nest.N_BCAST if _parent == "A" else nest.M_BCAST,
            _metadata_frag_elems(kernel), _parent)

    return hasMXA, hasMXB, operands


def _fuse_view(hasMXA, hasMXB, kernel):
    """The solution-shaped mapping `Components.TDMFuse` reads, built from the theta params.

    A row that needs scales the problem does not have declines and falls back to the default,
    which is `tdmGrouping`'s own answer rather than a second rule stated here.
    """
    tdmInst = int(kernel.get("TDMInst", 0) or 0)
    return {"TDMFuse": int(kernel.get("TDMFuse", 0) or 0),
            "NumWaves": max(1, int(kernel["NumWaves"])),
            "TDMInst": tdmInst,
            "enableTDMA": bool(tdmInst & 0x01), "enableTDMB": bool(tdmInst & 0x02),
            # AB_first accepts on the split and the path, so the view owes both.
            "UseLoopModel": True,
            "TDMSplitA": int(kernel.get("TDMSplitA", 0) or 0),
            "TDMSplitB": int(kernel.get("TDMSplitB", 0) or 0),
            "ProblemType": {"MXBlockA": hasMXA, "MXBlockB": hasMXB,
                            "Sparse": int(kernel.get("Sparse", 0) or 0)}}


def _build_fuse(hasMXA, hasMXB, kernel, operands):
    """The fusion pattern: which operands ride each movement, in issue order.

    A tuple with one member is a solo movement, which only a tensor ALREADY seated needs stating
    -- it is a later step of its set's walk.  A lone newcomer is simply unfused and carries none.
    """
    view = _fuse_view(hasMXA, hasMXB, kernel)
    present = {operand.name for operand in operands}
    rows = liveGroups(view) if tdmWaveSeparated(view) else ()
    groups, seated = [], set()
    for row in rows:
        members = [t for t in row if t in present]
        if len(members) > 1 or (members and set(members) <= seated):
            groups.append(members)
        seated.update(members)
    return view, groups


def _agent_spread(kernel, tile01):
    """`(vector width, agents on this axis, vector groups each holds)` for one free axis.

    The read-address terms the region derivation needs. One function because the effect
    predicate and the region layout each need them and must not disagree.
    """
    mi = list(kernel["MatrixInstruction"])
    wave_group = list(kernel.get("MIWaveGroup")
                      or (mi[7:9] if len(mi) >= 9 else [1, 1])) + [1, 1]
    wave_tile = list(kernel.get("MIWaveTile") or mi[5:7]) + [1, 1]
    parent = "A" if tile01 == 0 else "B"
    width = max(1, int(kernel.get("VectorWidth" + parent, 1) or 1))
    return (width,
            max(1, int(wave_group[tile01])),
            max(1, int(wave_tile[tile01]) // width))


def _assign_effects(operands, kernel, nest, splits):
    """Compile target read grouping into logical Effects.

    Vector widths and wave-tile sizes are consumed here and disappear. LoopIR
    stores only the resulting tile expression and predicate.
    """

    mi = list(kernel["MatrixInstruction"])
    wave_group = list(
        kernel.get("MIWaveGroup")
        or (mi[7:9] if len(mi) >= 9 else [1, 1])
    )
    wave_group += [1, 1]
    axis_extent = {
        axis.name: int(axis.extent.constant_value)
        for axis in nest.ord_
    }
    total_waves = max(1, int(kernel.get("NumWaves", 1) or 1))

    for operand in operands:
        if operand.name not in ("A", "B") + COMPANIONS:
            continue
        parent = _companion_parent(kernel, operand.name)
        tile01 = 0 if parent == "A" else 1
        free_role = "M" if parent == "A" else "N"
        free_split = (
            splits.aMT if parent == "A" else splits.bMT
        ) if operand.name in ("A", "B") else 1
        reduction_split = (
            splits.aDU if parent == "A" else splits.bDU
        ) if operand.name in ("A", "B") else 1
        width, wave_extent, groups = _agent_spread(kernel, tile01)
        wave_divisor = 1 if tile01 == 0 else max(1, int(wave_group[0]))
        wave_sensitive = (
            operand.trajectory.shared is not None and total_waves > 1
        )

        def make_effect(
            tile,
            wave,
            region=None,
            *,
            free_role=free_role,
            free_split=free_split,
            reduction_split=reduction_split,
            groups=groups,
            width=width,
            wave_extent=wave_extent,
            wave_divisor=wave_divisor,
            wave_sensitive=wave_sensitive,
            axis_extent=axis_extent,
        ):
            indices = tile.local_indices
            values = {
                axis.name: value
                for axis, value in zip(tile.operand.axes, indices)
            }
            semantic = (
                tile.operand[(wave, *indices)]
                if wave is not None and wave_sensitive
                else tile
            )
            split_name = free_role + "o"

            flat = Expr.constant(0)
            for name in (split_name, free_role + "i"):
                if name in values:
                    flat = flat * axis_extent[name] + values[name]
            wave_value = (
                (wave // wave_divisor) % wave_extent
                if wave is not None and wave_extent > 1
                else Expr.constant(0)
            )
            # A read group is region-pinned exactly when the split divides
            # numVectorsPerTile. Otherwise wave and vector-group jointly
            # select the producer region (the odd-G middle group included).
            pinned = wave_extent <= 1 or groups % free_split == 0
            if free_split > 1 and pinned and split_name in values:
                free_region = (
                    free_split * values[split_name]
                ) // max(1, axis_extent.get(split_name, 1))
            else:
                free_region = (
                    free_split * (wave_extent * (flat // width) + wave_value)
                ) // max(1, wave_extent * groups)

            if region is None or free_split * reduction_split <= 1:
                # A read names the region it SOURCES. The agent term can push that past the
                # region its own coordinate names, and carrying it on the semantic tile is what
                # lets the consumer see the crossing without re-deriving it.
                if (region is None and free_split > 1 and not pinned
                        and split_name in values
                        and wave is not None and wave_sensitive):
                    sourced = list(indices)
                    sourced[[a.name for a in tile.operand.axes].index(split_name)] = free_region
                    semantic = tile.operand[(wave, *sourced)]
                return Effect(semantic)
            reduction_region = Expr.constant(0)
            if reduction_split > 1 and "Ko" in values:
                reduction_region = (
                    reduction_split * values["Ko"]
                ) // axis_extent["Ko"]
            return Effect(
                semantic,
                free_region * reduction_split + reduction_region == int(region),
            )

        operand.effect = make_effect


def _read_off_requests(kernel, operands, outer_level, copy_depth, read_depth):
    """PrefetchGlobalRead becomes off(copy, iter); PrefetchLocalRead is a per-operand request."""
    read_requests = {}
    for operand in operands:
        copies = _per_operand(kernel, "PrefetchGlobalRead", operand.name, copy_depth)
        # A companion reads the local-read parameters of the tensor it belongs to.
        reads = _per_operand(kernel, "PrefetchLocalRead",
                             _register_side(kernel, operand.name) or operand.name, read_depth)
        if operand.movements and operand.movements[0].dst is SHARED and copies > 0:
            movement = operand.movements[0]
            movement.destination.offsets[outer_level] = copies
        if (operand.movements and operand.movements[-1].dst is REGISTER
                and operand.movements[-1].src is SHARED and reads > 0):
            read_requests[operand.name] = reads
    return read_requests


def _apply_companion_leads(theta, read_requests):
    """Replace a companion's inherited request with the lead its own coverage asks for."""
    for operand in theta.operands:
        lead = int(getattr(operand.fragment, "read_lead", -1)) if operand.fragment else -1
        if lead >= 0 and _is_companion(operand.name) and operand.name in read_requests:
            read_requests[operand.name] = lead


def _copy_wave_shares(view, groups, operands, waves):
    """How many waves cooperate on each operand's global->LDS copy."""
    names = {operand.name for operand in operands}
    share = {}
    for group in groups:
        for name in group:
            share[name] = max(1, len(tdmWavePartition(view, name)[1]))
    for name in names:  # an operand in no group keeps every wave
        if not any(name in group for group in groups):
            # UNLESS THE TABLE STILL SEATS IT.  No row names Metadata, but `tdmWavePartition`
            # gives it the even arm's half anyway, and the scaffold issues it on exactly those
            # waves -- so the model must share the copy the same way or it plans a wider one.
            share[name] = (max(1, len(tdmWavePartition(view, name)[1]))
                           if name == METADATA and tdmWaveSeparated(view) else waves)
    return {name: count for name, count in share.items() if name in names}


def _with_copy_shares(assignment, agent_inputs, shares):
    """Add copy-side wave assignments."""
    entries = tuple(AgentAxisAssignment(
                        axis=agent_inputs[name], level="wave", extent=count,
                        origin=(name, "copy"), role="copy")
                    for name, count in sorted(shares.items())
                    if name in agent_inputs and agent_inputs[name])
    return (AgentAssignment(
                axis_assignments=assignment.axis_assignments + entries)
            if entries else assignment)


def _build_theta(
    agent_inputs,
    copy_depth,
    read_depth,
    view,
    groups,
    kernel,
    nest,
    operands,
    assignment,
    validate_register_depths,
):
    """The retime matrix `off`, the copy-side wave partition, and the assembled Theta."""
    waves = max(1, int(kernel["NumWaves"]))
    read_requests = _read_off_requests(
        kernel, operands, nest.ord_[0].name, copy_depth, read_depth)
    if waves > 1:
        assignment = _with_copy_shares(
            assignment, agent_inputs, _copy_wave_shares(view, groups, operands, waves))
    theta = Theta(operands=operands, ord=tuple(nest.ord_), reg_bytes=REG_BYTES, lanes=WAVE32,
                  fused_copy_groups=groups, agent_assignment=assignment, wave_count=waves,
                  per_region_completion=bool(kernel["PerRegionCompletion"]),
                  suppress_no_load_loop=bool(kernel.get("SuppressNoLoadLoop", False)))
    for operand in theta.operands:
        if operand.movements and operand.fragment:
            operand.fragment.grouping_mode = geometry.grouping_mode_name(theta, operand)
    _set_register_depths(theta, kernel)
    _apply_companion_leads(theta, read_requests)
    _place_read_offsets(theta, read_requests)
    if validate_register_depths:
        _validate_register_depths(theta, kernel)
    return theta


#: an operand reads the PLR/CLR of the data tensor it belongs to
_REGISTER_SIDE = {"A": "A", "MXSA": "A", "B": "B", "MXSB": "B"}


def _register_side(kernel, name):
    """The data tensor whose PrefetchLocalRead/ClusterLocalRead/VgprAlloc `name` rides.

    Metadata's is not in the static map because it is the PROBLEM that decides it: `Sparse==2`
    compresses B, every other sparse problem A.
    """
    if str(name) == METADATA:
        return _metadata_parent(kernel) if int(kernel.get("Sparse", 0) or 0) else None
    return _REGISTER_SIDE.get(str(name))


def _unit_free_tiles(theta, operand) -> int:
    """FREE tiles one prefetch unit of `operand` holds -- the space a scale's coverage is in."""
    return geometry.product(
        extent for _name, extent in geometry.unit_free_modes(theta, operand))


def _equivalent_tile_coverage(theta, operand, fold_tiles) -> int:
    """Parent-equivalent tiles one read position covers: fold times distributed coverage."""
    coverage = geometry.read_merge(theta, operand)
    quantum = geometry.carrier_registers(theta, operand)
    if coverage % quantum:
        raise RuntimeError(
            "%s read coverage %d is not an integer multiple of its %d-tile quantum"
            % (operand.name, coverage, quantum)
        )
    return max(1, int(fold_tiles)) * (coverage // quantum)


def _read_carrier_key(theta, operand, coordinate):
    """The read instruction occurrence containing one logical tile."""
    varying = tuple(geometry.varying_axes(theta, operand))
    missing = [name for name in varying if name not in coordinate]
    if missing:
        raise RuntimeError(
            "%s companion walk has axes absent from its parent: %s"
            % (operand.name, ", ".join(missing))
        )
    group = int(geometry.group_index(theta, operand, coordinate))
    coverage = operand.trajectory.shared_read.coverage
    if coverage is None:
        return (("group", group),) + tuple(
            (name, int(coordinate[name])) for name in varying)
    candidates = {name for name, _extent in geometry.coverage_candidate_axes(theta, operand)}
    carrier = geometry.coverage_carrier_of(theta, operand, coverage, coordinate)
    if carrier is None:
        return (("group", group),) + tuple(
            (name, int(coordinate[name])) for name in varying)
    return (
        (("group", group),)
        + tuple((name, int(coordinate[name])) for name in varying if name not in candidates)
        + (("carrier", int(carrier)),)
    )


def _companion_read_lead_deltas(theta, parent, companion, parent_lead) -> tuple:
    """Directional carrier distances induced by the parent's PLR positions in actual LoopOrder.

    A folded carrier can contain parent positions whose required intervals reach different
    carriers. Enumerating them supplies the directional lower bound; `_set_register_depths`
    separately supplies the equivalent-tile-volume lower bound.
    """
    lead = max(0, int(parent_lead))
    if not lead:
        return (0,)
    parent_names = set(geometry.varying_axes(theta, parent))
    axes = [axis for axis in theta.inner_axes() if axis.name in parent_names]
    names = [axis.name for axis in axes]
    coordinates = [
        dict(zip(names, values))
        for values in _product(*[
            range(max(1, int(axis.extent.constant_value)))
            for axis in axes
        ])
    ]
    if not coordinates:
        return (lead,)

    labels = tuple(parent.fragment.groups()) or ("g0",)
    deltas = []
    for group_number, _label in enumerate(labels):
        group_walk = [
            coordinate
            for coordinate in coordinates
            if int(geometry.group_index(theta, parent, coordinate)) == group_number
        ]
        if not group_walk:
            continue
        keys = [_read_carrier_key(theta, companion, coordinate)
                for coordinate in group_walk]
        order = tuple(dict.fromkeys(keys))
        ordinal = {key: index for index, key in enumerate(order)}
        for index, source in enumerate(keys):
            source_ordinal = ordinal[source]
            for tile_distance in range(1, lead + 1):
                trip, target_index = divmod(index + tile_distance, len(keys))
                target = keys[target_index]
                deltas.append(max(
                    0,
                    trip * len(order) + ordinal[target] - source_ordinal,
                ))
    return tuple(deltas) or (lead,)


def _companion_read_lead(theta, parent, companion, parent_lead) -> int:
    """Minimum uniform carrier lead covering every directional parent displacement."""
    return max(0, max(_companion_read_lead_deltas(
        theta, parent, companion, parent_lead)))


def _set_register_depths(theta, kernel):
    """Apply the register values calculated by LoopModel.Registers."""

    def value(base, side):
        result = kernel.get(base + side)
        if result is None or int(result) == -1:
            raise RuntimeError(
                "%s%s was not calculated before theta construction"
                % (base, side))
        return int(result)

    # A COMPANION'S RING IS DERIVED, ITS PARENT'S IS GIVEN.  Only `VgprAllocA/B` are parameters,
    # so the data operands must be sized first and the companions read their covered tile count
    # off them.
    staged = [operand for operand in theta.operands
              if operand.movements and operand.fragment
              and _register_side(kernel, operand.name) is not None]
    staged.sort(key=lambda operand: _is_companion(operand.name))
    covered, lead_tiles = {}, {}

    for operand in staged:
        side = _register_side(kernel, operand.name)
        plr = value("PrefetchLocalRead", side)
        clr = value("ClusterLocalRead", side)
        vg = value("VgprGroup", side)
        # ONE BUFFER HOLDS `unit // vg` TILES.  `VgprGroup` cuts the buffer a prefetch unit fills,
        # and a carrier ring is that same cut made by the merge, so an operand that already has
        # one is not cut again.  Everything below is in TILES, so parent and companion are the
        # same statement at different granules.
        perBuffer = max(1, _unit_free_tiles(theta, operand)
                        // max(1, 1 if geometry.carrier_ring(theta, operand) else vg))
        if _is_companion(operand.name):
            # Follow the parent in TILE COVERAGE, not in buffer count: the buffers this operand
            # needs to span the tiles the parent's ring holds.  `fold_use_span` is how LONG, not
            # how much.
            # TWO THINGS AT ONCE, so take the larger: the ring must hold as many GENERATIONS as
            # the parent keeps (its depth in whole buffers, since `VgprGroup` cut them), and it
            # must SPAN the tiles that depth covers.  A unit as wide as the free walk divides to
            # one buffer and only the generation term is left -- which is the case the old
            # `unit < walk` guard existed to keep.
            tiles = int(covered.get(side, 0))
            generations = max(1, -(-value("VgprAlloc", side) // max(1, vg)))
            alloc = (max(generations, -(-tiles // perBuffer)) if tiles
                     else value("VgprAlloc", side))
            alloc = max(alloc, geometry.fold_use_span(
                theta, operand, operand.fragment.groups()[0]))
            # The directional walk below asks for group/carrier identities, so it must see the
            # same grouping the final ring will use. A carrier ring already applies the merge's
            # cut and therefore does not inherit the parent's VG a second time.
            if geometry.carrier_ring(theta, operand):
                vg = 1
            operand.fragment.vgpr_group = vg
            # BOTH BOUNDS ARE REQUIRED. Coverage volume alone loses direction when a fold and
            # LoopOrder disagree; direction alone under-counts a wide parent prefetch unit (the
            # f8maf7 MXSA regression). Choose the least lead satisfying both.
            required = int(lead_tiles.get(side, 0))
            per_lead = _equivalent_tile_coverage(theta, operand, perBuffer)
            coverage_lead = -(-required // per_lead) if required else plr
            directional_lead = _companion_read_lead(
                theta, theta.op(side), operand, plr)
            operand.fragment.read_lead = max(coverage_lead, directional_lead)
            # Stated on the FRAGMENT: `VgprAllocA/B` are parameters a user writes, and a derived
            # value put beside them would be read back as one.
            operand.fragment.coverage_tiles = tiles
        else:
            alloc = value("VgprAlloc", side)
        clamped = (clr and not bool(kernel.get("VgprAllocExplicit" + side, False))) \
            or int(getattr(operand.fragment, "agent_group_size", 0) or 0) > 0
        # VA counts BUFFERS and VG cuts the buffer, so the period it is clamped against has to be
        # in buffers too -- `_ring_period` reads this off the fragment, so it must be set first.
        operand.fragment.vgpr_group = vg

        def _depth(capacity):
            """The ring this operand ends up with if a slot holds `capacity` carriers."""
            operand.fragment.carrier_slot = int(capacity)
            return min(alloc, geometry._ring_period(theta, operand)) if clamped else alloc

        if geometry.carrier_ring(theta, operand):
            # The slot a merged read lands in is a layout choice; once it needs more buffers than
            # the whole walk did it has changed the rotation, so fall back to one slot per walk.
            fine = geometry.carrier_slot_capacity(theta, operand)
            whole = geometry.carrier_total(theta, operand)
            fine_depth, whole_depth = _depth(fine), _depth(whole)
            capacity, depth = ((fine, fine_depth) if fine_depth <= whole_depth
                               else (whole, whole_depth))
            operand.fragment.carrier_slot = int(capacity)
        else:
            operand.fragment.carrier_slot = 0
            depth = min(alloc, geometry._ring_period(theta, operand)) if clamped else alloc
        unit = geometry.prefetch_unit_tiles(theta, operand)
        if vg > 1 and unit % vg:
            raise RuntimeError(
                "VgprGroup%s=%d does not divide %s's %d-tile prefetch unit under this loop "
                "order." % (side, vg, operand.name, unit))
        operand.fragment.ring_depths = {
            label: depth for label in operand.fragment.groups()}
        if not _is_companion(operand.name):
            covered[side] = perBuffer * max(1, int(depth))
            lead_tiles[side] = (
                _equivalent_tile_coverage(theta, operand, perBuffer) * max(0, plr)
            )

def _validate_register_depths(theta, kernel):
    def value(base, side):
        result = kernel.get(base + side)
        if result is None or int(result) == -1:
            raise RuntimeError(
                "%s%s was not calculated before theta construction"
                % (base, side))
        return int(result)

    for operand in theta.operands:
        if not (operand.movements and operand.fragment):
            continue
        if operand.name not in ("A", "B"):
            continue
        side = _REGISTER_SIDE.get(operand.name)
        if side is None:
            continue
        allocated = value("VgprAlloc", side)
        # One buffer holds one group's prefetch unit, so PLR units in flight need PLR buffers --
        # capped by the ring, which is every unit the operand has to prefetch. The exact
        # region/multi-copy correctness floor is owned by GIR's register-dataflow verifier.
        required = min(value("PrefetchLocalRead", side),
                       geometry._ring_period(theta, operand))
        if allocated < required:
            raise RuntimeError(
                "VgprAlloc%s=%d cannot hold the %d prefetch unit(s) PrefetchLocalRead%s asks "
                "for, so %s's read-ahead would be shortened to %d"
                % (side, allocated, required, side, operand.name, allocated))


def params_to_theta(p: dict, *, validate_register_depths=True) -> Theta:
    """Translate a TensileLite parameter dictionary into Theta."""
    copy_depth, read_depth, elem_bytes, fanM, fanN, kernel, substeps, matrix_instruction = _read_params(p)
    splits = _read_splits(kernel)
    nest = _build_ord(fanM, fanN, kernel, substeps, splits)
    movements = _read_movements(kernel)
    configure_read, agent_inputs, assignment = _build_agent_assignment(movements, nest, kernel)
    frags = _build_fragments(kernel, matrix_instruction, nest, splits)
    hasMXA, hasMXB, operands = _build_operands(
        configure_read, elem_bytes, frags, movements, kernel, matrix_instruction, nest, splits)
    _assign_effects(operands, kernel, nest, splits)
    view, groups = _build_fuse(hasMXA, hasMXB, kernel, operands)
    theta = _build_theta(
        agent_inputs,
        copy_depth,
        read_depth,
        view,
        groups,
        kernel,
        nest,
        operands,
        assignment,
        validate_register_depths,
    )
    return theta


def _place_read_offsets(theta, requests):
    for operand in theta.operands:
        depth = requests.get(operand.name, 0)
        if depth <= 0:
            continue
        axis = readahead_level(theta)
        if axis is None:  # no intra-region axis this operand advances along
            continue
        movement = operand.trajectory.fragment_fill
        movement.destination.offsets[axis[0]] = depth


# --- solution --------------------------------------------------------------

def _shape_params(elem_bytes, kernel, mi, wt0, wt1):
    """The kernel's own shape: instruction, depth, fans, vector widths, prefetch depths."""
    return {
        "MatrixInstruction": mi,
        "DepthU": kernel["DepthU"],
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
        # The MX half-wave fold is DERIVED from the kernel, not only supplied by a target: one
        # ds_load carries blocks 2g and 2g+1 across the two half-waves, over a sub-agent span.
        "ReadInstances": dict({tc: f[0] for tc in ("MXSA", "MXSB")
                         for f in (_mxs_fold(kernel, tc),) if f[0] > 1},
                        **((target or {}).get("ReadInstances", {}) or {})),
        "ReadAgentGroup": dict({tc: f[1] for tc in ("MXSA", "MXSB")
                         for f in (_mxs_fold(kernel, tc),) if f[1] > 1},
                        **((target or {}).get("ReadAgentGroup", {}) or {})),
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
    """The MX scale read fold as `(merged, agents)` -- how many tiles one ds_read carries, and
    over how many sub-agents.

    TWO folds compose.  CONTIGUOUS: one wide ds_read covers `VectorWidth{tc}` adjacent tiles, whose
    scales are contiguous in LDS (`tilePerRead` in `leaves.buildMxScaleReadContext`).  DISTRIBUTED:
    the half-wave pair below, block `2g` low and `2g+1` high -- paper 2.2's scattered carrier group.
    """
    contiguous = max(1, int(kernel.get("VectorWidth%s" % tc, 1) or 1))
    distributed = _mxs_tile_span(kernel, tc)
    merged = contiguous * distributed
    return (merged, distributed if distributed > 1 else 0)


def _mxs_tile_span(kernel, tc) -> int:
    """The MX scale half-wave fold: `2` when one ds_load carries two scale blocks, else 1.

    theta's own form of `LocalRead.getMxsTileSpanInfo`.  One instruction holds block `2g` on the
    lower half-wave and `2g+1` on the upper, so it is a DISTRIBUTED carrier group -- merged tiles
    over a sub-agent span -- and modelling it here lets GIR carry one Move per instruction.
    """
    tile01 = 0 if tc.endswith("A") else 1
    pt = kernel.get("ProblemType", {}) or {}
    if "MXS" not in tc or not int(pt.get("MXBlock%s" % tc[-1], 0) or 0):
        return 1
    if tuple(kernel.get("ISA") or ()) != (12, 5, 0) \
            or kernel.get("MXScaleFormat") != "InMemorySwizzle":
        return 1
    vw = int(kernel.get("VectorWidth%s" % tc, 0) or 0)
    wave_tile = (kernel.get("MIWaveTile") or [0, 0])[tile01]
    if vw < 1 or not wave_tile:
        return 1
    vectors = int(wave_tile) // vw
    if vectors < 2 or vectors % 2:
        return 1
    inst_t = kernel.get("MatrixInstM" if tile01 == 0 else "MatrixInstN")
    if not inst_t or int(inst_t) != int(kernel.get("WavefrontSize", 0) or 0) // 2:
        return 1
    return 2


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


