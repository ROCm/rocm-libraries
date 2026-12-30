# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The searched parameters of a zero-shot search, derived from TensileLite's parameter-space
catalog. In this code a searched parameter is a gene and one kernel's values of them its
genome; records and reports say searched parameters.

The catalog (``tensilelite.Kintsugi.space.catalog.build_catalog``) lists every solution parameter
the generator registers, with its typed domain, its default and how its neighbours are probed.
``classify`` gives each one exactly one role.

- ``searched`` is a gene. The domain is the catalog's, narrowed only by the rule the gene names
  (``SELECT``). Which values a target takes is TensileLite's call. Its validation accepts or
  refuses each candidate, and the assembler accepts or refuses the kernel (``Space.probe``).
- ``pinned`` is one value, with the reason.
- ``excluded`` is not a kernel choice of a zero-shot search, with the reason.

A catalog parameter without a role raises ``Unclassified``, so a parameter TensileLite adds has
to be classified before a search runs.

``Space`` is the gene set of one kernel family (``mi`` for matrix-instruction kernels, ``mac``
for vector kernels) on one target. It holds domains, moves, seeds and the record of what was
searched.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import dataclass

SCHEMA = "kintsugi.zero-shot-search-space/1"
# Catalog namespaces that hold kernel parameters, the registry and the keys the matrix
# instruction converts to.
NAMESPACES = ("solution", "mi")
MODES = ("mi", "mac")
DEFAULT = "<generator default>"


class Unclassified(ValueError):
    """A catalog parameter has no role, or a table names a parameter the catalog lacks."""


# --- the catalog -----------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def catalog(arch=None):
    """The parameter-space catalog of ``arch``, or of the base registry without one."""
    from tensilelite.Kintsugi.space.catalog import build_catalog

    return build_catalog(arch, capabilities={})


@functools.lru_cache(maxsize=None)
def parameters(arch=None):
    """``{name: field}`` of every kernel parameter of the catalog."""
    return {
        field["name"]: field
        for field in catalog(arch)["fields"]
        if field["namespace"] in NAMESPACES and field["block"] == "input"
    }


def registry(name, arch=None):
    """The values the catalog lists for a parameter (plain Python), or None if it lists none."""
    from tensilelite.Kintsugi.space.schema import untyped

    encoded = parameters(arch)[name]["domain"].get("values")
    return None if encoded is None else [untyped(value) for value in encoded]


def default_of(name, arch=None):
    from tensilelite.Kintsugi.space.schema import untyped

    return untyped(parameters(arch)[name].get("default"))


# --- genes -----------------------------------------------------------------------------------

# How a gene's domain follows from the catalog.
SELECT = {
    "registry": "every value the registry lists",
    "explicit": "the registry's values without its automatic ones (negative), which resolve to "
    "one of the others",
    "automatic or explicit": "0 leaves the parameter to the generator (its automatic value); "
    "else the registry's explicit values",
    "sides": "the side lengths of the registry's tiles",
    "third": "the third entries of the registry's work groups (LocalSplitU)",
    "threads": "thread grids whose work group the registry lists; reached by the catalog's "
    "wave-group moves",
    "waves": "wave grids whose thread count the WorkGroup registry lists at the smallest "
    "wavefront; reached by the catalog's wave-group moves",
    "positive": "positive integers: the catalog lists no registry for the matrix-instruction "
    "layout, so the generator and the kernel writer bound the tile per kernel",
    "shapes": "the matrix-instruction shapes of TensileLite's tables for the data types that the "
    "generator derives, the assembler accepts and Origami's hardware profile knows",
    "tiles": "macro tiles per side below which the kernel is not admitted (a size predicate "
    "Kintsugi writes; the catalog's domain is open)",
}
# How mutation moves a gene. ``tile``, ``group`` and ``scale`` are the catalog's own probe
# policies (wave_tile, wave_group, scale of structural_parameters.json).
STEPS = ("any", "adjacent", "scale", "tile", "group")
# The catalog's probe policy of a parameter and the step it corresponds to.
PROBE_STEP = {
    "registry": "any",
    "adjacent": "adjacent",
    "scale": "scale",
    "wave_tile": "tile",
    "wave_group": "group",
}


@dataclass(frozen=True)
class Gene:
    """One searched choice of a kernel family."""

    key: str  # genome key
    modes: tuple  # kernel families that can carry it
    parameters: tuple  # catalog parameters it sets; the first one carries the domain
    select: str  # SELECT rule
    step: str  # STEPS policy
    default: object = None  # value of a genome that does not name the gene
    reads: str = ""  # derived field that shows the value in effect ("" = no single field)
    feature: bool = False  # probed per target and seeded on legal parents
    prefer: object = None  # preferred where the cost model cannot tell the values apart
    why: str = ""


GENES = (
    Gene(
        "mi",
        ("mi",),
        (
            "MatrixInstruction",
            "MatrixInstM",
            "MatrixInstN",
            "MatrixInstK",
            "MatrixInstB",
            "MatrixInstBM",
            "MatrixInstBN",
            "MIBlock",
        ),
        "shapes",
        "any",
        reads="MatrixInstruction",
        feature=True,
        why="the instruction shape; the block factor is 1, as for every shape Origami's "
        "hardware profiles list",
    ),
    Gene(
        "wt0", ("mi",), ("MatrixInstruction", "MIWaveTile"), "positive", "tile", 1, "MIWaveTile.0"
    ),
    Gene(
        "wt1", ("mi",), ("MatrixInstruction", "MIWaveTile"), "positive", "tile", 1, "MIWaveTile.1"
    ),
    Gene("wg", ("mi",), ("MatrixInstruction", "MIWaveGroup"), "waves", "group", (1, 1)),
    Gene("tt0", ("mac",), ("ThreadTile",), "sides", "tile", 4, "ThreadTile.0"),
    Gene("tt1", ("mac",), ("ThreadTile",), "sides", "tile", 4, "ThreadTile.1"),
    Gene("wg", ("mac",), ("WorkGroup",), "threads", "group", (16, 16)),
    Gene("lsu", MODES, ("WorkGroup",), "third", "adjacent", 1, "LocalSplitU", feature=True),
    Gene("du", MODES, ("DepthU",), "explicit", "scale", 32, "DepthU"),
    Gene("pgr", MODES, ("PrefetchGlobalRead",), "registry", "adjacent", 1, "PrefetchGlobalRead"),
    Gene("lds1", ("mi",), ("1LDSBuffer",), "explicit", "any", 0, "1LDSBuffer"),
    Gene(
        "sk",
        MODES,
        ("StreamK", "TileProcessingStrategy", "WorkAssignment"),
        "registry",
        "any",
        0,
        "StreamK",
        feature=True,
        why="0 is a data-parallel kernel with the runtime's automatic split; 3, 4 and 5 are "
        "Stream-K with a static grid, a dynamic work queue and the hybrid of both",
    ),
    Gene(
        "grvw",
        ("mi",),
        ("GlobalReadVectorWidthA", "GlobalReadVectorWidthB", "AssertAnySizeLessThan"),
        "automatic or explicit",
        "adjacent",
        0,
        why="a narrow read serves a leading free size below the vector width and carries "
        "AssertAnySizeLessThan, because Origami's latency does not see the read width",
    ),
    Gene(
        "grvw",
        ("mac",),
        ("GlobalReadVectorWidthA", "GlobalReadVectorWidthB"),
        "explicit",
        "adjacent",
        1,
        "GlobalReadVectorWidthA",
    ),
    Gene(
        "vw", ("mac",), ("VectorWidthA", "VectorWidthB"), "explicit", "adjacent", 1, "VectorWidthA"
    ),
    Gene(
        "gate",
        ("mac",),
        ("AssertSizeGreaterThan",),
        "tiles",
        "adjacent",
        0,
        why="Origami rejects every vector kernel, so the runtime launches the admitted kernel "
        "of highest tile intensity; a size predicate keeps a large tile off sizes it would leave idle",
    ),
    Gene("dtl", MODES, ("DirectToLds",), "registry", "any", 0, "DirectToLds", feature=True),
    Gene("dtva", MODES, ("DirectToVgprA",), "registry", "any", False, "DirectToVgprA", True),
    Gene("dtvb", MODES, ("DirectToVgprB",), "registry", "any", False, "DirectToVgprB", True),
    Gene("swap", MODES, ("SourceSwap",), "registry", "any", False, "SourceSwap", feature=True),
    Gene("subtile", MODES, ("UseSubtileImpl",), "registry", "any", False, "UseSubtileImpl", True),
    Gene(
        "tlds",
        MODES,
        ("TransposeLDS",),
        "registry",
        "any",
        -1,
        "TransposeLDS",
        feature=True,
        why="which dimension the LDS is laid out along; Origami reads the layout "
        "(UnrollMajorLDSA/B) and ranks 2 above the automatic layout at some sizes",
    ),
    Gene(
        "ldstr",
        MODES,
        ("LDSTrInst",),
        "registry",
        "any",
        False,
        "LDSTrInst",
        feature=True,
        why="the LDS transpose-read instruction; Origami reads it (enableLDSTrA/B) and ranks it "
        "above the plain read at some sizes where the target has it",
    ),
    Gene(
        "dual",
        MODES,
        ("UseDualFMAC",),
        "registry",
        "any",
        False,
        "UseDualFMAC",
        feature=True,
        prefer=True,
        why="no cost model reads it. TensileLite's registry documents the dual-issue form as "
        "twice the FMA issue rate (Common/ValidParameters.py, UseDualFMAC), so it is requested "
        "wherever the generator keeps it",
    ),
)
# Size gates of a vector kernel, in macro tiles per side.
GATES = (0, 1, 2, 4)
# Seed lattices, where a search starts. The domain, not the lattice, bounds what mutation reaches.
SEED_OCTAVES = {
    "mi": {"wt": (1, 8), "du": (16, 256)},
    "mac": {"tt": (2, 16), "du": (8, 32)},
}
SEED_WAVE_SIDE, SEED_WAVES = 4, 8  # seed wave groups have sides up to 4 and at most 8 waves
# Seed work groups of a vector kernel, whole wave32 waves, square and skewed, 128-512 threads.
MAC_SEED_GROUPS = (
    (16, 16),
    (32, 8),
    (8, 32),
    (16, 8),
    (8, 16),
    (32, 4),
    (64, 4),
    (32, 16),
    (16, 32),
    (64, 2),
)
# Legal parents each value of a feature gene is seeded on.
FEATURE_SEEDS = 32
# How candidates the cost model cannot tell apart are ranked.
BLIND_RULE = (
    "Kernels whose model inputs agree on every training size (latency, admission, utility, "
    "macro tile and occupancy) form one class. The search uses a class's first-derived member, "
    "so it does not depend on which variants of a kernel exist. The library holds the member "
    "with the fewest searched kernel-feature parameters away from their preferred value (the "
    "generator's default unless the parameter's entry names another with its source; the matrix "
    "instruction is not counted). The choice is made on the training sizes, before the final "
    "test sample is evaluated."
)


def gene(mode, key):
    for item in GENES:
        if item.key == key and mode in item.modes:
            return item
    raise KeyError(f"{mode} kernels have no searched parameter {key!r}")


def genes_of(mode):
    return {item.key: item for item in GENES if mode in item.modes}


# --- pinned and excluded parameters ------------------------------------------------------------

EXCLUDED = {
    "ISA": "the target: set from the architecture, not chosen",
    "CustomKernel": "names a hand-written kernel file; a zero-shot search reads no kernel "
    "sources and synthesizes every kernel",
    "AssertAIGreaterThanEqual": "written by the selection, not searched: the arithmetic-"
    "intensity band of a vector library's kernel (Synthesis.choose_bands)",
    "AssertAILessThanEqual": "written by the selection, not searched: the arithmetic-intensity "
    "band of a vector library's kernel (Synthesis.choose_bands)",
    "MacroTile": "a consistency check of the tile the searched tile parameters produce (the "
    "generator rejects a mismatch); never an input",
}
# Why whole families stay at one value. ``model`` families hold parameters Origami's cost model
# reads; each such parameter is listed in MODEL_PINNED with its own reason.
_FAMILIES = {
    "predicate": "a size or stride predicate narrows the requests a kernel serves. A zero-shot "
    "library serves every packed size, so none is set beyond the size predicates the searched "
    "parameters write",
    "cache": "a cache-control modifier of loads and stores. The umbrella parameters "
    "(NonTemporal, TemporalHint, NonVolatile) stay automatic, which leaves each tensor's "
    "modifier at the generator's default",
    "loop": "how the loop body is laid out and scheduled. Origami costs a loop from its tile, "
    "depth and read path, not from the instruction order, so the generator's default layout "
    "is kept",
    "lds": "the LDS layout. The automatic values size it from the tile; the explicit layout "
    "parameters keep the generator's default",
    "store": "the store and epilogue code path: the generator's default",
    "address": "addressing and register conventions of the kernel: the generator's default",
    "dispatch": "how workgroups are mapped onto the device. The runtime decides the grid per "
    "request; the stored mapping keeps the generator's default",
    "streamk": "a refinement of a Stream-K kernel (atomics, work stealing, fix-up order, "
    "XCC mapping). The Stream-K mode is the searched parameter; its refinements keep the "
    "generator's default",
    "mx": "MX operands and scales: owned by the MX stage of the problem-type coverage check, not "
    "a choice of a plain GEMM kernel",
    "sparse": "structured-sparse inputs are an excluded problem axis; the kernel side stays off",
    "a2a": "fused all-to-all GEMM is an excluded problem axis; the kernel side stays off",
    "tdm": "the tensor data mover and the GL2 prefetch need capabilities (HasTDM, "
    "HasGlobalPrefetch) that TensileLite refuses a kernel without; off, which is the "
    "generator's default",
    "precision": "a variant of the gfx1250 matrix-instruction loop for 8-bit float inputs that "
    "flips signs along the K chain so that rounding errors cancel, at the cost of extra "
    "instructions or twice the matrix-instruction work. A zero-shot search ranks kernels by "
    "speed, so the variant stays off, which is the generator's default",
}
_PINNED_FAMILIES = {
    "predicate": (
        "AssertSummationElementMultiple",
        "AssertFree0ElementMultiple",
        "AssertFree1ElementMultiple",
        "AssertSizeEqual",
        "AssertSizeLessThan",
        "AssertStrideAEqual",
        "AssertStrideBEqual",
        "AssertStrideCEqual",
        "AssertStrideDEqual",
        "AssertAlphaValue",
        "AssertStrideAMultiple",
        "AssertStrideBMultiple",
        "AssertTensorBytesLessThan",
    ),
    "cache": (
        "NonTemporalE",
        "NonTemporalD",
        "NonTemporalC",
        "NonTemporalA",
        "NonTemporalB",
        "NonTemporalWS",
        "TemporalHintE",
        "TemporalHintGate",
        "TemporalHintD",
        "TemporalHintC",
        "TemporalHintA",
        "TemporalHintB",
        "TemporalHintWS",
        "NonVolatileE",
        "NonVolatileGate",
        "NonVolatileD",
        "NonVolatileC",
        "NonVolatileA",
        "NonVolatileB",
        "NonVolatileWS",
    ),
    "loop": (
        "UnrollLoopSwapGlobalReadOrder",
        "SwapGlobalReadOrder",
        "PrefetchGlobalReadA",
        "PrefetchGlobalReadB",
        "PrefetchLocalRead",
        "ClusterLocalRead",
        "SuppressNoLoadLoop",
        "SwInstructionPrefetch",
        "ExpandPointerSwap",
        "ScheduleGlobalRead",
        "ScheduleLocalWrite",
        "GlobalReadPerMfma",
        "InterleaveAlpha",
        "OptNoLoadLoop",
        "InnerUnroll",
        "WaveSplitK",
        "ExtraLatencyForLR",
        "TailloopInNll",
        "PostLoopStoreInNll",
        "UsePLRPack",
        "StinkyTofuParameters",
        "StinkyTofuRegisterAllocation",
        "UseLoopModel",
        "LoopModelAutoSelect",
    ),
    "lds": (
        "LDSSegmentInterleave",
        "LDSSegmentARotate",
        "LDSSegmentBRotate",
        "LDSTrStoreShuffle",
    ),
    "store": (
        "BufferStore",
        "CompactLoopStore",
        "StoreCachelineAlign",
        "MagicDivAlg",
        "StoreRemapVectorWidth",
        "StorePriorityOpt",
        "NumElementsPerBatchStore",
        "StoreSyncOpt",
        "GroupLoadStore",
        "ActivationFuncCall",
        "ActivationAlt",
        "ConvertAfterDS",
        "AdaptiveGemm",
        "AdaptiveGemmGSUA",
        "AdaptiveGemmNTAB",
    ),
    "address": (
        "WaveSeparateGlobalReadA",
        "WaveSeparateGlobalReadB",
        "BufferLoad",
        "UseInstOffsetForGRO",
        "Use64bShadowLimit",
        "MIArchVgpr",
        "NumLoadsCoalescedA",
        "NumLoadsCoalescedB",
        "PreloadKernArgs",
        "ForceDisableShadowInit",
    ),
    "dispatch": (
        "GlobalSplitUAlgorithm",
        "StaggerU",
        "StaggerUStride",
        "StaggerUMapping",
        "GlobalSplitUCoalesced",
        "GlobalSplitUWorkGroupMappingRoundRobin",
        "WorkGroupMapping",
        "WorkGroupMappingXCC",
        "SpaceFillingAlgo",
        "SFCWGM",
        "MaxOccupancy",
        "ClusterDim",
    ),
    "streamk": (
        "PrefetchAcrossPersistent",
        "ReuseAcrossPersistent",
        "StreamKForceDPOnly",
        "StreamKAtomic",
        "WorkQueueStealing",
        "StreamKWorkStealing",
        "PersistentXCCMapping",
        "StreamKXCCMapping",
        "StreamKFixupTreeReduction",
    ),
    "mx": (
        "MXScaleVgprInterleaveExtraVgpr",
        "DirectToVgprMXSA",
        "DirectToVgprMXSB",
        "Use64bShadowLimitMX",
        "AssertMXScalesPreSwizzled",
        "NonTemporalMXSA",
        "NonTemporalMXSB",
        "TemporalHintMXSA",
        "TemporalHintMXSB",
        "NonVolatileMXSA",
        "NonVolatileMXSB",
        "MXScaleFormat",
        "MXLoadInst",
    ),
    "sparse": (
        "DirectToVgprSparseMetadata",
        "DirectToLdsMetadata",
        "NonTemporalMetadata",
        "TemporalHintMetadata",
        "NonVolatileMetadata",
        "Sparse",
    ),
    "a2a": ("A2ASubRounds", "A2APeerGroups"),
    "tdm": (
        "PrefetchGL2",
        "PrefetchGL2Inc64Bit",
        "PrefetchGL2SAddr",
        "TDMPlusLdsBuf",
        "TDMInst",
        "TDMSplit",
        "TDMLoadWaveSync",
        "TDMStoreInst",
        "TDMFuse",
        "HalfPLR",
        "TDMIterateMode",
    ),
    "precision": ("WmmaHiPrec",),
}
# Pins whose value is not the catalog default, with their own reason.
PINNED = {
    "GlobalSplitU": (
        -1,
        "the runtime's automatic split, which sizes the split to each request's grid and the "
        "device's compute units; a stored split is one value for every size a kernel serves. "
        "Origami's runtime ranking does not read a stored split. A Stream-K kernel omits it and "
        "the generator stores 0",
    ),
    "ScheduleIterAlg": (
        {"mi": DEFAULT, "mac": 1},
        "the generator's default for matrix-instruction kernels. A vector kernel takes 1: the "
        "generator refuses the default there (schedules 2 and 3 need a matrix instruction)",
    ),
}
# Parameters Origami's cost model reads that are pinned, each with its own reason.
MODEL_PINNED = {
    "PrefetchLocalRead": "the generator's default; the read-ahead that matters to the cost is "
    "PrefetchGlobalRead, which is searched",
    "PrefetchGL2": "needs the global-prefetch instruction (capability HasGlobalPrefetch); off, "
    "the generator's default",
    "GlobalSplitU": PINNED["GlobalSplitU"][1],
    "GlobalSplitUCoalesced": "orders the workgroups of a fixed split; the split is automatic",
    "GlobalSplitUWorkGroupMappingRoundRobin": "orders the workgroups of a fixed split; the "
    "split is automatic",
    "BufferLoad": "buffer loads are required by PrefetchGlobalRead 2, a value the search tries "
    "(the generator refuses BufferLoad off with it)",
    "BufferStore": "buffer stores are required by the split workspace (the generator refuses "
    "BufferStore off with a split)",
    "WorkGroupMapping": "a launch parameter (catalog facet launch): hipBLASLt can override it "
    "per request, so the stored value is the generator's default",
    "SpaceFillingAlgo": "no space-filling order of the workgroups, the generator's default; a "
    "library then stores WorkGroupMapping itself, the launch parameter above",
    "SFCWGM": "the grids of a space-filling order; unused, because SpaceFillingAlgo names none",
    "WorkGroupMappingXCC": "the generator's default of 1; the automatic value needs "
    "persistent execution",
    "WorkGroupMappingXCCGroup": "automatic: the device's compute-unit count",
    "WavefrontSize": "automatic: the target's wavefront",
    "StoreVectorWidth": "automatic: the vector width, the widest store the tile allows",
    "NumLoadsCoalescedA": "the generator's default of one load along the coalesced dimension",
    "NumLoadsCoalescedB": "the generator's default of one load along the coalesced dimension",
    "NonTemporalA": _FAMILIES["cache"],
    "NonTemporalB": _FAMILIES["cache"],
    "NonTemporalD": _FAMILIES["cache"],
    "TemporalHintA": _FAMILIES["cache"],
    "TemporalHintB": _FAMILIES["cache"],
    "TemporalHintD": _FAMILIES["cache"],
    "UseCustomMainLoopSchedule": "automatic: on where TensileLite has a custom schedule for "
    "the kernel, else off",
    "AdaptiveGemm": "the generator's default store blocks",
    "AdaptiveGemmGSUA": "off, the generator's default: a kernel keeps one accumulation path. "
    "The scorer reads it only to tell which kernels stay selectable under a uniform summation "
    "order",
    "MXScaleFormat": _FAMILIES["mx"],
    "TDMInst": _FAMILIES["tdm"],
    "TDMFuse": _FAMILIES["tdm"],
    "HalfPLR": "needs the tensor data mover (the generator refuses it without TDMInst); "
    + _FAMILIES["tdm"],
    "ClusterDim": "the generator's default of one workgroup per cluster",
    "StreamKAtomic": "the generator's default: partial tiles go through the workspace and one "
    "fix-up, not through atomics",
    "StreamKForceDPOnly": "a legacy alias that turns Stream-K 3 into a data-parallel persistent "
    "kernel; the searched Stream-K parameter names the mode itself",
    "VectorWidthA": "automatic for matrix-instruction kernels (the generator derives it from "
    "the wave tile); searched for vector kernels",
    "VectorWidthB": "automatic for matrix-instruction kernels (the generator derives it from "
    "the wave tile); searched for vector kernels",
}
# Pins the vector roofline would rank otherwise (``audit_pins`` on a vector type), and why the
# pin stands. The roofline is a first-order model that no measurement has validated.
ROOFLINE_ONLY = {
    "GlobalSplitU": "the roofline counts a fixed split above 32 as that many concurrent "
    "workgroups, while its automatic split stops at 32, as the runtime's does at the device's "
    "compute units per tile; no measurement supports a stored split over the automatic one",
    "MaxOccupancy": "the roofline charges a compute unit's whole resident set to a launch of "
    "one tile, so an occupancy cap of 1 looks faster at small sizes; that is how the model "
    "counts, not a property of the kernel",
}
# Solution fields the cost model reads that are not catalog inputs, with what determines each.
MODEL_DERIVED = {
    "MacroTile0": ("MatrixInstruction", "ThreadTile", "WorkGroup"),
    "MacroTile1": ("MatrixInstruction", "ThreadTile", "WorkGroup"),
    "NumThreads": ("MatrixInstruction", "WorkGroup"),
    "LocalSplitU": ("WorkGroup",),
    "MIWaveGroup": ("MatrixInstruction",),
    "CUOccupancy": ("MatrixInstruction", "ThreadTile", "WorkGroup", "DepthU", "1LDSBuffer"),
    "DirectToLdsA": ("DirectToLds",),
    "DirectToLdsB": ("DirectToLds",),
    "UnrollMajorLDSA": ("TransposeLDS",),
    "UnrollMajorLDSB": ("TransposeLDS",),
    "enableLDSTrA": ("LDSTrInst",),
    "enableLDSTrB": ("LDSTrInst",),
    "Multicast": ("TDMInst", "ClusterDim"),
    "MathClocksUnrolledLoop": ("MatrixInstruction", "DepthU"),
    "_HasTemporalHint": ("TemporalHint",),
    "_GlobalAccumulation": ("GlobalSplitU", "GlobalSplitUAlgorithm", "StreamK"),
    "_WorkspaceSizePerElemC": ("GlobalSplitU", "GlobalSplitUAlgorithm", "StreamK"),
    "_PerTileExtraIters": ("StreamK",),
    "_PersistentLoop": ("StreamK",),
}
# Internal support switches (catalog namespace ``support``) the cost model reads, and why each
# keeps the generator's default.
MODEL_SUPPORT = {
    "SupportStreamKPerTileExtraIters": "set by the generator for the library it builds "
    "(defaultInternalSupportParams); not a choice of one kernel",
}
# Bookkeeping the scorer reads from a stored solution, not kernel parameters.
MODEL_RECORD = ("SolutionIndex", "CUCount", "InternalSupportParams")


def _automatic(field):
    """A parameter whose default is the registry's automatic value."""
    return "automatic" in field["facets"] and field.get("default") == -1


@functools.lru_cache(maxsize=None)
def classify(arch=None):
    """``{name: {"role", ...}}`` for every kernel parameter of the catalog.

    Raises ``Unclassified`` for a catalog parameter no table or rule covers, and for a table
    entry the catalog does not have.
    """
    fields = parameters(arch)
    by_parameter = {}
    for item in GENES:
        for name in item.parameters:
            by_parameter.setdefault(name, []).append(item)
    family_of = {name: family for family, names in _PINNED_FAMILIES.items() for name in names}
    named = set(by_parameter) | set(EXCLUDED) | set(PINNED) | set(MODEL_PINNED) | set(family_of)
    stale = sorted(named - set(fields))
    if stale:
        raise Unclassified(f"the catalog has no parameter {stale}")
    roles, missing = {}, []
    for name, field in fields.items():
        values = field["domain"].get("values")
        if name in by_parameter:
            found = by_parameter[name]
            role = {
                "role": "searched",
                "searched_as": sorted({item.key for item in found}),
                "modes": sorted({mode for item in found for mode in item.modes}),
            }
            if name in MODEL_PINNED:  # a gene of one family, pinned in the other
                role["otherwise"] = MODEL_PINNED[name]
        elif name in EXCLUDED:
            role = {"role": "excluded", "reason": EXCLUDED[name]}
        elif field["namespace"] == "mi" and "derivation-writes" in field["facets"]:
            role = {
                "role": "excluded",
                "reason": "not an input: the generator writes it from MatrixInstruction and the "
                "problem type (matrixInstructionToMIParameters)",
            }
        elif "diagnostic" in field["facets"]:
            role = {"role": "excluded", "reason": "a debugging switch (catalog facet diagnostic)"}
        elif "bypass" in field["facets"]:
            role = {
                "role": "excluded",
                "reason": "disables the generator's validation (catalog facet bypass)",
            }
        elif name in PINNED:
            role = {"role": "pinned", "value": PINNED[name][0], "reason": PINNED[name][1]}
        elif name in family_of:
            role = {
                "role": "pinned",
                "value": DEFAULT,
                "reason": MODEL_PINNED.get(name) or _FAMILIES[family_of[name]],
                "family": family_of[name],
            }
        elif values is not None and len(values) == 1:
            role = {
                "role": "pinned",
                "value": DEFAULT,
                "reason": "the registry lists one value",
            }
        elif _automatic(field):
            role = {
                "role": "pinned",
                "value": DEFAULT,
                "reason": MODEL_PINNED.get(name)
                or "automatic (-1): the generator resolves it from the kernel's other parameters",
            }
        else:
            missing.append(name)
            continue
        roles[name] = role
    if missing:
        raise Unclassified(
            f"catalog parameters without a role (searched, pinned or excluded): {sorted(missing)}"
        )
    return roles


def model_coverage(fields, arch=None):
    """How each solution field the cost model reads is covered, as ``{field: role}``.

    ``fields`` are the names the scorer reads from a solution. A catalog parameter must be a
    gene or pinned; a derived field must be determined by parameters that are; bookkeeping is
    named in ``MODEL_RECORD``. Anything else raises ``Unclassified``.
    """
    roles, out, bad = classify(arch), {}, []
    support = {f["name"] for f in catalog(arch)["fields"] if f["namespace"] == "support"}
    for name in sorted(fields):
        if name in MODEL_RECORD:
            out[name] = {"role": "record"}
        elif name in MODEL_SUPPORT and name in support:
            out[name] = {"role": "support", "reason": MODEL_SUPPORT[name]}
        elif name in MODEL_DERIVED:
            sources = MODEL_DERIVED[name]
            if all(
                roles.get(source, {}).get("role") in ("searched", "pinned") for source in sources
            ):
                out[name] = {"role": "derived", "from": list(sources)}
            else:
                bad.append(name)
        elif roles.get(name, {}).get("role") in ("searched", "pinned"):
            out[name] = roles[name]
        else:
            bad.append(name)
    if bad:
        raise Unclassified(
            f"the cost model reads fields that are neither searched nor pinned: {bad}"
        )
    return out


# --- what a target says about the pins ---------------------------------------------------------

AUDIT_VALUES = 8  # other values of a long registry that are tried, a spread and not all of it
AUDIT_GAIN = 1e-3  # a utility gain below this is not a ranking the model can be held to


def forked(call):
    """Run ``call()`` in a forked child and return its JSON result, or a ``crashed`` verdict if
    the child dies.

    A crash inside TensileLite's native code cannot be caught in the process it happens in.
    """
    import os

    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.close(read)
            with os.fdopen(write, "w") as out:
                json.dump(call(), out)
            code = 0
        finally:
            os._exit(code)
    os.close(write)
    with os.fdopen(read) as source:
        text = source.read()
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        return {
            "verdict": "crashed",
            "reason": f"TensileLite died with signal {os.WTERMSIG(status)}",
        }
    if not text:
        return {"verdict": "crashed", "reason": f"exit status {os.WEXITSTATUS(status)}"}
    return json.loads(text)


def audit_pins(references, derive, score, arch=None, names=None, isolate=False):
    """What TensileLite and the cost model say about other values of each pinned parameter.

    ``references`` are legal requests (tuning parameters). The other registry values of each
    pinned parameter (a spread of ``AUDIT_VALUES`` when the registry lists more) are set on
    them; ``derive(requests)`` returns the certificates and ``score(certificates)`` their
    utilities (kernels x sizes, higher is better). Each value gets one verdict.

    - ``refused`` means TensileLite derives no reference with it.
    - ``same kernel`` means it derives the kernel the pinned value gives.
    - ``blind`` means another kernel, with the same utility at every size.
    - ``never better`` means another kernel, nowhere above the pinned value's utility by more
      than ``AUDIT_GAIN``.
    - ``better somewhere`` means above the pinned value's utility at some size (``gain`` is the
      largest ratio). The model would rank this value, so the pin costs something.
    - ``crashed`` (with ``isolate``, which tries each value in a forked child) means TensileLite
      died on it.

    Returns ``{parameter: {value text: {"verdict", ...}}}``. This is evidence for a
    classification, not a step of a search.
    """
    import numpy as np

    roles = classify(arch)
    base = derive(references)
    kept = [(request, c) for request, c in zip(references, base) if c.legal]
    if not kept:
        raise ValueError("no reference request is legal")
    base_scores = score([c for _, c in kept])

    def verdict(name, value):
        trial = derive([dict(request, **{name: value}) for request, _ in kept])
        legal = [(i, c) for i, c in enumerate(trial) if c.legal]
        if not legal:
            reasons = [str(c.reasons[0])[:120] for c in trial if c.reasons]
            return {"verdict": "refused", "reason": (reasons or ["refused"])[0]}
        if all(c.digest == kept[i][1].digest for i, c in legal):
            return {"verdict": "same kernel"}
        scores = score([c for _, c in legal])
        before = base_scores[[i for i, _ in legal]]
        if np.array_equal(scores, before):
            return {"verdict": "blind"}
        if (scores <= before * (1 + AUDIT_GAIN)).all():
            return {"verdict": "never better"}
        gain = float((scores / np.maximum(before, 1e-300)).max())
        return {"verdict": "better somewhere", "gain": round(gain, 4)}

    report = {}
    for name in sorted(names or roles):
        role = roles[name]
        values = registry(name, arch)
        if role["role"] != "pinned" or not values or len(values) < 2:
            continue
        held = {str(c.state.get(name)) for _, c in kept}
        values = [value for value in values if str(value) not in held]
        if len(values) > AUDIT_VALUES:
            picks = np.linspace(0, len(values) - 1, AUDIT_VALUES).round().astype(int)
            values = [values[i] for i in sorted(set(picks.tolist()))]
        report[name] = {
            str(value): (
                forked(lambda value=value: verdict(name, value))
                if isolate
                else verdict(name, value)
            )
            for value in values
        }
    return report


# --- genome <-> parameters -----------------------------------------------------------------------

# Feature genes that set one registry parameter to the gene's value.
PLAIN = ("dtl", "dtva", "dtvb", "swap", "subtile", "tlds", "ldstr", "dual")
# Parameters a required setting may pin, and the gene each freezes.
PINNABLE = {"StreamK": "sk", "UseDualFMAC": "dual"}


def stream_k(genome):
    """The StreamK value of a genome. A stored 1 is read as Stream-K 3."""
    value = genome.get("sk", 0)
    return 3 if value == 1 else value


def feature_params(genome, mode):
    """The parameters the feature genes of ``genome`` set beyond the family's own."""
    params = {}
    for key in PLAIN:
        item = gene(mode, key)
        value = genome.get(key, item.default)
        if value != item.default:
            params[item.parameters[0]] = value
    return params


def pinned_genome(genome, pins):
    """``genome`` with the genes of the pinned parameters set to the pinned values."""
    for name, key in PINNABLE.items():
        if name in pins:
            value = pins[name]
            genome = dict(genome, **{key: bool(value) if key in PLAIN else value})
    return genome


def typed_pins(pins):
    """``pins`` with the type the registry gives each parameter (a JSON pin is an integer)."""
    out = dict(pins)
    for name in pins:
        values = registry(name) if name in PINNABLE else None
        if values and all(type(value) is bool for value in values):
            out[name] = bool(pins[name])
    return out


def shadow(pins):
    """The pins on genes no cost model reads (the genes with a preferred value).

    Such a pin is set on every request and leaves the search as it is. Nothing the search ranks
    by changes, so the build with the pin holds the kernels of the build without it.
    """
    blind = {item.parameters[0] for item in GENES if item.prefer is not None}
    return {name: value for name, value in pins.items() if name in blind}


def frozen(pins):
    """The genes mutation leaves alone, those of the pins that shape the search."""
    held = set(pins) - set(shadow(pins))
    return tuple(sorted(key for name, key in PINNABLE.items() if name in held))


# --- the gene space of one family on one target ------------------------------------------------


def _power_of_two(value):
    return value >= 1 and value & (value - 1) == 0


def _octaves(values, low, high):
    return tuple(v for v in values if low <= v <= high and _power_of_two(v))


class Space:
    """The genes of one kernel family on one target, with domains, moves, seeds and the record.

    Without ``arch`` the domains are the base registry's. ``shapes`` are the usable matrix
    instructions (the first is the default), ``wavefront`` the target's wavefront size.
    """

    def __init__(self, mode, arch=None, *, shapes=(), wavefront=None):
        if mode not in MODES:
            raise ValueError(f"unknown kernel family {mode!r}")
        self.mode, self.arch = mode, arch
        self.genes = genes_of(mode)
        self.shapes = [list(shape) for shape in shapes]
        groups = registry("WorkGroup", arch)
        self.threads = sorted({a * b * c for a, b, c in groups})
        self.grids = {(a, b) for a, b, c in groups if c == 1}
        fronts = [v for v in registry("WavefrontSize", arch) if v > 0]
        self.wavefront = wavefront or min(fronts)
        self.domains = {key: self._domain(item) for key, item in self.genes.items()}
        self.census = {}  # gene -> value text -> what the target said
        self.inactive = {}  # gene -> why it is not searched here
        self.seed_values = {}  # gene -> the value seeds carry instead of the default
        self.companions = {}  # (gene, value) -> (gene, value) it is only taken beside
        self.pinned = {}  # gene -> the value a required kernel parameter sets on every request
        self.fragile = set()  # (gene, value) TensileLite generates unassemblable code for
        if len(self.shapes) < 2 and "mi" in self.genes:
            self.inactive["mi"] = "one usable instruction shape"

    # --- domains ---------------------------------------------------------------------------

    def _domain(self, item):
        """The values of an enumerated gene, or None for one reached only by moves."""
        if item.select == "shapes":
            return tuple(tuple(shape) for shape in self.shapes)
        if item.select == "tiles":
            return GATES
        if item.select in ("positive", "waves", "threads"):
            return None
        values = registry(item.parameters[0], self.arch)
        if item.select == "registry":
            return tuple(values)
        if item.select == "sides":
            return tuple(sorted({pair[0] for pair in values}))
        if item.select == "third":
            return tuple(sorted({group[2] for group in values}))
        explicit = tuple(sorted(v for v in values if not (type(v) is int and v < 0)))
        return (0, *explicit) if item.select == "automatic or explicit" else explicit

    def admits(self, item, value):
        """Whether ``value`` is in the gene's domain."""
        domain = self.domains[item.key]
        if domain is not None:
            return (tuple(value) if item.select == "shapes" else value) in domain
        if item.select == "positive":
            return type(value) is int and value >= 1
        first, second = value
        if min(first, second) < 1:
            return False
        if item.select == "waves":
            return first * second * self.wavefront in self.threads
        return (first, second) in self.grids

    def active(self):
        """Genes mutation may move, in a fixed order."""
        return sorted(key for key in self.genes if key not in self.inactive)

    # --- reading and writing a genome ----------------------------------------------------------

    def get(self, genome, item):
        if item.key == "wg":
            return (genome["wg0"], genome["wg1"])
        if item.key == "mi":
            return tuple(genome.get("mi") or self.shapes[0]) if self.shapes else None
        if item.key == "sk":
            return stream_k(genome)
        return genome.get(item.key, item.default)

    def put(self, genome, item, value):
        if item.key == "wg":
            genome["wg0"], genome["wg1"] = value
        elif item.key == "mi":
            genome["mi"] = list(value)
        else:
            genome[item.key] = value

    def read(self, item, state):
        """The value of a gene in effect in a derived ``state`` (None if no field shows it)."""
        if not item.reads:
            return None
        if item.key == "sk":
            from .scoring import runtime_fields

            return runtime_fields(state)["StreamK"]
        name, _, index = item.reads.partition(".")
        value = state.get(name)
        if item.key == "mi":
            return tuple(value or ())
        return value[int(index)] if index and value else value

    # --- moves ---------------------------------------------------------------------------------

    def moves(self, item, genome):
        """The neighbouring values of a gene in ``genome``, in a fixed order. They are the
        catalog's move for its step policy, then the next registry value on each side, so that
        every value of the domain can be reached from any other."""
        here = self.get(genome, item)
        domain = self.domains[item.key]
        if item.step == "any":
            return [value for value in domain if value != here]
        found = []
        if item.step != "adjacent":
            from tensilelite.Kintsugi.structure import neighbors, structural_parameter

        if item.step == "scale":
            found = neighbors(structural_parameter("DepthU"), here, self.arch)
        elif item.step == "group":
            policy = neighbors(structural_parameter("MIWaveGroup"), list(here), self.arch)
            near = [(here[0] + da, here[1] + db) for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1))]
            if item.select == "threads":  # the next registry grid along each side
                near = []
                for side in (0, 1):
                    line = sorted(g[side] for g in self.grids if g[1 - side] == here[1 - side])
                    near += [
                        (v, here[1]) if side == 0 else (here[0], v)
                        for v in ([x for x in line if x < here[side]][-1:])
                        + [x for x in line if x > here[side]][:1]
                    ]
            found = [tuple(value) for value in policy] + near
        elif item.step == "tile":  # the catalog's wave-tile move along this gene's axis
            axis = int(item.key[-1])
            other = self.get(genome, self.genes[item.key[:-1] + str(1 - axis)])
            pair = [here, other] if axis == 0 else [other, here]
            policy = neighbors(structural_parameter("MIWaveTile"), pair, self.arch)
            found = [value[axis] for value in policy if value[1 - axis] == pair[1 - axis]]
            if domain is None:
                found += [here - 1, here + 1]
        if domain is not None and item.step != "group":
            at = domain.index(here) if here in domain else -1
            found += [domain[i] for i in (at - 1, at + 1) if 0 <= i < len(domain)]
        out = []
        for value in found:
            if value != here and value not in out and self.admits(item, value):
                out.append(value)
        return out

    def mutate(self, genome, rng, frozen=()):
        """One or two genes moved to a neighbouring value (the catalog's move for each)."""
        child = dict(genome)
        keys = [key for key in self.active() if key not in frozen]
        for _ in range(rng.choice((1, 1, 2))):
            if not keys:
                break
            item = self.genes[rng.choice(keys)]
            found = self.moves(item, child)
            if found:
                self.put(child, item, rng.choice(found))
        return child

    def departures(self, genome):
        """How many feature genes of ``genome`` are away from their preferred value."""
        count = 0
        for key, item in self.genes.items():
            if item.feature and key != "mi":
                preferred = self.seed_values.get(key, item.default)
                count += self.get(genome, item) != preferred
        return count

    def preferring(self, genome):
        """``genome`` with every gene that has a preferred value the target takes set to it."""
        return dict(genome, **self.seed_values) if self.seed_values else genome

    # --- seeds ---------------------------------------------------------------------------------

    def seeded(self, genomes):
        """``genomes`` carrying each preferred feature value the target takes."""
        return [dict(genome, **self.seed_values) for genome in genomes]

    def seeds(self):
        """The first-principles seed grid, in a fixed order."""
        lattice, out = SEED_OCTAVES[self.mode], []
        if self.mode == "mi":
            tiles = [t for t in range(lattice["wt"][0], lattice["wt"][1] + 1) if _power_of_two(t)]
            depths = _octaves(self.domains["du"], *lattice["du"])
            groups = sorted(
                (
                    (a, b)
                    for a in range(1, SEED_WAVE_SIDE + 1)
                    for b in range(1, SEED_WAVE_SIDE + 1)
                    if _power_of_two(a) and _power_of_two(b) and a * b <= SEED_WAVES
                ),
                key=lambda g: (max(g), g[0] * g[1], g[0]),
            )
            for wt0 in tiles:
                for wt1 in tiles:
                    for wg0, wg1 in groups:
                        for du in depths:
                            out.append(
                                dict(
                                    wt0=wt0,
                                    wt1=wt1,
                                    wg0=wg0,
                                    wg1=wg1,
                                    du=du,
                                    pgr=2,
                                    lds1=0,
                                    sk=0,
                                    grvw=0,
                                )
                            )
            # Narrow global reads (the generator's default width is the widest legal one), so
            # that a leading free size of 1 has a kernel.
            narrow = [v for v in self.domains["grvw"] if v > 0][:2]
            for wt0 in tiles[:2]:
                for wt1 in tiles[:2]:
                    for wg0, wg1 in groups:
                        for du in depths[:3]:
                            for grvw in narrow:
                                out.append(
                                    dict(
                                        wt0=wt0,
                                        wt1=wt1,
                                        wg0=wg0,
                                        wg1=wg1,
                                        du=du,
                                        pgr=2,
                                        lds1=0,
                                        sk=0,
                                        grvw=grvw,
                                    )
                                )
        else:
            tiles = _octaves(self.domains["tt0"], *lattice["tt"])
            depths = _octaves(self.domains["du"], *lattice["du"])
            widths = [v for v in self.domains["grvw"] if _power_of_two(v)]
            widths = [widths[0], widths[2]]  # one element and the 16-byte read of fp32
            for tt0 in tiles:
                for tt1 in tiles:
                    for wg0, wg1 in MAC_SEED_GROUPS:
                        for du in depths:
                            for grvw in widths:
                                # Large thread tiles also with size gates.
                                gates = GATES if min(tt0, tt1) >= 8 else GATES[:1]
                                for gate in gates:
                                    out.append(
                                        dict(
                                            tt0=tt0,
                                            tt1=tt1,
                                            wg0=wg0,
                                            wg1=wg1,
                                            lsu=1,
                                            du=du,
                                            grvw=grvw,
                                            vw=grvw if grvw > 1 else 1,
                                            pgr=1,
                                            gate=gate,
                                        )
                                    )
        return self.seeded(out) if self.seed_values else out

    def feature_values(self, item):
        """The values of a feature gene to seed, every value the target took in ``probe``
        except the one the seeds already carry."""
        if item.key in self.inactive:
            return []
        start = self.seed_values.get(item.key, item.default)
        if item.key == "mi":
            return list(self.domains["mi"][1:])
        return [value for value in self.domains[item.key] if value != start]

    def beside(self, genome, item, value, companions=()):
        """``genome`` with ``value`` of a gene and its companions set. Another instruction
        shape keeps as many instructions per loop iteration as the genome had."""
        child = dict(genome)
        for gene_, wanted in ((item, value), *((self.genes[k], v) for k, v in companions)):
            if gene_.key == "mi":
                depth = self.get(child, gene_)[2]
                child["du"] = max(1, child["du"] * wanted[2] // depth)
            self.put(child, gene_, wanted)
        return child

    def feature_seeds(self, parents, per_value=None):
        """Each value of each feature gene on ``per_value`` legal parents (``FEATURE_SEEDS``
        without one), spread evenly, with the companions it was taken beside in ``probe``."""
        parents, per_value = list(parents), per_value or FEATURE_SEEDS
        if not parents:
            return []
        stride = max(1, len(parents) // per_value)
        picks = parents[::stride][:per_value]
        out = []
        for key in self.active():
            item = self.genes[key]
            for value in self.feature_values(item) if item.feature else ():
                companions = self.companions.get((key, value), ())
                out += [self.beside(parent, item, value, companions) for parent in picks]
        return out

    # --- what the target takes -------------------------------------------------------------------

    def probe(self, references, derive, assembles=None, wider=(), *, settle=None, many=None):
        """Narrow each feature gene to the values the target takes, by asking TensileLite.

        Each value is requested on the ``references`` genomes; ``derive(genomes)`` returns their
        certificates. A value is kept when the generator derives a kernel that carries it and,
        with ``assembles``, the assembler accepts such a kernel. A value no reference takes is
        requested on the ``wider`` genomes (a feature can need a deep loop or a wide tile), then
        beside other features and on the other instruction shapes (the subtile implementation
        needs a persistent kernel, and assembles for some instructions only); it is kept with
        those companions. Only then is it recorded as not taken, with TensileLite's reason.
        A value some carriers assemble with and others do not is ``fragile``. TensileLite
        generates code the assembler refuses, so each kernel that carries it is assembled.

        With ``settle`` the loops below run as they do without it, with the same requests in
        the same order, each answered by the same code. The difference is work done ahead of a
        loop, for the requests it is certain to make. Their genomes are derived as one batch
        (one ``derive``), and the kernels they have assembled are given to
        ``many(certificates)`` as one. ``many`` answers in their order with the assembler's
        verdict on each (None, or its words), or with anything else where it has none. No
        verdict is kept here. The caller's ``assembles`` is asked at every point where a loop
        assembles a kernel, and it is the caller that takes there the verdict it gave ahead or
        assembles the kernel itself. A batch ahead only decides what is derived and asked
        next, so the third pass goes on beside a value while its requests so far are answered
        and none took it. A batch is derived in another order than one request at a time, so
        ``settle(genomes)`` is told the order the loops make their requests in.
        """
        digests = {}
        self.fragile = set()
        order, placed = [], set()  # the genomes in the order the loops ask for them

        def tried(item, value, companions, pool):
            return [self.beside(genome, item, value, companions) for genome in pool]

        def together(requests, rounds=False):
            """Ahead of the loop that makes ``requests`` (the arguments of ``ask``), derive
            their genomes as one batch and give the kernels they have assembled to ``many`` as
            one. For the ``rounds`` of the third pass, and only for them, what ``many`` said is
            read, and the entry of each request whose kernels all have a verdict is returned,
            else None. Nothing is recorded."""
            if not requests:
                return []
            for *_, pool in requests:
                if id(pool) not in digests:
                    digests[id(pool)] = [c.digest for c in derive(pool)]
            found = iter(derive([genome for request in requests for genome in tried(*request)]))
            derived = [[next(found) for _ in request[3]] for request in requests]
            parts = [[] for _ in requests]  # the kernels each request has assembled, in order
            if assembles:
                for request, certificates, part in zip(requests, derived, parts):
                    answer(*request, part.append, certificates)
            wanted = [kernel for part in parts for kernel in part]
            said = many(wanted) if many and wanted else ()
            if not rounds:
                return None
            verdicts = {}
            for kernel, why in zip(wanted, said):
                if why is None or type(why) is str:  # anything else is no verdict on the kernel
                    verdicts[id(kernel)] = why
            judge = assembles and (lambda certificate: verdicts[id(certificate)])
            entries, held = [], self.fragile
            for request, certificates, part in zip(requests, derived, parts):
                self.fragile = set()  # what is fragile is the loop's to record
                known = all(id(kernel) in verdicts for kernel in part)
                entries.append(answer(*request, judge, certificates) if known else None)
            self.fragile = held
            return entries

        def ask(item, value, companions=(), pool=references):
            if settle:
                if id(pool) not in placed:
                    placed.add(id(pool))
                    order.extend(pool)
                order.extend(tried(item, value, companions, pool))
            return answer(item, value, companions, pool)

        def answer(item, value, companions, pool, assembles=assembles, certificates=None):
            """The entry of one request. Ahead of a loop it is called with its genomes as
            ``certificates`` (already derived) and another ``assembles``."""
            if id(pool) not in digests:
                digests[id(pool)] = [c.digest for c in derive(pool)]
            base = digests[id(pool)]
            if certificates is None:
                certificates = derive(tried(item, value, companions, pool))
            carried = [c for c in certificates if c.legal and self.read(item, c.state) == value]
            entry = {"tried": len(certificates), "carried": len(carried)}
            if carried and all(c.legal and c.digest == d for c, d in zip(certificates, base)):
                entry.update(status="same kernel", reason="it is what the default resolves to")
            elif carried:
                refused = [assembles(c) for c in carried[:8]] if assembles else [None]
                failed = sorted(str(why) for why in refused if why is not None)
                if len(failed) < len(refused):
                    entry["status"] = "legal"
                else:
                    entry["status"] = "not assembled"
                if failed:
                    entry.update(reason=failed[0][:200], not_assembled=len(failed))
                    self.fragile.add((item.key, value))
            elif any(c.legal for c in certificates):
                entry.update(
                    status="dropped", reason="the generator derives the kernel without the value"
                )
            else:
                reasons = sorted(str(c.reasons[0])[:160] for c in certificates if c.reasons)
                # ties go to the first reason in order, whatever the hash seed
                entry.update(
                    status="refused",
                    reason=max(reasons, key=reasons.count) if reasons else "refused",
                )
            return entry

        probed = [
            key
            for key in sorted(self.genes)
            # the caller probes the instruction shapes (they need the scorer) and records pins
            if self.genes[key].feature and key != "mi" and key not in self.inactive
        ]
        kept = {key: [self.genes[key].default] for key in probed}
        if settle:
            # The first of equal values. A later one is asked only where that one is not kept.
            together(
                [
                    (self.genes[key], value, (), references)
                    for key in probed
                    for index, value in enumerate(self.domains[key])
                    if value not in kept[key] and value not in self.domains[key][:index]
                ]
            )
        for key in probed:
            self.census[key] = {}
            for value in self.domains[key]:
                if value not in kept[key]:
                    entry = self.census[key][str(value)] = ask(self.genes[key], value)
                    if entry["status"] == "legal":
                        kept[key].append(value)
        untaken = lambda entry: entry.get("status") in (
            "refused",
            "dropped",
            "not assembled",
        )  # noqa: E731

        def left():
            """``(key, value)`` of each entry not taken so far, in the order the loops meet
            them. An entry two values share is asked again only where the first leaves it."""
            found, seen = [], set()
            for key in probed:
                for value in self.domains[key]:
                    entry = self.census[key].get(str(value), {})
                    if untaken(entry) and id(entry) not in seen:
                        seen.add(id(entry))
                        found.append((key, value))
            return found

        wider, fewer = list(wider), list(references[::2])
        if settle and wider:
            together([(self.genes[key], value, (), wider) for key, value in left()])
        for key in probed if wider else ():
            for value in self.domains[key]:
                if untaken(self.census[key].get(str(value), {})):
                    again = ask(self.genes[key], value, pool=wider)
                    if not untaken(again):
                        self.census[key][str(value)] = again
                    if again["status"] == "legal":
                        kept[key].append(value)
        # beside the first value each other gene takes alone, on each other shape, then both
        alone = [(key, kept[key][1]) for key in probed if len(kept[key]) > 1]
        shapes = [("mi", shape) for shape in (self.domains.get("mi") or ())[1:]]
        besides = [(c,) for c in alone] + [(m,) for m in shapes]
        besides += [(m, c) for m in shapes for c in alone]
        if settle:
            # In rounds, ask the next companion of every entry still not taken. One leaves when
            # a companion is legal beside it, as its loop below stops there, or when a request
            # has a kernel without a verdict, in which case its loop asks the rest one at a time.
            chains = [
                (key, value, [c for c in besides if not any(other == key for other, _ in c)])
                for key, value in left()
            ]
            chains = [chain for chain in chains if chain[2]]
            while chains:
                requests = [(self.genes[key], value, cs[0], fewer) for key, value, cs in chains]
                chains = [
                    (key, value, companions[1:])
                    for (key, value, companions), entry in zip(chains, together(requests, True))
                    if companions[1:] and entry is not None and entry["status"] != "legal"
                ]
        for key in probed:
            for value in self.domains[key]:
                entry = self.census[key].get(str(value), {})
                if not untaken(entry):
                    continue
                for companions in besides:
                    if any(other == key for other, _ in companions):
                        continue
                    again = ask(self.genes[key], value, companions, fewer)
                    if again["status"] == "legal":
                        again["beside"] = {k: list(v) if k == "mi" else v for k, v in companions}
                        again["alone"] = entry.get("reason", entry["status"])
                        self.census[key][str(value)] = again
                        self.companions[(key, value)] = companions
                        kept[key].append(value)
                        break
                    if again["status"] == "not assembled" and "not_assembled_beside" not in entry:
                        # TensileLite generated a kernel the assembler refuses
                        entry["not_assembled_beside"] = {
                            **{k: list(v) if k == "mi" else v for k, v in companions},
                            "reason": again["reason"],
                        }
        if settle:
            settle(order)
        for key in probed:
            item = self.genes[key]
            self.domains[key] = tuple(kept[key])
            if len(kept[key]) < 2:
                self.inactive[key] = "the target takes no other value"
            elif item.prefer is not None and item.prefer in kept[key]:
                self.seed_values[key] = item.prefer
        return self.census

    def unassembled(self, certificate, assembles):
        """Why the assembler refuses a kernel that carries a fragile feature value, else None."""
        for key, value in sorted(self.fragile, key=str):
            if self.read(self.genes[key], certificate.state) == value:
                why = assembles(certificate)
                return None if why is None else f"assembler: {why}"
        return None

    # --- the record ----------------------------------------------------------------------------

    def record(self):
        """What a job records of the search space, every searched parameter (gene) with its source
        and its domain."""
        table = {}
        for key, item in self.genes.items():
            domain = self.domains[key]
            entry = {
                "parameters": list(item.parameters),
                "source": SELECT[item.select],
                "moves": item.step,
                "searched": key not in self.inactive,
            }
            if domain is None:
                entry["domain"] = "open"
            elif len(domain) > 64:
                entry["domain"] = {"values": len(domain), "low": domain[0], "high": domain[-1]}
            else:
                entry["domain"] = [list(v) if isinstance(v, tuple) else v for v in domain]
            if key in self.inactive:
                entry["why_not"] = self.inactive[key]
            if key in self.census:
                entry["probe"] = self.census[key]
            if item.prefer is not None:
                entry["preferred"] = item.prefer
            if key in self.seed_values:
                entry["starting_values"] = self.seed_values[key]
            if key in self.pinned:
                entry["pinned"] = self.pinned[key]
            if item.why:
                entry["why"] = item.why
            table[key] = entry
        roles = classify(self.arch)
        return {
            "schema": SCHEMA,
            "family": self.mode,
            "catalog": catalog(self.arch)["id"],
            "generator": catalog(self.arch)["generator"],
            "parameters": table,
            "pinned": sum(1 for role in roles.values() if role["role"] == "pinned"),
            "excluded": sum(1 for role in roles.values() if role["role"] == "excluded"),
            "blind_rule": BLIND_RULE,
        }

    def usage(self, certificates):
        """Per feature gene, the values the kernels of ``certificates`` requested (their
        genomes) and carry (their derived states), as ``{gene: {"requested", "derived"}}``.

        The two differ where TensileLite drops or settles a request (dual-issue on an odd
        thread tile, DirectToLds of both operands kept for one).
        """
        text = lambda value: str(list(value) if isinstance(value, tuple) else value)  # noqa: E731
        out = {}
        for key, item in self.genes.items():
            if not item.feature:
                continue
            requested, derived = {}, {}
            for certificate in certificates:
                asked = self.get(certificate.genome_compact, item)
                got = self.read(item, certificate.state)
                for counts, value in ((requested, asked), (derived, asked if got is None else got)):
                    counts[text(value)] = counts.get(text(value), 0) + 1
            out[key] = {
                "requested": dict(sorted(requested.items())),
                "derived": dict(sorted(derived.items())),
            }
        return out


@functools.lru_cache(maxsize=None)
def base_space(mode):
    """The gene space of a family over the base registry (no target, nothing probed)."""
    return Space(mode)


def tables():
    """``{family: {gene: values}}`` of the base registry; None for a gene reached by moves."""
    return {mode: dict(base_space(mode).domains) for mode in MODES}


def main(argv=None):
    """Print the role of every catalog parameter; with a data type, the genes that target takes
    and (``--audit``) what it says about every other value of each pinned parameter."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--arch", help="architecture (default: the base registry)")
    parser.add_argument("--type", help="data type label, such as f16->f16/f32")
    parser.add_argument("--layout", default="NN")
    parser.add_argument("--audit", action="store_true", help="probe the pinned parameters")
    parser.add_argument("--out", help="write the JSON here instead of standard output")
    options = parser.parse_args(argv)
    if (options.type or options.audit) and not (options.arch and options.type):
        parser.error("--type and --audit need --arch and --type")
    out = {"schema": SCHEMA, "arch": options.arch, "parameters": classify(options.arch)}
    if options.type:
        from . import synth

        search = synth.Synthesis(
            options.arch, options.type, options.layout, progress=lambda _m: None
        )
        search.choose_mode()
        search.make_sizes()
        out["space"] = search.open_space()
        if options.audit:
            out["audit"] = search.audit_pins(isolate=True)
    text = json.dumps(out, indent=1, default=str) + "\n"
    if options.out:  # TensileLite's native code also writes to standard output
        with open(options.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
