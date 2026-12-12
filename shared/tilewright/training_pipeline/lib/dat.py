# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tensile library `.dat` logic files: filename decoding and per-kernel
parameters.

A logic file is msgpack, deflated with zlib when it is named `.dat.zlib`. Each
entry of its `solutions` list carries:
    sol["index"]              runtime solution index: hipblaslt-bench prints it
                              as `--Solution index` on tested rows and as
                              `solution index = N` on `Skip solution` lines
    sol["libraryLogicIndex"]  position of the kernel in its source logic YAML
    sol["name"]               kernel name
    sol["sizeMapping"]        macroTile, depthU, matrixInstruction,
                              nonTemporalA/B, grvwA/B, gwvwD, CUOccupancy, ...
Its `library` tree routes problems to rows; the `table` of the Prediction
library lists the solution indices hipBLASLt ranks with tilewright, in the
order of its kernel pool. The file can hold solutions of other rows too.

`kernel_dat_info` turns one solution into the kernel parameters the runtime
hands tilewright (`tilewright::Config`, including its named attributes) plus
its identifiers, and adds the launch-only attributes (LAUNCH_ONLY_ATTRIBUTES:
HAND_WRITTEN for a kernel written by hand and what rule versions 3 and 4
read), which hipBLASLt's launch rule reads and TensileLite hands to no
engine.

TDMInst is a bit mask of the operands the tensor data mover loads (bit 0 A,
bit 1 B): the solution's `sizeMapping` value where it has one, else the
`_TDMI<n>_` token of its name (`tdm_inst`). A TDM-loaded operand's temporal
hint (TemporalHintA/B, the `_THA<v>_` / `_THB<v>_` name tokens) does not
reach its code, so its cache hint is 0 and `canonical_name` sets its token
to 0 (lib/kernel_identity.py's rule `tdm_th_v1`).
"""
from __future__ import annotations

import json
import os
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import msgpack

from .fs import atomic_write_text
from .hipblaslt_launch import USO_STATIC_OBSTACLES

LOGIC_SUFFIXES = (".dat.zlib", ".dat")


def is_tensile_contraction_logic(fname: str) -> bool:
    """True for a contraction logic file, `.dat` or `.dat.zlib`."""
    return "Contraction" in fname and fname.endswith(LOGIC_SUFFIXES)


def logic_stem(fname: str) -> str:
    """`<stem>.dat` / `<stem>.dat.zlib` -> `<stem>` (the library stem the
    runtime and `tilewright_index` use)."""
    for suffix in LOGIC_SUFFIXES:
        if fname.endswith(suffix):
            return fname[: -len(suffix)]
    return fname


def read_tensile_logic(path) -> Optional[Dict[str, Any]]:
    """Unpacked msgpack dict of one logic file, or None if it cannot be read."""
    p = Path(path)
    try:
        raw = p.read_bytes()
        if p.name.endswith(".zlib"):
            raw = zlib.decompress(raw)
        return msgpack.unpackb(raw, raw=False)
    except Exception:
        return None


# ── filename -> scale mode ───────────────────────────────────────────────────

# Each row is (filename_pattern, scale_mode).
#
# `scale_mode` is the hipblaslt-bench `scaleA`/`scaleB` int the library expects
# (clients/common/include/hipblaslt_scaling_format.hpp): 0 none, 1 Scalar,
# 2 Vector, 3 Block_32_UE8M0 (MX), 4 Block_16_UE8M0, 5 Block_32_UE4M3,
# 6 Block_16_UE4M3, 7 Block_32_UE5M3, 8 Block_16_UE5M3, ...
# Two gfx1250 F8 TN libraries share data types and layout and differ only in
# scaling (`_F8F8_BF8_HA_Bias_SAB_SAV_UA_` scalar vs
# `_F8F8_BF8_HA_MXAE8B32_MXBE8B32_Bias_SAV_UA_` MX block-32). Their kernels are
# not interchangeable, so the pools must not be merged. The MX libraries of
# f32 output (`_F8F8_SF8_`) and of F4 data that also take scalar A and B
# scales (`_SAB_`) are MX block-32 too.
#
# The first pattern that is a substring of the filename wins, so an MX row
# must precede any shorter pattern that could also match its filename.
SCALE_MODE_PATTERNS: Tuple[Tuple[str, int], ...] = (
    ("_BB_BB_", 0),
    ("_HH_HH_", 0),
    ("_SS_SS_HA_Bias_SAV_MX_", 0),
    ("_SS_SS_HA_Bias_SAV_UA_", 0),
    ("_SS_SB_", 0),
    ("_F8F8_BF8_HA_MXAE8B32_MXBE8B32_Bias_SAV_UA_", 3),
    ("_F8F8_SF8_HA_MXAE8B32_MXBE8B32_Bias_SAB_SAV_UA_", 3),
    ("_F8F8_BF8_HA_Bias_SAB_SAV_UA_", 1),
    ("_F4F4_BF4_HA_MXAE8B32_MXBE8B32_Bias_SAV_UA_", 3),
    ("_F4F4_BF4_HA_MXAE8B32_MXBE8B32_Bias_SAB_SAV_UA_", 3),
)

# hipblaslt-bench scale mode -> MX block size (elements per scale); 0 means
# the mode is not a block format.
SCALE_MODE_MX_BLOCK: Dict[int, int] = {
    0: 0,  # none
    1: 0,  # Scalar
    2: 0,  # Vector
    3: 32,  # Block_32_UE8M0
    4: 16,  # Block_16_UE8M0
    5: 32,  # Block_32_UE4M3
    6: 16,  # Block_16_UE4M3
    7: 32,  # Block_32_UE5M3
    8: 16,  # Block_16_UE5M3
    1001: 32,  # Block_32_UE8M0_32_8_EXT
}


def mx_block_size_for_scale_mode(scale_mode: Optional[int]) -> int:
    """MX block size for a scale mode; None and unknown modes are non-MX (0)."""
    if scale_mode is None:
        return 0
    return SCALE_MODE_MX_BLOCK.get(int(scale_mode), 0)


def parse_scale_mode(fname: str) -> Optional[int]:
    """Scale mode the library in `fname` expects, or None when the filename
    matches no known pattern."""
    for pattern, scale_mode in SCALE_MODE_PATTERNS:
        if pattern in fname:
            return int(scale_mode)
    return None


# How a library stem names a block-scaled operand: `_MXAE8B32_` is A with E8M0
# scales, one per 32 elements (`_MXB..._` names B).
_STEM_MX_BLOCK = re.compile(r"_MX([AB])[A-Z0-9]*?B(\d+)(?=_)")


def stem_mx_blocks(stem: str) -> Dict[str, int]:
    """The MX block size of each operand ("A", "B") the library `stem` names
    block-scaled; empty for a library without MX blocks."""
    return {m.group(1): int(m.group(2)) for m in _STEM_MX_BLOCK.finditer(str(stem))}


# ── kernel parameters ────────────────────────────────────────────────────────

# Kernels without a matrix instruction (Dot2) carry an all-zero
# `matrixInstruction`; the runtime hands tilewright this MI for them.
DOT2_MI = (1, 1, 64)


def _matrix_instruction(sm: Dict[str, Any]) -> Tuple[int, int, int]:
    mi = list(sm.get("matrixInstruction") or [])
    mi += [0] * (3 - len(mi))
    m, n, k = (int(v or 0) for v in mi[:3])
    if m == 0 and n == 0 and k == 0:
        return DOT2_MI
    return m, n, k


def _cache_hint(sm: Dict[str, Any], operand: str, tdm: int) -> int:
    # The integration must hand tilewright the same value: TensileLite's
    # ContractionSolution::cacheHintA/B, 0 for a TDM-loaded operand
    # (TilewrightRanker::makeConfig; tests/data/tdm_cache_hint_cases.tsv).
    if tdm_loaded(tdm, operand):
        return 0
    if sm.get("hasTemporalHint"):
        return 4 if int(sm.get(f"temporalHint{operand}", 0) or 0) in (1, 3) else 0
    return int(sm.get(f"nonTemporal{operand}", 0) or 0)


# ── operands the tensor data mover loads ─────────────────────────────────────

TDM_OPERAND_BITS: Dict[str, int] = {"A": 1, "B": 2}
TDM_INST_VALUES = range(4)
# sizeMapping keys a library that serializes TDMInst may use.
TDM_INST_KEYS = ("tdmInst", "TDMInst")
_TDM_TOKEN = re.compile(r"_TDMI(\d+)(?=_|$)")
_HINT_TOKENS = {op: re.compile(rf"(?<=_TH{op})n?\d+(?=_|$)") for op in TDM_OPERAND_BITS}


def _spelled_tdm(name: Any) -> Set[int]:
    return {int(v) for v in _TDM_TOKEN.findall(str(name or ""))}


def tdm_inst_of_name(name: Any) -> Optional[int]:
    """The TDMInst a solution name spells (`_TDMI<n>_`); None when it spells
    none or several."""
    spelled = _spelled_tdm(name)
    return spelled.pop() if len(spelled) == 1 else None


def tdm_inst(sol: Mapping[str, Any]) -> int:
    """TDMInst of a solution: its sizeMapping's value, else the `_TDMI<n>_`
    token of its name, else 0. ValueError when the two disagree, the name
    spells several, or the value is not one TensileLite takes."""
    sm = sol.get("sizeMapping") or {}
    name = sol.get("name") or sol.get("kernelName") or ""
    spelled = _spelled_tdm(name)
    if len(spelled) > 1:
        raise ValueError(f"its name spells TDMInst {sorted(spelled)}")
    given = next((sm[k] for k in TDM_INST_KEYS if sm.get(k) is not None), None)
    if given is None:
        value = spelled.pop() if spelled else 0
    else:
        value = _int64(given, "tdmInst")
        if spelled and spelled != {value}:
            raise ValueError(
                f"sizeMapping tdmInst {value}, but its name spells TDMI{spelled.pop()}"
            )
    if value not in TDM_INST_VALUES:
        raise ValueError(f"TDMInst {value} is not one of {list(TDM_INST_VALUES)}")
    return value


def tdm_loaded(tdm: Optional[int], operand: str) -> bool:
    """Whether TDMInst `tdm` has the tensor data mover load `operand` (A, B)."""
    return bool(int(tdm or 0) & TDM_OPERAND_BITS[operand])


# The kernel identity rule of a library's kernels (lib/kernel_identity.py),
# by the arch its stem ends in: gfx1250's names cluster shapes and raw
# temporal hints; every other arch's masks the hints of TDM-loaded operands.
CLUSTER_IDENTITY_RULE = "cd_th_v1"
DEFAULT_IDENTITY_RULE = "tdm_th_v1"
CLUSTER_RULE_ARCHS = ("gfx1250",)


def identity_rule_of_stem(stem: Any) -> str:
    """The identity rule of the kernels of library file `stem` (a stem or a
    file name): CLUSTER_IDENTITY_RULE when the last `_` part of the stem,
    without a `-` suffix such as `-strict`, is in CLUSTER_RULE_ARCHS, else
    DEFAULT_IDENTITY_RULE."""
    name = Path(str(stem)).name
    for suffix in (".zlib", ".dat"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    arch = name.rsplit("_", 1)[-1].split("-", 1)[0]
    return (
        CLUSTER_IDENTITY_RULE if arch in CLUSTER_RULE_ARCHS else DEFAULT_IDENTITY_RULE
    )


def _stamped(info: Dict[str, Any], rule: str) -> Dict[str, Any]:
    """`info` with its identity rule, which only a rule other than
    DEFAULT_IDENTITY_RULE writes, so other archs' entries stay as they were."""
    if rule != DEFAULT_IDENTITY_RULE:
        info["identity_rule"] = rule
    return info


def canonical_name(
    name: Any, tdm: Optional[int] = None, rule: Optional[str] = None
) -> str:
    """`name` with the temporal-hint token (`_THA<v>_`, `_THB<v>_`) of each
    operand TDMInst `tdm` (None: the one the name spells) loads set to 0:
    the name of every solution that differs from it only in hints that do
    not reach the code. Under identity rule CLUSTER_IDENTITY_RULE the hints
    reach the code and the name is its own."""
    out = str(name or "")
    if rule == CLUSTER_IDENTITY_RULE:
        return out
    if tdm is None:
        tdm = tdm_inst_of_name(out)
    for operand, token in _HINT_TOKENS.items():
        if tdm_loaded(tdm, operand):
            out = token.sub("0", out)
    return out


# ── kernel attributes ────────────────────────────────────────────────────────

_EXECUTION_POLICY = "<execution policy>"

# (attribute names, sizeMapping key, C++ SizeMapping defaults, key required by
# TensileLite). A vector key (dim3, std::array) fills its names in element
# order. Members without a C++ initializer (waveNum, threadTile, WaveGroup)
# default to 0. TensileLite hands the engine the same names and values from
# its SizeMapping.
_ATTRIBUTE_KEYS: Tuple[Tuple[Tuple[str, ...], str, Tuple[int, ...], bool], ...] = (
    (("wave_num",), "waveNum", (0,), True),
    (("work_group_x", "work_group_y", "work_group_z"), "workGroup", (0, 0, 0), True),
    (
        ("thread_tile_x", "thread_tile_y", "thread_tile_z"),
        "threadTile",
        (0, 0, 0),
        True,
    ),
    (("gwvw_c",), "gwvwC", (1,), True),
    (("stagger_u",), "staggerU", (0,), True),
    (("stagger_u_mapping",), "staggerUMapping", (0,), True),
    (("global_split_u_pgr",), "globalSplitUPGR", (0,), True),
    (("global_split_u",), "globalSplitU", (0,), True),
    (("stagger_stride_shift",), "staggerStrideShift", (0,), True),
    (("workgroup_mapping",), "workGroupMapping", (0,), True),
    (("workgroup_mapping_xcc",), "workGroupMappingXCC", (0,), True),
    (("workgroup_mapping_xcc_group",), "workGroupMappingXCCGroup", (0,), True),
    (("global_split_u_coalesced",), "globalSplitUCoalesced", (0,), True),
    (
        ("global_split_u_wgm_round_robin",),
        "globalSplitUWorkGroupMappingRoundRobin",
        (0,),
        True,
    ),
    (("pack_batch_dims",), "packBatchDims", (0,), False),
    (("pack_summation_dims",), "packSummationDims", (0,), False),
    (("magic_div_alg",), "magicDivAlg", (1,), False),
    (
        ("stream_k_atomic", "tile_processing_strategy", "work_assignment"),
        _EXECUTION_POLICY,
        (0, 0, 0),
        False,
    ),
    (("prefetch_across_persistent",), "prefetchAcrossPersistent", (0,), False),
    (("persistent_kernel",), "persistentKernel", (0,), False),
    (("persistent_kernel_along_batch",), "persistentKernelAlongBatch", (0,), False),
    (("source_kernel",), "sourceKernel", (0,), True),
    (("global_accumulation",), "globalAccumulation", (0,), True),
    (("adaptive_gemm_gsua",), "adaptiveGemmGSUA", (0,), False),
    (("activation_fused",), "activationFused", (1,), False),
    (("prefetch_global_read",), "PrefetchGlobalRead", (2,), True),
    (("math_clocks_unrolled_loop",), "MathClocksUnrolledLoop", (0,), True),
    (("non_temporal_a",), "nonTemporalA", (0,), True),
    (("non_temporal_b",), "nonTemporalB", (0,), True),
    (("temporal_hint_a",), "temporalHintA", (0,), False),
    (("temporal_hint_b",), "temporalHintB", (0,), False),
    (("temporal_hint_d",), "temporalHintD", (0,), False),
    (("has_temporal_hint",), "hasTemporalHint", (0,), False),
    (("adaptive_gemm_ntab",), "adaptiveGemmNTAB", (0,), False),
    (("custom_main_loop_scheduling",), "customMainLoopScheduling", (0,), True),
    (("use_subtile_impl",), "useSubtileImpl", (0,), False),
    (("source_swap",), "SourceSwap", (0,), False),
    (("non_temporal_d",), "NonTemporalD", (0,), True),
    (("wave_separate_global_read_a",), "WaveSeparateGlobalReadA", (0,), True),
    (("wave_separate_global_read_b",), "WaveSeparateGlobalReadB", (0,), True),
    (
        ("unroll_loop_swap_global_read_order",),
        "UnrollLoopSwapGlobalReadOrder",
        (0,),
        True,
    ),
    (("direct_to_vgpr_a",), "DirectToVgprA", (0,), True),
    (("direct_to_vgpr_b",), "DirectToVgprB", (0,), True),
    (("num_loads_coalesced_a",), "NumLoadsCoalescedA", (0,), True),
    (("num_loads_coalesced_b",), "NumLoadsCoalescedB", (0,), True),
    (("wave_group_0", "wave_group_1"), "WaveGroup", (0, 0), True),
    (("vector_width_a",), "VectorWidthA", (1,), True),
    (("vector_width_b",), "VectorWidthB", (1,), True),
    (("local_split_u",), "LocalSplitU", (1,), True),
    (("direct_to_lds_a",), "DirectToLdsA", (0,), True),
    (("direct_to_lds_b",), "DirectToLdsB", (0,), True),
    (("expert_scheduling_mode",), "ExpertSchedulingMode", (0,), False),
    (
        ("cluster_dim_x", "cluster_dim_y", "cluster_dim_z"),
        "clusterDim",
        (1, 1, 1),
        False,
    ),
)

ATTRIBUTE_NAMES: Tuple[str, ...] = tuple(
    name for names, _key, _defaults, _required in _ATTRIBUTE_KEYS for name in names
)

# SizeMapping members of type bool.
_BOOL_KEYS = frozenset(
    {
        "persistentKernelAlongBatch",
        "sourceKernel",
        "activationFused",
        "globalSplitUCoalesced",
        "globalSplitUWorkGroupMappingRoundRobin",
        "hasTemporalHint",
        "useSubtileImpl",
        "SourceSwap",
        "DirectToVgprA",
        "DirectToVgprB",
        "DirectToLdsA",
        "DirectToLdsB",
    }
)

# Enumerator names in C++ declaration order: the attribute value is the
# position (ContractionSolution.hpp TileProcessingStrategy / WorkAssignment).
TILE_PROCESSING_STRATEGIES: Tuple[str, ...] = ("None", "DataParallel", "StreamK")
WORK_ASSIGNMENTS: Tuple[str, ...] = ("StaticGrid", "DynamicWorkQueue", "Hybrid")

_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1


def _int64(value: Any, key: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(f"sizeMapping {key} {value!r} is not an integer")
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise ValueError(f"sizeMapping {key} {value} does not fit in int64")
    return value


def _scalar(sm: Mapping[str, Any], key: str, default: int) -> int:
    value = sm.get(key)
    if value is None:
        return default
    value = _int64(value, key)
    if key in _BOOL_KEYS and value not in (0, 1):
        raise ValueError(f"sizeMapping {key} {value} is not a bool")
    return value


def _vector(sm: Mapping[str, Any], key: str, defaults: Tuple[int, ...]) -> List[int]:
    value = sm.get(key)
    if value is None:
        return list(defaults)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"sizeMapping {key} {value!r} is not a list")
    given = [_int64(v, key) for v in value[: len(defaults)]]
    return given + list(defaults[len(given) :])


def _enumerator(sm: Mapping[str, Any], key: str, names: Tuple[str, ...]) -> int:
    value = sm.get(key, names[0])
    if not isinstance(value, str) or value not in names:
        raise ValueError(f"sizeMapping {key} {value!r} is not one of {names}")
    return names.index(value)


def _execution_policy(sm: Mapping[str, Any]) -> Tuple[int, int, int]:
    """(stream_k_atomic, tile_processing_strategy, work_assignment) as
    TensileLite reads them (Serialization/ContractionSolution.hpp): the legacy
    streamK / streamKForceDPOnly keys replace the canonical ones, and
    ValueError for the combinations it rejects."""
    strategy = _enumerator(sm, "tileProcessingStrategy", TILE_PROCESSING_STRATEGIES)
    assignment = _enumerator(sm, "workAssignment", WORK_ASSIGNMENTS)
    atomic = _scalar(sm, "streamKAtomic", 0)
    legacy_mode = _scalar(sm, "streamK", 0)
    legacy_dp = _scalar(sm, "streamKForceDPOnly", 0)
    if legacy_dp not in (0, 1):
        raise ValueError("streamKForceDPOnly must be 0 or 1")
    if legacy_dp and (legacy_mode != 3 or atomic != 0):
        raise ValueError("streamKForceDPOnly requires non-atomic streamK 3")
    if "streamK" in sm or "streamKForceDPOnly" in sm:
        if legacy_mode not in (0, 3, 4, 5):
            raise ValueError(f"unsupported legacy streamK mode {legacy_mode}")
        if legacy_dp:
            want_strategy = TILE_PROCESSING_STRATEGIES.index("DataParallel")
        elif legacy_mode:
            want_strategy = TILE_PROCESSING_STRATEGIES.index("StreamK")
        else:
            want_strategy = TILE_PROCESSING_STRATEGIES.index("None")
        want_assignment = WORK_ASSIGNMENTS.index(
            {4: "DynamicWorkQueue", 5: "Hybrid"}.get(legacy_mode, "StaticGrid")
        )
        if ("tileProcessingStrategy" in sm and strategy != want_strategy) or (
            "workAssignment" in sm
            and want_strategy != 0
            and assignment != want_assignment
        ):
            raise ValueError("conflicting legacy and canonical execution policy")
        strategy, assignment = want_strategy, want_assignment
        if legacy_mode == 0:
            atomic = 0
    if strategy == 0:
        assignment = 0
    if atomic not in (0, 1):
        raise ValueError("streamKAtomic must be 0 or 1")
    if atomic and strategy != TILE_PROCESSING_STRATEGIES.index("StreamK"):
        raise ValueError("streamKAtomic requires tileProcessingStrategy StreamK")
    if strategy == TILE_PROCESSING_STRATEGIES.index("DataParallel") and assignment:
        raise ValueError("DataParallel supports workAssignment StaticGrid only")
    return atomic, strategy, assignment


def kernel_attributes(sm: Mapping[str, Any]) -> Dict[str, int]:
    """Named attributes of one solution's sizeMapping, every name of
    ATTRIBUTE_NAMES as an int64: bools are 0/1, an absent key takes the C++
    SizeMapping default. ValueError for a value TensileLite cannot read."""
    out: Dict[str, int] = {}
    for names, key, defaults, _required in _ATTRIBUTE_KEYS:
        if key == _EXECUTION_POLICY:
            values: Iterable[int] = _execution_policy(sm)
        elif len(names) == 1:
            values = (_scalar(sm, key, defaults[0]),)
        else:
            values = _vector(sm, key, defaults)
        out.update(zip(names, values))
    return out


def missing_size_mapping_keys(sm: Mapping[str, Any]) -> List[str]:
    """Attribute keys TensileLite requires that `sm` lacks; their attributes
    take the C++ defaults."""
    return [
        key
        for _names, key, _defaults, required in _ATTRIBUTE_KEYS
        if required and sm.get(key) is None
    ]


# The attribute of a kernel written by hand, 1 on such a kernel and absent on
# every other. It comes from the solution's `customKernel`, not from its
# sizeMapping, and TensileLite hands it to no engine: only the launch rule
# (lib/hipblaslt_launch.py) reads it, since TensileLite reduces the partial
# tiles of a hand-written Stream-K kernel in a tree only.
HAND_WRITTEN = "hand_written"

# The other launch-only attributes, which TensileLite hands to no engine either:
# rule version 3 of the launch rule (lib/hipblaslt_launch.py
# LAUNCH_ATTRIBUTES_V3) reads the first three, the audits the last. Whether the
# kernel redistributes the extra iterations of a Stream-K split within each tile
# (internalArgsSupport.perTileExtraIters), the bytes of one element of its
# partial tiles (sizeMapping.workspaceSizePerElemC), its static obstacle to a
# uniform summation order (`uso_static_obstacle`) and whether it keeps a
# row-uniform StaggerU under one (internalArgsSupport.staggerU, for a persistent
# kernel with the per-tile extras). Like HAND_WRITTEN each is absent where it
# says nothing; the element size is there whenever the sizeMapping has one.
# Then, read by the launch rule's uniform summation order check alone: whether
# a kernel written by hand declares that it reduces every row of D in the same
# order (customKernel.uniformSummationOrder), without which TensileLite
# refuses it under one.
PER_TILE_EXTRA_ITERS = "per_tile_extra_iters"
WORKSPACE_SIZE_PER_ELEM_C = "workspace_size_per_elem_c"
USO_STATIC_OBSTACLE = "uso_static_obstacle"
ROW_UNIFORM_STAGGER = "row_uniform_stagger"
USO_DECLARED = "uso_declared"
# Last, those of a Stream-K kernel of TensileLite's spatial-cluster argument
# layout alone, which rule version 4 of the launch rule reads
# (LAUNCH_ATTRIBUTES_V4, spatial_cluster_errors): the layout, the persistent
# loop args version of its internalArgsSupport, SPATIAL_CLUSTER_LAYOUT (the
# build gives it every generated static Stream-K kernel with a cluster); the
# unroll iterations of its unit of K (`k_granularity`) where above one;
# whether TensileLite reduces its partial tiles in a tree whatever the problem
# (getSKReduction: a sparse, gradient or initial-strides problem type, or the
# subtile implementation); and whether TensileLite launches it not at all
# (validatePersistentLoopArgs: a kernel argument version other than
# CLUSTER_KERNEL_ARGS_VERSION, an amax output, a bias gradient).
PERSISTENT_LOOP_ARGS_VERSION = "persistent_loop_args_version"
SK_K_GRANULARITY = "sk_k_granularity"
CLUSTER_TREE_ONLY = "cluster_tree_only"
CLUSTER_UNSUPPORTED = "cluster_unsupported"
SPATIAL_CLUSTER_LAYOUT = 2
CLUSTER_KERNEL_ARGS_VERSION = 3
LAUNCH_ONLY_ATTRIBUTES = (
    HAND_WRITTEN,
    PER_TILE_EXTRA_ITERS,
    WORKSPACE_SIZE_PER_ELEM_C,
    USO_STATIC_OBSTACLE,
    ROW_UNIFORM_STAGGER,
    USO_DECLARED,
    PERSISTENT_LOOP_ARGS_VERSION,
    SK_K_GRANULARITY,
    CLUSTER_TREE_ONLY,
    CLUSTER_UNSUPPORTED,
)


# The K elements one scale fetch of the host-preswizzled MX scale layout
# (mxScaleFormat 1) serves, which Stream-K never cuts inside.
MX_SCALE_SWIZZLE_K = 256


def k_granularity(sol: Mapping[str, Any]) -> int:
    """The unroll iterations of one unit of K that Stream-K hands out whole
    (ContractionSolution::skKGranularity()): MX_SCALE_SWIZZLE_K / depthU for
    the host-preswizzled MX scale layout with a depthU below and dividing
    it, else 1."""
    sm = sol.get("sizeMapping") or {}
    pt = sol.get("problemType") or {}
    fmt = pt.get("mxScaleFormat")
    depth_u = 0 if sm.get("depthU") is None else _int64(sm["depthU"], "depthU")
    if (
        fmt is None
        or _int64(fmt, "mxScaleFormat") != 1
        or not 0 < depth_u < MX_SCALE_SWIZZLE_K
        or MX_SCALE_SWIZZLE_K % depth_u != 0
    ):
        return 1
    return MX_SCALE_SWIZZLE_K // depth_u


def uso_static_obstacle(sol: Mapping[str, Any]) -> int:
    """The solution's static obstacle to a uniform summation order as the
    1-based position of its token in USO_STATIC_OBSTACLES, 0 for none: the
    first clause of TensileLite's streamKUniformSummationOrderObstacle that
    what the solution decides alone meets
    (ContractionSolution::uniformSummationOrderKernelObstacle()), absent keys
    taking TensileLite's defaults."""
    sm = sol.get("sizeMapping") or {}
    pt = sol.get("problemType") or {}

    def value(source: Mapping[str, Any], key: str, default: int = 0) -> int:
        v = source.get(key)
        return default if v is None else _int64(v, key)

    work_group = list(sm.get("workGroup") or []) + [0, 0, 0]
    mi = list(sm.get("matrixInstruction") or []) + [0, 0, 0]
    mx_a, mx_b = value(pt, "mxBlockA"), value(pt, "mxBlockB")
    pack = value(sm, "packBatchDims")
    mx = (mx_a != 0 or mx_b != 0) and value(pt, "mxScaleFormat") != 2
    clauses = {
        "StreamKAtomic": value(sm, "streamKAtomic") != 0,
        "UseInitialStridesCD": value(pt, "useInitialStridesCD") != 0,
        "PackedC0Index": bool(pack & 0x1),
        "PackedC1Index": bool(pack & 0x2),
        "WaveSplitK": _int64(work_group[2], "workGroup") > 1
        and value(sm, "LocalSplitU", 1) <= 1,
        "MXScaleFormat": mx and value(pt, "mxScaleFormat") != 1,
        "MXBlockSize": mx and (mx_a not in (0, 32) or mx_b not in (0, 32)),
        "MXMatrixInstK": mx and _int64(mi[2], "matrixInstruction") != 128,
        "MXScaleSwizzleGranule": mx
        and value(sm, "depthU") * k_granularity(sol) % MX_SCALE_SWIZZLE_K != 0,
    }
    for position, token in enumerate(USO_STATIC_OBSTACLES, 1):
        if clauses[token]:
            return position
    return 0


def launch_only_attributes(sol: Mapping[str, Any], strategy: int) -> Dict[str, int]:
    """The launch-only attributes of a solution whose tile processing strategy
    is `strategy` (0 none, 1 DataParallel, 2 Stream-K), but HAND_WRITTEN."""
    sm = sol.get("sizeMapping") or {}
    ia = sol.get("internalArgsSupport") or {}
    out: Dict[str, int] = {}
    per_tile = bool(ia.get("perTileExtraIters", False))
    if per_tile:
        out[PER_TILE_EXTRA_ITERS] = 1
    if sm.get("workspaceSizePerElemC") is not None:
        out[WORKSPACE_SIZE_PER_ELEM_C] = _int64(
            sm["workspaceSizePerElemC"], "workspaceSizePerElemC"
        )
    obstacle = uso_static_obstacle(sol)
    if obstacle:
        out[USO_STATIC_OBSTACLE] = obstacle
    if bool(ia.get("staggerU", False)) and (strategy == 0 or per_tile):
        out[ROW_UNIFORM_STAGGER] = 1
    layout = ia.get("persistentLoopArgsVersion")
    if strategy == 2 and layout is not None:
        layout = _int64(layout, "persistentLoopArgsVersion")
    if strategy == 2 and layout == SPATIAL_CLUSTER_LAYOUT:
        out.update(_spatial_cluster_attributes(sol))
    return out


def _spatial_cluster_attributes(sol: Mapping[str, Any]) -> Dict[str, int]:
    """The launch-only attributes of a Stream-K kernel of the spatial-cluster
    layout (LAUNCH_ONLY_ATTRIBUTES' last four)."""
    sm = sol.get("sizeMapping") or {}
    pt = sol.get("problemType") or {}
    ia = sol.get("internalArgsSupport") or {}

    def flag(source: Mapping[str, Any], key: str) -> bool:
        v = source.get(key)
        return v is not None and _int64(v, key) != 0

    out = {PERSISTENT_LOOP_ARGS_VERSION: SPATIAL_CLUSTER_LAYOUT}
    unit = k_granularity(sol)
    if unit > 1:
        out[SK_K_GRANULARITY] = unit
    if any(flag(pt, k) for k in ("sparse", "useGradient", "useInitialStridesCD")) or (
        flag(sm, "useSubtileImpl")
    ):
        out[CLUSTER_TREE_ONLY] = 1
    # TensileLite takes an absent argument version as 0.
    if (
        _int64(ia.get("version", 0), "version") != CLUSTER_KERNEL_ARGS_VERSION
        or flag(pt, "outputAmaxD")
        or (flag(pt, "useGradient") and flag(pt, "useBias"))
    ):
        out[CLUSTER_UNSUPPORTED] = 1
    return out


def is_hand_written(sol: Mapping[str, Any]) -> bool:
    """Whether a solution's kernel was written by hand: its `customKernel`
    names a kernel and does not say that it was generated, an absent
    `generated` being false (ContractionSolution::handwrittenCustomKernel)."""
    ck = sol.get("customKernel")
    return (
        isinstance(ck, Mapping)
        and bool(ck.get("name"))
        and not bool(ck.get("generated", False))
    )


def kernel_dat_info(sol: Dict[str, Any]) -> Dict[str, Any]:
    """Identifiers and `tilewright::Config` parameters of one solution:

    sol_idx_global, sol_idx_local, kernel_name,
    mt_m, mt_n, mt_k (depthU), mi_m, mi_n, mi_k,
    occupancy (CUOccupancy clamped to >= 1),
    cache_hints_a, cache_hints_b (0 for a TDM-loaded operand),
    grvw_a, grvw_b, gwvw_d,
    attributes (`kernel_attributes`, with HAND_WRITTEN 1 for a kernel
      written by hand and the other LAUNCH_ONLY_ATTRIBUTES),
    tdm_inst (`tdm_inst`)

    ValueError, naming the solution, when its sizeMapping holds a value
    TensileLite cannot read."""
    sm = sol.get("sizeMapping", {}) or {}
    mt = sm.get("macroTile") or [0, 0, 0]
    mi_m, mi_n, mi_k = _matrix_instruction(sm)
    try:
        attributes = kernel_attributes(sm)
        tdm = tdm_inst(sol)
        attributes.update(
            launch_only_attributes(sol, attributes["tile_processing_strategy"])
        )
    except ValueError as e:
        raise ValueError(f"solution {sol.get('index')}: {e}") from None
    if is_hand_written(sol):
        attributes[HAND_WRITTEN] = 1
        if bool(sol["customKernel"].get("uniformSummationOrder", False)):
            attributes[USO_DECLARED] = 1
    return {
        "sol_idx_global": sol.get("index"),
        "sol_idx_local": sol.get("libraryLogicIndex"),
        "kernel_name": sol.get("name") or sol.get("kernelName") or "",
        "mt_m": int(mt[0]),
        "mt_n": int(mt[1]),
        "mt_k": int(sm.get("depthU", 0) or 0),
        "mi_m": mi_m,
        "mi_n": mi_n,
        "mi_k": mi_k,
        "occupancy": max(int(sm.get("CUOccupancy", 1) or 1), 1),
        "cache_hints_a": _cache_hint(sm, "A", tdm),
        "cache_hints_b": _cache_hint(sm, "B", tdm),
        "grvw_a": int(sm.get("grvwA", 1) or 1),
        "grvw_b": int(sm.get("grvwB", 1) or 1),
        "gwvw_d": int(sm.get("gwvwD", 1) or 1),
        "attributes": attributes,
        "tdm_inst": tdm,
    }


def sig_from_row(row: Dict[str, Any]) -> Tuple[int, ...]:
    """Kernel signature (mt_m, mt_n, mt_k, mi_m, mi_n, mi_k, cache_hints_a,
    cache_hints_b) of an enriched chunk_*.csv row: the fields the engine's
    per-cell whitelist matches on."""

    def _i(k, d=0):
        v = row.get(k, d)
        try:
            return int(v) if v != "" else d
        except (TypeError, ValueError):
            return d

    return (
        _i("mt_m"),
        _i("mt_n"),
        _i("mt_k"),
        _i("mi_m"),
        _i("mi_n"),
        _i("mi_k"),
        _i("cache_hints_a"),
        _i("cache_hints_b"),
    )


# ── loading libraries ────────────────────────────────────────────────────────


def library_logic_path(dat_dir, library_stem: str) -> Path:
    """`<dat_dir>/<library_stem>.dat.zlib` or `.dat`, whichever exists.
    Raises FileNotFoundError when neither does."""
    for suffix in LOGIC_SUFFIXES:
        p = Path(dat_dir) / f"{library_stem}{suffix}"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"library {library_stem!r}: neither {library_stem}.dat nor "
        f"{library_stem}.dat.zlib exists in {dat_dir}"
    )


def prediction_table(data: Mapping[str, Any]) -> Optional[List[int]]:
    """Solution indices of the Prediction library of a logic file (the
    `table` of TensileLite's ProblemPredictionLibrary), in table order, or
    None when the file has no Prediction library. ValueError when it has
    several that differ, or a table that is not a list of distinct solution
    indices."""
    tables: Set[Tuple[int, ...]] = set()
    stack: List[Any] = [data.get("library")]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("type") == "Prediction" and "table" in node:
                table = node["table"]
                if not isinstance(table, list) or not all(
                    isinstance(i, int) and not isinstance(i, bool) for i in table
                ):
                    raise ValueError("a Prediction table is not a list of indices")
                if len(set(table)) != len(table):
                    raise ValueError("a Prediction table repeats a solution index")
                tables.add(tuple(table))
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    if len(tables) > 1:
        raise ValueError(f"{len(tables)} different Prediction tables")
    return list(tables.pop()) if tables else None


class NoPredictionTable(ValueError):
    """A library file without the Prediction table a caller requires."""


def load_library_kernels(dat_dir, library_stem: str) -> List[Dict[str, Any]]:
    """`kernel_dat_info` of the kernel pool hipBLASLt ranks with tilewright
    for one library, in pool order: the solutions of its Prediction table in
    table order, or every solution in file order when the file has no
    Prediction library. Raises FileNotFoundError / ValueError when the
    library is missing or unreadable, its Prediction table cannot be
    followed, or it holds a solution TensileLite cannot read."""
    return library_table_kernels(dat_dir, library_stem)[0]


def library_table_kernels(
    dat_dir, library_stem: str, require_table: bool = False
) -> Tuple[List[Dict[str, Any]], bool]:
    """(`load_library_kernels`, whether the file has a Prediction table);
    with `require_table` a file without one raises NoPredictionTable."""
    path = library_logic_path(dat_dir, library_stem)
    data = read_tensile_logic(path)
    if data is None:
        raise ValueError(f"unreadable Tensile logic file: {path}")
    solutions = data.get("solutions", []) or []
    try:
        table = prediction_table(data)
        if table is None and require_table:
            raise NoPredictionTable("the file has no Prediction table")
        if table is not None:
            by_index: Dict[Any, Dict[str, Any]] = {}
            for sol in solutions:
                by_index.setdefault(sol.get("index"), sol)
            absent = [i for i in table if i not in by_index]
            if absent:
                raise ValueError(
                    f"the Prediction table names {len(absent)} solution(s) the "
                    f"file does not hold, e.g. {absent[0]}"
                )
            solutions = [by_index[i] for i in table]
        rule = identity_rule_of_stem(library_stem)
        return [
            _stamped(kernel_dat_info(sol), rule) for sol in solutions
        ], table is not None
    except NoPredictionTable as e:
        raise NoPredictionTable(f"{path}: {e}") from None
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


@dataclass
class KernelIndex:
    """Runtime solution index -> `kernel_dat_info`, over the loaded files,
    and the file holding it (`file_of`). `missing_keys` counts, per
    sizeMapping key TensileLite requires, the indexed solutions without
    it."""

    by_index: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    files: List[str] = field(default_factory=list)
    file_of: Dict[int, str] = field(default_factory=dict)
    unreadable: List[str] = field(default_factory=list)
    invalid: List[str] = field(default_factory=list)
    skipped_scale_mode: int = 0
    duplicate_indices: int = 0
    missing_keys: Dict[str, int] = field(default_factory=dict)


def load_kernel_index(
    dat_dir,
    *,
    library_stem: Optional[str] = None,
    scale_mode: Optional[int] = None,
) -> KernelIndex:
    """Index the solutions of one library (`library_stem`) or, without a stem,
    of every contraction library in `dat_dir` whose scale mode matches
    `scale_mode` (all of them when `scale_mode` is None).

    An explicit stem that is missing, unreadable or holds a solution
    TensileLite cannot read raises; in directory mode such files are skipped
    and listed in `unreadable` / `invalid` (with the reason). A solution index
    seen twice keeps its first entry and counts in `duplicate_indices`."""
    out = KernelIndex()
    missing: Counter = Counter()
    if library_stem:
        paths = [library_logic_path(dat_dir, library_stem)]
    else:
        paths = []
        for fname in sorted(os.listdir(dat_dir)):
            if not is_tensile_contraction_logic(fname):
                continue
            if scale_mode is not None and parse_scale_mode(fname) != int(scale_mode):
                out.skipped_scale_mode += 1
                continue
            paths.append(Path(dat_dir) / fname)
    for path in paths:
        data = read_tensile_logic(path)
        if data is None:
            if library_stem:
                raise ValueError(f"unreadable Tensile logic file: {path}")
            out.unreadable.append(path.name)
            continue
        solutions = [
            s for s in data.get("solutions", []) or [] if s.get("index") is not None
        ]
        try:
            rule = identity_rule_of_stem(path.name)
            infos = [_stamped(kernel_dat_info(sol), rule) for sol in solutions]
        except ValueError as e:
            if library_stem:
                raise ValueError(f"{path}: {e}") from None
            out.invalid.append(f"{path.name}: {e}")
            continue
        out.files.append(path.name)
        for sol, info in zip(solutions, infos):
            gi = sol["index"]
            if int(gi) in out.by_index:
                out.duplicate_indices += 1
                continue
            out.by_index[int(gi)] = info
            out.file_of[int(gi)] = path.name
            missing.update(missing_size_mapping_keys(sol.get("sizeMapping") or {}))
    out.missing_keys = dict(sorted(missing.items()))
    return out


# ── kernel attribute file ────────────────────────────────────────────────────

KERNELS_FILE = "kernels.json"
# The key of the launch-only attributes in a kernel attribute file.
LAUNCH_ATTRIBUTES_KEY = "launch_attributes"


def write_kernel_attributes(
    path,
    kernels: Mapping[int, Mapping[str, Any]],
    library_stem: Optional[str],
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    """`kernels.json`: the attributes of each solution index of `kernels`
    (`kernel_dat_info` entries), as lists in ATTRIBUTE_NAMES order, the
    ascending solution indices of those written by hand under HAND_WRITTEN
    when there are any, the other launch-only attributes a kernel has under
    LAUNCH_ATTRIBUTES_KEY ({solution index: {name: value}}) when any has
    one, and the entries of `extra`."""
    doc = {
        "library_stem": library_stem,
        "attribute_names": list(ATTRIBUTE_NAMES),
        "kernels": {
            str(sid): [int(info["attributes"][n]) for n in ATTRIBUTE_NAMES]
            for sid, info in sorted(kernels.items())
        },
        **dict(extra or {}),
    }
    hand = [
        int(sid)
        for sid, info in sorted(kernels.items())
        if info["attributes"].get(HAND_WRITTEN)
    ]
    if hand:
        doc[HAND_WRITTEN] = hand
    launch = {}
    for sid, info in sorted(kernels.items()):
        values = {
            n: int(info["attributes"][n])
            for n in LAUNCH_ONLY_ATTRIBUTES[1:]
            if n in info["attributes"]
        }
        if values:
            launch[str(sid)] = values
    if launch:
        doc[LAUNCH_ATTRIBUTES_KEY] = launch
    atomic_write_text(Path(path), json.dumps(doc, separators=(",", ":")) + "\n")


def kernel_attributes_of_doc(doc: Mapping[str, Any]) -> Dict[int, Dict[str, int]]:
    """Solution index -> attributes of a parsed `kernels.json`, HAND_WRITTEN
    1 on the kernels it lists as written by hand and the other launch-only
    attributes it records. ValueError when it is malformed."""
    try:
        names = [str(n) for n in doc["attribute_names"]]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("attribute names must be non-empty and unique")
        out: Dict[int, Dict[str, int]] = {}
        for sid, values in doc["kernels"].items():
            if len(values) != len(names):
                raise ValueError(f"solution {sid} has {len(values)} values")
            out[int(sid)] = {n: _int64(v, n) for n, v in zip(names, values)}
        hand = doc.get(HAND_WRITTEN, [])
        if not isinstance(hand, list):
            raise ValueError(f"{HAND_WRITTEN} is not a list")
        for sid in hand:
            if isinstance(sid, bool) or not isinstance(sid, int) or sid not in out:
                raise ValueError(f"{HAND_WRITTEN} lists {sid!r}, no solution of it")
            out[sid][HAND_WRITTEN] = 1
        for sid, values in doc.get(LAUNCH_ATTRIBUTES_KEY, {}).items():
            if int(sid) not in out:
                raise ValueError(
                    f"{LAUNCH_ATTRIBUTES_KEY} names {sid!r}, no solution of it"
                )
            for n, v in values.items():
                if n not in LAUNCH_ONLY_ATTRIBUTES[1:]:
                    raise ValueError(f"{LAUNCH_ATTRIBUTES_KEY} holds {n!r}")
                out[int(sid)][n] = _int64(v, n)
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise ValueError(f"not a kernel attribute file ({e})") from None
    return out


def read_kernel_attributes(path) -> Dict[int, Dict[str, int]]:
    """Solution index -> attributes of a `kernels.json` file. ValueError when
    the file is malformed."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: not a kernel attribute file ({e})") from None
    try:
        return kernel_attributes_of_doc(doc)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
