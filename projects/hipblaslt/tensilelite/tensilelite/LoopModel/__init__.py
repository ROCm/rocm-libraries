# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LoopModel frontend exports, loaded only when requested.

Importing ``Tensile.LoopModel.loopir`` does not initialize Theta, scheduling,
or target decoding.
"""

from importlib import import_module

__all__ = [
    "Axis", "Global", "Shared", "Fragment", "RegionLayout", "Trajectory", "Movement",
    "Operand", "AgentAxisAssignment", "AgentAssignment", "Theta",
    "build_S", "derive_S", "group_live_peak", "group_register_buffers",
    "MmaShape", "plan_transfers", "mma_shape",
    "frag_regs", "free_tiles", "k_tiles",
    "operand_buffer_regs", "load_regs", "operand_tile_bytes",
    "operand_footprint_regs",
    "render_geometry", "render_operand_facts",
    "validate_loopir", "agent_assignment_consistency",
    "DecodedSchedule", "ThetaTargetProfile", "profile_for_program", "decode_theta",
    "LoopSkeleton",
    "QuantityTable",
]


_MODULE_EXPORTS = {
    "theta": (
        "Axis", "Global", "Shared", "Fragment", "RegionLayout", "Trajectory",
        "Movement", "Operand", "AgentAxisAssignment", "AgentAssignment", "Theta",
    ),
    "geometry": (
        "MmaShape", "plan_transfers", "mma_shape", "frag_regs", "free_tiles",
        "k_tiles", "operand_buffer_regs",
        "load_regs", "operand_tile_bytes", "operand_footprint_regs",
    ),
    "checks": ("validate_loopir", "agent_assignment_consistency"),
    "render": ("render_geometry", "render_operand_facts"),
    "decoder": (
        "DecodedSchedule", "ThetaTargetProfile",
        "profile_for_program",
    ),
    "skeleton": ("LoopSkeleton", "decode_theta"),
    "quantities": (
        "QuantityTable", "build_S", "derive_S", "group_live_peak", "group_register_buffers",
    ),
}
_LAZY = {
    name: module
    for module, names in _MODULE_EXPORTS.items()
    for name in names
}


def __getattr__(name):
    if name in _LAZY:
        value = getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
