# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Relax workspace stores after the exact eight-XCD owner map is proved."""
from tensilelite.Components.Subtile import mxopt


def partial_store_scope_bits(kernel, arrival=False):
    # Four/five peers must share an XCD before dropping system-scope coherence.
    if (mxopt.variant(kernel, "partial-store-scope") == "n32"
            and not mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel)):
        return " sc0 sc1"
    if (mxopt.enabled(kernel, "partial-store-scope") and kernel["WorkGroupMappingXCC"] == 8
            and mxopt.specialized_prologue.specialized_prologue_splitk128_gate(kernel)):
        nt = " nt" if mxopt.variant(kernel,"partial-store-scope") == "n32" and kernel["NonTemporalWS"] & 4 else ""
        return " sc0" if arrival else nt
    return " sc0 sc1"


def partial_store_scope_reset_bits(kernel):
    """The flag reset remains temporal; NonTemporalWS only describes partials."""
    if (mxopt.variant(kernel,"partial-store-scope") == "n32"
            and mxopt.splitk_xcd_colocation.splitk_xcd_colocation_n32_gate(kernel)):
        return ""
    return partial_store_scope_bits(kernel)
