# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GEMM dataflow IR."""

from .verify_dataflow import check_plan
from .edge_state import rederive_edge_state

__all__ = ["check_plan", "rederive_edge_state"]
