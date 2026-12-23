# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Automatic selection of LoopModel parameters (`LoopModelAutoSelect`).

  space      the values each free parameter may take
  evaluate   one candidate's θ and exact register count (tier 0's MX scale rings)
  resources  the GPRs a candidate needs, counted without alignment
  hw         gfx1250 costs, mirrored from StinkyTofu
  perf       the nest walk and its per-trip cost (tier 0)
  search     the order + register search, once per TDM split pair (`rankSplits`)
  expand     `LoopModelAutoSelect: N`: a fork's N best candidates that build and emit
  report     what was chosen, why, and what came next
"""
