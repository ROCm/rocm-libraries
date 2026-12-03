# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU probes of the tiling gates.

The analysis in `rocke.tiling` is pure Python. A probe compiles and launches a kernel to measure
what the analysis predicts. Probes are the only modules in `rocke.tiling` that may import the HIP
runtime, `rocke.helpers.compile`, `rocke.helpers.spec`, and `rocke.analysis` (rule R8).
"""
