# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GEMM kernels written only with the tiling atoms (`rocke.tiling`), AICK-3607 WP7.

Each module re-expresses one hand-written kernel of `rocke.helpers.tiling.kernels`, which stays as the
control. Tuning tables (swizzle choices) are module-level constants.

| Module        | Builder             | Control                                   |
|---------------|---------------------|-------------------------------------------|
| `atom_k64`    | `build_atom_k64`    | `build_gfx942_gemm_k64` (gfx942, f16, f8) |
| `atom_k32`    | `build_atom_k32`    | `build_gfx942_gemm` (gfx942, f16, f8)     |
| `atom_dma`    | `build_atom_dma`    | `build_dma_gemm` (gfx950 f16)             |
| `atom_dma_f8` | `build_atom_dma_f8` | `build_dma_gemm_f8` (gfx950 f8)           |

WP8 held-out kernel (no hand-written control; the reference is hipBLASLt):
`atom_gemm_bias_act` (`build_atom_gemm_bias_act`, `run_atom_gemm_bias_act`): gfx950 f16, layouts
TN, NT, NN, TT, bias and relu or gelu.
"""
