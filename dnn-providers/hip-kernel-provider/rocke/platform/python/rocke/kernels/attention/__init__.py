# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Attention kernels written only with the tiling atoms (`rocke.tiling`), AICK-3607 F8.

| Module                 | Builder                       | Control                                                        |
|------------------------|-------------------------------|----------------------------------------------------------------|
| `atom_attn_fwd`        | `build_atom_attn_fwd`         | `build_attention_dense` of `library/kernels/gfx942` (fp16 D128)|
| `atom_attn_fwd_gfx950` | `build_atom_attn_fwd_gfx950`  | `build_attention_dense` of `library/kernels/gfx950` (fp16 D128), `LEVEL_A` and `LEVEL_B` |

The control kernels stay in `library/kernels`. This package does not import them.
"""
