# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Attention kernels written only with the tiling atoms (`rocke.tiling`), AICK-3607 F8.

| Module          | Builder              | Control                                                        |
|-----------------|----------------------|----------------------------------------------------------------|
| `atom_attn_fwd` | `build_atom_attn_fwd`| `build_attention_dense` of `library/kernels/gfx942` (fp16 D128)|

The control kernels stay in `library/kernels`. This package does not import them.
"""
