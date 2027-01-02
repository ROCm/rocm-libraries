# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Baseline lanes for the rocKE attention benchmark harness.

``rocke-attention-bench`` (``rocke/library/benchmarks/common/attention_spec_bench.py``)
times rocKE on attention spec lists and can time other implementations of the
same problem next to it (``--baseline module:attr``, protocol in
``rocke/library/benchmarks/common/attention_baselines.py``). These baselines
use torch, AITER and FlyDSL, which rocKE itself does not, so they live here,
outside ``rocke/``; the harness puts this directory on the import path.

Each module exports baseline objects:

=================================  ==========================================
``attention_baselines.aiter_ua:UA``     AITER Triton ``unified_attention`` (paged KV;
                                        AITER picks its 2D or 3D kernel)
``attention_baselines.aiter_ua:UA_2D``  the same, forced to its 2D kernel
``attention_baselines.torch_sdpa:FLASH`` torch SDPA, flash backend (AOTriton on
                                        ROCm), forward and backward
``attention_baselines.flydsl:FLYDSL``   ROCm/FlyDSL flash attention (gfx942 /
                                        gfx950; ``FLYDSL_PATH`` names its checkout)
``attention_baselines.flydsl_gfx1250:FLYDSL``  AITER's FlyDSL
                                        ``flash_attn_varlen_d192_gfx1250``
=================================  ==========================================

Every baseline runs on the inputs the rocKE lane ran on
(:class:`dispatch.attention_spec.run.BaselineInputs`), is timed the way the
rocKE lane is (per-batch means of ``iters`` launches after ``warmup``, the
median of the batches after the first), and with ``--check`` compares its
output O to the same float64 reference. ``supports`` needs neither torch nor a
device.
"""
