#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# library/tests/parity/gfx950_gdn_decode_emit.py -- Python reference emitter
# for the gfx950 GDN & KDA single-token decode kernel family.
#
# Indices:
#   0..337    the first 338 golden cases from test_gdn_decode_golden.py
#   338..350  the 13 knob_state_saddr* golden cases
#   351..357  additional valid modes (lower_bound, f16/bf16, wtk=32 dpp, simple, custom name)
#   358..397  invalid specs exercising every reachable refusal path in is_valid_spec
#   398..400  valid KDA lower_bound spellings (-1.0 and two bounds that differ beyond
#             six digits, whose names must stay distinct)
#   401..402  ints beyond int32 (the C spec cannot carry them; see the .c twin)
#
# Keep indices stable: the native emitter (gfx950_gdn_decode_emit.c) mirrors
# every index. Append only; a case is invalid iff its id starts with "invalid_".
from __future__ import annotations

from kernels.gfx950.gdn_decode import GdnDecodeSpec, build_gdn_decode

_ARCH = "gfx950"
_GOLDEN_COUNT = 351
_INVALID_PREFIX = "invalid_"

# (case_id, spec, arch)
_CASES = (
    # ---- 0..337: the first 338 golden cases (test_gdn_decode_golden.py) ----
    # 0: default
    ("default", GdnDecodeSpec(), _ARCH),
    # 1: simple
    ("simple", GdnDecodeSpec(simple=True), _ARCH),
    # 2: no_l2norm
    ("no_l2norm", GdnDecodeSpec(use_qk_l2norm=False), _ARCH),
    # 3: kda_default
    ("kda_default", GdnDecodeSpec(gate_kind="kda"), _ARCH),
    # 4: kda_simple
    ("kda_simple", GdnDecodeSpec(gate_kind="kda", simple=True), _ARCH),
    # 5: kda_raw_gate
    ("kda_raw_gate", GdnDecodeSpec(gate_kind="kda", fuse_gate=False), _ARCH),
    # 6: default_stf32
    ("default_stf32", GdnDecodeSpec(state_dtype="f32"), _ARCH),
    # 7: simple_stf32
    ("simple_stf32", GdnDecodeSpec(state_dtype="f32", simple=True), _ARCH),
    # 8: kda_default_stf32
    ("kda_default_stf32", GdnDecodeSpec(state_dtype="f32", gate_kind="kda"), _ARCH),
    # 9: kda_simple_stf32
    (
        "kda_simple_stf32",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", simple=True),
        _ARCH,
    ),
    # 10: fused_gdn_stbf16_cv
    (
        "fused_gdn_stbf16_cv",
        GdnDecodeSpec(num_v_heads=16, num_warps=4, blocks_per_v_dim=1, fuse_conv=True),
        _ARCH,
    ),
    # 11: fused_gdn_stbf16_rn
    (
        "fused_gdn_stbf16_rn",
        GdnDecodeSpec(
            num_v_heads=16, num_warps=4, blocks_per_v_dim=1, fuse_out_norm=True
        ),
        _ARCH,
    ),
    # 12: fused_gdn_stbf16_cv_rn
    (
        "fused_gdn_stbf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 13: fused_gdn_stf32_cv
    (
        "fused_gdn_stf32_cv",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
        ),
        _ARCH,
    ),
    # 14: fused_gdn_stf32_rn
    (
        "fused_gdn_stf32_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 15: fused_gdn_stf32_cv_rn
    (
        "fused_gdn_stf32_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 16: fused_gdn_stf16_cv_rn
    (
        "fused_gdn_stf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 17: fused_gdn_iof16_stf16_cv_rn
    (
        "fused_gdn_iof16_stf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 18: fused_gdn_iof16_stf32_cv_rn
    (
        "fused_gdn_iof16_stf32_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 19: fused_kda_stbf16_cv
    (
        "fused_kda_stbf16_cv",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
        ),
        _ARCH,
    ),
    # 20: fused_kda_stbf16_rn
    (
        "fused_kda_stbf16_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 21: fused_kda_stbf16_cv_rn
    (
        "fused_kda_stbf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 22: fused_kda_stf32_cv
    (
        "fused_kda_stf32_cv",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
        ),
        _ARCH,
    ),
    # 23: fused_kda_stf32_rn
    (
        "fused_kda_stf32_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 24: fused_kda_stf32_cv_rn
    (
        "fused_kda_stf32_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 25: fused_kda_stf16_cv_rn
    (
        "fused_kda_stf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 26: fused_kda_iof16_stf16_cv_rn
    (
        "fused_kda_iof16_stf16_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 27: fused_kda_iof16_stf32_cv_rn
    (
        "fused_kda_iof16_stf32_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 28: fused_kda_stf32_cv_rn_w1
    (
        "fused_kda_stf32_cv_rn_w1",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 29: knob_state_load_hint
    ("knob_state_load_hint", GdnDecodeSpec(state_load_hint="streaming"), _ARCH),
    # 30: knob_state_store_hint
    ("knob_state_store_hint", GdnDecodeSpec(state_store_hint="streaming"), _ARCH),
    # 31: knob_dpp_reduce
    ("knob_dpp_reduce", GdnDecodeSpec(dpp_reduce=True), _ARCH),
    # 32: knob_xcd_remap
    ("knob_xcd_remap", GdnDecodeSpec(xcd_remap=True), _ARCH),
    # 33: knob_stream_rows
    ("knob_stream_rows", GdnDecodeSpec(stream_rows=True), _ARCH),
    # 34: knob_interleave_cols_stf32
    (
        "knob_interleave_cols_stf32",
        GdnDecodeSpec(state_dtype="f32", interleave_cols=True),
        _ARCH,
    ),
    # 35: knob_waves_per_eu
    ("knob_waves_per_eu", GdnDecodeSpec(waves_per_eu=4), _ARCH),
    # 36: knob_conv_once
    (
        "knob_conv_once",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 37: knob_conv_once_kda_stf32
    (
        "knob_conv_once_kda_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 38: knob_conv_once_norm_gate_once
    (
        "knob_conv_once_norm_gate_once",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 39: knob_out_lds
    (
        "knob_out_lds",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 40: knob_out_lds_norm_gate_once_kda
    (
        "knob_out_lds_norm_gate_once_kda",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 41: knob_out_lds_w1
    (
        "knob_out_lds_w1",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 42: knob_conv_once_kda_stf32_cv_rn_w1k8
    (
        "knob_conv_once_kda_stf32_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 43: knob_state_load_hint_gdn_stbf16_simple
    (
        "knob_state_load_hint_gdn_stbf16_simple",
        GdnDecodeSpec(simple=True, state_load_hint="streaming"),
        _ARCH,
    ),
    # 44: knob_state_load_hint_gdn_stbf16_fused_cv_rn
    (
        "knob_state_load_hint_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 45: knob_state_load_hint_gdn_stf32_simple
    (
        "knob_state_load_hint_gdn_stf32_simple",
        GdnDecodeSpec(state_dtype="f32", simple=True, state_load_hint="streaming"),
        _ARCH,
    ),
    # 46: knob_state_load_hint_gdn_stf32_plain
    (
        "knob_state_load_hint_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", state_load_hint="streaming"),
        _ARCH,
    ),
    # 47: knob_state_load_hint_gdn_stf32_fused_cv_rn
    (
        "knob_state_load_hint_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 48: knob_state_load_hint_kda_stbf16_simple
    (
        "knob_state_load_hint_kda_stbf16_simple",
        GdnDecodeSpec(gate_kind="kda", simple=True, state_load_hint="streaming"),
        _ARCH,
    ),
    # 49: knob_state_load_hint_kda_stbf16_plain
    (
        "knob_state_load_hint_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", state_load_hint="streaming"),
        _ARCH,
    ),
    # 50: knob_state_load_hint_kda_stbf16_fused_cv_rn
    (
        "knob_state_load_hint_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 51: knob_state_load_hint_kda_stf32_simple
    (
        "knob_state_load_hint_kda_stf32_simple",
        GdnDecodeSpec(
            state_dtype="f32", gate_kind="kda", simple=True, state_load_hint="streaming"
        ),
        _ARCH,
    ),
    # 52: knob_state_load_hint_kda_stf32_plain
    (
        "knob_state_load_hint_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", state_load_hint="streaming"),
        _ARCH,
    ),
    # 53: knob_state_load_hint_kda_stf32_fused_cv_rn
    (
        "knob_state_load_hint_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 54: knob_state_store_hint_gdn_stbf16_simple
    (
        "knob_state_store_hint_gdn_stbf16_simple",
        GdnDecodeSpec(simple=True, state_store_hint="streaming"),
        _ARCH,
    ),
    # 55: knob_state_store_hint_gdn_stbf16_fused_cv_rn
    (
        "knob_state_store_hint_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 56: knob_state_store_hint_gdn_stf32_simple
    (
        "knob_state_store_hint_gdn_stf32_simple",
        GdnDecodeSpec(state_dtype="f32", simple=True, state_store_hint="streaming"),
        _ARCH,
    ),
    # 57: knob_state_store_hint_gdn_stf32_plain
    (
        "knob_state_store_hint_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", state_store_hint="streaming"),
        _ARCH,
    ),
    # 58: knob_state_store_hint_gdn_stf32_fused_cv_rn
    (
        "knob_state_store_hint_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 59: knob_state_store_hint_kda_stbf16_simple
    (
        "knob_state_store_hint_kda_stbf16_simple",
        GdnDecodeSpec(gate_kind="kda", simple=True, state_store_hint="streaming"),
        _ARCH,
    ),
    # 60: knob_state_store_hint_kda_stbf16_plain
    (
        "knob_state_store_hint_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", state_store_hint="streaming"),
        _ARCH,
    ),
    # 61: knob_state_store_hint_kda_stbf16_fused_cv_rn
    (
        "knob_state_store_hint_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 62: knob_state_store_hint_kda_stf32_simple
    (
        "knob_state_store_hint_kda_stf32_simple",
        GdnDecodeSpec(
            state_dtype="f32",
            gate_kind="kda",
            simple=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 63: knob_state_store_hint_kda_stf32_plain
    (
        "knob_state_store_hint_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", state_store_hint="streaming"),
        _ARCH,
    ),
    # 64: knob_state_store_hint_kda_stf32_fused_cv_rn
    (
        "knob_state_store_hint_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 65: knob_dpp_reduce_gdn_stbf16_fused_cv_rn
    (
        "knob_dpp_reduce_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 66: knob_dpp_reduce_gdn_stf32_plain
    (
        "knob_dpp_reduce_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", dpp_reduce=True),
        _ARCH,
    ),
    # 67: knob_dpp_reduce_gdn_stf32_fused_cv_rn
    (
        "knob_dpp_reduce_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 68: knob_dpp_reduce_kda_stbf16_plain
    (
        "knob_dpp_reduce_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", dpp_reduce=True),
        _ARCH,
    ),
    # 69: knob_dpp_reduce_kda_stbf16_fused_cv_rn
    (
        "knob_dpp_reduce_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 70: knob_dpp_reduce_kda_stf32_plain
    (
        "knob_dpp_reduce_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", dpp_reduce=True),
        _ARCH,
    ),
    # 71: knob_dpp_reduce_kda_stf32_fused_cv_rn
    (
        "knob_dpp_reduce_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 72: knob_xcd_remap_gdn_stbf16_fused_cv_rn
    (
        "knob_xcd_remap_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 73: knob_xcd_remap_gdn_stf32_plain
    (
        "knob_xcd_remap_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", xcd_remap=True),
        _ARCH,
    ),
    # 74: knob_xcd_remap_gdn_stf32_fused_cv_rn
    (
        "knob_xcd_remap_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 75: knob_xcd_remap_kda_stbf16_plain
    (
        "knob_xcd_remap_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", xcd_remap=True),
        _ARCH,
    ),
    # 76: knob_xcd_remap_kda_stbf16_fused_cv_rn
    (
        "knob_xcd_remap_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 77: knob_xcd_remap_kda_stf32_plain
    (
        "knob_xcd_remap_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", xcd_remap=True),
        _ARCH,
    ),
    # 78: knob_xcd_remap_kda_stf32_fused_cv_rn
    (
        "knob_xcd_remap_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 79: knob_stream_rows_gdn_stbf16_fused_cv_rn
    (
        "knob_stream_rows_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 80: knob_stream_rows_gdn_stf32_plain
    (
        "knob_stream_rows_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", stream_rows=True),
        _ARCH,
    ),
    # 81: knob_stream_rows_gdn_stf32_fused_cv_rn
    (
        "knob_stream_rows_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 82: knob_stream_rows_kda_stbf16_plain
    (
        "knob_stream_rows_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", stream_rows=True),
        _ARCH,
    ),
    # 83: knob_stream_rows_kda_stbf16_fused_cv_rn
    (
        "knob_stream_rows_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 84: knob_stream_rows_kda_stf32_plain
    (
        "knob_stream_rows_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", stream_rows=True),
        _ARCH,
    ),
    # 85: knob_stream_rows_kda_stf32_fused_cv_rn
    (
        "knob_stream_rows_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 86: knob_interleave_cols_gdn_stf32_fused_cv_rn
    (
        "knob_interleave_cols_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 87: knob_interleave_cols_gdn_stf32_fused_cv_rn_co
    (
        "knob_interleave_cols_gdn_stf32_fused_cv_rn_co",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 88: knob_interleave_cols_kda_stf32_plain
    (
        "knob_interleave_cols_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", interleave_cols=True),
        _ARCH,
    ),
    # 89: knob_interleave_cols_kda_stf32_fused_cv_rn
    (
        "knob_interleave_cols_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 90: knob_interleave_cols_kda_stf32_fused_cv_rn_co
    (
        "knob_interleave_cols_kda_stf32_fused_cv_rn_co",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 91: knob_conv_once_gdn_stbf16_fused_cv_rn
    (
        "knob_conv_once_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 92: knob_conv_once_gdn_stf32_fused_cv
    (
        "knob_conv_once_gdn_stf32_fused_cv",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 93: knob_conv_once_gdn_stf32_fused_cv_rn
    (
        "knob_conv_once_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 94: knob_conv_once_kda_stbf16_fused_cv
    (
        "knob_conv_once_kda_stbf16_fused_cv",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 95: knob_conv_once_kda_stbf16_fused_cv_rn
    (
        "knob_conv_once_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 96: knob_conv_once_kda_stf32_fused_cv_rn
    (
        "knob_conv_once_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 97: knob_norm_gate_once_gdn_stf32_fused_cv_rn
    (
        "knob_norm_gate_once_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 98: knob_norm_gate_once_kda_stbf16_fused_cv_rn
    (
        "knob_norm_gate_once_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 99: knob_norm_gate_once_kda_stf32_fused_cv_rn
    (
        "knob_norm_gate_once_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 100: knob_out_lds_gdn_stbf16_fused_cv_rn
    (
        "knob_out_lds_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 101: knob_out_lds_gdn_stbf16_fused_cv_rn_ngo
    (
        "knob_out_lds_gdn_stbf16_fused_cv_rn_ngo",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 102: knob_out_lds_gdn_stf32_fused_rn
    (
        "knob_out_lds_gdn_stf32_fused_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 103: knob_out_lds_gdn_stf32_fused_cv_rn
    (
        "knob_out_lds_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 104: knob_out_lds_gdn_stf32_fused_cv_rn_ngo
    (
        "knob_out_lds_gdn_stf32_fused_cv_rn_ngo",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 105: knob_out_lds_kda_stbf16_fused_rn
    (
        "knob_out_lds_kda_stbf16_fused_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 106: knob_out_lds_kda_stbf16_fused_cv_rn
    (
        "knob_out_lds_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 107: knob_out_lds_kda_stf32_fused_rn
    (
        "knob_out_lds_kda_stf32_fused_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 108: knob_out_lds_kda_stf32_fused_cv_rn
    (
        "knob_out_lds_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 109: knob_out_lds_kda_stf32_fused_cv_rn_ngo
    (
        "knob_out_lds_kda_stf32_fused_cv_rn_ngo",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 110: knob_waves_per_eu_gdn_stbf16_simple
    (
        "knob_waves_per_eu_gdn_stbf16_simple",
        GdnDecodeSpec(simple=True, waves_per_eu=4),
        _ARCH,
    ),
    # 111: knob_waves_per_eu_gdn_stbf16_fused_cv_rn
    (
        "knob_waves_per_eu_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 112: knob_waves_per_eu_gdn_stf32_simple
    (
        "knob_waves_per_eu_gdn_stf32_simple",
        GdnDecodeSpec(state_dtype="f32", simple=True, waves_per_eu=4),
        _ARCH,
    ),
    # 113: knob_waves_per_eu_gdn_stf32_plain
    (
        "knob_waves_per_eu_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", waves_per_eu=4),
        _ARCH,
    ),
    # 114: knob_waves_per_eu_gdn_stf32_fused_cv_rn
    (
        "knob_waves_per_eu_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 115: knob_waves_per_eu_kda_stbf16_simple
    (
        "knob_waves_per_eu_kda_stbf16_simple",
        GdnDecodeSpec(gate_kind="kda", simple=True, waves_per_eu=4),
        _ARCH,
    ),
    # 116: knob_waves_per_eu_kda_stbf16_plain
    (
        "knob_waves_per_eu_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", waves_per_eu=4),
        _ARCH,
    ),
    # 117: knob_waves_per_eu_kda_stbf16_fused_cv_rn
    (
        "knob_waves_per_eu_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 118: knob_waves_per_eu_kda_stf32_simple
    (
        "knob_waves_per_eu_kda_stf32_simple",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", simple=True, waves_per_eu=4),
        _ARCH,
    ),
    # 119: knob_waves_per_eu_kda_stf32_plain
    (
        "knob_waves_per_eu_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", waves_per_eu=4),
        _ARCH,
    ),
    # 120: knob_waves_per_eu_kda_stf32_fused_cv_rn
    (
        "knob_waves_per_eu_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 121: knob_state_load_hint_dk64dv64_plain
    (
        "knob_state_load_hint_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 122: knob_state_load_hint_dk64dv64_fused_cv_rn
    (
        "knob_state_load_hint_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 123: knob_state_store_hint_dk64dv64_plain
    (
        "knob_state_store_hint_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 124: knob_state_store_hint_dk64dv64_fused_cv_rn
    (
        "knob_state_store_hint_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 125: knob_dpp_reduce_dk64dv64_plain
    (
        "knob_dpp_reduce_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 126: knob_dpp_reduce_dk64dv64_fused_cv_rn
    (
        "knob_dpp_reduce_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 127: knob_xcd_remap_dk64dv64_plain
    (
        "knob_xcd_remap_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 128: knob_xcd_remap_dk64dv64_fused_cv_rn
    (
        "knob_xcd_remap_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 129: knob_stream_rows_dk64dv64_plain
    (
        "knob_stream_rows_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 130: knob_stream_rows_dk64dv64_fused_cv_rn
    (
        "knob_stream_rows_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 131: knob_interleave_cols_dk64dv64_plain
    (
        "knob_interleave_cols_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 132: knob_interleave_cols_dk64dv64_fused_cv_rn
    (
        "knob_interleave_cols_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 133: knob_conv_once_dk64dv64_fused_cv_rn
    (
        "knob_conv_once_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 134: knob_norm_gate_once_dk64dv64_fused_cv_rn
    (
        "knob_norm_gate_once_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 135: knob_out_lds_dk64dv64_fused_cv_rn
    (
        "knob_out_lds_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 136: knob_waves_per_eu_dk64dv64_plain
    (
        "knob_waves_per_eu_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 137: knob_waves_per_eu_dk64dv64_fused_cv_rn
    (
        "knob_waves_per_eu_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 138: knob_state_load_hint_dk256dv256_plain
    (
        "knob_state_load_hint_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 139: knob_state_load_hint_dk256dv256_fused_cv_rn
    (
        "knob_state_load_hint_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
        ),
        _ARCH,
    ),
    # 140: knob_state_store_hint_dk256dv256_plain
    (
        "knob_state_store_hint_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 141: knob_state_store_hint_dk256dv256_fused_cv_rn
    (
        "knob_state_store_hint_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_store_hint="streaming",
        ),
        _ARCH,
    ),
    # 142: knob_dpp_reduce_dk256dv256_plain
    (
        "knob_dpp_reduce_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 143: knob_dpp_reduce_dk256dv256_fused_cv_rn
    (
        "knob_dpp_reduce_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 144: knob_xcd_remap_dk256dv256_plain
    (
        "knob_xcd_remap_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 145: knob_xcd_remap_dk256dv256_fused_cv_rn
    (
        "knob_xcd_remap_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            xcd_remap=True,
        ),
        _ARCH,
    ),
    # 146: knob_stream_rows_dk256dv256_plain
    (
        "knob_stream_rows_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 147: knob_stream_rows_dk256dv256_fused_cv_rn
    (
        "knob_stream_rows_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 148: knob_interleave_cols_dk256dv256_plain
    (
        "knob_interleave_cols_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 149: knob_interleave_cols_dk256dv256_fused_cv_rn
    (
        "knob_interleave_cols_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 150: knob_conv_once_dk256dv256_fused_cv_rn
    (
        "knob_conv_once_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 151: knob_norm_gate_once_dk256dv256_fused_cv_rn
    (
        "knob_norm_gate_once_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
        ),
        _ARCH,
    ),
    # 152: knob_out_lds_dk256dv256_fused_cv_rn
    (
        "knob_out_lds_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 153: knob_waves_per_eu_dk256dv256_plain
    (
        "knob_waves_per_eu_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 154: knob_out_lds_dv256_rn
    (
        "knob_out_lds_dv256_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 155: knob_out_lds_dv256_cv_rn_ngo
    (
        "knob_out_lds_dv256_cv_rn_ngo",
        GdnDecodeSpec(
            num_v_heads=16,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 156: knob_out_lds_dv512_rn
    (
        "knob_out_lds_dv512_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_v_dim=512,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=16,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 157: knob_out_lds_dv512_cv_rn_ngo
    (
        "knob_out_lds_dv512_cv_rn_ngo",
        GdnDecodeSpec(
            num_v_heads=16,
            head_v_dim=512,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=16,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 158: knob_out_lds_2rounds_rn
    (
        "knob_out_lds_2rounds_rn",
        GdnDecodeSpec(
            num_k_heads=4,
            num_v_heads=4,
            head_k_dim=8,
            head_v_dim=576,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=1,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 159: knob_out_lds_2rounds_cv_rn_ngo
    (
        "knob_out_lds_2rounds_cv_rn_ngo",
        GdnDecodeSpec(
            num_k_heads=4,
            num_v_heads=4,
            head_k_dim=8,
            head_v_dim=576,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 160: knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k4
    (
        "knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 161: knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 162: knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k8
    (
        "knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 163: knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k8
    (
        "knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 164: knob_row_loads_first_gdn_stbf16_cv_rn_w1k8
    (
        "knob_row_loads_first_gdn_stbf16_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 165: knob_row_loads_auto_gdn_stbf16_cv_rn_w1k8
    (
        "knob_row_loads_auto_gdn_stbf16_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 166: knob_row_loads_first_gdn_stbf16_cv_rn_w1k16
    (
        "knob_row_loads_first_gdn_stbf16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 167: knob_row_loads_auto_gdn_stbf16_cv_rn_w1k16
    (
        "knob_row_loads_auto_gdn_stbf16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 168: knob_row_loads_late_gdn_stf32_cv_rn_co_w1k4
    (
        "knob_row_loads_late_gdn_stf32_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 169: knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 170: knob_row_loads_late_gdn_stf32_cv_rn_co_w1k8
    (
        "knob_row_loads_late_gdn_stf32_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 171: knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k8
    (
        "knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 172: knob_row_loads_first_gdn_stf32_cv_rn_w1k8
    (
        "knob_row_loads_first_gdn_stf32_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 173: knob_row_loads_auto_gdn_stf32_cv_rn_w1k8
    (
        "knob_row_loads_auto_gdn_stf32_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 174: knob_row_loads_first_gdn_stf32_cv_rn_w1k16
    (
        "knob_row_loads_first_gdn_stf32_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 175: knob_row_loads_auto_gdn_stf32_cv_rn_w1k16
    (
        "knob_row_loads_auto_gdn_stf32_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 176: knob_row_loads_late_kda_stbf16_cv_rn_co_w1k4
    (
        "knob_row_loads_late_kda_stbf16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 177: knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 178: knob_row_loads_late_kda_stbf16_cv_rn_co_w1k8
    (
        "knob_row_loads_late_kda_stbf16_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 179: knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k8
    (
        "knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 180: knob_row_loads_first_kda_stbf16_cv_rn_w1k8
    (
        "knob_row_loads_first_kda_stbf16_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 181: knob_row_loads_auto_kda_stbf16_cv_rn_w1k8
    (
        "knob_row_loads_auto_kda_stbf16_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 182: knob_row_loads_first_kda_stbf16_cv_rn_w1k16
    (
        "knob_row_loads_first_kda_stbf16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 183: knob_row_loads_auto_kda_stbf16_cv_rn_w1k16
    (
        "knob_row_loads_auto_kda_stbf16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 184: knob_row_loads_late_kda_stf32_cv_rn_co_w1k4
    (
        "knob_row_loads_late_kda_stf32_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 185: knob_row_loads_auto_kda_stf32_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_kda_stf32_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 186: knob_row_loads_late_kda_stf32_cv_rn_co_w1k8
    (
        "knob_row_loads_late_kda_stf32_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 187: knob_row_loads_first_kda_stf32_cv_rn_w1k8
    (
        "knob_row_loads_first_kda_stf32_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 188: knob_row_loads_auto_kda_stf32_cv_rn_w1k8
    (
        "knob_row_loads_auto_kda_stf32_cv_rn_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 189: knob_row_loads_first_kda_stf32_cv_rn_w1k16
    (
        "knob_row_loads_first_kda_stf32_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 190: knob_row_loads_late_kda_stf32_cv_co_w1k8
    (
        "knob_row_loads_late_kda_stf32_cv_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 191: knob_row_loads_first_kda_stf32_cv_rn_co_wpe1_w1k8
    (
        "knob_row_loads_first_kda_stf32_cv_rn_co_wpe1_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            waves_per_eu=1,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 192: knob_row_loads_auto_gdn_dk256_cv_rn_sr_w1k32
    (
        "knob_row_loads_auto_gdn_dk256_cv_rn_sr_w1k32",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            num_warps=1,
            warp_threads_k=32,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 193: knob_row_loads_first_gdn_dk64_cv_rn_co_w1k8
    (
        "knob_row_loads_first_gdn_dk64_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 194: knob_row_loads_auto_gdn_dk64_cv_rn_co_w1k8
    (
        "knob_row_loads_auto_gdn_dk64_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 195: knob_row_loads_late_gdn_f16_cv_rn_co_w1k4
    (
        "knob_row_loads_late_gdn_f16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 196: knob_row_loads_auto_gdn_f16_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_gdn_f16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 197: knob_row_loads_first_gdn_f16_cv_rn_w1k16
    (
        "knob_row_loads_first_gdn_f16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 198: knob_row_loads_auto_gdn_f16_cv_rn_w1k16
    (
        "knob_row_loads_auto_gdn_f16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 199: knob_row_loads_auto_kda_dk256_cv_rn_sr_w1k32
    (
        "knob_row_loads_auto_kda_dk256_cv_rn_sr_w1k32",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=32,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            stream_rows=True,
        ),
        _ARCH,
    ),
    # 200: knob_row_loads_first_kda_dk64_cv_rn_co_w1k8
    (
        "knob_row_loads_first_kda_dk64_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 201: knob_row_loads_auto_kda_dk64_cv_rn_co_w1k8
    (
        "knob_row_loads_auto_kda_dk64_cv_rn_co_w1k8",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 202: knob_row_loads_late_kda_f16_cv_rn_co_w1k4
    (
        "knob_row_loads_late_kda_f16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            row_loads="late",
        ),
        _ARCH,
    ),
    # 203: knob_row_loads_auto_kda_f16_cv_rn_co_w1k4
    (
        "knob_row_loads_auto_kda_f16_cv_rn_co_w1k4",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            gate_kind="kda",
            num_warps=1,
            warp_threads_k=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 204: knob_row_loads_first_kda_f16_cv_rn_w1k16
    (
        "knob_row_loads_first_kda_f16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            row_loads="first",
        ),
        _ARCH,
    ),
    # 205: knob_row_loads_auto_kda_f16_cv_rn_w1k16
    (
        "knob_row_loads_auto_kda_f16_cv_rn_w1k16",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            state_dtype="f16",
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 206: registered_nw2_wtk16_bpv8
    ("registered_nw2_wtk16_bpv8", GdnDecodeSpec(), _ARCH),
    # 207: registered_nw2_wtk16_bpv16
    ("registered_nw2_wtk16_bpv16", GdnDecodeSpec(blocks_per_v_dim=16), _ARCH),
    # 208: registered_nw4_wtk16_bpv1
    (
        "registered_nw4_wtk16_bpv1",
        GdnDecodeSpec(num_warps=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 209: registered_nw8_wtk16_bpv1
    (
        "registered_nw8_wtk16_bpv1",
        GdnDecodeSpec(num_warps=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 210: registered_nw1_wtk1_bpv1
    (
        "registered_nw1_wtk1_bpv1",
        GdnDecodeSpec(num_warps=1, warp_threads_k=1, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 211: registered_nw1_wtk1_bpv2
    (
        "registered_nw1_wtk1_bpv2",
        GdnDecodeSpec(num_warps=1, warp_threads_k=1, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 212: registered_nw1_wtk2_bpv1
    (
        "registered_nw1_wtk2_bpv1",
        GdnDecodeSpec(num_warps=1, warp_threads_k=2, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 213: registered_nw1_wtk2_bpv2
    (
        "registered_nw1_wtk2_bpv2",
        GdnDecodeSpec(num_warps=1, warp_threads_k=2, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 214: registered_nw1_wtk2_bpv4
    (
        "registered_nw1_wtk2_bpv4",
        GdnDecodeSpec(num_warps=1, warp_threads_k=2, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 215: registered_nw1_wtk4_bpv1
    (
        "registered_nw1_wtk4_bpv1",
        GdnDecodeSpec(num_warps=1, warp_threads_k=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 216: registered_nw1_wtk4_bpv2
    (
        "registered_nw1_wtk4_bpv2",
        GdnDecodeSpec(num_warps=1, warp_threads_k=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 217: registered_nw1_wtk4_bpv4
    (
        "registered_nw1_wtk4_bpv4",
        GdnDecodeSpec(num_warps=1, warp_threads_k=4, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 218: registered_nw1_wtk4_bpv8
    ("registered_nw1_wtk4_bpv8", GdnDecodeSpec(num_warps=1, warp_threads_k=4), _ARCH),
    # 219: registered_nw1_wtk8_bpv1
    (
        "registered_nw1_wtk8_bpv1",
        GdnDecodeSpec(num_warps=1, warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 220: registered_nw1_wtk8_bpv2
    (
        "registered_nw1_wtk8_bpv2",
        GdnDecodeSpec(num_warps=1, warp_threads_k=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 221: registered_nw1_wtk8_bpv4
    (
        "registered_nw1_wtk8_bpv4",
        GdnDecodeSpec(num_warps=1, warp_threads_k=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 222: registered_nw1_wtk8_bpv8
    ("registered_nw1_wtk8_bpv8", GdnDecodeSpec(num_warps=1, warp_threads_k=8), _ARCH),
    # 223: registered_nw1_wtk8_bpv16
    (
        "registered_nw1_wtk8_bpv16",
        GdnDecodeSpec(num_warps=1, warp_threads_k=8, blocks_per_v_dim=16),
        _ARCH,
    ),
    # 224: registered_nw1_wtk16_bpv1
    (
        "registered_nw1_wtk16_bpv1",
        GdnDecodeSpec(num_warps=1, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 225: registered_nw1_wtk16_bpv2
    (
        "registered_nw1_wtk16_bpv2",
        GdnDecodeSpec(num_warps=1, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 226: registered_nw1_wtk16_bpv4
    (
        "registered_nw1_wtk16_bpv4",
        GdnDecodeSpec(num_warps=1, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 227: registered_nw1_wtk16_bpv8
    ("registered_nw1_wtk16_bpv8", GdnDecodeSpec(num_warps=1), _ARCH),
    # 228: registered_nw1_wtk16_bpv16
    (
        "registered_nw1_wtk16_bpv16",
        GdnDecodeSpec(num_warps=1, blocks_per_v_dim=16),
        _ARCH,
    ),
    # 229: registered_nw1_wtk16_bpv32
    (
        "registered_nw1_wtk16_bpv32",
        GdnDecodeSpec(num_warps=1, blocks_per_v_dim=32),
        _ARCH,
    ),
    # 230: registered_nw2_wtk1_bpv1
    (
        "registered_nw2_wtk1_bpv1",
        GdnDecodeSpec(warp_threads_k=1, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 231: registered_nw2_wtk2_bpv1
    (
        "registered_nw2_wtk2_bpv1",
        GdnDecodeSpec(warp_threads_k=2, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 232: registered_nw2_wtk2_bpv2
    (
        "registered_nw2_wtk2_bpv2",
        GdnDecodeSpec(warp_threads_k=2, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 233: registered_nw2_wtk4_bpv1
    (
        "registered_nw2_wtk4_bpv1",
        GdnDecodeSpec(warp_threads_k=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 234: registered_nw2_wtk4_bpv2
    (
        "registered_nw2_wtk4_bpv2",
        GdnDecodeSpec(warp_threads_k=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 235: registered_nw2_wtk4_bpv4
    (
        "registered_nw2_wtk4_bpv4",
        GdnDecodeSpec(warp_threads_k=4, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 236: registered_nw2_wtk8_bpv1
    (
        "registered_nw2_wtk8_bpv1",
        GdnDecodeSpec(warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 237: registered_nw2_wtk8_bpv2
    (
        "registered_nw2_wtk8_bpv2",
        GdnDecodeSpec(warp_threads_k=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 238: registered_nw2_wtk8_bpv4
    (
        "registered_nw2_wtk8_bpv4",
        GdnDecodeSpec(warp_threads_k=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 239: registered_nw2_wtk8_bpv8
    ("registered_nw2_wtk8_bpv8", GdnDecodeSpec(warp_threads_k=8), _ARCH),
    # 240: registered_nw2_wtk16_bpv1
    ("registered_nw2_wtk16_bpv1", GdnDecodeSpec(blocks_per_v_dim=1), _ARCH),
    # 241: registered_nw2_wtk16_bpv2
    ("registered_nw2_wtk16_bpv2", GdnDecodeSpec(blocks_per_v_dim=2), _ARCH),
    # 242: registered_nw2_wtk16_bpv4
    ("registered_nw2_wtk16_bpv4", GdnDecodeSpec(blocks_per_v_dim=4), _ARCH),
    # 243: registered_nw4_wtk2_bpv1
    (
        "registered_nw4_wtk2_bpv1",
        GdnDecodeSpec(num_warps=4, warp_threads_k=2, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 244: registered_nw4_wtk4_bpv1
    (
        "registered_nw4_wtk4_bpv1",
        GdnDecodeSpec(num_warps=4, warp_threads_k=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 245: registered_nw4_wtk4_bpv2
    (
        "registered_nw4_wtk4_bpv2",
        GdnDecodeSpec(num_warps=4, warp_threads_k=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 246: registered_nw4_wtk8_bpv1
    (
        "registered_nw4_wtk8_bpv1",
        GdnDecodeSpec(num_warps=4, warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 247: registered_nw4_wtk8_bpv2
    (
        "registered_nw4_wtk8_bpv2",
        GdnDecodeSpec(num_warps=4, warp_threads_k=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 248: registered_nw4_wtk8_bpv4
    (
        "registered_nw4_wtk8_bpv4",
        GdnDecodeSpec(num_warps=4, warp_threads_k=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 249: registered_nw4_wtk16_bpv2
    (
        "registered_nw4_wtk16_bpv2",
        GdnDecodeSpec(num_warps=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 250: registered_nw4_wtk16_bpv4
    (
        "registered_nw4_wtk16_bpv4",
        GdnDecodeSpec(num_warps=4, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 251: registered_nw4_wtk16_bpv8
    ("registered_nw4_wtk16_bpv8", GdnDecodeSpec(num_warps=4), _ARCH),
    # 252: registered_nw8_wtk4_bpv1
    (
        "registered_nw8_wtk4_bpv1",
        GdnDecodeSpec(num_warps=8, warp_threads_k=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 253: registered_nw8_wtk8_bpv1
    (
        "registered_nw8_wtk8_bpv1",
        GdnDecodeSpec(num_warps=8, warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 254: registered_nw8_wtk8_bpv2
    (
        "registered_nw8_wtk8_bpv2",
        GdnDecodeSpec(num_warps=8, warp_threads_k=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 255: registered_nw8_wtk16_bpv2
    (
        "registered_nw8_wtk16_bpv2",
        GdnDecodeSpec(num_warps=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 256: registered_nw8_wtk16_bpv4
    (
        "registered_nw8_wtk16_bpv4",
        GdnDecodeSpec(num_warps=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 257: registered_nw16_wtk8_bpv1
    (
        "registered_nw16_wtk8_bpv1",
        GdnDecodeSpec(num_warps=16, warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 258: registered_nw16_wtk16_bpv1
    (
        "registered_nw16_wtk16_bpv1",
        GdnDecodeSpec(num_warps=16, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 259: registered_nw16_wtk16_bpv2
    (
        "registered_nw16_wtk16_bpv2",
        GdnDecodeSpec(num_warps=16, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 260: registered_kda_nw1_wtk16_bpv8
    (
        "registered_kda_nw1_wtk16_bpv8",
        GdnDecodeSpec(gate_kind="kda", num_warps=1),
        _ARCH,
    ),
    # 261: registered_kda_nw1_wtk16_bpv16
    (
        "registered_kda_nw1_wtk16_bpv16",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, blocks_per_v_dim=16),
        _ARCH,
    ),
    # 262: registered_kda_nw4_wtk8_bpv1
    (
        "registered_kda_nw4_wtk8_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=8, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 263: registered_kda_nw1_wtk1_bpv1
    (
        "registered_kda_nw1_wtk1_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=1, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 264: registered_kda_nw1_wtk1_bpv2
    (
        "registered_kda_nw1_wtk1_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=1, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 265: registered_kda_nw1_wtk2_bpv1
    (
        "registered_kda_nw1_wtk2_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=2, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 266: registered_kda_nw1_wtk2_bpv2
    (
        "registered_kda_nw1_wtk2_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=2, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 267: registered_kda_nw1_wtk2_bpv4
    (
        "registered_kda_nw1_wtk2_bpv4",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=2, blocks_per_v_dim=4
        ),
        _ARCH,
    ),
    # 268: registered_kda_nw1_wtk4_bpv1
    (
        "registered_kda_nw1_wtk4_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=4, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 269: registered_kda_nw1_wtk4_bpv2
    (
        "registered_kda_nw1_wtk4_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=4, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 270: registered_kda_nw1_wtk4_bpv4
    (
        "registered_kda_nw1_wtk4_bpv4",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=4, blocks_per_v_dim=4
        ),
        _ARCH,
    ),
    # 271: registered_kda_nw1_wtk4_bpv8
    (
        "registered_kda_nw1_wtk4_bpv8",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, warp_threads_k=4),
        _ARCH,
    ),
    # 272: registered_kda_nw1_wtk8_bpv1
    (
        "registered_kda_nw1_wtk8_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=8, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 273: registered_kda_nw1_wtk8_bpv2
    (
        "registered_kda_nw1_wtk8_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=8, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 274: registered_kda_nw1_wtk8_bpv4
    (
        "registered_kda_nw1_wtk8_bpv4",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=8, blocks_per_v_dim=4
        ),
        _ARCH,
    ),
    # 275: registered_kda_nw1_wtk8_bpv8
    (
        "registered_kda_nw1_wtk8_bpv8",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, warp_threads_k=8),
        _ARCH,
    ),
    # 276: registered_kda_nw1_wtk8_bpv16
    (
        "registered_kda_nw1_wtk8_bpv16",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=1, warp_threads_k=8, blocks_per_v_dim=16
        ),
        _ARCH,
    ),
    # 277: registered_kda_nw1_wtk16_bpv1
    (
        "registered_kda_nw1_wtk16_bpv1",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 278: registered_kda_nw1_wtk16_bpv2
    (
        "registered_kda_nw1_wtk16_bpv2",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 279: registered_kda_nw1_wtk16_bpv4
    (
        "registered_kda_nw1_wtk16_bpv4",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 280: registered_kda_nw1_wtk16_bpv32
    (
        "registered_kda_nw1_wtk16_bpv32",
        GdnDecodeSpec(gate_kind="kda", num_warps=1, blocks_per_v_dim=32),
        _ARCH,
    ),
    # 281: registered_kda_nw2_wtk1_bpv1
    (
        "registered_kda_nw2_wtk1_bpv1",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=1, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 282: registered_kda_nw2_wtk2_bpv1
    (
        "registered_kda_nw2_wtk2_bpv1",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=2, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 283: registered_kda_nw2_wtk2_bpv2
    (
        "registered_kda_nw2_wtk2_bpv2",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=2, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 284: registered_kda_nw2_wtk4_bpv1
    (
        "registered_kda_nw2_wtk4_bpv1",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 285: registered_kda_nw2_wtk4_bpv2
    (
        "registered_kda_nw2_wtk4_bpv2",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 286: registered_kda_nw2_wtk4_bpv4
    (
        "registered_kda_nw2_wtk4_bpv4",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=4, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 287: registered_kda_nw2_wtk8_bpv1
    (
        "registered_kda_nw2_wtk8_bpv1",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 288: registered_kda_nw2_wtk8_bpv2
    (
        "registered_kda_nw2_wtk8_bpv2",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 289: registered_kda_nw2_wtk8_bpv4
    (
        "registered_kda_nw2_wtk8_bpv4",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 290: registered_kda_nw2_wtk8_bpv8
    (
        "registered_kda_nw2_wtk8_bpv8",
        GdnDecodeSpec(gate_kind="kda", warp_threads_k=8),
        _ARCH,
    ),
    # 291: registered_kda_nw2_wtk16_bpv1
    (
        "registered_kda_nw2_wtk16_bpv1",
        GdnDecodeSpec(gate_kind="kda", blocks_per_v_dim=1),
        _ARCH,
    ),
    # 292: registered_kda_nw2_wtk16_bpv2
    (
        "registered_kda_nw2_wtk16_bpv2",
        GdnDecodeSpec(gate_kind="kda", blocks_per_v_dim=2),
        _ARCH,
    ),
    # 293: registered_kda_nw2_wtk16_bpv4
    (
        "registered_kda_nw2_wtk16_bpv4",
        GdnDecodeSpec(gate_kind="kda", blocks_per_v_dim=4),
        _ARCH,
    ),
    # 294: registered_kda_nw2_wtk16_bpv8
    ("registered_kda_nw2_wtk16_bpv8", GdnDecodeSpec(gate_kind="kda"), _ARCH),
    # 295: registered_kda_nw2_wtk16_bpv16
    (
        "registered_kda_nw2_wtk16_bpv16",
        GdnDecodeSpec(gate_kind="kda", blocks_per_v_dim=16),
        _ARCH,
    ),
    # 296: registered_kda_nw4_wtk2_bpv1
    (
        "registered_kda_nw4_wtk2_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=2, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 297: registered_kda_nw4_wtk4_bpv1
    (
        "registered_kda_nw4_wtk4_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=4, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 298: registered_kda_nw4_wtk4_bpv2
    (
        "registered_kda_nw4_wtk4_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=4, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 299: registered_kda_nw4_wtk8_bpv2
    (
        "registered_kda_nw4_wtk8_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=8, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 300: registered_kda_nw4_wtk8_bpv4
    (
        "registered_kda_nw4_wtk8_bpv4",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=4, warp_threads_k=8, blocks_per_v_dim=4
        ),
        _ARCH,
    ),
    # 301: registered_kda_nw4_wtk16_bpv1
    (
        "registered_kda_nw4_wtk16_bpv1",
        GdnDecodeSpec(gate_kind="kda", num_warps=4, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 302: registered_kda_nw4_wtk16_bpv2
    (
        "registered_kda_nw4_wtk16_bpv2",
        GdnDecodeSpec(gate_kind="kda", num_warps=4, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 303: registered_kda_nw4_wtk16_bpv4
    (
        "registered_kda_nw4_wtk16_bpv4",
        GdnDecodeSpec(gate_kind="kda", num_warps=4, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 304: registered_kda_nw4_wtk16_bpv8
    (
        "registered_kda_nw4_wtk16_bpv8",
        GdnDecodeSpec(gate_kind="kda", num_warps=4),
        _ARCH,
    ),
    # 305: registered_kda_nw8_wtk4_bpv1
    (
        "registered_kda_nw8_wtk4_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=8, warp_threads_k=4, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 306: registered_kda_nw8_wtk8_bpv1
    (
        "registered_kda_nw8_wtk8_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=8, warp_threads_k=8, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 307: registered_kda_nw8_wtk8_bpv2
    (
        "registered_kda_nw8_wtk8_bpv2",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=8, warp_threads_k=8, blocks_per_v_dim=2
        ),
        _ARCH,
    ),
    # 308: registered_kda_nw8_wtk16_bpv1
    (
        "registered_kda_nw8_wtk16_bpv1",
        GdnDecodeSpec(gate_kind="kda", num_warps=8, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 309: registered_kda_nw8_wtk16_bpv2
    (
        "registered_kda_nw8_wtk16_bpv2",
        GdnDecodeSpec(gate_kind="kda", num_warps=8, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 310: registered_kda_nw8_wtk16_bpv4
    (
        "registered_kda_nw8_wtk16_bpv4",
        GdnDecodeSpec(gate_kind="kda", num_warps=8, blocks_per_v_dim=4),
        _ARCH,
    ),
    # 311: registered_kda_nw16_wtk8_bpv1
    (
        "registered_kda_nw16_wtk8_bpv1",
        GdnDecodeSpec(
            gate_kind="kda", num_warps=16, warp_threads_k=8, blocks_per_v_dim=1
        ),
        _ARCH,
    ),
    # 312: registered_kda_nw16_wtk16_bpv1
    (
        "registered_kda_nw16_wtk16_bpv1",
        GdnDecodeSpec(gate_kind="kda", num_warps=16, blocks_per_v_dim=1),
        _ARCH,
    ),
    # 313: registered_kda_nw16_wtk16_bpv2
    (
        "registered_kda_nw16_wtk16_bpv2",
        GdnDecodeSpec(gate_kind="kda", num_warps=16, blocks_per_v_dim=2),
        _ARCH,
    ),
    # 314: auto_gdn_plain_stbf16
    (
        "auto_gdn_plain_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 315: auto_gdn_plain_stf16
    (
        "auto_gdn_plain_stf16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 316: auto_gdn_plain_stf32
    (
        "auto_gdn_plain_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            blocks_per_v_dim=16,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 317: auto_gdn_cv_rn_stbf16
    (
        "auto_gdn_cv_rn_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 318: auto_gdn_cv_rn_stf16
    (
        "auto_gdn_cv_rn_stf16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            conv_once=True,
            norm_gate_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 319: auto_gdn_cv_rn_stf32
    (
        "auto_gdn_cv_rn_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            conv_once=True,
            out_lds=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 320: auto_gdn_cv_stbf16
    (
        "auto_gdn_cv_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 321: auto_gdn_cv_stf32
    (
        "auto_gdn_cv_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            conv_once=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 322: auto_gdn_rn_stbf16
    (
        "auto_gdn_rn_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 323: auto_gdn_rn_stf32
    (
        "auto_gdn_rn_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            out_lds=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 324: auto_gdn_rn_gqa_stbf16
    (
        "auto_gdn_rn_gqa_stbf16",
        GdnDecodeSpec(
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 325: auto_gdn_rn_gqa_stf32
    (
        "auto_gdn_rn_gqa_stf32",
        GdnDecodeSpec(
            state_dtype="f32",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            out_lds=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 326: auto_kda_plain_stbf16
    (
        "auto_kda_plain_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=1,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 327: auto_kda_plain_stf16
    (
        "auto_kda_plain_stf16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            gate_kind="kda",
            num_warps=1,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            waves_per_eu=4,
        ),
        _ARCH,
    ),
    # 328: auto_kda_plain_stf32
    (
        "auto_kda_plain_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=1,
            blocks_per_v_dim=16,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
        ),
        _ARCH,
    ),
    # 329: auto_kda_cv_rn_stbf16
    (
        "auto_kda_cv_rn_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            conv_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 330: auto_kda_cv_rn_stf16
    (
        "auto_kda_cv_rn_stf16",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f16",
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            conv_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 331: auto_kda_cv_rn_stf32
    (
        "auto_kda_cv_rn_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            conv_once=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 332: auto_kda_cv_stbf16
    (
        "auto_kda_cv_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 333: auto_kda_cv_stf32
    (
        "auto_kda_cv_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            conv_once=True,
        ),
        _ARCH,
    ),
    # 334: auto_kda_rn_stbf16
    (
        "auto_kda_rn_stbf16",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 335: auto_kda_rn_stf32
    (
        "auto_kda_rn_stf32",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 336: auto_kda_rn_gqa_stbf16
    (
        "auto_kda_rn_gqa_stbf16",
        GdnDecodeSpec(
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # 337: auto_kda_rn_gqa_stf32
    (
        "auto_kda_rn_gqa_stf32",
        GdnDecodeSpec(
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_out_norm=True,
            state_load_hint="streaming",
            state_store_hint="streaming",
            dpp_reduce=True,
            stream_rows=True,
            interleave_cols=True,
            out_lds=True,
        ),
        _ARCH,
    ),
    # ---- 338..350: the knob_state_saddr* golden cases ----
    # 338: knob_state_saddr
    (
        "knob_state_saddr",
        GdnDecodeSpec(state_saddr=True),
        _ARCH,
    ),
    # 339: knob_state_saddr_interleave_cols_stf32
    (
        "knob_state_saddr_interleave_cols_stf32",
        GdnDecodeSpec(state_dtype="f32", interleave_cols=True, state_saddr=True),
        _ARCH,
    ),
    # 340: knob_state_saddr_gdn_stbf16_fused_cv_rn
    (
        "knob_state_saddr_gdn_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 341: knob_state_saddr_gdn_stf32_plain
    (
        "knob_state_saddr_gdn_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", state_saddr=True),
        _ARCH,
    ),
    # 342: knob_state_saddr_gdn_stf32_fused_cv_rn
    (
        "knob_state_saddr_gdn_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 343: knob_state_saddr_kda_stbf16_plain
    (
        "knob_state_saddr_kda_stbf16_plain",
        GdnDecodeSpec(gate_kind="kda", state_saddr=True),
        _ARCH,
    ),
    # 344: knob_state_saddr_kda_stbf16_fused_cv_rn
    (
        "knob_state_saddr_kda_stbf16_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 345: knob_state_saddr_kda_stf32_plain
    (
        "knob_state_saddr_kda_stf32_plain",
        GdnDecodeSpec(state_dtype="f32", gate_kind="kda", state_saddr=True),
        _ARCH,
    ),
    # 346: knob_state_saddr_kda_stf32_fused_cv_rn
    (
        "knob_state_saddr_kda_stf32_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 347: knob_state_saddr_dk64dv64_plain
    (
        "knob_state_saddr_dk64dv64_plain",
        GdnDecodeSpec(
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=2,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 348: knob_state_saddr_dk64dv64_fused_cv_rn
    (
        "knob_state_saddr_dk64dv64_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=64,
            head_v_dim=64,
            state_dtype="f32",
            gate_kind="kda",
            warp_threads_k=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 349: knob_state_saddr_dk256dv256_plain
    (
        "knob_state_saddr_dk256dv256_plain",
        GdnDecodeSpec(
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            state_saddr=True,
        ),
        _ARCH,
    ),
    # 350: knob_state_saddr_dk256dv256_fused_cv_rn
    (
        "knob_state_saddr_dk256dv256_fused_cv_rn",
        GdnDecodeSpec(
            num_v_heads=16,
            head_k_dim=256,
            head_v_dim=256,
            state_dtype="f32",
            gate_kind="kda",
            num_warps=8,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            state_saddr=True,
        ),
        _ARCH,
    ),
    # ---- 351..357: additional valid modes ----
    # 351: extra_kda_lower_bound
    ("extra_kda_lower_bound", GdnDecodeSpec(gate_kind="kda", lower_bound=-3.5), _ARCH),
    # 352: extra_kda_simple_lower_bound
    (
        "extra_kda_simple_lower_bound",
        GdnDecodeSpec(gate_kind="kda", lower_bound=-2.25, simple=True),
        _ARCH,
    ),
    # 353: extra_f16_io_bf16_state_fused
    (
        "extra_f16_io_bf16_state_fused",
        GdnDecodeSpec(
            num_v_heads=16,
            dtype="f16",
            num_warps=4,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
        ),
        _ARCH,
    ),
    # 354: extra_dpp_reduce_wtk32_dk256
    (
        "extra_dpp_reduce_wtk32_dk256",
        GdnDecodeSpec(
            head_k_dim=256,
            num_warps=1,
            warp_threads_k=32,
            blocks_per_v_dim=2,
            dpp_reduce=True,
        ),
        _ARCH,
    ),
    # 355: extra_simple_kda_nofg_nol2
    (
        "extra_simple_kda_nofg_nol2",
        GdnDecodeSpec(
            use_qk_l2norm=False, gate_kind="kda", fuse_gate=False, simple=True
        ),
        _ARCH,
    ),
    # 356: extra_simple_inert_knobs_wpe8
    (
        "extra_simple_inert_knobs_wpe8",
        GdnDecodeSpec(
            simple=True,
            dpp_reduce=True,
            xcd_remap=True,
            stream_rows=True,
            interleave_cols=True,
            waves_per_eu=8,
        ),
        _ARCH,
    ),
    # 357: extra_custom_name
    ("extra_custom_name", GdnDecodeSpec(name="custom_gdn_decode"), _ARCH),
    # ---- 358..397: invalid specs (every reachable refusal path) ----
    # 358: invalid_unknown_arch
    ("invalid_unknown_arch", GdnDecodeSpec(), "gfx000"),
    # 359: invalid_wave_size_mismatch
    ("invalid_wave_size_mismatch", GdnDecodeSpec(wave_size=32), _ARCH),
    # 360: invalid_dtype
    ("invalid_dtype", GdnDecodeSpec(dtype="f32"), _ARCH),
    # 361: invalid_state_dtype
    ("invalid_state_dtype", GdnDecodeSpec(state_dtype="i8"), _ARCH),
    # 362: invalid_gate_kind
    ("invalid_gate_kind", GdnDecodeSpec(gate_kind="foo"), _ARCH),
    # 363: invalid_gdn_nofg
    ("invalid_gdn_nofg", GdnDecodeSpec(fuse_gate=False), _ARCH),
    # 364: invalid_state_load_hint
    ("invalid_state_load_hint", GdnDecodeSpec(state_load_hint="nontemporal"), _ARCH),
    # 365: invalid_state_store_hint
    ("invalid_state_store_hint", GdnDecodeSpec(state_store_hint="STREAMING"), _ARCH),
    # 366: invalid_row_loads
    ("invalid_row_loads", GdnDecodeSpec(row_loads="early"), _ARCH),
    # 367: invalid_waves_per_eu_neg
    ("invalid_waves_per_eu_neg", GdnDecodeSpec(waves_per_eu=-1), _ARCH),
    # 368: invalid_waves_per_eu_high
    ("invalid_waves_per_eu_high", GdnDecodeSpec(waves_per_eu=9), _ARCH),
    # 369: invalid_conv_once_requires_fuse_conv
    ("invalid_conv_once_requires_fuse_conv", GdnDecodeSpec(conv_once=True), _ARCH),
    # 370: invalid_norm_gate_once_requires_fuse_out_norm
    (
        "invalid_norm_gate_once_requires_fuse_out_norm",
        GdnDecodeSpec(norm_gate_once=True),
        _ARCH,
    ),
    # 371: invalid_out_lds_requires_fuse_out_norm
    ("invalid_out_lds_requires_fuse_out_norm", GdnDecodeSpec(out_lds=True), _ARCH),
    # 372: invalid_norm_gate_once_requires_conv_once
    (
        "invalid_norm_gate_once_requires_conv_once",
        GdnDecodeSpec(blocks_per_v_dim=1, fuse_out_norm=True, norm_gate_once=True),
        _ARCH,
    ),
    # 373: invalid_fuse_conv_simple
    (
        "invalid_fuse_conv_simple",
        GdnDecodeSpec(num_v_heads=16, blocks_per_v_dim=1, simple=True, fuse_conv=True),
        _ARCH,
    ),
    # 374: invalid_fuse_out_norm_simple
    (
        "invalid_fuse_out_norm_simple",
        GdnDecodeSpec(blocks_per_v_dim=1, simple=True, fuse_out_norm=True),
        _ARCH,
    ),
    # 375: invalid_fuse_conv_bpv
    (
        "invalid_fuse_conv_bpv",
        GdnDecodeSpec(num_v_heads=16, blocks_per_v_dim=2, fuse_conv=True),
        _ARCH,
    ),
    # 376: invalid_fuse_out_norm_bpv
    (
        "invalid_fuse_out_norm_bpv",
        GdnDecodeSpec(blocks_per_v_dim=2, fuse_out_norm=True),
        _ARCH,
    ),
    # 377: invalid_fuse_conv_heads
    (
        "invalid_fuse_conv_heads",
        GdnDecodeSpec(blocks_per_v_dim=1, fuse_conv=True),
        _ARCH,
    ),
    # 378: invalid_kda_lower_bound_zero
    (
        "invalid_kda_lower_bound_zero",
        GdnDecodeSpec(gate_kind="kda", lower_bound=0.0),
        _ARCH,
    ),
    # 379: invalid_kda_lower_bound_pos
    (
        "invalid_kda_lower_bound_pos",
        GdnDecodeSpec(gate_kind="kda", lower_bound=1.5),
        _ARCH,
    ),
    # 380: invalid_kda_lower_bound_nan
    (
        "invalid_kda_lower_bound_nan",
        GdnDecodeSpec(gate_kind="kda", lower_bound=float("nan")),
        _ARCH,
    ),
    # 381: invalid_kda_lower_bound_neginf
    (
        "invalid_kda_lower_bound_neginf",
        GdnDecodeSpec(gate_kind="kda", lower_bound=float("-inf")),
        _ARCH,
    ),
    # 382: invalid_num_k_heads_zero
    ("invalid_num_k_heads_zero", GdnDecodeSpec(num_k_heads=0), _ARCH),
    # 383: invalid_num_v_heads_zero
    ("invalid_num_v_heads_zero", GdnDecodeSpec(num_v_heads=0), _ARCH),
    # 384: invalid_head_k_dim_zero
    ("invalid_head_k_dim_zero", GdnDecodeSpec(head_k_dim=0), _ARCH),
    # 385: invalid_head_v_dim_neg
    ("invalid_head_v_dim_neg", GdnDecodeSpec(head_v_dim=-8), _ARCH),
    # 386: invalid_heads_not_divisible
    (
        "invalid_heads_not_divisible",
        GdnDecodeSpec(num_k_heads=6, num_v_heads=16),
        _ARCH,
    ),
    # 387: invalid_head_k_dim_mod
    ("invalid_head_k_dim_mod", GdnDecodeSpec(head_k_dim=12), _ARCH),
    # 388: invalid_head_v_dim_mod
    ("invalid_head_v_dim_mod", GdnDecodeSpec(head_v_dim=12), _ARCH),
    # 389: invalid_block_size_simple
    ("invalid_block_size_simple", GdnDecodeSpec(head_v_dim=2048, simple=True), _ARCH),
    # 390: invalid_block_size_warp_tiled
    ("invalid_block_size_warp_tiled", GdnDecodeSpec(num_warps=32), _ARCH),
    # 391: invalid_num_warps_zero
    ("invalid_num_warps_zero", GdnDecodeSpec(num_warps=0), _ARCH),
    # 392: invalid_warp_threads_k_zero
    ("invalid_warp_threads_k_zero", GdnDecodeSpec(warp_threads_k=0), _ARCH),
    # 393: invalid_blocks_per_v_dim_zero
    ("invalid_blocks_per_v_dim_zero", GdnDecodeSpec(blocks_per_v_dim=0), _ARCH),
    # 394: invalid_wave_size_mod_wtk
    ("invalid_wave_size_mod_wtk", GdnDecodeSpec(warp_threads_k=12), _ARCH),
    # 395: invalid_head_k_dim_mod_warp_tile_k
    ("invalid_head_k_dim_mod_warp_tile_k", GdnDecodeSpec(head_k_dim=64), _ARCH),
    # 396: invalid_head_v_dim_mod_bpv
    ("invalid_head_v_dim_mod_bpv", GdnDecodeSpec(blocks_per_v_dim=3), _ARCH),
    # 397: invalid_tile_v_mod_wgroup_v
    (
        "invalid_tile_v_mod_wgroup_v",
        GdnDecodeSpec(num_warps=4, warp_threads_k=8),
        _ARCH,
    ),
    # 398: extra_kda_lower_bound_m1
    (
        "extra_kda_lower_bound_m1",
        GdnDecodeSpec(gate_kind="kda", lower_bound=-1.0),
        _ARCH,
    ),
    # 399: extra_kda_lower_bound_m1_7th_digit
    (
        "extra_kda_lower_bound_m1_7th_digit",
        GdnDecodeSpec(gate_kind="kda", lower_bound=-1.0000001),
        _ARCH,
    ),
    # 400: extra_kda_lower_bound_exp_7th_digit
    (
        "extra_kda_lower_bound_exp_7th_digit",
        GdnDecodeSpec(gate_kind="kda", lower_bound=-1.0000001e-05),
        _ARCH,
    ),
    # 401: invalid_waves_per_eu_int32_max_plus_1
    (
        "invalid_waves_per_eu_int32_max_plus_1",
        GdnDecodeSpec(waves_per_eu=2**31),
        _ARCH,
    ),
    # 402: invalid_waves_per_eu_int32_min_minus_1
    (
        "invalid_waves_per_eu_int32_min_minus_1",
        GdnDecodeSpec(waves_per_eu=-(2**31) - 1),
        _ARCH,
    ),
)

_CONFIGS = tuple((spec, arch) for _, spec, arch in _CASES)
_CASE_IDS = tuple(cid for cid, _, _ in _CASES)
_VALID_INDICES = tuple(
    i for i, cid in enumerate(_CASE_IDS) if not cid.startswith(_INVALID_PREFIX)
)
_INVALID_INDICES = tuple(
    i for i, cid in enumerate(_CASE_IDS) if cid.startswith(_INVALID_PREFIX)
)
_VALID_CASE_IDS = tuple(_CASE_IDS[i] for i in _VALID_INDICES)

# Hooked by tr.record when running in-process without lowering.
run_emit = None


def _spec(idx: int):
    if not 0 <= idx < len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    return _CONFIGS[idx]


def _build(spec: GdnDecodeSpec, *, arch: str = _ARCH):
    return build_gdn_decode(spec, arch=arch)


def main() -> int:
    _run = run_emit
    if _run is None:
        from _emit_common import run_emit as _run

    return _run(
        _spec,
        _build,
        usage=(
            f"usage: gfx950_gdn_decode_emit.py "
            f"<config_index 0..{len(_CONFIGS) - 1}> [ll|ir|verify|hip-case]\n"
        ),
        arch=_ARCH,
    )


if __name__ == "__main__":
    raise SystemExit(main())
