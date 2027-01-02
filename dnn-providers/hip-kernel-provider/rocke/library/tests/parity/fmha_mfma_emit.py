#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/fmha_mfma_emit.py -- Python reference emitter for the tiled
# FMHA-forward (fmha_mfma) instance parity harness. Selects one of the sampled
# configs by argv[1] (the config index), builds the FmhaMfmaSpec, builds the
# kernel via build_fmha_fwd_mfma(arch='gfx950') and prints
# lower_kernel_to_llvm(arch='gfx950') to stdout so it can be byte-compared with
# the C emitter fmha_mfma_emit.c. Configs 5-7 take a sliding window at the edge
# of I32_FAR (2**30): 5 builds, 6 and 7 are refused with a pinned reason.
from kernels.common.fmha_mfma import FmhaMfmaSpec, build_fmha_fwd_mfma
from kernels.common._fmha_common import FmhaCommonSpec, FmhaShape
from _emit_common import run_emit

# The sliding window of configs 5-7: the largest below I32_FAR (2**30), which
# the common validator takes, then I32_FAR and INT32_MAX, which it refuses in
# both engines (_EXPECTED_REJECTIONS).
_WINDOWS_AROUND_I32_FAR = {5: (1 << 30) - 1, 6: 1 << 30, 7: 2**31 - 1}

# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr.
_EXPECTED_REJECTIONS = {
    6: (
        r"sliding_window must be < 1073741824 \(2\*\*30\): a larger bound is past "
        r"every key and would overflow the i32 band arithmetic; use 0 for no "
        r"window, got 1073741824"
    ),
    7: (
        r"sliding_window must be < 1073741824 \(2\*\*30\): a larger bound is past "
        r"every key and would overflow the i32 band arithmetic; use 0 for no "
        r"window, got 2147483647"
    ),
}


def _spec(idx: int) -> FmhaMfmaSpec:
    if idx == 0:
        shape = FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8)
        common = FmhaCommonSpec(
            shape=shape, dtype="f16", mask_mode="none", sliding_window=0, scale_log2=0.0
        )
        return FmhaMfmaSpec(common=common, seqlen_q=256, seqlen_k=256)
    if idx == 1:
        shape = FmhaShape(head_size=128, num_query_heads=16, num_kv_heads=16)
        common = FmhaCommonSpec(
            shape=shape, dtype="f16", mask_mode="none", sliding_window=0, scale_log2=0.0
        )
        return FmhaMfmaSpec(common=common, seqlen_q=512, seqlen_k=512)
    if idx == 2:
        shape = FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8)
        common = FmhaCommonSpec(
            shape=shape,
            dtype="f16",
            mask_mode="causal",
            sliding_window=0,
            scale_log2=0.0,
        )
        return FmhaMfmaSpec(common=common, seqlen_q=256, seqlen_k=1024)
    if idx == 3:
        shape = FmhaShape(head_size=256, num_query_heads=32, num_kv_heads=32)
        common = FmhaCommonSpec(
            shape=shape,
            dtype="f16",
            mask_mode="sliding_window",
            sliding_window=512,
            scale_log2=0.0,
        )
        return FmhaMfmaSpec(common=common, seqlen_q=512, seqlen_k=2048)
    if idx == 4:
        shape = FmhaShape(head_size=192, num_query_heads=12, num_kv_heads=12)
        common = FmhaCommonSpec(
            shape=shape, dtype="f16", mask_mode="none", sliding_window=0, scale_log2=0.0
        )
        return FmhaMfmaSpec(common=common, seqlen_q=128, seqlen_k=512)
    if idx in _WINDOWS_AROUND_I32_FAR:
        shape = FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8)
        common = FmhaCommonSpec(
            shape=shape,
            dtype="f16",
            mask_mode="sliding_window",
            sliding_window=_WINDOWS_AROUND_I32_FAR[idx],
            scale_log2=0.0,
        )
        return FmhaMfmaSpec(common=common, seqlen_q=256, seqlen_k=1024)
    raise SystemExit(f"unknown config index {idx}")


def main() -> int:
    return run_emit(
        _spec,
        build_fmha_fwd_mfma,
        usage="usage: fmha_mfma_emit.py <config_index 0..7>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
