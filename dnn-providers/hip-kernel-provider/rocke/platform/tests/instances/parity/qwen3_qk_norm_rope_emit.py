#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/qwen3_qk_norm_rope_emit.py -- Python reference emitter for the
# gfx1250 Qwen3 fused QK-norm + RoPE instance parity harness. Selects one of
# the sampled Qwen3QkNormRopeSpec configs by argv[1] (the config index),
# builds the kernel via build_qwen3_qk_norm_rope and prints
# lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with the C++
# port. Modes (argv[2]): ll (default), ir, verify, hip-case.
#
# Config index layout (indices are stable and append-only: add new valid
# configs before 24 and new refusals after 36, never in between):
#   0..23   valid configs, 24 in all (build and lower at the stated arch)
#   24..36  refused configs, 13 in all
# The corpus has 37 configs (0..36); an index past the end exits with
# "unknown config index N".
#
# The valid configs cover every dtype spelling (bf16/fp16/f16), both RoPE
# layouts (half and interleaved), head counts 1/4/32 (Qwen3 K and Q), head
# dims 2/32/64/128 (the row is unrolled at compile time), eps values, block
# sizes 1..1024, a custom and a control-character kernel name, and combinations
# of them. The builder is arch-neutral (pure elementwise math): bare-spec
# configs build at the home arch gfx1250 (run_emit's arch=), configs 22/23 pin
# gfx950/gfx942 explicitly. Run with ROCKE_LLVM_FLAVOR=llvm23 (also llvm24
# works) -- the gfx1250 lowering maps waitcnt to the s.wait.loadcnt/dscnt ops.
#
# Refusals 24..36: 24..34 fail __post_init__ (ValueError at spec construction,
# before any build; the exception line is on stderr, nothing on stdout, exit
# 1); 35 and 36 build a valid spec at an arch ArchTarget.from_gfx does not
# know, where the builder raises NotImplementedError. The C++ twin must refuse
# the same spec-init conditions and (spec, arch) pairs. No block_size
# validation exists, so block_size <= 0 and a kernel name with a control
# character are valid configs, not refusals.
import sys

from rocke.instances.gfx1250.qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
)
from _emit_common import run_emit


def _spec(idx: int):
    if idx == 0:
        return Qwen3QkNormRopeSpec(num_heads=32)
    if idx == 1:
        return Qwen3QkNormRopeSpec(num_heads=4)
    if idx == 2:
        return Qwen3QkNormRopeSpec(num_heads=1)
    if idx == 3:
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="fp16")
    if idx == 4:
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="f16")
    if idx == 5:
        return Qwen3QkNormRopeSpec(num_heads=32, rope_layout="interleaved")
    if idx == 6:
        return Qwen3QkNormRopeSpec(num_heads=8, head_dim=2)
    if idx == 7:
        return Qwen3QkNormRopeSpec(num_heads=8, head_dim=32)
    if idx == 8:
        return Qwen3QkNormRopeSpec(num_heads=32, head_dim=128)
    if idx == 9:
        return Qwen3QkNormRopeSpec(num_heads=32, eps=1e-5)
    if idx == 10:
        return Qwen3QkNormRopeSpec(num_heads=32, eps=0.0)
    if idx == 11:
        return Qwen3QkNormRopeSpec(num_heads=32, block_size=1)
    if idx == 12:
        return Qwen3QkNormRopeSpec(num_heads=32, block_size=32)
    if idx == 13:
        return Qwen3QkNormRopeSpec(num_heads=32, block_size=128)
    if idx == 14:
        return Qwen3QkNormRopeSpec(num_heads=32, block_size=256)
    if idx == 15:
        return Qwen3QkNormRopeSpec(num_heads=32, block_size=1024)
    if idx == 16:
        return Qwen3QkNormRopeSpec(num_heads=32, name="rocke_qwen3_custom_qk")
    if idx == 17:
        # A control character in the name builds fine (no name validator):
        # the kernel name just carries it.
        return Qwen3QkNormRopeSpec(num_heads=32, name="rocke_qk\nx")
    if idx == 18:
        # Qwen3 K: 4 heads, head_dim 128, fp16, interleaved, custom eps/block.
        return Qwen3QkNormRopeSpec(
            num_heads=4,
            head_dim=128,
            dtype="fp16",
            eps=1e-5,
            rope_layout="interleaved",
            block_size=128,
        )
    if idx == 19:
        # Smallest row: one head, head_dim 2, f16 alias, interleaved, block 1.
        return Qwen3QkNormRopeSpec(
            num_heads=1,
            head_dim=2,
            dtype="f16",
            rope_layout="interleaved",
            block_size=1,
        )
    if idx == 20:
        # Qwen3 Q: 32 heads, head_dim 128, bf16, half layout, block 256.
        return Qwen3QkNormRopeSpec(num_heads=32, head_dim=128, block_size=256)
    if idx == 21:
        # Non-power-of-two head count and block size, mid-size even head_dim.
        return Qwen3QkNormRopeSpec(
            num_heads=3, head_dim=96, dtype="fp16", block_size=96
        )
    if idx == 22:
        return Qwen3QkNormRopeSpec(num_heads=32), "gfx950"
    if idx == 23:
        return (
            Qwen3QkNormRopeSpec(num_heads=4, dtype="fp16", rope_layout="interleaved"),
            "gfx942",
        )
    if idx == 24:
        # dtype outside the validator's accepted set.
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="f32")
    if idx == 25:
        # Control character in the dtype: the membership check rejects the
        # whole string.
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="fp16\n")
    if idx == 26:
        # head_dim zero is not positive.
        return Qwen3QkNormRopeSpec(num_heads=32, head_dim=0)
    if idx == 27:
        # Negative head_dim.
        return Qwen3QkNormRopeSpec(num_heads=32, head_dim=-64)
    if idx == 28:
        # Odd head_dim: RoPE pairs need an even width.
        return Qwen3QkNormRopeSpec(num_heads=32, head_dim=63)
    if idx == 29:
        # num_heads zero is not positive.
        return Qwen3QkNormRopeSpec(num_heads=0)
    if idx == 30:
        # Negative num_heads.
        return Qwen3QkNormRopeSpec(num_heads=-4)
    if idx == 31:
        # rope_layout outside {half, interleaved}.
        return Qwen3QkNormRopeSpec(num_heads=32, rope_layout="neox")
    if idx == 32:
        # Control character in the rope_layout.
        return Qwen3QkNormRopeSpec(num_heads=32, rope_layout="half\n")
    if idx == 33:
        # Empty dtype.
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="")
    if idx == 34:
        # Capitalised dtype is not an accepted spelling.
        return Qwen3QkNormRopeSpec(num_heads=32, dtype="BF16")
    if idx == 35:
        # Valid spec at an arch ArchTarget.from_gfx does not know: the
        # builder raises NotImplementedError.
        return Qwen3QkNormRopeSpec(num_heads=32), "gfx000"
    if idx == 36:
        # Another unknown arch name (empty string).
        return Qwen3QkNormRopeSpec(num_heads=4, dtype="fp16"), ""
    raise SystemExit(f"unknown config index {idx}")


def _build(spec, arch="gfx1250"):
    return build_qwen3_qk_norm_rope(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        arch="gfx1250",
        usage="usage: qwen3_qk_norm_rope_emit.py <config_index 0..36> [mode]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
