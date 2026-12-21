#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/qwen3_sampler_emit.py -- Python reference emitter for the
# gfx1250 greedy-sampler instance parity harness. Selects one of the sampled
# Qwen3GreedySamplerSpec configs by argv[1] (the config index), builds the
# spec, builds the kernel via build_qwen3_greedy_sampler and prints
# lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with the C
# emitter qwen3_sampler_emit.c.
#
# The kernel is arch-neutral (reduction + scalar ops, no WMMA), so every arch
# the builder accepts produces the same IR shape; the configs pin gfx1250
# (the instance's home target) and exercise the other targets the builder
# admits. Run this one with ROCKE_LLVM_FLAVOR=llvm23 (also llvm24 works) --
# the gfx1250 lowering maps waitcnt to the s.wait.loadcnt/dscnt target ops.
#
# The configs cover every logits dtype spelling (f32/fp32/bf16/fp16/f16 --
# fp32 and f16 are dataclass-accepted aliases that collapse onto the same
# canonical dt), block sizes 1/32/64/128/256/512/1024/2048 (a power-of-two
# wall from the minimum to above the hardware thread cap) and the default
# spec. Bare-spec configs build at the driver's home arch gfx1250
# (run_emit's arch=), idx 12/13 pin gfx950/gfx942 explicitly to cover the
# arch-swap paths. Configs 14, 15, 17 and 18 are rejected at spec construction
# (the Python validator, __post_init__, raises; the C side must refuse the same
# spec-init conditions): an unsupported logits dtype, a non-power-of-two block
# size, a negative block size and a logits dtype carrying a control character.
# Configs 16 (block size 0: it passes the power-of-two mask, so both engines
# build it and lower an empty `[0 x i8]` LDS pool), 19 (a kernel name carrying a
# control character) and 20..23 (long and multi-byte names, a 2**30 block size)
# build.
import sys

from rocke.instances.gfx1250.qwen3_sampler import (
    Qwen3GreedySamplerSpec,
    build_qwen3_greedy_sampler,
)
from _emit_common import run_emit


def _spec(idx: int) -> Qwen3GreedySamplerSpec:
    if idx == 0:
        return Qwen3GreedySamplerSpec()
    if idx == 1:
        return Qwen3GreedySamplerSpec(logits_dtype="fp32")
    if idx == 2:
        return Qwen3GreedySamplerSpec(logits_dtype="f16")
    if idx == 3:
        return Qwen3GreedySamplerSpec(logits_dtype="bf16")
    if idx == 4:
        return Qwen3GreedySamplerSpec(block_size=32)
    if idx == 5:
        return Qwen3GreedySamplerSpec(block_size=64)
    if idx == 6:
        return Qwen3GreedySamplerSpec(block_size=128)
    if idx == 7:
        return Qwen3GreedySamplerSpec(block_size=512)
    if idx == 8:
        return Qwen3GreedySamplerSpec(block_size=1024)
    if idx == 9:
        return Qwen3GreedySamplerSpec(block_size=2048)
    if idx == 10:
        return Qwen3GreedySamplerSpec(block_size=1)
    if idx == 11:
        return Qwen3GreedySamplerSpec(
            logits_dtype="bf16", block_size=1024, name="rocke_qwen3_custom_sampler"
        )
    if idx == 12:
        return (
            Qwen3GreedySamplerSpec(),
            "gfx950",
        )
    if idx == 13:
        return Qwen3GreedySamplerSpec(block_size=64, logits_dtype="bf16"), "gfx942"
    if idx == 14:
        # logits_dtype outside the validator's accepted set.
        return Qwen3GreedySamplerSpec(logits_dtype="f64")
    if idx == 15:
        # 3 is not a power of two.
        return Qwen3GreedySamplerSpec(block_size=3)
    if idx == 16:
        # block_size 0 passes the power-of-two mask: Python builds it and lowers
        # an empty LDS pool; the twin must do the same.
        return Qwen3GreedySamplerSpec(block_size=0)
    if idx == 17:
        # Negative block size: 0 and -8 are both powers of two.
        return Qwen3GreedySamplerSpec(block_size=-8)
    if idx == 18:
        # Control character in the string field the validator must either
        # reject here (if C init runs the same check) or name the kernel with.
        return Qwen3GreedySamplerSpec(logits_dtype="fp16\n")
    if idx == 19:
        # Control character in the kernel name.
        return Qwen3GreedySamplerSpec(name="rocke_sampler\nx")
    if idx == 20:
        # A name past 1000 characters: kernel_name_join takes any length.
        return Qwen3GreedySamplerSpec(name="k" * 1001)
    if idx == 21:
        # Multi-byte UTF-8 (2-, 3- and 4-byte characters), ~5000 bytes.
        return Qwen3GreedySamplerSpec(name="\u00e9\u4e2d\U0001f600" * 600)
    if idx == 22:
        return Qwen3GreedySamplerSpec(name="k" * 100000)
    if idx == 23:
        # 2**30 elements of f32 per LDS buffer: 4 GiB each, so the pool and the
        # second buffer's offset are past 32 bits.
        return Qwen3GreedySamplerSpec(block_size=1 << 30)
    raise SystemExit(f"unknown config index {idx}")


# Configs the validator must reject, with a regex the refusal text must match
# on both engines (run_diff reads this table with ast). Python raises these
# from the spec constructor; the C emitter prints "builder error: <reason>".
_EXPECTED_REJECTIONS = {
    14: r"logits_dtype must be f32/bf16/fp16",
    15: r"block_size must be a power of two",
    17: r"block_size must be a power of two",
    18: r"logits_dtype must be f32/bf16/fp16",
}


def _build(spec, arch="gfx1250"):
    return build_qwen3_greedy_sampler(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        arch="gfx1250",
        usage="usage: qwen3_sampler_emit.py <config_index 0..23> [mode]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
