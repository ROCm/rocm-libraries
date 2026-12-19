#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/qwen3_token_embedding_emit.py -- Python reference emitter for
# the gfx1250 token-embedding gather instance parity harness. Selects one of
# the sampled Qwen3TokenEmbeddingSpec configs by argv[1] (the config index),
# builds the spec, builds the kernel via build_qwen3_token_embedding and
# prints lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with
# the C emitter qwen3_token_embedding_emit.c.
#
# Run this one with ROCKE_LLVM_FLAVOR=llvm23 (also llvm24 works): the flavor
# selects the lowering profile, not the target -- the kernel itself is an
# arch-neutral vector copy, but the gfx1250 lowering still differs per flavor
# (target-triple datalayout and the s_wait_inline_alu waitcnt shape).
#
# Bare-spec configs build at the driver's home arch gfx1250 (run_emit's
# arch=), idx 21/22 pin gfx1151/gfx950 explicitly: the kernel is arch-neutral
# and gfx1151 shares gfx1250's wave32 profile, so its output is identical,
# while gfx950 is wave64 and lowers differently -- both engines must agree on
# each. The specs cover every vec width (2/4/8), every dtype spelling
# (fp16/f16 collapse onto the same canonical dt; bf16 is the default), a
# hidden that is not the default multiple, every meaningful block size
# (64/128/256/512/1024 -- the field is a max-workgroup-size hint, not
# validated) and a non-default kernel name. Few stress combinations beyond
# that: the kernel is one flat gather loop.
#
# Configs 16..20 add the smallest hidden, a non-power-of-two row count and
# more vec/block combinations. They also keep the index range contiguous:
# run_diff stops at the first index the emitter does not know.
#
# Configs 23..29 are rejected: an unknown arch, an unsupported dtype, a vec
# outside {1, 2, 4, 8} that survives __post_init__ but fails the builder's
# global_load_vN width check, a hidden that is not a positive multiple of
# vec, a hidden that is a multiple of the rejected vec (the message must not
# change), a vec the spec validator refuses and a dtype carrying a control
# character. Python refuses each one (NotImplementedError/ValueError from the
# builder and __post_init__); the C twin must refuse the same condition.
#
# Config 30 (a kernel name carrying a control character) is NOT a refusal: it
# is valid in Python -- the validator admits it, kernel_name_join joins the
# newline into the name and the emitted symbol truncates at the newline -- so
# the twin must build the same kernel, not refuse it.
from rocke.instances.gfx1250.qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    build_qwen3_token_embedding,
)
from _emit_common import run_emit


def _spec(idx: int) -> "Qwen3TokenEmbeddingSpec | tuple":
    if idx == 0:
        # Every field at the dataclass default.
        return Qwen3TokenEmbeddingSpec()
    if idx == 1:
        return Qwen3TokenEmbeddingSpec(dtype="fp16")
    if idx == 2:
        # The "f16" alias canonicalises to the same dtype as "fp16".
        return Qwen3TokenEmbeddingSpec(dtype="f16")
    if idx == 3:
        return Qwen3TokenEmbeddingSpec(dtype="bf16")
    if idx == 4:
        return Qwen3TokenEmbeddingSpec(vec=2)
    if idx == 5:
        return Qwen3TokenEmbeddingSpec(vec=4)
    if idx == 6:
        return Qwen3TokenEmbeddingSpec(vec=8)
    if idx == 7:
        # Not the default hidden: exercises the baked-in row stride.
        return Qwen3TokenEmbeddingSpec(hidden=4096)
    if idx == 8:
        return Qwen3TokenEmbeddingSpec(hidden=1024)
    if idx == 9:
        return Qwen3TokenEmbeddingSpec(block_size=64)
    if idx == 10:
        return Qwen3TokenEmbeddingSpec(block_size=128)
    if idx == 11:
        return Qwen3TokenEmbeddingSpec(block_size=512)
    if idx == 12:
        # The largest block the hardware admits.
        return Qwen3TokenEmbeddingSpec(block_size=1024)
    if idx == 13:
        return Qwen3TokenEmbeddingSpec(name="rocke_qwen3_embed_custom")
    if idx == 14:
        # Every field set: the stress combination.
        return Qwen3TokenEmbeddingSpec(
            hidden=4096, dtype="fp16", vec=8, block_size=1024, name="custom_embed"
        )
    if idx == 15:
        return Qwen3TokenEmbeddingSpec(hidden=2048, dtype="bf16", vec=4, block_size=256)
    # Configs 16..20 close the gap before the cross-arch block: run_diff stops
    # at the first index the emitter does not know, so 21.. would never run.
    if idx == 16:
        # The smallest legal hidden: one vec-wide row per token.
        return Qwen3TokenEmbeddingSpec(hidden=8, vec=8)
    if idx == 17:
        # A row count that is not a power of two (257 vec-chunks per row).
        return Qwen3TokenEmbeddingSpec(hidden=2056)
    if idx == 18:
        return Qwen3TokenEmbeddingSpec(hidden=1024, dtype="bf16", vec=2, block_size=64)
    if idx == 19:
        return Qwen3TokenEmbeddingSpec(hidden=4096, dtype="f16", vec=4, block_size=128)
    if idx == 20:
        # The scalar-width-adjacent vec with a hidden that is not a power of two.
        return Qwen3TokenEmbeddingSpec(hidden=6, vec=2, block_size=32)
    # ---- Cross-arch: the builder takes the arch as a keyword argument ----
    if idx == 21:
        # gfx1151 shares the wave32 profile with gfx1250: identical IR.
        return (Qwen3TokenEmbeddingSpec(), "gfx1151")
    if idx == 22:
        # gfx950 is wave64: a different datalayout, still valid.
        return (Qwen3TokenEmbeddingSpec(), "gfx950")
    # ---- Refusals: the Python side rejects each one ----
    if idx == 23:
        # Unknown arch string.
        return (Qwen3TokenEmbeddingSpec(), "gfx000")
    if idx == 24:
        # Unsupported dtype: the builder's _dtype_ir has no entry for it.
        return Qwen3TokenEmbeddingSpec(dtype="fp8")
    if idx == 25:
        # vec=1 passes __post_init__ (the validator admits it) but the
        # builder's global_load_vN refuses a 1-element vector.
        return Qwen3TokenEmbeddingSpec(vec=1)
    if idx == 26:
        # hidden 100 is not a multiple of vec 8.
        return Qwen3TokenEmbeddingSpec(hidden=100)
    if idx == 27:
        # Same message with a hidden that IS a multiple of the rejected
        # vec=3: the reason must not name the multiple.
        return Qwen3TokenEmbeddingSpec(hidden=102, vec=3)
    if idx == 28:
        # vec=3 is outside the validator's {1, 2, 4, 8}.
        return Qwen3TokenEmbeddingSpec(vec=3)
    if idx == 29:
        # A dtype carrying a control character: __post_init__ rejects the
        # value before anything else looks at it.
        return Qwen3TokenEmbeddingSpec(dtype="fp16\n")
    if idx == 30:
        # Valid in Python: builds with a truncated symbol. A name carrying a
        # control character passes __post_init__ and kernel_name_join, and
        # the emitted symbol truncates at the newline; the twin must build
        # the same kernel.
        return Qwen3TokenEmbeddingSpec(name="rocke_qwen3_embed\nx")
    if idx == 31:
        # Valid in Python at any length: a name past 1024 characters.
        return Qwen3TokenEmbeddingSpec(name="n" * 5000)
    if idx == 32:
        # Multi-byte UTF-8 (2, 3 and 4 bytes per character), 3600 bytes.
        return Qwen3TokenEmbeddingSpec(name="\u00e9\u2603\U0001f600" * 400)
    raise SystemExit(f"unknown config index {idx}")


# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr (BOTH_REJECTED alone accepts any
# reason, a typo included). The native emitter reports each as
# "builder error: <message>" with no stdout, the Python emitter as its
# exception line, so the gate also compares the two messages themselves.
_EXPECTED_REJECTIONS = {
    23: r"unknown gfx target 'gfx000'; known: ",
    24: r"dtype must be fp16/bf16",
    25: r"unsupported vector width for global_load_vN: 1",
    26: r"hidden must be a positive multiple of vec",
    27: r"vec must be 1/2/4/8",
    28: r"vec must be 1/2/4/8",
    29: r"dtype must be fp16/bf16",
}


def _build(spec, arch="gfx1250"):
    return build_qwen3_token_embedding(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        arch="gfx1250",
        usage="usage: qwen3_token_embedding_emit.py <config_index 0..32> [mode]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
