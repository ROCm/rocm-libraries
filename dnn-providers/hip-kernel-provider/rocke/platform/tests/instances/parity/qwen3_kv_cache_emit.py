#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/qwen3_kv_cache_emit.py -- Python reference emitter for the
# gfx1250 Qwen3-30B-A3B KV-cache instance parity harness. Selects one of the
# sampled configs by argv[1] (the config index), builds the spec, builds the
# kernel via build_qwen3_kv_dequant_smoke or build_qwen3_kv_append_rope and
# prints lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with
# the C emitter qwen3_kv_cache_emit.c.
#
# The configs cover both kv-storage spellings of each builder (fp8e4m3 and
# bf8e5m2 for the dequant smoke; bf16, fp8e4m3 and bf8e5m2 for the append),
# every input/output dtype the spec admits, RoPE on and off (the append's two
# code paths: the rotary select and the straight cast) and a non-default
# kernel name through both builders' kernel_name_join. Configs 0..17 are
# valid; 18..28 are refused (see below). Indices are stable and append-only:
# add new valid configs before 18 and new refusals after 28, never in between.
#
# Both builders are gfx1250-only, so the corpus runs at the home target: the
# bare-spec configs inherit run_emit's arch (gfx1250), and the three tuples
# pin a deliberate cross-arch refusal. Run this one with
# ROCKE_LLVM_FLAVOR=llvm23 (also llvm24 works) -- the gfx1250 lowering maps
# waitcnt to the s.wait.loadcnt/dscnt target ops:
#
#   ROCKE_LLVM_FLAVOR=llvm23 PYTHONPATH=platform/python:library \
#     python3 platform/tests/instances/parity/qwen3_kv_cache_emit.py <idx> ll
#
# Configs 18..20 pin a foreign arch: _require_gfx1250 rejects it with
# NotImplementedError inside the builder (gfx950 and gfx1151 are known
# targets the engine accepts but this instance does not; gfx1151 is wave32
# RDNA, not the gfx1250 CDNA wave32 contract). Configs 21..28 fail the Python
# validator: __post_init__ raises ValueError at spec construction, before any
# build -- a kv-storage/output/input dtype outside the accepted set (two of
# them spelled with a control character, the membership check rejects the
# whole string) and the fixed d64 block16 head_dim/block_size contract. A
# refused config prints nothing to stdout and exits 1 on both sides (the
# Python refusal is its exception line), so the gate records BOTH_REJECTED
# and the C twin must refuse the same spec-init conditions and (spec, arch)
# pairs.
import sys

from rocke.instances.gfx1250.qwen3_kv_cache import (
    Qwen3KvAppendRopeSpec,
    Qwen3KvDequantSpec,
    build_qwen3_kv_append_rope,
    build_qwen3_kv_dequant_smoke,
)
from _emit_common import run_emit


def _spec(idx: int):
    if idx == 0:
        return Qwen3KvDequantSpec(kv_storage_dtype="fp8e4m3")
    if idx == 1:
        return Qwen3KvDequantSpec(kv_storage_dtype="fp8e4m3", output_dtype="fp16")
    if idx == 2:
        return Qwen3KvDequantSpec(kv_storage_dtype="bf8e5m2")
    if idx == 3:
        return Qwen3KvDequantSpec(kv_storage_dtype="bf8e5m2", output_dtype="fp16")
    if idx == 4:
        return Qwen3KvAppendRopeSpec(input_dtype="fp16", kv_storage_dtype="bf16")
    if idx == 5:
        return Qwen3KvAppendRopeSpec(input_dtype="fp16", kv_storage_dtype="fp8e4m3")
    if idx == 6:
        return Qwen3KvAppendRopeSpec(input_dtype="fp16", kv_storage_dtype="bf8e5m2")
    if idx == 7:
        return Qwen3KvAppendRopeSpec(input_dtype="bf16", kv_storage_dtype="bf16")
    if idx == 8:
        return Qwen3KvAppendRopeSpec(input_dtype="bf16", kv_storage_dtype="fp8e4m3")
    if idx == 9:
        return Qwen3KvAppendRopeSpec(input_dtype="bf16", kv_storage_dtype="bf8e5m2")
    if idx == 10:
        return Qwen3KvAppendRopeSpec(input_dtype="fp16", use_rope=False)
    if idx == 11:
        return Qwen3KvAppendRopeSpec(input_dtype="bf16", use_rope=False)
    if idx == 12:
        return Qwen3KvAppendRopeSpec(
            input_dtype="fp16", kv_storage_dtype="fp8e4m3", use_rope=False
        )
    if idx == 13:
        return Qwen3KvAppendRopeSpec(
            input_dtype="bf16", kv_storage_dtype="bf8e5m2", use_rope=False
        )
    if idx == 14:
        return Qwen3KvAppendRopeSpec(
            input_dtype="fp16", kv_storage_dtype="fp8e4m3", use_rope=True
        )
    if idx == 15:
        return Qwen3KvAppendRopeSpec(
            input_dtype="bf16", kv_storage_dtype="bf8e5m2", use_rope=True
        )
    if idx == 16:
        # A non-default kernel name through the append builder's
        # kernel_name_join (everything else at the dataclass default).
        return Qwen3KvAppendRopeSpec(name="rocke_qwen3_kv_custom")
    if idx == 17:
        # The same non-default name through the dequant builder.
        return Qwen3KvDequantSpec(
            kv_storage_dtype="fp8e4m3", name="rocke_qwen3_kv_custom"
        )
    if idx == 18:
        # Refused: gfx950 is a known target, but this instance is gfx1250-only.
        return (
            Qwen3KvAppendRopeSpec(),
            "gfx950",
        )
    if idx == 19:
        # Refused: gfx1151 is wave32 RDNA; the instance requires the gfx1250
        # CDNA wave32 contract.
        return (
            Qwen3KvAppendRopeSpec(),
            "gfx1151",
        )
    if idx == 20:
        # Refused: the dequant builder refuses the same foreign arch as the
        # append builder.
        return (
            Qwen3KvDequantSpec(kv_storage_dtype="fp8e4m3"),
            "gfx1151",
        )
    if idx == 21:
        # Refused: control character in the kv-storage dtype the validator
        # checks ("must be 'fp8e4m3' or 'bf8e5m2'").
        return Qwen3KvDequantSpec(kv_storage_dtype="fp16\n")
    if idx == 22:
        # Refused: the dequant smoke takes an fp8/bf8 cache, not fp16.
        return Qwen3KvDequantSpec(kv_storage_dtype="fp16")
    if idx == 23:
        # Refused: the dequant output must be fp16 or bf16.
        return Qwen3KvDequantSpec(kv_storage_dtype="fp8e4m3", output_dtype="f32")
    if idx == 24:
        # Refused: head_dim is pinned to the Qwen3-30B-A3B value 64.
        return Qwen3KvDequantSpec(kv_storage_dtype="fp8e4m3", head_dim=32)
    if idx == 25:
        # Refused: control character in the input dtype the validator checks
        # ("must be 'fp16' or 'bf16'").
        return Qwen3KvAppendRopeSpec(input_dtype="fp16\n")
    if idx == 26:
        # Refused: the append input must be fp16 or bf16.
        return Qwen3KvAppendRopeSpec(input_dtype="fp32")
    if idx == 27:
        # Refused: the append scaffold is fixed at d64 block16.
        return Qwen3KvAppendRopeSpec(head_dim=128)
    if idx == 28:
        # Refused: block_size is pinned to 16.
        return Qwen3KvAppendRopeSpec(block_size=32)
    raise SystemExit(f"unknown config index {idx}")


def _build(spec, arch="gfx1250"):
    if isinstance(spec, Qwen3KvDequantSpec):
        return build_qwen3_kv_dequant_smoke(spec, arch=arch)
    return build_qwen3_kv_append_rope(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: qwen3_kv_cache_emit.py <config_index 0..28> [mode]\n",
        arch="gfx1250",
    )


if __name__ == "__main__":
    raise SystemExit(main())
