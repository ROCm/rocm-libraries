# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build the complete concrete gfx1250 split SDPA BWD cohort offline.

The donor table supplies the functional rows and compiler pins, not objects.
Generate all three slots into a fresh FlyDSL content root; publish it only after
checking the objects and running the normal descriptor/packer authoring gates.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from . import _gfx1250_env as env
from . import _sdpa_bwd_cdna_build as abi
from . import _sdpa_bwd_rdna_build as donor
from ._codeobject import GeneratorError, arg_records, describe
from ._extract_hsaco import hsaco_from_dump
from ._gfx1250_codeobject import verify_launch, verify_target
from ._gfx1250_parallel import compile_all
from ._instances import (
    DTYPES,
    GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
    GFX1250_BWD_BF16_D64_TDM_POLICY,
    GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
    GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY,
    GFX1250_BWD_D128_DQ_TDM_POLICY,
    GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
    GFX1250_BWD_D128_HEAD_PACKED_POLICY,
    GFX1250_BWD_D128_NARROW_DKDV_POLICY,
    GFX1250_BWD_D128_Q64_DKDV_POLICY,
    GFX1250_BWD_D128_TDM_RING_POLICY,
    GFX1250_BWD_D192_MIXED_DQ_POLICY,
    GFX1250_BWD_D256_DKDV_Q16_POLICY,
    GFX1250_BWD_D256_DQ_WIDE_POLICY,
    GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
    GFX1250_BWD_D32_PAIRED_TDM_POLICY,
    GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
    GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
    GFX1250_BWD_D64_DQ_TDM_POLICY,
    GFX1250_BWD_D64_MQA_MERGES,
    GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY,
    GFX1250_BWD_D64_MQA_SPLITS,
    GFX1250_BWD_D256_MQA_SCHEDULES,
    GFX1250_BWD_DIRECT_SCHEDULES,
    GFX1250_BWD_BF16_D256_MQA_DKDV_POLICY,
    GFX1250_BWD_BF16_D256_MQA_DQ_POLICY,
    GFX1250_BWD_FP16_D256_MQA_MERGES,
    GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY,
    GFX1250_BWD_FP16_D128_RING_DONORS,
    GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
    GFX1250_BWD_FP16_D64_RELAY_POLICY,
    GFX1250_BWD_FP32_HEAD_MERGES,
    GFX1250_BWD_FP32_RUNTIME_WMMA,
    GFX1250_BWD_FP32_WMMA,
    GFX1250_BWD_FP16_TRANSPOSE_POLICY,
    GFX1250_BWD_LENGTH_MASK_SCHEDULES,
    SDPA_BWD_GFX11_TARGET,
    Instance,
    instances_for,
)
from ._manifest import (
    FLYDSL_DIR,
    MANIFEST_NAME,
    MANIFEST_VERSION,
    _dumps,
    generator_modules,
    inputs_digest,
    sha256,
)
from ._sdpa_bwd_spec import U2_SYMBOLS
from .gen_sdpa_bwd_tailzero import PARAMS as TAILZERO_PARAMS
from .gen_sdpa_bwd_tailzero import PARAMS_HV as TAILZERO_HV_PARAMS
from .gen_sdpa_bwd_tailzero import SYMBOL_HV as TAILZERO_HV_SYMBOLS
from . import gen_sdpa_bwd_decode

OPS = tuple(f"sdpa_bwd_{kind}" for kind in abi.SPLIT_KERNELS)
LDS_LIMIT = 320 * 1024
LENGTH_MASK_POLICIES = frozenset(
    row[0] for row in GFX1250_BWD_LENGTH_MASK_SCHEDULES
).union(GFX1250_BWD_D64_MQA_SPLITS, (GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY,))
DEVICE_CODEGEN_REVISION = "d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
_DEVICE_LIBS = (
    "opencl",
    "ocml",
    "ockl",
    "oclc_unsafe_math_off",
    "oclc_finite_only_off",
    "oclc_wavefrontsize64_off",
    "oclc_isa_version_1250",
    "oclc_abi_version_500",
)
_SYMBOLS = {
    "prep": "fmha_bwd_prep_gfx11_kernel_0",
    "dkdv": "fmha_bwd_dkdv_gfx1250_kernel_0",
    "dq": "fmha_bwd_dq_gfx1250_kernel_0",
    "dbias_reduce": "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "tailzero": "fmha_bwd_tailzero_gfx11_kernel_0",
    "tailzero_hv": TAILZERO_HV_SYMBOLS[SDPA_BWD_GFX11_TARGET],
    "c2_producer": "fmha_bwd_dkdv_c2_gfx1250_kernel_0",
    "c2_merge": "fmha_bwd_c2_merge_gfx1250",
    "c3_merge": "fmha_bwd_c2_merge_gfx1250",
    "c4_merge": "fmha_bwd_c2_merge_gfx1250",
    **dict.fromkeys(GFX1250_BWD_D64_MQA_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"),
    **dict.fromkeys(
        GFX1250_BWD_FP16_D256_MQA_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"
    ),
    **dict.fromkeys(GFX1250_BWD_FP32_HEAD_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"),
}
SPLIT_PRODUCER_POLICIES = (
    2,
    6,
    7,
    9,
    *GFX1250_BWD_D64_MQA_SPLITS,
    *GFX1250_BWD_FP16_D256_MQA_MERGES,
)
SPLIT_MERGE_KINDS = (
    "c2_merge",
    "c3_merge",
    "c4_merge",
    *dict.fromkeys(GFX1250_BWD_D64_MQA_MERGES.values()),
    *GFX1250_BWD_FP16_D256_MQA_MERGES.values(),
    *GFX1250_BWD_FP32_HEAD_MERGES.values(),
)
TUNED_FP32_WMMA = GFX1250_BWD_FP32_WMMA | GFX1250_BWD_FP32_RUNTIME_WMMA
FP32_WMMA_POLICIES = {1000, 1001, 1002, 1010, 1011, 1012, *TUNED_FP32_WMMA}
D256_MQA_POLICIES = {
    policy for rows in GFX1250_BWD_D256_MQA_SCHEDULES.values() for policy, _, _ in rows
}
_FP32_SYMBOLS = {
    "prep": "fmha_bwd_prep_f32_gfx11_kernel_0",
    "dkdv": "fmha_bwd_dkdv_f32_gfx1250_kernel_0",
    "dq": "fmha_bwd_dq_f32_gfx1250_kernel_0",
    "dbias_reduce": "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
}


def _functional_key(instance: Instance, donor_tile: int | None = None) -> tuple:
    k = instance.knobs
    return (
        instance.dtype,
        donor_tile or k["head_dim"],
        k["causal"],
        k["has_bias"],
        k["has_dropout"],
        k["padded"],
        k.get("store_db", -1),
        k.get("bias_f32", -1),
        k.get("u2", "auto"),
    )


def _rows(op: str) -> list[tuple[Instance, donor.Spec]]:
    kind = op.removeprefix("sdpa_bwd_")
    pins = {
        _functional_key(instance): spec
        for instance, spec in zip(
            instances_for(op, SDPA_BWD_GFX11_TARGET),
            donor.specs_for(kind, SDPA_BWD_GFX11_TARGET),
            strict=True,
        )
        if spec.hdv in (None, 0, -1)
    }
    rows = []
    for instance in instances_for(op, env.TARGET):
        policy = instance.knobs.get("gfx1250_long_causal_bshd", 0)
        policy = GFX1250_BWD_FP16_D128_RING_DONORS.get(policy, policy)
        fp32_wmma = policy in FP32_WMMA_POLICIES
        guarded = fp32_wmma or policy in (
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            9,
            13,
            15,
            16,
            17,
            18,
            19,
            GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
            GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY,
            GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
            GFX1250_BWD_FP16_TRANSPOSE_POLICY,
            GFX1250_BWD_D64_DQ_TDM_POLICY,
            GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
            GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
            GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY,
            GFX1250_BWD_D128_DQ_TDM_POLICY,
            GFX1250_BWD_D128_TDM_RING_POLICY,
            GFX1250_BWD_D128_NARROW_DKDV_POLICY,
            GFX1250_BWD_D128_HEAD_PACKED_POLICY,
            GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
            GFX1250_BWD_D128_Q64_DKDV_POLICY,
            GFX1250_BWD_D256_DKDV_Q16_POLICY,
            GFX1250_BWD_FP16_D64_RELAY_POLICY,
            GFX1250_BWD_BF16_D64_TDM_POLICY,
            GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
            GFX1250_BWD_D32_PAIRED_TDM_POLICY,
            GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
            GFX1250_BWD_D256_DQ_WIDE_POLICY,
        )
        lookup = (
            replace(instance, knobs=instance.knobs | {"padded": 1})
            if guarded or policy in LENGTH_MASK_POLICIES or policy in D256_MQA_POLICIES
            else instance
        )
        spec = pins[_functional_key(lookup, min(instance.knobs["head_dim"], 256))]
        if guarded:
            if (
                policy not in GFX1250_BWD_FP32_HEAD_MERGES
                and policy not in GFX1250_BWD_FP32_RUNTIME_WMMA
            ):
                spec = replace(spec, padded=0, floor="tail")
            if fp32_wmma:
                tiling = (
                    dict(
                        block_q=instance.knobs["block_q"],
                        block_kv=instance.knobs["block_kv"],
                    )
                    if kind == "dkdv"
                    else dict(
                        block_m=instance.knobs["block_m"],
                        block_n=instance.knobs["block_n"],
                    )
                )
                spec = replace(spec, **tiling)
            elif policy in (
                GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
                GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
                GFX1250_BWD_BF16_D64_TDM_POLICY,
                GFX1250_BWD_D32_PAIRED_TDM_POLICY,
            ):
                spec = replace(
                    spec,
                    block_q=instance.knobs["block_q"],
                    num_waves=instance.knobs["num_waves"],
                    transposed_source="derived",
                    split_head_dim=None,
                    contraction_shards=None,
                    rne=1 if instance.dtype == "bf16" else None,
                )
            elif policy == GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY:
                spec = replace(
                    spec,
                    block_q=32,
                    num_waves=4,
                    split_head_dim=1,
                    contraction_shards=2,
                    transposed_source="derived",
                )
            elif policy == GFX1250_BWD_FP16_D64_RELAY_POLICY and kind == "dkdv":
                spec = replace(
                    spec,
                    block_q=32,
                    num_waves=8,
                    contraction_shards=1,
                    split_head_dim=1,
                )
            elif policy == GFX1250_BWD_D128_NARROW_DKDV_POLICY:
                spec = replace(spec, block_q=32, num_waves=4)
            elif policy in (
                GFX1250_BWD_D128_HEAD_PACKED_POLICY,
                GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
            ):
                spec = replace(
                    spec, block_q=32, num_waves=4, transposed_source="derived"
                )
            elif policy == GFX1250_BWD_D128_Q64_DKDV_POLICY:
                spec = replace(
                    spec, block_q=64, num_waves=4, transposed_source="derived"
                )
            elif policy == GFX1250_BWD_D256_DKDV_Q16_POLICY:
                spec = replace(spec, block_q=16, num_waves=16)
            elif kind == "dkdv":
                spec = replace(spec, block_q=32)
            elif policy == 16:
                spec = replace(
                    spec,
                    block_m=32,
                    block_n=16,
                    num_waves=4,
                    contraction_shards=2,
                    kt_lds_layout=None,
                    waves_per_eu=2,
                )
            elif policy == GFX1250_BWD_D256_DQ_WIDE_POLICY:
                spec = replace(
                    spec,
                    block_m=64,
                    block_n=16,
                    num_waves=16,
                    contraction_shards=4,
                    kt_lds_layout=None,
                    waves_per_eu=2,
                )
            elif policy in (
                GFX1250_BWD_D64_DQ_TDM_POLICY,
                GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
                GFX1250_BWD_FP16_D64_RELAY_POLICY,
            ):
                spec = replace(
                    spec,
                    block_m=64,
                    block_n=32,
                    num_waves=4,
                    contraction_shards=1,
                    kt_lds_layout=None,
                    rne=1 if instance.dtype == "bf16" else None,
                    waves_per_eu=2,
                )
            elif not (
                policy == GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY and spec.tile == 64
            ):
                single_shard = policy in (
                    4,
                    13,
                    15,
                    GFX1250_BWD_D128_DQ_TDM_POLICY,
                    GFX1250_BWD_D128_TDM_RING_POLICY,
                )
                spec = replace(
                    spec,
                    block_m=64,
                    block_n=32,
                    num_waves=4 if single_shard else 8,
                    contraction_shards=1 if single_shard else 2,
                )
        elif policy == 5:
            spec = replace(spec, num_waves=4, block_q=32)
        elif policy in GFX1250_BWD_D64_MQA_SPLITS:
            spec = replace(
                spec,
                padded=0,
                floor="tail",
                block_q=32,
                num_waves=4,
                split_head_dim=1,
                contraction_shards=1,
                rne=1,
                transposed_source="derived",
            )
        elif policy == GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY:
            spec = replace(
                spec,
                padded=0,
                floor="tail",
                block_m=64,
                block_n=32,
                num_waves=4,
                contraction_shards=1,
                rne=1,
            )
        elif policy in LENGTH_MASK_POLICIES:
            k = instance.knobs
            spec = replace(spec, padded=0, floor="tail")
            if kind == "dkdv":
                spec = replace(spec, block_q=k["block_q"], num_waves=k["num_waves"])
            elif k["head_dim"] == 128:
                spec = replace(
                    spec, block_m=64, block_n=32, num_waves=8, contraction_shards=2
                )
        elif policy in D256_MQA_POLICIES:
            k = instance.knobs
            geometry = (
                dict(
                    block_q=k["block_q"], split_head_dim=1, transposed_source="derived"
                )
                if kind == "dkdv"
                else dict(block_m=k["block_m"], block_n=k["block_n"])
            )
            spec = replace(
                spec,
                padded=0,
                floor="tail",
                num_waves=k["num_waves"],
                contraction_shards=2,
                rne=1 if instance.dtype == "bf16" else None,
                **geometry,
            )
        elif policy == 6005:
            spec = replace(spec, num_waves=8, block_q=16, transposed_source="derived")
        rows.append((instance, spec))
    return rows


def cohort_digest(op: str) -> str:
    """Extend the unchanged legacy digest for this target only.

    The reused prep/companion and donor dependencies are covered by the base;
    concrete source files, compiler generator and compile pins are additional.
    """
    digest = hashlib.sha256(bytes.fromhex(inputs_digest(op, env.TARGET)))
    root = env.KERNELS_SRC_DIR / "kernels" / "attention_bwd_gfx1250"
    if not root.is_dir():
        raise GeneratorError(f"missing concrete backward kernels: {root}")
    paths = set(generator_modules(FLYDSL_DIR, "sdpa_gfx1250_bwd"))
    paths.update(
        p
        for p in root.rglob("*")
        if p.suffix in (".py", ".json", ".hip") and p.is_file()
    )
    for path in sorted(paths):
        if path.parent.name == "generators" and path.name in (
            "_instances.py",
            "_ops.py",
        ):
            continue
        digest.update(path.relative_to(FLYDSL_DIR).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    for _, spec in _rows(op):
        digest.update(spec.key().encode() + b"\0")
    return digest.hexdigest()


def companion_specs(op: str) -> tuple[str, ...]:
    if op == "sdpa_bwd_dkdv":
        return tuple(
            f"{kind},{_merge_dtype(kind)};arch=gfx1250" for kind in SPLIT_MERGE_KINDS
        )
    if op != "sdpa_bwd_dq":
        return ()
    return (
        *(
            f"{role},{dtype};arch={env.TARGET}"
            for role in ("dbias_reduce", "tailzero")
            for dtype in (*DTYPES, "fp32")
        ),
        *(f"tailzero_hv,{dtype};arch={env.TARGET}" for dtype in DTYPES),
    )


def _expected_arguments(kind: str, u2: bool = False) -> tuple[tuple, int, list[dict]]:
    if kind == "c2_producer":
        signature, _, args = _expected_arguments("dkdv")
        extra = (("global_buffer", 8, 440), ("global_buffer", 8, 448))
        return signature + extra, 456, args + arg_records(("part_k", "part_v"), extra)
    if kind in SPLIT_MERGE_KINDS:
        names = (
            "partK",
            "partV",
            "dk",
            "dv",
            "batchK",
            "headK",
            "rowK",
            "batchV",
            "headV",
            "rowV",
            "scale",
            "length",
        )
        signature = tuple(
            ("global_buffer" if i < 4 else "by_value", 8, i * 8) for i in range(10)
        ) + (("by_value", 4, 80), ("by_value", 4, 84))
        return signature, 88, arg_records(names, signature)
    if kind == "tailzero":
        params = TAILZERO_PARAMS
    elif kind == "tailzero_hv":
        params = TAILZERO_HV_PARAMS
    else:
        params = abi._PARAMS[f"{kind}_u2" if u2 else kind]
    signature, names = abi._signature(params)
    size = signature[-1][1] + signature[-1][2]
    return signature, size, arg_records(names, signature)


def _threads(kind: str, knobs: dict) -> int:
    if kind in SPLIT_MERGE_KINDS:
        return 128
    if kind == "c2_producer":
        return (
            128
            if knobs.get("gfx1250_long_causal_bshd") in GFX1250_BWD_D64_MQA_SPLITS
            else 256
        )
    if kind in ("dkdv", "dq"):
        threads = knobs.get("block_threads")
        if knobs.get("gfx1250_long_causal_bshd") in TUNED_FP32_WMMA:
            allowed_threads = 32 if kind == "dq" and knobs["head_dim"] == 64 else 64
            if threads != allowed_threads:
                raise GeneratorError(
                    f"{kind}: invalid FP32 WMMA block size {threads!r}"
                )
            return allowed_threads
        allowed = (
            (64,)
            if knobs.get("gfx1250_long_causal_bshd")
            in (
                GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
                1000,
                1001,
                1002,
                1010,
                1011,
                1012,
            )
            else (128, 256, 512)
        )
        if type(threads) is not int or threads not in allowed:
            raise GeneratorError(
                f"{kind}: invalid concrete split block size {threads!r}"
            )
        return threads
    return 256


def verify_record(
    kind: str, record: dict, blob: bytes, described: dict, where: str
) -> None:
    """Check every slot or companion against the native dispatch wire contract."""
    policy = record.get("knobs", {}).get("gfx1250_long_causal_bshd")
    if kind == "dkdv" and policy in SPLIT_PRODUCER_POLICIES:
        kind = "c2_producer"
    verify_target(blob, described, where)
    u2 = record.get("knobs", {}).get("u2") in ("dk", "dv", "dq")
    signature, size, args = _expected_arguments(kind, u2)
    if described["signature"] != signature or described["kernarg_segment_size"] != size:
        raise GeneratorError(
            f"{where}: {kind} ELF kernarg layout disagrees with the split ABI"
        )
    if record.get("args") != args or record.get("kernarg_segment_size") != size:
        raise GeneratorError(
            f"{where}: {kind} manifest argument layout disagrees with the split ABI"
        )
    dtype = record.get("dtype")
    if dtype is None:
        dtype = record.get("spec", "").split(";")[0].split(",")[-1]
    if u2:
        expected_symbol = U2_SYMBOLS[env.TARGET, kind]
    else:
        expected_symbol = (
            _FP32_SYMBOLS.get(kind, _SYMBOLS[kind])
            if dtype == "fp32"
            else _SYMBOLS[kind]
        )
    if (
        record.get("symbol") != expected_symbol
        or described["symbol"] != expected_symbol
    ):
        raise GeneratorError(f"{where}: expected the {kind} symbol {expected_symbol!r}")
    threads = _threads(kind, record.get("knobs", {}))
    if record.get("block") != [threads, 1, 1]:
        raise GeneratorError(
            f"{where}: manifest declares a different launch block than {threads}"
        )
    grid = (
        donor._GRID_RULE_DVONLY
        if record.get("knobs", {}).get("u2") == "dv"
        else donor._GRID_RULE.get(kind)
    )
    if kind in abi.SPLIT_KERNELS and record.get("grid_rule") != grid:
        raise GeneratorError(
            f"{where}: manifest grid disagrees with the split dispatch"
        )
    launch = verify_launch(blob, described["symbol"], threads, where)
    if any(record.get(field) != value for field, value in launch.items()):
        raise GeneratorError(
            f"{where}: manifest wave/workgroup facts disagree with ELF"
        )
    if described["group_segment_fixed_size"] > LDS_LIMIT:
        raise GeneratorError(f"{where}: LDS usage exceeds the gfx1250 limit")


def _launcher(
    kind: str,
    dtype: str,
    spec: donor.Spec | None = None,
    *,
    tile=None,
    transpose_load=False,
    split_kv=False,
    policy=0,
    late_kv_load=False,
    fp16_ring=False,
):
    if kind in ("tailzero", "tailzero_hv"):
        from kernels.attention_bwd_rdna import fmha_bwd_tailzero_gfx11 as mod

        build = (
            mod.build_fmha_bwd_tailzero_hv_gfx11_module_primary
            if kind == "tailzero_hv"
            else mod.build_fmha_bwd_tailzero_gfx11_module_primary
        )
        return build(dtype), mod._COMPILE_HINTS, None
    if kind == "dbias_reduce":
        mod, builder = donor._family(
            abi.dbias_reduce_spec(dtype, SDPA_BWD_GFX11_TARGET), kind
        )
        return builder(dtype), mod._COMPILE_HINTS, None
    tile = spec.tile if tile is None else tile
    if kind == "prep":
        if tile != spec.tile:
            mod, builder = donor._family(spec, kind)
            return (
                builder(dtype, tile, bool(spec.padded)),
                abi._hints_of(mod, spec),
                None,
            )
        built = donor.build(spec)
        return built.jf, built.hints, None

    if dtype == "fp32":
        from kernels.attention_bwd_gfx1250 import (
            fmha_bwd_dkdv_f32_gfx11,
            fmha_bwd_dq_f32_gfx11,
        )

        built = donor.build(spec)
        if kind == "dkdv":
            mod = fmha_bwd_dkdv_f32_gfx11
            builder = mod.build_fmha_bwd_dkdv_f32_gfx11_module_primary
        else:
            mod = fmha_bwd_dq_f32_gfx11
            builder = mod.build_fmha_bwd_dq_f32_gfx11_module_primary
        knobs = replace(built.knobs, arch=env.TARGET)
        meta = replace(built.meta, tile=tile, hdim_qk=tile, hdim_vo=tile)
        if kind == "dkdv":
            knobs = replace(knobs, block_dmodel=tile, block_dmodel_v=tile)
        else:
            knobs = replace(knobs, tile=tile)
        tuned = TUNED_FP32_WMMA.get(policy)
        runtime = policy in GFX1250_BWD_FP32_RUNTIME_WMMA
        fp32_wmma = policy in FP32_WMMA_POLICIES
        if fp32_wmma:
            knobs = replace(knobs, num_waves=1 if tuned == 64 and kind == "dq" else 2)
        options = {}
        if tuned:
            options = dict(
                wmma_tail=runtime or tuned == 256,
                wmma_channel_splits=4 if tuned == 256 else 1,
                wmma_pair_read=True,
            )
            if kind == "dkdv":
                options.update(
                    wmma_tdm=not runtime and tuned in (64, 128),
                    wmma_head_split=not runtime and tuned == 256,
                    wmma_query_rows=16 if tuned != 32 else 0,
                )
        return (
            builder(
                meta,
                knobs,
                fp32_wmma=fp32_wmma,
                wmma_runtime_seq=runtime
                or policy in (1010, 1011, 1012)
                or tuned in (32, 64, 256),
                **options,
            ),
            built.hints,
            knobs,
        )

    from kernels.attention_bwd_gfx1250 import (
        fmha_bwd_dkdv_gfx11,
        fmha_bwd_dq_gfx11,
        tuning,
    )

    meta = donor.Meta(
        dtype,
        spec.tile,
        spec.cls,
        spec.dropout,
        spec.padded,
        spec.tile,
        128 if policy == 5 else spec.tile,
    )
    if kind == "dkdv":
        mod, resolve = fmha_bwd_dkdv_gfx11, tuning.bwd_dkdv_knobs
        builder = mod.build_fmha_bwd_dkdv_gfx11_module_primary
    else:
        mod, resolve = fmha_bwd_dq_gfx11, tuning.bwd_dq_knobs
        builder = mod.build_fmha_bwd_dq_gfx11_module_primary
    overrides = {"split_head_dim": False} if policy == 5 else {}
    if policy in (8, 19, GFX1250_BWD_D256_PINNED_PRODUCER_POLICY):
        overrides = {"num_waves": 4, "transposed_source": "derived"}
    elif policy == GFX1250_BWD_D256_DKDV_Q16_POLICY:
        overrides = {"transposed_source": "derived"}
    if policy == GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY:
        overrides = {"score_relay": True}
    ring_tdm = policy == GFX1250_BWD_D128_TDM_RING_POLICY
    if ring_tdm or policy in (13, 15, 17, 18, GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY):
        overrides = {"score_relay": True} if kind == "dkdv" else {"single_shard": True}
    if policy == GFX1250_BWD_FP16_D64_RELAY_POLICY:
        overrides = {"score_relay": True} if kind == "dkdv" else {"single_shard": True}
    if policy == GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY:
        overrides = {"single_shard": True}
    dq_tdm = policy in (GFX1250_BWD_D64_DQ_TDM_POLICY, GFX1250_BWD_D128_DQ_TDM_POLICY)
    if dq_tdm:
        overrides = {"single_shard": True}
    paired_tdm = policy in (
        GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
        GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
        GFX1250_BWD_D32_PAIRED_TDM_POLICY,
    )
    if paired_tdm:
        overrides = {"paired_tdm": True}
    if policy == GFX1250_BWD_BF16_D64_TDM_POLICY:
        overrides = {"tdm_transport": True}
    if policy == GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY:
        overrides = {"plain_bf16_transpose": True}
    if policy in LENGTH_MASK_POLICIES:
        overrides = {"length_mask": True}
    knobs = resolve(
        env.TARGET,
        meta.dtype,
        meta.tile,
        meta.cls,
        meta.dropout,
        meta.padded,
        meta.hdim_qk,
        meta.hdim_vo,
        transpose_load=transpose_load,
        **(spec.knobs | overrides),
    )
    mixed_dq = policy == GFX1250_BWD_D192_MIXED_DQ_POLICY
    if mixed_dq:
        meta = replace(meta, padded=0, hdim_vo=128)
        knobs = tuning.BwdDqKnobs(
            **(
                asdict(knobs)
                | dict(
                    num_waves=4,
                    block_m=64,
                    BLOCK_M=64,
                    block_n=32,
                    contraction_shards=1,
                    slice=192,
                    kt_lds_layout="scalar",
                    transpose_load=True,
                    rne=True,
                    lds_bytes=2 * 32 * (192 + 8 + 128 + 4),
                )
            )
        )
    if policy in (
        8,
        19,
        GFX1250_BWD_D256_DKDV_Q16_POLICY,
        GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
        GFX1250_BWD_BF16_D256_MQA_DKDV_POLICY,
    ):
        # Keep the donor's wave ownership and stage the exact width with +8 pitch.
        layout = tuning.dkdv_lds_layout(
            knobs.block_q,
            256,
            256,
            knobs.num_waves,
            knobs.split_head_dim,
            knobs.transposed_source,
            True,
        )
        knobs = tuning.BwdDkDvKnobs(
            **(
                asdict(knobs)
                | dict(
                    transpose_load=True,
                    lds_bytes=layout.total * 2,
                )
            )
        )
        if knobs.lds_bytes > LDS_LIMIT:
            raise GeneratorError("D256 transposed dK/dV exceeds the concrete LDS limit")
    if not knobs.legal or knobs.arch != env.TARGET:
        raise GeneratorError(f"illegal concrete tuning for {spec.key()}: {knobs}")
    if tile != spec.tile:
        from kernels.attention_bwd_rdna import (
            fmha_tuning_bwd_dkdv_gfx11 as dkdv_tuning,
            fmha_tuning_bwd_dq_gfx11 as dq_tuning,
        )

        meta = replace(meta, tile=tile, hdim_qk=tile, hdim_vo=tile)
        if kind == "dkdv":
            knobs = replace(
                knobs,
                block_dmodel=tile,
                block_dmodel_v=tile,
                lds_bytes=dkdv_tuning.lds_bytes(
                    knobs.block_q,
                    tile,
                    tile,
                    knobs.num_waves,
                    knobs.split_head_dim,
                    knobs.transposed_source,
                ),
            )
        else:
            knobs = replace(
                knobs,
                tile=tile,
                slice=tile // knobs.contraction_shards,
                lds_bytes=dq_tuning.lds_bytes(
                    tile,
                    knobs.num_waves,
                    knobs.contraction_shards,
                    knobs.block_n,
                    knobs.kt_lds_layout,
                ),
            )
        if knobs.lds_bytes > LDS_LIMIT:
            raise GeneratorError(f"{kind}: widened tile exceeds the concrete LDS limit")
    if policy == 4:
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True, transport="tdm")
    elif dq_tdm:
        launch = builder(
            meta,
            knobs,
            runtime_axes=(),
            native_k32=True,
            transport="tdm",
            single_shard=True,
        )
    elif paired_tdm:
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True, paired_tdm=True)
    elif policy in (
        GFX1250_BWD_D128_HEAD_PACKED_POLICY,
        GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
    ):
        heads = 8 if policy == GFX1250_BWD_D128_HEAD_PACKED8_POLICY else 16
        launch = builder(meta, knobs, runtime_axes=(), query_heads_per_token=heads)
    elif policy == GFX1250_BWD_BF16_D64_TDM_POLICY:
        launch = builder(
            meta, knobs, runtime_axes=(), native_k32=True, tdm_transport=True
        )
    elif policy == GFX1250_BWD_FP16_D64_RELAY_POLICY and kind == "dkdv":
        launch = builder(meta, knobs, runtime_axes=(), score_relay=True)
    elif policy in (
        GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
        GFX1250_BWD_FP16_D64_RELAY_POLICY,
    ):
        launch = builder(
            meta, knobs, runtime_axes=(), native_k32=True, single_shard=True
        )
    elif ring_tdm or fp16_ring:
        if kind == "dkdv":
            launch = builder(
                meta,
                knobs,
                runtime_axes=(),
                score_relay=True,
                paired_score_relay=True,
                ring_tdm=True,
            )
        else:
            launch = builder(
                meta,
                knobs,
                runtime_axes=(),
                native_k32=True,
                single_shard=True,
                transport="tdm_ring",
            )
    elif mixed_dq:
        launch = builder(
            meta,
            knobs,
            runtime_axes=(),
            native_k32=True,
            transport="sync" if spec.cls == "causal" else "tdm",
            mixed_width=True,
        )
    elif policy in (5, 16, GFX1250_BWD_D256_DQ_WIDE_POLICY):
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True)
    elif policy == GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY:
        launch = builder(
            meta, knobs, runtime_axes=(), score_relay=True, paired_score_relay=True
        )
    elif policy in (13, 15, 17, 18, GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY):
        if kind == "dkdv":
            launch = builder(
                meta,
                knobs,
                runtime_axes=(),
                score_relay=True,
                paired_score_relay=policy in (17, 18),
                causal_intervals=policy == GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY,
            )
        else:
            launch = builder(
                meta, knobs, runtime_axes=(), native_k32=True, single_shard=True
            )
    elif policy in (
        GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY,
        GFX1250_BWD_BF16_D256_MQA_DQ_POLICY,
    ):
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True)
    elif policy in GFX1250_BWD_DIRECT_SCHEDULES:
        launch = builder(
            meta,
            knobs,
            runtime_axes=(),
            direct_width=GFX1250_BWD_DIRECT_SCHEDULES[policy][2],
        )
    elif split_kv:
        # Keep the legacy C2 call intact; C3/C4 use the identical producer ABI.
        split_options = {"split_count": policy - 3} if policy in (6, 7) else {}
        if policy == 9:
            split_options["prefix_keys"] = 896
        if policy in GFX1250_BWD_D64_MQA_SPLITS:
            split_options = dict(
                split_count=GFX1250_BWD_D64_MQA_SPLITS[policy], write_full_partials=True
            )
        if policy in GFX1250_BWD_FP16_D256_MQA_MERGES:
            split_options = dict(
                split_count=int(GFX1250_BWD_FP16_D256_MQA_MERGES[policy][1]),
                write_full_partials=True,
            )
        launch = builder(meta, knobs, runtime_axes=(), split_kv=True, **split_options)
    elif late_kv_load:
        # This load order preserves the qualified D128 device schedule.
        launch = builder(meta, knobs, runtime_axes=(), preload_kv=False)
    else:
        launch = builder(meta, knobs, runtime_axes=())
    hints = abi._hints_of(mod, spec)
    if policy in (5, GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY):
        # The mixed-width K32 loop regresses with trackers enabled. On the
        # qualified FP16 D128 producer, disabling them also reduces VGPR use.
        hints = hints | {
            "llvm_options": hints["llvm_options"]
            | {"amdgpu-use-amdgpu-trackers": False}
        }
    return launch, hints, knobs


def _merge_dtype(kind: str) -> str:
    if kind in GFX1250_BWD_FP32_HEAD_MERGES.values():
        return "fp32"
    return "f16" if kind.endswith("_f16_merge") else "bf16"


def _compile_c2_merge(kind: str, sdk: Path | None = None) -> tuple[bytes, dict]:
    run_env = _device_codegen_env(sdk) if sdk is not None else None
    sdk = sdk or Path(os.environ["ROCM_PATH"])
    src = env.KERNELS_SRC_DIR / "kernels/attention_bwd_gfx1250/c2_merge.hip"
    with tempfile.TemporaryDirectory(prefix="flydsl-c2-merge-") as scratch:
        bundle = Path(scratch) / "merge.bundle"
        obj = Path(scratch) / "merge.hsaco"
        subprocess.run(
            [
                str(sdk / "llvm/bin/clang++"),
                "-x",
                "hip",
                "--cuda-device-only",
                "--offload-arch=gfx1250",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                f"--rocm-path={sdk}",
                f"-DHIPDNN_BWD_GRADIENT_SPLITS={kind[1]}",
                *(
                    ["-DHIPDNN_BWD_D64_MQA_MERGE"]
                    if kind.endswith("_d64_merge")
                    else []
                ),
                *(
                    ["-DHIPDNN_BWD_D256_MQA_MERGE"]
                    if _merge_dtype(kind) == "f16"
                    else []
                ),
                *(
                    ["-DHIPDNN_BWD_D203_FP32_MERGE"]
                    if _merge_dtype(kind) == "fp32"
                    else []
                ),
                # HIP's default unit ID hashes the source and temporary output paths.
                f"-cuid=hipdnn_flydsl_gfx1250_bwd_{kind}",
                str(src),
                "-o",
                str(bundle),
            ],
            env=run_env,
            check=True,
        )
        subprocess.run(
            [
                str(sdk / "llvm/bin/clang-offload-bundler"),
                "--type=o",
                f"--input={bundle}",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx1250",
                f"--output={obj}",
                "--unbundle",
            ],
            check=True,
            env=run_env,
        )
        blob = obj.read_bytes()
    _, size, args = _expected_arguments("c2_merge")
    symbol = _SYMBOLS["c2_merge"]
    record = dict(
        spec=f"{kind},{_merge_dtype(kind)};arch=gfx1250",
        dtype=_merge_dtype(kind),
        file=f"sdpa_bwd_dkdv_{kind}.hsaco",
        symbol=symbol,
        args=args,
        kernarg_segment_size=size,
        block=[128, 1, 1],
        sha256=sha256(blob),
        bytes=len(blob),
        **verify_launch(blob, symbol, 128, str(src)),
    )
    verify_record(kind, record, blob, describe(blob, str(src)), str(src))
    return blob, record


def uses_pinned_codegen(kind: str, knobs: dict) -> bool:
    if kind not in ("dkdv", "dq"):
        return False
    policy = knobs.get("gfx1250_long_causal_bshd")
    policy = GFX1250_BWD_FP16_D128_RING_DONORS.get(policy, policy)
    if policy in (
        GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
        GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
        GFX1250_BWD_D128_HEAD_PACKED_POLICY,
        GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
        GFX1250_BWD_D128_Q64_DKDV_POLICY,
    ):
        return True
    return knobs.get("head_dim") == 128 and (
        policy == GFX1250_BWD_FP16_TRANSPOSE_POLICY
        or (policy == 1 and knobs.get("causal") == 1)
    )


def _device_codegen_env(sdk: Path) -> dict[str, str]:
    run_env = dict(os.environ)
    # Use the device code generator's libraries, not the FlyDSL wheel's SDK.
    run_env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(sdk / "llvm/lib"), run_env.get("LD_LIBRARY_PATH")))
    )
    return run_env


def _device_codegen_provenance(sdk: Path) -> dict:
    llvm = sdk / "llvm"
    clang = llvm / "bin/clang"
    linker = llvm / "bin/ld.lld"
    version = subprocess.check_output(
        [str(clang), "--version"], env=_device_codegen_env(sdk), text=True
    ).splitlines()[0]
    if DEVICE_CODEGEN_REVISION not in version:
        raise GeneratorError(
            f"gfx1250 SDPA requires AMD clang {DEVICE_CODEGEN_REVISION}; found {version}"
        )
    paths = [
        clang,
        linker,
        *(llvm / f"amdgcn/bitcode/{name}.bc" for name in _DEVICE_LIBS),
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(sdk).as_posix().encode() + b"\0")
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return {"revision": DEVICE_CODEGEN_REVISION, "inputs_sha256": digest.hexdigest()}


def _compile_device_ir(dump: Path, sdk: Path, llvm_options: dict) -> bytes:
    sources = list(dump.glob("*/*_llvm_ir.ll"))
    if len(sources) != 1:
        raise GeneratorError("expected one FlyDSL device LLVM IR dump")
    llvm = sdk / "llvm"
    dst = dump / "kernel.hsaco"
    command = [
        str(llvm / "bin/clang"),
        "--target=amdgcn-amd-amdhsa",
        "-mcpu=gfx1250",
        "-mno-wavefrontsize64",
        "-mcode-object-version=5",
        f"--rocm-path={sdk}",
        f"--rocm-device-lib-path={llvm / 'amdgcn/bitcode'}",
        "-O3",
        "-x",
        "ir",
        str(sources[0]),
        "-o",
        str(dst),
    ]
    for name, value in llvm_options.items():
        # The pinned AMD clang no longer accepts this bundled scheduler flag.
        if name != "amdgpu-use-amdgpu-trackers":
            value = str(value).lower() if isinstance(value, bool) else value
            command.extend(("-mllvm", f"--{name}={value}"))
    subprocess.run(command, env=_device_codegen_env(sdk), check=True, timeout=120)
    return dst.read_bytes()


def _compile(
    task: tuple, *, device_codegen_rocm: Path | None = None
) -> tuple[bytes, dict]:
    kind, dtype, instance, spec = task
    if kind in SPLIT_MERGE_KINDS:
        return _compile_c2_merge(
            kind,
            (
                device_codegen_rocm
                if kind in GFX1250_BWD_FP32_HEAD_MERGES.values()
                else None
            ),
        )
    import flydsl.compiler as flyc
    from flydsl.compiler.jit_function import JitFunction
    from flydsl.compiler.kernel_function import CompilationContext

    policy = instance.knobs.get("gfx1250_long_causal_bshd", 0) if instance else 0
    fp16_ring = policy in GFX1250_BWD_FP16_D128_RING_DONORS
    policy = GFX1250_BWD_FP16_D128_RING_DONORS.get(policy, policy)
    split_kv = policy in SPLIT_PRODUCER_POLICIES
    label = instance.name if instance else f"{kind},{dtype};arch={env.TARGET}"
    try:
        tile = instance.knobs["head_dim"] if instance is not None else None
        external = device_codegen_rocm is not None and uses_pinned_codegen(
            kind, instance.knobs if instance else {}
        )
        launch, hints, tuning = _launcher(
            kind,
            dtype,
            spec,
            tile=tile,
            transpose_load=policy in (1, 2, 3, 4, 6, 7, 9, 13, 15, 17, 18)
            or policy
            in (
                GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
                GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY,
                GFX1250_BWD_D128_DQ_TDM_POLICY,
                GFX1250_BWD_D128_TDM_RING_POLICY,
                GFX1250_BWD_D128_NARROW_DKDV_POLICY,
                GFX1250_BWD_D128_HEAD_PACKED_POLICY,
                GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
                GFX1250_BWD_D128_Q64_DKDV_POLICY,
                GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY,
                GFX1250_BWD_FP16_TRANSPOSE_POLICY,
                GFX1250_BWD_D64_DQ_TDM_POLICY,
                GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
                GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
                GFX1250_BWD_FP16_D64_RELAY_POLICY,
                GFX1250_BWD_BF16_D64_TDM_POLICY,
                GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
                GFX1250_BWD_D32_PAIRED_TDM_POLICY,
                GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
            )
            or policy in LENGTH_MASK_POLICIES,
            split_kv=split_kv,
            policy=policy,
            late_kv_load=external and kind == "dq",
            fp16_ring=fp16_ring,
        )
        jit = launch if isinstance(launch, JitFunction) else abi._single_jit(launch)
        if tuning is not None:
            resolved = donor.geometry_of(
                abi.Built(spec, jit, None, None, tuning, hints)
            )
            if any(
                instance.knobs.get(name) != value for name, value in resolved.items()
            ):
                raise GeneratorError(
                    f"concrete launch geometry {resolved} disagrees with the catalog"
                )
        with tempfile.TemporaryDirectory(prefix=f"flydsl-bwd-{kind}-") as scratch:
            dump = Path(scratch)
            env.set_dump_dir(dump)
            with CompilationContext.compile_hints(hints):
                flyc.compile(jit, *abi.synth_compile_args(jit))
            if external:
                blob = _compile_device_ir(
                    dump, device_codegen_rocm, hints["llvm_options"]
                )
            else:
                blob, _ = hsaco_from_dump(dump)
        described = describe(blob, label)
        threads = _threads(kind, instance.knobs if instance is not None else {})
        _, size, args = _expected_arguments(
            "c2_producer" if split_kv else kind, bool(spec and spec.u2)
        )
        record = instance.to_record() if instance else {"spec": label}
        if instance:
            record.update(
                grid_rule=instance.knobs["grid"],
                build_status="ok",
                donor_spec=spec.key(),
            )
        if external:
            record["device_codegen"] = DEVICE_CODEGEN_REVISION
        record.update(
            file=f"{instance.name if instance else sha256(label.encode())[:12]}.hsaco",
            symbol=described["symbol"],
            args=args,
            kernarg_segment_size=size,
            block=[threads, 1, 1],
            sha256=sha256(blob),
            bytes=len(blob),
            lds_bytes=described["group_segment_fixed_size"],
            vgprs=described["vgpr_count"],
            vgpr_spills=described.get("vgpr_spill_count", 0),
            **verify_launch(blob, described["symbol"], threads, label),
        )
        verify_record(kind, record, blob, described, label)
        return blob, record
    except Exception as exc:
        raise GeneratorError(f"{label}: {exc}") from exc


def generate(
    out_root: Path, shared_descriptor_root: Path | None, *, device_codegen_rocm: Path
) -> None:
    if out_root.exists() or out_root.is_symlink():
        raise GeneratorError(
            f"{out_root} already exists; select a fresh FlyDSL content root"
        )
    env.prepare(env.TARGET)
    provenance = env.provenance(env.TARGET)
    # These upstream pins identify the forward port, not Brian's backward code.
    provenance.pop("aiter_kernels_commit")
    provenance.pop("rdna_source_commit")
    device_codegen = _device_codegen_provenance(device_codegen_rocm)
    digests = {op: cohort_digest(op) for op in OPS}
    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".flydsl-gfx1250-bwd-", dir=out_root.parent
    ) as scratch:
        stage = Path(scratch) / "FlyDSL"
        for op in OPS:
            kind = op.removeprefix("sdpa_bwd_")
            tasks = [(kind, row.dtype, row, spec) for row, spec in _rows(op)]
            row_count = len(tasks)
            for spec_key in companion_specs(op):
                role, dtype = spec_key.split(";")[0].split(",")
                tasks.append((role, dtype, None, None))
            built = compile_all(
                partial(_compile, device_codegen_rocm=device_codegen_rocm),
                tasks,
                env.TARGET,
                lambda t: t[2].name if t[2] else f"{t[0]},{t[1]}",
            )
            directory = stage / op / env.TARGET
            directory.mkdir(parents=True)
            for blob, record in built:
                (directory / record["file"]).write_bytes(blob)
            manifest = {
                "manifest_version": MANIFEST_VERSION,
                "arch": env.TARGET,
                "op": op,
                "toolchain": {**provenance, "inputs_sha256": digests[op]},
                "instances": [record for _, record in built[:row_count]],
            }
            if kind in ("dkdv", "dq"):
                manifest["toolchain"]["device_codegen"] = device_codegen
            if len(built) > row_count:
                manifest["companions"] = [record for _, record in built[row_count:]]
            (directory / MANIFEST_NAME).write_text(
                _dumps(manifest) + "\n", encoding="utf-8"
            )
        if any(cohort_digest(op) != digests[op] for op in OPS):
            raise GeneratorError("backward sources changed during generation; rerun")
        gen_sdpa_bwd_decode.generate(stage, provenance)
        command = [
            sys.executable,
            str(FLYDSL_DIR / "gen_descriptors.py"),
            "--arch",
            env.TARGET,
            "--content-dir",
            str(stage),
        ]
        subprocess.run(command, check=True)
        subprocess.run([*command, "--check"], check=True)
        # Verify the shared KMD/UED/UDD/UMD are unchanged before handing these
        # slot packs to a caller who may overlay them on a legacy product.
        for shared in stage.glob("*/*.json"):
            incumbent = (
                shared_descriptor_root or env.CONTENT_DIR
            ) / shared.relative_to(stage)
            if shared.parent.name == gen_sdpa_bwd_decode.OP and not incumbent.exists():
                continue
            if shared_descriptor_root is not None and not incumbent.is_file():
                raise GeneratorError(
                    f"missing shared descriptor reference: {incumbent}"
                )
            if incumbent.is_file() and shared.read_bytes() != incumbent.read_bytes():
                raise GeneratorError(
                    f"{shared.name}: concrete cohort changes a shared descriptor"
                )
        stage.rename(out_root)
    print(f"Wrote verified split backward content to {out_root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=[env.TARGET], default=env.TARGET)
    parser.add_argument(
        "--out-root", type=Path, required=True, help="fresh FlyDSL content root"
    )
    parser.add_argument(
        "--shared-descriptor-root",
        type=Path,
        help="reference FlyDSL root with standard regenerated shared schemas",
    )
    parser.add_argument(
        "--device-codegen-rocm",
        required=True,
        type=Path,
        help=f"ROCm SDK with AMD clang {DEVICE_CODEGEN_REVISION} for packed transpose schedules",
    )
    args = parser.parse_args()
    try:
        generate(
            args.out_root.resolve(),
            (
                args.shared_descriptor_root.resolve()
                if args.shared_descriptor_root
                else None
            ),
            device_codegen_rocm=args.device_codegen_rocm.resolve(),
        )
    except (
        GeneratorError,
        env.FlydslEnvError,
        subprocess.CalledProcessError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
