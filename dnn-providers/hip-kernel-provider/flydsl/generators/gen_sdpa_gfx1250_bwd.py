# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build the complete concrete gfx1250 split SDPA BWD cohort offline.

The functional catalog and schedules are owned by gfx1250. Generate all three
slots into a fresh FlyDSL content root and publish only after checking the
objects and running the normal descriptor/packer authoring gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from . import _gfx1250_env as env
from . import _sdpa_bwd_cdna_build as abi
from ._codeobject import GeneratorError, arg_records, describe
from ._extract_hsaco import hsaco_from_compiled
from ._gfx1250_codeobject import verify_launch, verify_target
from ._gfx1250_parallel import compile_all
from ._instances import (
    DTYPES,
    GFX1250_BWD_GRIDS,
    GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
    GFX1250_BWD_BF16_D64_TDM_POLICY,
    GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
    GFX1250_BWD_EXACT_BIAS_POLICY,
    GFX1250_BWD_D128_DQ_TDM_POLICY,
    GFX1250_BWD_D128_NARROW_DKDV_POLICY,
    GFX1250_BWD_D128_Q64_DKDV_POLICY,
    GFX1250_BWD_D128_TDM_RING_POLICY,
    GFX1250_BWD_LONG_PLAIN_D128_RING_POLICY,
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
    GFX1250_BWD_FP32_BIAS_MERGE,
    GFX1250_BWD_FP32_BIAS_WMMA,
    GFX1250_BWD_FP32_HEAD_MERGES,
    GFX1250_BWD_FP32_RUNTIME_WMMA,
    GFX1250_BWD_FP32_WMMA,
    GFX1250_BWD_FP16_TRANSPOSE_POLICY,
    GFX1250_BWD_LENGTH_MASK_SCHEDULES,
    GFX1250_BWD_SPLIT_Q_F16_MERGE,
    GFX1250_BWD_SPLIT_Q_F16_POLICY,
    GFX1250_BWD_SPLIT_Q_MERGE,
    GFX1250_BWD_SPLIT_Q_POLICY,
    GFX1250_BWD_SPLIT_Q_SPLITS,
    Instance,
    instances_for,
)
from ._manifest import (
    FLYDSL_DIR,
    MANIFEST_NAME,
    MANIFEST_VERSION,
    _dumps,
    sha256,
)
from .gen_sdpa_bwd_tailzero import PARAMS as TAILZERO_PARAMS
from .gen_sdpa_bwd_tailzero import PARAMS_HV as TAILZERO_HV_PARAMS
from . import gen_sdpa_bwd_decode

OPS = tuple(f"sdpa_bwd_{kind}" for kind in abi.SPLIT_KERNELS)
# These entry symbols are part of the saved-object ABI.
U2_SYMBOLS = {
    "dkdv": "bwd_dkdv_u2_kernel_0",
    "dq": "fmha_bwd_dq_u2_gfx11_kernel_0",
}
LDS_LIMIT = 320 * 1024
LENGTH_MASK_POLICIES = frozenset(
    row[0] for row in GFX1250_BWD_LENGTH_MASK_SCHEDULES
).union(
    GFX1250_BWD_D64_MQA_SPLITS,
    (
        GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY,
        GFX1250_BWD_SPLIT_Q_POLICY,
        GFX1250_BWD_SPLIT_Q_F16_POLICY,
    ),
)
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
    "tailzero_hv": "fmha_bwd_tailzero_hv_gfx11_kernel_0",
    "c2_producer": "fmha_bwd_dkdv_c2_gfx1250_kernel_0",
    "c2_merge": "fmha_bwd_c2_merge_gfx1250",
    "c3_merge": "fmha_bwd_c2_merge_gfx1250",
    "c4_merge": "fmha_bwd_c2_merge_gfx1250",
    **dict.fromkeys(GFX1250_BWD_D64_MQA_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"),
    **dict.fromkeys(
        GFX1250_BWD_FP16_D256_MQA_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"
    ),
    **dict.fromkeys(GFX1250_BWD_FP32_HEAD_MERGES.values(), "fmha_bwd_c2_merge_gfx1250"),
    GFX1250_BWD_SPLIT_Q_MERGE: "fmha_bwd_c2_merge_gfx1250",
    GFX1250_BWD_SPLIT_Q_F16_MERGE: "fmha_bwd_c2_merge_gfx1250",
}
RUNTIME_SPLIT_MERGES = frozenset(
    {
        GFX1250_BWD_SPLIT_Q_MERGE,
        GFX1250_BWD_SPLIT_Q_F16_MERGE,
        GFX1250_BWD_FP32_BIAS_MERGE,
    }
)
SPLIT_PRODUCER_POLICIES = (
    2,
    6,
    7,
    9,
    *GFX1250_BWD_D64_MQA_SPLITS,
    *GFX1250_BWD_FP16_D256_MQA_MERGES,
    GFX1250_BWD_SPLIT_Q_POLICY,
    GFX1250_BWD_SPLIT_Q_F16_POLICY,
)
SPLIT_MERGE_KINDS = tuple(
    dict.fromkeys(
        (
            "c2_merge",
            "c3_merge",
            "c4_merge",
            *GFX1250_BWD_D64_MQA_MERGES.values(),
            *GFX1250_BWD_FP16_D256_MQA_MERGES.values(),
            *GFX1250_BWD_FP32_HEAD_MERGES.values(),
            GFX1250_BWD_SPLIT_Q_MERGE,
            GFX1250_BWD_SPLIT_Q_F16_MERGE,
        )
    )
)
TUNED_FP32_WMMA = (
    GFX1250_BWD_FP32_WMMA | GFX1250_BWD_FP32_RUNTIME_WMMA | GFX1250_BWD_FP32_BIAS_WMMA
)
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


_SCHEDULE_DEFAULTS = {
    "num_waves": -1,
    "block_q": -1,
    "block_kv": -1,
    "block_m": -1,
    "block_n": -1,
    "waves_per_eu": -1,
    "store_db": -1,
    "bias_f32": 0,
    "u2": "",
    "rne": 0,
    "policy": 0,
}


@dataclass(frozen=True, order=True)
class Schedule:
    """Concrete build identity, independent of the generic RDNA Spec grammar."""

    kernel: str
    dtype: str
    tile: int
    cls: str
    dform: str
    dropout: int
    padded: int
    floor: str
    hdv: int
    hints: int
    num_waves: int = -1
    block_q: int = -1
    block_kv: int = -1
    block_m: int = -1
    block_n: int = -1
    waves_per_eu: int = -1
    store_db: int = -1
    bias_f32: int = 0
    u2: str = ""
    rne: int = 0
    policy: int = 0

    arch = env.TARGET

    @classmethod
    def from_row(cls, row: Instance) -> Schedule:
        k = row.knobs
        kernel = row.op.removeprefix("sdpa_bwd_")
        return cls(
            kernel=kernel,
            dtype=row.dtype,
            tile=k["head_dim"],
            cls="bias" if k["has_bias"] else "causal" if k["causal"] else "plain",
            dform=k["dform"],
            dropout=k["has_dropout"],
            padded=k["padded"],
            floor=k["floor"],
            hdv=k["head_dim_v"],
            hints=k["hints"],
            num_waves=k.get("num_waves", -1),
            block_q=k.get("block_q", -1),
            block_kv=k.get("block_kv", -1),
            block_m=k.get("block_m", -1),
            block_n=k.get("block_n", -1),
            waves_per_eu=k.get("waves_per_eu", -1),
            store_db=k.get("store_db", -1),
            bias_f32=int(k.get("bias_f32") == 1),
            u2=k["u2"] if k.get("u2") not in (None, "auto") else "",
            rne=int(row.dtype == "bf16" and kernel in ("dkdv", "dq")),
            policy=k.get("bwd_policy", 0),
        )

    def key(self) -> str:
        head = (
            self.kernel,
            self.dtype,
            self.tile,
            self.cls,
            self.dform,
            self.dropout,
            self.padded,
            self.floor,
            self.hdv,
            self.hints,
        )
        pins = "".join(
            f";{name}={value}"
            for name, default in _SCHEDULE_DEFAULTS.items()
            if (value := getattr(self, name)) != default
        )
        return ",".join(map(str, head)) + f";arch={self.arch}" + pins

    @classmethod
    def parse(cls, key: str) -> Schedule:
        try:
            head, arch, *tokens = key.split(";")
            kernel, dtype, tile, kind, dform, dropout, padded, floor, hdv, hints = (
                head.split(",")
            )
            pins = {}
            for token in tokens:
                name, value = token.split("=")
                if name not in _SCHEDULE_DEFAULTS or name in pins:
                    raise ValueError
                pins[name] = value if name == "u2" else int(value)
            schedule = cls(
                kernel,
                dtype,
                int(tile),
                kind,
                dform,
                int(dropout),
                int(padded),
                floor,
                int(hdv),
                int(hints),
                **pins,
            )
            if (
                arch != f"arch={cls.arch}"
                or kernel not in ("prep", "dkdv", "dq")
                or dtype not in (*DTYPES, "fp32")
                or kind not in ("plain", "causal", "bias")
                or dform != "bk"
                or schedule.u2
                not in {"prep": ("",), "dkdv": ("", "dk", "dv"), "dq": ("", "dq")}[
                    kernel
                ]
                or schedule.key() != key
            ):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"invalid gfx1250 backward schedule {key!r}") from exc
        return schedule


def _rows(op: str) -> list[tuple[Instance, Schedule]]:
    return [(row, Schedule.from_row(row)) for row in instances_for(op, env.TARGET)]


_GENERATOR_INPUTS = (
    "__init__.py",
    "_codeobject.py",
    "_extract_hsaco.py",
    "_gfx1250_codeobject.py",
    "_gfx1250_env.py",
    "_gfx1250_parallel.py",
    "_manifest.py",
    "_sdpa_bwd_cdna_build.py",  # shared kernarg signature and trace-argument helpers
    "gen_sdpa_bwd_decode.py",
    "gen_sdpa_bwd_tailzero.py",  # shared tailzero argument records
    "gen_sdpa_gfx1250_bwd.py",
)
_SHARED_KERNEL_INPUTS = (
    "__init__.py",
    "attention_bwd_cdna/__init__.py",
    "attention_bwd_cdna/flyc_polyfill.py",
    "attention_bwd_cdna/fmha_bwd_tailzero_addressing.py",
    "attention_bwd_cdna/fmha_common_gfx1201.py",
    "attention_bwd_rdna/__init__.py",
    "attention_bwd_rdna/flyc_polyfill.py",
    # Only neutral movement, rounding, LDS reduction and Philox helpers are used.
    "attention_bwd_rdna/fmha_common_gfx11.py",
    "attention_rdna4/__init__.py",
    "attention_rdna4/flyc_polyfill.py",
    "attention_rdna4/fmha_common_gfx1201.py",
    "attention_rdna4/philox.py",
    "attention_gfx1250_prefill/__init__.py",
    "attention_gfx1250_prefill/buffer_ops.py",
    "attention_gfx1250_prefill/fmha_buffer_managers.py",
    "attention_gfx1250_prefill/kernels_common.py",
    "common/__init__.py",
    "common/buffer_ops.py",
    "common/kernels_common.py",
    "common/mem_ops.py",
)


def cohort_digest(op: str) -> str:
    """Hash the concrete rows and inputs without the generic kernel catalog."""
    if op not in OPS:
        raise ValueError(f"not a concrete split backward op: {op!r}")
    kernels = env.KERNELS_SRC_DIR / "kernels"
    root = kernels / "attention_bwd_gfx1250"
    if not root.is_dir():
        raise GeneratorError(f"missing concrete backward kernels: {root}")
    paths = (
        *(FLYDSL_DIR / "generators" / name for name in _GENERATOR_INPUTS),
        *(kernels / name for name in _SHARED_KERNEL_INPUTS),
        *(
            p
            for p in root.rglob("*")
            if p.suffix in (".py", ".json", ".hip") and p.is_file()
        ),
    )
    digest = hashlib.sha256(f"{env.TARGET}\0{op}\0".encode())
    for path in sorted(paths):
        digest.update(path.relative_to(FLYDSL_DIR).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    rows = [row.to_record() | {"schedule_spec": spec.key()} for row, spec in _rows(op)]
    digest.update(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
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
    if kind in RUNTIME_SPLIT_MERGES:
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
            "width",
            "splits",
        )
        signature = tuple(
            ("global_buffer" if i < 4 else "by_value", 8, i * 8) for i in range(10)
        ) + (
            ("by_value", 4, 80),
            ("by_value", 4, 84),
            ("by_value", 4, 88),
            ("by_value", 4, 92),
        )
        # 96 explicit bytes + 256-byte COV5 hidden kernarg block for gridDim.y.
        return signature, 352, arg_records(names, signature)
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
            if knobs.get("bwd_policy") in GFX1250_BWD_D64_MQA_SPLITS
            or (
                knobs.get("bwd_policy")
                in (GFX1250_BWD_SPLIT_Q_POLICY, GFX1250_BWD_SPLIT_Q_F16_POLICY)
                and knobs.get("head_dim") == 64
            )
            else 256
        )
    if kind in ("dkdv", "dq"):
        threads = knobs.get("block_threads")
        if knobs.get("bwd_policy") in TUNED_FP32_WMMA:
            policy_id = knobs.get("bwd_policy")
            allowed_threads = (
                128
                if kind == "dq"
                and knobs["head_dim"] == 64
                and policy_id in GFX1250_BWD_FP32_BIAS_WMMA
                else (32 if kind == "dq" and knobs["head_dim"] == 64 else 64)
            )
            if threads != allowed_threads:
                raise GeneratorError(
                    f"{kind}: invalid FP32 WMMA block size {threads!r}"
                )
            return allowed_threads
        allowed = (
            (64,)
            if knobs.get("bwd_policy")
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


# Pre-existing VGPR spills in shipped gfx1250 backward schedules; every other instance must be 0.
_ALLOWED_VGPR_SPILLS: dict[str, int] = {
    "sdpa_bwd_dkdv_fp32_d192_causal0_bias1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 12,
    "sdpa_bwd_dkdv_fp32_d192_causal1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 18,
    "sdpa_bwd_dkdv_fp32_d192_causal0_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 10,
    "sdpa_bwd_dkdv_fp32_d224_causal0_bias1_dropout1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 8,
    "sdpa_bwd_dkdv_fp32_d224_causal1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 17,
    "sdpa_bwd_dkdv_fp32_d224_causal0_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 10,
    "sdpa_bwd_dkdv_fp32_d256_causal0_bias1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 20,
    "sdpa_bwd_dkdv_fp32_d256_causal0_bias1_dropout1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 22,
    "sdpa_bwd_dkdv_fp32_d256_causal1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 18,
    "sdpa_bwd_dkdv_fp32_d256_causal1_dropout1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 4,
    "sdpa_bwd_dkdv_fp32_d256_causal0_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 18,
    "sdpa_bwd_dkdv_fp32_d256_causal0_dropout1_pad1_flg1_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 6,
    "sdpa_bwd_dkdv_bf16_d512_causal1_pad1_fl384_dfbk_nw16_bq16_bt512_block_kv64_gridkvblocks_by_kheads_by_seqs": 69,
    "sdpa_bwd_dkdv_bf16_d512_causal0_pad1_fl384_dfbk_nw16_bq16_bt512_block_kv64_gridkvblocks_by_kheads_by_seqs": 76,
    "sdpa_bwd_dkdv_f16_d512_causal1_pad1_fl384_dfbk_nw16_bq16_bt512_block_kv64_gridkvblocks_by_kheads_by_seqs": 76,
    "sdpa_bwd_dkdv_f16_d512_causal0_pad1_fl384_dfbk_nw16_bq16_bt512_block_kv64_gridkvblocks_by_kheads_by_seqs": 75,
    "sdpa_bwd_dkdv_fp32_d512_causal1_pad1_fl256_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 439,
    "sdpa_bwd_dkdv_fp32_d512_causal0_pad1_fl256_dfbk_nw8_bq32_bt256_block_kv16_gridkvblocks_by_kheads_by_seqs": 438,
    "sdpa_bwd_dkdv_fp32_d256_causal1_pad1_flg1_dfbk_nw2_bq32_bt64_block_kv32_gridkvblocks_by_kheads_by_seqs_bwd_policy1113": 567,
    "sdpa_bwd_dq_bf16_d224_causal0_bias1_dropout1_pad1_flg1_dfbk_nw16_bm128_bn16_wpe2_sdb1_bt512_bias_stage_resolveddirect_gridqheads_by_qblocks_by_seqs": 2,
    "sdpa_bwd_dq_f16_d224_causal0_bias1_dropout1_pad1_flg1_dfbk_nw16_bm128_bn16_wpe2_sdb1_bt512_bias_stage_resolveddirect_gridqheads_by_qblocks_by_seqs": 3,
    "sdpa_bwd_dq_fp32_d192_causal0_bias1_pad1_flg1_dfbk_nw4_bm16_bn16_sdb1_bt128_bias_stage_resolveddirect_gridqheads_by_qblocks_by_seqs": 37,
    "sdpa_bwd_dq_fp32_d192_causal1_pad1_flg1_dfbk_nw4_bm16_bn16_bt128_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 20,
    "sdpa_bwd_dq_fp32_d224_causal0_bias1_pad1_flg1_dfbk_nw8_bm16_bn16_sdb1_bt256_bias_stage_resolveddirect_gridqheads_by_qblocks_by_seqs": 2,
    "sdpa_bwd_dq_fp32_d256_causal0_bias1_pad1_flg1_dfbk_nw8_bm16_bn16_sdb1_bt256_bias_stage_resolveddirect_gridqheads_by_qblocks_by_seqs": 37,
    "sdpa_bwd_dq_fp32_d256_causal1_pad1_flg1_dfbk_nw8_bm16_bn16_bt256_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 19,
    "sdpa_bwd_dq_fp32_d256_causal0_pad1_flg1_dfbk_nw8_bm16_bn16_bt256_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 15,
    "sdpa_bwd_dq_bf16_d512_causal1_pad1_fl384_dfbk_nw16_bm64_bn16_wpe2_bt512_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 27,
    "sdpa_bwd_dq_bf16_d512_causal0_pad1_fl384_dfbk_nw16_bm64_bn16_wpe2_bt512_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 12,
    "sdpa_bwd_dq_f16_d512_causal1_pad1_fl384_dfbk_nw16_bm64_bn16_wpe2_bt512_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 25,
    "sdpa_bwd_dq_f16_d512_causal0_pad1_fl384_dfbk_nw16_bm64_bn16_wpe2_bt512_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 18,
    "sdpa_bwd_dq_fp32_d512_causal1_pad1_fl256_dfbk_nw8_bm16_bn16_bt256_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 56,
    "sdpa_bwd_dq_fp32_d512_causal0_pad1_fl256_dfbk_nw8_bm16_bn16_bt256_bias_stage_resolvedna_gridqheads_by_qblocks_by_seqs": 53,
}


def verify_record(
    kind: str, record: dict, blob: bytes, described: dict, where: str
) -> None:
    """Check every slot or companion against the native dispatch wire contract."""
    policy = record.get("knobs", {}).get("bwd_policy")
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
        expected_symbol = U2_SYMBOLS[kind]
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
    grid = GFX1250_BWD_GRIDS.get(
        "dv" if record.get("knobs", {}).get("u2") == "dv" else kind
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
    spills = described.get("vgpr_spill_count") or 0
    allowed = _ALLOWED_VGPR_SPILLS.get(record.get("name", ""), 0)
    if spills > allowed:
        raise GeneratorError(f"{where}: {spills} VGPRs spilled; allowed {allowed}")


def _launcher(
    kind: str,
    dtype: str,
    spec: Schedule | None = None,
    *,
    transpose_load=False,
    split_kv=False,
    policy=0,
    late_kv_load=False,
    fp16_ring=False,
):
    if kind in ("tailzero", "tailzero_hv"):
        from kernels.attention_bwd_gfx1250 import fmha_bwd_tailzero_gfx1250 as mod

        build = mod.build_tailzero_hv if kind == "tailzero_hv" else mod.build_tailzero
        return build(dtype), {}, None
    if kind == "dbias_reduce":
        from kernels.attention_bwd_gfx1250 import fmha_bwd_dbias_reduce_gfx1250 as mod

        return mod.build_dbias_reduce(dtype), {}, None

    from kernels.attention_bwd_gfx1250 import tuning

    tile = spec.tile
    mixed_dq = policy == GFX1250_BWD_D192_MIXED_DQ_POLICY
    meta = tuning.Meta(
        dtype=dtype,
        tile=tile,
        cls=spec.cls,
        dropout=spec.dropout,
        padded=0 if mixed_dq else spec.padded,
        hdim_qk=tile,
        hdim_vo=spec.hdv,
    )
    if kind == "prep":
        from kernels.attention_bwd_gfx1250 import fmha_bwd_prep_gfx1250 as mod

        return mod.build_prep(dtype, tile, bool(meta.padded)), {}, None

    if dtype == "fp32":
        from kernels.attention_bwd_gfx1250 import (
            fmha_bwd_dkdv_f32_gfx1250,
            fmha_bwd_dq_f32_gfx1250,
        )
        from kernels.attention_bwd_gfx1250._schedule import (
            resolve_f32_dkdv,
            resolve_f32_dq,
        )

        if kind == "dkdv":
            mod = fmha_bwd_dkdv_f32_gfx1250
            builder = mod.build_fmha_bwd_dkdv_f32_gfx1250_module_primary
            knobs = resolve_f32_dkdv(
                tile,
                num_waves=spec.num_waves,
                block_q=spec.block_q,
                block_kv=spec.block_kv,
            )
        else:
            mod = fmha_bwd_dq_f32_gfx1250
            builder = mod.build_fmha_bwd_dq_f32_gfx1250_module_primary
            knobs = resolve_f32_dq(
                tile,
                num_waves=spec.num_waves,
                block_m=spec.block_m,
                block_n=spec.block_n,
                store_db=spec.store_db == 1,
                waves_per_eu=max(0, spec.waves_per_eu),
            )
        tuned = TUNED_FP32_WMMA.get(policy)
        runtime = policy in GFX1250_BWD_FP32_RUNTIME_WMMA
        fp32_bias = policy in GFX1250_BWD_FP32_BIAS_WMMA
        fp32_wmma = policy in FP32_WMMA_POLICIES
        options = {}
        if tuned:
            options = dict(
                wmma_tail=runtime or fp32_bias or tuned == 256,
                wmma_channel_splits=(
                    4
                    if tuned == 256
                    else (2 if fp32_bias and kind == "dkdv" and tuned == 128 else 1)
                ),
                wmma_pair_read=True,
            )
            if kind == "dkdv":
                options.update(
                    wmma_tdm=(not runtime and tuned in (64, 128)) or fp32_bias,
                    wmma_head_split=(not runtime and tuned == 256) or fp32_bias,
                    wmma_query_rows=16 if tuned != 32 else 0,
                )
        return (
            builder(
                meta,
                knobs,
                fp32_wmma=fp32_wmma,
                wmma_runtime_seq=runtime
                or fp32_bias
                or policy in (1010, 1011, 1012)
                or tuned in (32, 64, 256),
                **options,
            ),
            abi._hints_of(mod, spec),
            knobs,
        )

    from kernels.attention_bwd_gfx1250 import fmha_bwd_dkdv_gfx1250, fmha_bwd_dq_gfx1250

    ring_tdm = policy in (
        GFX1250_BWD_D128_TDM_RING_POLICY,
        GFX1250_BWD_LONG_PLAIN_D128_RING_POLICY,
    )
    relay = ring_tdm or policy in (
        13,
        15,
        17,
        18,
        GFX1250_BWD_FP16_D64_RELAY_POLICY,
    )
    dq_tdm = policy in (GFX1250_BWD_D64_DQ_TDM_POLICY, GFX1250_BWD_D128_DQ_TDM_POLICY)
    paired_tdm = policy in (
        GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY,
        GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
        GFX1250_BWD_D32_PAIRED_TDM_POLICY,
    )
    features = dict(
        num_waves=spec.num_waves,
        rne=spec.rne == 1,
        bias_f32=spec.bias_f32 == 1,
        u2=spec.u2,
        transpose_load=transpose_load,
        length_mask=policy in LENGTH_MASK_POLICIES and meta.cls != "bias",
        plain_bf16_transpose=policy == GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
        exact_bias_transpose=policy == GFX1250_BWD_EXACT_BIAS_POLICY
        or (
            policy in (GFX1250_BWD_SPLIT_Q_POLICY, GFX1250_BWD_SPLIT_Q_F16_POLICY)
            and meta.cls == "bias"
        ),
    )
    if kind == "dkdv":
        mod = fmha_bwd_dkdv_gfx1250
        builder = mod.build_fmha_bwd_dkdv_gfx1250_module_primary
        wide_transpose = policy in (
            8,
            19,
            GFX1250_BWD_D256_DKDV_Q16_POLICY,
            GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
            GFX1250_BWD_BF16_D256_MQA_DKDV_POLICY,
        )
        source = (
            "derived"
            if transpose_load
            or wide_transpose
            or policy in D256_MQA_POLICIES
            or policy == 6005
            else "tile"
        )
        knobs = tuning.bwd_dkdv_knobs(
            meta,
            block_q=spec.block_q,
            block_kv=spec.block_kv,
            transposed_source=source,
            wide_transpose=wide_transpose,
            score_relay=relay or policy == GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
            paired_tdm=paired_tdm,
            tdm_transport=policy == GFX1250_BWD_BF16_D64_TDM_POLICY,
            **features,
        )
    else:
        mod = fmha_bwd_dq_gfx1250
        builder = mod.build_fmha_bwd_dq_gfx1250_module_primary
        knobs = tuning.bwd_dq_knobs(
            meta,
            block_m=spec.block_m,
            block_n=spec.block_n,
            store_db=spec.store_db == 1,
            waves_per_eu=spec.waves_per_eu,
            single_shard=relay
            or dq_tdm
            or policy == GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
            mixed_width=mixed_dq,
            **features,
        )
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
            transport="sync" if meta.cls == "causal" else "tdm",
            mixed_width=True,
        )
    elif policy in (5, 16, GFX1250_BWD_D256_DQ_WIDE_POLICY):
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True)
    elif policy == GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY:
        launch = builder(
            meta, knobs, runtime_axes=(), score_relay=True, paired_score_relay=True
        )
    elif policy in (13, 15, 17, 18):
        if kind == "dkdv":
            launch = builder(
                meta,
                knobs,
                runtime_axes=(),
                score_relay=True,
                paired_score_relay=policy in (17, 18),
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
        if policy in (GFX1250_BWD_SPLIT_Q_POLICY, GFX1250_BWD_SPLIT_Q_F16_POLICY):
            split_options = dict(
                split_count=GFX1250_BWD_SPLIT_Q_SPLITS,
                write_full_partials=True,
            )
        launch = builder(meta, knobs, runtime_axes=(), split_kv=True, **split_options)
    elif late_kv_load:
        # This load order preserves the qualified D128 device schedule.
        launch = builder(meta, knobs, runtime_axes=(), preload_kv=False)
    else:
        launch = builder(meta, knobs, runtime_axes=())
    hints = abi._hints_of(mod, spec)
    # Scoped LLVM options for non-pinned FlyDSL-bundled-LLVM BWD policies only
    # (never alter uses_pinned_codegen or un-tuned fallback/bias/dropout/padded policies).
    _DKDV_TUNED_POLICIES = {
        ("bf16", 64, "plain", 35),
        ("bf16", 128, "plain", 56),
        ("bf16", 128, "causal", 56),
        ("bf16", 256, "plain", 51),
        ("bf16", 256, "causal", 36),
        ("f16", 64, "plain", 31),
        ("f16", 64, "causal", 31),
        ("f16", 128, "plain", 5013),
        ("f16", 128, "causal", 59),
        ("f16", 256, "plain", 30),
        ("f16", 256, "causal", 47),
        ("bf16", 64, "bias", GFX1250_BWD_EXACT_BIAS_POLICY),
        ("bf16", 128, "bias", GFX1250_BWD_EXACT_BIAS_POLICY),
        ("f16", 64, "bias", GFX1250_BWD_EXACT_BIAS_POLICY),
        ("f16", 128, "bias", GFX1250_BWD_EXACT_BIAS_POLICY),
        ("bf16", 64, "bias", GFX1250_BWD_SPLIT_Q_POLICY),
        ("bf16", 128, "bias", GFX1250_BWD_SPLIT_Q_POLICY),
        ("f16", 64, "bias", GFX1250_BWD_SPLIT_Q_F16_POLICY),
        ("f16", 128, "bias", GFX1250_BWD_SPLIT_Q_F16_POLICY),
    }
    _DQ_TUNED_POLICIES = {
        ("bf16", 64, "plain", 46): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": True,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("bf16", 64, "causal", 5028): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": True,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("bf16", 128, "plain", 62): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": False,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("bf16", 128, "causal", 56): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": True,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("bf16", 256, "plain", 52): {
            "enable-post-misched": False,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": False,
            "amdgpu-expert-scheduling-mode": True,
            "amdgpu-kernarg-preload-count": 8,
        },
        ("bf16", 256, "causal", 26): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": True,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("f16", 128, "plain", 5002): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": True,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("f16", 128, "causal", 5001): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": False,
            "amdgpu-expert-scheduling-mode": True,
        },
        ("f16", 256, "causal", 50): {
            "enable-post-misched": True,
            "lsr-drop-solution": False,
            "amdgpu-use-amdgpu-trackers": False,
            "amdgpu-expert-scheduling-mode": True,
        },
    }
    if policy in (5, GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY):
        hints = hints | {
            "llvm_options": hints["llvm_options"]
            | {"amdgpu-use-amdgpu-trackers": False}
        }
    elif (
        kind == "dkdv"
        and not meta.dropout
        and not meta.padded
        and (dtype, meta.tile, meta.cls, policy) in _DKDV_TUNED_POLICIES
    ):
        hints = hints | {
            "llvm_options": {
                "enable-post-misched": False,
                "lsr-drop-solution": False,
                "amdgpu-use-amdgpu-trackers": False,
                "amdgpu-expert-scheduling-mode": True,
                "amdgpu-kernarg-preload-count": 8,
            }
        }
    elif (
        kind == "dq"
        and not meta.dropout
        and not meta.padded
        and (dtype, meta.tile, meta.cls, policy) in _DQ_TUNED_POLICIES
    ):
        hints = hints | {
            "llvm_options": _DQ_TUNED_POLICIES[(dtype, meta.tile, meta.cls, policy)]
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
                *(
                    [
                        "-DHIPDNN_BWD_RUNTIME_SPLIT_MERGE",
                        *(
                            ["-DHIPDNN_BWD_RUNTIME_FP16_MERGE"]
                            if _merge_dtype(kind) == "f16"
                            else (
                                ["-DHIPDNN_BWD_RUNTIME_FP32_MERGE"]
                                if _merge_dtype(kind) == "fp32"
                                else []
                            )
                        ),
                    ]
                    if kind in RUNTIME_SPLIT_MERGES
                    else [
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
                    ]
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
    _, size, args = _expected_arguments(kind)
    symbol = _SYMBOLS[kind]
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
    policy = knobs.get("bwd_policy")
    policy = GFX1250_BWD_FP16_D128_RING_DONORS.get(policy, policy)
    # The causal mixed-width producer regresses with FlyDSL 0.6's bundled codegen.
    if kind == "dkdv" and policy == 5:
        return knobs.get("causal") == 1
    if policy in (
        GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
        GFX1250_BWD_EXACT_BIAS_POLICY,
        GFX1250_BWD_D256_PINNED_PRODUCER_POLICY,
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


def _compile_with_pinned_codegen(jit, args, sdk: Path, llvm_options: dict) -> bytes:
    """Lower with FlyDSL, then compile the device IR with the qualified AMD clang."""
    import flydsl.compiler as flyc

    with tempfile.TemporaryDirectory(prefix="flydsl-bwd-pinned-") as scratch:
        dump = Path(scratch)
        updates = {"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(dump)}
        previous = {key: os.environ.get(key) for key in updates}
        os.environ.update(updates)
        try:
            flyc.compile(jit, *args, compile_only=True)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return _compile_device_ir(dump, sdk, llvm_options)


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
                or kind in RUNTIME_SPLIT_MERGES
                else None
            ),
        )
    import flydsl.compiler as flyc
    from flydsl.compiler.jit_function import JitFunction
    from flydsl.compiler.kernel_function import CompilationContext

    policy = spec.policy if spec else 0
    fp16_ring = policy in GFX1250_BWD_FP16_D128_RING_DONORS
    policy = GFX1250_BWD_FP16_D128_RING_DONORS.get(policy, policy)
    split_kv = policy in SPLIT_PRODUCER_POLICIES
    label = instance.name if instance else f"{kind},{dtype};arch={env.TARGET}"
    try:
        external = uses_pinned_codegen(kind, instance.knobs if instance else {})
        if external and device_codegen_rocm is None:
            raise GeneratorError("the qualified AMD clang SDK is required")
        launch, hints, tuning = _launcher(
            kind,
            dtype,
            spec,
            transpose_load=policy in (1, 2, 3, 4, 6, 7, 9, 13, 15, 17, 18)
            or policy
            in (
                GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
                GFX1250_BWD_D128_DQ_TDM_POLICY,
                GFX1250_BWD_D128_TDM_RING_POLICY,
                GFX1250_BWD_LONG_PLAIN_D128_RING_POLICY,
                GFX1250_BWD_D128_NARROW_DKDV_POLICY,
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
                GFX1250_BWD_EXACT_BIAS_POLICY,
            )
            or policy in LENGTH_MASK_POLICIES,
            split_kv=split_kv,
            policy=policy,
            late_kv_load=external and kind == "dq",
            fp16_ring=fp16_ring,
        )
        jit = launch if isinstance(launch, JitFunction) else abi._single_jit(launch)
        if tuning is not None:
            geometry = (
                ("num_waves", "block_q", "block_kv")
                if kind == "dkdv"
                else ("num_waves", "block_m", "block_n")
            )
            if any(getattr(tuning, key) != instance.knobs[key] for key in geometry):
                raise GeneratorError(
                    "resolved launch geometry disagrees with the catalog"
                )
        args = abi.synth_compile_args(jit)
        with CompilationContext.compile_hints(hints):
            if external:
                blob = _compile_with_pinned_codegen(
                    jit, args, device_codegen_rocm, hints["llvm_options"]
                )
            else:
                compiled = flyc.compile(jit, *args, compile_only=True)
                blob = hsaco_from_compiled(compiled, label)
        described = describe(blob, label)
        threads = _threads(kind, instance.knobs if instance is not None else {})
        _, size, args = _expected_arguments(
            "c2_producer" if split_kv else kind,
            bool(spec and spec.u2),
        )
        record = instance.to_record() if instance else {"spec": label}
        if instance:
            record.update(
                grid_rule=instance.knobs["grid"],
                build_status="ok",
                schedule_spec=spec.key(),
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
    # These upstream pins identify the forward port, not the standalone gfx1250 backward kernels.
    provenance.pop("aiter_kernels_commit")
    provenance.pop("rdna_source_commit")
    device_codegen = _device_codegen_provenance(device_codegen_rocm)
    digests = {op: cohort_digest(op) for op in OPS}
    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".flydsl-gfx1250-bwd-", dir=out_root.parent
    ) as scratch:
        stage = Path(scratch) / "FlyDSL"
        reference_root = shared_descriptor_root or env.CONTENT_DIR
        models = Path("sdpa_bwd_split_gfx1250") / "heuristics"
        if (reference_root / models).is_dir():
            shutil.copytree(reference_root / models, stage / models)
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
            from ._manifest import refresh_source_md

            refresh_source_md(directory)
        if any(cohort_digest(op) != digests[op] for op in OPS):
            raise GeneratorError("backward sources changed during generation; rerun")
        gen_sdpa_bwd_decode.generate(stage, provenance)
        ref_heuristics = (
            (shared_descriptor_root or env.CONTENT_DIR)
            / "sdpa_bwd_split"
            / "heuristics"
        )
        if ref_heuristics.is_dir():
            shutil.copytree(ref_heuristics, stage / "sdpa_bwd_split" / "heuristics")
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
        # These are the normal production descriptors for the concrete target.
        # Their selector schema and its models do not overlap the generic catalogs.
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
