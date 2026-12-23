# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Torch-free host runner of the MLA decode family, on ``rocke.runtime``.

Takes numpy inputs, builds the host plan (:func:`dispatch.mla.mla_decode_plan`),
compiles the arch main kernel and the merge kernel with the loaded compiler,
uploads the buffers, launches main (+ merge when the plan splits) and returns
``out`` / ``lse`` decoded to fp32. Every GPU test of the family goes through it.

The output, LSE and partial buffers are filled with 0xFF bytes (NaN as bf16 and as
f32) before the launch, so a value the kernels forgot to write shows up as NaN, and
an empty split whose partial a kernel did write wrongly (not ``part_lse = -inf``)
poisons the merge.

Inputs follow :func:`builders.mla.ref_mla_decode.make_decode_problem`: ``q``
``[B, H, 576]`` and the pool ``kv`` ``[rows, row_stride]`` as fp32 holding
bf16-representable values (encoded to bf16 on upload), ``kv_indptr`` /
``kv_indices`` int32.
"""

from __future__ import annotations

import ctypes
import importlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rocke.helpers.compile import compile_kernel
from rocke.runtime.hip_module import Runtime, get_device_arch
from rocke.runtime.launcher import KernelLauncher, LaunchConfig

from builders.mla.ref_mla_decode import bf16_decode, bf16_encode
from dispatch.mla.decode import (
    MlaDecodePlan,
    check_launch,
    device_num_cus,
    mla_decode_plan,
)
from kernels.mla._mla_decode_common import QK_DIM, V_DIM, MlaDecodeSpec
from kernels.mla.mla_decode_merge import (
    build_mla_decode_merge,
    mla_decode_merge_block,
    mla_decode_merge_grid,
)

__all__ = [
    "DecodeOutput",
    "DeviceBuffers",
    "device_arch",
    "main_kernel_builder",
    "run_mla_decode",
    "run_mla_decode_merge",
]

_POISON = 0xFF


def device_arch() -> str | None:
    """The arch of device 0, or ``None`` without a HIP device."""
    try:
        return get_device_arch()
    except Exception:  # noqa: BLE001 -- no HIP runtime / device: callers skip
        return None


def main_kernel_builder(arch: str):
    """``build_mla_decode_fwd_<arch>`` from ``kernels.mla.mla_decode_<arch>``."""
    mod = importlib.import_module(f"kernels.mla.mla_decode_{arch}")
    return getattr(mod, f"build_mla_decode_fwd_{arch}")


@lru_cache(maxsize=None)
def _main_launcher(spec: MlaDecodeSpec) -> KernelLauncher:
    # the arch builder refuses a spec the loaded compiler cannot compile
    art = compile_kernel(
        main_kernel_builder(spec.arch)(spec), arch=spec.arch, capture_ir_text=False
    )
    return KernelLauncher.from_artifact(art)


@lru_cache(maxsize=None)
def _merge_launcher(
    arch: str,
    num_heads: int,
    route: str,
    slot_waves: int,
    block_n: int | None,
    partial_dtype: str = "f32",
) -> KernelLauncher:
    kernel = build_mla_decode_merge(
        arch,
        num_heads,
        route,
        slot_waves=slot_waves,
        block_n=block_n,
        partial_dtype=partial_dtype,
    )
    return KernelLauncher.from_artifact(
        compile_kernel(kernel, arch=arch, capture_ir_text=False)
    )


class DeviceBuffers:
    """Device allocations of one run, freed on exit."""

    def __init__(self) -> None:
        self.rt = Runtime()
        self._ptrs: list[int] = []

    def __enter__(self) -> "DeviceBuffers":
        return self

    def __exit__(self, *exc) -> None:
        for p in self._ptrs:
            self.rt.free(p)
        self._ptrs.clear()

    def empty(self, nbytes: int, fill: int | None = _POISON) -> int:
        """``nbytes`` of device memory (at least 16), filled with byte ``fill`` unless ``None``."""
        n = max(16, int(nbytes))
        ptr = self.rt.alloc(n)
        self._ptrs.append(ptr)
        if fill is not None:
            self.rt.memset(ptr, fill, n)
        return ptr

    def upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        ptr = self.empty(arr.nbytes, fill=None)
        if arr.nbytes:
            buf = (ctypes.c_uint8 * arr.nbytes).from_buffer_copy(
                arr.view(np.uint8).reshape(-1)
            )
            self.rt.memcpy_h2d(ptr, buf, arr.nbytes)
        return ptr

    def download(self, ptr: int, shape: tuple[int, ...], dtype) -> np.ndarray:
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        raw = (ctypes.c_uint8 * max(1, nbytes))()
        self.rt.memcpy_d2h(raw, ptr, nbytes)
        return np.frombuffer(bytes(raw)[:nbytes], dtype=dtype).reshape(shape).copy()


@dataclass
class DecodeOutput:
    """Result of one decode launch: fp32 ``out`` / ``lse``, the plan, optionally the partials."""

    out: np.ndarray  # [B, H, 512]
    lse: np.ndarray  # [B, H]
    plan: MlaDecodePlan
    part_o: np.ndarray | None = None  # [slots, H, 512], fp32 (bf16 partials decoded)
    part_lse: np.ndarray | None = None  # [slots, H]


def run_mla_decode(
    arch: str,
    q: np.ndarray,
    kv: np.ndarray,
    kv_indptr: np.ndarray,
    kv_indices: np.ndarray,
    sm_scale: float,
    *,
    route: str = "auto",
    spec: MlaDecodeSpec | None = None,
    num_splits: int | None = None,
    num_cus: int = 0,
    plan: MlaDecodePlan | None = None,
    keep_partials: bool = False,
) -> DecodeOutput:
    """Plan, compile, launch main (+ merge) and return the fp32 result.

    ``plan`` (or ``route`` / ``spec`` / ``num_splits``) overrides the host plan rule, so a test
    can force a route, a split count (more splits than tiles, ``S = 1``) or a spec variant. The
    plan sees the batch's real mean row length (``route="auto"`` picks the faster route with it).
    """
    B, H = int(q.shape[0]), int(q.shape[1])
    if q.shape[2] != QK_DIM:
        raise ValueError(f"q is [B, H, {QK_DIM}], got {q.shape}")
    row_stride = int(kv.shape[1])
    check_launch(arch, int(kv.shape[0]), row_stride, float(sm_scale))
    lens = np.diff(kv_indptr.astype(np.int64))
    max_len = int(lens.max()) if lens.size else 0
    if plan is None:
        plan = mla_decode_plan(
            arch,
            H,
            B,
            max_len,
            device_num_cus(arch, num_cus),
            route,
            spec=spec,
            num_splits=num_splits,
            mean_len=float(lens.mean()) if lens.size else None,
        )
    ws = plan.workspace
    with DeviceBuffers() as dev:
        d_q = dev.upload(bf16_encode(q))
        d_kv = dev.upload(bf16_encode(kv))
        d_indptr = dev.upload(np.asarray(kv_indptr, dtype=np.int32))
        d_indices = dev.upload(np.asarray(kv_indices, dtype=np.int32))
        d_out = dev.empty(B * H * V_DIM * 2)
        d_lse = dev.empty(B * H * 4)
        d_part_o = dev.empty(ws["part_o"])
        d_part_lse = dev.empty(ws["part_lse"])
        main = _main_launcher(plan.spec)
        main(
            {
                "q": d_q,
                "kv": d_kv,
                "kv_indptr": d_indptr,
                "kv_indices": d_indices,
                "out": d_out,
                "lse": d_lse,
                "part_o": d_part_o,
                "part_lse": d_part_lse,
                "sm_scale": float(sm_scale),
                "kv_row_stride": row_stride,
                "num_batches": B,
                "num_splits": plan.num_splits,
            },
            config=LaunchConfig(grid=plan.main_grid, block=plan.main_block),
        )
        if plan.merge:
            merge = _merge_launcher(
                arch,
                H,
                plan.route,
                plan.merge_slot_waves,
                plan.spec.bn(),
                plan.spec.partial_dtype,
            )
            merge(
                {
                    "part_o": d_part_o,
                    "part_lse": d_part_lse,
                    "kv_indptr": d_indptr,
                    "out": d_out,
                    "lse": d_lse,
                    "num_batches": B,
                    "num_splits": plan.num_splits,
                },
                config=LaunchConfig(grid=plan.merge_grid, block=plan.merge_block),
            )
        out = bf16_decode(dev.download(d_out, (B, H, V_DIM), np.uint16))
        lse = dev.download(d_lse, (B, H), np.float32)
        res = DecodeOutput(out=out, lse=lse, plan=plan)
        if keep_partials and plan.num_slots:
            if plan.spec.partial_dtype == "bf16":
                res.part_o = bf16_decode(
                    dev.download(d_part_o, (plan.num_slots, H, V_DIM), np.uint16)
                )
            else:
                res.part_o = dev.download(
                    d_part_o, (plan.num_slots, H, V_DIM), np.float32
                )
            res.part_lse = dev.download(d_part_lse, (plan.num_slots, H), np.float32)
    return res


def run_mla_decode_merge(
    arch: str,
    part_o: np.ndarray,
    part_lse: np.ndarray,
    num_batches: int,
    num_splits: int,
    *,
    kv_indptr: np.ndarray | None = None,
    route: str = "split",
    slot_waves: int = 4,
    block_n: int | None = None,
    partial_dtype: str = "f32",
) -> tuple[np.ndarray, np.ndarray]:
    """Run the merge kernel alone on host partials; returns fp32 ``(out, lse)``.

    ``part_o`` ``[slots, H, 512]`` and ``part_lse`` ``[slots, H]`` are uploaded as
    given (a NaN ``part_o`` row under ``part_lse = -inf`` must not matter; with
    ``partial_dtype="bf16"`` ``part_o`` is rounded to bf16 on upload);
    ``kv_indptr`` and ``block_n`` are only used by route streamk, where
    ``num_splits`` is ``P`` and rows the main kernel writes directly are left NaN.
    """
    H = int(part_o.shape[1])
    if kv_indptr is None:
        kv_indptr = np.zeros(num_batches + 1, dtype=np.int32)
    with DeviceBuffers() as dev:
        part_o = np.asarray(part_o, dtype=np.float32)
        d_part_o = dev.upload(
            bf16_encode(part_o) if partial_dtype == "bf16" else part_o
        )
        d_part_lse = dev.upload(np.asarray(part_lse, dtype=np.float32))
        d_indptr = dev.upload(np.asarray(kv_indptr, dtype=np.int32))
        d_out = dev.empty(num_batches * H * V_DIM * 2)
        d_lse = dev.empty(num_batches * H * 4)
        _merge_launcher(arch, H, route, slot_waves, block_n, partial_dtype)(
            {
                "part_o": d_part_o,
                "part_lse": d_part_lse,
                "kv_indptr": d_indptr,
                "out": d_out,
                "lse": d_lse,
                "num_batches": num_batches,
                "num_splits": num_splits,
            },
            config=LaunchConfig(
                grid=mla_decode_merge_grid(H, num_batches),
                block=mla_decode_merge_block(slot_waves),
            ),
        )
        out = bf16_decode(dev.download(d_out, (num_batches, H, V_DIM), np.uint16))
        lse = dev.download(d_lse, (num_batches, H), np.float32)
    return out, lse
