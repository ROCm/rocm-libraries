# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU: a split-K GEMM selection runs inside its buffers and computes ``A @ B.T``.

When the dispatcher splits K, the kernel adds f32 partial sums from every
K-slice into an f32 workspace, ``4 * M * N`` bytes. Run with a 16-bit C sized
for the result, the kernel writes past that buffer into whatever the device
placed after it, with no HIP error. These tests run the two host paths that
launch dispatcher selections, on a shape the dispatcher splits over K:

* the dispatch binding, ``dispatch_gemm_*(request).bind()``, with a canary
  after every buffer it allocates that must stay untouched, launched twice so
  the checked sum starts from a reset workspace;
* the GEMM sweep's manifest, run by ``rocke.run_manifest`` with verification:
  its timed launches pile their sums up, so the check passes only if the
  runner resets the workspace before the launch it checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rocke.benchmark.gemm.fp16_rcr_sweep import (
    GemmSweepConfig,
    GemmSweepShape,
    compile_variant,
    expand_sweep,
)
from rocke.dispatch import GemmRequest, dispatch_gemm_bf16, dispatch_gemm_fp16
from rocke.helpers.compile import compile_kernel
from rocke.run_manifest import run_manifest
from rocke.runtime.host_buffers import as_u8_buffer
from rocke.tests.arch_marks import COVERED_ARCHES
from rocke.tests.gpu import current_device_arch_in

pytestmark = pytest.mark.gpu

# M=128, N=1024 is a 1 x 8 grid of 128 x 128 tiles, far below the device's
# CU count, so the dispatcher splits K=4096 into slices.
_M, _N, _K = 128, 1024, 4096
_DISPATCH = {"fp16": dispatch_gemm_fp16, "bf16": dispatch_gemm_bf16}
_CANARY = 0xA5
_GUARD_BYTES = 1 << 16


class _GuardedRuntime:
    """The HIP runtime, with a canary of ``_GUARD_BYTES`` after every allocation.

    The canary is what an out-of-bounds write lands on first, so a kernel that
    stays inside the buffers it was given leaves every canary intact.
    """

    def __init__(self, runtime) -> None:
        self._runtime = runtime
        self._guards: list[int] = []

    def alloc(self, nbytes: int) -> int:
        ptr = self._runtime.alloc(nbytes + _GUARD_BYTES)
        self._runtime.memset(ptr + nbytes, _CANARY, _GUARD_BYTES)
        self._guards.append(ptr + nbytes)
        return ptr

    def changed_canary_bytes(self) -> int:
        changed = 0
        for guard in self._guards:
            host = np.empty(_GUARD_BYTES, dtype=np.uint8)
            self._runtime.memcpy_d2h(as_u8_buffer(host), guard, _GUARD_BYTES)
            changed += int(np.count_nonzero(host != _CANARY))
        return changed

    def __getattr__(self, name: str):
        return getattr(self._runtime, name)


@pytest.fixture(scope="module")
def device_arch() -> str:
    return current_device_arch_in(COVERED_ARCHES, subject="split-K GEMM on the GPU")


def _split_selection(dtype: str, arch: str):
    result = _DISPATCH[dtype](GemmRequest(M=_M, N=_N, K=_K, arch=arch, dtype=dtype))
    # A precondition, not the claim: without split-K this runs nothing new
    # (ROCKE_GEMM_SPLIT_K=off in the environment would do it).
    assert result.spec.trait.split_k > 1, f"{arch} {dtype} did not select split-K"
    return result


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_dispatch_binding_stays_in_its_buffers_and_verifies(device_arch, dtype):
    from rocke.runtime.hip_module import Runtime

    result = _split_selection(dtype, device_arch)
    artifact = compile_kernel(result.build(), arch=device_arch)
    runtime = _GuardedRuntime(Runtime())
    module = runtime.load_module(artifact.hsaco)
    binding = result.bind(verify=True)
    ptrs: tuple[int, ...] = ()
    try:
        args, ptrs = binding.make_args(runtime)
        function = module.get_function(artifact.kernel_name)
        for _ in range(2):
            binding.launch(runtime, function, args, ptrs)
        runtime.sync()
        assert runtime.changed_canary_bytes() == 0
        _max_abs_diff, bad, total = binding.check(runtime, ptrs)
        assert (bad, total) == (0, _M * _N)
    finally:
        for ptr in ptrs:
            runtime.free(ptr)
        module.unload()


def test_sweep_manifest_runs_split_k_and_verifies(device_arch, tmp_path: Path):
    plan = expand_sweep(
        GemmSweepConfig(
            arch=device_arch,
            shapes=(GemmSweepShape(_M, _N, _K, "split-k", verify=True),),
        )
    )
    variant = next((v for v in plan.variants if v.spec["trait"]["split_k"] > 1), None)
    assert variant is not None, f"no {device_arch} sweep variant selects split-K"
    record = compile_variant(variant, tmp_path, warmup_iters=1, timed_iters=2)
    assert record.ok, record.error
    summary = run_manifest(Path(record.manifest_path), verify=True)
    assert (summary.bad_count, summary.total) == (0, _M * _N)
