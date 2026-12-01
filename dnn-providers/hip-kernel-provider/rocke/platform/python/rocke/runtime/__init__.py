# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""HSACO compilation + HIP module load + kernel launch.

`rocke.runtime` is the bottom of the DSL stack: it owns the pipeline
that turns AMDGPU LLVM IR text into a running kernel.

Layered modules (bottom-up). The first five run torch-free -- the
hip-only core; ``torch_interop`` and ``launcher`` are the torch-aware
edge:

  - ``runtime_coexistence`` : which ROCm runtime we bind to, and whose
                      (torch-bundled vs a system ROCm install). Shared
                      library resolution used by both ``comgr`` and
                      ``hip_module``.

  - ``_ctypes_bind``: the lazy ctypes function binder (`_LazyFn`) shared
                      by ``comgr`` and ``hip_module``.

  - ``comgr``       : ctypes wrapper over `libamd_comgr.so`. Implements
                      `LLVM IR (text) -> BC -> relocatable ELF -> HSA
                      executable`. Provides `build_hsaco_from_llvm_ir`.

  - ``code_object`` : code-object facade over COMGR, plus the direct Rust
                      gfx1151 GEMM compiler that uses no LLVM.

  - ``compiler_options``: the measured table of which ``-mllvm`` options
                      each LLVM major accepts. A compile that needs one the
                      loaded compiler refuses raises
                      `CompilerOptionNotAccepted`.

  - ``hip_module``  : ctypes wrapper over `libamdhip64.so`. Bare
                      minimum for `hipModuleLoadData`,
                      `hipModuleLaunchKernel`, `hipMalloc`,
                      `hipMemcpy{H2D,D2H}`, `hipFree`, `hipEvent*`.
                      Owns ``Runtime._pending_args``, the per-stream
                      keep-alive queue that fixes the
                      `HIP_LAUNCH_PARAM_BUFFER_POINTER` arg-buffer
                      lifetime race.

  - ``device_info``  : reads HIP's target ID and ASIC revision, and derives
                      target names for compilation and architecture lookup.

  - ``packing``     : torch-agnostic kernel-arg packing (`pack_args`,
                      `pack_args_kernelparams`) for the AMDGPU kernarg
                      ABI. Used by both the numpy and torch paths.

  - ``contract``    : a kernel's parameter contract -- the facts, pointer
                      alignments and exact workgroup size it states, which
                      a launcher built by `KernelLauncher.from_artifact`
                      checks before each launch
                      (`parameter_contract`, `LaunchRefused`).

  - ``torch_interop``: torch-tensor launch glue -- `resolve_stream`
                      (collapses ``stream=0`` to torch's current stream
                      so the caching allocator sees our launches),
                      `empty_workspace`, `launch_torch_kernel`.

  - ``launcher``    : long-lived launch abstractions (CK Tile / FlyDSL /
                      Triton inspired). The recommended entry point
                      for any new op:

                        * :class:`KernelLauncher`  -- owns one compiled
                          HSACO + loaded HIP module + function entry.
                          Construct once per (problem-shape, dtype),
                          call many times. ``from_artifact`` builds one
                          that checks the kernel's parameter contract.
                        * :func:`first_supported` -- the first launcher
                          whose contract accepts a launch.
                        * :class:`PipelineLauncher` -- N stages on one
                          stream (split-KV attention's seg+reduce,
                          grouped GEMM's k-fixup, ...).
                        * :class:`WorkspacePool` -- long-lived owner of
                          named torch workspace tensors keyed by
                          (shape, dtype, device); replaces ad-hoc
                          ``torch.empty(..., device=q.device)`` per
                          call.
                        * :class:`DeviceMem` -- RAII over
                          ``Runtime.alloc/free`` for numpy / manifest
                          flows that don't have torch.
                        * :func:`time_launches` -- event-based
                          benchmark loop. The only path that should
                          create HIP events; the launchers themselves
                          are event-free so production calls stay
                          overhead-free.
                        * :func:`time_launches_staged` -- one stalled
                          event pair per call (:class:`StallGate`), the
                          way hipDNN's benchmark times a call; for
                          numbers compared against hipDNN or MIOpen.

The previous monolithic ``launch_torch_kernel`` is now a thin
back-compat shim over :class:`KernelLauncher` + :func:`time_launches`;
prefer the launcher primitives directly in new code.

High-level helpers (`rocke.helpers.compile_kernel`,
`rocke.run_manifest`) layer on top of these.

When to drop to the lower-level APIs:
  - Drive an alternate codegen (emit MLIR -> LLVM IR yourself and
    hand the text to ``build_hsaco_from_llvm_ir``).
  - Implement a custom benchmarking harness that doesn't fit
    :func:`time_launches`.
"""

from __future__ import annotations

from .code_object import (
    DIRECT_GFX1151_WMMA_GEMM_SYMBOL,
    CodeObjectCompilerInfo,
    CodeObjectError,
    CodeObjectProcessDied,
    CodeObjectTimings,
    build_direct_gfx1151_wmma_gemm_hsaco,
    build_hsaco_from_llvm_ir,
    build_hsaco_from_llvm_modules,
    compiler_identity,
    loaded_compiler_info,
    resolve_code_object_backend,
)
from .comgr import ComgrError, ComgrProcessDied, ComgrTimings
from .compiler_options import CompilerOptionNotAccepted
from .contract import (
    LaunchRefused,
    LaunchSupport,
    ParameterContract,
    parameter_contract,
)
from .device_info import DeviceInfo, get_device_info
from .hip_module import GpuCheckCaptureRefused, GpuCheckFailed, HipError, Runtime
from .launcher import (
    DeviceMem,
    KernelLauncher,
    LaunchConfig,
    LaunchSummary,
    PipelineLauncher,
    WorkspacePool,
    check_gpu_checks,
    first_supported,
    no_fence,
    release_retained_for_stream,
    synchronize_and_release,
    time_launches,
    wait_stream_and_release,
)
from .packing import pack_args
from .stall_gate import StallGate, StallTimeout, time_launches_staged
from .torch_interop import (
    TorchLaunchSummary,
    empty_workspace,
    launch_torch_kernel,
    resolve_stream,
)

__all__ = [
    "DIRECT_GFX1151_WMMA_GEMM_SYMBOL",
    "CodeObjectCompilerInfo",
    "CodeObjectError",
    "CodeObjectProcessDied",
    "CodeObjectTimings",
    "ComgrError",
    "ComgrProcessDied",
    "ComgrTimings",
    "CompilerOptionNotAccepted",
    "DeviceInfo",
    "DeviceMem",
    "GpuCheckCaptureRefused",
    "GpuCheckFailed",
    "HipError",
    "KernelLauncher",
    "LaunchConfig",
    "LaunchRefused",
    "LaunchSummary",
    "LaunchSupport",
    "ParameterContract",
    "PipelineLauncher",
    "Runtime",
    "StallGate",
    "StallTimeout",
    "TorchLaunchSummary",
    "WorkspacePool",
    "build_direct_gfx1151_wmma_gemm_hsaco",
    "build_hsaco_from_llvm_ir",
    "check_gpu_checks",
    "build_hsaco_from_llvm_modules",
    "compiler_identity",
    "empty_workspace",
    "first_supported",
    "get_device_info",
    "launch_torch_kernel",
    "loaded_compiler_info",
    "no_fence",
    "pack_args",
    "parameter_contract",
    "release_retained_for_stream",
    "resolve_code_object_backend",
    "resolve_stream",
    "synchronize_and_release",
    "time_launches",
    "time_launches_staged",
    "wait_stream_and_release",
]
