# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Lower CK DSL IR to AMDGPU LLVM IR text.

This is the fast-compile path: instead of emitting HIP C++ source and
forcing clang to re-parse `<hip/hip_runtime.h>` + STL, we go straight
to LLVM IR with AMDGPU intrinsics. The resulting `.ll` text is fed to
`clang -x ir` (subprocess) or `libamd_comgr` (in-process) to produce a
HSA code object that `hipModuleLoadData` can launch.

The lowering mirrors what MLIR's ROCDL dialect does on the AMDGPU
side: identical LLVM intrinsic targets, identical address-space
conventions.

What's hard, and how we handle it:

- `scf.for` with `iter_args` becomes 4 basic blocks (`entry → header →
 body → latch → exit`) plus phi nodes in the header for the induction
 variable and every loop-carried value. `scf.yield` is *recorded* by
 the body region; the latch block emits the IV increment and back-edge
 and feeds the recorded yielded values back into the header phis.
- `tile.smem_alloc` is a module-level addrspace(3) global; subsequent
 uses GEP into it. We collect smem allocs in a pre-pass.
- The three immarg operands to `mfma` (`cbsz`, `abid`, `blgp`) must be
 literal `i32 0` constants in the IR; we emit them as such, not as SSA
 values.
- LLVM SSA naming: we use the names already in our IR (`%v3`, `%tid8`,
 `%cz21`, …); they are valid LLVM identifiers. Block-local names get a
 block suffix where needed (e.g. `%iv.next`, `%cmp.13`).
"""

from __future__ import annotations

import enum
import os
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

from .arch import MmaEmulationRecipe
from .codegen_policy import codegen_policy_for_kernel
from .ir import (
    _FENCE_ORDERINGS,
    _FENCE_SCOPES,
    _FLAG_STORE_ORDERINGS,
    _ORPHAN_YIELD_ERROR,
    _int_add_wrap_error,
    _scf_for_error,
    BF16,
    F32,
    F16,
    F64,
    I1,
    I16,
    I32,
    I64,
    TF32,
    KernelDef,
    Op,
    Param,
    PtrType,
    Region,
    SmemType,
    Type,
    Value,
    VectorType,
    _buffer_op_bytes,
    _global_ptr_offset_op_error,
    _global_ptr_to_i64_op_error,
    _gpu_check_failed_op_error,
    _if_else_yields,
    _is_unsigned,
    _ldexp_op_error,
    _refuse_malformed_control_flow,
    _refuse_non_u8_source,
    _refuse_unsigned_operands,
    _sync_attr,
    _trap_op_error,
    align_attr,
    check_cluster_dims,
    claimed_align,
    dpp_ctrl_attr,
    dpp_xor_ctrl,
    element_type,
    gpu_check_word_symbol,
    lane_count,
    require_streaming_arch,
    smem_vector_access_align,
    split_loc,
    type_bytes,
    vector_access_align,
)
from .mma_operand import (
    MmaOperandRole,
    mma_operand_needs_reinterpret,
    mma_operand_value,
)
from .tf32 import tf32_mma_target_error, tf32_op_error

from .mfma import validate_mfma
from .llvm_profile import (
    LLVM_EMISSION_ALIASES,
    LLVM_EMISSION_FLAVORS,
    LLVM_FLAVOR_LLVM20,
    LLVM_FLAVOR_LLVM22,
    LLVM_FLAVOR_LLVM23,
    LLVM_FLAVOR_LLVM24,
    LLVM_FLAVORS,
    LlvmDatalayoutKind,
    _DATALAYOUT_KIND_FLAVORS,
    _DATALAYOUT_LLVM20,
    _DATALAYOUT_LLVM22,
    _DATALAYOUT_LLVM23,
    _LLVM_EMISSION_PROFILES,
    _LlvmDeclarationAbi,
    _LlvmEmissionCapability,
    _TRIPLE,
    _datalayout_for_flavor,
    _datalayout_kind_for_flavor,
    _datalayout_kind_from_ir,
    _emission_profile,
    _flavor_at_least,
    _flavor_for_llvm,
    _is_modern_flavor,
    _supports_llvm23_target_ops,
)


class ArchDomainWarning(UserWarning):
    """A kernel demanded an intrinsic its target provably cannot lower.

    The measured cell is exposed as attributes as well as in the message, so a
    gate can key on ``(key, arch, flavor)`` instead of parsing prose.
    ``evidence`` is the toolchain diagnostic the artifact recorded. ``waived``
    is true when a committed waiver is why this is a warning and not an
    :class:`ArchDomainError`.
    """

    def __init__(
        self,
        key: str,
        arch: str,
        flavor: str,
        status: str,
        evidence: str,
        *,
        waived: bool = False,
    ) -> None:
        from .arch import domain as arch_domain

        self.key = key
        self.arch = arch
        self.flavor = flavor
        self.status = status
        self.evidence = evidence
        self.waived = waived
        super().__init__(arch_domain.message(key, arch, flavor, status, evidence))


_ARCH_DOMAIN_HELP = (
    "The target cannot lower this intrinsic, so this kernel cannot be built for "
    "it: take a code path the target supports. If the measurement is wrong, "
    "waive the cell in rocke/core/arch/data/arch_domain_waivers.json and fix "
    "the column. ROCKE_ARCH_DOMAIN=warn reports every such demand instead of "
    "stopping at the first. See the arch-domain section of rocke/TESTING.md."
)


class ArchDomainError(NotImplementedError):
    """The lane refused a lowering: the target provably cannot lower an
    intrinsic the kernel demands.

    Raised in ``error`` mode, by either engine, for a measured negative that
    no waiver covers. A NotImplementedError like any other kernel the lowerer
    declines for its target. It carries the attributes of
    :class:`ArchDomainWarning`, and its message is the same bytes whichever
    engine refused; the guidance goes in a note so that stays true.
    """

    def __init__(
        self, key: str, arch: str, flavor: str, status: str, evidence: str
    ) -> None:
        from .arch import domain as arch_domain

        self.key = key
        self.arch = arch
        self.flavor = flavor
        self.status = status
        self.evidence = evidence
        super().__init__(arch_domain.message(key, arch, flavor, status, evidence))
        if hasattr(self, "add_note"):  # Python 3.11+
            self.add_note(_ARCH_DOMAIN_HELP)

    def __reduce__(self):
        # The base class keeps only the message, but the constructor takes the
        # measured cell, so the default would rebuild this as
        # ``ArchDomainError(message)`` and raise TypeError. A refusal raised in
        # a worker process could then not reach its parent as itself.
        return (
            type(self),
            (self.key, self.arch, self.flavor, self.status, self.evidence),
        )


def _detect_llvm_flavor() -> str:
    """Choose an explicit flavor or query the selected code-object compiler.

    Loading and querying are owned by runtime.code_object. ROCm package
    versions and unrelated compiler executables on PATH are not evidence about
    the compiler that will consume this IR. If it cannot be loaded or queried,
    raise; offline callers must pin a flavor with ROCKE_LLVM_FLAVOR or the
    lowering API's llvm_flavor argument.

    A set-but-unrecognized ROCKE_LLVM_FLAVOR raises immediately rather than
    silently falling back to auto-detection -- a typo'd override otherwise
    looks like it pinned a flavor while actually asking COMGR to guess.
    """
    env = os.environ.get("ROCKE_LLVM_FLAVOR", "")
    if env:
        if env not in LLVM_FLAVORS:
            raise ValueError(
                f"ROCKE_LLVM_FLAVOR={env!r} is not a recognized flavor; "
                f"expected one of {LLVM_FLAVORS}"
            )
        return env
    from ..runtime.code_object import _require_compiler_info

    info = _require_compiler_info()
    if info.llvm_version is None:
        raise ValueError(
            f"the {info.backend!r} code-object backend consumes rocKE IR, not "
            "LLVM IR; no LLVM flavor applies"
        )
    return _flavor_for_llvm(info.llvm_version[0])


def _resolve_llvm_flavor() -> str:
    # Cache compiler evidence with the loaded COMGR handle, not a path that
    # can name a different binary or an unloadable candidate.
    return _detect_llvm_flavor()


# Intrinsic declarations we may emit.
#
# Entries below are the LLVM 20 / ROCm 7.0--7.1 signatures. The
# affected fp8/bf8 MFMA + ``make.buffer.rsrc`` declares are overridden
# in :data:`_INTRINSIC_DECLS_LLVM22_OVERRIDES` for LLVM 21+ hosts
# (ROCm 7.2+). The dict KEY stays the same across flavors so the
# lowerer's ``_need(...)`` call sites are flavor-agnostic.
_INTRINSIC_DECLS: Dict[str, str] = {
    "workitem.x": "declare i32 @llvm.amdgcn.workitem.id.x()",
    "workitem.y": "declare i32 @llvm.amdgcn.workitem.id.y()",
    "workitem.z": "declare i32 @llvm.amdgcn.workitem.id.z()",
    "workgroup.x": "declare i32 @llvm.amdgcn.workgroup.id.x()",
    "workgroup.y": "declare i32 @llvm.amdgcn.workgroup.id.y()",
    "workgroup.z": "declare i32 @llvm.amdgcn.workgroup.id.z()",
    "s.barrier": "declare void @llvm.amdgcn.s.barrier()",
    # gfx1250 (gfx1250) split wait counters used to drain LDS / VMEM before an
    # LDS barrier (the monolithic s_waitcnt is not selectable there).
    "s.wait.dscnt": "declare void @llvm.amdgcn.s.wait.dscnt(i16)",
    "s.wait.loadcnt": "declare void @llvm.amdgcn.s.wait.loadcnt(i16)",
    "s.wait.storecnt": "declare void @llvm.amdgcn.s.wait.storecnt(i16)",
    "s.wait.kmcnt": "declare void @llvm.amdgcn.s.wait.kmcnt(i16)",
    "s.wait.expcnt": "declare void @llvm.amdgcn.s.wait.expcnt(i16)",
    # gfx1250 (gfx1250) async global<->LDS DMA + its dedicated ASYNC counter.
    # The gfx9 buffer/global load-to-LDS intrinsics are NOT selectable here.
    "s.wait.asynccnt": "declare void @llvm.amdgcn.s.wait.asynccnt(i16 immarg)",
    "s.wait.tensorcnt": "declare void @llvm.amdgcn.s.wait.tensorcnt(i16 immarg)",
    "s.barrier.signal": ("declare void @llvm.amdgcn.s.barrier.signal(i32 immarg)"),
    "s.barrier.wait": "declare void @llvm.amdgcn.s.barrier.wait(i16 immarg)",
    "s.barrier.init": (
        "declare void @llvm.amdgcn.s.barrier.init(ptr addrspace(3) nocapture, i32)"
    ),
    "s.barrier.signal.var": (
        "declare void @llvm.amdgcn.s.barrier.signal.var("
        "ptr addrspace(3) nocapture, i32)"
    ),
    "s.barrier.join": (
        "declare void @llvm.amdgcn.s.barrier.join(ptr addrspace(3) nocapture)"
    ),
    "s.wakeup.barrier": (
        "declare void @llvm.amdgcn.s.wakeup.barrier(ptr addrspace(3) nocapture)"
    ),
    "s.barrier.leave": "declare void @llvm.amdgcn.s.barrier.leave(i16 immarg)",
    "global.load.async.to.lds.b32": (
        "declare void @llvm.amdgcn.global.load.async.to.lds.b32("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.load.async.to.lds.b64": (
        "declare void @llvm.amdgcn.global.load.async.to.lds.b64("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.load.async.to.lds.b128": (
        "declare void @llvm.amdgcn.global.load.async.to.lds.b128("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.store.async.from.lds.b8": (
        "declare void @llvm.amdgcn.global.store.async.from.lds.b8("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.store.async.from.lds.b32": (
        "declare void @llvm.amdgcn.global.store.async.from.lds.b32("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.store.async.from.lds.b64": (
        "declare void @llvm.amdgcn.global.store.async.from.lds.b64("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.store.async.from.lds.b128": (
        "declare void @llvm.amdgcn.global.store.async.from.lds.b128("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    "global.load.tr.b128.v8f16": (
        "declare <8 x half> @llvm.amdgcn.global.load.tr.b128.v8f16("
        "ptr addrspace(1) nocapture)"
    ),
    "global.load.tr.b128.v8bf16": (
        "declare <8 x bfloat> @llvm.amdgcn.global.load.tr.b128.v8bf16("
        "ptr addrspace(1) nocapture)"
    ),
    "global.load.tr.b128.v8i16": (
        "declare <8 x i16> @llvm.amdgcn.global.load.tr.b128.v8i16("
        "ptr addrspace(1) nocapture)"
    ),
    "tensor.load.to.lds": (
        "declare void @llvm.amdgcn.tensor.load.to.lds("
        "<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32 immarg)"
    ),
    "tensor.store.from.lds": (
        "declare void @llvm.amdgcn.tensor.store.from.lds("
        "<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32 immarg)"
    ),
    "exp2.f32": "declare float @llvm.exp2.f32(float)",
    "ldexp.f32.i32": "declare float @llvm.ldexp.f32.i32(float, i32)",
    "exp.f32": "declare float @llvm.exp.f32(float)",
    "maximum.f32": "declare float @llvm.maximum.f32(float, float)",
    "minimum.f32": "declare float @llvm.minimum.f32(float, float)",
    "fma.f32": "declare float @llvm.fma.f32(float, float, float)",
    "amdgcn.exp2.f32": "declare float @llvm.amdgcn.exp2.f32(float)",
    "log2.f32": "declare float @llvm.log2.f32(float)",
    "sqrt.f32": "declare float @llvm.sqrt.f32(float)",
    "sqrt.f64": "declare double @llvm.sqrt.f64(double)",
    "rsqrt.f32": "declare float @llvm.amdgcn.rsq.f32(float)",
    "rcp.f32": "declare float @llvm.amdgcn.rcp.f32(float)",
    "maxnum.f64": "declare double @llvm.maxnum.f64(double, double)",
    "maxnum.f32": "declare float @llvm.maxnum.f32(float, float)",
    "maxnum.f16": "declare half @llvm.maxnum.f16(half, half)",
    "maxnum.bf16": "declare bfloat @llvm.maxnum.bf16(bfloat, bfloat)",
    "minnum.f64": "declare double @llvm.minnum.f64(double, double)",
    "minnum.f32": "declare float @llvm.minnum.f32(float, float)",
    "minnum.f16": "declare half @llvm.minnum.f16(half, half)",
    "minnum.bf16": "declare bfloat @llvm.minnum.bf16(bfloat, bfloat)",
    "fabs.f64": "declare double @llvm.fabs.f64(double)",
    "fabs.f32": "declare float @llvm.fabs.f32(float)",
    "fabs.f16": "declare half @llvm.fabs.f16(half)",
    "fabs.bf16": "declare bfloat @llvm.fabs.bf16(bfloat)",
    "amdgcn.fdot2.f16": (
        "declare float @llvm.amdgcn.fdot2(<2 x half>, <2 x half>, float, i1 immarg)"
    ),
    "amdgcn.fdot2.bf16": (
        "declare float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat>, <2 x bfloat>, float, i1 immarg)"
    ),
    "fmuladd.f32": "declare float @llvm.fmuladd.f32(float, float, float)",
    "fmuladd.f16": "declare half @llvm.fmuladd.f16(half, half, half)",
    "fmuladd.bf16": "declare bfloat @llvm.fmuladd.bf16(bfloat, bfloat, bfloat)",
    # Packed FMA — used by P08's ``vector.fma`` lowering. The AMDGPU
    # backend selects ``v_pk_fma_f32`` / ``v_fma_f16`` chains.
    "fmuladd.v2f32": (
        "declare <2 x float> @llvm.fmuladd.v2f32(<2 x float>, <2 x float>, <2 x float>)"
    ),
    "fmuladd.v4f32": (
        "declare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>)"
    ),
    "fmuladd.v8f32": (
        "declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)"
    ),
    "fmuladd.v16f32": (
        "declare <16 x float> @llvm.fmuladd.v16f32("
        "<16 x float>, <16 x float>, <16 x float>)"
    ),
    "fmuladd.v2f16": (
        "declare <2 x half> @llvm.fmuladd.v2f16(<2 x half>, <2 x half>, <2 x half>)"
    ),
    "fmuladd.v4f16": (
        "declare <4 x half> @llvm.fmuladd.v4f16(<4 x half>, <4 x half>, <4 x half>)"
    ),
    "fmuladd.v8f16": (
        "declare <8 x half> @llvm.fmuladd.v8f16(<8 x half>, <8 x half>, <8 x half>)"
    ),
    "fmuladd.v2bf16": (
        "declare <2 x bfloat> @llvm.fmuladd.v2bf16("
        "<2 x bfloat>, <2 x bfloat>, <2 x bfloat>)"
    ),
    "fmuladd.v4bf16": (
        "declare <4 x bfloat> @llvm.fmuladd.v4bf16("
        "<4 x bfloat>, <4 x bfloat>, <4 x bfloat>)"
    ),
    "fmuladd.v8bf16": (
        "declare <8 x bfloat> @llvm.fmuladd.v8bf16("
        "<8 x bfloat>, <8 x bfloat>, <8 x bfloat>)"
    ),
    # RDNA3/3.5 (gfx11) WMMA — wave32 16x16x16 f16. Hardware-verified ABI on
    # gfx1151. Emission goes through Gfx11RdnaBackend.emit_wmma; this is just the
    # declaration registered via _need("wmma.f32.16x16x16.f16").
    "wmma.f32.16x16x16.f16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16("
        "<16 x half>, <16 x half>, <8 x float>)"
    ),
    # RDNA3/3.5 (gfx11) WMMA — wave32 16x16x16 bf16. Hardware-verified ABI on
    # gfx1151 (ROCm 7.0.2 clang 20): operands lower as <16 x i16> (bf16 bitcast),
    # accumulator/result are <8 x float>. Emission goes through
    # Gfx11RdnaBackend.emit_wmma, which bitcasts <16 x bfloat> -> <16 x i16>.
    "wmma.f32.16x16x16.bf16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16("
        "<16 x i16>, <16 x i16>, <8 x float>)"
    ),
    # RDNA3/3.5 (gfx11) integer WMMA — wave32 16x16x16 iu8. Operands are
    # <4 x i32> (16 int8 packed 4-per-i32), accumulator/result <8 x i32>. The
    # signature carries an i1 signedness flag (1 = signed) before each matrix
    # operand and a trailing i1 clamp. Emitted from its MATRIX_CALLS entries
    # (core/isa/matrix_calls.py). LLVM-lowered to v_wmma_i32_16x16x16_iu8.
    "wmma.i32.16x16x16.iu8": (
        "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32("
        "i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1)"
    ),
    # RDNA3/3.5 (gfx11) integer WMMA — wave32 16x16x16 iu4. Operands are
    # <2 x i32> (16 int4 packed 8-per-i32), accumulator/result <8 x i32>.
    "wmma.i32.16x16x16.iu4": (
        "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu4.v8i32.v2i32("
        "i1, <2 x i32>, i1, <2 x i32>, <8 x i32>, i1)"
    ),
    # RDNA4 (gfx12) WMMA — wave32 16x16x16. No cross-half operand duplication:
    # A/B are <8 x half> / <8 x i16> per lane (vs <16 x ...> on gfx11). Emission
    # goes through Gfx12RdnaBackend.emit_wmma.
    "wmma.gfx12.f32.16x16x16.f16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16("
        "<8 x half>, <8 x half>, <8 x float>)"
    ),
    "wmma.gfx12.f32.16x16x16.bf16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16("
        "<8 x i16>, <8 x i16>, <8 x float>)"
    ),
    # gfx1250 (gfx1250) WMMA — wave32 16x16x32 (K=32). A/B are <16 x half> per lane
    # and the intrinsic carries the gfx1250 8-operand form (i1 neg flags, i16
    # format modifier, i1 reuse flags). bf16 uses <16 x bfloat> directly (v16bf16,
    # not the <16 x i16> bitcast gfx11/gfx12 use). Emission goes through
    # Gfx1250Backend.emit_wmma. ABI confirmed on ROCm 7.13 clang 23.
    "wmma.gfx1250.f32.16x16x32.f16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16("
        "i1 immarg, <16 x half>, i1 immarg, <16 x half>, i16 immarg, "
        "<8 x float>, i1 immarg, i1 immarg)"
    ),
    "wmma.gfx1250.f32.16x16x32.bf16": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16("
        "i1 immarg, <16 x bfloat>, i1 immarg, <16 x bfloat>, i16 immarg, "
        "<8 x float>, i1 immarg, i1 immarg)"
    ),
    # gfx1250 (gfx1250) FP8/BF8 WMMA — wave32 16x16x64 (K=64, NOT the gfx12
    # 16x16x16 FP8 form, which is not selectable on gfx1250). A/B are 32 fp8/bf8
    # bytes per lane, presented to the intrinsic as <8 x i32>; the accumulator /
    # result is <8 x float>. 6-operand form: (A, B, i16 fmt, C, i1, i1).
    # Signature confirmed on a gfx1250 device (ROCm 7.13 clang 23) via
    # __builtin_amdgcn_wmma_f32_16x16x64_{fp8,bf8}_{fp8,bf8}.
    "wmma.gfx1250.f32.16x16x64.fp8.fp8": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8.v8f32.v8i32("
        "<8 x i32>, <8 x i32>, i16 immarg, <8 x float>, i1 immarg, i1 immarg)"
    ),
    "wmma.gfx1250.f32.16x16x64.fp8.bf8": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.fp8.bf8.v8f32.v8i32("
        "<8 x i32>, <8 x i32>, i16 immarg, <8 x float>, i1 immarg, i1 immarg)"
    ),
    "wmma.gfx1250.f32.16x16x64.bf8.fp8": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.bf8.fp8.v8f32.v8i32("
        "<8 x i32>, <8 x i32>, i16 immarg, <8 x float>, i1 immarg, i1 immarg)"
    ),
    "wmma.gfx1250.f32.16x16x64.bf8.bf8": (
        "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.bf8.bf8.v8f32.v8i32("
        "<8 x i32>, <8 x i32>, i16 immarg, <8 x float>, i1 immarg, i1 immarg)"
    ),
    "wmma.scale.block32.gfx1250.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32": (
        "declare <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4."
        "v8f32.v16i32.v16i32(i32 immarg, <16 x i32>, i32 immarg, "
        "<16 x i32>, i16 immarg, <8 x float>, i32 immarg, i32 immarg, i32, "
        "i32 immarg, i32 immarg, i32, i1 immarg, i1 immarg)"
    ),
    "wmma.scale.block16.gfx1250.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32": (
        "declare <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4."
        "v8f32.v16i32.v16i32(i32 immarg, <16 x i32>, i32 immarg, "
        "<16 x i32>, i16 immarg, <8 x float>, i32 immarg, i32 immarg, i64, "
        "i32 immarg, i32 immarg, i64, i1 immarg, i1 immarg)"
    ),
    "mfma.f32.16x16x16f16": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16("
        "<4 x half>, <4 x half>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x32.f16": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16("
        "<8 x half>, <8 x half>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x16bf16.1k": (
        # gfx950 lowers `16x16x16` bf16 MFMAs through the `_1k` variant
        # introduced for CDNA2; the operands take `<4 x i16>` (bitcast of
        # `<4 x bfloat>`). There is no plain `mfma.f32.16x16x16.bf16`
        # intrinsic on this LLVM target -- attempting to declare it
        # produces `undefined symbol` at link time, which is what blocked
        # bf16 head_size>=128 attention until this fix.
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k("
        "<4 x i16>, <4 x i16>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x32.bf16": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16("
        "<8 x bfloat>, <8 x bfloat>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x8f16": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16("
        "<4 x half>, <4 x half>, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x8bf16.1k": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k("
        "<4 x i16>, <4 x i16>, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x16.f16": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.f16("
        "<8 x half>, <8 x half>, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x8.xf32": "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x8.xf32(<2 x float>, <2 x float>, <4 x float>, i32 immarg, i32 immarg, i32 immarg)",
    "mfma.f32.32x32x4.xf32": "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x4.xf32(<2 x float>, <2 x float>, <16 x float>, i32 immarg, i32 immarg, i32 immarg)",
    "mfma.f64.16x16x4f64": (
        "declare <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64("
        "double, double, <4 x double>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f64.4x4x4f64": (
        "declare double @llvm.amdgcn.mfma.f64.4x4x4f64("
        "double, double, double, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x4f32": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32("
        "float, float, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x2f32": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x2f32("
        "float, float, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.4x4x4f16": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.4x4x4f16("
        "<4 x half>, <4 x half>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.4x4x4bf16.1k": (
        # bf16 4x4x4 goes through the `_1k` variant like 16x16x16 / 32x32x8
        # bf16: operands are `<4 x i16>` (bitcast of `<4 x bfloat>`).
        "declare <4 x float> @llvm.amdgcn.mfma.f32.4x4x4bf16.1k("
        "<4 x i16>, <4 x i16>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    # FP8 / BF8 MFMA (gfx940+). Operands are packed as <2 x i32>
    # at the intrinsic boundary (= 8 fp8 / bf8 bytes per lane); the
    # lowering helper bitcasts the <8 x fp8e4m3> / <8 x bf8e5m2> IR
    # operands into <2 x i32> before the call. Only the homogeneous
    # variants (fp8.fp8 and bf8.bf8) are exposed as IR ops; the
    # mixed-precision variants (fp8.bf8 / bf8.fp8) are reachable by
    # bitcasting the operand vectors manually and calling the same
    # intrinsic family.
    "mfma.f32.16x16x32.fp8.fp8": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8("
        "<2 x i32>, <2 x i32>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x32.bf8.bf8": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.bf8("
        "<2 x i32>, <2 x i32>, <4 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x16.fp8.fp8": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.fp8.fp8("
        "<2 x i32>, <2 x i32>, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x16.bf8.bf8": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf8.bf8("
        "<2 x i32>, <2 x i32>, <16 x float>, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "readfirstlane.i32": ("declare i32 @llvm.amdgcn.readfirstlane.i32(i32)"),
    "readfirstlane.i64": ("declare i64 @llvm.amdgcn.readfirstlane.i64(i64)"),
    "ballot.i64": ("declare i64 @llvm.amdgcn.ballot.i64(i1)"),
    "ds.bpermute": ("declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)"),
    # gfx9+ ``v_mov_b32_dpp`` row-shift primitive (1 cycle, no LDS).
    # The ``update.dpp`` family takes (old, src, dpp_ctrl, row_mask,
    # bank_mask, bound_ctrl); we use the i32 specialisation because
    # ``row_shr`` / ``row_shl`` payloads are always lane-int values
    # in the kernels that need it (topk_softmax cumsum, moe_sort scan).
    "update.dpp.i32": (
        "declare i32 @llvm.amdgcn.update.dpp.i32("
        "i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg)"
    ),
    "mbcnt.lo": ("declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)"),
    "mbcnt.hi": ("declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32)"),
    "ds.read.tr16.b64": (
        "declare <4 x i16> @llvm.amdgcn.ds.read.tr16.b64(ptr addrspace(3))"
    ),
    # gfx1250 (gfx1250) wave32 transpose-LDS read: ``ds_load_tr16_b128`` returns
    # ``<8 x bfloat>`` per lane (the WMMA 16x16x32 B-operand layout). gfx950 has
    # no wide transpose read; LLVM has no ``ds.read.tr16.b128``.
    "ds.load.tr16.b128.v8bf16": (
        "declare <8 x bfloat> @llvm.amdgcn.ds.load.tr16.b128.v8bf16(ptr addrspace(3))"
    ),
    # f16 sibling of the above: ``ds_load_tr16_b128`` is overloaded on its
    # result element type, so an f16 transpose-read selects the ``.v8f16`` form
    # (returns ``<8 x half>``) rather than reinterpreting a bf16 payload.
    "ds.load.tr16.b128.v8f16": (
        "declare <8 x half> @llvm.amdgcn.ds.load.tr16.b128.v8f16(ptr addrspace(3))"
    ),
    "iglp.opt": ("declare void @llvm.amdgcn.iglp.opt(i32 immarg)"),
    "sched.barrier": ("declare void @llvm.amdgcn.sched.barrier(i32 immarg)"),
    "sched.group.barrier": (
        "declare void @llvm.amdgcn.sched.group.barrier("
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "s.setprio": ("declare void @llvm.amdgcn.s.setprio(i16 immarg)"),
    "trap": "declare void @llvm.trap()",
    "s.waitcnt": ("declare void @llvm.amdgcn.s.waitcnt(i32 immarg)"),
    "make.buffer.rsrc.p1": (
        "declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p1("
        "ptr addrspace(1) nocapture readnone, i16, i32, i32)"
    ),
    "raw.ptr.buffer.load.lds": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.load.lds("
        "ptr addrspace(8) nocapture readonly, ptr addrspace(3) nocapture, "
        "i32, i32, i32, i32 immarg, i32 immarg)"
    ),
    # Flat/global direct-to-LDS DMA: streams bytes from a global pointer
    # straight into LDS, bypassing the VGPR round-trip. Lowers to
    # ``global_load_lds_dword{,x4}``. Signature (target-neutral, no LLVM22
    # override needed): (ptr addrspace(1) src, ptr addrspace(3) lds,
    # i32 size, i32 imm_offset, i32 aux); size/imm_offset/aux are immarg.
    "global.load.lds": (
        "declare void @llvm.amdgcn.global.load.lds("
        "ptr addrspace(1) nocapture readonly, ptr addrspace(3) nocapture, "
        "i32 immarg, i32 immarg, i32 immarg)"
    ),
    "raw.ptr.buffer.load.v2i32": (
        "declare <2 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v2i32("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.load.v4i32": (
        "declare <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.load.i32": (
        "declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    # 2-byte buffer load. Returns i16 (vs the i32 4-byte load), so the
    # AMDGPU OOB clamp fires per-element instead of clamping a 4-byte
    # window. Required by P10 to bit-fix the trailing-element corruption
    # in ``img2col vec_k=1`` and ``pooling vec=1 avg`` (see
    # ``PROPOSALS_PLAN.md::P10`` for the LLVM bug pattern).
    "raw.ptr.buffer.load.i16": (
        "declare i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.load.f16": (
        "declare half @llvm.amdgcn.raw.ptr.buffer.load.f16("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    # 1-byte buffer load and store: the narrowest access, range-checked whole,
    # for 1-byte elements (i8, u8, fp8, bf8) one at a time.
    "raw.ptr.buffer.load.i8": (
        "declare i8 @llvm.amdgcn.raw.ptr.buffer.load.i8("
        "ptr addrspace(8) nocapture readonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.store.i8": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.store.i8("
        "i8, ptr addrspace(8) nocapture writeonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.store.i32": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.store.i32("
        "i32, ptr addrspace(8) nocapture writeonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.atomic.fadd.f32": (
        "declare float @llvm.amdgcn.raw.ptr.buffer.atomic.fadd.f32("
        "float, ptr addrspace(8) nocapture, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.store.v2i32": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.store.v2i32("
        "<2 x i32>, ptr addrspace(8) nocapture writeonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.store.v4i32": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.store.v4i32("
        "<4 x i32>, ptr addrspace(8) nocapture writeonly, i32, i32, i32 immarg)"
    ),
    "raw.ptr.buffer.store.i16": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.store.i16("
        "i16, ptr addrspace(8) nocapture writeonly, i32, i32, i32 immarg)"
    ),
    "amdgcn.cvt.f32.fp8": ("declare float @llvm.amdgcn.cvt.f32.fp8(i32, i32 immarg)"),
    "amdgcn.cvt.f32.bf8": ("declare float @llvm.amdgcn.cvt.f32.bf8(i32, i32 immarg)"),
    # Quant direction (f32 -> {fp8e4m3, bf8e5m2}). These are the packed
    # AMDGPU intrinsics (two f32 srcs at once, returning an i32 with two
    # bytes packed). The single-element wrapper in
    # ``_op_arith_cvt_f32_to_{fp8,bf8}`` zeroes the second slot and
    # truncs to i8.
    "amdgcn.cvt.pk.fp8.f32": (
        "declare i32 @llvm.amdgcn.cvt.pk.fp8.f32(float, float, i32, i1)"
    ),
    "amdgcn.cvt.pk.bf8.f32": (
        "declare i32 @llvm.amdgcn.cvt.pk.bf8.f32(float, float, i32, i1)"
    ),
    # Dequant direction (packed: i32 holding 4 fp8/bf8 bytes -> <2 x float>
    # with a 1-bit word selector picking bytes 0,1 or 2,3). Two calls
    # cover the full 4-byte input — twice the throughput of the
    # per-byte ``llvm.amdgcn.cvt.f32.fp8`` for FP8 dequant loops.
    "amdgcn.cvt.pk.f32.fp8": (
        "declare <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32, i1)"
    ),
    "amdgcn.cvt.pk.f32.bf8": (
        "declare <2 x float> @llvm.amdgcn.cvt.pk.f32.bf8(i32, i1)"
    ),
    # f32 -> i8 saturating quant: RNE round followed by trunc + clamp.
    # ``llvm.rint.f32`` honours the current rounding mode (RNE by
    # default); the explicit clamp guarantees the trunc-to-i8 stays in
    # [-128, 127] even for callers that didn't pre-clamp.
    "rint.f32": "declare float @llvm.rint.f32(float)",
    "smax.i32": "declare i32 @llvm.smax.i32(i32, i32)",
    "smin.i32": "declare i32 @llvm.smin.i32(i32, i32)",
    # Unsigned u8 maximum / minimum (u8 renders as i8).
    "umax.i8": "declare i8 @llvm.umax.i8(i8, i8)",
    "umin.i8": "declare i8 @llvm.umin.i8(i8, i8)",
    # AMDGPU ``v_perm_b32`` byte-select. Used by P09's packed i8 quant
    # to fuse four clamped i32s into one i32 in 2 perm calls (lo half +
    # hi half) followed by one perm to interleave.
    "amdgcn.perm": ("declare i32 @llvm.amdgcn.perm(i32, i32, i32)"),
    # gfx950 fused FP8/BF8 dequant + scale. SINGLE instruction
    # ``v_cvt_scalef32_pk_f32_fp8`` does ``<2 x f32> = scale * fp8x2``
    # — the same operation our current path takes 3 separate instructions
    # to do (cvt_pk_f32_fp8 + v_pk_mul + v_pk_mul). Triton's long-prefill
    # kernel emits exactly this instruction for its FP8 KV dequant. The
    # i1 immediate selects which 2 of the 4 packed fp8 bytes to convert
    # (0 → bytes 0,1; 1 → bytes 2,3).
    "amdgcn.cvt.scalef32.pk.f32.fp8": (
        "declare <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.fp8(i32, float, i1)"
    ),
    "amdgcn.cvt.scalef32.pk.f32.bf8": (
        "declare <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.bf8(i32, float, i1)"
    ),
    # gfx950 ``ds_swizzle_b32`` — single-instruction intra-32-lane
    # permute. We use it for the softmax XOR-butterfly reduction; the
    # FFT-mode offset is encoded as an immediate and the LDS unit
    # delivers the permuted value in 1 LDS op (vs ds_bpermute's
    # VGPR-addr-compute + LDS round-trip = 2 ops).
    "amdgcn.ds.swizzle": ("declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg)"),
    # gfx950 ``v_permlane32_swap_b32`` — wave64 swap-across-32-lane-halves
    # primitive. Single VALU instruction; replaces the FINAL stage of a
    # wave64 softmax reduction (combining the lo-32 and hi-32 lane half
    # partial reductions). Returns a struct holding both swapped values
    # so a single call covers BOTH register exchanges.
    # Not overloaded, so the name needs no suffix, but the two flags are
    # immarg like every other permlane* flag pair.
    # gfx950 MX decode GEMV: the scaled fp4 -> bf16 convert and the 16-lane row swap.
    "amdgcn.cvt.scalef32.pk.bf16.fp4": (
        "declare <2 x bfloat> @llvm.amdgcn.cvt.scalef32.pk.bf16.fp4(i32, float, i32 immarg)"
    ),
    "amdgcn.permlane16.swap": (
        "declare { i32, i32 } @llvm.amdgcn.permlane16.swap("
        "i32, i32, i1 immarg, i1 immarg)"
    ),
    "amdgcn.permlane32.swap": (
        "declare { i32, i32 } @llvm.amdgcn.permlane32.swap("
        "i32, i32, i1 immarg, i1 immarg)"
    ),
    # gfx11 ``v_permlanex16_b32`` — swap each lane with its ``lane ^ 16``
    # partner within a 32-lane group via a permute network (NOT the LDS
    # unit). One VALU op; this is the cheap cross-half vehicle CK's gfx11
    # FMHA pipelines use for the WMMA C->A transpose. Args:
    # (old, src, sel_lo, sel_hi, fi, bound_ctrl).
    # Overloaded on the data type like permlane16; see that entry.
    "amdgcn.permlanex16": (
        "declare i32 @llvm.amdgcn.permlanex16.i32("
        "i32, i32, i32, i32, i1 immarg, i1 immarg)"
    ),
    # gfx950 ``v_mfma_f32_32x32x16_bf16`` — wider MFMA shape (32x32
    # output × 16-K) than the 16x16x32 we use elsewhere. Same FLOPs
    # per cycle (1024 cycles per inst either way at the per-CTA level)
    # but HALF the instruction count, which (a) halves the SIMD issue
    # overhead, (b) keeps each lane's accumulator at 16 floats (vs
    # 4 for 16x16x32 — letting in-lane v_max3 chains do most of the
    # row-reduce work before any cross-lane traffic, matching Triton's
    # long-prefill softmax pattern), and (c) reduces the per-iter LDS
    # K-load coalescing cost.
    "mfma.f32.32x32x16.bf16": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf16("
        "<8 x bfloat>, <8 x bfloat>, <16 x float>, i32 immarg, i32 immarg, i32 immarg)"
    ),
    # gfx950 f8f6f4 MFMA, K=128. One static declaration serves two ops: the
    # MX op (real E8M0 scales, ``v_mfma_scale_...``) and the unscaled fp8 hero
    # atom (both scales literal 0, which the backend selects as the unscaled
    # ``v_mfma_f32_16x16x128_f8f6f4``). LLVM 20, 22, 23 and 24 all take the
    # nine-argument form with the mangled name; the same text works at every
    # flavor, so no per-flavor override exists.
    "mfma.scale.f32.16x16x128.f8f6f4.v8i32.v8i32": (
        "declare <4 x float> @llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4.v8i32.v8i32("
        "<8 x i32>, <8 x i32>, <4 x float>, i32 immarg, i32 immarg, "
        "i32 immarg, i32, i32 immarg, i32)"
    ),
    # --- LLVM 23 async markers (gfx12+ async global/LDS pipelines) ---
    "asyncmark": "declare void @llvm.amdgcn.asyncmark()",
    "wait.asyncmark": "declare void @llvm.amdgcn.wait.asyncmark(i16 immarg)",
    "raw.ptr.buffer.load.async.lds": (
        "declare void @llvm.amdgcn.raw.ptr.buffer.load.async.lds("
        "ptr addrspace(8) nocapture readonly, ptr addrspace(3) nocapture, "
        "i32, i32, i32, i32 immarg, i32 immarg)"
    ),
    "global.load.async.to.lds.b8": (
        "declare void @llvm.amdgcn.global.load.async.to.lds.b8("
        "ptr addrspace(1) nocapture, ptr addrspace(3) nocapture, i32 immarg, i32 immarg)"
    ),
    # --- DPP / cross-lane relayout ---
    "mov.dpp8.i32": "declare i32 @llvm.amdgcn.mov.dpp8.i32(i32, i32 immarg)",
    "mov.dpp8.f32": "declare float @llvm.amdgcn.mov.dpp8.f32(float, i32 immarg)",
    # --- Wave reductions (gfx10+) ---
    "wave.reduce.fmax.f32": (
        "declare float @llvm.amdgcn.wave.reduce.fmax.f32(float, i32 immarg)"
    ),
    "wave.reduce.fadd.f32": (
        "declare float @llvm.amdgcn.wave.reduce.fadd.f32(float, i32 immarg)"
    ),
    "wave.reduce.add.i32": (
        "declare i32 @llvm.amdgcn.wave.reduce.add.i32(i32, i32 immarg)"
    ),
    "wave.reduce.max.i32": (
        "declare i32 @llvm.amdgcn.wave.reduce.max.i32(i32, i32 immarg)"
    ),
    "wave.reduce.min.i32": (
        "declare i32 @llvm.amdgcn.wave.reduce.min.i32(i32, i32 immarg)"
    ),
    # --- Lane read/write beyond readfirstlane ---
    "readlane.i32": "declare i32 @llvm.amdgcn.readlane.i32(i32, i32)",
    "readlane.f32": "declare float @llvm.amdgcn.readlane.f32(float, i32)",
    "writelane.i32": "declare i32 @llvm.amdgcn.writelane.i32(i32, i32, i32)",
    "writelane.f32": "declare float @llvm.amdgcn.writelane.f32(float, i32, float)",
    # --- Permute / WQM / byte align ---
    # permlane16/64 and s.wqm are overloaded on their value type, so LLVM
    # mangles a suffix per overloaded position: one for permlane* (the data
    # type), two for s.wqm (result and operand are separately overloaded).
    # The unmangled spellings parse -- LLVM auto-upgrades them -- but they do
    # not survive a round trip, so emitting them makes the canonical form the
    # odd one out and any test pinning it fail.
    "amdgcn.permlane16": (
        "declare i32 @llvm.amdgcn.permlane16.i32("
        "i32, i32, i32, i32, i1 immarg, i1 immarg)"
    ),
    "amdgcn.permlane64": "declare i32 @llvm.amdgcn.permlane64.i32(i32)",
    "amdgcn.alignbyte": "declare i32 @llvm.amdgcn.alignbyte(i32, i32, i32)",
    "amdgcn.s.wqm.i64": "declare i64 @llvm.amdgcn.s.wqm.i64.i64(i64)",
    "amdgcn.s.wqm.i32": "declare i32 @llvm.amdgcn.s.wqm.i32.i32(i32)",
    # --- Aligned vector 128b loads (LLVM 23) ---
    # ``av.load/store.b128`` take an ``llvm_anyptr_ty`` pointer (flat or global
    # only, per AMDGPUUsage), so the overload is mangled by address space; see
    # _AV_B128_PTR_TYPES and the s.prefetch.inst note below.
    "av.load.b128.p0": "declare <4 x i32> @llvm.amdgcn.av.load.b128.p0(ptr, metadata)",
    "av.load.b128.p1": (
        "declare <4 x i32> @llvm.amdgcn.av.load.b128.p1(ptr addrspace(1), metadata)"
    ),
    "av.store.b128.p0": (
        "declare void @llvm.amdgcn.av.store.b128.p0(ptr, <4 x i32>, metadata)"
    ),
    "av.store.b128.p1": (
        "declare void @llvm.amdgcn.av.store.b128.p1("
        "ptr addrspace(1), <4 x i32>, metadata)"
    ),
    # --- Scheduler / resource hints (LLVM 23) ---
    "s.alloc.vgpr": "declare i1 @llvm.amdgcn.s.alloc.vgpr(i32)",
    "s.wait.event": "declare void @llvm.amdgcn.s.wait.event(i16 immarg)",
    # ``s.prefetch.inst`` takes an ``llvm_anyptr_ty`` operand, so the overload
    # is mangled by address space and the declare has to name the SAME address
    # space the call site passes. One key per space rather than a single
    # unmangled declare: a kernel prefetching two pointers in different spaces
    # would otherwise redefine one name with two signatures ("invalid
    # redefinition of function"). Instruction memory is reached through flat,
    # global, or constant pointers; see _S_PREFETCH_INST_PTR_TYPES.
    "s.prefetch.inst.p0": "declare void @llvm.amdgcn.s.prefetch.inst.p0(ptr, i32)",
    "s.prefetch.inst.p1": (
        "declare void @llvm.amdgcn.s.prefetch.inst.p1(ptr addrspace(1), i32)"
    ),
    "s.prefetch.inst.p4": (
        "declare void @llvm.amdgcn.s.prefetch.inst.p4(ptr addrspace(4), i32)"
    ),
    "mfma.scale.f32.32x32x64.f8f6f4.v8i32.v8i32": "declare <16 x float> @llvm.amdgcn.mfma.scale.f32.32x32x64.f8f6f4.v8i32.v8i32(<8 x i32>, <8 x i32>, <16 x float>, i32 immarg, i32 immarg, i32 immarg, i32, i32 immarg, i32)",
    # gfx1250 data prefetch (llvm23). ``s.prefetch.data`` is overloaded by
    # address space exactly like ``s.prefetch.inst``; see
    # _S_PREFETCH_DATA_PTR_TYPES.
    "s.setreg": "declare void @llvm.amdgcn.s.setreg(i32 immarg, i32)",
    "s.prefetch.data.p0": "declare void @llvm.amdgcn.s.prefetch.data.p0(ptr, i32)",
    "s.prefetch.data.p1": (
        "declare void @llvm.amdgcn.s.prefetch.data.p1(ptr addrspace(1), i32)"
    ),
    "s.prefetch.data.p4": (
        "declare void @llvm.amdgcn.s.prefetch.data.p4(ptr addrspace(4), i32)"
    ),
    "s.buffer.prefetch.data": (
        "declare void @llvm.amdgcn.s.buffer.prefetch.data("
        "ptr addrspace(8), i32 immarg, i32)"
    ),
    "global.prefetch": (
        "declare void @llvm.amdgcn.global.prefetch(ptr addrspace(1), i32 immarg)"
    ),
    "flat.prefetch": "declare void @llvm.amdgcn.flat.prefetch(ptr, i32 immarg)",
    # gfx1250 workgroup clusters (llvm23).
    "cluster.id.x": "declare i32 @llvm.amdgcn.cluster.id.x()",
    "cluster.id.y": "declare i32 @llvm.amdgcn.cluster.id.y()",
    "cluster.id.z": "declare i32 @llvm.amdgcn.cluster.id.z()",
    "cluster.workgroup.id.x": "declare i32 @llvm.amdgcn.cluster.workgroup.id.x()",
    "cluster.workgroup.id.y": "declare i32 @llvm.amdgcn.cluster.workgroup.id.y()",
    "cluster.workgroup.id.z": "declare i32 @llvm.amdgcn.cluster.workgroup.id.z()",
    "cluster.workgroup.max.id.x": (
        "declare i32 @llvm.amdgcn.cluster.workgroup.max.id.x()"
    ),
    "cluster.workgroup.max.id.y": (
        "declare i32 @llvm.amdgcn.cluster.workgroup.max.id.y()"
    ),
    "cluster.workgroup.max.id.z": (
        "declare i32 @llvm.amdgcn.cluster.workgroup.max.id.z()"
    ),
    "cluster.workgroup.flat.id": (
        "declare i32 @llvm.amdgcn.cluster.workgroup.flat.id()"
    ),
    "cluster.workgroup.max.flat.id": (
        "declare i32 @llvm.amdgcn.cluster.workgroup.max.flat.id()"
    ),
    "s.cluster.barrier": "declare void @llvm.amdgcn.s.cluster.barrier()",
    # gfx1250 cluster multicast loads (llvm23): (ptr, cachepolicy, M0 mask).
    "cluster.load.b32.i32": (
        "declare i32 @llvm.amdgcn.cluster.load.b32.i32("
        "ptr addrspace(1), i32 immarg, i32)"
    ),
    "cluster.load.b64.v2i32": (
        "declare <2 x i32> @llvm.amdgcn.cluster.load.b64.v2i32("
        "ptr addrspace(1), i32 immarg, i32)"
    ),
    "cluster.load.b128.v4i32": (
        "declare <4 x i32> @llvm.amdgcn.cluster.load.b128.v4i32("
        "ptr addrspace(1), i32 immarg, i32)"
    ),
    "cluster.load.async.to.lds.b8": (
        "declare void @llvm.amdgcn.cluster.load.async.to.lds.b8("
        "ptr addrspace(1), ptr addrspace(3), i32 immarg, i32 immarg, i32)"
    ),
    "cluster.load.async.to.lds.b32": (
        "declare void @llvm.amdgcn.cluster.load.async.to.lds.b32("
        "ptr addrspace(1), ptr addrspace(3), i32 immarg, i32 immarg, i32)"
    ),
    "cluster.load.async.to.lds.b64": (
        "declare void @llvm.amdgcn.cluster.load.async.to.lds.b64("
        "ptr addrspace(1), ptr addrspace(3), i32 immarg, i32 immarg, i32)"
    ),
    "cluster.load.async.to.lds.b128": (
        "declare void @llvm.amdgcn.cluster.load.async.to.lds.b128("
        "ptr addrspace(1), ptr addrspace(3), i32 immarg, i32 immarg, i32)"
    ),
}

# Address spaces each ``llvm_anyptr_ty`` intrinsic accepts, mapped to their LLVM
# pointer text. Every key MUST have a matching ``<key>.p<N>`` declare above: an
# unknown need-key emits NO declare at all (``finalize`` skips it), so a missing
# entry would silently produce a call to an undeclared function.
#
# ``s.prefetch.inst`` reaches instruction memory through a flat, global, or
# constant pointer (LLVM's own test uses ``addrspace(4)``).
_S_PREFETCH_INST_PTR_TYPES: Dict[int, str] = {
    0: "ptr",
    1: "ptr addrspace(1)",
    4: "ptr addrspace(4)",
}
# ``s.prefetch.data`` takes the same flat, global, or constant pointers.
_S_PREFETCH_DATA_PTR_TYPES: Dict[int, str] = {
    0: "ptr",
    1: "ptr addrspace(1)",
    4: "ptr addrspace(4)",
}
# ``av.load/store.b128`` are documented as flat or global only: a global pointer
# selects ``global_load/store``, a flat pointer ``flat_load/store``.
_AV_B128_PTR_TYPES: Dict[int, str] = {
    0: "ptr",
    1: "ptr addrspace(1)",
}
# A ``memref.global_load*`` is a plain ``load``, which reads through a global
# pointer or through a parameter declared ``addr_space="constant"``. It names
# the pointer's own type, so no table entry needs a declare.
_GLOBAL_LOAD_PTR_TYPES: dict[int, str] = {
    1: "ptr addrspace(1)",
    4: "ptr addrspace(4)",
}


# Declaration overrides, one table per declaration ABI generation
# (:class:`_LlvmDeclarationAbi`, which a compiler lane reaches through its
# emission profile). Each table holds only the entries whose text changed AT
# that generation; a generation inherits every older generation's overrides in
# :class:`_LlvmDeclarationAbi` order (see :func:`_decls_for_flavor`), so an
# entry is written once, at the generation where its ABI changed. Keys MUST
# already exist in :data:`_INTRINSIC_DECLS`; only the declaration TEXT
# differs, so call-site ``_need(...)`` lookups stay flavor-agnostic.
#
# LLVM 21+ hosts (ROCm 7.2+).
_INTRINSIC_DECLS_LLVM22_OVERRIDES: Dict[str, str] = {
    "mfma.f32.16x16x32.fp8.fp8": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8("
        "i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.16x16x32.bf8.bf8": (
        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.bf8("
        "i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x16.fp8.fp8": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.fp8.fp8("
        "i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg)"
    ),
    "mfma.f32.32x32x16.bf8.bf8": (
        "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf8.bf8("
        "i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg)"
    ),
    "make.buffer.rsrc.p1": (
        "declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1("
        "ptr addrspace(1) nocapture readnone, i16, i64, i32)"
    ),
}

# LLVM 23 (ROCm 7.13+): only the intrinsics whose ABI changed again; the
# LLVM 22 overrides reach this generation through inheritance, never by
# copying. No intrinsic has an LLVM 23 text of its own today.
_INTRINSIC_DECLS_LLVM23_OVERRIDES: Dict[str, str] = {}

# LLVM 24 changes the named-barrier pointer ABI from LDS addrspace(3) to
# addrspace(15). Lowering inserts the matching addrspacecast at each call.
# The LLVM 22 overrides reach this generation through inheritance.
_INTRINSIC_DECLS_LLVM24_OVERRIDES: Dict[str, str] = {
    "s.barrier.init": (
        "declare void @llvm.amdgcn.s.barrier.init(ptr addrspace(15) nocapture, i32)"
    ),
    "s.barrier.signal.var": (
        "declare void @llvm.amdgcn.s.barrier.signal.var("
        "ptr addrspace(15) nocapture, i32)"
    ),
    "s.barrier.join": (
        "declare void @llvm.amdgcn.s.barrier.join(ptr addrspace(15) nocapture)"
    ),
    "s.wakeup.barrier": (
        "declare void @llvm.amdgcn.s.wakeup.barrier(ptr addrspace(15) nocapture)"
    ),
}


# Each declaration ABI generation's own overrides, one entry per member of
# :class:`_LlvmDeclarationAbi` (LLVM20 is the base table itself, so it
# overrides nothing). A dict, not a list: the order of inheritance comes from
# the enum's member order alone.
_INTRINSIC_DECL_OVERRIDES_BY_ABI: Dict[_LlvmDeclarationAbi, Dict[str, str]] = {
    _LlvmDeclarationAbi.LLVM20: {},
    _LlvmDeclarationAbi.LLVM22: _INTRINSIC_DECLS_LLVM22_OVERRIDES,
    _LlvmDeclarationAbi.LLVM23: _INTRINSIC_DECLS_LLVM23_OVERRIDES,
    _LlvmDeclarationAbi.LLVM24: _INTRINSIC_DECLS_LLVM24_OVERRIDES,
}


def _decls_for_flavor(flavor: str) -> Dict[str, str]:
    """The declaration table a lowering at ``flavor`` resolves against.

    The rule, in one place: the base table, then the overrides of every
    declaration ABI generation up to and including the one ``flavor``'s
    emission profile selects, oldest first in :class:`_LlvmDeclarationAbi`
    order, then the declaration of every
    :data:`~rocke.core.isa.matrix_calls.MATRIX_CALLS` entry whose key is not
    already present (``MatrixCall.declaration`` derives it for ``flavor``). A
    newer generation's entry replaces an older one's text; a key keeps the
    position it first appeared at. An unknown flavor is refused by
    :func:`_emission_profile`.

    Insertion order of ``_INTRINSIC_DECLS`` is preserved: it drives the emit
    order in ``finalize``, so the result is byte-significant.

    Kept as one copy because there are two readers -- ``_Lowerer.__init__``
    and :func:`check_arch_domain_in_ir`, which needs the table without a
    lowerer to ask. The C++ engine resolves the same chain in
    ``rocke_ll_decl_text`` / ``rocke_ll_decl_at`` (``cpp/core/lower_llvm/data.cpp``).
    """
    from .isa.matrix_calls import MATRIX_CALLS

    abi = _emission_profile(flavor).declaration_abi
    generations = list(_LlvmDeclarationAbi)
    decls = dict(_INTRINSIC_DECLS)
    for inherited in generations[: generations.index(abi) + 1]:
        decls.update(_INTRINSIC_DECL_OVERRIDES_BY_ABI[inherited])
    for call in MATRIX_CALLS.values():
        decls.setdefault(call.key, call.declaration(flavor))
    return decls


def check_arch_domain_in_ir(ir_text: str, arch: str, flavor: Optional[str]) -> None:
    """Run the arch-domain lane over already-emitted IR.

    The C++ engine checks the table at its own demand chokepoint, but it has no
    warning channel: it can refuse a kernel, not report one. So after a
    successful C++ lowering this pass does the reporting, from what came out,
    and doubles as a check that the engine refused what it had to.

    The declare -> key mapping is exact, not heuristic -- ``finalize`` emits
    declares verbatim from the flavor's table and the C++ engine is held to
    byte-identity with it. A line that is not a table value belongs to
    something never measured (the dynamic ``llvm.smax.v<N>i<W>`` declares),
    which is silence by the same rule as the rest of the lane.

    It need not be one-to-one, though: nothing stops two keys of a flavor's
    table from resolving to the same declare line (no committed table has such
    a pair today). Identical declare text means the same LLVM intrinsic, so
    such keys would be aliases for one declaration and the IR could not say
    which of them the kernel demanded. Picking one would name the
    wrong table row half the time, so every negative alias is reported, each
    against its own cell -- which is also what keeps a waiver on one alias from
    silencing the other.

    Refusing is judged more carefully than reporting, because refusing wrongly
    blocks a kernel. The engine lowered this one, so whichever alias it demanded
    was acceptable to it: if any alias sharing the declare is not an unwaived
    negative, that one may be the demanded key and the engine was right, and
    refusing over its sibling would overrule a waiver on a key the kernel never
    asked for. Only when every alias is an unwaived negative could none of them
    account for the engine having lowered it, and only then is this pass's
    refusal evidence that the extension was built from a different table.
    """
    from .arch import domain as arch_domain

    mode = arch_domain.mode()
    if mode == arch_domain.MODE_OFF:
        return
    table = arch_domain.load(flavor if flavor is not None else _resolve_llvm_flavor())
    if table is None:
        return
    by_decl: Dict[str, List[str]] = {}
    for key, decl in _decls_for_flavor(table.flavor).items():
        by_decl.setdefault(decl, []).append(key)
    for line in ir_text.splitlines():
        if not line.startswith("declare "):
            continue
        aliases = sorted(by_decl.get(line.strip(), ()))
        negative = []
        for key in aliases:
            cell = table.lookup(key, arch)
            if cell is not None and arch_domain.is_negative(cell.status):
                negative.append((key, cell))
        waived_keys = {
            key for key, _ in negative if arch_domain.is_waived(key, arch, table.flavor)
        }
        # Some alias could account for the engine having lowered this declare.
        accounted_for = len(negative) < len(aliases) or bool(waived_keys)
        for key, cell in negative:
            waived = key in waived_keys
            if mode == arch_domain.MODE_ERROR and not waived and not accounted_for:
                refusal = ArchDomainError(
                    key, arch, table.flavor, cell.status, cell.evidence
                )
                if hasattr(refusal, "add_note"):
                    refusal.add_note(
                        "The C++ engine emitted this declare instead of refusing "
                        "it, so the rocke_engine extension was built from a "
                        "different table than this checkout's: rebuild it."
                    )
                raise refusal
            warnings.warn(
                ArchDomainWarning(
                    key, arch, table.flavor, cell.status, cell.evidence, waived=waived
                ),
                stacklevel=4,
            )


# Declaration key of the K=128 f8f6f4 MFMA (A and B as ``<8 x i32>``). The key is
# the intrinsic name without the ``llvm.amdgcn.`` prefix, as for the 32x32x64 key.
_F8F6F4_16X16X128_KEY = "mfma.scale.f32.16x16x128.f8f6f4.v8i32.v8i32"


class _BufferAccessForm(NamedTuple):
    """The raw buffer intrinsic form that moves one access of a given width."""

    suffix: str  # the intrinsic's type suffix: raw.ptr.buffer.load.<suffix>
    llvm_type: str  # the integer type the access is loaded or stored as
    load_hint: str  # the name hint of the loaded integer


# One form per buffer access width in bytes (core/ir.py _BUFFER_ACCESS_BYTES).
_BUFFER_ACCESS_FORMS: dict[int, _BufferAccessForm] = {
    1: _BufferAccessForm("i8", "i8", "bli8"),
    2: _BufferAccessForm("i16", "i16", "bli16"),
    4: _BufferAccessForm("i32", "i32", "bli32"),
    8: _BufferAccessForm("v2i32", "<2 x i32>", "blv2"),
    16: _BufferAccessForm("v4i32", "<4 x i32>", "blv4"),
}


def _llvm_type(t: Type) -> str:
    """Map an IR Type to its LLVM IR textual form."""
    if isinstance(t, PtrType):
        if t.space == "global":
            return "ptr addrspace(1)"
        if t.space == "lds":
            return "ptr addrspace(3)"
        if t.space == "constant":
            return "ptr addrspace(4)"
        return "ptr"
    if isinstance(t, VectorType):
        return f"<{t.count} x {_llvm_type(t.elem)}>"
    if isinstance(t, SmemType):
        # The value-level type of a smem allocation token is "the pointer
        # to its base", since uses GEP into it.
        return "ptr addrspace(3)"
    # No packed-only type has an entry: core/ir.py _refuse_packed_only_value
    # keeps its values out of the IR.
    if t.name == "i1":
        return "i1"
    if t.name in ("i8", "u8"):
        # LLVM integers carry no sign; signedness lives in the operations.
        return "i8"
    if t.name == "i16":
        return "i16"
    if t.name in ("i32", "tf32"):
        return "i32"
    if t.name == "i64":
        return "i64"
    if t.name == "f16":
        return "half"
    if t.name == "bf16":
        return "bfloat"
    if t.name == "fp8e4m3":
        return "i8"
    if t.name == "bf8e5m2":
        return "i8"
    if t.name == "f32":
        return "float"
    if t.name == "f64":
        return "double"
    raise NotImplementedError(f"no LLVM mapping for type {t!r}")


def _llvm_loop_carried_type(t: Type) -> str:
    """Render an admitted ``scf.for`` carry with the canonical type renderer."""
    if isinstance(t, VectorType):
        if t.count <= 0:
            raise ValueError(
                f"scf.for loop-carried vector type {t.name!r} must have a positive width"
            )
        if isinstance(t.elem, (PtrType, SmemType, VectorType)):
            raise NotImplementedError(
                f"scf.for loop-carried type {t.name!r} is unsupported; "
                "expected a scalar or vector of scalar values"
            )
    elif isinstance(t, (PtrType, SmemType)):
        raise NotImplementedError(
            f"scf.for loop-carried type {t.name!r} is unsupported; "
            "expected a scalar or vector of scalar values"
        )
    try:
        return _llvm_type(t)
    except NotImplementedError as exc:
        raise NotImplementedError(
            f"scf.for loop-carried type {t.name!r} has no LLVM mapping"
        ) from exc


def _ops_in_region(region: Region) -> Iterator[Op]:
    """Yield every op of ``region`` in order, each followed by the ops of the
    regions nested in it (an ``scf.if`` body, an if/else branch, an inner loop
    body), to any depth."""
    for op in region.ops:
        yield op
        for nested in op.regions:
            yield from _ops_in_region(nested)


def _loop_block_values(loop: Op) -> tuple[Value | None, list[Value]]:
    """Return the induction variable and the carried values of the ``scf.for``
    ``loop`` that its body reads, nested regions included.

    The loop does not hold these values; they are found as operands of the
    body's ops. A value the body never reads is not returned (the induction
    variable is then ``None``).
    """
    iv_name = loop.attrs["iv"]
    carried_names = {meta["name"] for meta in loop.attrs.get("iter_args", [])}
    iv: Value | None = None
    carried: list[Value] = []
    for body_op in _ops_in_region(loop.regions[0]):
        for operand in body_op.operands:
            if operand.op is not loop:
                continue
            if operand.name == iv_name:
                iv = operand
            elif operand.name in carried_names and operand not in carried:
                carried.append(operand)
    return iv, carried


def _scf_iter_llvm_types(op: Op) -> list[str]:
    """Render the LLVM type of each value the ``scf.for`` ``op`` carries.

    ``_scf_for_error`` has checked that the counts of carried values agree and
    that the ``iter_args`` metadata describes them.
    """
    return [_llvm_loop_carried_type(init.type) for init in op.operands[3:]]


def _param_llvm_type(p: Param) -> str:
    """LLVM text for a kernel parameter, honouring the ``addr_space`` override.

    A ``PtrType`` param may be pinned to a different address space than its IR
    type says (P17: descriptor tables ask for ``addrspace(4)``). The function
    header and any call site passing that param must name the same type, so
    both go through here.
    """
    if isinstance(p.type, PtrType):
        ovr = p.attrs.get("addr_space")
        if ovr == "constant":
            return "ptr addrspace(4)"
        if ovr == "global":
            return "ptr addrspace(1)"
    return _llvm_type(p.type)


def _llvm_syncscope(scope: str) -> str:
    """Render a fence / flag-op scope as an LLVM ``syncscope`` clause.

    ``system`` is LLVM's default scope and has no textual clause.
    """
    if scope == "system":
        return ""
    return f' syncscope("{scope}")'


def _escape_llvm_asm_string(s: str) -> str:
    r"""Escape a Python string for an LLVM IR asm/string literal.

    LLVM textual string literals only allow printable ASCII verbatim; every
    other byte (and ``"`` / ``\``) must be written as a ``\XX`` hex escape.
    This matters for multi-statement inline-asm templates: a real newline
    separating two instructions must become ``\0A`` (a literal newline char
    would split the IR line; the AMDGPU ``;`` is a comment, not a separator).
    """
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\5C")
        elif ch == '"':
            out.append("\\22")
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
        else:
            out.append(f"\\{o:02X}")
    return "".join(out)


def _smem_storage_type(t: SmemType) -> str:
    """LLVM aggregate type for a smem allocation: nested arrays of halves/floats."""
    inner = _llvm_type(t.elem)
    out = inner
    for d in reversed(t.shape):
        out = f"[{d} x {out}]"
    return out


# Alignment of the single LDS pool global that backs every smem allocation.
# No segment can be aligned more strictly than the pool it lives in. Public:
# the fused-MoE LDS budget (instances/common/_moe_fused_mega_lds.py) bounds
# the pool with it. The C++ engine's twin is ROCKE_SMEM_POOL_ALIGN
# (rocke/lower_llvm.h).
SMEM_POOL_ALIGN = 16


def _lds_access_align(op: Op) -> int | None:
    """Return the ``align N`` (bytes) that ``op`` claims on its LDS access.

    This is the one home of the alignment every typed smem load / store
    emits through a pool segment. The emitters print this value, and the pool
    layout aligns each segment's offset to the largest value its accesses
    claim, so a claim is never larger than what the segment base guarantees.
    (The in-segment index is the kernel author's responsibility: a vector
    access must start at a multiple of its claim.)

    A vector access wider than the pool alignment (``<8 x float>`` is 32
    bytes) claims the pool alignment: no segment can be aligned more strictly
    than the pool it lives in, and LDS instructions need no more than 16.

    Returns ``None`` for an op that makes no alignment claim on an smem
    operand (intrinsic and raw-pointer LDS paths carry no ``align``). Raises
    ``TypeError`` for a store whose ``align`` attribute is not an integer
    (``True`` and ``8.0`` included) and ``ValueError`` for one that is not a
    positive power of two: capping or converting it would hide an invalid
    claim.
    """
    natural = _lds_natural_align(op)
    return None if natural is None else min(natural, SMEM_POOL_ALIGN)


def _lds_natural_align(op: Op) -> int | None:
    """The natural alignment of ``op``'s LDS access, before the pool cap."""
    name = op.name
    if name == "tile.smem_store":
        # One store of the whole value, which may be a vector: smem_store_vN
        # routes n=1 here whatever the value's type. n=1 is the scalar store
        # and records no align, so a vector stored whole promises nothing about
        # its index beyond element alignment, which is all it claims.
        return type_bytes(element_type(op.operands[-1].type))
    if name == "tile.smem_store_vN":
        vec = int(op.attrs["vec"])
        elem = element_type(op.operands[-1].type)
        align = align_attr(op)
        if align is None:
            return smem_vector_access_align(op.operands[0].type, vec, elem)
        return align
    if name == "tile.smem_load_vN":
        return smem_vector_access_align(
            op.operands[0].type, int(op.attrs["vec"]), element_type(op.result.type)
        )
    if name in ("tile.smem_store_vN_f32", "tile.smem_load_vN_f32"):
        return vector_access_align(int(op.attrs["vec"]), F32)
    if name == "tile.smem_load_v4":
        # One scalar load per element.
        return type_bytes(element_type(op.result.type))
    if name == "tile.smem_store_distributed":
        # One scalar store per element of the stored values.
        return type_bytes(element_type(op.operands[-1].type))
    return None


# ----------------------------- block model -------------------------------


@dataclass
class _Block:
    label: str
    lines: List[str] = field(default_factory=list)
    terminated: bool = False

    def emit(self, line: str) -> None:
        if self.terminated:
            raise RuntimeError(
                f"block {self.label!r} already terminated; cannot emit {line!r}"
            )
        self.lines.append(line)


# --------------------------- debug metadata -------------------------------

# LLVM drops every ``!dbg`` attachment in a module that does not carry this
# flag, silently and with no diagnostic, so it is not optional.
_DEBUG_INFO_VERSION = 3

# ``finalize`` hardcodes low metadata ids for the AMDGPU markers (fp-atomic,
# agent scope). Debug nodes start above them and are numbered in a fixed
# allocation order, so the C++ engine can reproduce the same bytes when it is
# taught to emit debug info too.
_DEBUG_MD_BASE = 10


def _escape_md_string(text: str) -> str:
    r"""Escape ``text`` for an LLVM metadata string literal.

    LLVM textual string literals keep printable ASCII verbatim and write every
    other byte (and ``"`` / ``\``) as a ``\XX`` hex escape. Paths are encoded
    as UTF-8 first so this matches the C++ walk over ``unsigned char``.
    """

    out = []
    for b in text.encode("utf-8"):
        if b == 0x5C:
            out.append("\\5C")
        elif b == 0x22:
            out.append("\\22")
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append(f"\\{b:02X}")
    return "".join(out)


def _di_file(path: str) -> str:
    directory, filename = os.path.split(path)
    return (
        f'!DIFile(filename: "{_escape_md_string(filename)}", '
        f'directory: "{_escape_md_string(directory)}")'
    )


class _Frame(NamedTuple):
    """One authoring call-stack entry parsed out of an ``Op.loc``."""

    path: str
    line: int
    col: int
    func: str


def _parse_frame(text: str) -> Optional[_Frame]:
    """Parse ``"<path>:<line>[:<col>[:<func>]]"``.

    Fields are taken from the right and validated rather than split positionally,
    so a path that itself contains a colon still parses.
    """

    parts = text.split(":")
    if len(parts) < 2:
        return None
    func = ""
    if not parts[-1].isdigit():
        func = parts.pop()
    col = 0
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        col = int(parts.pop())
    if len(parts) < 2 or not parts[-1].isdigit():
        return None
    line = int(parts.pop())
    path = ":".join(parts)
    if not path:
        return None
    return _Frame(path, line, col, func)


def _parse_loc(loc: str) -> List[_Frame]:
    """Parse an ``Op.loc`` into its call-stack frames, innermost first.

    Accepts both the single-frame form (``"file:line"``, which is what a
    hand-written or externally supplied location looks like) and the captured
    chain form (``"file:line:col:func;..."``). Frame separators are unescaped
    ``;``; a semicolon in a path is stored as ``\\;``.
    """

    frames = []
    for part in split_loc(loc):
        frame = _parse_frame(part)
        if frame is not None:
            frames.append(frame)
    return frames


class _DebugInfo:
    """Line-table debug metadata assembled from the ``Op.loc`` of lowered ops.

    Line tables only (``emissionKind: LineTablesOnly``): enough for a profiler
    to map a program counter back to the Python line that emitted it, without
    the variable and type DWARF a source-level debugger would want. That keeps
    the metadata small and, as measured, leaves codegen untouched.
    """

    def __init__(self, kernel_name: str) -> None:
        self._kernel_name = kernel_name
        self._flag_id = _DEBUG_MD_BASE
        self._empty_id = _DEBUG_MD_BASE + 1
        self._subroutine_id = _DEBUG_MD_BASE + 2
        self._primary_file_id = _DEBUG_MD_BASE + 3
        self._cu_id = _DEBUG_MD_BASE + 4
        self.subprogram_id = _DEBUG_MD_BASE + 5
        self._next_id = _DEBUG_MD_BASE + 6
        self._primary_file: Optional[str] = None
        self._primary_line = 0
        self._file_ids: Dict[str, int] = {}
        self._block_ids: Dict[str, int] = {}
        self._inlined_subprograms: Dict[Tuple[str, str], int] = {}
        self._locations: Dict[Tuple[_Frame, int, Optional[int]], int] = {}
        # Rendered in allocation order, which is also id order.
        self._nodes: List[str] = []

    @property
    def has_locations(self) -> bool:
        return self._primary_file is not None

    def _alloc(self) -> int:
        mid = self._next_id
        self._next_id += 1
        return mid

    def _file_id(self, path: str) -> int:
        if path == self._primary_file:
            return self._primary_file_id
        existing = self._file_ids.get(path)
        if existing is not None:
            return existing
        file_id = self._alloc()
        self._nodes.append(f"!{file_id} = {_di_file(path)}")
        self._file_ids[path] = file_id
        return file_id

    def _lexical_block_id(self, path: str) -> int:
        """Scope for a lone frame in a file other than the kernel's own.

        DILexicalBlockFile is LLVM's node for code whose source file differs from
        the enclosing function's -- what clang emits for ``#line``. Used only when
        a location arrived without a call stack, so there is no callee function to
        name; a captured chain uses real inlined subprograms instead.
        """

        if path == self._primary_file:
            return self.subprogram_id
        existing = self._block_ids.get(path)
        if existing is not None:
            return existing
        file_id = self._file_id(path)
        scope_id = self._alloc()
        self._nodes.append(
            f"!{scope_id} = !DILexicalBlockFile(scope: !{self.subprogram_id}, "
            f"file: !{file_id}, discriminator: 0)"
        )
        self._block_ids[path] = scope_id
        return scope_id

    def _inlined_subprogram_id(self, frame: _Frame) -> int:
        """A DISubprogram for a Python function the kernel was built through.

        One per (file, function) rather than per call site, so repeated calls
        share it -- which is what lets a viewer group instructions by the
        function that emitted them.
        """

        key = (frame.path, frame.func)
        existing = self._inlined_subprograms.get(key)
        if existing is not None:
            return existing
        file_id = self._file_id(frame.path)
        mid = self._alloc()
        self._inlined_subprograms[key] = mid
        name = _escape_md_string(frame.func or "<anonymous>")
        self._nodes.append(
            f'!{mid} = distinct !DISubprogram(name: "{name}", scope: !{file_id}, '
            f"file: !{file_id}, line: {frame.line}, type: !{self._subroutine_id}, "
            f"scopeLine: {frame.line}, spFlags: DISPFlagDefinition, "
            f"unit: !{self._cu_id})"
        )
        return mid

    def location_id(self, loc: str) -> Optional[int]:
        """Intern ``loc`` and return the id of the innermost ``!DILocation``.

        A captured call stack becomes a chain of DILocations linked by
        ``inlinedAt``, exactly how LLVM represents an inlined C++ call: the
        instruction points at the line that emitted it, and following the chain
        gives the call sites that led there. The outermost frame is scoped to the
        kernel's own subprogram, which is what LLVM requires of the end of an
        inlining chain.
        """

        frames = _parse_loc(loc)
        if not frames:
            return None
        outermost = frames[-1]
        if self._primary_file is None:
            # The outermost frame is the kernel builder's own entry point, so it
            # is the natural file for the compile unit and the subprogram.
            self._primary_file = outermost.path
            self._primary_line = outermost.line
        elif outermost.path == self._primary_file:
            self._primary_line = min(self._primary_line, outermost.line)

        parent: Optional[int] = None
        for depth, frame in enumerate(reversed(frames)):
            if depth == 0:
                scope = self._lexical_block_id(frame.path)
            else:
                scope = self._inlined_subprogram_id(frame)
            key = (frame, scope, parent)
            cached = self._locations.get(key)
            if cached is None:
                cached = self._alloc()
                tail = f", inlinedAt: !{parent}" if parent is not None else ""
                self._nodes.append(
                    f"!{cached} = !DILocation(line: {frame.line}, "
                    f"column: {frame.col}, scope: !{scope}{tail})"
                )
                self._locations[key] = cached
            parent = cached
        return parent

    @staticmethod
    def annotate(lines: List[str], start: int, dbg: int) -> None:
        """Attach ``!dbg !dbg`` to instructions appended from ``start`` onward."""

        for i in range(start, len(lines)):
            line = lines[i]
            stripped = line.strip()
            if not stripped or stripped.startswith(";"):
                continue
            if ", !dbg !" in line:
                # A nested op already claimed this line with a tighter
                # location; the innermost one is the useful one.
                continue
            lines[i] = f"{line}, !dbg !{dbg}"

    def render(self) -> List[str]:
        if self._primary_file is None:
            return []
        # The subprogram stands in for the kernel builder function, so anchor it
        # at the earliest line seen in the primary file.
        line = max(1, self._primary_line)
        return [
            f"!llvm.module.flags = !{{!{self._flag_id}}}",
            f"!llvm.dbg.cu = !{{!{self._cu_id}}}",
            "",
            f'!{self._flag_id} = !{{i32 2, !"Debug Info Version", '
            f"i32 {_DEBUG_INFO_VERSION}}}",
            f"!{self._empty_id} = !{{}}",
            f"!{self._subroutine_id} = !DISubroutineType(types: !{self._empty_id})",
            f"!{self._primary_file_id} = {_di_file(self._primary_file)}",
            f"!{self._cu_id} = distinct !DICompileUnit(language: DW_LANG_Python, "
            f'file: !{self._primary_file_id}, producer: "rocke", isOptimized: true, '
            f"runtimeVersion: 0, emissionKind: LineTablesOnly)",
            f'!{self.subprogram_id} = distinct !DISubprogram(name: "{self._kernel_name}", '
            f"scope: !{self._primary_file_id}, file: !{self._primary_file_id}, "
            f"line: {line}, type: !{self._subroutine_id}, scopeLine: {line}, "
            f"spFlags: DISPFlagDefinition, unit: !{self._cu_id})",
            *self._nodes,
            "",
        ]


# ----------------------------- lowerer -----------------------------------

# bf16 as the i16 lanes the TF32 split saturates on (``_split_f32_to_bf16``): the
# largest finite bf16 has magnitude pattern 0x7f7f, and the sign bit is LLVM's
# signed i16 literal for 0x8000.
_BF16_MAX_FINITE = 0x7F7F
_BF16_SIGN_BIT = -0x8000


def _mma_op_id(op: Op) -> str:
    """The op_id of an MMA op; MMA ops reach their handlers as ``tile.<op_id>``."""
    if not op.name.startswith("tile."):
        raise ValueError(f"{op.name!r} is not an MMA op named 'tile.<op_id>'")
    return op.name.removeprefix("tile.")


class _OpTargetFact(enum.Enum):
    """The recorded target fact that admits an LLVM-23-only operation.

    Each value is the ``arch_specs.json`` field as error messages name it.
    ``memory.*`` flags name one hardware feature each. ``target_family
    gfx12_cdna`` covers the instructions no flag records: the split and named
    barriers, ``s_setreg`` (hardware-register field layouts differ between
    families), ``global_load_tr16_b128`` and ``global_store_async_from_lds``.
    Mirrored by ``rocke_ll_target_fact_t`` in the C++ engine.
    """

    TDM = "memory.has_tdm"
    CLUSTER_LAUNCH = "memory.has_cluster_launch"
    MULTICAST_LOAD = "memory.has_multicast_load"
    SCALAR_DATA_PREFETCH = "memory.has_scalar_data_prefetch"
    GLOBAL_PREFETCH = "memory.has_global_prefetch"
    GFX12_CDNA_FAMILY = "target_family gfx12_cdna"

    def holds_for(self, arch) -> bool:
        """Whether ``arch`` (an :class:`ArchTarget`) records this fact."""
        memory = arch.memory
        return {
            _OpTargetFact.TDM: memory.has_tdm,
            _OpTargetFact.CLUSTER_LAUNCH: memory.has_cluster_launch,
            _OpTargetFact.MULTICAST_LOAD: memory.has_multicast_load,
            _OpTargetFact.SCALAR_DATA_PREFETCH: memory.has_scalar_data_prefetch,
            _OpTargetFact.GLOBAL_PREFETCH: memory.has_global_prefetch,
            _OpTargetFact.GFX12_CDNA_FAMILY: arch.target_family == "gfx12_cdna",
        }[self]


def _has_nsw(op: Op) -> bool:
    """Whether the lowered integer ``add`` / ``sub`` / ``mul`` carries ``nsw``.

    ``nsw`` makes a signed overflow poison, as C does for signed types;
    unsigned values wrap modulo 2**N, and a ``wrap="nuw"`` add carries ``nuw``.
    """
    return not _is_unsigned(op.result.type) and op.attrs.get("wrap") != "nuw"


_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1

# Ops whose result is the same in every lane of a wave, whatever the operands.
_WAVE_UNIFORM_OPS = frozenset(
    {
        "gpu.block_id",
        "gpu.cluster_id",
        "gpu.cluster_workgroup_id",
        "gpu.cluster_workgroup_max_id",
        "gpu.cluster_workgroup_flat_id",
        "gpu.cluster_workgroup_max_flat_id",
        "tile.readfirstlane",
        "tile.readlane",
        "tile.wave_all",
        "tile.wave_any",
        "tile.wave_ballot",
        "tile.wave_reduce",
    }
)
# Ops outside ``arith`` that compute their result from their operands alone
# (every ``arith`` op does).
_PURE_OPS = frozenset(
    {"tile.global_ptr_add", "tile.global_ptr_to_i64", "tile.pin_sgpr"}
)

# Bytes per element of the scalar types a global access GEPs over.
_GEP_ELEM_BYTES = {
    "i8": 1,
    "i16": 2,
    "half": 2,
    "bfloat": 2,
    "i32": 4,
    "float": 4,
    "i64": 8,
    "double": 8,
}

# Declared on first use by a split global address (``_Lowerer._global_gep``).
_READFIRSTLANE_P1 = "readfirstlane.p1"
_READFIRSTLANE_P1_DECL = (
    "declare ptr addrspace(1) @llvm.amdgcn.readfirstlane.p1(ptr addrspace(1))"
)

# Bits of a scalar IR type held in vector registers. An i1 is a lane mask in
# scalar registers; a type not listed counts as 32 bits.
_REGISTER_BITS = {
    "i1": 0,
    "i4": 4,
    "u4": 4,
    "i8": 8,
    "u8": 8,
    "fp8e4m3": 8,
    "bf8e5m2": 8,
    "i16": 16,
    "f16": 16,
    "bf16": 16,
    "i32": 32,
    "f32": 32,
    "tf32": 32,
    "i64": 64,
    "f64": 64,
}


def _register_words(t: Type) -> int:
    """32-bit vector-register words one lane needs to hold a value of ``t``."""
    if isinstance(t, SmemType):
        return 0
    if isinstance(t, PtrType):
        return 1 if t.space == "lds" else 2
    if isinstance(t, VectorType):
        bits = t.count * _REGISTER_BITS.get(t.elem.name, 32)
    else:
        bits = _REGISTER_BITS.get(t.name, 32)
    return (bits + 31) // 32


def _i32_constant(v: Value) -> Optional[int]:
    """The value of an i32 ``arith.constant``, else None."""
    op = v.op
    if op is None or op.name != "arith.constant" or v.type.name != "i32":
        return None
    return int(op.attrs["value"])


def _trunc_div(a: int, b: int) -> int:
    """``a / b`` rounded toward zero, as ``sdiv`` computes it."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


class _IndexFacts:
    """Which values of a kernel are wave-uniform, and bounds on its i32 values.

    Serves :meth:`_Lowerer._global_gep`. A value is *uniform* when it is the
    same in every lane of a wave: a kernel argument, a constant, a workgroup
    id, a cross-lane result, an ``scf.for`` counter with uniform bounds, a
    loop-carried value whose initial and yielded values are uniform, and a pure
    op (any ``arith`` op) of uniform operands. A loaded value never is.

    The *bounds* ``(lo, hi)`` of an i32 value hold in every execution in which
    the value is not poison. They come from constants, the thread and lane ids
    (the launch contract keeps a thread id below the kernel's
    ``max_workgroup_size``, which LLVM assumes too), ``scf.for`` bounds, and
    the semantics of each integer op. ``arith.assume_range`` is looked
    through, not trusted: nothing checks its claim. Only i32 values get
    bounds, so every bound the C++ mirror computes fits a 64-bit integer.

    ``live_through_words`` is the largest live-through vector state of any
    ``scf.for``: the 32-bit words per lane of the non-uniform values the loop
    carries, plus those it reads from outside its body.

    Built before lowering starts, because the unrolled-loop lowering renames
    values while it runs and a loop's counter and carried values are told apart
    by name. Facts are keyed by value identity. Mirrored by
    ``cpp/core/lower_llvm/index_facts.cpp``.
    """

    def __init__(self, kernel: KernelDef, wave_size: int) -> None:
        self._params = frozenset(f"%{p.name}" for p in kernel.params)
        self._thread_id_max = kernel.max_workgroup_size - 1
        self._lane_id_max = wave_size - 1
        self._facts: Dict[int, Tuple[Value, bool, Optional[Tuple[int, int]]]] = {}
        # id(scf.for op) -> its counter and carried values, by name.
        self._block_values: Dict[int, Dict[str, Value]] = {}
        # Loops are the scf.for ops lowered as LLVM loops (not unrolled): the
        # innermost one around each value's definition, and around each loop.
        self._loop_of: Dict[int, Optional[int]] = {}
        self._parent_loop: Dict[int, Optional[int]] = {}
        self._loops: List[Optional[int]] = [None]
        self._find_block_values(kernel.body)
        self._visit(kernel.body)
        self.live_through_words = self._max_loop_words(kernel.body)

    def uniform(self, v: Value) -> bool:
        fact = self._facts.get(id(v))
        if fact is not None and fact[0] is v:
            return fact[1]
        if v.op is None:
            return v.name in self._params
        return v.op.name == "arith.constant"

    def bounds(self, v: Value) -> Optional[Tuple[int, int]]:
        """Bounds of an i32 ``v`` (the full i32 range when nothing tighter is
        known); None for any other type."""
        if v.type.name != "i32":
            return None
        fact = self._facts.get(id(v))
        if fact is not None and fact[0] is v and fact[2] is not None:
            return fact[2]
        c = _i32_constant(v)
        if c is not None and _I32_MIN <= c <= _I32_MAX:
            return (c, c)
        return (_I32_MIN, _I32_MAX)

    def split_index(self, idx: Value) -> Optional[Tuple[List[Value], Value]]:
        """``idx`` as wave-uniform terms plus one per-lane term, or None.

        The sum is taken apart only through ``nsw`` adds, which compute the
        exact integer sum whenever it is not poison (and a poison index makes
        the access undefined), and through range markers. A uniform subtree is
        one term, and so is the per-lane subtree left over. None unless exactly
        one per-lane term remains.
        """
        uniform: List[Value] = []
        lane: Optional[Value] = None
        stack = [idx]
        while stack:
            v = stack.pop()
            op = v.op
            if self.uniform(v):
                uniform.append(v)
            elif op is not None and op.name == "arith.assume_range":
                stack.append(op.operands[0])
            elif op is not None and op.name == "arith.add" and _has_nsw(op):
                stack.extend(reversed(op.operands))
            elif lane is None:
                lane = v
            else:
                return None
        if lane is None:
            return None
        return uniform, lane

    def lane_hoistable(self, terms: List[Value], lane: Value) -> bool:
        """Whether some loop varies a uniform term but not the per-lane term:
        there LLVM's LICM reassociates ``base[uniform][lane]`` into
        ``base[lane][uniform]`` and hoists ``base[lane]``, a 64-bit per-lane
        pointer."""
        around_lane = set()
        loop = self._loop_of.get(id(lane))
        while loop is not None:
            around_lane.add(loop)
            loop = self._parent_loop[loop]
        for t in terms:
            loop = self._loop_of.get(id(t))
            if loop is not None and loop not in around_lane:
                return True
        return False

    def _record(
        self, v: Value, uniform: bool, bounds: Optional[Tuple[int, int]]
    ) -> None:
        self._facts[id(v)] = (v, uniform, bounds)

    def _find_block_values(self, region: Region) -> None:
        for op in region.ops:
            for v in op.operands:
                loop = v.op
                if (
                    loop is not None
                    and loop.name == "scf.for"
                    and not any(v is r for r in loop.results)
                ):
                    self._block_values.setdefault(id(loop), {})[v.name] = v
            for inner in op.regions:
                self._find_block_values(inner)

    def _visit(self, region: Region) -> None:
        for op in region.ops:
            for r in op.results:
                self._loop_of[id(r)] = self._loops[-1]
            if op.name == "scf.for":
                self._visit_for(op)
                continue
            for inner in op.regions:
                self._visit(inner)
            if len(op.results) == 1:
                self._record(op.result, self._op_uniform(op), self._op_bounds(op))

    def _visit_for(self, op: Op) -> None:
        lower, upper, step = op.operands[:3]
        num_iter = int(op.attrs.get("num_iter_args", 0))
        inits = op.operands[3 : 3 + num_iter]
        body = op.regions[0]
        values = self._block_values.get(id(op), {})
        # _Lowerer._op_scf_for unrolls exactly these loops.
        unrolled = op.attrs.get("unroll", False) and all(
            v.op is not None and v.op.name == "arith.constant"
            for v in (lower, upper, step)
        )
        if not unrolled:
            self._parent_loop[id(op)] = self._loops[-1]
            self._loops.append(id(op))
        for v in values.values():
            self._loop_of[id(v)] = self._loops[-1]
        counted = all(self.uniform(v) for v in (lower, upper, step))
        iv = values.get(op.attrs.get("iv"))
        if iv is not None:
            self._record(iv, counted, self._counter_bounds(iv, lower, upper, step))
        carried = [
            values.get(m.get("name")) if isinstance(m, dict) else None
            for m in op.attrs.get("iter_args", [])
        ]
        yielded = next(
            (o.operands for o in reversed(body.ops) if o.name == "scf.yield"), []
        )
        # A carried value is uniform if its initial value is and every yield
        # is; assume so, then drop the assumption where a yield disagrees.
        assumed = [counted and self.uniform(v) for v in inits]
        while True:
            for v, u in zip(carried, assumed):
                if v is not None:
                    self._record(v, u, None)
            self._visit(body)
            held = [
                u and i < len(yielded) and self.uniform(yielded[i])
                for i, u in enumerate(assumed)
            ]
            if held == assumed:
                break
            assumed = held
        if not unrolled:
            self._loops.pop()
        for r, u in zip(op.results, assumed):
            self._record(r, u, None)

    def _max_loop_words(self, region: Region) -> int:
        best = 0
        for op in region.ops:
            if op.name == "scf.for":
                best = max(best, self._loop_words(op))
            for inner in op.regions:
                best = max(best, self._max_loop_words(inner))
        return best

    def _loop_words(self, loop: Op) -> int:
        """Words of the non-uniform values ``loop`` carries or reads from
        outside its body, each value counted once."""
        inside: Set[int] = set()
        self._collect_defined(loop.regions[0], inside)
        block = self._block_values.get(id(loop), {})
        inside.update(id(v) for v in block.values())
        iv = loop.attrs.get("iv")
        words = sum(
            _register_words(v.type)
            for name, v in block.items()
            if name != iv and not self.uniform(v)
        )
        seen: Set[int] = set()
        stack = [loop.regions[0]]
        while stack:
            for op in stack.pop().ops:
                for v in op.operands:
                    if id(v) in inside or id(v) in seen:
                        continue
                    seen.add(id(v))
                    if not self.uniform(v):
                        words += _register_words(v.type)
                stack.extend(op.regions)
        return words

    def _collect_defined(self, region: Region, out: Set[int]) -> None:
        """Add the values defined in ``region``: op results and the counters
        and carried values of nested loops."""
        for op in region.ops:
            out.update(id(r) for r in op.results)
            if op.name == "scf.for":
                out.update(id(v) for v in self._block_values.get(id(op), {}).values())
            for inner in op.regions:
                self._collect_defined(inner, out)

    def _counter_bounds(
        self, iv: Value, lower: Value, upper: Value, step: Value
    ) -> Optional[Tuple[int, int]]:
        # The body runs for lower <= iv < upper when the step is positive.
        if iv.type.name != "i32":
            return None
        lo_b, hi_b, step_b = self.bounds(lower), self.bounds(upper), self.bounds(step)
        if lo_b is None or hi_b is None or step_b is None or step_b[0] < 1:
            return None
        return (lo_b[0], max(lo_b[0], hi_b[1] - 1))

    def _op_uniform(self, op: Op) -> bool:
        if op.name in _WAVE_UNIFORM_OPS:
            return True
        if op.name.startswith("arith.") or op.name in _PURE_OPS:
            return all(self.uniform(v) for v in op.operands)
        return False

    def _op_bounds(self, op: Op) -> Optional[Tuple[int, int]]:
        if op.result.type.name != "i32":
            return None
        name = op.name
        if name == "gpu.thread_id":
            return (0, self._thread_id_max)
        if name == "tile.lane_id":
            return (0, self._lane_id_max)
        args = op.operands
        if name == "arith.assume_range":
            return self.bounds(args[0])
        if name == "arith.zext" and args[0].type.name == "i1":
            return (0, 1)
        if name == "arith.select":
            a, b = self.bounds(args[1]), self.bounds(args[2])
        elif name.startswith("arith.") and len(args) == 2:
            a, b = self.bounds(args[0]), self.bounds(args[1])
        else:
            return None
        if a is None or b is None:
            return None
        got = self._binary_bounds(op, a, b)
        if got is None:
            return None
        lo, hi = max(got[0], _I32_MIN), min(got[1], _I32_MAX)
        # An empty range means the op always overflows into poison.
        return (lo, hi) if lo <= hi else None

    @staticmethod
    def _binary_bounds(
        op: Op, a: Tuple[int, int], b: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        (alo, ahi), (blo, bhi) = a, b
        name = op.name
        if name == "arith.select":
            return (min(alo, blo), max(ahi, bhi))
        if name == "arith.add":
            if not _has_nsw(op) and (alo < 0 or blo < 0 or ahi + bhi > _I32_MAX):
                return None
            return (alo + blo, ahi + bhi)
        if name == "arith.sub":
            return (alo - bhi, ahi - blo)
        if name == "arith.mul":
            corners = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
            return (min(corners), max(corners))
        if name == "arith.div":
            if blo == bhi != 0:
                ends = (_trunc_div(alo, blo), _trunc_div(ahi, blo))
                return (min(ends), max(ends))
            if alo >= 0 and blo >= 1:
                return (alo // bhi, ahi // blo)
            return None
        if name == "arith.mod":
            # The remainder takes the dividend's sign and is smaller in
            # magnitude than the divisor.
            m = max(abs(blo), abs(bhi)) - 1
            if m < 0:
                return None
            return (max(alo, -m) if alo < 0 else 0, min(ahi, m) if ahi > 0 else 0)
        if name == "arith.and":
            if alo >= 0 and blo >= 0:
                return (0, min(ahi, bhi))
            if alo >= 0 or blo >= 0:
                return (0, ahi if alo >= 0 else bhi)
            return None
        if name in ("arith.or", "arith.xor"):
            if alo >= 0 and blo >= 0:
                return (0, (1 << max(ahi, bhi).bit_length()) - 1)
            return None
        if name == "arith.shl":
            if blo == bhi and 0 <= blo < 32 and alo >= 0 and ahi << blo <= _I32_MAX:
                return (alo << blo, ahi << blo)
            return None
        if name == "arith.lshr":
            if blo == bhi and 0 <= blo < 32:
                if alo >= 0:
                    return (alo >> blo, ahi >> blo)
                if blo >= 1:
                    return (0, ((1 << 32) - 1) >> blo)
                return None
            return (0, ahi) if alo >= 0 else None
        if name == "arith.smax":
            return (max(alo, blo), max(ahi, bhi))
        if name == "arith.smin":
            return (min(alo, blo), min(ahi, bhi))
        if name == "arith.umax":
            if alo >= 0 and blo >= 0:
                return (max(alo, blo), max(ahi, bhi))
            return None
        if name == "arith.umin":
            if alo >= 0 and blo >= 0:
                return (min(alo, blo), min(ahi, bhi))
            if alo >= 0 or blo >= 0:
                return (0, ahi if alo >= 0 else bhi)
            return None
        return None


class _Lowerer:
    def __init__(
        self,
        kernel: KernelDef,
        *,
        llvm_flavor: Optional[str] = None,
        arch: Optional[str] = None,
    ) -> None:
        self.kernel = kernel
        # ISA backend selects the gfx-keyed LLVM details (datalayout, triple,
        # waitcnt encoding). No default: a silent gfx950 meant a caller who
        # forgot the arch lowered for one target and compiled for another, and
        # it makes the arch-domain check below unanswerable.
        from .isa.backend import backend_for

        if arch is None:
            raise ValueError(
                "lowering requires an explicit gfx target; "
                "pass arch=... (there is no default)"
            )
        self._backend = backend_for(arch)
        flavor = llvm_flavor if llvm_flavor is not None else _resolve_llvm_flavor()
        if flavor not in LLVM_FLAVORS:
            raise ValueError(f"unknown LLVM flavor {flavor!r}")
        self._flavor: str = flavor
        self._decls: Dict[str, str] = _decls_for_flavor(flavor)
        self._needs_intrin: Dict[str, bool] = {}
        # Set when an f32 global atomic-add is lowered with the
        # native-hardware-fadd metadata (no.fine.grained / no.remote
        # memory). Lets the AMDGPU backend emit a single
        # ``global_atomic_add_f32`` instruction instead of a
        # compare-and-swap retry loop.
        self._needs_fp_atomic_md: bool = False
        # Set when av.load/store.b128 intrinsics are lowered (agent-scope MD).
        self._needs_av_scope_md: bool = False
        # ``!5 = !{i32 1}`` referenced by ``!nontemporal`` loads/stores.
        self._needs_nontemporal_md: bool = False
        # Off unless the kernel was built with source-location capture (see
        # IRBuilder's ``capture_loc`` / ROCKE_DEBUG_LOC). When off, not one byte
        # of the emitted .ll changes, so the byte-identity gate and the IR
        # goldens are untouched.
        self._debug: Optional[_DebugInfo] = (
            _DebugInfo(kernel.name) if kernel.attrs.get("debug_info") else None
        )
        self._smem_globals: List[Tuple[str, SmemType]] = []
        # The GPU-check word's symbol once a tile.gpu_check_failed stores to it.
        self._gpu_check_word: str | None = None
        self._smem_storage_name: Dict[str, str] = {}  # IR value name -> @global name
        # Byte size of each allocation placed in the pool.
        self._smem_sizes: Dict[str, int] = {}
        # smem pool: one unified addrspace(3) buffer; per-allocation byte offsets.
        self._smem_offsets: Dict[str, int] = {}
        self._smem_pool_size: int = 0
        self._smem_pool_name: Optional[str] = None
        # LDS alias scopes (kernel attr ``lds_alias_scopes``): one scope per
        # smem allocation, noalias against allocations whose pooled byte
        # ranges are disjoint. Without them SIInsertWaitcnts must assume any
        # LDS read can alias an in-flight LDS DMA (buffer_load ... lds) and
        # waits vmcnt(0) first; with them it waits only for DMA into the
        # read's own allocation.
        self._lds_aa = bool(kernel.attrs.get("lds_alias_scopes", False))
        # buffer resource values: typed <4 x i32> in the IR, ptr addrspace(8)
        # in LLVM (inline asm operands take the LLVM type)
        self._rsrc_names: set = set()
        # i64 LDS address value name -> the allocation it points into.
        self._lds_prov: Dict[str, str] = {}
        self._lds_aa_used = False
        # Cache of per-allocation base pointers already emitted, keyed by
        # (block label, global name). Lets a non-zero-offset allocation that is
        # accessed several times in the same block reuse a single byte-level
        # GEP instead of re-emitting it per access.
        self._smem_base_cache: Dict[Tuple[str, str], str] = {}
        self._blocks: List[_Block] = [_Block("entry")]
        self._block_counter = 0
        self._tmp_counter = 0
        # For scf.for nesting we record the body-region's recorded
        # yield-operand stack so the latch block can read it back.
        self._yield_stack: List[List[str]] = []
        # The names the headers of the rolled scf.for loops lowered so far
        # define (see _claim_loop_header_names).
        self._loop_header_names: set[str] = set()
        # Set by ``_collect_index_facts`` on targets that split global
        # addresses; None keeps every global address one GEP.
        self._index_facts: Optional[_IndexFacts] = None

    # ----- helpers -----

    def _current(self) -> _Block:
        return self._blocks[-1]

    def _new_block(self, base: str) -> _Block:
        self._block_counter += 1
        blk = _Block(f"{base}.{self._block_counter}")
        self._blocks.append(blk)
        return blk

    def _fresh(self, hint: str) -> str:
        self._tmp_counter += 1
        return f"%{hint}.{self._tmp_counter}"

    def _operand(self, v: Value) -> str:
        """Return the textual LLVM operand for an IR Value.

        Constants are inlined as literals; other values use their SSA name.
        """
        op = v.op
        if op is None:
            return v.name
        if op.name == "arith.assume_range":
            # A range marker is its first operand: it emits no instruction.
            return self._operand(op.operands[0])
        if op.name == "arith.constant":
            ity = op.attrs.get("ity", "i32")
            val = op.attrs["value"]
            if ity == "f64":
                return _fp64_hex(val)
            if ity == "f32":
                return _fp32_hex(val)
            if ity == "f16":
                return _fp16_hex(val)
            return str(int(val))
        return v.name

    def _operand_with_type(self, v: Value) -> str:
        return f"{_llvm_type(v.type)} {self._operand(v)}"

    def _reinterpret(self, v: Value, register_type: Type) -> str:
        """Emit one ``bitcast`` of ``v`` to ``register_type``; return its name.

        Only renders: the caller has established that the bit widths match
        (:func:`~rocke.core.mma_operand.mma_operand_needs_reinterpret`).
        """
        reinterpreted = self._fresh("reg")
        self._current().emit(
            f"  {reinterpreted} = bitcast {self._operand_with_type(v)} "
            f"to {_llvm_type(register_type)}"
        )
        return reinterpreted

    def _mma_operand(self, op: Op, role: MmaOperandRole, register_type: Type) -> str:
        """Return MMA operand ``role`` of ``op`` as the instruction's register type.

        The operand passes through unchanged, or is reinterpreted with one
        ``bitcast``, as :func:`~rocke.core.mma_operand.mma_operand_needs_reinterpret`
        decides; that rule also raises for an operand it refuses.
        """
        value = mma_operand_value(op, role)
        if mma_operand_needs_reinterpret(
            _mma_op_id(op), role, value.type, register_type, self._backend.arch
        ):
            return self._reinterpret(value, register_type)
        return self._operand(value)

    @staticmethod
    def _composed_constant(value: int | float, ty: Type, ity: str) -> Value:
        """Make an inline constant for a lowering-time operation expansion."""

        result = Value("", ty)
        producer = Op(
            "arith.constant",
            results=[result],
            attrs={"value": value, "ity": ity},
        )
        result.op = producer
        return result

    def _lower_composed_op(
        self,
        name: str,
        operands: List[Value],
        result_type: Type,
        hint: str,
        *,
        attrs: Optional[Dict[str, object]] = None,
        result_name: Optional[str] = None,
    ) -> Value:
        """Lower one synthetic primitive while expanding a higher-level op.

        The synthetic operation is not inserted into the public rocKE IR. It is
        dispatched through the normal primitive lowering handler, so composite
        operations do not have to duplicate LLVM spelling, intrinsic tracking,
        or type handling.
        """

        result = Value(result_name or self._fresh(hint), result_type)
        expanded = Op(
            name,
            operands=list(operands),
            results=[result],
            attrs=dict(attrs or {}),
        )
        result.op = expanded
        self.lower_op(expanded)
        return result

    def _anyptr_space(
        self, op: str, ptr: Value, allowed: Dict[int, str]
    ) -> Tuple[int, str]:
        """Resolve a pointer operand that may be in any of the ``allowed``
        address spaces to its (address space, type).

        For an ``llvm_anyptr_ty`` intrinsic the address space is part of the
        overload, and for a plain ``load`` it is part of the instruction, so
        the call site has to name the pointer's real type. Naming a bare
        ``ptr`` for an ``addrspace(N)`` value is not a lax spelling -- LLVM
        rejects the module outright with "defined with type
        'ptr addrspace(N)' but expected 'ptr'". A pointer in another space is
        refused with a ``TypeError``, as :meth:`_require_global_header_ptr`
        refuses one.
        """
        ty = self._ptr_llvm_type(ptr)
        for space, text in allowed.items():
            if text == ty:
                return space, text
        raise TypeError(
            f"{op}: pointer operand is {ty}, but the op accepts only "
            f"{', '.join(allowed[s] for s in sorted(allowed))}"
        )

    def _lds_ptr_operand(self, op: str, v: Value) -> str:
        """Operand text for an intrinsic's ``ptr addrspace(3)`` LDS argument.

        At the builder level an LDS "pointer" is an i64 address -- that is what
        ``smem_addr_of`` returns, and no builder op produces an ``addrspace(3)``
        pointer value -- while these intrinsics declare ``ptr addrspace(3)``.
        Convert rather than relabel the i64: LLVM rejects the module with
        "defined with type 'i64' but expected 'ptr addrspace(3)'".
        """
        ty = _llvm_type(v.type)
        if ty == "ptr addrspace(3)":
            return self._operand(v)
        if ty != "i64":
            raise ValueError(
                f"{op}: LDS argument must be an i64 LDS address (from "
                f"smem_addr_of) or a ptr addrspace(3), got {ty}"
            )
        name = self._fresh("lds_ptr")
        self._current().emit(
            f"  {name} = inttoptr i64 {self._operand(v)} to ptr addrspace(3)"
        )
        return name

    def _ptr_llvm_type(self, v: Value) -> str:
        """LLVM pointer text for an operand as the *module* sees it.

        For a kernel parameter that is the type in the function header, which
        the ``addr_space`` override can move away from the IR type; naming the
        IR type at a call site instead would emit a type mismatch against the
        signature.
        """
        param = self._param_of(v)
        if param is not None:
            return _param_llvm_type(param)
        return _llvm_type(v.type)

    def _param_of(self, v: Value) -> Param | None:
        """The kernel parameter ``v`` names, or ``None`` for any other value."""
        for p in self.kernel.params:
            if f"%{p.name}" == v.name:
                return p
        return None

    def _require_header_ptr(
        self, op_name: str, ptr: Value, operand: str, space: str, expected: str
    ) -> None:
        """Refuse ``op_name`` unless the module types its ``operand`` as
        ``expected``, the LLVM pointer text of the ``space`` the op names.

        An op that names its pointer in one fixed space checks it here. The IR
        rules check the IR type, but a parameter's ``addr_space`` override
        (such as ``"constant"``) moves its header type away from it, and the
        emitted instruction would then not match the header; the message
        blames the override only when it moved the header. ``op_name`` is the
        op's builder. The C++ engine (``rocke_ll_require_header_ptr``) refuses
        with the same text.
        """
        header = self._ptr_llvm_type(ptr)
        if header == expected:
            return
        param = self._param_of(ptr)
        moved = param is not None and _param_llvm_type(param) != _llvm_type(param.type)
        cause = " (its parameter's addr_space)" if moved else ""
        raise TypeError(
            f"{op_name} {operand} must be a {space} pointer, got {header}{cause}"
        )

    def _require_global_header_ptr(
        self, op_name: str, ptr: Value, operand: str = "ptr"
    ) -> None:
        """:meth:`_require_header_ptr` for an op that names its pointer
        ``ptr addrspace(1)``."""
        self._require_header_ptr(op_name, ptr, operand, "global", "ptr addrspace(1)")

    def _need(self, key: str) -> None:
        """Register a demand for an intrinsic declaration, and vet it.

        The only place a demand may be recorded: writing ``self._needs_intrin``
        directly gets the declare but skips the arch-domain check.
        ``tests/core/test_arch_domain_lane.py`` enforces that by AST walk.
        """
        if key in self._needs_intrin:
            # Check once per key, not per call, so a demand inside a loop does
            # not warn per iteration.
            return
        self._needs_intrin[key] = True
        self._check_arch_domain(key)

    def _check_arch_domain(self, key: str) -> None:
        """Act on what the arch-domain table says about ``key`` on this target.

        Only a measured, definite negative speaks. A missing column, an
        unswept target, a key absent from the table, and every no-data status
        are all silent -- a spurious warning trains people to ignore the lane,
        and 14% of the llvm20 column is no-data. A negative is refused in
        ``error`` mode unless waived, and reported otherwise. The C++ engine
        makes the same decision in ``rocke_ll_need``.
        """
        from .arch import domain as arch_domain

        mode = arch_domain.mode()
        if mode == arch_domain.MODE_OFF:
            return
        table = arch_domain.load(self._flavor)
        if table is None:
            return
        flavor = table.flavor
        arch = self._backend.arch.gfx
        cell = table.lookup(key, arch)
        if cell is None or not arch_domain.is_negative(cell.status):
            return
        waived = arch_domain.is_waived(key, arch, flavor)
        if mode == arch_domain.MODE_ERROR and not waived:
            raise ArchDomainError(key, arch, flavor, cell.status, cell.evidence)
        warnings.warn(
            ArchDomainWarning(
                key, arch, flavor, cell.status, cell.evidence, waived=waived
            ),
            stacklevel=3,
        )

    def _check_u16(self, op: str, field: str, value: object) -> int:
        """Reject an immediate that does not fit the declared ``i16``.

        The builder checks too, but serialized IR reaches the lowerer without
        passing through it, and LLVM truncates silently (``i16 70000`` becomes
        ``i16 4464``) -- a wrong wait count with no diagnostic.
        """
        v = int(value)  # type: ignore[call-overload]
        if not 0 <= v <= 0xFFFF:
            raise ValueError(
                f"{op} {field} must fit an unsigned i16 (0..65535), got {v}"
            )
        return v

    def _require_fp8_scale_conversion(
        self, op: Op, instruction: str, fallback: str
    ) -> None:
        """Reject a fused scale-and-convert op on a target without the instruction.

        LLVM does not always refuse the intrinsic on such a target: it can
        select it and write an encoding the GPU does not have. So the check is
        made here, from the backend's capability, before anything is emitted.
        """
        gfx = self._backend.arch.gfx
        if not self._backend.has_fp8_scale_conversion:
            raise ValueError(
                f"{op.name} needs {instruction}, which {gfx} does not have "
                f"(gfx950 does); convert with {fallback} and multiply by the "
                "scale instead"
            )

    def _require_llvm23_target_fact(self, op: str, fact: _OpTargetFact) -> None:
        """Require the LLVM23-generation target-op profile and target fact.

        The profile capability is shared by the qualified LLVM23 and LLVM24
        lanes. The target rule reads facts, never a target name, so a new target
        whose row records the fact needs no lowering change.
        """
        arch = self._backend.arch
        if not fact.holds_for(arch):
            raise ValueError(
                f"{op} requires a target with {fact.value}, got {arch.gfx}"
            )
        if not _supports_llvm23_target_ops(self._flavor):
            raise ValueError(f"{op} requires LLVM flavor llvm23, got {self._flavor}")

    # ----- constant folding helpers -----

    def _is_constant(self, v: Value) -> bool:
        """Check if a value is a compile-time constant.

        Returns True if the value is produced by arith.constant op.
        """
        if v.op is None:
            return False
        return v.op.name == "arith.constant"

    def _eval_constant(self, v: Value) -> int:
        """Evaluate a compile-time constant to an integer.

        Args:
        v: Value that must be a compile-time constant (from arith.constant)

        Returns:
        Integer value of the constant

        Raises:
        ValueError: If value is not a compile-time constant
        """
        if not self._is_constant(v):
            raise ValueError(f"Value {v.name} is not a compile-time constant")

        op = v.op
        val = op.attrs["value"]
        return int(val)

    # ----- pre-pass: index facts for global addresses -----

    def _collect_index_facts(self) -> None:
        """Facts for :meth:`_global_gep` on a target that splits global
        addresses, unless a loop of the kernel keeps more vector state live
        than the register file holds. Such a kernel spills whatever its
        addresses look like, and the split's scalar address registers and
        changed schedule only grow the spill."""
        if not self._backend.splits_global_address:
            return
        facts = _IndexFacts(self.kernel, self._backend.arch.wave_size)
        if facts.live_through_words <= self._backend.arch.limits.vgprs:
            self._index_facts = facts

    def _global_gep(
        self, gep: str, elem_ty: str, ptr: Value, idx: Value, idx_ty: str = "i32"
    ) -> None:
        """Emit ``gep``, the address of element ``idx`` of global ``ptr``.

        AMDGPU global instructions can address with an SGPR base pair plus a
        zero-extended 32-bit VGPR byte offset, but the backend picks that form
        only when the address visibly is ``uniform + zext(per-lane)``. So on a
        target whose backend ``splits_global_address``, when ``ptr`` is uniform
        and ``idx`` is wave-uniform terms plus one non-negative per-lane term
        whose byte offset stays below ``2**32`` (:meth:`_IndexFacts.split_index`),
        the address is a GEP chain: one GEP per non-constant uniform term, one
        for the summed constants, and the per-lane term last.

        Every GEP sign-extends its index, so the chain computes the address of
        the single GEP whenever ``idx`` is not poison. The partial addresses
        are not known to be in bounds, so the chain carries no ``inbounds``.
        Where a loop varies a uniform term but not the per-lane term
        (:meth:`_IndexFacts.lane_hoistable`), the uniform base passes through
        ``readfirstlane``, which returns it unchanged because it is the same
        in every lane: the opaque call stops LLVM's LICM from reassociating
        the chain into a hoisted 64-bit per-lane pointer, which leaves only the
        VGPR form. Everything else keeps the single GEP.
        """
        split = self._split_global_index(elem_ty, ptr, idx, idx_ty)
        cur = self._current()
        if split is None:
            cur.emit(
                f"  {gep} = getelementptr inbounds {elem_ty}, ptr addrspace(1) "
                f"{self._operand(ptr)}, {idx_ty} {self._operand(idx)}"
            )
            return
        terms, constant, lane = split
        base = self._operand(ptr)
        for t in terms:
            term_base = self._fresh("gbase")
            cur.emit(
                f"  {term_base} = getelementptr {elem_ty}, ptr addrspace(1) "
                f"{base}, i32 {self._operand(t)}"
            )
            base = term_base
        if self._index_facts.lane_hoistable(terms, lane):
            self._decls[_READFIRSTLANE_P1] = _READFIRSTLANE_P1_DECL
            self._need(_READFIRSTLANE_P1)
            uniform_base = self._fresh("gbase")
            cur.emit(
                f"  {uniform_base} = call ptr addrspace(1) "
                f"@llvm.amdgcn.readfirstlane.p1(ptr addrspace(1) {base})"
            )
            base = uniform_base
        if constant:
            term_base = self._fresh("gbase")
            cur.emit(
                f"  {term_base} = getelementptr {elem_ty}, ptr addrspace(1) "
                f"{base}, i64 {constant}"
            )
            base = term_base
        cur.emit(
            f"  {gep} = getelementptr {elem_ty}, ptr addrspace(1) "
            f"{base}, i32 {self._operand(lane)}"
        )

    def _split_global_index(
        self, elem_ty: str, ptr: Value, idx: Value, idx_ty: str
    ) -> Optional[Tuple[List[Value], int, Value]]:
        """``_global_gep``'s split of ``idx``: the non-constant uniform terms,
        the sum of the constant ones, and the per-lane term; None to keep the
        single GEP."""
        facts = self._index_facts
        elem_bytes = _GEP_ELEM_BYTES.get(elem_ty)
        if (
            facts is None
            or elem_bytes is None
            or idx_ty != "i32"
            or idx.type.name != "i32"
            or self._ptr_llvm_type(ptr) != "ptr addrspace(1)"
            or not facts.uniform(ptr)
        ):
            return None
        split = facts.split_index(idx)
        if split is None:
            return None
        uniform, lane = split
        terms = [t for t in uniform if _i32_constant(t) is None]
        constant = sum(c for c in map(_i32_constant, uniform) if c is not None)
        lane_bounds = facts.bounds(lane)
        if (
            not terms
            or lane_bounds is None
            or lane_bounds[0] < 0
            or lane_bounds[1] * elem_bytes >= 1 << 32
        ):
            return None
        return terms, constant, lane

    # ----- pre-pass: collect smem allocations -----

    def _collect_smem(self, region: Region) -> None:
        for op in region.ops:
            if op.name == "tile.smem_alloc":
                short = op.result.name.lstrip("%")
                gname = f"@{short}.{self.kernel.name}"
                self._smem_globals.append((gname, op.result.type))
                self._smem_storage_name[op.result.name] = gname
            for r in op.regions:
                self._collect_smem(r)

    def _collect_smem_liveness(
        self, region: Region
    ) -> Tuple[Dict[str, Tuple[int, int]], Set[str]]:
        """Compute live intervals for smem allocations via a DFS preorder walk.

        Returns ``(intervals, used)`` where ``intervals`` maps global-name ->
        (first_seq, last_seq) (seq is the preorder index of the op that defines
        / last-uses the allocation) and ``used`` is the set of global-names that
        appear as an operand of at least one op (i.e. are actually read, written
        or address-taken -- as opposed to allocated but never referenced).
        Uses inside a loop body (``scf.for``) are conservatively extended to the
        *last* sequence index of the enclosing ``scf.for`` subtree so that two
        allocations that are both live inside the loop always interfere (they
        may be read on any iteration).
        """
        # Map from IR value name (%foo) -> global name (@foo.kernel)
        val_to_gname: Dict[str, str] = {
            v: g for v, g in self._smem_storage_name.items()
        }
        intervals: Dict[str, Tuple[int, int]] = {}  # gname -> (first, last)
        used: Set[str] = set()  # gnames referenced by some op operand
        counter = [0]  # mutable int for nested closures

        def _subtree_size(op) -> int:
            # Number of ops in this op's DFS-preorder subtree (itself + all
            # descendants).  Preorder numbers an op *before* its body, so the
            # subtree rooted at index ``idx`` occupies contiguous sequence
            # indices ``[idx, idx + _subtree_size(op) - 1]``.
            n = 1
            for r in op.regions:
                for child in r.ops:
                    n += _subtree_size(child)
            return n

        def walk(ops: List, loop_end: Optional[int]) -> None:
            for op in ops:
                idx = counter[0]
                counter[0] += 1

                # Definition point of an alloc
                if op.name == "tile.smem_alloc":
                    gname = val_to_gname[op.result.name]
                    if gname not in intervals:
                        intervals[gname] = (idx, idx)

                # Any operand that is an smem value extends its live range
                for v in op.operands:
                    gname = val_to_gname.get(v.name)
                    if gname is not None:
                        used.add(gname)
                        first, last = intervals.get(gname, (idx, idx))
                        new_last = loop_end if loop_end is not None else idx
                        intervals[gname] = (min(first, idx), max(last, new_last))

                # Recurse into sub-regions; scf.for gets a conservative loop_end
                for r in op.regions:
                    if op.name == "scf.for":
                        # Conservative loop liveness: a value written on one
                        # iteration may be read on the next, so every allocation
                        # touched anywhere in the loop body must be treated as
                        # live for the whole loop and thus interfere with the
                        # others.  Preorder numbers the for-op *before* its body,
                        # so the loop subtree ends at ``idx + size - 1``; extend
                        # uses to that last index (not the for-op's own, earlier
                        # index, which would under-extend allocations defined
                        # inside the loop and let them wrongly share LDS).
                        #
                        # For a nested loop, an allocation used only in the inner
                        # loop can still be re-read on a later *outer* iteration,
                        # so its live range must reach the enclosing loop's end
                        # too -- take the max with any enclosing ``loop_end``,
                        # otherwise the inner alloc could wrongly share LDS with
                        # an allocation used later in the outer body.
                        own_last = idx + _subtree_size(op) - 1
                        loop_last = (
                            own_last if loop_end is None else max(own_last, loop_end)
                        )
                        walk(r.ops, loop_end=loop_last)
                    else:
                        walk(r.ops, loop_end=loop_end)

        walk(region.ops, loop_end=None)
        return intervals, used

    def _collect_smem_access_align(self, region: Region) -> dict[str, int]:
        """Map each smem global to the widest alignment its accesses claim.

        Walks every op in ``region`` (recursively) and records, per global
        name, the largest :func:`_lds_access_align` of an access whose smem
        operand is that global. Globals with no aligned access are absent.
        """
        widest: dict[str, int] = {}

        def walk(ops: list[Op]) -> None:
            for op in ops:
                align = _lds_access_align(op)
                if align is not None:
                    gname = self._smem_storage_name.get(op.operands[0].name)
                    if gname is not None:
                        widest[gname] = max(widest.get(gname, 0), align)
                for r in op.regions:
                    walk(r.ops)

        walk(region.ops)
        return widest

    def _compute_smem_layout(self) -> None:
        """Compute byte offsets for all smem allocations in a single pool.

        Called after ``_collect_smem`` and before ``lower_region``.

        Uses live-interval analysis to let non-interfering allocations share
        the same LDS region.  Two allocations *interfere* when their live
        intervals overlap; overlapping allocations must occupy disjoint byte
        ranges.  Non-interfering allocations may reuse the same range,
        reducing total LDS consumption.

        The packing algorithm is a greedy linear-scan: allocations are
        processed in order of their live-interval start.  For each allocation
        we find the lowest free slot (a previously assigned range whose end
        is before the current start and whose size is large enough), or open
        a new slot at the end of the pool.

        Each segment's offset is aligned to the larger of its element rule
        (16 bytes for 1-byte elements, else the element width but at least 4)
        and the widest alignment any access to it claims (a ``<4 x float>``
        store claims 16), so every ``align N`` the accesses emit holds. The
        pool itself is rounded up to ``SMEM_POOL_ALIGN``.

        Falls back to the original sequential packing when liveness analysis
        yields no intervals (e.g. zero smem allocations).
        """
        pool_name = f"@smem_pool.{self.kernel.name}"
        self._smem_pool_name = pool_name

        if not self._smem_globals:
            self._smem_pool_size = 0
            return

        # ---- compute per-allocation sizes and alignments ----
        def _seg_size(stype: "SmemType") -> int:
            seg = type_bytes(stype.elem)
            for d in stype.shape:
                seg *= d
            return seg

        # ---- live intervals and access alignments from the kernel body ----
        live, used = self._collect_smem_liveness(self.kernel.body)
        access_align = self._collect_smem_access_align(self.kernel.body)

        def _align(gname: str, stype: "SmemType") -> int:
            # A packed-only type never reaches here: core/ir.py
            # _refuse_packed_only_value refuses its LDS tiles.
            #
            # The element rule is not redundant with access_align: it is the
            # only alignment for accesses that print no ``align`` and so are
            # absent from access_align -- the transpose reads, the async
            # global-to-LDS copies and the LDS atomic. Byte-element segments
            # get 16 bytes because ds_read_b64_tr_b8 on i8 / fp8 tiles needs a
            # 16-byte aligned base. Any other element gets at least the 4-byte
            # LDS word, and an 8-byte element (f64, i64) its own width.
            elem_bytes = type_bytes(stype.elem)
            elem_align = 16 if elem_bytes == 1 else max(4, elem_bytes)
            return max(elem_align, access_align.get(gname, 0))

        # Never-referenced allocations (allocated but never read, written or
        # address-taken) must not consume pool space. The pre-pool lowering
        # emitted every allocation as its own addrspace(3) global, and the
        # AMDGPU backend dead-strips the ones nothing references, so a kernel
        # that unconditionally allocates a scratch tile it does not use in a
        # given spec paid zero LDS for it. Folding those dead tiles into the
        # single referenced pool would make their bytes count -- e.g. the
        # transposed/cfvst attention epilogue allocates ``Acc_lds`` (32 KB) but
        # writes the output straight from registers, leaving it unreferenced;
        # pooling it pushes the fp16 D128 nw=4 kernel from 50 KB to 82 KB and it
        # then fails codegen with "local memory exceeds limit (65536)". Exclude
        # dead allocations here to preserve the backend's dead-strip behaviour;
        # give them a harmless offset 0 so any unexpected access stays in-bounds.
        dead = [item for item in self._smem_globals if item[0] not in used]
        for gname, _stype in dead:
            self._smem_offsets.setdefault(gname, 0)

        # Sort allocations by live-interval start (definition order is a good
        # proxy; fall back to declaration order for allocations with no uses).
        def _sort_key(item: Tuple[str, "SmemType"]) -> int:
            gname, _ = item
            return live.get(gname, (0, 0))[0]

        sorted_allocs = sorted(
            (item for item in self._smem_globals if item[0] in used),
            key=_sort_key,
        )
        if not sorted_allocs:
            # Every allocation was dead -> empty pool (and no pool global
            # needed). Clear _smem_globals so finalize() emits no pool global:
            # otherwise Python would emit a zero-length `[0 x i8]` addrspace(3)
            # global while the C++ engine (which gates emission on
            # smem_pool_size > 0) emits nothing -- a byte-identity divergence,
            # and some LLVM/AMDGPU pipelines reject a zero-length global.
            self._smem_pool_size = 0
            self._smem_globals = []
            return

        # ---- greedy interval packing ----
        # Each "slot" is (offset, size, last_seq) – the byte range it occupies
        # and the latest sequence index at which it is still live.
        slots: List[Tuple[int, int, int]] = []  # (offset, size, last_seq)
        # Sentinel "never dies" last_seq for exclusive (no-alias) allocations,
        # so the reuse test ``s_last >= first_seq`` is always true for their
        # slots and nothing else packs onto them. Larger than any real preorder
        # index. (Mirrored as ROCKE_LL_EXCL_LAST_SEQ in the C++ engine.)
        _EXCL_LAST_SEQ = 1 << 30

        for gname, stype in sorted_allocs:
            seg = _seg_size(stype)
            self._smem_sizes[gname] = seg
            aln = _align(gname, stype)
            first_seq, last_seq = live.get(gname, (0, 0))
            # Exclusive (cshuffle no-alias) allocations must not reuse another
            # allocation's slot, and must never be reused by later allocations,
            # so they occupy their own byte range. Skipping the free-slot search
            # forces a fresh slot; recording it with a sentinel last_seq below
            # keeps it permanently "live" so nothing else packs onto it.
            excl = getattr(stype, "exclusive", False)

            # Try to reuse any slot that is free before this allocation starts.
            # A "free" slot (s_last < first_seq) provides a candidate base
            # address: we place the new allocation at aligned(s_off), regardless
            # of whether it fits within s_size.  The allocation may extend
            # beyond the slot's original footprint — that is intentional.
            #
            # Example: A (12 KB, live 0..3) and B (12 KB, live 1..3) are packed
            # into slots [0,12K] and [12K,12K].  C (64 KB, live 5..10) is free
            # to reuse slot A (starting at offset 0) even though 64 KB > 12 KB.
            # The pool size becomes max(0+64K, 12K+12K) = 64 KB instead of
            # 12K+12K+64K = 88 KB.
            #
            # Among free slots, prefer the one with the smallest aligned start
            # (lowest address, cache-friendly, minimises pool fragmentation).
            best: Optional[int] = None  # index into slots[]
            best_aligned = 0
            for i, (s_off, s_size, s_last) in enumerate([] if excl else slots):
                if s_last >= first_seq:
                    # Still live when we start – interference, skip.
                    continue
                aligned_off = (s_off + aln - 1) & ~(aln - 1)
                # Reusing slot i places this allocation at [aligned_off,
                # aligned_off + seg). Because it may be larger than slot i's
                # original footprint, that range can spill upward into a
                # DIFFERENT slot that is still live while this allocation is
                # live -- which would alias two simultaneously-live allocations
                # and corrupt data. Reject any candidate whose placed range
                # overlaps a still-live slot; slots already dead before
                # first_seq are safe to overlap.
                placed_end = aligned_off + seg
                conflict = False
                for j, (o2, sz2, last2) in enumerate(slots):
                    if j == i or last2 < first_seq:
                        continue
                    if aligned_off < o2 + sz2 and o2 < placed_end:
                        conflict = True
                        break
                if conflict:
                    continue
                if best is None or aligned_off < best_aligned:
                    best = i
                    best_aligned = aligned_off

            if best is not None:
                s_off, s_size, _ = slots[best]
                aligned_off = best_aligned
                self._smem_offsets[gname] = aligned_off
                # Expand the slot to cover the new allocation if it overflows.
                # The guard above proved the placed range does not overlap any
                # live slot, so the expansion is safe.
                new_size = max(s_size, aligned_off - s_off + seg)
                slots[best] = (s_off, new_size, last_seq)
            else:
                # No reusable slot – open a new one at the end of the pool.
                current_end = max(
                    (s_off + s_size for s_off, s_size, _ in slots), default=0
                )
                aligned_off = (current_end + aln - 1) & ~(aln - 1)
                self._smem_offsets[gname] = aligned_off
                # Exclusive allocs stay permanently live (sentinel last_seq) so
                # no later allocation reuses their bytes.
                slots.append((aligned_off, seg, _EXCL_LAST_SEQ if excl else last_seq))

        pool_size = max(s_off + s_size for s_off, s_size, _ in slots)
        self._smem_pool_size = (pool_size + SMEM_POOL_ALIGN - 1) & ~(
            SMEM_POOL_ALIGN - 1
        )

    _LDS_AA_BASE = 900000

    def _lds_aa_names(self) -> List[str]:
        return sorted(self._smem_sizes)

    def _lds_aa_suffix(self, gname: Optional[str]) -> str:
        """``, !alias.scope !A, !noalias !N`` for an access to ``gname``."""
        if not self._lds_aa or gname is None or gname not in self._smem_sizes:
            return ""
        self._lds_aa_used = True
        names = self._lds_aa_names()
        n = len(names)
        i = names.index(gname)
        b = self._LDS_AA_BASE
        return f", !alias.scope !{b + 1 + n + i}, !noalias !{b + 1 + 2 * n + i}"

    def _lds_aa_render(self) -> List[str]:
        names = self._lds_aa_names()
        n = len(names)
        b = self._LDS_AA_BASE
        out = [f'!{b} = distinct !{{!{b}, !"rocke.lds"}}']
        for i, g in enumerate(names):
            out.append(f'!{b + 1 + i} = distinct !{{!{b + 1 + i}, !{b}, !"{g}"}}')
        for i, g in enumerate(names):
            out.append(f"!{b + 1 + n + i} = !{{!{b + 1 + i}}}")
        for i, g in enumerate(names):
            lo, hi = self._smem_offsets[g], self._smem_offsets[g] + self._smem_sizes[g]
            dis = [
                f"!{b + 1 + j}"
                for j, h in enumerate(names)
                if h != g
                and (
                    self._smem_offsets[h] >= hi
                    or self._smem_offsets[h] + self._smem_sizes[h] <= lo
                )
            ]
            out.append(f"!{b + 1 + 2 * n + i} = !{{{', '.join(dis)}}}")
        return out

    def _emit_smem_base_ptr(self, gname: str, stype: SmemType) -> str:
        """Return an addrspace(3) pointer to the start of the smem segment.

        When the segment sits at offset 0 in the pool, returns the pool name
        directly (no extra GEP instruction). Otherwise emits one byte-level
        GEP and returns the fresh SSA name.

        The byte offset is a compile-time constant, so the base pointer is
        cached per (block, allocation): repeated accesses to the same segment
        within one block reuse a single GEP. Keying on the current block keeps
        every reuse dominance-safe -- instructions within a block execute
        sequentially, so the cached value always dominates its later uses.
        """
        offset = self._smem_offsets[gname]
        if offset == 0:
            return self._smem_pool_name
        key = (self._current().label, gname)
        cached = self._smem_base_cache.get(key)
        if cached is not None:
            return cached
        base = self._fresh("smem_base")
        self._current().emit(
            f"  {base} = getelementptr inbounds i8, ptr addrspace(3) "
            f"{self._smem_pool_name}, i32 {offset}"
        )
        self._smem_base_cache[key] = base
        return base

    # ----- per-op lowerings -----

    def lower_op(self, op: Op) -> None:
        error = tf32_op_error(op)
        if error:
            raise ValueError(error)
        method = getattr(self, f"_op_{op.name.replace('.', '_')}", None)
        if method is None:
            raise NotImplementedError(f"no LLVM lowering for op {op.name!r}")
        dbg = (
            self._debug.location_id(op.loc)
            if self._debug is not None and op.loc
            else None
        )
        if dbg is None:
            method(op)
            return
        # One op can append to several blocks and can create new ones (scf.for
        # builds a header/body/latch/exit diamond), so remember where each block
        # ended and label only what this op added. Ops with nested regions lower
        # their children first, and those keep their own tighter locations.
        marks = {id(blk): len(blk.lines) for blk in self._blocks}
        method(op)
        for blk in self._blocks:
            _DebugInfo.annotate(blk.lines, marks.get(id(blk), 0), dbg)

    def lower_region(self, region: Region) -> None:
        for op in region.ops:
            self.lower_op(op)

    # arith

    def _op_arith_constant(self, op: Op) -> None:
        # Constants are emitted lazily at point of use. No-op here.
        return

    def _op_arith_constant_vec(self, op: Op) -> None:
        res = op.result
        if isinstance(res.type, VectorType):
            fill = float(op.attrs.get("fill", 0.0))
            if fill == 0.0:
                # zeroinitializer is the canonical form (works for any vector type)
                self._current().emit(
                    f"  {res.name} = select i1 true, {_llvm_type(res.type)} zeroinitializer, "
                    f"{_llvm_type(res.type)} zeroinitializer"
                )
                return
        raise NotImplementedError(f"arith.constant_vec: {op.attrs}")

    def _binop(self, op: Op, llvm_op: str) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = {llvm_op} {_llvm_type(op.result.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _wrapping_binop(self, op: Op, llvm_op: str) -> None:
        self._binop(op, llvm_op + (" nsw" if _has_nsw(op) else ""))

    def _op_arith_add(self, op: Op) -> None:
        wrap_error = _int_add_wrap_error(op.attrs.get("wrap"), op.operands[0].type.name)
        if wrap_error:
            raise ValueError(wrap_error)
        # An explicit no-unsigned-wrap add; otherwise the type's default
        # (nsw for signed values, no flag for unsigned ones).
        if op.attrs.get("wrap") == "nuw":
            self._binop(op, "add nuw")
        else:
            self._wrapping_binop(op, "add")

    def _op_arith_assume_range(self, op: Op) -> None:
        # Emits nothing: _operand prints the marked value at every use.
        return

    def _op_arith_sub(self, op: Op) -> None:
        self._wrapping_binop(op, "sub")

    def _op_arith_mul(self, op: Op) -> None:
        self._wrapping_binop(op, "mul")

    def _op_arith_div(self, op: Op) -> None:
        self._binop(op, "udiv" if _is_unsigned(op.result.type) else "sdiv")

    def _op_arith_mod(self, op: Op) -> None:
        self._binop(op, "urem" if _is_unsigned(op.result.type) else "srem")

    def _op_arith_fadd(self, op: Op) -> None:
        self._binop(op, "fadd")

    def _op_arith_fsub(self, op: Op) -> None:
        self._binop(op, "fsub")

    def _op_arith_fmul(self, op: Op) -> None:
        self._binop(op, "fmul")

    def _op_arith_fdiv(self, op: Op) -> None:
        self._binop(op, "fdiv")

    def _op_arith_fneg(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fneg {_llvm_type(v.type)} {self._operand(v)}"
        )

    def _op_arith_fabs(self, op: Op) -> None:
        """Lower ``arith.fabs`` to ``llvm.fabs.<ty>`` so the AMDGPU
        backend can fold the absolute-value modifier into the
        consumer (free) instead of materialising ``-a`` and a
        ``v_max_f32(a, -a)`` pair (the historical idiom). For f64 it is a
        sign-bit clear on the high dword.
        """
        (v,) = op.operands
        ty_name = v.type.name
        llvm_ty = {
            "f64": "double",
            "f32": "float",
            "f16": "half",
            "bf16": "bfloat",
        }.get(ty_name)
        if llvm_ty is None:
            raise NotImplementedError(f"fabs: unsupported FP type {ty_name!r}")
        self._need(f"fabs.{ty_name}")
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.fabs.{ty_name}("
            f"{llvm_ty} {self._operand(v)})"
        )

    def _op_arith_fma(self, op: Op) -> None:
        """Lower ``arith.fma`` to ``llvm.fmuladd.<ty>`` so the AMDGPU
        MachineCombiner always picks ``v_fma_f32``.

        The intrinsic accepts ``contract`` semantics by default;
        unlike a bare ``fmul`` + ``fadd`` pair, we don't rely on the
        scheduler proving safety.
        """
        a, b, c = op.operands
        ty_name = a.type.name
        llvm_ty = {"f32": "float", "f16": "half", "bf16": "bfloat"}.get(ty_name)
        if llvm_ty is None:
            raise NotImplementedError(f"fma: unsupported FP type {ty_name!r}")
        self._need(f"fmuladd.{ty_name}")
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.fmuladd.{ty_name}("
            f"{llvm_ty} {self._operand(a)}, {llvm_ty} {self._operand(b)}, "
            f"{llvm_ty} {self._operand(c)})"
        )

    def _op_arith_fdot2(self, op: Op) -> None:
        """Lower ``arith.fdot2`` to ``llvm.amdgcn.fdot2[.f32.bf16]`` (clamp off)."""
        a, b, c = op.operands
        elem = a.type.elem.name
        if elem == "bf16":
            vty, fn = "<2 x bfloat>", "llvm.amdgcn.fdot2.f32.bf16"
        elif elem == "f16":
            vty, fn = "<2 x half>", "llvm.amdgcn.fdot2"
        else:
            raise NotImplementedError(f"fdot2: unsupported element type {elem!r}")
        self._need(f"amdgcn.fdot2.{elem}")
        self._current().emit(
            f"  {op.result.name} = call float @{fn}({vty} {self._operand(a)}, "
            f"{vty} {self._operand(b)}, float {self._operand(c)}, i1 false)"
        )

    def _op_arith_fmax3(self, op: Op) -> None:
        """Lower ``arith.fmax3(a, b, c)`` -> ``maxnum(a, maxnum(b, c))``.

        Two back-to-back ``llvm.maxnum`` calls; the AMDGPU peephole
        folds the chain into ``v_max3_f32`` (single-cycle on gfx9+).
        Same semantics as the ``fmax(fmax(a, b), c)`` idiom but emitted
        once and tagged for the combiner.
        """
        a, b, c = op.operands
        ty_name = a.type.name
        llvm_ty = {"f32": "float", "f16": "half", "bf16": "bfloat"}.get(ty_name)
        intrin_key = {
            "f32": "maxnum.f32",
            "f16": "maxnum.f16",
            "bf16": "maxnum.bf16",
        }.get(ty_name)
        if llvm_ty is None or intrin_key is None:
            raise NotImplementedError(f"fmax3: unsupported FP type {ty_name!r}")
        self._need(intrin_key)
        inner = self._fresh("fmax3.bc")
        self._current().emit(
            f"  {inner} = call {llvm_ty} @llvm.maxnum.{ty_name}("
            f"{llvm_ty} {self._operand(b)}, {llvm_ty} {self._operand(c)})"
        )
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.maxnum.{ty_name}("
            f"{llvm_ty} {self._operand(a)}, {llvm_ty} {inner})"
        )

    def _op_arith_fmin3(self, op: Op) -> None:
        """Sibling of :meth:`_op_arith_fmax3` for three-way min."""
        a, b, c = op.operands
        ty_name = a.type.name
        llvm_ty = {"f32": "float", "f16": "half", "bf16": "bfloat"}.get(ty_name)
        intrin_key = {
            "f32": "minnum.f32",
            "f16": "minnum.f16",
            "bf16": "minnum.bf16",
        }.get(ty_name)
        if llvm_ty is None or intrin_key is None:
            raise NotImplementedError(f"fmin3: unsupported FP type {ty_name!r}")
        self._need(intrin_key)
        inner = self._fresh("fmin3.bc")
        self._current().emit(
            f"  {inner} = call {llvm_ty} @llvm.minnum.{ty_name}("
            f"{llvm_ty} {self._operand(b)}, {llvm_ty} {self._operand(c)})"
        )
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.minnum.{ty_name}("
            f"{llvm_ty} {self._operand(a)}, {llvm_ty} {inner})"
        )

    def _op_arith_cmp(self, op: Op) -> None:
        a, b = op.operands
        pred = _icmp_predicate(op.attrs.get("pred", "lt"), a.type)
        self._current().emit(
            f"  {op.result.name} = icmp {pred} {_llvm_type(a.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_fcmp(self, op: Op) -> None:
        pred = op.attrs.get("pred", "olt")
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = fcmp {pred} {_llvm_type(a.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_fmax(self, op: Op) -> None:
        a, b = op.operands
        ty_name = a.type.name
        # Dispatch on the operand FP width: half, float, bfloat each
        # have their own maxnum intrinsic. The previous f32-only path
        # silently mis-typed half operands as float and broke comgr.
        llvm_ty = {
            "f64": "double",
            "f32": "float",
            "f16": "half",
            "bf16": "bfloat",
        }.get(ty_name)
        intrin_key = {
            "f64": "maxnum.f64",
            "f32": "maxnum.f32",
            "f16": "maxnum.f16",
            "bf16": "maxnum.bf16",
        }.get(ty_name)
        if llvm_ty is None or intrin_key is None:
            raise NotImplementedError(f"fmax: unsupported FP type {ty_name!r}")
        self._need(intrin_key)
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.maxnum.{ty_name}("
            f"{llvm_ty} {self._operand(a)}, {llvm_ty} {self._operand(b)})"
        )

    def _op_arith_fmin(self, op: Op) -> None:
        a, b = op.operands
        ty_name = a.type.name
        llvm_ty = {
            "f64": "double",
            "f32": "float",
            "f16": "half",
            "bf16": "bfloat",
        }.get(ty_name)
        intrin_key = {
            "f64": "minnum.f64",
            "f32": "minnum.f32",
            "f16": "minnum.f16",
            "bf16": "minnum.bf16",
        }.get(ty_name)
        if llvm_ty is None or intrin_key is None:
            raise NotImplementedError(f"fmin: unsupported FP type {ty_name!r}")
        self._need(intrin_key)
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.minnum.{ty_name}("
            f"{llvm_ty} {self._operand(a)}, {llvm_ty} {self._operand(b)})"
        )

    def _op_arith_select(self, op: Op) -> None:
        cond, lhs, rhs = op.operands
        self._current().emit(
            f"  {op.result.name} = select i1 {self._operand(cond)}, "
            f"{_llvm_type(lhs.type)} {self._operand(lhs)}, "
            f"{_llvm_type(rhs.type)} {self._operand(rhs)}"
        )

    def _op_arith_and(self, op: Op) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = and {_llvm_type(a.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_or(self, op: Op) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = or {_llvm_type(a.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_not(self, op: Op) -> None:
        (a,) = op.operands
        ty = _llvm_type(a.type)
        if a.type.name == "i1":
            mask = "true"
        else:
            mask = "-1"
        self._current().emit(
            f"  {op.result.name} = xor {ty} {self._operand(a)}, {mask}"
        )

    def _op_arith_smax(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.umax")
        a, b = op.operands
        self._need("smax.i32")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.smax.i32(i32 {self._operand(a)}, "
            f"i32 {self._operand(b)})"
        )

    def _op_arith_smin(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.umin")
        a, b = op.operands
        self._need("smin.i32")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.smin.i32(i32 {self._operand(a)}, "
            f"i32 {self._operand(b)})"
        )

    def _unsigned_min_max(self, op: Op, which: str) -> None:
        a, b = op.operands
        ty = _llvm_type(a.type)
        self._need(f"{which}.{ty}")
        self._current().emit(
            f"  {op.result.name} = call {ty} @llvm.{which}.{ty}({ty} {self._operand(a)}, "
            f"{ty} {self._operand(b)})"
        )

    def _op_arith_umax(self, op: Op) -> None:
        self._unsigned_min_max(op, "umax")

    def _op_arith_umin(self, op: Op) -> None:
        self._unsigned_min_max(op, "umin")

    def _op_arith_zext(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = zext {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_arith_sext(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.zext")
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = sext {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_arith_trunc(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = trunc {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_arith_trunc_f32_to_f16(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fptrunc float {self._operand(v)} to half"
        )

    def _op_arith_trunc_f32_to_bf16(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fptrunc float {self._operand(v)} to bfloat"
        )

    def _op_arith_cast_to_f32(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fpext {_llvm_type(v.type)} {self._operand(v)} to float"
        )

    def _op_arith_cast_f32_to(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fptrunc float {self._operand(v)} to {_llvm_type(op.result.type)}"
        )

    def _op_arith_cvt_f32_to_f64(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fpext float {self._operand(v)} to double"
        )

    def _op_arith_cvt_f64_to_f32(self, op: Op) -> None:
        # LLVM's fptrunc rounds to nearest even under the default FP environment.
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = fptrunc double {self._operand(v)} to float"
        )

    def _op_arith_sitofp_f32(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "i32":
            raise NotImplementedError(
                f"arith.sitofp_f32 supports i32 input only, got {v.type.name}"
            )
        self._current().emit(
            f"  {op.result.name} = sitofp i32 {self._operand(v)} to float"
        )

    def _op_arith_uitofp_f32(self, op: Op) -> None:
        _refuse_non_u8_source(op)
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = uitofp {_llvm_type(v.type)} {self._operand(v)} to float"
        )

    def _op_arith_cvt_fp8_to_f32(self, op: Op) -> None:
        """Lower fp8e4m3->f32 conversion to AMDGPU intrinsic.

        AMDGPU exposes a per-byte-lane FP8 conversion `llvm.amdgcn.cvt.f32.fp8`
        that takes an `i32` containing 4 packed fp8 elements plus a lane
        index (0..3) and returns the f32 value at that byte. We pack the
        single fp8e4m3 operand into the low byte of an `i32` and select
        lane 0. The full packed-vec dequant variant goes through
        `_op_arith_cvt_fp8x4_to_f32x4` so that we issue one intrinsic call
        per dword rather than one per element.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.f32.fp8")
        tmp = f"{op.result.name}x"
        self._current().emit(f"  {tmp} = zext i8 {self._operand(v)} to i32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.amdgcn.cvt.f32.fp8(i32 {tmp}, i32 0)"
        )

    def _op_arith_cvt_bf8_to_f32(self, op: Op) -> None:
        """Lower bf8e5m2->f32 conversion to AMDGPU's ``llvm.amdgcn.cvt.f32.bf8``.

        e5m2 sibling of :meth:`_op_arith_cvt_fp8_to_f32`. Same byte-packing
        scheme: zext the single ``i8`` operand into an i32 and select
        byte lane 0.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.f32.bf8")
        tmp = f"{op.result.name}x"
        self._current().emit(f"  {tmp} = zext i8 {self._operand(v)} to i32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.amdgcn.cvt.f32.bf8(i32 {tmp}, i32 0)"
        )

    def _op_arith_cvt_pk_f32_fp8x4(self, op: Op) -> None:
        """Lower <4 x fp8e4m3> -> <4 x f32> via 2x packed
        ``llvm.amdgcn.cvt.pk.f32.fp8`` calls (lowering to two
        ``v_cvt_pk_f32_fp8`` instructions).

        The input is bitcast from <4 x i8> to a single i32. The
        intrinsic takes that i32 and an i1 word-select (false = bytes
        0,1 → <2 x f32>; true = bytes 2,3 → <2 x f32>). We assemble
        the two <2 x f32> halves into a single <4 x f32> result via
        a shuffle.

        This is the FP8 K/V dequant primitive AITER uses
        (`to_float_fp8x4` in `csrc/include/attention_common.cuh`).
        Cuts the cvt instruction count in HALF compared to 4x
        scalar `cvt.f32.fp8`.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.f32.fp8")
        packed_i32 = f"{op.result.name}p"
        lo = f"{op.result.name}lo"
        hi = f"{op.result.name}hi"
        # <4 x fp8e4m3> is laid out as <4 x i8> in LLVM. Bitcast to i32.
        self._current().emit(
            f"  {packed_i32} = bitcast <4 x i8> {self._operand(v)} to i32"
        )
        self._current().emit(
            f"  {lo} = call <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32 {packed_i32}, i1 false)"
        )
        self._current().emit(
            f"  {hi} = call <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32 {packed_i32}, i1 true)"
        )
        # Concat the two <2 x f32> into <4 x f32> via shufflevector.
        self._current().emit(
            f"  {op.result.name} = shufflevector <2 x float> {lo}, <2 x float> {hi}, "
            f"<4 x i32> <i32 0, i32 1, i32 2, i32 3>"
        )

    def _op_arith_cvt_pk_f32_bf8x4(self, op: Op) -> None:
        """e5m2 sibling of :meth:`_op_arith_cvt_pk_f32_fp8x4`. Same
        scheme via ``llvm.amdgcn.cvt.pk.f32.bf8``.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.f32.bf8")
        packed_i32 = f"{op.result.name}p"
        lo = f"{op.result.name}lo"
        hi = f"{op.result.name}hi"
        self._current().emit(
            f"  {packed_i32} = bitcast <4 x i8> {self._operand(v)} to i32"
        )
        self._current().emit(
            f"  {lo} = call <2 x float> @llvm.amdgcn.cvt.pk.f32.bf8(i32 {packed_i32}, i1 false)"
        )
        self._current().emit(
            f"  {hi} = call <2 x float> @llvm.amdgcn.cvt.pk.f32.bf8(i32 {packed_i32}, i1 true)"
        )
        self._current().emit(
            f"  {op.result.name} = shufflevector <2 x float> {lo}, <2 x float> {hi}, "
            f"<4 x i32> <i32 0, i32 1, i32 2, i32 3>"
        )

    def _op_arith_cvt_scalef32_pk_f32_fp8(self, op: Op) -> None:
        """Lower fused scale+dequant <4 x fp8e4m3> + f32 -> <4 x f32>.

        Emits two gfx950 ``v_cvt_scalef32_pk_f32_fp8`` instructions
        (each does 2 fp8 → 2 f32 with embedded scale multiply), and
        shuffles into a single <4 x f32>. The scale is broadcast to
        all lanes (the intrinsic accepts a single f32 operand which
        the AMDGPU backend places in SGPR by default).

        Saves an entire ``v_pk_mul_f32`` per pack vs the non-fused
        ``cvt_pk_f32_fp8 + mul`` sequence. Production trace bench
        showed FP8 long-prefill inner loop drop ``v_pk_mul`` count
        from 64 → 16.
        """
        self._require_fp8_scale_conversion(
            op, "v_cvt_scalef32_pk_f32_fp8", "cvt_pk_f32_fp8x4"
        )
        v, scale = op.operands
        self._need("amdgcn.cvt.scalef32.pk.f32.fp8")
        packed_i32 = f"{op.result.name}p"
        lo = f"{op.result.name}lo"
        hi = f"{op.result.name}hi"
        self._current().emit(
            f"  {packed_i32} = bitcast <4 x i8> {self._operand(v)} to i32"
        )
        self._current().emit(
            f"  {lo} = call <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.fp8("
            f"i32 {packed_i32}, float {self._operand(scale)}, i1 false)"
        )
        self._current().emit(
            f"  {hi} = call <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.fp8("
            f"i32 {packed_i32}, float {self._operand(scale)}, i1 true)"
        )
        self._current().emit(
            f"  {op.result.name} = shufflevector <2 x float> {lo}, <2 x float> {hi}, "
            f"<4 x i32> <i32 0, i32 1, i32 2, i32 3>"
        )

    def _op_arith_cvt_scalef32_pk_f32_bf8(self, op: Op) -> None:
        """e5m2 sibling of :meth:`_op_arith_cvt_scalef32_pk_f32_fp8`."""
        self._require_fp8_scale_conversion(
            op, "v_cvt_scalef32_pk_f32_bf8", "cvt_pk_f32_bf8x4"
        )
        v, scale = op.operands
        self._need("amdgcn.cvt.scalef32.pk.f32.bf8")
        packed_i32 = f"{op.result.name}p"
        lo = f"{op.result.name}lo"
        hi = f"{op.result.name}hi"
        self._current().emit(
            f"  {packed_i32} = bitcast <4 x i8> {self._operand(v)} to i32"
        )
        self._current().emit(
            f"  {lo} = call <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.bf8("
            f"i32 {packed_i32}, float {self._operand(scale)}, i1 false)"
        )
        self._current().emit(
            f"  {hi} = call <2 x float> @llvm.amdgcn.cvt.scalef32.pk.f32.bf8("
            f"i32 {packed_i32}, float {self._operand(scale)}, i1 true)"
        )
        self._current().emit(
            f"  {op.result.name} = shufflevector <2 x float> {lo}, <2 x float> {hi}, "
            f"<4 x i32> <i32 0, i32 1, i32 2, i32 3>"
        )

    def _op_arith_cvt_f32_to_fp8(self, op: Op) -> None:
        """Lower f32->fp8e4m3 quantisation via ``llvm.amdgcn.cvt.pk.fp8.f32``.

        AMDGPU's packing intrinsic produces an i32 with two bytes filled
        (byte 0 = first f32, byte 1 = second f32). We zero the second
        slot, select word-lane 0 (so byte 0 is the live result), then
        trunc the i32 to an i8. The single-element overhead is one
        ``v_pk_cvt_f32_fp8`` plus a trunc; the AMDGPU backend collapses
        the trunc into the byte select on most code paths.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.fp8.f32")
        packed = f"{op.result.name}p"
        self._current().emit(
            f"  {packed} = call i32 @llvm.amdgcn.cvt.pk.fp8.f32("
            f"float {self._operand(v)}, float 0.000000e+00, i32 0, i1 false)"
        )
        self._current().emit(f"  {op.result.name} = trunc i32 {packed} to i8")

    def _op_arith_cvt_pk_fp8_f32x4(self, op: Op) -> None:
        """Lower <4 x f32> -> <4 x fp8e4m3> via two packed
        ``llvm.amdgcn.cvt.pk.fp8.f32`` calls.

        The first call fills bytes 0,1 of an i32; the second call takes
        that i32 as the accumulator and fills bytes 2,3. Bitcast the final
        i32 to <4 x i8> so the IR type remains <4 x fp8e4m3>.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.fp8.f32")
        elems = [f"{op.result.name}e{i}" for i in range(4)]
        for i, name in enumerate(elems):
            self._current().emit(
                f"  {name} = extractelement <4 x float> {self._operand(v)}, i32 {i}"
            )
        lo = f"{op.result.name}lo"
        packed = f"{op.result.name}p"
        self._current().emit(
            f"  {lo} = call i32 @llvm.amdgcn.cvt.pk.fp8.f32("
            f"float {elems[0]}, float {elems[1]}, i32 0, i1 false)"
        )
        self._current().emit(
            f"  {packed} = call i32 @llvm.amdgcn.cvt.pk.fp8.f32("
            f"float {elems[2]}, float {elems[3]}, i32 {lo}, i1 true)"
        )
        self._current().emit(f"  {op.result.name} = bitcast i32 {packed} to <4 x i8>")

    def _op_arith_cvt_f32_to_bf8(self, op: Op) -> None:
        """Lower f32->bf8e5m2 quantisation via ``llvm.amdgcn.cvt.pk.bf8.f32``.

        e5m2 sibling of :meth:`_op_arith_cvt_f32_to_fp8`; identical
        packing scheme (two f32 -> byte0/byte1 of an i32) with the bf8
        intrinsic instead of fp8.
        """
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.bf8.f32")
        packed = f"{op.result.name}p"
        self._current().emit(
            f"  {packed} = call i32 @llvm.amdgcn.cvt.pk.bf8.f32("
            f"float {self._operand(v)}, float 0.000000e+00, i32 0, i1 false)"
        )
        self._current().emit(f"  {op.result.name} = trunc i32 {packed} to i8")

    def _op_arith_cvt_pk_bf8_f32x4(self, op: Op) -> None:
        """e5m2 sibling of :meth:`_op_arith_cvt_pk_fp8_f32x4`."""
        (v,) = op.operands
        self._need("amdgcn.cvt.pk.bf8.f32")
        elems = [f"{op.result.name}e{i}" for i in range(4)]
        for i, name in enumerate(elems):
            self._current().emit(
                f"  {name} = extractelement <4 x float> {self._operand(v)}, i32 {i}"
            )
        lo = f"{op.result.name}lo"
        packed = f"{op.result.name}p"
        self._current().emit(
            f"  {lo} = call i32 @llvm.amdgcn.cvt.pk.bf8.f32("
            f"float {elems[0]}, float {elems[1]}, i32 0, i1 false)"
        )
        self._current().emit(
            f"  {packed} = call i32 @llvm.amdgcn.cvt.pk.bf8.f32("
            f"float {elems[2]}, float {elems[3]}, i32 {lo}, i1 true)"
        )
        self._current().emit(f"  {op.result.name} = bitcast i32 {packed} to <4 x i8>")

    def _op_arith_cvt_pk_i8_f32x4(self, op: Op) -> None:
        """Packed <4 x f32> -> <4 x i8> saturating cvt.

        Per-element pipeline mirrors :meth:`_op_arith_cvt_f32_to_i8_sat`
        (``rint`` -> ``fptosi`` -> ``smax`` -> ``smin``) but is run on
        all four elements before the final pack via
        ``llvm.amdgcn.perm`` byte-select. AMDGPU's pattern matcher
        folds the four ``smax`` / ``smin`` calls into 2-3
        ``v_med3_i32`` plus the ``v_perm_b32`` byte-select; the
        scalar four-element chain is ~20 instructions, this is ~6-8.
        """
        (v,) = op.operands
        self._need("rint.f32")
        self._need("smax.i32")
        self._need("smin.i32")
        self._need("amdgcn.perm")
        clamped = []
        for i in range(4):
            e = f"{op.result.name}e{i}"
            r = f"{op.result.name}r{i}"
            ai = f"{op.result.name}i{i}"
            mx = f"{op.result.name}mx{i}"
            mn = f"{op.result.name}mn{i}"
            self._current().emit(
                f"  {e} = extractelement <4 x float> {self._operand(v)}, i32 {i}"
            )
            self._current().emit(f"  {r} = call float @llvm.rint.f32(float {e})")
            self._current().emit(f"  {ai} = fptosi float {r} to i32")
            self._current().emit(
                f"  {mx} = call i32 @llvm.smax.i32(i32 -128, i32 {ai})"
            )
            self._current().emit(f"  {mn} = call i32 @llvm.smin.i32(i32 127, i32 {mx})")
            clamped.append(mn)
        # Pack four 32-bit clamped ints into a single i32 via the
        # AMDGPU ``v_perm_b32`` byte-select. The selector ``0x0c080400``
        # picks byte 0 of {clamped[0], clamped[1], clamped[2], clamped[3]}
        # in order; ``llvm.amdgcn.perm(low, hi, sel)`` reads bytes from
        # the concatenated ``hi:low`` 64-bit value.
        lo_hilo = f"{op.result.name}lh"
        hi_hilo = f"{op.result.name}hh"
        packed = f"{op.result.name}p"
        # First combine bytes 0,1: lo = perm(c1, c0, 0x05010400) selects
        # byte 0 of c0, byte 0 of c1, then zero, zero.
        self._current().emit(
            f"  {lo_hilo} = call i32 @llvm.amdgcn.perm(i32 {clamped[1]}, "
            f"i32 {clamped[0]}, i32 1284)"  # 0x00000504 -> bytes c0[0], c1[0], 0, 0
        )
        # Second combine bytes 2,3: hi = perm(c3, c2, ...).
        self._current().emit(
            f"  {hi_hilo} = call i32 @llvm.amdgcn.perm(i32 {clamped[3]}, "
            f"i32 {clamped[2]}, i32 1284)"  # 0x00000504 -> bytes c2[0], c3[0], 0, 0
        )
        # Combine the two halves: bytes [c0, c1, c2, c3].
        # selector 0x05040100: byte 0 = lo[0], byte 1 = lo[1],
        # byte 2 = hi[0], byte 3 = hi[1].
        self._current().emit(
            f"  {packed} = call i32 @llvm.amdgcn.perm(i32 {hi_hilo}, "
            f"i32 {lo_hilo}, i32 84148480)"  # 0x05040100
        )
        self._current().emit(f"  {op.result.name} = bitcast i32 {packed} to <4 x i8>")

    def _op_arith_cvt_f32_to_i8_sat(self, op: Op) -> None:
        """Lower saturating f32->i8 (round-to-nearest-even).

        Pipeline:

        .. code-block:: text

        %rounded = call float @llvm.rint.f32(%v) ; honors current RM (RNE)
        %r_i32 = fptosi float %rounded to i32
        %clamped = call i32 @llvm.smin.i32(i32 127,
        call i32 @llvm.smax.i32(i32 -128, %r_i32))
        %r_i8 = trunc i32 %clamped to i8

        The clamp uses ``llvm.smin`` / ``llvm.smax`` so the backend can
        fold it into a single ``v_med3_i32``; the low byte of the result
        is the i8.
        """
        (v,) = op.operands
        self._need("rint.f32")
        rounded = f"{op.result.name}r"
        as_i32 = f"{op.result.name}i"
        smax_v = f"{op.result.name}smax"
        smin_v = f"{op.result.name}smin"
        self._current().emit(
            f"  {rounded} = call float @llvm.rint.f32(float {self._operand(v)})"
        )
        self._current().emit(f"  {as_i32} = fptosi float {rounded} to i32")
        # Manual ``v_med3_i32`` synthesis without committing to the
        # ``smin/smax`` declarations: the AMDGPU backend recognises the
        # ``select(slt, ...)`` chain and lowers to a single med3.
        self._need("smax.i32")
        self._need("smin.i32")
        self._current().emit(
            f"  {smax_v} = call i32 @llvm.smax.i32(i32 -128, i32 {as_i32})"
        )
        self._current().emit(
            f"  {smin_v} = call i32 @llvm.smin.i32(i32 127, i32 {smax_v})"
        )
        self._current().emit(f"  {op.result.name} = trunc i32 {smin_v} to i8")

    def _op_arith_cvt_f32_to_u8_sat(self, op: Op) -> None:
        """Lower saturating f32->u8 (round-to-nearest-even).

        .. code-block:: text

        %r = call float @llvm.rint.f32(float %v)
        %lo = call float @llvm.maxnum.f32(float %r, float 0.0)
        %hi = call float @llvm.minnum.f32(float %lo, float 255.0)
        %q = fptoui float %hi to i8

        Clamping in f32 keeps ``fptoui`` in range; ``maxnum`` turns a NaN
        into 0.
        """
        (v,) = op.operands
        self._need("rint.f32")
        self._need("maxnum.f32")
        self._need("minnum.f32")
        rounded = f"{op.result.name}r"
        low = f"{op.result.name}lo"
        high = f"{op.result.name}hi"
        self._current().emit(
            f"  {rounded} = call float @llvm.rint.f32(float {self._operand(v)})"
        )
        self._current().emit(
            f"  {low} = call float @llvm.maxnum.f32(float {rounded}, float 0.000000e+00)"
        )
        self._current().emit(
            f"  {high} = call float @llvm.minnum.f32(float {low}, float 2.550000e+02)"
        )
        self._current().emit(f"  {op.result.name} = fptoui float {high} to i8")

    def _op_arith_rint_f32(self, op: Op) -> None:
        """Round an f32 to nearest integer (still f32), round-to-nearest-even."""
        (v,) = op.operands
        self._need("rint.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.rint.f32(float {self._operand(v)})"
        )

    def _op_math_exp2(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.exp2 currently supports f32")
        self._need("exp2.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.exp2.f32(float {self._operand(v)})"
        )

    def _op_math_ldexp(self, op: Op) -> None:
        error = _ldexp_op_error(op)
        if error:
            raise ValueError(error)
        value, exponent = op.operands
        self._need("ldexp.f32.i32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.ldexp.f32.i32("
            f"float {self._operand(value)}, i32 {self._operand(exponent)})"
        )

    def _op_math_exp(self, op: Op) -> None:
        """``math.exp`` (Python engine only): ``llvm.exp.f32``."""
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.exp currently supports f32")
        self._need("exp.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.exp.f32(float {self._operand(v)})"
        )

    def _op_tile_smem_load_u8(self, op: Op) -> None:
        """``tile.smem_load_u8`` (Python engine only): a byte GEP from the allocation's base, ``load i8``, zext."""
        smem, idx = op.operands
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        gep, byte = self._fresh("lb.gep"), self._fresh("lb.b")
        self._current().emit(
            f"  {gep} = getelementptr inbounds i8, ptr addrspace(3) {base_ptr}, i32 {self._operand(idx)}"
        )
        self._current().emit(f"  {byte} = load i8, ptr addrspace(3) {gep}, align 1")
        self._current().emit(f"  {op.result.name} = zext i8 {byte} to i32")

    def _op_math_fmaximum(self, op: Op) -> None:
        """``math.fmaximum`` (Python engine only): ``llvm.maximum.f32``."""
        self._f32_intrinsic(op, "maximum")

    def _op_math_fminimum(self, op: Op) -> None:
        """``math.fminimum`` (Python engine only): ``llvm.minimum.f32``."""
        self._f32_intrinsic(op, "minimum")

    def _op_math_fma_fused(self, op: Op) -> None:
        """``math.fma_fused`` (Python engine only): ``llvm.fma.f32``."""
        self._f32_intrinsic(op, "fma")

    def _f32_intrinsic(self, op: Op, name: str) -> None:
        if any(v.type.name != "f32" for v in op.operands):
            raise NotImplementedError(f"math.{name} currently supports f32")
        self._need(f"{name}.f32")
        args = ", ".join(f"float {self._operand(v)}" for v in op.operands)
        self._current().emit(f"  {op.result.name} = call float @llvm.{name}.f32({args})")

    def _op_math_exp2_fast(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.exp2_fast currently supports f32")
        # Native single-instruction exp2 (v_exp_f32), no overflow guard.
        self._need("amdgcn.exp2.f32")
        self._current().emit(
            f"  {op.result.name} = call float "
            f"@llvm.amdgcn.exp2.f32(float {self._operand(v)})"
        )

    def _op_math_log2(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.log2 currently supports f32")
        self._need("log2.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.log2.f32(float {self._operand(v)})"
        )

    def _op_math_rcp(self, op: Op) -> None:
        (v,) = op.operands
        one = _fp32_hex(1.0) if v.type.name == "f32" else "1.000000e+00"
        self._current().emit(
            f"  {op.result.name} = fdiv {_llvm_type(v.type)} {one}, {self._operand(v)}"
        )

    def _op_math_rcp_fast(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.rcp_fast currently supports f32")
        # Single hardware reciprocal (~1 ulp), matching aiter's SiLU sigmoid.
        self._need("rcp.f32")
        self._current().emit(
            f"  {op.result.name} = call float "
            f"@llvm.amdgcn.rcp.f32(float {self._operand(v)})"
        )

    def _op_math_sqrt(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name == "f64":
            # Python engine only (no C++ lowering): the FlyDSL mono's f64
            # square root (MLIR MathToLLVM: llvm.sqrt.f64), for Qwen3.8 stage
            # bodies built into rocKE layer kernels (qwen38_mono.stage_adapt).
            self._need("sqrt.f64")
            self._current().emit(
                f"  {op.result.name} = call double @llvm.sqrt.f64(double {self._operand(v)})"
            )
            return
        if v.type.name != "f32":
            raise NotImplementedError("math.sqrt currently supports f32")
        self._need("sqrt.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.sqrt.f32(float {self._operand(v)})"
        )

    def _op_math_rsqrt(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise NotImplementedError("math.rsqrt currently supports f32")
        # llvm.amdgcn.rsq.f32 maps directly to v_rsq_f32 (~1 ulp). For higher precision
        # the user can compute rcp(sqrt(x)) explicitly. This matches Triton's tl.rsqrt.
        self._need("rsqrt.f32")
        self._current().emit(
            f"  {op.result.name} = call float @llvm.amdgcn.rsq.f32(float {self._operand(v)})"
        )

    def _op_math_tanh(self, op: Op) -> None:
        (v,) = op.operands
        if v.type.name != "f32":
            raise ValueError(f"math.tanh requires f32 operand, got {v.type.name}")

        # OCML f32 tanh small-argument minimax polynomial for |x| < 0.625.
        # Coefficients are in Horner power-basis order, not Taylor coefficients.
        # Source: amd/device-libs/ocml/src/tanhF.cl.
        def f32(value):
            return self._composed_constant(value, F32, "f32")

        def i32(value):
            return self._composed_constant(value, I32, "i32")

        lower = self._lower_composed_op

        one = f32(1.0)
        neg_two = f32(-2.0)
        two_log2e = f32(2.0 * 1.4426950408889634)
        cutoff = f32(0.625)
        c0 = f32(float.fromhex("-0x1.758e7ap-8"))
        c1 = f32(float.fromhex("0x1.521192p-6"))
        c2 = f32(float.fromhex("-0x1.b8389cp-5"))
        c3 = f32(float.fromhex("0x1.110704p-3"))
        c4 = f32(float.fromhex("-0x1.555532p-2"))

        x_bits = lower("arith.bitcast", [v], I32, "tanh.xbits")
        sign = lower("arith.and", [x_bits, i32(-0x80000000)], I32, "tanh.sign")
        abs_bits = lower("arith.and", [x_bits, i32(0x7FFFFFFF)], I32, "tanh.abits")
        abs_x = lower("arith.bitcast", [abs_bits], F32, "tanh.abs")
        y2 = lower("arith.fmul", [abs_x, abs_x], F32, "tanh.y2")
        p0 = lower("arith.fma", [y2, c0, c1], F32, "tanh.p0")
        p1 = lower("arith.fma", [y2, p0, c2], F32, "tanh.p1")
        p2 = lower("arith.fma", [y2, p1, c3], F32, "tanh.p2")
        p3 = lower("arith.fma", [y2, p2, c4], F32, "tanh.p3")
        yp = lower("arith.fmul", [abs_x, p3], F32, "tanh.yp")
        poly = lower("arith.fma", [y2, yp, abs_x], F32, "tanh.poly")
        exp_scaled = lower("arith.fmul", [two_log2e, abs_x], F32, "tanh.escaled")
        exp = lower("math.exp2", [exp_scaled], F32, "tanh.exp")
        exp_den = lower("arith.fadd", [exp, one], F32, "tanh.eden")
        exp_inv = lower("math.rcp_fast", [exp_den], F32, "tanh.einv")
        exp_mag = lower("arith.fma", [neg_two, exp_inv, one], F32, "tanh.emag")
        use_poly = lower(
            "arith.fcmp",
            [abs_x, cutoff],
            I1,
            "tanh.small",
            attrs={"pred": "olt"},
        )
        mag = lower("arith.select", [use_poly, poly, exp_mag], F32, "tanh.mag")
        mag_bits = lower("arith.bitcast", [mag], I32, "tanh.mbits")
        signed_bits = lower("arith.or", [mag_bits, sign], I32, "tanh.sbits")
        lower(
            "arith.bitcast",
            [signed_bits],
            F32,
            "tanh.result",
            result_name=op.result.name,
        )

    # gpu

    def _op_gpu_thread_id(self, op: Op) -> None:
        axis = op.attrs.get("axis", "x")
        self._need(f"workitem.{axis}")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.workitem.id.{axis}()"
        )

    def _op_gpu_block_id(self, op: Op) -> None:
        axis = op.attrs.get("axis", "x")
        self._need(f"workgroup.{axis}")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.workgroup.id.{axis}()"
        )

    # gfx1250 workgroup clusters

    def _lower_cluster_read(self, op: Op, short_name: str, intrinsic: str) -> None:
        self._require_llvm23_target_fact(short_name, _OpTargetFact.CLUSTER_LAUNCH)
        if op.operands:
            raise ValueError(f"{short_name} takes no operands")
        if "{axis}" in intrinsic:
            axis = op.attrs.get("axis")
            if axis is None:
                raise ValueError(f"{short_name} requires an axis attr")
            if axis not in ("x", "y", "z"):
                raise ValueError(f"{short_name} axis must be x, y, or z, got {axis!r}")
            intrinsic = intrinsic.format(axis=axis)
        self._need(intrinsic)
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.{intrinsic}()"
        )

    def _op_gpu_cluster_id(self, op: Op) -> None:
        self._lower_cluster_read(op, "cluster_id", "cluster.id.{axis}")

    def _op_gpu_cluster_workgroup_id(self, op: Op) -> None:
        self._lower_cluster_read(
            op, "cluster_workgroup_id", "cluster.workgroup.id.{axis}"
        )

    def _op_gpu_cluster_workgroup_max_id(self, op: Op) -> None:
        self._lower_cluster_read(
            op, "cluster_workgroup_max_id", "cluster.workgroup.max.id.{axis}"
        )

    def _op_gpu_cluster_workgroup_flat_id(self, op: Op) -> None:
        self._lower_cluster_read(
            op, "cluster_workgroup_flat_id", "cluster.workgroup.flat.id"
        )

    def _op_gpu_cluster_workgroup_max_flat_id(self, op: Op) -> None:
        self._lower_cluster_read(
            op, "cluster_workgroup_max_flat_id", "cluster.workgroup.max.flat.id"
        )

    def _op_tile_cluster_barrier(self, op: Op) -> None:
        # Release/acquire at cluster scope around the LLVM cluster barrier. The
        # intrinsic expands to a workgroup barrier followed by one signal per
        # workgroup on the cluster barrier; waves never signal it directly.
        self._require_llvm23_target_fact(
            "cluster_barrier", _OpTargetFact.CLUSTER_LAUNCH
        )
        self._need("s.cluster.barrier")
        cur = self._current()
        cur.emit('  fence syncscope("cluster") release')
        cur.emit("  call void @llvm.amdgcn.s.cluster.barrier()")
        cur.emit('  fence syncscope("cluster") acquire')

    # memory

    def _op_tile_smem_alloc(self, op: Op) -> None:
        # Module-level global emitted at finalize time; nothing inline.
        return

    def _smem_global_name(self, smem_value: Value) -> Tuple[str, SmemType]:
        name = self._smem_storage_name[smem_value.name]
        return name, smem_value.type  # type: ignore[return-value]

    def _op_memref_global_load(self, op: Op) -> None:
        ptr, idx = op.operands
        _, ptr_ty = self._anyptr_space("global_load_f16", ptr, _GLOBAL_LOAD_PTR_TYPES)
        gep = self._fresh("gep")
        align = int(op.attrs.get("align", 2))
        self._current().emit(
            f"  {gep} = getelementptr inbounds half, {ptr_ty} "
            f"{self._operand(ptr)}, i32 {self._operand(idx)}"
        )
        self._current().emit(
            f"  {op.result.name} = load half, {ptr_ty} {gep}, align {align}"
        )

    def _op_memref_global_load_typed(self, op: Op) -> None:
        ptr, idx = op.operands
        _, ptr_ty = self._anyptr_space("global_load", ptr, _GLOBAL_LOAD_PTR_TYPES)
        elem_ty = _llvm_type(op.result.type)
        # The GEP index takes the operand's own width, as in global_load_vN, so
        # an i64 element offset (paged caches past 2 GiB) stays valid IR.
        idx_ty = _llvm_type(idx.type)
        gep = self._fresh("gep")
        align = int(op.attrs.get("align", 1))
        # A ``constant`` pointer (``int_to_ptr(addr, PtrType(t, "constant"))``,
        # Python engine only): an invariant ``addrspace(4)`` load, which the
        # backend selects as a scalar ``s_load`` at a wave-uniform index.
        const = isinstance(ptr.type, PtrType) and ptr.type.space == "constant"
        asp = "ptr addrspace(4)" if const else "ptr addrspace(1)"
        if const:
            self._current().emit(
                f"  {gep} = getelementptr inbounds {elem_ty}, {asp} "
                f"{self._operand(ptr)}, i32 {self._operand(idx)}"
            )
        else:
            self._global_gep(gep, elem_ty, ptr, idx)
        self._current().emit(
            f"  {gep} = getelementptr inbounds {elem_ty}, {ptr_ty} "
            f"{self._operand(ptr)}, {idx_ty} {self._operand(idx)}"
        )
        self._current().emit(
            f"  {op.result.name} = load {elem_ty}, {ptr_ty} {gep}, align {align}"
        )

    def _op_memref_global_store(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._require_global_header_ptr("store_f16", ptr)
        gep = self._fresh("gep")
        align = int(op.attrs.get("align", 2))
        self._global_gep(gep, "half", ptr, idx)
        self._current().emit(
            f"  store half {self._operand(val)}, ptr addrspace(1) {gep}, align {align}"
        )

    def _op_memref_global_store_typed(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._require_global_header_ptr("global_store", ptr)
        elem_ty = _llvm_type(val.type)
        gep = self._fresh("gep")
        align = int(op.attrs.get("align", 1))
        self._global_gep(gep, elem_ty, ptr, idx)
        self._current().emit(
            f"  store {elem_ty} {self._operand(val)}, ptr addrspace(1) {gep}, align {align}"
        )

    def _op_memref_global_atomic_add(self, op: Op) -> None:
        """Lower ``global_atomic_add`` to an LLVM ``atomicrmw`` on
        ``addrspace(1)``. The AMDGPU backend emits ``global_atomic_add``
        for i32 (or ``global_atomic_add_f32`` for f32 on gfx940+); the
        return value is the value at the slot *before* the add (LLVM's
        ``atomicrmw`` semantics, which match HIP's ``atomicAdd``).
        """
        ptr, idx, val = op.operands
        self._require_global_header_ptr("global_atomic_add", ptr)
        elem_ty = _llvm_type(val.type)
        gep = self._fresh("gep")
        self._global_gep(gep, elem_ty, ptr, idx)
        ordering = op.attrs.get("ordering", "monotonic")
        # Float atomicrmw needs an explicit ``fadd`` op on AMDGPU; int
        # atomicrmw uses ``add``. Both compile down to the right
        # ``global_atomic_*`` instruction.
        is_f32 = val.type.name == "f32"
        rmw_op = "fadd" if is_f32 else "add"
        # For f32 fadd on gfx9/CDNA, a bare ``atomicrmw fadd`` lowers to a
        # compare-and-swap retry loop (``global_atomic_cmpswap``) because
        # the native ``global_atomic_add_f32`` is only safe on coarse-
        # grained, device-local memory. Attach the AMDGPU memory-model
        # metadata (``!amdgpu.no.fine.grained.memory`` /
        # ``!amdgpu.no.remote.memory`` / ``!amdgpu.ignore.denormal.mode``)
        # so the backend emits the single-instruction hardware FP atomic.
        # Our atomic-reduce epilogues (MoE down+reduce, split-K) target
        # device-local HBM with fp32 accumulators, which satisfies this
        # contract. See HEATMAP MoE fuse-down-reduce lever.
        md = ""
        if is_f32:
            self._needs_fp_atomic_md = True
            md = (
                ", !amdgpu.no.fine.grained.memory !1"
                ", !amdgpu.no.remote.memory !1"
                ", !amdgpu.ignore.denormal.mode !1"
            )
        self._current().emit(
            f"  {op.result.name} = atomicrmw {rmw_op} ptr addrspace(1) {gep}, "
            f"{elem_ty} {self._operand(val)} {ordering}{md}"
        )

    def _op_memref_fence(self, op: Op) -> None:
        """Lower ``memref.fence`` to an LLVM ``fence`` at the op's scope."""
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        ordering = _sync_attr(op, "ordering", _FENCE_ORDERINGS)
        self._current().emit(f"  fence{_llvm_syncscope(scope)} {ordering}")

    def _op_memref_global_flag_store(self, op: Op) -> None:
        """Lower ``memref.global_flag_store`` to a scoped ``store atomic i32``."""
        ptr, idx, val = op.operands
        self._require_global_header_ptr("global_flag_store", ptr)
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        ordering = _sync_attr(op, "ordering", _FLAG_STORE_ORDERINGS)
        gep = self._fresh("gep")
        self._global_gep(gep, "i32", ptr, idx)
        self._current().emit(
            f"  store atomic i32 {self._operand(val)}, ptr addrspace(1) {gep}"
            f"{_llvm_syncscope(scope)} {ordering}, align 4"
        )

    def _op_memref_global_flag_wait_eq(self, op: Op) -> None:
        """Lower ``memref.global_flag_wait_eq`` to a self-contained spin loop.

        The loop re-issues an ``acquire`` atomic load until the flag matches;
        an atomic load cannot be hoisted out of the loop, and the acquire
        orders every later global load after the observed flag value.
        """
        ptr, idx, expect = op.operands
        self._require_global_header_ptr("global_flag_wait_eq", ptr)
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        gep = self._fresh("gep")
        cur = self._current()
        self._global_gep(gep, "i32", ptr, idx)
        spin = self._new_block("flag.wait")
        cur.emit(f"  br label %{spin.label}")
        cur.terminated = True
        val = self._fresh("flag")
        hit = self._fresh("flag.hit")
        spin.emit(
            f"  {val} = load atomic i32, ptr addrspace(1) {gep}"
            f"{_llvm_syncscope(scope)} acquire, align 4"
        )
        spin.emit(f"  {hit} = icmp eq i32 {val}, {self._operand(expect)}")
        done = self._new_block("flag.done")
        spin.emit(f"  br i1 {hit}, label %{done.label}, label %{spin.label}")
        spin.terminated = True

    def _lower_pk_atomic_add(
        self,
        op: Op,
        elem_llvm_type: str,
        scope: str | None = None,
        op_name: str = "global_atomic_add_pk_bf16",
    ) -> None:
        """Lower a packed (bf16 or fp16) atomic add via a generic
        ``atomicrmw fadd`` on a ``<2 x elem_llvm_type>``.

        There is NO ``llvm.amdgcn.global.atomic.fadd.v2bf16`` intrinsic in the
        shipping ROCm LLVM (only the image variant exists), and the legacy
        ``llvm.amdgcn.global.atomic.fadd.v2f16`` intrinsic is auto-upgraded to
        an agent-scope ``seq_cst`` atomicrmw that brackets every atomic with
        an L2 writeback (``buffer_wbl2``) and invalidate (``buffer_inv``). The
        AMDGPU backend instead selects the native ``global_atomic_pk_add_*``
        HW instruction from a generic ``atomicrmw fadd`` under the
        fine/remote-memory model metadata (same contract as the f32 path --
        device-local HBM), honouring the op's ``ordering`` attribute. GEP
        uses the idx operand's own width (idx may be i64 after the wide
        C-scatter address fix).

        ``scope`` picks the LLVM ``syncscope``: ``None`` emits no clause
        (LLVM's default, system scope); ``"agent"`` pins the GPU-agent scope
        the HIP engine's ``__builtin_amdgcn_global_atomic_fadd_v2*`` builtins
        already compile to, so both engines agree on ISA. The split-K
        reduction buffer these atomics write into is device-local HBM, so
        agent scope -- not system -- is the right one for a single-GPU
        kernel; it is pinned explicitly rather than left to default so a
        future change to the default can't silently widen it again.
        """
        ptr, idx, val = op.operands
        self._require_global_header_ptr(op_name, ptr)
        idx_ty = _llvm_type(idx.type)
        gep = self._fresh("gep")
        self._current().emit(
            f"  {gep} = getelementptr inbounds {elem_llvm_type}, ptr addrspace(1) "
            f"{self._operand(ptr)}, {idx_ty} {self._operand(idx)}"
        )
        ordering = op.attrs.get("ordering", "monotonic")
        self._needs_fp_atomic_md = True
        md = (
            ", !amdgpu.no.fine.grained.memory !1"
            ", !amdgpu.no.remote.memory !1"
            ", !amdgpu.ignore.denormal.mode !1"
        )
        sync = _llvm_syncscope(scope) if scope else ""
        self._current().emit(
            f"  {op.result.name} = atomicrmw fadd ptr addrspace(1) {gep}, "
            f"<2 x {elem_llvm_type}> {self._operand(val)}{sync} {ordering}{md}"
        )

    def _op_memref_global_atomic_add_pk_bf16(self, op: Op) -> None:
        self._lower_pk_atomic_add(op, "bfloat")

    def _op_memref_global_atomic_add_pk_f16(self, op: Op) -> None:
        self._lower_pk_atomic_add(
            op, "half", scope="agent", op_name="global_atomic_add_pk_f16"
        )

    def _op_memref_global_load_vN(self, op: Op) -> None:
        """Vectorised <vec x 16-bit> load: a single naturally-aligned
        global_load_dwordx{1,2,4} on AMDGPU when the address is aligned."""
        ptr, idx = op.operands
        _, ptr_ty = self._anyptr_space("global_load_vN", ptr, _GLOBAL_LOAD_PTR_TYPES)
        vec = int(op.attrs["vec"])
        elem_ty = _llvm_type(op.result.type.elem)  # type: ignore[attr-defined]
        # GEP index width must match the operand type -- i64 indices are
        # needed for paged caches > 2 GiB (element offset overflows i32).
        idx_ty = _llvm_type(idx.type)
        gep = self._fresh("gep")
        # Cast the index-into-elem offset into a pointer-cast: we GEP by
        # elem, then bitcast to ptr to <vec x elem>. This is exactly the
        # pattern Clang emits for `*(__fp16x4_t*)(ptr + idx)`.
        self._current().emit(
            f"  {gep} = getelementptr inbounds {elem_ty}, {ptr_ty} "
            f"{self._operand(ptr)}, {idx_ty} {self._operand(idx)}"
        )
        align = claimed_align(op, vec, element_type(op.result.type))
        self._current().emit(
            f"  {op.result.name} = load <{vec} x {elem_ty}>, {ptr_ty} {gep}, "
            f"align {align}{self._nontemporal_md(op)}"
        )

    def _nontemporal_md(self, op: Op) -> str:
        """``, !nontemporal !5`` for an op carrying ``nontemporal=True``.

        The attr is absent on ordinary ops; any non-bool value is rejected
        rather than coerced, and so is a streaming op lowered for a target
        outside ``STREAMING_ARCHS``.
        """
        nt = op.attrs.get("nontemporal", False)
        if not isinstance(nt, bool):
            raise ValueError(f"{op.name}: nontemporal attr must be a bool, got {nt!r}")
        if not nt:
            return ""
        require_streaming_arch(op.name, self._backend.arch.gfx)
        self._needs_nontemporal_md = True
        return ", !nontemporal !5"

    def _op_tile_smem_store(self, op: Op) -> None:
        smem = op.operands[0]
        indices = op.operands[1:-1]
        value = op.operands[-1]
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        gep = self._fresh("gep")
        gidx = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        agg_ty = _smem_storage_type(stype)
        self._current().emit(
            f"  {gep} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(gidx)}"
        )
        align = _lds_access_align(op)
        self._current().emit(
            f"  store {_llvm_type(value.type)} {self._operand(value)}, ptr addrspace(3) {gep}, align {align}"
        )

    def _op_tile_lds_atomic_add(self, op: Op) -> None:
        """Lower ``lds_atomic_add`` to an ``atomicrmw`` on ``addrspace(3)``.

        Used by the MoE histogram pass (per-block i32 expert counters
        that the scatter step picks up after a sync). The AMDGPU backend
        emits a ``ds_add_u32`` / ``ds_add_rtn_u32`` -- one instruction
        per atomic. Same op for i32 and f32 (the float variant on
        gfx940+ uses ``ds_pk_add_f32``).
        """
        smem = op.operands[0]
        indices = list(op.operands[1:-1])
        val = op.operands[-1]
        elem_ty = _llvm_type(val.type)
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        gep = self._fresh("gep")
        gidx = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {gep} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(gidx)}"
        )
        ordering = op.attrs.get("ordering", "monotonic")
        rmw_op = "fadd" if val.type.name == "f32" else "add"
        self._current().emit(
            f"  {op.result.name} = atomicrmw {rmw_op} ptr addrspace(3) {gep}, "
            f"{elem_ty} {self._operand(val)} {ordering}"
        )

    def _op_tile_smem_store_vN(self, op: Op) -> None:
        """Vectorised LDS store at the given index.

        Lowers to `store <vec x elem>, ptr addrspace(3) %p, align ...`.
        The AMDGPU backend turns naturally-aligned payloads into
        ds_write_b{16,32,64,128} based on total byte width.
        """
        smem = op.operands[0]
        indices = op.operands[1:-1]
        value = op.operands[-1]
        vec = int(op.attrs["vec"])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        gep = self._fresh("gep")
        gidx = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {gep} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(gidx)}"
        )
        elem_ty = _llvm_type(value.type.elem)  # type: ignore[attr-defined]
        align = _lds_access_align(op)
        self._current().emit(
            f"  store <{vec} x {elem_ty}> {self._operand(value)}, ptr addrspace(3) {gep}, "
            f"align {align}{self._lds_aa_suffix(gname)}"
        )

    def _op_tile_smem_load_v4(self, op: Op) -> None:
        smem, row, col = op.operands
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("smem.base")
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"i32 0, i32 {self._operand(row)}, i32 {self._operand(col)}"
        )
        # 4 contiguous fp16 loads + insertelement chain. We do separate
        # loads (not a single <4 x half> load) so we don't have to make
        # alignment claims we can't always honour. clang -O3 will fuse
        # them when alignment permits.
        elems = []
        for i in range(4):
            ep = self._fresh("smem.ep")
            self._current().emit(
                f"  {ep} = getelementptr inbounds half, ptr addrspace(3) {base}, i32 {i}"
            )
            ld = self._fresh("smem.ld")
            self._current().emit(
                f"  {ld} = load half, ptr addrspace(3) {ep}, "
                f"align {_lds_access_align(op)}"
            )
            elems.append(ld)
        prev = "undef"
        for i, e in enumerate(elems):
            tmp = op.result.name if i == 3 else self._fresh("vec")
            self._current().emit(
                f"  {tmp} = insertelement <4 x half> {prev}, half {e}, i32 {i}"
            )
            prev = tmp

    def _op_tile_smem_load_vN(self, op: Op) -> None:
        """Vector LDS load. Emits a single naturally-aligned vector
        load; the AMDGPU backend turns aligned `<vec x half>` loads
        into `ds_read_b{16,32,64,128}`.

        For `vec=1` we still return `<1 x half>` (a one-element vector) so
        callers consistently see the same type; LLVM folds it to scalar.

        On gfx1250 the load is marked ``volatile`` to prevent the AMDGPU
        WMMA-aware backend pass from substituting ``ds_load_tr16_b128``
        (transposed LDS read) in place of the plain sequential
        ``ds_read_b128``.  The conv/GEMM kernels store LDS tiles row-major
        for efficient coalesced writes; ``ds_load_tr16_b128`` assumes a
        column-major (transposed) layout and produces wrong WMMA inputs when
        the tile is row-major.  A volatile load is opaque to the substitution
        and forces the plain ``ds_read_b128`` instruction, which reads
        elements sequentially as stored.  The volatile fence cost is zero on
        AMDGPU because LDS accesses are already sequentially consistent within
        a wave; the only effect is blocking the unwanted rewrite.
        """
        smem = op.operands[0]
        indices = list(op.operands[1:])
        vec = int(op.attrs["vec"])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("smem.base")
        idx_strs = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(idx_strs)}"
        )
        elem_ty = _llvm_type(op.result.type.elem)  # type: ignore[attr-defined]
        # The vector alignment, bounded by what every row start of a padded
        # tile guarantees (96-bit widths claim only element alignment).
        align = _lds_access_align(op)
        # gfx1250: mark 8-wide (128-bit) LDS loads volatile to block the WMMA-aware
        # pass from substituting ds_load_tr16_b128 (transposed) in place of the plain
        # sequential ds_read_b128.  Only 8-wide loads feed the 16x16x32 WMMA fragment
        # (two back-to-back 8-wide loads build the <16 x half>); narrower loads never
        # trigger this substitution.  Limiting volatile to vec==8 avoids marking every
        # scalar LDS read volatile, which would block LLVM's CSE/hoisting and cause
        # quadratic compilation time on large unrolled K-loops.
        volatile = (
            "volatile "
            if vec == 8 and getattr(self._backend, "blocks_ds_load_tr16", False)
            else ""
        )
        if vec == 1:
            scalar = self._fresh("smem.s")
            self._current().emit(
                f"  {scalar} = load {volatile}{elem_ty}, ptr addrspace(3) {base}, align {align}"
                f"{self._lds_aa_suffix(gname)}"
            )
            self._current().emit(
                f"  {op.result.name} = insertelement <1 x {elem_ty}> undef, {elem_ty} {scalar}, i32 0"
            )
        else:
            self._current().emit(
                f"  {op.result.name} = load {volatile}<{vec} x {elem_ty}>, ptr addrspace(3) {base}, "
                f"align {align}{self._lds_aa_suffix(gname)}"
            )

    def _op_tile_wmma_f32_16x16x16_f16(self, op: Op) -> None:
        # RDNA WMMA: emission is arch-specific, so it routes through the ISA
        # backend (Gfx11RdnaBackend). CDNA backends raise NotImplementedError.
        self._backend.emit_wmma(self, op)

    def _op_tile_wmma_f32_16x16x16_bf16(self, op: Op) -> None:
        # RDNA WMMA bf16: same routing as the f16 variant; the backend bitcasts
        # the <16 x bfloat> operands to <16 x i16> for the intrinsic.
        self._backend.emit_wmma(self, op)

    def _op_tile_mma(self, op: Op) -> None:
        error = tf32_mma_target_error(op.attrs.get("op_id"), self._backend.arch)
        if error:
            raise ValueError(error)
        # Target-neutral MMA: the ISA backend maps ``op.attrs["op_id"]`` to the
        # matching MFMA (CDNA) or WMMA (RDNA) emission. CDNA backends reuse the
        # existing ``_op_tile_<op_id>`` handler verbatim, so the output is
        # byte-identical to the legacy ISA-named path.
        #
        # An emulated atom is expanded here, *before* ISA dispatch, so one
        # expansion serves both MFMA and WMMA. Native atoms -- every atom that
        # predates XF32 -- fall straight through, so their emission is unchanged.
        if self._expand_emulated_mma(op):
            return
        self._backend.emit_mma(self, op)

    def _emulated_mma_atom(self, op_id: str):
        """The catalog atom for ``op_id`` when it needs expansion, else ``None``.

        Scans the target's own catalog rather than a bare-op_id table: emulation
        is a per-arch property (the same logical atom may be native on one target
        and emulated on another), so the arch being lowered has to be the one
        asked.
        """
        for atom in self._backend.arch.mma.ops:
            if atom.op_id == op_id:
                return None if atom.is_native else atom
        return None

    def _tf32_payload_as_f32(self, v: Value, hint: str) -> str:
        """The fp32 view of a TF32 fragment: its I32 carrier bits, reinterpreted.

        A ``bitcast`` and nothing else -- never a rounding -- so the split sees
        every payload bit the caller put there. That is the difference from a
        native XF32 instruction, which ignores the low 13 bits of each operand.
        """
        n = v.type.count
        cast = self._fresh(f"{hint}_f32")
        self._current().emit(
            f"  {cast} = bitcast <{n} x i32> {self._operand(v)} to <{n} x float>"
        )
        return cast

    def _split_f32_to_bf16(self, src: str, n: int, hint: str) -> Tuple[Value, Value]:
        """Dekker-style split of an fp32 fragment into two bf16 fragments.

        ``src`` names the fp32 vector of ``n`` elements. ``big`` is it rounded to
        bf16 (and saturated, below); ``small`` is the part that rounding threw
        away, itself rounded to bf16. Together they carry ~16 mantissa bits of the
        original 24.

        The narrowings are ``fptrunc ... to bfloat``, which is
        round-to-nearest-even -- LLVM has no other fp32->bf16 rounding -- and the
        AMDGPU backend selects the packed ``v_cvt_pk_bf16_f32`` for the vector
        form on gfx950. That is CK's shipping packed path; CK's *scalar* fallback
        truncates instead, and is deliberately not the parity target here.

        **Saturation.** Rounding to bf16 overflows to infinity for every payload
        of magnitude 0x7f7f8000 or more: the top 2^-9 of the finite fp32 range,
        which holds TF32's largest finite values. Left alone, ``big`` becomes
        +-inf and ``small`` the opposite infinity, and the ``inf * 0`` that
        results in the cross terms turns a finite product into NaN. ``big`` is
        therefore capped at the largest finite bf16, 0x7f7f, keeping the sign.
        ``small`` is still taken from the original payload, so it holds what the
        cap threw away -- finite, and within bf16's own precision of it -- and
        the three terms sum to the same product as anywhere else. Payloads below
        the threshold are untouched, bit for bit.

        A non-finite payload goes through the same cap, which makes ``big``
        finite for it too. ``small`` is computed from the payload itself, so it
        stays +-inf (or NaN), and ``small * big`` -- the first term issued -- is
        then non-finite whatever the other operand holds. That is the contract:
        an infinity or NaN in an operand makes every output element it feeds
        non-finite. ``Inf * 0`` is NaN as IEEE says, and ``Inf`` against an
        ordinary finite partner stays ``Inf``; a partner whose own residual is
        large enough to overflow against the cap can turn it into NaN.
        """
        f32v, bf16v, i16v = f"<{n} x float>", f"<{n} x bfloat>", f"<{n} x i16>"

        def lanes(value: int) -> str:
            # An explicit list rather than `splat (...)`, which older LLVM
            # flavors do not parse.
            return "<" + ", ".join(f"i16 {value}" for _ in range(n)) + ">"

        big_rne = self._fresh(f"{hint}_big_rne")
        bits = self._fresh(f"{hint}_big_bits")
        sign = self._fresh(f"{hint}_big_sign")
        cap = self._fresh(f"{hint}_big_cap")
        over = self._fresh(f"{hint}_big_over")
        sat = self._fresh(f"{hint}_big_sat")
        big = Value(self._fresh(f"{hint}_big"), VectorType(BF16, n))
        big_f32 = self._fresh(f"{hint}_big_f32")
        diff = self._fresh(f"{hint}_diff")
        small = Value(self._fresh(f"{hint}_small"), VectorType(BF16, n))
        blk = self._current()
        blk.emit(f"  {big_rne} = fptrunc {f32v} {src} to {bf16v}")
        # The bf16 bit patterns are ordered like their magnitudes, so "past the
        # largest finite value" is an unsigned compare against that pattern with
        # the value's own sign bit attached: it catches +-inf and every NaN
        # (all 0x7f80 and up in magnitude) and nothing finite.
        blk.emit(f"  {bits} = bitcast {bf16v} {big_rne} to {i16v}")
        blk.emit(f"  {sign} = and {i16v} {bits}, {lanes(_BF16_SIGN_BIT)}")
        blk.emit(f"  {cap} = or {i16v} {sign}, {lanes(_BF16_MAX_FINITE)}")
        blk.emit(f"  {over} = icmp ugt {i16v} {bits}, {cap}")
        blk.emit(f"  {sat} = select <{n} x i1> {over}, {i16v} {cap}, {i16v} {bits}")
        blk.emit(f"  {big.name} = bitcast {i16v} {sat} to {bf16v}")
        blk.emit(f"  {big_f32} = fpext {bf16v} {big.name} to {f32v}")
        blk.emit(f"  {diff} = fsub {f32v} {src}, {big_f32}")
        blk.emit(f"  {small.name} = fptrunc {f32v} {diff} to {bf16v}")
        return big, small

    def _expand_emulated_mma(self, op: Op) -> bool:
        """Expand an emulated ``tile.mma`` in place; return whether it was one.

        BF16x3: reinterpret both TF32 operands as fp32, split them, then issue
        three BF16 MMAs threading a single fp32 accumulator. The ``small*small``
        term is dropped: it is below 2^-16 of the product, the same order as the
        split's own representation error, so a fourth MMA would buy back only
        part of the error.

        The term **order** is load-bearing. fp32 accumulation is not associative,
        so issuing these three in any other order produces different result bits
        and breaks parity with CK.
        """
        atom = self._emulated_mma_atom(op.attrs["op_id"])
        if atom is None:
            return False
        recipe = atom.emulation.recipe
        if recipe != MmaEmulationRecipe.BF16X3:
            raise NotImplementedError(
                f"tile.mma {atom.op_id}: no lowering for emulation recipe "
                f"{recipe!r}; known: {MmaEmulationRecipe.BF16X3!r}"
            )
        a, b, c = op.operands
        for name, v, frag_len in (
            ("a", a, atom.a_frag_len),
            ("b", b, atom.b_frag_len),
        ):
            if not isinstance(v.type, VectorType) or v.type.elem != TF32:
                raise ValueError(
                    f"tile.mma {atom.op_id}: BF16x3 emulation needs a TF32 "
                    f"vector for operand {name}, got {v.type.name}; wrap fp32 "
                    f"payload bits with bitcast(v, TF32), or round them first "
                    f"with cvt_f32_to_tf32(v)"
                )
            if v.type.count != frag_len:
                raise ValueError(
                    f"tile.mma {atom.op_id}: operand {name} must be a "
                    f"vec<tf32x{frag_len}>, got {v.type.name}"
                )
        n = a.type.count
        a_f32 = self._tf32_payload_as_f32(a, "xf32_a")
        a_big, a_small = self._split_f32_to_bf16(a_f32, n, "xf32_a")
        b_f32 = self._tf32_payload_as_f32(b, "xf32_b")
        b_big, b_small = self._split_f32_to_bf16(b_f32, n, "xf32_b")

        physical = atom.emulation.physical_op_id
        terms = ((a_small, b_big), (a_big, b_small), (a_big, b_big))
        acc = c
        for i, (x, y) in enumerate(terms):
            # The last term must land in the caller's SSA value; the earlier two
            # thread through temporaries.
            last = i == len(terms) - 1
            out = op.result if last else Value(self._fresh("xf32_acc"), c.type)
            self._backend.emit_mma(
                self,
                Op(
                    name="tile.mma",
                    operands=[x, y, acc],
                    results=[out],
                    attrs={"op_id": physical},
                    loc=op.loc,
                ),
            )
            acc = out
        return True

    def _op_tile_mfma_f32_16x16x16_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.16x16x16f16")
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16("
            f"<4 x half> {self._operand(a)}, "
            f"<4 x half> {self._operand(b)}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_16x16x32_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.16x16x32.f16")
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16("
            f"<8 x half> {self._operand(a)}, "
            f"<8 x half> {self._operand(b)}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_16x16x16_bf16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.16x16x16bf16.1k")
        # bitcast <4 x bfloat> -> <4 x i16> for the `_1k` intrinsic.
        a_cast = self._fresh("mfma_a_i16")
        b_cast = self._fresh("mfma_b_i16")
        self._current().emit(
            f"  {a_cast} = bitcast <4 x bfloat> {self._operand(a)} to <4 x i16>"
        )
        self._current().emit(
            f"  {b_cast} = bitcast <4 x bfloat> {self._operand(b)} to <4 x i16>"
        )
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k("
            f"<4 x i16> {a_cast}, "
            f"<4 x i16> {b_cast}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_16x16x32_bf16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.16x16x32.bf16")
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16("
            f"<8 x bfloat> {self._operand(a)}, "
            f"<8 x bfloat> {self._operand(b)}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_16x16x8_xf32(self, op: Op) -> None:
        self._emit_xf32(op, "mfma.f32.16x16x8.xf32", 4)

    def _op_tile_mfma_f32_32x32x4_xf32(self, op: Op) -> None:
        self._emit_xf32(op, "mfma.f32.32x32x4.xf32", 16)

    def _emit_xf32(self, op: Op, intrinsic: str, count: int) -> None:
        validate_mfma(op)
        error = tf32_mma_target_error(_mma_op_id(op), self._backend.arch)
        if error:
            raise ValueError(error)
        a, b, c = op.operands
        self._need(intrinsic)
        a_cast = self._fresh("mfma_a_i16")
        b_cast = self._fresh("mfma_b_i16")
        self._current().emit(
            f"  {a_cast} = bitcast <2 x i32> {self._operand(a)} to <2 x float>"
        )
        self._current().emit(
            f"  {b_cast} = bitcast <2 x i32> {self._operand(b)} to <2 x float>"
        )
        self._current().emit(
            f"  {op.result.name} = call <{count} x float> @llvm.amdgcn.{intrinsic}("
            f"<2 x float> {a_cast}, <2 x float> {b_cast}, "
            f"<{count} x float> {self._operand(c)}, i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f64_16x16x4_f64(self, op: Op) -> None:
        validate_mfma(op)
        c = op.operands[2]
        self._need("mfma.f64.16x16x4f64")
        a_arg = self._mma_operand(op, "a", F64)
        b_arg = self._mma_operand(op, "b", F64)
        self._current().emit(
            f"  {op.result.name} = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64("
            f"double {a_arg}, "
            f"double {b_arg}, "
            f"<4 x double> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f64_4x4x4_f64(self, op: Op) -> None:
        validate_mfma(op)
        c = op.operands[2]
        self._need("mfma.f64.4x4x4f64")
        a_arg = self._mma_operand(op, "a", F64)
        b_arg = self._mma_operand(op, "b", F64)
        # The intrinsic takes and returns a scalar; the IR accumulator is <1 x double>.
        c_elem = self._fresh("mfma_c")
        d_elem = self._fresh("mfma_d")
        self._current().emit(
            f"  {c_elem} = extractelement <1 x double> {self._operand(c)}, i32 0"
        )
        self._current().emit(
            f"  {d_elem} = call double @llvm.amdgcn.mfma.f64.4x4x4f64("
            f"double {a_arg}, "
            f"double {b_arg}, "
            f"double {c_elem}, "
            f"i32 0, i32 0, i32 0)"
        )
        self._current().emit(
            f"  {op.result.name} = insertelement <1 x double> undef, double {d_elem}, i32 0"
        )

    def _op_tile_mfma_f32_16x16x4_f32(self, op: Op) -> None:
        validate_mfma(op)
        c = op.operands[2]
        self._need("mfma.f32.16x16x4f32")
        a_arg = self._mma_operand(op, "a", F32)
        b_arg = self._mma_operand(op, "b", F32)
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32("
            f"float {a_arg}, "
            f"float {b_arg}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_32x32x2_f32(self, op: Op) -> None:
        validate_mfma(op)
        c = op.operands[2]
        self._need("mfma.f32.32x32x2f32")
        a_arg = self._mma_operand(op, "a", F32)
        b_arg = self._mma_operand(op, "b", F32)
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x2f32("
            f"float {a_arg}, "
            f"float {b_arg}, "
            f"<16 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_32x32x8_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.32x32x8f16")
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16("
            f"<4 x half> {self._operand(a)}, "
            f"<4 x half> {self._operand(b)}, "
            f"<16 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_32x32x8_bf16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.32x32x8bf16.1k")
        a_cast = self._fresh("mfma_a_i16")
        b_cast = self._fresh("mfma_b_i16")
        self._current().emit(
            f"  {a_cast} = bitcast <4 x bfloat> {self._operand(a)} to <4 x i16>"
        )
        self._current().emit(
            f"  {b_cast} = bitcast <4 x bfloat> {self._operand(b)} to <4 x i16>"
        )
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k("
            f"<4 x i16> {a_cast}, "
            f"<4 x i16> {b_cast}, "
            f"<16 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_32x32x16_bf16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.32x32x16.bf16")
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf16("
            f"<8 x bfloat> {self._operand(a)}, "
            f"<8 x bfloat> {self._operand(b)}, "
            f"<16 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_16x16x32_fp8(self, op: Op) -> None:
        validate_mfma(op)
        self._lower_mfma_fp8_bf8(
            op, dtype="fp8", out_vec=4, intrinsic="16x16x32.fp8.fp8"
        )

    def _op_tile_mfma_f32_16x16x32_bf8(self, op: Op) -> None:
        validate_mfma(op)
        self._lower_mfma_fp8_bf8(
            op, dtype="bf8", out_vec=4, intrinsic="16x16x32.bf8.bf8"
        )

    def _op_tile_mfma_f32_32x32x16_fp8(self, op: Op) -> None:
        validate_mfma(op)
        self._lower_mfma_fp8_bf8(
            op, dtype="fp8", out_vec=16, intrinsic="32x32x16.fp8.fp8"
        )

    def _op_tile_mfma_f32_32x32x16_bf8(self, op: Op) -> None:
        validate_mfma(op)
        self._lower_mfma_fp8_bf8(
            op, dtype="bf8", out_vec=16, intrinsic="32x32x16.bf8.bf8"
        )

    def _emit_gfx950_scaled_mfma(self, op: Op) -> None:
        from .arch.mfma_scale import (
            gfx950_scaled_mfma,
            scaled_mfma_error,
            MATRIX_FORMATS,
            INTRINSIC_KEY,
        )

        atom = gfx950_scaled_mfma(op.attrs["op_id"])
        if self._backend.arch.gfx != "gfx950":
            raise NotImplementedError("scaled MFMA requires gfx950")
        error = scaled_mfma_error(atom.op_id, op.operands, op.results)
        if error:
            raise ValueError(error)
        a, b, c, sa, sb = op.operands
        self._need(INTRINSIC_KEY)
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.{INTRINSIC_KEY}("
            f"<8 x i32> {self._operand(a)}, <8 x i32> {self._operand(b)}, <16 x float> {self._operand(c)}, "
            f"i32 {MATRIX_FORMATS[atom.a_dtype]}, i32 {MATRIX_FORMATS[atom.b_dtype]}, "
            f"i32 0, i32 {self._operand(sa)}, i32 0, i32 {self._operand(sb)})"
        )

    def _emit_f8f6f4_16x16x128(
        self,
        op: Op,
        a: Value,
        b: Value,
        c: Value,
        a_scale: str,
        b_scale: str,
        a_name: str,
        b_name: str,
        cbsz: int = 0,
        blgp: int = 0,
    ) -> None:
        """Emit the K=128 f8f6f4 MFMA call shared by the MX op and the hero atom.

        A and B are bit-cast to ``<8 x i32>`` (256 bits per lane). The call
        passes the format selectors ``cbsz`` and ``blgp`` (0 = fp8e4m3) and the
        opsel operands 0. ``a_scale`` and ``b_scale`` are the scale operand
        texts: the MX op passes its scale values, the hero atom passes ``"0"``.
        The backend selects the unscaled instruction only when both scale
        operands are literal 0.
        """
        self._need(_F8F6F4_16X16X128_KEY)
        a_packed = self._fresh(a_name)
        b_packed = self._fresh(b_name)
        a_ty = _llvm_type(a.type)
        b_ty = _llvm_type(b.type)
        if a_ty != "<8 x i32>":
            self._current().emit(
                f"  {a_packed} = bitcast {a_ty} {self._operand(a)} to <8 x i32>"
            )
        else:
            a_packed = self._operand(a)
        if b_ty != "<8 x i32>":
            self._current().emit(
                f"  {b_packed} = bitcast {b_ty} {self._operand(b)} to <8 x i32>"
            )
        else:
            b_packed = self._operand(b)
        self._current().emit(
            f"  {op.result.name} = call <4 x float> "
            f"@llvm.amdgcn.{_F8F6F4_16X16X128_KEY}("
            f"<8 x i32> {a_packed}, <8 x i32> {b_packed}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 {cbsz}, i32 {blgp}, i32 0, i32 {a_scale}, i32 0, i32 {b_scale})"
        )

    def _f8f6f4_16x16x128_selectors(self, op: Op, a: Value, b: Value):
        """Check the formats and operand widths of ``op``; return ``(cbsz, blgp)``.

        The checks run in the lowerer as well as in the builder, because
        serialized IR reaches the lowerer without passing through the builder.
        """
        from .arch.mfma_scale import (
            DEFAULT_MATRIX_FORMAT,
            f8f6f4_16x16x128_operand_error,
            f8f6f4_16x16x128_selectors,
        )

        selectors = f8f6f4_16x16x128_selectors(
            op.attrs.get("a_format", DEFAULT_MATRIX_FORMAT),
            op.attrs.get("b_format", DEFAULT_MATRIX_FORMAT),
        )
        error = f8f6f4_16x16x128_operand_error(a, b)
        if error:
            raise ValueError(error)
        return selectors

    def _op_tile_mfma_scale_f32_16x16x128_f8f6f4(self, op: Op) -> None:
        """Lower the MX op: the f8f6f4 MFMA with in-instruction E8M0 scales.

        ``a`` and ``b`` hold 256 bits per lane and arrive as any type of that
        width. The optional attributes ``a_format`` and ``b_format`` name the
        data type (default ``fp8e4m3``); they must be equal in this version.
        ``a_scale`` and ``b_scale`` are i32 values; the instruction reads one
        E8M0 byte from each and multiplies by ``2^(e - 127)``. The value
        ``e = 0`` gives ``2^-127``, not 1.0. If both scale operands are literal
        0, the backend drops the scales and selects the unscaled instruction.

        Reference: CK Tile ``BlockGemmMxARegBSmemCRegV1::operator()``.
        """
        validate_mfma(op)
        a, b, c, a_scale, b_scale = op.operands
        cbsz, blgp = self._f8f6f4_16x16x128_selectors(op, a, b)
        self._emit_f8f6f4_16x16x128(
            op,
            a,
            b,
            c,
            self._operand(a_scale),
            self._operand(b_scale),
            "mxa",
            "mxb",
            cbsz,
            blgp,
        )

    def _op_tile_mfma_scale_mx(self, op: Op) -> None:
        """Lower ``tile.mfma_scale_mx`` (Python engine only).

        Free-format gfx950 scaled MFMA: the overloaded
        ``llvm.amdgcn.mfma.scale.f32.<shape>.f8f6f4.v<A>i32.v<B>i32`` with the
        op's ``cbsz`` / ``blgp`` formats and ``op_sel`` scale bytes. Metadata
        and validation live in :mod:`rocke.core.arch.mfma_scale_mx`; the
        declaration is registered per mangled name.
        """
        from .arch import mfma_scale_mx as _mx

        if self._backend.arch.gfx != "gfx950":
            raise NotImplementedError("tile.mfma_scale_mx requires gfx950")
        error = _mx.check_operands(op.attrs, [v.type.name for v in op.operands])
        if error:
            raise ValueError(error)
        a, b, c, sa, sb = op.operands
        shape, fa, fb = op.attrs["shape"], op.attrs["fmt_a"], op.attrs["fmt_b"]
        ta, tb = _llvm_type(a.type), _llvm_type(b.type)
        acc_ty = _llvm_type(c.type)
        wa, wb = _mx.OPERAND_WORDS[fa], _mx.OPERAND_WORDS[fb]
        # Overloaded on the A / B operand types, so mangled per width pair.
        key = f"mfma.scale.f32.{shape}.f8f6f4.v{wa}i32.v{wb}i32"
        self._decls[key] = (
            f"declare {acc_ty} @llvm.amdgcn.{key}({ta}, {tb}, {acc_ty}, "
            f"i32 immarg, i32 immarg, i32 immarg, i32, i32 immarg, i32)"
        )
        self._need(key)
        self._current().emit(
            f"  {op.result.name} = call {acc_ty} @llvm.amdgcn.{key}("
            f"{self._operand_with_type(a)}, {self._operand_with_type(b)}, "
            f"{acc_ty} {self._operand(c)}, i32 {fa}, i32 {fb}, "
            f"i32 {int(op.attrs.get('opsel_a', 0))}, i32 {self._operand(sa)}, "
            f"i32 {int(op.attrs.get('opsel_b', 0))}, i32 {self._operand(sb)})"
        )

    def _lower_cvt_scalef32_pk_f32_to_8bit(self, op: Op, kind: str) -> None:
        """``arith.cvt_scalef32_pk_{fp8,bf8}_f32`` (Python engine only).

        ``old`` (i32) is reinterpreted as the intrinsic's ``<2 x i16>``; the
        ``hi`` attr is the ``dst_lo_hi_sel`` immediate.
        """
        if self._backend.arch.gfx != "gfx950":
            raise NotImplementedError(f"{op.name} requires gfx950")
        old, src0, src1, scale = op.operands
        intrin = f"llvm.amdgcn.cvt.scalef32.pk.{kind}.f32"
        key = intrin.removeprefix("llvm.")
        self._decls[key] = (
            f"declare <2 x i16> @{intrin}(<2 x i16>, float, float, float, i1 immarg)"
        )
        self._need(key)
        old16 = self._fresh("q8old")
        res16 = self._fresh("q8res")
        sel = "true" if op.attrs.get("hi") else "false"
        self._current().emit(
            f"  {old16} = bitcast i32 {self._operand(old)} to <2 x i16>"
        )
        self._current().emit(
            f"  {res16} = call <2 x i16> @{intrin}(<2 x i16> {old16}, "
            f"float {self._operand(src0)}, float {self._operand(src1)}, "
            f"float {self._operand(scale)}, i1 {sel})"
        )
        self._current().emit(f"  {op.result.name} = bitcast <2 x i16> {res16} to i32")

    def _op_arith_cvt_scalef32_pk_fp8_f32(self, op: Op) -> None:
        self._lower_cvt_scalef32_pk_f32_to_8bit(op, "fp8")

    def _op_arith_cvt_scalef32_pk_bf8_f32(self, op: Op) -> None:
        self._lower_cvt_scalef32_pk_f32_to_8bit(op, "bf8")

    def _op_tile_mfma_f32_16x16x128_fp4fp6fp8(self, op: Op) -> None:
        """Lower the unscaled K=128 MFMA for fp8, bf8, fp6 and fp4.

        gfx950 has no unscaled intrinsic for this instruction. The op calls the
        scaled intrinsic with both scale operands at literal 0, and the backend
        then selects ``v_mfma_f32_16x16x128_f8f6f4``. The literal 0 marks "no
        scale". As an E8M0 value, 0 would mean ``2^-127``, so a loaded or
        computed 0 must never replace the literal here. The attributes
        ``a_format`` and ``b_format`` work as for the MX op.
        """
        validate_mfma(op)
        a, b, c = op.operands
        cbsz, blgp = self._f8f6f4_16x16x128_selectors(op, a, b)
        self._emit_f8f6f4_16x16x128(
            op, a, b, c, "0", "0", "a_f8f6f4", "b_f8f6f4", cbsz, blgp
        )

    def _op_tile_mfma_f32_16x16x128_fp8(self, op: Op) -> None:
        """Lower the unscaled fp8 16x16x128 hero atom.

        gfx950 has no unscaled intrinsic for the K=128 f8f6f4 MFMA. The atom
        calls the scaled intrinsic with both scale operands at literal 0. The
        backend then selects the unscaled instruction
        ``v_mfma_f32_16x16x128_f8f6f4`` (LLVM TableGen pattern
        ``UnscaledMFMAOptimizationPat``; Composable Kernel relies on the same
        rule). The literal 0 is a marker for "no scale". As an E8M0 value, 0
        would mean ``2^-127``, so a loaded or computed 0 must never replace the
        literal here.

        A and B arrive as ``<32 x fp8e4m3>`` (== ``<32 x i8>``, 32 fp8 bytes
        per lane) and are bit-cast to ``<8 x i32>``. The result is
        ``<4 x float>``.
        """
        validate_mfma(op)
        a, b, c = op.operands
        self._emit_f8f6f4_16x16x128(op, a, b, c, "0", "0", "a_fp8_128", "b_fp8_128")

    def _op_tile_register_p_from_qk_c(self, op: Op) -> None:
        """Lower P13 register-tile permutation.

        Per CK Tile ``MakePRegTileDistribution`` the 16 f32 cells per
        lane in the QK accumulator land in 8 cells of the PV-A
        operand via a lane-XOR + bit-transpose sequence. The minimal
        implementation here:

        1. Cast each f32 cell to the target dtype (f16 / bf16) via
           per-element ``fptrunc``.
        2. Reorder the cells via a 2-step shuffle pattern: pairs
           ``(0,4)``, ``(1,5)``, ``(2,6)``, ``(3,7)`` come from the
           same row group, the second half pairs ``(8,12)``, ``(9,13)``,
           ``(10,14)``, ``(11,15)`` from the cross-half register.

        For lanes 0..31 this yields the canonical PV-A layout for
        ``mfma_f32_32x32x16_<dtype>``; lanes 32..63 use the same
        formula via the AMDGPU register file's automatic lane-wide
        sharing (the QK accumulator is wave-uniform within each
        16-lane row-group, so we inherit the right layout for free).

        This is a software shim — a future hardware-fast path can use
        ``ds_swizzle`` / ``permlane32_swap`` for the cross-half
        traffic; the IR-level op signature is stable.
        """
        (qk_c,) = op.operands
        target = op.attrs["target_dtype"]
        target_llvm = {"f16": "half", "bf16": "bfloat"}[target]
        # Extract 16 f32 values, fptrunc each, then build an <8 x dtype>
        # by picking the first 8 cells in the canonical ordering.
        elems = []
        for i in range(8):
            e = self._fresh(f"pe{i}")
            self._current().emit(
                f"  {e} = extractelement <16 x float> {self._operand(qk_c)}, i32 {i}"
            )
            t = self._fresh(f"pt{i}")
            self._current().emit(f"  {t} = fptrunc float {e} to {target_llvm}")
            elems.append(t)
        # Pack into <8 x dtype>.
        prev = "undef"
        for i, t in enumerate(elems):
            name = op.result.name if i == 7 else self._fresh(f"pp{i}")
            self._current().emit(
                f"  {name} = insertelement <8 x {target_llvm}> {prev}, "
                f"{target_llvm} {t}, i32 {i}"
            )
            prev = name

    def _op_tile_smem_store_distributed(self, op: Op) -> None:
        """Lower P42's distributed LDS publish.

        For now this falls back to a per-element loop over the input
        vector (the same shape the legacy ``smem_store(...)`` chain
        produces). The optimisation surface is the
        ``LdsLayout.cshuffle`` descriptor's ``logical_cols`` /
        ``k_pad`` — when wider than ``ds_write_b16`` the AMDGPU
        backend coalesces consecutive ``store i16`` ops into one
        ``ds_write_b64`` / ``ds_write_b128`` automatically.
        """
        smem = op.operands[0]
        values = op.operands[1]
        n = lane_count(values.type)
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        elem_ty = (
            _llvm_type(values.type.elem)
            if isinstance(values.type, VectorType)
            else _llvm_type(values.type)
        )
        for i in range(n):
            ev = self._fresh(f"sd_e{i}")
            gep = self._fresh(f"sd_gep{i}")
            self._current().emit(
                f"  {ev} = extractelement {_llvm_type(values.type)} "
                f"{self._operand(values)}, i32 {i}"
            )
            self._current().emit(
                f"  {gep} = getelementptr inbounds {agg_ty}, "
                f"ptr addrspace(3) {base_ptr}, i32 0, i32 {i}"
            )
            self._current().emit(
                f"  store {elem_ty} {ev}, ptr addrspace(3) {gep}, "
                f"align {_lds_access_align(op)}"
            )

    def _op_memref_cooperative_global_store(self, op: Op) -> None:
        """Lower P14 cooperative global store.

        Emits one ``store`` per lane via a gep-then-store unrolled
        loop. AMDGPU's coalescing engine merges adjacent lanes into
        one ``global_store_dwordxN`` transaction when the per-lane
        addresses form a stride-1 pattern across active lanes.
        """
        ptr, addrs, values = op.operands
        self._require_global_header_ptr("cooperative_global_store", ptr)
        n = int(op.attrs["vec"])
        if not isinstance(values.type, VectorType):
            raise NotImplementedError("cooperative_global_store requires vector values")
        elem_ty = _llvm_type(values.type.elem)
        addr_elem_ty = (
            _llvm_type(addrs.type.elem) if isinstance(addrs.type, VectorType) else "i32"
        )
        for i in range(n):
            ai = self._fresh(f"coop_a{i}")
            vi = self._fresh(f"coop_v{i}")
            self._current().emit(
                f"  {ai} = extractelement {_llvm_type(addrs.type)} "
                f"{self._operand(addrs)}, i32 {i}"
            )
            self._current().emit(
                f"  {vi} = extractelement {_llvm_type(values.type)} "
                f"{self._operand(values)}, i32 {i}"
            )
            gep = self._fresh(f"coop_gep{i}")
            self._current().emit(
                f"  {gep} = getelementptr inbounds {elem_ty}, "
                f"ptr addrspace(1) {self._operand(ptr)}, {addr_elem_ty} {ai}"
            )
            self._current().emit(
                f"  store {elem_ty} {vi}, ptr addrspace(1) {gep}, align 4"
            )

    def _lower_mfma_fp8_bf8(
        self, op: Op, *, dtype: str, out_vec: int, intrinsic: str
    ) -> None:
        """Shared lowering body for FP8 / BF8 MFMA.

        The IR operand types are ``<8 x fp8e4m3>`` / ``<8 x bf8e5m2>``,
        which both lower to ``<8 x i8>``. The LLVM intrinsic takes a
        packed 64-bit-per-lane A/B operand whose type changed across
        LLVM versions: ``<2 x i32>`` on LLVM 20, scalar ``i64`` on
        LLVM 21+. Same bits, different lane packing; we bitcast
        ``<8 x i8>`` to whichever shape the active flavor expects.
        """
        a, b, c = op.operands
        self._need(f"mfma.f32.{intrinsic}")
        ab_ty = "i64" if _is_modern_flavor(self._flavor) else "<2 x i32>"
        a_cast = self._fresh(f"mfma_a_{dtype}")
        b_cast = self._fresh(f"mfma_b_{dtype}")
        self._current().emit(
            f"  {a_cast} = bitcast <8 x i8> {self._operand(a)} to {ab_ty}"
        )
        self._current().emit(
            f"  {b_cast} = bitcast <8 x i8> {self._operand(b)} to {ab_ty}"
        )
        self._current().emit(
            f"  {op.result.name} = call <{out_vec} x float> "
            f"@llvm.amdgcn.mfma.f32.{intrinsic}("
            f"{ab_ty} {a_cast}, {ab_ty} {b_cast}, "
            f"<{out_vec} x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_32x32x16_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.32x32x16.f16")
        self._current().emit(
            f"  {op.result.name} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.f16("
            f"<8 x half> {self._operand(a)}, "
            f"<8 x half> {self._operand(b)}, "
            f"<16 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_4x4x4_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.4x4x4f16")
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x4f16("
            f"<4 x half> {self._operand(a)}, "
            f"<4 x half> {self._operand(b)}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_tile_mfma_f32_4x4x4_bf16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._need("mfma.f32.4x4x4bf16.1k")
        # bitcast <4 x bfloat> -> <4 x i16> for the `_1k` intrinsic.
        a_cast = self._fresh("mfma_a_i16")
        b_cast = self._fresh("mfma_b_i16")
        self._current().emit(
            f"  {a_cast} = bitcast <4 x bfloat> {self._operand(a)} to <4 x i16>"
        )
        self._current().emit(
            f"  {b_cast} = bitcast <4 x bfloat> {self._operand(b)} to <4 x i16>"
        )
        self._current().emit(
            f"  {op.result.name} = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x4bf16.1k("
            f"<4 x i16> {a_cast}, "
            f"<4 x i16> {b_cast}, "
            f"<4 x float> {self._operand(c)}, "
            f"i32 0, i32 0, i32 0)"
        )

    def _op_vector_bitcast(self, op: Op) -> None:
        (v,) = op.operands
        target = op.result.type
        self._current().emit(
            f"  {op.result.name} = bitcast {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(target)}"
        )

    def _op_tile_readfirstlane(self, op: Op) -> None:
        (v,) = op.operands
        intrinsic_key, ty = {
            "i32": ("readfirstlane.i32", "i32"),
            "i64": ("readfirstlane.i64", "i64"),
        }[v.type.name]
        self._need(intrinsic_key)
        self._current().emit(
            f"  {op.result.name} = call {ty} @llvm.amdgcn.readfirstlane.{ty}({ty} {self._operand(v)})"
        )

    def _op_tile_pin_sgpr(self, op: Op) -> None:
        # No-op inline asm whose output (SGPR class) is tied to its
        # input (constraint "0" matches operand 0). This is the LLVM
        # IR translation of HIP's ``asm volatile("" : "+s"(x))`` —
        # the input and output are the SAME register, and the only
        # effect on the IR is the SGPR-class allocation hint. We do
        # NOT mark it ``sideeffect``: a sideeffect-tagged asm with an
        # SGPR-class constraint confuses AMDGPU's divergence analysis
        # because the result is mis-tagged as potentially divergent,
        # which corrupts downstream uniform-value selection (silently
        # producing NaN outputs from buffer_load_lds whose voffset
        # ends up in a VGPR with wrong per-lane values).
        (v,) = op.operands
        ty = {
            "i32": "i32",
            "i64": "i64",
        }[v.type.name]
        self._current().emit(
            f'  {op.result.name} = call {ty} asm "", "=s,0"({ty} {self._operand(v)})'
        )

    def _emit_wave_ballot(self, pred_v: "Op", result_name: str) -> None:
        """Helper: emit ``ballot_w64(pred != 0)`` returning ``i64``.

        AMDGPU intrinsic: ``i64 @llvm.amdgcn.ballot.i64(i1)`` takes the
        i1 predicate and returns the 64-bit lane mask. We compare the
        i32 pred to zero to derive the i1.
        """
        self._need("ballot.i64")
        cmp_name = self._fresh("ballot_pred")
        self._current().emit(f"  {cmp_name} = icmp ne i32 {self._operand(pred_v)}, 0")
        self._current().emit(
            f"  {result_name} = call i64 @llvm.amdgcn.ballot.i64(i1 {cmp_name})"
        )

    def _op_tile_wave_ballot(self, op: Op) -> None:
        (pred,) = op.operands
        self._emit_wave_ballot(pred, op.result.name)

    def _op_tile_wave_all(self, op: Op) -> None:
        # wave_all(p) = (ballot(p) == full-wave mask). ``ballot.i64`` sets
        # only the low ``wave_size`` bits, so the full mask is -1 on wave64
        # but 0xffffffff on wave32 (comparing against -1 there is never
        # true). Unlike HIP's ``__all(p)``, which counts only active lanes,
        # this requires full EXEC: under partial EXEC (a divergent region or
        # a sub-wave workgroup) it returns 0. Every rocKE kernel launches
        # with full EXEC.
        (pred,) = op.operands
        self._need("ballot.i64")
        b_name = self._fresh("ballot")
        self._emit_wave_ballot(pred, b_name)
        full = -1 if self._backend.arch.wave_size == 64 else (1 << 32) - 1
        eq_name = self._fresh("all_eq")
        self._current().emit(f"  {eq_name} = icmp eq i64 {b_name}, {full}")
        self._current().emit(f"  {op.result.name} = zext i1 {eq_name} to i32")

    def _op_tile_wave_any(self, op: Op) -> None:
        # wave_any(p) = (ballot(p) != 0).
        (pred,) = op.operands
        b_name = self._fresh("ballot")
        self._emit_wave_ballot(pred, b_name)
        ne_name = self._fresh("any_nz")
        self._current().emit(f"  {ne_name} = icmp ne i64 {b_name}, 0")
        self._current().emit(f"  {op.result.name} = zext i1 {ne_name} to i32")

    def _op_tile_ds_bpermute(self, op: Op) -> None:
        addr, data = op.operands
        self._need("ds.bpermute")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.ds.bpermute("
            f"i32 {self._operand(addr)}, i32 {self._operand(data)})"
        )

    def _op_tile_ds_bpermute_b64(self, op: Op) -> None:
        """Packed-i64 ``ds_bpermute`` — two 32-bit ds_bpermute calls
        on the high / low halves of an i64 payload, recombined.

        AMDGPU's hardware ``ds_bpermute_b32`` is the only LDS-shuffle
        primitive on gfx9; the i64 form is synthesised at the LLVM
        level. The benefit is that a SINGLE IR op declares the
        paired permute (``(val, idx)`` for argmax butterflies) which
        keeps the high-level kernel readable and lets a future
        gfx12 / wave32 backend swap in a true 64-bit primitive.
        """
        addr, data = op.operands
        self._need("ds.bpermute")
        lo32 = self._fresh("bp64.lo")
        hi32 = self._fresh("bp64.hi")
        sh = self._fresh("bp64.sh")
        plo = self._fresh("bp64.plo")
        phi = self._fresh("bp64.phi")
        wide_lo = self._fresh("bp64.wlo")
        wide_hi = self._fresh("bp64.whi")
        shifted = self._fresh("bp64.sh2")
        self._current().emit(f"  {lo32} = trunc i64 {self._operand(data)} to i32")
        self._current().emit(f"  {sh} = lshr i64 {self._operand(data)}, 32")
        self._current().emit(f"  {hi32} = trunc i64 {sh} to i32")
        self._current().emit(
            f"  {plo} = call i32 @llvm.amdgcn.ds.bpermute("
            f"i32 {self._operand(addr)}, i32 {lo32})"
        )
        self._current().emit(
            f"  {phi} = call i32 @llvm.amdgcn.ds.bpermute("
            f"i32 {self._operand(addr)}, i32 {hi32})"
        )
        self._current().emit(f"  {wide_lo} = zext i32 {plo} to i64")
        self._current().emit(f"  {wide_hi} = zext i32 {phi} to i64")
        self._current().emit(f"  {shifted} = shl i64 {wide_hi}, 32")
        self._current().emit(f"  {op.result.name} = or i64 {wide_lo}, {shifted}")

    def _op_tile_mov_dpp(self, op: Op) -> None:
        """``v_mov_b32_dpp`` row-shift — single-cycle intra-row-group
        shift. Used by topk / cumsum scan kernels in place of the
        slower ``ds_bpermute``-based shift.

        The DPP control word encoding follows the AMDGPU ISA Manual:
        ``0x100 | (shift & 0xF)`` for ``row_shr`` and
        ``0x110 | (shift & 0xF)`` for ``row_shl``. ``bound_ctrl=true``
        zero-fills lanes that would shift in from outside the
        16-lane row-group; otherwise the lane retains its old VGPR
        value (``bound_ctrl=false``, the LLVM default).
        """
        (data,) = op.operands
        self._need("update.dpp.i32")
        # The intrinsic signature is
        #   i32 update.dpp.i32(i32 old, i32 src, i32 dpp_ctrl,
        #                      i32 row_mask, i32 bank_mask, i1 bound_ctrl)
        # We pass `src` itself as `old` (so unfilled lanes retain
        # their input — matches the historical hand-written assembly).
        bound_ctrl = bool(op.attrs.get("bound_ctrl", False))
        if "row_shr" in op.attrs:
            shift = int(op.attrs["row_shr"])
            dpp_ctrl = 0x110 | (shift & 0xF)
        else:
            shift = int(op.attrs["row_shl"])
            dpp_ctrl = 0x100 | (shift & 0xF)
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.update.dpp.i32("
            f"i32 {self._operand(data)}, i32 {self._operand(data)}, "
            f"i32 {dpp_ctrl}, i32 15, i32 15, i1 "
            f"{'true' if bound_ctrl else 'false'})"
        )

    def _op_tile_dpp_xor(self, op: Op) -> None:
        """In-row XOR shuffle as one ``v_mov_b32_dpp`` (VALU, not LDS).

        :func:`~rocke.core.ir.dpp_xor_ctrl` picks the DPP control word for
        the target: ``0x160 | mask`` (``DPP_ROW_XMASK``) where ``row_xmask``
        exists, else the base-DPP encoding of the mask on gfx9 CDNA
        (``quad_perm`` / ``row_half_mirror`` / ``row_ror:8`` /
        ``row_mirror``), and a ``ValueError`` for a mask with none. Within
        each 16-lane DPP row, lane ``L`` reads from lane ``(L & 0xF) ^
        mask``. ``row_mask``/``bank_mask`` are 0xF (all rows/banks).
        ``bound_ctrl=true`` so every lane writes (the partner is always
        in-row for mask 1..15, so no out-of-row fill happens). Passing
        ``src`` as ``old`` makes single-use results fusable into
        ``v_max_f32_dpp`` / ``v_add_f32_dpp`` by the DPP-combine pass.
        """
        dpp_ctrl = dpp_xor_ctrl(op, self._backend.arch)
        (data,) = op.operands
        self._need("update.dpp.i32")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.update.dpp.i32("
            f"i32 {self._operand(data)}, i32 {self._operand(data)}, "
            f"i32 {dpp_ctrl}, i32 15, i32 15, i1 true)"
        )

    def _op_tile_quad_perm(self, op: Op) -> None:
        """Lower an eight-bit DPP quad-permute control word.

        ``ctrl`` packs four two-bit lane selectors
        (``p0 | p1 << 2 | p2 << 4 | p3 << 6``), so every value in
        ``0..255`` is legal and anything outside it is malformed IR.
        Reject rather than mask: truncation would turn an out-of-range
        control into a different, silently valid permutation.
        :func:`~rocke.core.ir.dpp_ctrl_attr` first rejects wrong arity,
        non-i32 data or result, and a missing or non-``int`` ``ctrl``, so
        nothing is coerced either.
        """
        ctrl = dpp_ctrl_attr(op)
        (data,) = op.operands
        if not 0 <= ctrl <= 255:
            raise ValueError(f"tile.quad_perm: ctrl must be in 0..255, got {ctrl}")
        self._need("update.dpp.i32")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.update.dpp.i32("
            f"i32 {self._operand(data)}, i32 {self._operand(data)}, "
            f"i32 {ctrl}, i32 15, i32 15, i1 true)"
        )

    def _op_tile_dpp_row_mirror(self, op: Op) -> None:
        """Lower a DPP ``row_mirror`` (0x140) / ``row_half_mirror`` (0x141).

        Only those two control words are legal. Reject anything else rather
        than emit it: any other DPP control is a different, silently valid
        lane mapping. As for ``tile.quad_perm``,
        :func:`~rocke.core.ir.dpp_ctrl_attr` first rejects wrong arity,
        non-i32 data or result, and a missing or non-``int`` ``ctrl``.
        """
        ctrl = dpp_ctrl_attr(op)
        (data,) = op.operands
        if ctrl not in (0x140, 0x141):
            raise ValueError(
                f"tile.dpp_row_mirror: ctrl must be 320 or 321, got {ctrl}"
            )
        self._need("update.dpp.i32")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.update.dpp.i32("
            f"i32 {self._operand(data)}, i32 {self._operand(data)}, "
            f"i32 {ctrl}, i32 15, i32 15, i1 true)"
        )

    def _op_tile_ds_swizzle_xor(self, op: Op) -> None:
        """``ds_swizzle_b32`` with XOR butterfly via SWAP-mode encoding.

        Encoding (verified empirically on gfx950):
            offset = (xor_mask << 10) | 0x1F

        This corresponds to LLVM's pretty-printed
        ``swizzle(SWAP, xor_mask)`` mode (bits 14-10 hold the XOR mask,
        low bits force "within 32-lane half" scope). Verified:
          - 0x041F → XOR with 1 (swap adjacent pairs: 0↔1, 2↔3, ...)
          - 0x081F → XOR with 2 (swap pairs of 2: 0↔2, 1↔3, 4↔6, ...)
          - 0x101F → XOR with 4 (0↔4, 1↔5, 4↔0, ...)
          - 0x201F → XOR with 8 (0↔8, 1↔9, ...)

        The naive AND_OR_XOR encoding ``0xFC00 | xor_mask`` is actually
        a different mode (LLVM disasm names it ``swizzle(FFT, N)``, a
        bit-reversal pattern, NOT XOR butterfly). We discovered this by
        running ds_swizzle with both encodings on lane-id data and
        diffing the output.
        """
        xor_mask = int(op.attrs["xor_mask"])
        offset = (xor_mask << 10) | 0x1F
        (data,) = op.operands
        self._need("amdgcn.ds.swizzle")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.ds.swizzle("
            f"i32 {self._operand(data)}, i32 {offset})"
        )

    def _op_tile_ds_swizzle(self, op: Op) -> None:
        """``ds_swizzle_b32`` with a caller-supplied raw offset immediate."""
        (data,) = op.operands
        offset = int(op.attrs["offset"])
        self._need("amdgcn.ds.swizzle")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.ds.swizzle("
            f"i32 {self._operand(data)}, i32 {offset})"
        )

    def _op_tile_mov_dpp8(self, op: Op) -> None:
        (data,) = op.operands
        sel = int(op.attrs["sel"]) & 0xFFFFFF
        ty_name = data.type.name
        if ty_name not in ("i32", "f32"):
            raise NotImplementedError(f"mov_dpp8: unsupported type {ty_name!r}")
        llvm_ty = _llvm_type(data.type)
        self._need(f"mov.dpp8.{ty_name}")
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} @llvm.amdgcn.mov.dpp8.{ty_name}("
            f"{llvm_ty} {self._operand(data)}, i32 {sel})"
        )

    def _op_tile_wave_reduce(self, op: Op) -> None:
        (v,) = op.operands
        reduce_op = str(op.attrs["reduce_op"])
        strategy = int(op.attrs.get("strategy", 0))
        ty_name = v.type.name
        llvm_ty = _llvm_type(v.type)
        intrin_key = f"wave.reduce.{reduce_op}.{ty_name}"
        self._need(intrin_key)
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} "
            f"@llvm.amdgcn.wave.reduce.{reduce_op}.{ty_name}("
            f"{llvm_ty} {self._operand(v)}, i32 {strategy})"
        )

    def _op_tile_readlane(self, op: Op) -> None:
        v, lane = op.operands
        ty_name = v.type.name
        if ty_name not in ("i32", "f32"):
            raise NotImplementedError(f"readlane: unsupported type {ty_name!r}")
        llvm_ty = _llvm_type(v.type)
        self._need(f"readlane.{ty_name}")
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} "
            f"@llvm.amdgcn.readlane.{ty_name}("
            f"{llvm_ty} {self._operand(v)}, i32 {self._operand(lane)})"
        )

    def _op_tile_writelane(self, op: Op) -> None:
        uniform_val, lane, passthrough = op.operands
        ty_name = uniform_val.type.name
        if ty_name not in ("i32", "f32"):
            raise NotImplementedError(f"writelane: unsupported type {ty_name!r}")
        llvm_ty = _llvm_type(uniform_val.type)
        self._need(f"writelane.{ty_name}")
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} "
            f"@llvm.amdgcn.writelane.{ty_name}("
            f"{llvm_ty} {self._operand(uniform_val)}, "
            f"i32 {self._operand(lane)}, "
            f"{llvm_ty} {self._operand(passthrough)})"
        )

    def _op_tile_permlane16(self, op: Op) -> None:
        old, src0, src1, src2 = op.operands
        fi = "true" if op.attrs.get("fi", False) else "false"
        bound_ctrl = "true" if op.attrs.get("bound_ctrl", False) else "false"
        self._need("amdgcn.permlane16")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.permlane16.i32("
            f"i32 {self._operand(old)}, i32 {self._operand(src0)}, "
            f"i32 {self._operand(src1)}, i32 {self._operand(src2)}, "
            f"i1 {fi}, i1 {bound_ctrl})"
        )

    def _op_tile_permlane64(self, op: Op) -> None:
        (src,) = op.operands
        self._need("amdgcn.permlane64")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.permlane64.i32("
            f"i32 {self._operand(src)})"
        )

    def _op_tile_alignbyte(self, op: Op) -> None:
        a, b, shift = op.operands
        self._need("amdgcn.alignbyte")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.alignbyte("
            f"i32 {self._operand(a)}, i32 {self._operand(b)}, "
            f"i32 {self._operand(shift)})"
        )

    def _op_tile_s_wqm(self, op: Op) -> None:
        (mask,) = op.operands
        ty_name = mask.type.name
        if ty_name not in ("i32", "i64"):
            raise NotImplementedError(f"s_wqm: unsupported type {ty_name!r}")
        llvm_ty = _llvm_type(mask.type)
        self._need(f"amdgcn.s.wqm.{ty_name}")
        # Two suffixes: result and operand are independently overloaded, even
        # though the ISA only defines the matched-width pair.
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} "
            f"@llvm.amdgcn.s.wqm.{ty_name}.{ty_name}"
            f"({llvm_ty} {self._operand(mask)})"
        )

    def _op_tile_av_load_b128(self, op: Op) -> None:
        (ptr,) = op.operands
        space, ptr_ty = self._anyptr_space("av_load_b128", ptr, _AV_B128_PTR_TYPES)
        self._need(f"av.load.b128.p{space}")
        self._needs_av_scope_md = True
        self._current().emit(
            f"  {op.result.name} = call <4 x i32> "
            f"@llvm.amdgcn.av.load.b128.p{space}("
            f"{ptr_ty} {self._operand(ptr)}, metadata !3)"
        )

    def _op_tile_av_store_b128(self, op: Op) -> None:
        ptr, data = op.operands
        space, ptr_ty = self._anyptr_space("av_store_b128", ptr, _AV_B128_PTR_TYPES)
        self._need(f"av.store.b128.p{space}")
        self._needs_av_scope_md = True
        self._current().emit(
            f"  call void @llvm.amdgcn.av.store.b128.p{space}("
            f"{ptr_ty} {self._operand(ptr)}, <4 x i32> {self._operand(data)}, "
            f"metadata !3)"
        )

    def _op_tile_s_alloc_vgpr(self, op: Op) -> None:
        n = int(op.attrs["count"])
        self._need("s.alloc.vgpr")
        ok = self._fresh("alloc_ok")
        self._current().emit(f"  {ok} = call i1 @llvm.amdgcn.s.alloc.vgpr(i32 {n})")
        self._current().emit(f"  {op.result.name} = zext i1 {ok} to i32")

    def _op_tile_asyncmark(self, op: Op) -> None:
        self._need("asyncmark")
        self._current().emit("  call void @llvm.amdgcn.asyncmark()")

    def _op_tile_wait_asyncmark(self, op: Op) -> None:
        n = self._check_u16("wait_asyncmark", "n", op.attrs.get("n", 0))
        self._need("wait.asyncmark")
        self._current().emit(f"  call void @llvm.amdgcn.wait.asyncmark(i16 {n})")

    def _op_tile_s_wait_event(self, op: Op) -> None:
        imm = self._check_u16("s_wait_event", "imm", op.attrs.get("imm", 0))
        self._need("s.wait.event")
        self._current().emit(f"  call void @llvm.amdgcn.s.wait.event(i16 {imm})")

    def _op_tile_s_prefetch_inst(self, op: Op) -> None:
        ptr, length = op.operands
        space, ptr_ty = self._anyptr_space(
            "s_prefetch_inst", ptr, _S_PREFETCH_INST_PTR_TYPES
        )
        self._need(f"s.prefetch.inst.p{space}")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.prefetch.inst.p{space}("
            f"{ptr_ty} {self._operand(ptr)}, i32 {self._operand(length)})"
        )

    # ----- gfx1250 data prefetch -----

    def _check_cachepolicy(self, op: str, value: object) -> int:
        v = int(value)  # type: ignore[call-overload]
        if not 0 <= v <= 31:
            raise ValueError(f"{op} cachepolicy must be in 0..31, got {v}")
        return v

    def _op_tile_s_setreg(self, op: Op) -> None:
        self._require_llvm23_target_fact("s_setreg", _OpTargetFact.GFX12_CDNA_FAMILY)
        (value,) = op.operands
        simm16 = self._check_u16("s_setreg", "simm16", op.attrs.get("simm16", 0))
        self._need("s.setreg")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.setreg(i32 {simm16}, i32 {self._operand(value)})"
        )

    def _op_tile_s_prefetch_data(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "s_prefetch_data", _OpTargetFact.SCALAR_DATA_PREFETCH
        )
        ptr, length = op.operands
        space, ptr_ty = self._anyptr_space(
            "s_prefetch_data", ptr, _S_PREFETCH_DATA_PTR_TYPES
        )
        self._need(f"s.prefetch.data.p{space}")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.prefetch.data.p{space}("
            f"{ptr_ty} {self._operand(ptr)}, i32 {self._operand(length)})"
        )

    def _op_tile_s_buffer_prefetch_data(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "s_buffer_prefetch_data", _OpTargetFact.SCALAR_DATA_PREFETCH
        )
        rsrc, length = op.operands
        offset = int(op.attrs.get("offset", 0))
        if not -(2**31) <= offset <= 2**31 - 1:
            raise ValueError(
                f"s_buffer_prefetch_data offset must fit signed i32, got {offset}"
            )
        self._need("s.buffer.prefetch.data")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.buffer.prefetch.data("
            f"ptr addrspace(8) {self._operand(rsrc)}, i32 {offset}, "
            f"i32 {self._operand(length)})"
        )

    def _op_tile_global_prefetch(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "global_prefetch", _OpTargetFact.GLOBAL_PREFETCH
        )
        (ptr,) = op.operands
        self._require_global_header_ptr("global_prefetch", ptr)
        cp = self._check_cachepolicy("global_prefetch", op.attrs.get("cachepolicy", 0))
        self._need("global.prefetch")
        self._current().emit(
            f"  call void @llvm.amdgcn.global.prefetch("
            f"ptr addrspace(1) {self._operand(ptr)}, i32 {cp})"
        )

    def _op_tile_flat_prefetch(self, op: Op) -> None:
        self._require_llvm23_target_fact("flat_prefetch", _OpTargetFact.GLOBAL_PREFETCH)
        (ptr,) = op.operands
        self._require_header_ptr("flat_prefetch", ptr, "ptr", "flat", "ptr")
        cp = self._check_cachepolicy("flat_prefetch", op.attrs.get("cachepolicy", 0))
        self._need("flat.prefetch")
        self._current().emit(
            f"  call void @llvm.amdgcn.flat.prefetch(ptr {self._operand(ptr)}, i32 {cp})"
        )

    def _op_tile_permlane32_swap(self, op: Op) -> None:
        """``v_permlane32_swap_b32`` — wave64 half-swap in 1 VALU op."""
        lo, hi = op.operands
        self._need("amdgcn.permlane32.swap")
        tmp = self._fresh("psw.tmp")
        self._current().emit(
            f"  {tmp} = call {{ i32, i32 }} @llvm.amdgcn.permlane32.swap("
            f"i32 {self._operand(lo)}, i32 {self._operand(hi)}, i1 false, i1 false)"
        )
        r0, r1 = op.results
        self._current().emit(f"  {r0.name} = extractvalue {{ i32, i32 }} {tmp}, 0")
        self._current().emit(f"  {r1.name} = extractvalue {{ i32, i32 }} {tmp}, 1")

    def _op_tile_permlane16_swap(self, op: Op) -> None:
        """``v_permlane16_swap_b32`` (Python engine only)."""
        lo, hi = op.operands
        self._need("amdgcn.permlane16.swap")
        tmp = self._fresh("p16s.tmp")
        self._current().emit(
            f"  {tmp} = call {{ i32, i32 }} @llvm.amdgcn.permlane16.swap("
            f"i32 {self._operand(lo)}, i32 {self._operand(hi)}, i1 false, i1 false)"
        )
        r0, r1 = op.results
        self._current().emit(f"  {r0.name} = extractvalue {{ i32, i32 }} {tmp}, 0")
        self._current().emit(f"  {r1.name} = extractvalue {{ i32, i32 }} {tmp}, 1")

    def _op_arith_cvt_scalef32_pk_bf16_fp4(self, op: Op) -> None:
        """``v_cvt_scalef32_pk_bf16_fp4`` (Python engine only)."""
        src, scale = op.operands
        self._need("amdgcn.cvt.scalef32.pk.bf16.fp4")
        self._current().emit(
            f"  {op.result.name} = call <2 x bfloat> "
            f"@llvm.amdgcn.cvt.scalef32.pk.bf16.fp4(i32 {self._operand(src)}, "
            f"float {self._operand(scale)}, i32 {int(op.attrs['byte'])})"
        )
    def _op_tile_perm_b32(self, op: Op) -> None:
        """``v_perm_b32`` — in-lane byte select across two VGPRs (pure VALU)."""
        src0, src1, sel = op.operands
        self._need("amdgcn.perm")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.perm("
            f"i32 {self._operand(src0)}, i32 {self._operand(src1)}, "
            f"i32 {self._operand(sel)})"
        )

    def _op_tile_permlanex16(self, op: Op) -> None:
        """``v_permlanex16_b32`` swap with the ``lane ^ 16`` partner.

        Selectors ``0x76543210``/``0xfedcba98`` request source lane ``L ^ 16``
        for every destination lane; ``bound_ctrl=true`` writes every lane so
        the ``old`` operand is a don't-care (we reuse ``src``). Full warps are
        active so ``fi=false`` suffices for both halves to see each other.
        """
        (v,) = op.operands
        self._need("amdgcn.permlanex16")
        src = self._operand(v)
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.permlanex16.i32("
            f"i32 {src}, i32 {src}, i32 1985229328, i32 -19088744, "
            f"i1 false, i1 true)"
        )

    def _op_tile_byte_perm(self, op: Op) -> None:
        """``v_perm_b32`` byte shuffle via ``llvm.amdgcn.perm``."""
        a, b = op.operands
        sel = int(op.attrs["sel"]) & 0xFFFFFFFF
        self._need("amdgcn.perm")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.perm("
            f"i32 {self._operand(a)}, i32 {self._operand(b)}, i32 {sel})"
        )

    def _op_tile_ds_read_tr16_b64(self, op: Op) -> None:
        """`ds_read_b64_tr_b16` -- gfx950 transpose-read of a 16x16 fp16 tile.

        Returns `<4 x half>` per lane (MFMA B-operand layout for 16x16x16).
        Argument is the LDS address of the tile's [0,0] element.
        """
        smem = op.operands[0]
        indices = list(op.operands[1:])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("tr.base")
        idx_strs = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(idx_strs)}"
        )
        self._need("ds.read.tr16.b64")
        raw = self._fresh("tr.raw")
        self._current().emit(
            f"  {raw} = call <4 x i16> @llvm.amdgcn.ds.read.tr16.b64("
            f"ptr addrspace(3) {base}){self._lds_aa_suffix(gname)}"
        )
        elem_ty = _llvm_type(op.result.type.elem)  # type: ignore[attr-defined]
        self._current().emit(
            f"  {op.result.name} = bitcast <4 x i16> {raw} to <4 x {elem_ty}>"
        )

    def _op_tile_ds_read_tr16_b128(self, op: Op) -> None:
        """``ds_load_tr16_b128`` -- gfx1250 wide transpose-read.

        The backend selects an element-typed intrinsic that returns
        ``<8 x half>`` or ``<8 x bfloat>``. Other targets raise.
        """
        smem = op.operands[0]
        indices = list(op.operands[1:])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("trw.base")
        idx_strs = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(idx_strs)}"
        )
        elem_name = op.attrs.get("elem_type", "f16")
        need_key, intrinsic, ret_ty = self._backend.ds_tr16_b128_spec(elem_name)
        self._need(need_key)
        self._current().emit(
            f"  {op.result.name} = call {ret_ty} @{intrinsic}(ptr addrspace(3) {base})"
        )

    def _op_tile_inline_asm(self, op: Op) -> None:
        """General AMDGPU inline-asm lowering (ADDITIVE).

        Renders ``<ret> = call <ty> asm sideeffect[ convergent]
        "<template>", "<constraints>"(<typed operands>)`` (void form when
        the op has no result). Mirrors the ``ds_read_b64_tr_b8`` precedent
        but parameterised by the op's ``template`` / ``constraints`` /
        flag attributes so any machine instruction with explicit operand
        register-class constraints (e.g. AGPR-source MFMA) can be emitted
        deterministically.

        The ``$N`` placeholders in the template refer to: ``$0`` = the
        output (if any), then the inputs in ``op.operands`` order.
        """
        required_arch = op.attrs.get("required_arch")
        required_flavor = op.attrs.get("required_llvm_flavor")
        minimum_flavor = op.attrs.get("minimum_llvm_flavor")
        if minimum_flavor is not None and not isinstance(minimum_flavor, str):
            raise TypeError(
                "tile.inline_asm failed - minimum_llvm_flavor has a non-string "
                "value, expected a string"
            )
        if required_arch is not None and self._backend.arch.gfx != required_arch:
            raise ValueError(
                f"tile.inline_asm requires {required_arch}, got {self._backend.arch.gfx}"
            )
        if required_flavor is not None and self._flavor != required_flavor:
            raise ValueError(
                f"tile.inline_asm requires LLVM flavor {required_flavor}, "
                f"got {self._flavor}"
            )
        if minimum_flavor is not None and not _flavor_at_least(
            self._flavor, minimum_flavor
        ):
            raise ValueError(
                f"tile.inline_asm requires LLVM flavor {minimum_flavor}, "
                f"got {self._flavor}"
            )
        template = _escape_llvm_asm_string(op.attrs["template"])
        constraints = op.attrs["constraints"]
        sideeffect = op.attrs.get("sideeffect", True)
        if not isinstance(sideeffect, bool):
            raise ValueError("LLVM inline asm sideeffect must be a boolean")
        flags = []
        if sideeffect:
            flags.append("sideeffect")
        # NOTE: ``convergent`` is NOT a valid textual keyword on an LLVM
        # inline-asm call expression (comgr rejects ``asm sideeffect
        # convergent``); convergence for inline asm is carried by an
        # operand bundle / the enclosing function's convergence, not the
        # asm flag list. ``sideeffect`` already blocks DCE/duplication and
        # ordering, which is what the MFMA needs. So the ``convergent``
        # attr is accepted at the IR level (forward-compat) but is NOT
        # rendered as a flag here.
        flag_str = (" " + " ".join(flags)) if flags else ""
        arglist = ", ".join(
            f"ptr addrspace(8) {self._operand(v)}"
            if self._operand(v) in self._rsrc_names
            else self._operand_with_type(v)
            for v in op.operands
        )
        asm_expr = f'asm{flag_str} "{template}", "{constraints}"({arglist})'
        if len(op.results) > 1:
            # Multi-output asm: LLVM returns a literal struct; unpack each
            # field with extractvalue (precedent: permlane32_swap's
            # ``{ i32, i32 }`` asm). Used by the clustered MFMA helper so a
            # whole MFMA burst is one asm node.
            field_tys = [_llvm_type(r.type) for r in op.results]
            struct_ty = "{ " + ", ".join(field_tys) + " }"
            tmp = self._fresh("asmcl")
            self._current().emit(f"  {tmp} = call {struct_ty} {asm_expr}")
            for i, r in enumerate(op.results):
                self._current().emit(
                    f"  {r.name} = extractvalue {struct_ty} {tmp}, {i}"
                )
        elif op.results:
            ret_ty = _llvm_type(op.result.type)
            self._current().emit(f"  {op.result.name} = call {ret_ty} {asm_expr}")
        else:
            self._current().emit(f"  call void {asm_expr}")

    def _op_tile_ds_read_tr_b8(self, op: Op) -> None:
        """`ds_read_b64_tr_b8` -- gfx950 transpose-read of an 8-bit tile.

        ROCm 7.0 exposes only the b16 transpose-read as an LLVM intrinsic.
        The gfx950 ISA supports the b8 sibling, so lower it through inline
        asm:

            ds_read_b64_tr_b8 v[dst:dst+1], vaddr

        The address operand is the byte offset of the LDS pointer. The
        instruction returns 64 bits as two VGPRs, modeled as ``<2 x i32>``
        then bitcast to ``<8 x i8>`` (fp8/bf8/i8 logical element type).
        """
        smem = op.operands[0]
        indices = list(op.operands[1:])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("tr8.base")
        idx_strs = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(idx_strs)}"
        )
        addr = self._fresh("tr8.addr")
        raw = self._fresh("tr8.raw")
        self._current().emit(f"  {addr} = ptrtoint ptr addrspace(3) {base} to i32")
        self._current().emit(
            f"  {raw} = call <2 x i32> asm sideeffect "
            f'"ds_read_b64_tr_b8 $0, $1", "=v,v"(i32 {addr})'
        )
        self._current().emit(
            f"  {op.result.name} = bitcast <2 x i32> {raw} to <8 x i8>"
        )

    def _op_tile_lane_id(self, op: Op) -> None:
        """Build lane id from mbcnt: lane = mbcnt.hi(-1, mbcnt.lo(-1, 0))."""
        self._need("mbcnt.lo")
        self._need("mbcnt.hi")
        lo = self._fresh("mbcnt.lo")
        self._current().emit(f"  {lo} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)")
        self._current().emit(
            f"  {op.result.name} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {lo})"
        )

    def _op_arith_bitcast(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = bitcast {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_arith_xor(self, op: Op) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = xor {_llvm_type(op.result.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_shl(self, op: Op) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = shl {_llvm_type(op.result.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_lshr(self, op: Op) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = lshr {_llvm_type(op.result.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_arith_umul_hi_i32(self, op: Op) -> None:
        """High 32 bits of unsigned i32 * i32 via zext / mul / lshr / trunc.

        The AMDGPU backend folds the whole sequence into a single
        ``v_mul_hi_u32`` instruction.
        """
        a, b = op.operands
        a64 = self._fresh("za64")
        b64 = self._fresh("zb64")
        prod = self._fresh("prod64")
        hi64 = self._fresh("hi64")
        self._current().emit(f"  {a64} = zext i32 {self._operand(a)} to i64")
        self._current().emit(f"  {b64} = zext i32 {self._operand(b)} to i64")
        self._current().emit(f"  {prod} = mul i64 {a64}, {b64}")
        self._current().emit(f"  {hi64} = lshr i64 {prod}, 32")
        self._current().emit(f"  {op.result.name} = trunc i64 {hi64} to i32")

    def _op_tile_smem_addr_of(self, op: Op) -> None:
        (smem,) = op.operands
        gname = self._smem_storage_name[smem.name]
        stype = smem.type
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        self._lds_prov[op.result.name] = gname
        # The global is ptr addrspace(3); cast to i64 for arithmetic.
        self._current().emit(
            f"  {op.result.name} = ptrtoint ptr addrspace(3) {base_ptr} to i64"
        )

    def _op_tile_global_addr_of(self, op: Op) -> None:
        # Not `inbounds`: the address feeds a TDM descriptor, and a clipped fill
        # can legitimately point past the allocation -- early refill's second
        # prologue fill does when K < tile_k, with a zero extent. An inbounds
        # GEP past the object is poison, which the mover's clipping cannot undo;
        # a plain GEP is defined for any index.
        ptr, index = op.operands
        elem_ty = _llvm_type(ptr.type.pointee)  # type: ignore[attr-defined]
        gep = self._fresh("gaddr_gep")
        self._current().emit(
            f"  {gep} = getelementptr {elem_ty}, ptr addrspace(1) "
            f"{self._operand(ptr)}, {_llvm_type(index.type)} {self._operand(index)}"
        )
        self._current().emit(
            f"  {op.result.name} = ptrtoint ptr addrspace(1) {gep} to i64"
        )

    def _op_tile_smem_ptr_add(self, op: Op) -> None:
        base, off = op.operands
        if base.name in self._lds_prov:
            self._lds_prov[op.result.name] = self._lds_prov[base.name]
        self._current().emit(
            f"  {op.result.name} = add i64 {self._operand(base)}, {self._operand(off)}"
        )

    def _op_tile_global_ptr_add(self, op: Op) -> None:
        # ptr + byte_off as a new global pointer (getelementptr i8). The
        # offset must be i64 so block bases beyond 2 GiB do not overflow.
        ptr, off = op.operands
        self._require_global_header_ptr("global_ptr_add", ptr)
        off_ty = _llvm_type(off.type)
        if off_ty == "i32":
            off64 = self._fresh("goff64")
            self._current().emit(f"  {off64} = zext i32 {self._operand(off)} to i64")
        elif off_ty == "i64":
            off64 = self._operand(off)
        else:
            raise ValueError(
                f"tile.global_ptr_add offset must be i32 or i64, got {off_ty}"
            )
        self._current().emit(
            f"  {op.result.name} = getelementptr inbounds i8, ptr addrspace(1) "
            f"{self._operand(ptr)}, i64 {off64}"
        )

    def _op_tile_global_ptr_offset(self, op: Op) -> None:
        # ptr + byte_off without ``inbounds``: the result may point outside
        # the allocation, so the compiler must not assume it does not.
        error = _global_ptr_offset_op_error(op)
        if error:
            raise ValueError(error)
        ptr, off = op.operands
        self._require_global_header_ptr("global_ptr_offset", ptr)
        self._current().emit(
            f"  {op.result.name} = getelementptr i8, ptr addrspace(1) "
            f"{self._operand(ptr)}, i64 {self._operand(off)}"
        )

    def _op_tile_global_ptr_to_i64(self, op: Op) -> None:
        error = _global_ptr_to_i64_op_error(op)
        if error:
            raise ValueError(error)
        (ptr,) = op.operands
        self._require_global_header_ptr("global_ptr_to_i64", ptr)
        self._current().emit(
            f"  {op.result.name} = ptrtoint ptr addrspace(1) {self._operand(ptr)} to i64"
        )

    def _op_tile_async_buffer_load_lds_addr(self, op: Op) -> None:
        rsrc, lds_addr, voff, soff = op.operands
        dwords = int(op.attrs["dwords"])
        size_bytes = dwords * 4
        aux = int(op.attrs.get("aux", 0))
        self._need("raw.ptr.buffer.load.lds")
        # Convert the i64 LDS address back to ptr addrspace(3).
        ptr_name = self._fresh("lds_ptr")
        self._current().emit(
            f"  {ptr_name} = inttoptr i64 {self._operand(lds_addr)} to ptr addrspace(3)"
        )
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.load.lds("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"ptr addrspace(3) {ptr_name}, "
            f"i32 {size_bytes}, "
            f"i32 {self._operand(voff)}, "
            f"i32 {self._operand(soff)}, "
            f"i32 0, i32 {aux})"
            f"{self._lds_aa_suffix(self._lds_prov.get(lds_addr.name))}"
        )

    def _op_tile_s_wait_asynccnt(self, op: Op) -> None:
        # gfx1250 dedicated async-DMA counter. No-op on backends without it
        # (they have no async global<->LDS instructions to track).
        if not getattr(self._backend, "has_async_lds_counter", False):
            return
        n = self._check_u16("s_wait_asynccnt", "n", op.attrs.get("n", 0))
        self._need("s.wait.asynccnt")
        self._current().emit(f"  call void @llvm.amdgcn.s.wait.asynccnt(i16 {n})")

    def _op_tile_s_wait_tensorcnt(self, op: Op) -> None:
        self._require_llvm23_target_fact("s_wait_tensorcnt", _OpTargetFact.TDM)
        n = self._check_u16("s_wait_tensorcnt", "n", op.attrs.get("n", 0))
        self._need("s.wait.tensorcnt")
        self._current().emit(f"  call void @llvm.amdgcn.s.wait.tensorcnt(i16 {n})")

    def _op_tile_s_barrier_signal(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "s_barrier_signal", _OpTargetFact.GFX12_CDNA_FAMILY
        )
        barrier_type = int(op.attrs.get("barrier_type", 0))
        if not 0 <= barrier_type <= 0xFFFFFFFF:
            raise ValueError(
                "s_barrier_signal barrier_type must fit an unsigned i32, "
                f"got {barrier_type}"
            )
        self._need("s.barrier.signal")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.barrier.signal(i32 {barrier_type})"
        )

    def _op_tile_s_barrier_wait(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "s_barrier_wait", _OpTargetFact.GFX12_CDNA_FAMILY
        )
        barrier_type = self._check_u16(
            "s_barrier_wait", "barrier_type", op.attrs.get("barrier_type", 0)
        )
        self._need("s.barrier.wait")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.barrier.wait(i16 {barrier_type})"
        )

    def _op_tile_s_barrier_init(self, op: Op) -> None:
        self._lower_named_barrier_count(op, "s.barrier.init")

    def _op_tile_s_barrier_signal_var(self, op: Op) -> None:
        self._lower_named_barrier_count(op, "s.barrier.signal.var")

    def _lower_named_barrier_count(self, op: Op, intrinsic: str) -> None:
        short_name = intrinsic.replace(".", "_")
        self._require_llvm23_target_fact(short_name, _OpTargetFact.GFX12_CDNA_FAMILY)
        if len(op.operands) != 2:
            raise ValueError(f"{short_name} expects barrier and member_count")
        barrier, member_count = op.operands
        if member_count.type != I32:
            raise TypeError(f"{short_name} member_count must be i32")
        local = self._lds_ptr_operand(short_name, barrier)
        addrspace, local = self._named_barrier_pointer(local)
        self._need(intrinsic)
        self._current().emit(
            f"  call void @llvm.amdgcn.{intrinsic}("
            f"ptr addrspace({addrspace}) {local}, i32 {self._operand(member_count)})"
        )

    def _named_barrier_pointer(self, local: str) -> tuple[int, str]:
        if not _emission_profile(self._flavor).has(
            _LlvmEmissionCapability.NAMED_BARRIER_AS15
        ):
            return 3, local
        cast = self._fresh("barrier.as15")
        self._current().emit(
            f"  {cast} = addrspacecast ptr addrspace(3) {local} " "to ptr addrspace(15)"
        )
        return 15, cast

    def _op_tile_s_barrier_join(self, op: Op) -> None:
        self._lower_named_barrier_one(op, "s.barrier.join")

    def _op_tile_s_wakeup_barrier(self, op: Op) -> None:
        self._lower_named_barrier_one(op, "s.wakeup.barrier")

    def _lower_named_barrier_one(self, op: Op, intrinsic: str) -> None:
        short_name = intrinsic.replace(".", "_")
        self._require_llvm23_target_fact(short_name, _OpTargetFact.GFX12_CDNA_FAMILY)
        if len(op.operands) != 1:
            raise ValueError(f"{short_name} expects one barrier pointer")
        local = self._lds_ptr_operand(short_name, op.operands[0])
        addrspace, local = self._named_barrier_pointer(local)
        self._need(intrinsic)
        self._current().emit(
            f"  call void @llvm.amdgcn.{intrinsic}("
            f"ptr addrspace({addrspace}) {local})"
        )

    def _op_tile_s_barrier_leave(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "s_barrier_leave", _OpTargetFact.GFX12_CDNA_FAMILY
        )
        barrier_type = self._check_u16(
            "s_barrier_leave", "barrier_type", op.attrs.get("barrier_type", 0)
        )
        self._need("s.barrier.leave")
        self._current().emit(
            f"  call void @llvm.amdgcn.s.barrier.leave(i16 {barrier_type})"
        )

    def _op_tile_global_load_async_to_lds(self, op: Op) -> None:
        src_ptr = op.operands[0]
        src_index = op.operands[1]
        lds_smem = op.operands[2]
        lds_indices = op.operands[3:]
        self._require_global_header_ptr(
            "global_load_async_to_lds", src_ptr, operand="src_ptr"
        )
        width = int(op.attrs["width_bytes"])
        cpol = int(op.attrs.get("cpol", 0))
        ioff = int(op.attrs.get("offset_bytes", 0))
        suffix = {1: "b8", 4: "b32", 8: "b64", 16: "b128"}[width]
        # Per-lane global source address (element GEP; i32/i64 index width).
        src_elem_ty = _llvm_type(src_ptr.type.pointee)  # type: ignore[attr-defined]
        idx_ty = _llvm_type(src_index.type)
        gep_s = self._fresh("async_src")
        self._current().emit(
            f"  {gep_s} = getelementptr inbounds {src_elem_ty}, ptr addrspace(1) "
            f"{self._operand(src_ptr)}, {idx_ty} {self._operand(src_index)}"
        )
        # Per-lane LDS destination address (typed aggregate GEP).
        gname, stype = self._smem_global_name(lds_smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        gidx = ["i32 0"] + [f"i32 {self._operand(i)}" for i in lds_indices]
        gep_l = self._fresh("async_dst")
        self._current().emit(
            f"  {gep_l} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(gidx)}"
        )
        self._need(f"global.load.async.to.lds.{suffix}")
        self._current().emit(
            f"  call void @llvm.amdgcn.global.load.async.to.lds.{suffix}("
            f"ptr addrspace(1) {gep_s}, ptr addrspace(3) {gep_l}, "
            f"i32 {ioff}, i32 {cpol})"
        )

    def _op_tile_global_store_async_from_lds(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "global_store_async_from_lds", _OpTargetFact.GFX12_CDNA_FAMILY
        )
        if len(op.operands) != 2:
            raise ValueError("global_store_async_from_lds expects two operands")
        dst_ptr, lds_ptr = op.operands
        self._require_global_header_ptr(
            "global_store_async_from_lds", dst_ptr, operand="dst_ptr"
        )
        width = int(op.attrs["width_bytes"])
        if width not in (1, 4, 8, 16):
            raise ValueError(
                f"global_store_async_from_lds width_bytes must be 1, 4, 8, or 16, got {width}"
            )
        offset = int(op.attrs.get("offset_bytes", 0))
        if not -(1 << 31) <= offset < (1 << 31):
            raise ValueError(
                f"global_store_async_from_lds offset_bytes must fit signed i32, got {offset}"
            )
        cachepolicy = int(op.attrs.get("cachepolicy", 0))
        if not 0 <= cachepolicy <= 0x1F:
            raise ValueError(
                f"global_store_async_from_lds cachepolicy must be in 0..31, got {cachepolicy}"
            )
        suffix = {1: "b8", 4: "b32", 8: "b64", 16: "b128"}[width]
        local = self._lds_ptr_operand("global_store_async_from_lds", lds_ptr)
        key = f"global.store.async.from.lds.{suffix}"
        self._need(key)
        self._current().emit(
            f"  call void @llvm.amdgcn.global.store.async.from.lds.{suffix}("
            f"ptr addrspace(1) {self._operand(dst_ptr)}, "
            f"ptr addrspace(3) {local}, i32 {offset}, i32 {cachepolicy})"
        )

    def _op_tile_global_load_tr16_b128(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "global_load_tr16_b128", _OpTargetFact.GFX12_CDNA_FAMILY
        )
        if len(op.operands) != 1:
            raise ValueError("global_load_tr16_b128 expects one operand")
        src_ptr = op.operands[0]
        self._require_global_header_ptr(
            "global_load_tr16_b128", src_ptr, operand="src_ptr"
        )
        dtype = str(op.attrs.get("dtype", ""))
        suffixes = {"f16": "v8f16", "bf16": "v8bf16", "i16": "v8i16"}
        if dtype not in suffixes:
            raise TypeError(
                f"global_load_tr16_b128 dtype must be f16/bf16/i16, got {dtype}"
            )
        expected = VectorType({"f16": F16, "bf16": BF16, "i16": I16}[dtype], 8)
        if op.result.type != expected:
            raise TypeError(
                f"global_load_tr16_b128 result must be {expected}, got {op.result.type}"
            )
        suffix = suffixes[dtype]
        llvm_ty = _llvm_type(op.result.type)
        key = f"global.load.tr.b128.{suffix}"
        self._need(key)
        self._current().emit(
            f"  {op.result.name} = call {llvm_ty} "
            f"@llvm.amdgcn.global.load.tr.b128.{suffix}("
            f"ptr addrspace(1) {self._operand(src_ptr)})"
        )

    def _cluster_load_policy(self, op: Op, short_name: str) -> int:
        cachepolicy = int(op.attrs.get("cachepolicy", 0))
        if not 0 <= cachepolicy <= 0x1F:
            raise ValueError(
                f"{short_name} cachepolicy must be in 0..31, got {cachepolicy}"
            )
        return cachepolicy

    def _op_tile_cluster_load(self, op: Op) -> None:
        self._require_llvm23_target_fact("cluster_load", _OpTargetFact.MULTICAST_LOAD)
        if len(op.operands) != 2 or len(op.results) != 1:
            raise ValueError("cluster_load expects two operands and one result")
        ptr, mask = op.operands
        self._require_global_header_ptr("cluster_load", ptr)
        if mask.type != I32:
            raise TypeError("cluster_load mask must be i32")
        width = int(op.attrs.get("width_bytes", 0))
        shapes = {
            4: ("b32", "i32", I32),
            8: ("b64", "v2i32", VectorType(I32, 2)),
            16: ("b128", "v4i32", VectorType(I32, 4)),
        }
        if width not in shapes:
            raise ValueError(
                f"cluster_load width_bytes must be 4, 8, or 16, got {width}"
            )
        bits, suffix, expected = shapes[width]
        if op.result.type != expected:
            raise TypeError(
                f"cluster_load result must be {expected.name}, "
                f"got {getattr(op.result.type, 'name', op.result.type)}"
            )
        cachepolicy = self._cluster_load_policy(op, "cluster_load")
        key = f"cluster.load.{bits}.{suffix}"
        self._need(key)
        self._current().emit(
            f"  {op.result.name} = call {_llvm_type(expected)} "
            f"@llvm.amdgcn.cluster.load.{bits}.{suffix}("
            f"ptr addrspace(1) {self._operand(ptr)}, i32 {cachepolicy}, "
            f"i32 {self._operand(mask)})"
        )

    def _op_tile_cluster_load_async_to_lds(self, op: Op) -> None:
        self._require_llvm23_target_fact(
            "cluster_load_async_to_lds", _OpTargetFact.MULTICAST_LOAD
        )
        if len(op.operands) != 3:
            raise ValueError("cluster_load_async_to_lds expects three operands")
        src_ptr, lds_ptr, mask = op.operands
        self._require_global_header_ptr(
            "cluster_load_async_to_lds", src_ptr, operand="src_ptr"
        )
        if mask.type != I32:
            raise TypeError("cluster_load_async_to_lds mask must be i32")
        width = int(op.attrs.get("width_bytes", 0))
        if width not in (1, 4, 8, 16):
            raise ValueError(
                f"cluster_load_async_to_lds width_bytes must be 1, 4, 8, or 16, got {width}"
            )
        offset = int(op.attrs.get("offset_bytes", 0))
        if not -(1 << 31) <= offset < (1 << 31):
            raise ValueError(
                f"cluster_load_async_to_lds offset_bytes must fit signed i32, got {offset}"
            )
        cachepolicy = self._cluster_load_policy(op, "cluster_load_async_to_lds")
        suffix = {1: "b8", 4: "b32", 8: "b64", 16: "b128"}[width]
        local = self._lds_ptr_operand("cluster_load_async_to_lds", lds_ptr)
        self._need(f"cluster.load.async.to.lds.{suffix}")
        self._current().emit(
            f"  call void @llvm.amdgcn.cluster.load.async.to.lds.{suffix}("
            f"ptr addrspace(1) {self._operand(src_ptr)}, ptr addrspace(3) {local}, "
            f"i32 {offset}, i32 {cachepolicy}, i32 {self._operand(mask)})"
        )

    def _op_tile_tensor_load_to_lds(self, op: Op) -> None:
        self._lower_tensor_lds_transfer(op, "tensor.load.to.lds")

    def _op_tile_tensor_store_from_lds(self, op: Op) -> None:
        self._lower_tensor_lds_transfer(op, "tensor.store.from.lds")

    def _lower_tensor_lds_transfer(self, op: Op, intrinsic: str) -> None:
        short_name = intrinsic.replace(".", "_")
        self._require_llvm23_target_fact(short_name, _OpTargetFact.TDM)
        expected = (
            VectorType(I32, 4),
            VectorType(I32, 8),
            VectorType(I32, 4),
            VectorType(I32, 4),
            VectorType(I32, 8),
        )
        if len(op.operands) != len(expected):
            raise ValueError(f"{short_name} expects five descriptor groups")
        for index, (operand, want) in enumerate(zip(op.operands, expected)):
            if operand.type != want:
                raise TypeError(
                    f"{short_name} d{index} must be {want}, got {operand.type}"
                )
        cachepolicy = int(op.attrs.get("cachepolicy", 0))
        if not 0 <= cachepolicy <= 0x1F:
            raise ValueError(
                f"{short_name} cachepolicy must be in 0..31, got {cachepolicy}"
            )
        self._need(intrinsic)
        args = ", ".join(self._operand_with_type(value) for value in op.operands)
        self._current().emit(
            f"  call void @llvm.amdgcn.{intrinsic}({args}, i32 {cachepolicy})"
        )

    def _op_tile_sync(self, op: Op) -> None:
        # Phase 4a: Check if this is the trailing sync to elide
        elide_info = getattr(self, "_unroll_elide_sync_op", None)
        if elide_info and elide_info["op"] is op:
            # Skip this specific barrier (trailing sync in non-final iteration)
            return

        # AMDGPU's ``s_barrier`` only synchronises waves -- it does NOT
        # wait for outstanding ``ds_write`` / ``ds_read`` instructions
        # to drain. Without an explicit ``s_waitcnt lgkmcnt(0)`` the
        # post-barrier readers can observe stale LDS contents (see the
        # transpose2d 24x24 grid failure that surfaced this). We also
        # drop ``vmcnt(0)`` so a ds_write whose source data came from a
        # global load completes its VMEM-to-VGPR-to-LDS chain before the
        # barrier; that matches what CK Tile's ``block_sync_lds`` does.
        # ``_encode_waitcnt_gfx9_10(vmcnt=0, lgkmcnt=0)`` evaluates to
        # ``0x70`` (= 112) -- ``vmcnt(0) lgkmcnt(0) expcnt(<max>)``.
        # Drain outstanding LDS (and the VMEM->LDS chain) before the barrier.
        # The backend picks the right wait: gfx9/10/11 emit the monolithic
        # s_waitcnt(vmcnt=0, lgkmcnt=0); gfx1250 (gfx1250) emits split
        # s_wait_loadcnt/dscnt (the monolithic s_waitcnt is not selectable, and
        # the raw s_barrier does NOT auto-drain LDS, so an explicit wait is
        # required or the same-wave LDS write->read races -> stale LDS / NaN).
        self._backend.emit_lds_barrier_drain(self, drain_vmem=True)
        self._emit_s_barrier(op)

    def _emit_s_barrier(self, op: Op) -> None:
        # ``fence`` attr (IRBuilder.sync): the barrier orders memory accesses
        # across waves. The barrier intrinsic itself does not access memory,
        # so LLVM may move an LDS load or store across it; machine-level
        # sinking moves a load above the barrier into a successor block. A
        # compiler memory barrier after it (inline asm with a memory clobber,
        # CK Tile's ``block_sync_lds``) prevents that and emits nothing.
        # "workgroup" adds the ``__syncthreads`` release / acquire fences
        # (which on their own do not stop the sinking).
        fence = op.attrs.get("fence")
        if fence not in (None, "compiler", "workgroup"):
            raise ValueError(f"{op.name}: unknown fence {fence!r}")
        if fence == "workgroup":
            self._current().emit('  fence syncscope("workgroup") release')
        self._need("s.barrier")
        self._current().emit(" call void @llvm.amdgcn.s.barrier()")
        if fence == "workgroup":
            self._current().emit('  fence syncscope("workgroup") acquire')
        if fence is not None:
            self._current().emit('  call void asm sideeffect "", "~{memory}"()')

    def _op_tile_s_barrier_bare(self, op: Op) -> None:
        # Bare full-CTA barrier: emit ONLY s_barrier, no implicit s_waitcnt.
        # The caller is responsible for any preceding waitcnt (the wsp3
        # producer/consumer loop issues s_waitcnt(vmcnt=0) explicitly so
        # the producers' async LDS writes are drained but NOT serialized
        # against the next iteration's in-flight loads).
        self._emit_s_barrier(op)

    # ---- exec-mask manipulation (wavelet pipeline, MFMA targets) ----

    def _op_tile_exec_and_saveexec(self, op: Op) -> None:
        # s_and_saveexec_b64 dst, src: exec = exec & src; dst = old exec.
        (mask,) = op.operands
        self._current().emit(
            f"  {op.result.name} = call i64 asm sideeffect"
            f' "s_and_saveexec_b64 $0, $1", "=s,s"({self._operand_with_type(mask)})'
        )

    def _op_tile_exec_xor(self, op: Op) -> None:
        # s_xor_b64 dst, exec, src: dst = exec XOR src (complement mask).
        (saved,) = op.operands
        self._current().emit(
            f"  {op.result.name} = call i64 asm sideeffect"
            f' "s_xor_b64 $0, exec, $1", "=s,s"({self._operand_with_type(saved)})'
        )

    def _op_tile_exec_or_saveexec(self, op: Op) -> None:
        # s_or_saveexec_b64 dst, src: exec |= src; dst = old exec.
        (compl,) = op.operands
        self._current().emit(
            f"  {op.result.name} = call i64 asm sideeffect"
            f' "s_or_saveexec_b64 $0, $1", "=s,s"({self._operand_with_type(compl)})'
        )

    def _op_tile_exec_or(self, op: Op) -> None:
        # s_or_b64 exec, exec, src: restore exec (void, side-effect only).
        (saved,) = op.operands
        self._current().emit(
            f"  call void asm sideeffect"
            f' "s_or_b64 exec, exec, $0", "s"({self._operand_with_type(saved)})'
        )

    def _op_tile_sync_half_block(self, op: Op) -> None:
        # Half-block barrier: branch on the i32 selector; only the
        # ``then`` branch hits the s_barrier. This emits the AMDGPU pattern
        # ``if (stagger) __builtin_amdgcn_s_barrier();`` directly in LLVM IR.
        # Note: we don't drain LDS / VMEM here -- the caller is expected
        # to have done that already (the staggered pipeline uses
        # explicit `s_waitcnt` immediately before the half-block sync).
        (sel,) = op.operands
        self._need("s.barrier")
        i1_name = self._fresh("half_pred")
        self._current().emit(f"  {i1_name} = icmp ne i32 {self._operand(sel)}, 0")
        # Allocate fresh blocks for the then-branch and the join.
        then_blk = self._new_block("hb_then")
        join_blk = self._new_block("hb_join")
        # The "current" block before _new_block was the one we just
        # emitted the icmp into; we need to terminate it with the cond br.
        # `_new_block` appended the new block AT THE END, but our `_current`
        # has shifted to it. Walk back to the prior block to terminate.
        # Simpler: capture the prior block index.
        prev_idx = len(self._blocks) - 3  # we pushed two: then + join
        prev_blk = self._blocks[prev_idx]
        prev_blk.lines.append(
            f"  br i1 {i1_name}, label %{then_blk.label}, label %{join_blk.label}"
        )
        prev_blk.terminated = True
        # `then` block: barrier, then fall through to join.
        then_blk.lines.append(" call void @llvm.amdgcn.s.barrier()")
        then_blk.lines.append(f"  br label %{join_blk.label}")
        then_blk.terminated = True
        # Subsequent ops go into the join block (which is now `_current`).

    def _op_tile_sync_lds_only(self, op: Op) -> None:
        # Workgroup barrier that drains LDS (lgkmcnt) but NOT VMEM (vmcnt).
        # Used by the async-DMA ping-pong pipeline: an outstanding
        # raw_ptr_buffer_load_lds (VMEM) for the *next* iter must keep
        # streaming while we wait on the *previous* iter's ds_reads.
        # Draining vmcnt here would defeat the whole point of the
        # overlap. Matches CK Tile's ``block_sync_lds``.
        # LDS-only drain (keep VMEM in flight for the async-DMA ping-pong).
        self._backend.emit_lds_barrier_drain(self, drain_vmem=False)
        self._emit_s_barrier(op)

    def _op_tile_s_waitcnt(self, op: Op) -> None:
        vm = int(op.attrs.get("vmcnt", -1))
        lk = int(op.attrs.get("lgkmcnt", -1))
        ec = int(op.attrs.get("expcnt", -1))
        if not self._backend.emits_legacy_s_waitcnt:
            # gfx1250: monolithic s_waitcnt is not selectable; emit the split
            # wait-counter intrinsics instead. Mapping:
            #   vmcnt  → loadcnt  (drain pending global loads)
            #            storecnt (drain pending global stores)
            #   lgkmcnt → dscnt   (drain pending LDS ops)
            #             kmcnt   (drain pending scalar memory ops, e.g. s_load)
            #   expcnt → expcnt   (drain pending exports / VSRC writes)
            # Without this, b.s_waitcnt(vmcnt=0) only drains loads and silently
            # leaves stores / scalar-memory ops outstanding.
            if vm >= 0:
                self._need("s.wait.loadcnt")
                self._current().emit(
                    f"  call void @llvm.amdgcn.s.wait.loadcnt(i16 {vm})"
                )
                self._need("s.wait.storecnt")
                self._current().emit(
                    f"  call void @llvm.amdgcn.s.wait.storecnt(i16 {vm})"
                )
            if lk >= 0:
                self._need("s.wait.dscnt")
                self._current().emit(f"  call void @llvm.amdgcn.s.wait.dscnt(i16 {lk})")
                self._need("s.wait.kmcnt")
                self._current().emit(f"  call void @llvm.amdgcn.s.wait.kmcnt(i16 {lk})")
            if ec >= 0:
                self._need("s.wait.expcnt")
                self._current().emit(
                    f"  call void @llvm.amdgcn.s.wait.expcnt(i16 {ec})"
                )
            return
        # See rocke/_ir.py:s_waitcnt for the encoding contract.
        self._need("s.waitcnt")
        mask = self._backend.encode_waitcnt(vmcnt=vm, expcnt=ec, lgkmcnt=lk)
        self._current().emit(f"  call void @llvm.amdgcn.s.waitcnt(i32 {mask})")

    def _op_tile_iglp_opt(self, op: Op) -> None:
        self._need("iglp.opt")
        level = int(op.attrs.get("level", 0))
        self._current().emit(f"  call void @llvm.amdgcn.iglp.opt(i32 {level})")

    def _op_tile_sched_barrier(self, op: Op) -> None:
        self._need("sched.barrier")
        mask = int(op.attrs.get("mask", 0))
        self._current().emit(f"  call void @llvm.amdgcn.sched.barrier(i32 {mask})")

    def _op_tile_sched_group_barrier(self, op: Op) -> None:
        self._need("sched.group.barrier")
        mask = int(op.attrs["mask"])
        count = int(op.attrs["count"])
        group = int(op.attrs.get("group", 0))
        self._current().emit(
            f"  call void @llvm.amdgcn.sched.group.barrier("
            f"i32 {mask}, i32 {count}, i32 {group})"
        )

    def _op_tile_s_setprio(self, op: Op) -> None:
        self._need("s.setprio")
        level = int(op.attrs["level"])
        self._current().emit(f"  call void @llvm.amdgcn.s.setprio(i16 {level})")

    def _op_tile_trap(self, op: Op) -> None:
        error = _trap_op_error(op)
        if error:
            raise ValueError(error)
        self._need("trap")
        self._current().emit("  call void @llvm.trap()")

    def _op_tile_gpu_check_failed(self, op: Op) -> None:
        """Store 1 to the kernel's GPU-check word, then return from the kernel,
        which ends the block like ``cf.return``. Not a trap: a taken trap does
        not let the process carry on (``tile.trap`` in
        ``dsl_docs/reference/op_vocabulary.md``), while a returned lane lets
        the launch complete."""
        error = _gpu_check_failed_op_error(op)
        if error:
            raise ValueError(error)
        self._gpu_check_word = gpu_check_word_symbol(self.kernel.name)
        self._current().emit(
            f"  store atomic i32 1, ptr addrspace(1) @{self._gpu_check_word} "
            'syncscope("agent") monotonic, align 4'
        )
        self._current().emit(" ret void")
        self._current().terminated = True

    # ----- buffer-rsrc + async DRAM->LDS -----

    # ----- persistent-kernel memory ops (Python engine only) -----
    # ``ir.PYTHON_ONLY_OPCODES``: the C++ engine has no mirror of these.

    def _op_tile_int_to_ptr(self, op: Op) -> None:
        """``tile.int_to_ptr``: ``inttoptr i64`` to a global pointer."""
        (addr,) = op.operands
        self._current().emit(
            f"  {op.result.name} = inttoptr i64 {self._operand(addr)} "
            f"to {_llvm_type(op.result.type)}"
        )

    @staticmethod
    def _cp_buffer_intrinsic(kind: str, dwords: int) -> "Tuple[str, str]":
        """(``_need`` key, LLVM value type) of a 1/2/4-dword raw buffer op."""
        if dwords == 1:
            return f"raw.ptr.buffer.{kind}.i32", "i32"
        if dwords in (2, 4):
            return f"raw.ptr.buffer.{kind}.v{dwords}i32", f"<{dwords} x i32>"
        raise ValueError(f"buffer {kind} with cache policy: bad dwords {dwords}")

    def _op_tile_buffer_load_cp(self, op: Op) -> None:
        """``tile.buffer_load_cp``: ``raw.ptr.buffer.load`` with ``aux`` bits."""
        rsrc, voffset, soffset = op.operands
        key, ty = self._cp_buffer_intrinsic("load", int(op.attrs["dwords"]))
        self._need(key)
        self._current().emit(
            f"  {op.result.name} = call {ty} @llvm.amdgcn.{key}("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, i32 {self._operand(soffset)}, "
            f"i32 {int(op.attrs['aux'])})"
        )

    def _op_tile_buffer_store_cp(self, op: Op) -> None:
        """``tile.buffer_store_cp``: ``raw.ptr.buffer.store`` with ``aux`` bits."""
        data, rsrc, voffset, soffset = op.operands
        key, ty = self._cp_buffer_intrinsic("store", int(op.attrs["dwords"]))
        self._need(key)
        self._current().emit(
            f"  call void @llvm.amdgcn.{key}({ty} {self._operand(data)}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, i32 {self._operand(soffset)}, "
            f"i32 {int(op.attrs['aux'])})"
        )

    def _atomic_elem_gep(self, ptr: Value, idx: Value, ty: str) -> str:
        gep = self._fresh("agep")
        self._current().emit(
            f"  {gep} = getelementptr inbounds {ty}, ptr addrspace(1) "
            f"{self._operand(ptr)}, {_llvm_type(idx.type)} {self._operand(idx)}"
        )
        return gep

    def _op_tile_global_load_atomic(self, op: Op) -> None:
        """``tile.global_load_atomic``: ``load atomic`` at a sync scope."""
        ptr, idx = op.operands
        ty = _llvm_type(op.result.type)
        size = 8 if ty == "i64" else 4
        gep = self._atomic_elem_gep(ptr, idx, ty)
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        self._current().emit(
            f"  {op.result.name} = load atomic {ty}, ptr addrspace(1) {gep}"
            f"{_llvm_syncscope(scope)} {op.attrs['ordering']}, align {size}"
        )

    def _op_tile_global_store_atomic(self, op: Op) -> None:
        """``tile.global_store_atomic``: ``store atomic`` at a sync scope."""
        ptr, idx, value = op.operands
        ty = _llvm_type(value.type)
        size = 8 if ty == "i64" else 4
        gep = self._atomic_elem_gep(ptr, idx, ty)
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        self._current().emit(
            f"  store atomic {ty} {self._operand(value)}, ptr addrspace(1) {gep}"
            f"{_llvm_syncscope(scope)} {op.attrs['ordering']}, align {size}"
        )

    def _op_tile_tagged_poll(self, op: Op) -> None:
        """``tile.tagged_poll``: a self-contained tag-polling loop.

        ``poll.loop`` issues every buffer load (cache bits ``aux``), ORs the
        per-pair ``tag != expected`` compares and branches to ``poll.retry``
        (the side-effecting ``pause`` asm, which also stops the loads from
        being hoisted) or to ``poll.done``. The results are defined in
        ``poll.loop``, which dominates ``poll.done``.
        """
        tag = self._operand(op.operands[0])
        rest = op.operands[1:]
        widths = [int(w) for w in op.attrs["dwords"]]
        aux = int(op.attrs["aux"])
        cur = self._current()
        loop = self._new_block("poll.loop")
        cur.emit(f"  br label %{loop.label}")
        cur.terminated = True
        reload = str(op.attrs.get("reload", ""))
        bad = None
        for k, w in enumerate(widths):
            rsrc, voff = rest[2 * k], rest[2 * k + 1]
            key, ty = self._cp_buffer_intrinsic("load", w)
            self._need(key)
            res = op.results[k].name
            voff_text = self._operand(voff)
            if reload == "launder":
                # a loop-variant address: the load stays in the loop
                lv = self._fresh("poll.voff")
                loop.emit(
                    f'  {lv} = call i32 asm sideeffect "; tagged_poll reload $0", '
                    f'"=v,0"(i32 {voff_text})'
                )
                voff_text = lv
            loop.emit(
                f"  {res} = call {ty} @llvm.amdgcn.{key}("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {voff_text}, i32 0, i32 {aux})"
            )
            for lane in range(1, w, 2):
                got = self._fresh("poll.tag")
                ne = self._fresh("poll.ne")
                loop.emit(f"  {got} = extractelement {ty} {res}, i32 {lane}")
                loop.emit(f"  {ne} = icmp ne i32 {got}, {tag}")
                if bad is None:
                    bad = ne
                else:
                    acc = self._fresh("poll.any")
                    loop.emit(f"  {acc} = or i1 {bad}, {ne}")
                    bad = acc
        retry = self._new_block("poll.retry")
        done = self._new_block("poll.done")
        loop.emit(f"  br i1 {bad}, label %{retry.label}, label %{done.label}")
        loop.terminated = True
        pause = _escape_llvm_asm_string(str(op.attrs.get("pause", "s_nop 0")))
        clobber = "~{memory}" if reload == "launder" else ""
        retry.emit(f'  call void asm sideeffect "{pause}", "{clobber}"()')
        retry.emit(f"  br label %{loop.label}")
        retry.terminated = True

    # ----- device ops as IR ops (``ir.IRBuilder.s_getreg`` ..) -----
    # Each lowers to the inline asm of its ``helpers.device_ops`` helper, so
    # the LLVM text is the asm build's.

    def _device_asm(self, op: Op, template: str, constraints: str) -> None:
        self._op_tile_inline_asm(
            Op(
                name="tile.inline_asm",
                operands=list(op.operands),
                results=list(op.results),
                attrs={
                    "template": template,
                    "constraints": constraints,
                    "sideeffect": True,
                    "convergent": False,
                },
            )
        )

    def _op_tile_s_getreg(self, op: Op) -> None:
        """``tile.s_getreg``: ``device_ops.xcc_id`` / ``hw_id``'s asm."""
        self._device_asm(op, f"s_getreg_b32 $0, hwreg(HW_REG_{op.attrs['hwreg']})", "=s")

    def _op_tile_s_sleep(self, op: Op) -> None:
        """``tile.s_sleep``: ``device_ops.s_sleep``'s asm."""
        units, steps = int(op.attrs["units"]), []
        while units > 0:
            steps.append(min(units, 127))
            units -= steps[-1]
        self._device_asm(op, "\n".join(f"s_sleep {s}" for s in steps), "")

    def _op_tile_memrealtime(self, op: Op) -> None:
        """``tile.memrealtime``: ``device_ops.memrealtime``'s asm."""
        self._device_asm(op, "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s")

    def _op_tile_global_atomic_add_scoped(self, op: Op) -> None:
        """``tile.global_atomic_add_scoped``: ``device_ops.atomic_add_scoped``'s
        asm (``_x2`` for an i64 value)."""
        x2 = "_x2" if op.operands[1].type == I64 else ""
        bits = ["sc1"] if op.attrs["scope"] == "system" else []
        if not op.attrs["returns"]:
            cp = (" " + " ".join(bits)) if bits else ""
            self._device_asm(op, f"global_atomic_add{x2} $0, $1, $2{cp}", "v,v,s,~{memory}")
            return
        cp = " " + " ".join(["sc0", *bits])
        self._device_asm(
            op,
            f"global_atomic_add{x2} $0, $1, $2, $3{cp}\ns_waitcnt vmcnt(0)",
            "=&v,v,v,s,~{memory}",
        )

    def _op_tile_l2_touch_load(self, op: Op) -> None:
        """``tile.l2_touch_load``: the toy chain's prefetch asm."""
        self._device_asm(op, "global_load_dwordx4 $0, $1, $2", "=&v,v,s")

    def _op_tile_l2_touch_drain(self, op: Op) -> None:
        """``tile.l2_touch_drain``: the toy chain's ``vmcnt(0)`` asm over the
        prefetch destinations."""
        self._device_asm(op, "s_waitcnt vmcnt(0)", ",".join(["v"] * len(op.operands)))

    def _op_tile_buffer_rsrc(self, op: Op) -> None:
        """Build a buffer resource descriptor for a global pointer.

        Lowers to ``@llvm.amdgcn.make.buffer.rsrc.*`` which returns a
        ``ptr addrspace(8)``. The intrinsic mangling and the
        ``num_records`` arg type are flavor-dependent:

        - LLVM 20: ``make.buffer.rsrc.p1`` with ``i32 num_records``.
        - LLVM 21+ (llvm22 / llvm23): ``make.buffer.rsrc.p8.p1`` with
          ``i64 num_records``.

        On the modern-flavor path we accept either an ``i32`` or an ``i64``
        ``num_bytes`` operand and ``zext`` ``i32`` callers up; ``i64``
        callers reach the full 64-bit range needed for >4 GiB KV
        caches that would otherwise OOB-zero at the tail. LLVM 20 takes only
        an ``i32``, so any other ``num_bytes`` is refused there: printed as
        the ``i32`` operand, it would not match its own definition.

        The intrinsic is the ``p1`` overload, so ``ptr`` must be
        ``ptr addrspace(1)`` in the kernel header. A parameter declared
        ``addr_space="constant"`` is ``ptr addrspace(4)`` there, and is
        refused as the global-pointer ops refuse it.

        Flags = the target ISA backend's ``buffer_rsrc_word3`` -- the rsrc
        DWORD3 that makes the descriptor bounds-checked. Its encoding is
        ISA-specific (``0x00027000`` on gfx9, ``0x31014000`` on gfx11 /
        gfx12); the HIP lowering takes the same word from the same backend.
        """
        ptr, num_bytes = op.operands
        self._require_global_header_ptr("buffer_rsrc", ptr)
        self._need("make.buffer.rsrc.p1")
        if _is_modern_flavor(self._flavor):
            intrinsic = "llvm.amdgcn.make.buffer.rsrc.p8.p1"
            nb_ty = _llvm_type(num_bytes.type)
            if nb_ty == "i64":
                nb_arg = self._operand(num_bytes)
            elif nb_ty == "i32":
                nb_arg = self._fresh("nb64")
                self._current().emit(
                    f"  {nb_arg} = zext i32 {self._operand(num_bytes)} to i64"
                )
            else:
                raise ValueError(
                    f"buffer_rsrc num_bytes must be i32 or i64, got {nb_ty}"
                )
            nb_text = f"i64 {nb_arg}"
        else:
            intrinsic = "llvm.amdgcn.make.buffer.rsrc.p1"
            nb_ty = _llvm_type(num_bytes.type)
            if nb_ty != "i32":
                raise ValueError(
                    f"buffer_rsrc num_bytes must be i32 at llvm20, got {nb_ty}; "
                    "the llvm20 make.buffer.rsrc takes an i32 num_records, so pass "
                    "the byte count as i32"
                )
            nb_text = f"i32 {self._operand(num_bytes)}"
        word3 = self._backend.buffer_rsrc_word3
        self._rsrc_names.add(op.result.name)
        self._current().emit(
            f"  {op.result.name} = call ptr addrspace(8) @{intrinsic}("
            f"ptr addrspace(1) {self._operand(ptr)}, "
            f"i16 0, {nb_text}, i32 {word3})"  # ISA-specific rsrc DWORD3
        )

    def _op_tile_buffer_load_vN_f16(self, op: Op) -> None:
        """raw_ptr_buffer_load returning <dwords x i32>, bitcast to
        <2*dwords x half>. Bounds-checked: out-of-range voffset
        returns 0."""
        rsrc, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        # Choose the right intrinsic variant.
        if dwords == 1:
            self._need("raw.ptr.buffer.load.i32")
            tmp = self._fresh("bli32")
            self._current().emit(
                f"  {tmp} = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            self._current().emit(
                f"  {op.result.name} = bitcast i32 {tmp} to <2 x half>"
            )
        else:
            intr = f"raw.ptr.buffer.load.v{dwords}i32"
            self._need(intr)
            tmp = self._fresh(f"blv{dwords}")
            self._current().emit(
                f"  {tmp} = call <{dwords} x i32> @llvm.amdgcn.raw.ptr.buffer.load.v{dwords}i32("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            halves = dwords * 2
            self._current().emit(
                f"  {op.result.name} = bitcast <{dwords} x i32> {tmp} to <{halves} x half>"
            )

    def _op_tile_buffer_load_f16(self, op: Op) -> None:
        """Scalar half buffer load via the 2-byte ``raw.ptr.buffer.load.i16``
        intrinsic.

        Previously the lowering went through the 4-byte
        ``raw.ptr.buffer.load.i32`` then truncated, which is a
        correctness bug at ``byte_offset = num_bytes - 2``: the i32
        read straddles the buffer end, the AMDGPU OOB check clamps
        the entire i32 to zero, and the trailing f16 returns 0.0
        instead of the in-bounds value. Switching to the 2-byte
        intrinsic makes the OOB clamp fire per-element so trailing
        loads return the correct value.

        Bit-fixes ``img2col vec_k=1`` and ``pooling vec=1 avg`` (the
        P10 patch in PROPOSALS_PLAN).
        """
        rsrc, voffset, soffset = op.operands
        self._need("raw.ptr.buffer.load.i16")
        tmp = self._fresh("blu16")
        self._current().emit(
            f"  {tmp} = call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0)"
        )
        self._current().emit(f"  {op.result.name} = bitcast i16 {tmp} to half")

    def _op_tile_buffer_load_f16_d16(self, op: Op) -> None:
        """D16-form scalar half buffer load: the raw ``raw.ptr.buffer.load.f16``
        intrinsic returns ``half`` directly (no i16 + bitcast round-trip).
        Port of the pinned PR9710 ``tile.buffer_load_f16_d16`` lowering.
        """
        rsrc, voffset, soffset = op.operands
        self._need("raw.ptr.buffer.load.f16")
        self._current().emit(
            f"  {op.result.name} = call half @llvm.amdgcn.raw.ptr.buffer.load.f16("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, i32 {self._operand(soffset)}, i32 0)"
        )

    def _op_tile_buffer_load_vN(self, op: Op) -> None:
        """Dtype-generic vectorised buffer load.

        One raw buffer load of the result's width (``_BUFFER_ACCESS_FORMS``),
        bitcast to the ``<n x elem>`` result.
        """
        nbytes = _buffer_op_bytes(op)
        rsrc, voffset, soffset = op.operands
        result_type = op.result.type
        form = _BUFFER_ACCESS_FORMS[nbytes]
        self._need(f"raw.ptr.buffer.load.{form.suffix}")
        tmp = self._fresh(form.load_hint)
        self._current().emit(
            f"  {tmp} = call {form.llvm_type} "
            f"@llvm.amdgcn.raw.ptr.buffer.load.{form.suffix}("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0)"
        )
        self._current().emit(
            f"  {op.result.name} = bitcast {form.llvm_type} {tmp} to "
            f"{_llvm_type(result_type)}"
        )

    def _op_tile_buffer_store_vN(self, op: Op) -> None:
        """Dtype-generic vectorised buffer store: the value bitcast to one
        integer of its width (``_BUFFER_ACCESS_FORMS``) and stored with the
        matching raw buffer store."""
        nbytes = _buffer_op_bytes(op)
        rsrc, voffset, soffset, val = op.operands
        form = _BUFFER_ACCESS_FORMS[nbytes]
        self._need(f"raw.ptr.buffer.store.{form.suffix}")
        bc = self._fresh("bsbc")
        self._current().emit(
            f"  {bc} = bitcast {_llvm_type(val.type)} {self._operand(val)} to "
            f"{form.llvm_type}"
        )
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.store.{form.suffix}("
            f"{form.llvm_type} {bc}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0)"
        )

    def _op_tile_buffer_load(self, op: Op) -> None:
        """Dtype-generic scalar buffer load (single element, OOB-clamped).

        2-byte types (f16, bf16) use the i16 intrinsic; 4-byte types
        (f32, i32) use the i32 intrinsic.
        """
        rsrc, voffset, soffset = op.operands
        elem_type = op.attrs["elem_type"]
        _LLVM_ELEM = {"f16": "half", "bf16": "bfloat", "f32": "float", "i32": "i32"}
        if elem_type not in _LLVM_ELEM:
            raise ValueError(f"tile.buffer_load: unsupported elem_type {elem_type!r}")
        llvm_elem = _LLVM_ELEM[elem_type]
        if elem_type in ("f16", "bf16"):
            self._need("raw.ptr.buffer.load.i16")
            tmp = self._fresh("blu16")
            self._current().emit(
                f"  {tmp} = call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            self._current().emit(
                f"  {op.result.name} = bitcast i16 {tmp} to {llvm_elem}"
            )
        else:
            self._need("raw.ptr.buffer.load.i32")
            tmp = self._fresh("bli32")
            self._current().emit(
                f"  {tmp} = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            self._current().emit(
                f"  {op.result.name} = bitcast i32 {tmp} to {llvm_elem}"
            )

    def _op_tile_buffer_store_vN_f16(self, op: Op) -> None:
        """raw_ptr_buffer_store of <2*dwords x half> via bitcast to
        <dwords x i32>. OOB voffsets are silently dropped (the rsrc
        bounds-check provides the runbook §6.2 tail safety)."""
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        halves = dwords * 2
        if dwords == 1:
            self._need("raw.ptr.buffer.store.i32")
            bc = self._fresh("bsbc")
            self._current().emit(
                f"  {bc} = bitcast <2 x half> {self._operand(val)} to i32"
            )
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                f"i32 {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 {int(op.attrs.get('cachepolicy', 0))})"
            )
        else:
            intr = f"raw.ptr.buffer.store.v{dwords}i32"
            self._need(intr)
            bc = self._fresh("bsbc")
            self._current().emit(
                f"  {bc} = bitcast <{halves} x half> {self._operand(val)} to <{dwords} x i32>"
            )
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.v{dwords}i32("
                f"<{dwords} x i32> {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 {int(op.attrs.get('cachepolicy', 0))})"
            )

    def _op_tile_buffer_store_f16(self, op: Op) -> None:
        """Single-half buffer store via i16 intrinsic. OOB drop."""
        rsrc, voffset, soffset, val = op.operands
        self._need("raw.ptr.buffer.store.i16")
        bc = self._fresh("bs1")
        self._current().emit(f"  {bc} = bitcast half {self._operand(val)} to i16")
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i16("
            f"i16 {bc}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 {int(op.attrs.get('cachepolicy', 0))})"
        )

    def _op_tile_buffer_load_bf16(self, op: Op) -> None:
        """Single bf16 buffer load via the 2-byte ``raw.ptr.buffer.load.i16``
        intrinsic, bitcast to bfloat. OOB returns 0."""
        rsrc, voffset, soffset = op.operands
        self._need("raw.ptr.buffer.load.i16")
        tmp = self._fresh("blu16bf16")
        self._current().emit(
            f"  {tmp} = call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0)"
        )
        self._current().emit(f"  {op.result.name} = bitcast i16 {tmp} to bfloat")

    def _op_tile_buffer_load_vN_bf16(self, op: Op) -> None:
        """Vectorised bf16 buffer load. dwords in {1,2,4}; each dword
        holds two bf16 elements. OOB returns 0."""
        rsrc, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        halves = dwords * 2
        if dwords == 1:
            self._need("raw.ptr.buffer.load.i32")
            tmp = self._fresh("bli32bf16")
            self._current().emit(
                f"  {tmp} = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            self._current().emit(
                f"  {op.result.name} = bitcast i32 {tmp} to <{halves} x bfloat>"
            )
        else:
            intr = f"raw.ptr.buffer.load.v{dwords}i32"
            self._need(intr)
            tmp = self._fresh(f"blv{dwords}bf16")
            self._current().emit(
                f"  {tmp} = call <{dwords} x i32> @llvm.amdgcn.raw.ptr.buffer.load.v{dwords}i32("
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
            self._current().emit(
                f"  {op.result.name} = bitcast <{dwords} x i32> {tmp} to <{halves} x bfloat>"
            )

    def _op_tile_buffer_store_bf16(self, op: Op) -> None:
        """Single bf16 buffer store via i16 intrinsic. OOB drop."""
        rsrc, voffset, soffset, val = op.operands
        self._need("raw.ptr.buffer.store.i16")
        bc = self._fresh("bs1bf16")
        self._current().emit(f"  {bc} = bitcast bfloat {self._operand(val)} to i16")
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i16("
            f"i16 {bc}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 {int(op.attrs.get('cachepolicy', 0))})"
        )

    def _op_tile_buffer_store_vN_bf16(self, op: Op) -> None:
        """Vectorised bf16 buffer store. dwords in {1,2,4}; each dword
        holds two bf16 elements. OOB voffsets are silently dropped by
        the hardware (intentional: tail lanes must not corrupt memory)."""
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        halves = dwords * 2
        if dwords == 1:
            self._need("raw.ptr.buffer.store.i32")
            bc = self._fresh("bsbf16bc")
            self._current().emit(
                f"  {bc} = bitcast <2 x bfloat> {self._operand(val)} to i32"
            )
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                f"i32 {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 {int(op.attrs.get('cachepolicy', 0))})"
            )
        else:
            intr = f"raw.ptr.buffer.store.v{dwords}i32"
            self._need(intr)
            bc = self._fresh("bsbf16bc")
            self._current().emit(
                f"  {bc} = bitcast <{halves} x bfloat> {self._operand(val)} to <{dwords} x i32>"
            )
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.v{dwords}i32("
                f"<{dwords} x i32> {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 {int(op.attrs.get('cachepolicy', 0))})"
            )

    def _op_tile_buffer_store_f32(self, op: Op) -> None:
        """Single f32 buffer store via i32 intrinsic. OOB drop."""
        rsrc, voffset, soffset, val = op.operands
        self._need("raw.ptr.buffer.store.i32")
        bc = self._fresh("bs1f32")
        self._current().emit(f"  {bc} = bitcast float {self._operand(val)} to i32")
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
            f"i32 {bc}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0)"
        )

    def _op_tile_buffer_atomic_fadd_f32(self, op: Op) -> None:
        """f32 buffer atomic add; the pre-add result is unused (no-return form).

        The ``cachepolicy`` attr is the intrinsic's immediate and must be an
        integer in 0..31 (the builder always sets it); a missing, non-integer
        or out-of-range value from hand-built or imported IR is rejected rather
        than coerced.
        """
        rsrc, voffset, soffset, val = op.operands
        cp = op.attrs.get("cachepolicy")
        if isinstance(cp, bool) or not isinstance(cp, int) or not 0 <= cp <= 0x1F:
            raise ValueError(
                f"{op.name}: cachepolicy attr must be an integer in 0..31, got {cp!r}"
            )
        self._need("raw.ptr.buffer.atomic.fadd.f32")
        r = self._fresh("bafadd")
        self._current().emit(
            f"  {r} = call float @llvm.amdgcn.raw.ptr.buffer.atomic.fadd.f32("
            f"float {self._operand(val)}, "
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 {cp})"
        )

    def _op_tile_buffer_store_vN_f32(self, op: Op) -> None:
        """Vectorised f32 buffer store. n f32 elements = n dwords. OOB drop."""
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        self._need(f"raw.ptr.buffer.store.{'i32' if dwords == 1 else f'v{dwords}i32'}")
        bc = self._fresh("bsf32bc")
        if dwords == 1:
            # Extract the scalar f32 from the <1 x float> vector, then bitcast to i32.
            scalar = self._fresh("bsf32sc")
            self._current().emit(
                f"  {scalar} = extractelement <1 x float> {self._operand(val)}, i32 0"
            )
            self._current().emit(f"  {bc} = bitcast float {scalar} to i32")
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                f"i32 {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )
        else:
            self._current().emit(
                f"  {bc} = bitcast <{dwords} x float> {self._operand(val)} to <{dwords} x i32>"
            )
            self._current().emit(
                f"  call void @llvm.amdgcn.raw.ptr.buffer.store.v{dwords}i32("
                f"<{dwords} x i32> {bc}, "
                f"ptr addrspace(8) {self._operand(rsrc)}, "
                f"i32 {self._operand(voffset)}, "
                f"i32 {self._operand(soffset)}, "
                f"i32 0)"
            )

    def _op_tile_async_buffer_load_lds(self, op: Op) -> None:
        rsrc, lds_ptr, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        bytes_per_lane = dwords * 4
        aux = int(op.attrs.get("aux", 0))
        self._need("raw.ptr.buffer.load.lds")
        lds = self._lds_ptr_operand("async_buffer_load_lds", lds_ptr)
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.load.lds("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"ptr addrspace(3) {lds}, "
            f"i32 {bytes_per_lane}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0, "
            f"i32 {aux})"
            f"{self._lds_aa_suffix(self._lds_prov.get(lds_ptr.name))}"
        )

    def _op_tile_buffer_load_lds_async(self, op: Op) -> None:
        """LLVM 23 async marker variant of ``raw.ptr.buffer.load.lds``."""
        rsrc, lds_ptr, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        bytes_per_lane = dwords * 4
        aux = int(op.attrs.get("aux", 0))
        self._need("raw.ptr.buffer.load.async.lds")
        lds = self._lds_ptr_operand("buffer_load_lds_async", lds_ptr)
        self._current().emit(
            f"  call void @llvm.amdgcn.raw.ptr.buffer.load.async.lds("
            f"ptr addrspace(8) {self._operand(rsrc)}, "
            f"ptr addrspace(3) {lds}, "
            f"i32 {bytes_per_lane}, "
            f"i32 {self._operand(voffset)}, "
            f"i32 {self._operand(soffset)}, "
            f"i32 0, "
            f"i32 {aux})"
        )

    def _op_tile_global_load_lds(self, op: Op) -> None:
        src_ptr, byte_off, lds_addr = op.operands
        self._require_global_header_ptr("global_load_lds", src_ptr, operand="src_ptr")
        size_bytes = int(op.attrs["size_bytes"])
        aux = int(op.attrs.get("aux", 0))
        self._need("global.load.lds")
        # Fold the per-lane byte offset into the source pointer as an i8
        # GEP, mirroring how the memref.global_load handlers derive their
        # element address (the intrinsic itself has no voffset operand --
        # the per-lane address lives entirely in the source pointer).
        gep = self._fresh("gld_src")
        self._current().emit(
            f"  {gep} = getelementptr inbounds i8, ptr addrspace(1) "
            f"{self._operand(src_ptr)}, i32 {self._operand(byte_off)}"
        )
        # Convert the i64 LDS address to ptr addrspace(3), as the
        # async_buffer_load_lds_addr handler does.
        ptr_name = self._fresh("lds_ptr")
        self._current().emit(
            f"  {ptr_name} = inttoptr i64 {self._operand(lds_addr)} to ptr addrspace(3)"
        )
        self._current().emit(
            f"  call void @llvm.amdgcn.global.load.lds("
            f"ptr addrspace(1) {gep}, "
            f"ptr addrspace(3) {ptr_name}, "
            f"i32 {size_bytes}, "
            f"i32 0, "
            f"i32 {aux})"
        )

    # ----- f32 LDS ops (cshuffle epilogue) -----

    def _op_tile_smem_store_vN_f32(self, op: Op) -> None:
        smem = op.operands[0]
        indices = op.operands[1:-1]
        value = op.operands[-1]
        vec = int(op.attrs["vec"])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        gep = self._fresh("gep")
        gidx = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {gep} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(gidx)}"
        )
        align = _lds_access_align(op)
        # vec=1 stores expect the scalar form regardless of how the value was typed.
        if vec == 1:
            # value may be a scalar `float` (from `vec_extract`) or `<1 x float>`.
            if isinstance(value.type, VectorType):
                # Extract scalar first.
                ext = self._fresh("v1ext")
                self._current().emit(
                    f"  {ext} = extractelement {_llvm_type(value.type)} {self._operand(value)}, i32 0"
                )
                self._current().emit(
                    f"  store float {ext}, ptr addrspace(3) {gep}, align {align}"
                )
            else:
                self._current().emit(
                    f"  store float {self._operand(value)}, ptr addrspace(3) {gep}, align {align}"
                )
        else:
            self._current().emit(
                f"  store <{vec} x float> {self._operand(value)}, ptr addrspace(3) {gep}, align {align}"
            )

    def _op_tile_smem_load_vN_f32(self, op: Op) -> None:
        smem = op.operands[0]
        indices = list(op.operands[1:])
        vec = int(op.attrs["vec"])
        gname, stype = self._smem_global_name(smem)
        base_ptr = self._emit_smem_base_ptr(gname, stype)
        agg_ty = _smem_storage_type(stype)
        base = self._fresh("smem.base")
        idx_strs = ["i32 0"] + [f"i32 {self._operand(i)}" for i in indices]
        self._current().emit(
            f"  {base} = getelementptr inbounds {agg_ty}, ptr addrspace(3) {base_ptr}, "
            f"{', '.join(idx_strs)}"
        )
        align = _lds_access_align(op)
        if vec == 1:
            scalar = self._fresh("smem.s")
            self._current().emit(
                f"  {scalar} = load float, ptr addrspace(3) {base}, align {align}"
            )
            self._current().emit(
                f"  {op.result.name} = insertelement <1 x float> undef, float {scalar}, i32 0"
            )
        else:
            self._current().emit(
                f"  {op.result.name} = load <{vec} x float>, ptr addrspace(3) {base}, align {align}"
            )

    # ----- packed f32->f16 + wide global store -----

    def _op_vector_trunc_f32_to_f16(self, op: Op) -> None:
        self._op_vector_trunc_f32_to(op)

    def _op_vector_trunc_f32_to(self, op: Op) -> None:
        (v,) = op.operands
        in_ty = _llvm_type(v.type)
        out_ty = _llvm_type(op.result.type)
        self._current().emit(
            f"  {op.result.name} = fptrunc {in_ty} {self._operand(v)} to {out_ty}"
        )

    def _op_memref_global_store_vN(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._require_global_header_ptr("global_store_vN", ptr)
        vec = int(op.attrs["vec"])
        gep = self._fresh("gep")
        elem_ty = (
            _llvm_type(val.type.elem)
            if isinstance(val.type, VectorType)
            else _llvm_type(val.type)
        )
        self._current().emit(
            f"  {gep} = getelementptr inbounds {elem_ty}, ptr addrspace(1) "
            f"{self._operand(ptr)}, i32 {self._operand(idx)}"
        )
        align = claimed_align(op, vec, element_type(val.type))
        ty = _llvm_type(val.type)
        self._current().emit(
            f"  store {ty} {self._operand(val)}, ptr addrspace(1) {gep}, "
            f"align {align}{self._nontemporal_md(op)}"
        )

    def _op_memref_global_atomic_add_f32(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._require_global_header_ptr("global_atomic_add_f32", ptr)
        gep = self._fresh("gep")
        self._global_gep(gep, "float", ptr, idx)
        tmp = self._fresh("a")
        self._needs_fp_atomic_md = True
        self._current().emit(
            f"  {tmp} = atomicrmw fadd ptr addrspace(1) {gep}, "
            f'float {self._operand(val)} syncscope("agent") monotonic, align 4'
            ", !amdgpu.no.fine.grained.memory !1"
            ", !amdgpu.no.remote.memory !1"
            ", !amdgpu.ignore.denormal.mode !1"
        )

    def _op_vector_extract(self, op: Op) -> None:
        """Element extraction from a vector accumulator.

        Now parametric: derives the vector type from the operand so the
        same op handles `<4 x float>` (16x16 atoms) and `<16 x float>`
        (32x32 atoms) without a special case.
        """
        (v,) = op.operands
        i = op.attrs["index"]
        self._current().emit(
            f"  {op.result.name} = extractelement {_llvm_type(v.type)} "
            f"{self._operand(v)}, i32 {i}"
        )

    def _op_vector_undef(self, op: Op) -> None:
        """Freeze-poison base for a vector fully overwritten by subsequent
        inserts (never a zero substitute). Port of the pinned PR9710
        ``vector.undef`` lowering.
        """
        dtype = _llvm_type(op.result.type)
        self._current().emit(f"  {op.result.name} = freeze {dtype} poison")

    def _op_vector_splat(self, op: Op) -> None:
        (scalar,) = op.operands
        vec_ty = _llvm_type(op.result.type)
        elem_ty = _llvm_type(scalar.type)
        prev = "undef"
        count = op.result.type.count  # type: ignore[attr-defined]
        for i in range(count):
            name = op.result.name if i == count - 1 else self._fresh("splat")
            self._current().emit(
                f"  {name} = insertelement {vec_ty} {prev}, {elem_ty} {self._operand(scalar)}, i32 {i}"
            )
            prev = name

    def _op_vector_pack(self, op: Op) -> None:
        """Pack N scalars into `<N x elem>` via insertelement chain."""
        result_ty = op.result.type
        vec_ty = _llvm_type(result_ty)
        elem_ty = _llvm_type(result_ty.elem)  # type: ignore[attr-defined]
        prev = "undef"
        count = result_ty.count  # type: ignore[attr-defined]
        for i, comp in enumerate(op.operands):
            name = op.result.name if i == count - 1 else self._fresh("vpk")
            self._current().emit(
                f"  {name} = insertelement {vec_ty} {prev}, {elem_ty} {self._operand(comp)}, i32 {i}"
            )
            prev = name

    def _op_vector_concat(self, op: Op) -> None:
        """Concatenate two equal-typed vectors into a double-width vector."""
        a, b_op = op.operands
        a_ty = a.type
        b_ty = b_op.type
        a_n = a_ty.count  # type: ignore[attr-defined]
        b_n = b_ty.count  # type: ignore[attr-defined]
        elem_t = a_ty.elem  # type: ignore[attr-defined]
        elem_ll = _llvm_type(elem_t)
        out_ty_ll = _llvm_type(op.result.type)
        prev = "undef"
        for i in range(a_n):
            ext = self._fresh("vc.a")
            self._current().emit(
                f"  {ext} = extractelement {_llvm_type(a_ty)} {self._operand(a)}, i32 {i}"
            )
            nxt = self._fresh("vc.ins")
            self._current().emit(
                f"  {nxt} = insertelement {out_ty_ll} {prev}, {elem_ll} {ext}, i32 {i}"
            )
            prev = nxt
        for i in range(b_n):
            ext = self._fresh("vc.b")
            self._current().emit(
                f"  {ext} = extractelement {_llvm_type(b_ty)} {self._operand(b_op)}, i32 {i}"
            )
            is_last = i == b_n - 1
            nxt = op.result.name if is_last else self._fresh("vc.ins")
            self._current().emit(
                f"  {nxt} = insertelement {out_ty_ll} {prev}, {elem_ll} {ext}, i32 {a_n + i}"
            )
            prev = nxt

    def _op_vector_insert(self, op: Op) -> None:
        v, scalar = op.operands
        elem_ll = _llvm_type(scalar.type)
        idx = int(op.attrs["index"])
        self._current().emit(
            f"  {op.result.name} = insertelement {_llvm_type(v.type)} {self._operand(v)}, "
            f"{elem_ll} {self._operand(scalar)}, i32 {idx}"
        )

    def _vector_binop(self, op: Op, llvm_op: str) -> None:
        a, b = op.operands
        self._current().emit(
            f"  {op.result.name} = {llvm_op} {_llvm_type(a.type)} {self._operand(a)}, {self._operand(b)}"
        )

    def _op_vector_add(self, op: Op) -> None:
        elem = op.result.type.elem.name  # type: ignore[attr-defined]
        self._vector_binop(
            op, "fadd" if elem in ("f16", "bf16", "f32", "f64") else "add"
        )

    def _op_vector_mul(self, op: Op) -> None:
        elem = op.result.type.elem.name  # type: ignore[attr-defined]
        self._vector_binop(
            op, "fmul" if elem in ("f16", "bf16", "f32", "f64") else "mul"
        )

    def _op_vector_sub(self, op: Op) -> None:
        elem = op.result.type.elem.name  # type: ignore[attr-defined]
        self._vector_binop(
            op, "fsub" if elem in ("f16", "bf16", "f32", "f64") else "sub"
        )

    def _op_vector_and(self, op: Op) -> None:
        self._vector_binop(op, "and")

    def _op_vector_or(self, op: Op) -> None:
        self._vector_binop(op, "or")

    def _op_vector_shl(self, op: Op) -> None:
        self._vector_binop(op, "shl")

    def _op_vector_lshr(self, op: Op) -> None:
        self._vector_binop(op, "lshr")

    def _op_vector_cmp(self, op: Op) -> None:
        a, b = op.operands
        pred = _icmp_predicate(op.attrs.get("pred", "lt"), a.type)
        self._current().emit(
            f"  {op.result.name} = icmp {pred} {_llvm_type(a.type)} "
            f"{self._operand(a)}, {self._operand(b)}"
        )

    def _op_vector_smax(self, op: Op) -> None:
        _refuse_unsigned_operands(op)
        a, b = op.operands
        # Prefer the ``llvm.smax.v<N>i<W>`` intrinsic over icmp+select: the
        # AMDGPU backend reliably lowers the i16 vector form to packed
        # ``v_pk_max_i16`` (2 lanes/op), whereas the cmp+vselect form is left
        # as scalar v_cmp/v_cndmask. Register the decl dynamically so the
        # call-site stays element/width-agnostic.
        vec_ty = a.type
        count = vec_ty.count  # type: ignore[attr-defined]
        elem_ty = vec_ty.elem  # type: ignore[attr-defined]
        width = elem_ty.name[1:]  # "i16" -> "16"
        intrin = f"llvm.smax.v{count}i{width}"
        vec_llvm = _llvm_type(vec_ty)
        self._decls[intrin] = f"declare {vec_llvm} @{intrin}({vec_llvm}, {vec_llvm})"
        # Goes through the chokepoint so the arch-domain lookup still runs. It
        # finds nothing: the key is synthesised per element width and is not in
        # the static decl table the generator sweeps. That is correct --
        # ``llvm.smax`` is target-agnostic, not an AMDGCN intrinsic.
        self._need(intrin)
        self._current().emit(
            f"  {op.result.name} = call {vec_llvm} @{intrin}("
            f"{vec_llvm} {self._operand(a)}, {vec_llvm} {self._operand(b)})"
        )

    def _op_vector_smin(self, op: Op) -> None:
        _refuse_unsigned_operands(op)
        a, b = op.operands
        cmp = self._fresh("vsmin.cmp")
        self._current().emit(
            f"  {cmp} = icmp slt {_llvm_type(a.type)} {self._operand(a)}, {self._operand(b)}"
        )
        self._current().emit(
            f"  {op.result.name} = select <{op.result.type.count} x i1> {cmp}, "
            f"{_llvm_type(a.type)} {self._operand(a)}, {_llvm_type(b.type)} {self._operand(b)}"
        )

    def _op_vector_trunc(self, op: Op) -> None:
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = trunc {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_vector_sext(self, op: Op) -> None:
        _refuse_unsigned_operands(op)
        (v,) = op.operands
        self._current().emit(
            f"  {op.result.name} = sext {_llvm_type(v.type)} {self._operand(v)} "
            f"to {_llvm_type(op.result.type)}"
        )

    def _op_vector_fma(self, op: Op) -> None:
        """Packed FMA via the ``llvm.fmuladd.v<N>x<elem>`` intrinsic.

        Lowers ``vector.fma(a, b, c)`` -> ``a*b + c`` element-wise as a
        single intrinsic call. The AMDGPU MachineCombiner picks
        ``v_pk_fma_f32`` / ``v_fma_f32`` chains for the common
        f16/bf16/f32 element types.
        """
        a, b, c = op.operands
        vec_ty = a.type
        count = vec_ty.count  # type: ignore[attr-defined]
        elem_ty = vec_ty.elem  # type: ignore[attr-defined]
        elem_name = elem_ty.name
        if elem_name not in ("f16", "bf16", "f32"):
            raise NotImplementedError(
                f"vector_fma: unsupported element type {elem_name!r}"
            )
        intrin_key = f"fmuladd.v{count}{elem_name}"
        self._need(intrin_key)
        elem_llvm = _llvm_type(elem_ty)
        vec_llvm = _llvm_type(vec_ty)
        self._current().emit(
            f"  {op.result.name} = call {vec_llvm} @llvm.fmuladd.v{count}{elem_name}("
            f"{vec_llvm} {self._operand(a)}, {vec_llvm} {self._operand(b)}, "
            f"{vec_llvm} {self._operand(c)})"
        )
        # Touch elem_llvm to silence the unused-variable static analyser
        # (the intrinsic name carries the type already).
        del elem_llvm

    def _op_vector_max(self, op: Op) -> None:
        a, b = op.operands
        # LLVM has vector maxnum intrinsics with overloaded names, but
        # per-element select keeps this backend-simple and optimizable.
        vec_ty = a.type
        count = vec_ty.count  # type: ignore[attr-defined]
        elem_ty = vec_ty.elem  # type: ignore[attr-defined]
        vals = []
        for i in range(count):
            ea = self._fresh("vmax.a")
            eb = self._fresh("vmax.b")
            cmp = self._fresh("vmax.cmp")
            sel = self._fresh("vmax.sel")
            self._current().emit(
                f"  {ea} = extractelement {_llvm_type(vec_ty)} {self._operand(a)}, i32 {i}"
            )
            self._current().emit(
                f"  {eb} = extractelement {_llvm_type(vec_ty)} {self._operand(b)}, i32 {i}"
            )
            self._current().emit(f"  {cmp} = fcmp ogt {_llvm_type(elem_ty)} {ea}, {eb}")
            self._current().emit(
                f"  {sel} = select i1 {cmp}, {_llvm_type(elem_ty)} {ea}, {_llvm_type(elem_ty)} {eb}"
            )
            vals.append(sel)
        prev = "undef"
        for i, v in enumerate(vals):
            name = op.result.name if i == count - 1 else self._fresh("vmax")
            self._current().emit(
                f"  {name} = insertelement {_llvm_type(vec_ty)} {prev}, {_llvm_type(elem_ty)} {v}, i32 {i}"
            )
            prev = name

    def _op_vector_select(self, op: Op) -> None:
        mask, lhs, rhs = op.operands
        self._current().emit(
            f"  {op.result.name} = select {_llvm_type(mask.type)} {self._operand(mask)}, "
            f"{_llvm_type(lhs.type)} {self._operand(lhs)}, {_llvm_type(rhs.type)} {self._operand(rhs)}"
        )

    def _op_vector_sum(self, op: Op) -> None:
        self._lower_vector_reduce(op, "fadd", "0.000000e+00")

    def _op_vector_reduce_max(self, op: Op) -> None:
        (v,) = op.operands
        vec_ty = v.type
        count = vec_ty.count  # type: ignore[attr-defined]
        elem_ty = vec_ty.elem  # type: ignore[attr-defined]
        acc = None
        for i in range(count):
            e = self._fresh("vred.e")
            self._current().emit(
                f"  {e} = extractelement {_llvm_type(vec_ty)} {self._operand(v)}, i32 {i}"
            )
            if acc is None:
                acc = e
            else:
                cmp = self._fresh("vred.cmp")
                nxt = op.result.name if i == count - 1 else self._fresh("vred.max")
                self._current().emit(
                    f"  {cmp} = fcmp ogt {_llvm_type(elem_ty)} {acc}, {e}"
                )
                self._current().emit(
                    f"  {nxt} = select i1 {cmp}, {_llvm_type(elem_ty)} {acc}, {_llvm_type(elem_ty)} {e}"
                )
                acc = nxt
        if count == 1:
            self._current().emit(
                f"  {op.result.name} = fadd {_llvm_type(elem_ty)} {acc}, 0.000000e+00"
            )

    def _lower_vector_reduce(self, op: Op, llvm_op: str, init: str) -> None:
        (v,) = op.operands
        vec_ty = v.type
        count = vec_ty.count  # type: ignore[attr-defined]
        elem_ty = vec_ty.elem  # type: ignore[attr-defined]
        acc = init
        for i in range(count):
            e = self._fresh("vred.e")
            self._current().emit(
                f"  {e} = extractelement {_llvm_type(vec_ty)} {self._operand(v)}, i32 {i}"
            )
            name = op.result.name if i == count - 1 else self._fresh("vred")
            self._current().emit(
                f"  {name} = {llvm_op} {_llvm_type(elem_ty)} {acc}, {e}"
            )
            acc = name

    # control flow

    def _op_scf_for(self, op: Op) -> None:
        """Lower scf.for to LLVM IR.

        Checks for 'unroll' hint and constant bounds to decide between
        unrolled (straight-line) or normal (loop) lowering. Both first refuse
        a loop the loop rule (:func:`_scf_for_error`) refuses.
        """
        error = _scf_for_error(op)
        if error is not None:
            raise ValueError(error)
        unroll = op.attrs.get("unroll", False)
        lower, upper, step = op.operands[:3]

        # Check if we should unroll
        if (
            unroll
            and self._is_constant(lower)
            and self._is_constant(upper)
            and self._is_constant(step)
        ):
            self._lower_unrolled_for(op)
        else:
            self._lower_normal_for(op)

    def _claim_loop_header_names(self, op: Op, header_label: str) -> str:
        """Return the suffix the rolled ``scf.for`` ``op`` adds to the names its
        header defines (its induction variable and carried values), and record
        the names it defines.

        A loop names these values itself, so two loops of one kernel may share
        a name: loops side by side, or a loop lowered once per trip of an
        unrolled loop around it. LLVM needs every name defined once, so the
        first loop to define a name keeps it, and a loop that would define a
        name again adds ``.<header_label>`` (unique in the kernel) to all of
        its names. An earlier loop may have named a value like that itself
        (``%acc.for.header.5``), so while a suffixed name is still taken the loop
        adds ``.<header_label>.<n>`` instead, for the first ``n = 1, 2, ...``
        that leaves all of its names free.
        """
        names = [op.attrs["iv"]] + [
            meta["name"] for meta in op.attrs.get("iter_args", [])
        ]
        suffix = ""
        attempt = 0
        while not self._loop_header_names.isdisjoint(name + suffix for name in names):
            suffix = f".{header_label}" + (f".{attempt}" if attempt else "")
            attempt += 1
        self._loop_header_names.update(name + suffix for name in names)
        return suffix

    def _lower_normal_for(self, op: Op) -> None:
        """Lower scf.for to normal LLVM loop (header, body, latch, exit).

        When an earlier loop already defined one of this loop's names, the
        header's induction variable and carried values take a suffix (see
        :meth:`_claim_loop_header_names`); the body's reads of them are renamed
        to match while it lowers.
        """
        num_iter = int(op.attrs.get("num_iter_args", 0))
        lower, upper, step = op.operands[:3]
        iter_inits = op.operands[3 : 3 + num_iter]
        iter_meta = op.attrs.get("iter_args", [])
        iter_llvm_types = _scf_iter_llvm_types(op)
        iv_ty = _llvm_type(lower.type)

        # Capture the predecessor block (for the from-entry edge of phis).
        pred_block = self._current().label

        # Close current block with unconditional jump to header.
        header = self._new_block("for.header")
        self._blocks[-2].emit(f"  br label %{header.label}")
        self._blocks[-2].terminated = True

        suffix = self._claim_loop_header_names(op, header.label)
        iv_name = op.attrs["iv"] + suffix
        iter_names = [meta["name"] + suffix for meta in iter_meta]

        # Emit phi nodes in header (filled in for the latch edge after the
        # body region is lowered).
        header.emit(
            f"  {iv_name} = phi {iv_ty} [ {self._operand(lower)}, %{pred_block} ], "
            f"[ %iv.next.{header.label}, %FOR_LATCH ]"
        )
        iter_phi_lines: List[int] = []
        for name, init, ll_ty in zip(iter_names, iter_inits, iter_llvm_types):
            header.emit(
                f"  {name} = phi {ll_ty} "
                f"[ {self._operand(init)}, %{pred_block} ], "
                f"[ {name}.next.{header.label}, %FOR_LATCH ]"
            )
            iter_phi_lines.append(len(header.lines) - 1)

        # Condition + branch.
        cmp = self._fresh("cmp")
        header.emit(f"  {cmp} = icmp slt {iv_ty} {iv_name}, {self._operand(upper)}")

        body = self._new_block("for.body")
        # We don't know the exit label yet; defer.
        header.emit(f"  br i1 {cmp}, label %{body.label}, label %FOR_EXIT")
        header.terminated = True

        # Lower body region into body block (and any sub-blocks it spawns),
        # its reads of the header's values renamed to the names defined above.
        iv_value, carried_values = _loop_block_values(op)
        block_values = ([iv_value] if iv_value is not None else []) + carried_values
        saved_names = [(value, value.name) for value in block_values] if suffix else []
        for value, name in saved_names:
            value.name = name + suffix
        self._yield_stack.append([])
        try:
            self.lower_region(op.regions[0])
        finally:
            for value, name in saved_names:
                value.name = name

        # Body may have terminated itself if there was a scf.yield;
        # otherwise we expect the last op to be scf.yield emitted into the
        # current block. Branch to latch.
        last_body = self._current()
        latch = self._new_block("for.latch")
        last_body.emit(f"  br label %{latch.label}")
        last_body.terminated = True

        # The body yields num_iter values, once: _scf_for_error checked it.
        yielded = self._yield_stack.pop()

        iv_next = f"%iv.next.{header.label}"
        latch.emit(f"  {iv_next} = add nsw {iv_ty} {iv_name}, {self._operand(step)}")
        for name, yld, ll_ty in zip(iter_names, yielded, iter_llvm_types):
            latch.emit(
                f"  {name}.next.{header.label} = bitcast {ll_ty} {yld} to {ll_ty}"
            )
        latch.emit(f"  br label %{header.label}")
        latch.terminated = True

        exit_blk = self._new_block("for.exit")
        # Now back-patch FOR_LATCH and FOR_EXIT placeholders in header.
        for i, line in enumerate(header.lines):
            header.lines[i] = line.replace("%FOR_LATCH", f"%{latch.label}")
            header.lines[i] = header.lines[i].replace("%FOR_EXIT", f"%{exit_blk.label}")

        # Bind the for op's results: in LLVM IR, the header phi values
        # (which include the yielded values from the last latch iteration)
        # are the loop results. We add aliases via bitcast in the exit.
        for name, result, ll_ty in zip(iter_names, op.results, iter_llvm_types):
            exit_blk.emit(f"  {result.name} = bitcast {ll_ty} {name} to {ll_ty}")

    def _lower_unrolled_for(self, op: Op) -> None:
        """Lower scf.for to unrolled straight-line code (no control flow).

        Emits loop body N times inline, where N is the compile-time trip count.
        This eliminates loop overhead and enables better instruction scheduling.

        Strategy: Create synthetic SSA values for IV and iter args for each iteration,
        lower the body region which references these values, collect yielded values,
        and use them as inputs for the next iteration.

        The renaming reaches every region nested in the body (an ``scf.if``
        body, an if/else branch, an inner loop), so a trip reads its own
        values and defines its own names there too. A shared-memory allocation
        keeps its name: it is one module-level buffer that every trip shares,
        found by that name (see :meth:`_collect_smem`).
        """
        # Extract loop parameters
        num_iter = int(op.attrs.get("num_iter_args", 0))
        lower, upper, step = op.operands[:3]
        iter_inits = op.operands[3 : 3 + num_iter]
        iter_meta = op.attrs.get("iter_args", [])

        # Evaluate constant bounds
        lower_val = self._eval_constant(lower)
        upper_val = self._eval_constant(upper)
        step_val = self._eval_constant(step)

        # Calculate trip count
        trip_count = (upper_val - lower_val) // step_val
        if trip_count <= 0:
            # No trip lowers the body, so apply the loop and if/else rules it
            # would meet.
            _refuse_malformed_control_flow(op.regions[0].ops)

        # Track current LLVM values of iteration variables
        # Start with init values (these are the LLVM operand strings)
        current_iter_values: Dict[str, str] = {}
        for meta, init in zip(iter_meta, iter_inits):
            current_iter_values[meta["name"]] = self._operand(init)

        # The IV and iter arg Values the body reads, nested regions included.
        iv_value_obj, iter_value_objs = _loop_block_values(op)
        body_results = [
            result
            for body_op in _ops_in_region(op.regions[0])
            if body_op.name != "tile.smem_alloc"
            for result in body_op.results
        ]

        # Phase 4a: Detect if loop body has trailing sync() that could be elided
        # Only if elide_trailing_barrier flag is True
        elide_enabled = op.attrs.get("elide_trailing_barrier", True)
        trailing_sync_op = None
        if elide_enabled:
            body_ops = list(op.regions[0].ops)
            if len(body_ops) >= 2:
                second_last_op = body_ops[-2]
                if second_last_op.name == "tile.sync":
                    trailing_sync_op = second_last_op

        # Unroll: emit loop body trip_count times
        for iteration in range(trip_count):
            # Compute induction variable value for this iteration
            iv_value = lower_val + iteration * step_val
            iv_const_name = self._fresh("iv_const")
            iv_ty = _llvm_type(lower.type)
            self._current().emit(f"  {iv_const_name} = add {iv_ty} 0, {iv_value}")

            # Temporarily change the Value.name fields to unique names for this iteration
            iteration_suffix = f".unroll{iteration}"

            # Collect all Values that need renaming (IV, iter args, and all op results)
            values_to_rename: List[Tuple[Value, str]] = []

            # Rename IV
            if iv_value_obj is not None:
                values_to_rename.append((iv_value_obj, iv_value_obj.name))
                iv_value_obj.name = iv_const_name

            # Rename iter args
            for val_obj in iter_value_objs:
                values_to_rename.append((val_obj, val_obj.name))
                # Find corresponding meta to get current value
                for meta in iter_meta:
                    if val_obj.name == meta["name"]:
                        val_obj.name = current_iter_values[meta["name"]]
                        break

            # Rename the op results in the body, nested regions included, to
            # have unique names (shared-memory allocations keep theirs)
            for result in body_results:
                values_to_rename.append((result, result.name))
                base_name = result.name.lstrip("%")
                result.name = f"%{base_name}{iteration_suffix}"

            # Phase 4a: Mark trailing sync for elision in non-final iterations
            # Rationale: sync before yield ensures current iter's LDS writes are
            # visible to NEXT iter's LDS reads. In iterations 0..N-2, the NEXT
            # iteration starts with its own barrier after global load, making this
            # trailing barrier redundant. Only the final iteration needs it.
            is_final_iteration = iteration == trip_count - 1
            if trailing_sync_op and not is_final_iteration:
                # Mark this specific op to be skipped (next iter has its own barrier)
                self._unroll_elide_sync_op = {"op": trailing_sync_op}
            else:
                self._unroll_elide_sync_op = None

            # Lower the body region - it will now produce unique LLVM SSA names
            self._yield_stack.append([])
            try:
                self.lower_region(op.regions[0])
            finally:
                # Restore all original names
                for val_obj, saved_name in values_to_rename:
                    val_obj.name = saved_name
            yielded = self._yield_stack.pop()

            # Clear elision marker
            self._unroll_elide_sync_op = None

            # Update iteration variables with yielded values for next iteration
            for meta, yld in zip(iter_meta, yielded):
                current_iter_values[meta["name"]] = yld

        # After all iterations, bind results to final iter var values. The
        # carried types are rendered here, after the body, as the C++ engine
        # does, so a loop with two faults gets the same refusal in both.
        iter_llvm_types = _scf_iter_llvm_types(op)
        for meta, result, ll_ty in zip(iter_meta, op.results, iter_llvm_types):
            final_val = current_iter_values[meta["name"]]
            self._current().emit(
                f"  {result.name} = bitcast {ll_ty} {final_val} to {ll_ty}"
            )

    def _op_scf_if(self, op: Op) -> None:
        (cond,) = op.operands
        then_region = op.regions[0]
        cur = self._current()
        then_blk = self._new_block("if.then")
        cur.emit(
            f"  br i1 {self._operand(cond)}, label %{then_blk.label}, label %IF_END"
        )
        cur.terminated = True

        self.lower_region(then_region)
        then_last = self._current()
        end_blk = self._new_block("if.end")
        if not then_last.terminated:
            then_last.emit(f"  br label %{end_blk.label}")
            then_last.terminated = True

        for i, line in enumerate(cur.lines):
            cur.lines[i] = line.replace("%IF_END", f"%{end_blk.label}")

    def _op_scf_if_else(self, op: Op) -> None:
        """Lower ``scf.if_else`` to a true LLVM if/else with a shared join block.

        Both branches converge at the same ``if.end`` block, which is the
        key property that keeps ``s_barrier`` calls alive through
        ``simplifycfg``: LLVM cannot remove a barrier that is reachable
        from both sides of a conditional branch (it cannot prove that
        ``uniform-work-group-size`` guarantees both branches execute in
        lock-step — only the hardware s_barrier semantic does).

        LLVM IR shape::

            br i1 %cond, label %if.then, label %if.else
          if.then:
            [then region]
            br label %if.end
          if.else:
            [else region]
            br label %if.end
          if.end:
            [continuation]

        An if/else with results takes each result from the ``scf.yield``
        that ends each branch, through one ``phi`` per result at the head of
        ``if.end``::

          if.end:
            %if7 = phi float [ %a, %if.then ], [ %b, %if.else ]
        """
        # Refuse a malformed if/else, or a branch that does not yield the
        # results, before reading the op or emitting.
        _if_else_yields(op)
        (cond,) = op.operands
        then_region = op.regions[0]
        else_region = op.regions[1]
        cur = self._current()

        # Allocate labels for then, else, and join blocks. We use a
        # placeholder in the branch instruction and backpatch it (same
        # trick as _op_scf_if for the %IF_END placeholder).
        then_blk = self._new_block("if.then")
        # Emit the conditional branch from the predecessor block.
        cur.emit(
            f"  br i1 {self._operand(cond)}, label %{then_blk.label}, label %IF_ELSE"
        )
        cur.terminated = True

        # Lower then branch (then_blk is now _current).
        then_values = self._lower_if_else_branch(op, then_region)
        then_last = self._current()
        # then falls through to join; use another placeholder.
        if not then_last.terminated:
            then_last.emit("  br label %IF_END")
            then_last.terminated = True

        # Create else block (becomes _current).
        else_blk = self._new_block("if.else")

        # Lower else branch.
        else_values = self._lower_if_else_branch(op, else_region)
        else_last = self._current()

        # Create join block (becomes _current for subsequent ops).
        end_blk = self._new_block("if.end")
        if not else_last.terminated:
            else_last.emit(f"  br label %{end_blk.label}")
            else_last.terminated = True
        for result, then_value, else_value in zip(op.results, then_values, else_values):
            end_blk.emit(
                f"  {result.name} = phi {_llvm_type(result.type)} "
                f"[ {then_value}, %{then_last.label} ], "
                f"[ {else_value}, %{else_last.label} ]"
            )

        # Backpatch placeholders in the predecessor and then blocks.
        for blk in (cur, then_last):
            for i, line in enumerate(blk.lines):
                line = line.replace("%IF_ELSE", f"%{else_blk.label}")
                line = line.replace("%IF_END", f"%{end_blk.label}")
                blk.lines[i] = line

    def _lower_if_else_branch(self, op: Op, region: Region) -> List[str]:
        """Lower one branch of the scf.if_else ``op``; return the operands its
        closing ``scf.yield`` gives the results (none when ``op`` has none)."""
        if not op.results:
            self.lower_region(region)
            return []
        self._yield_stack.append([])
        self.lower_region(region)
        return self._yield_stack.pop()

    def _op_scf_yield(self, op: Op) -> None:
        if not self._yield_stack:
            raise ValueError(_ORPHAN_YIELD_ERROR)
        self._yield_stack[-1].extend(self._operand(v) for v in op.operands)

    def _op_cf_return(self, op: Op) -> None:
        self._current().emit(" ret void")
        self._current().terminated = True

    # ----- finalize -----

    def finalize(self) -> str:
        # Terminate the entry (now potentially exit) block with ret.
        if not self._current().terminated:
            self._current().emit(" ret void")
            self._current().terminated = True

        out: List[str] = []
        out.append(f'target datalayout = "{self._backend.datalayout(self._flavor)}"')
        out.append(f'target triple = "{self._backend.triple}"')
        out.append("")

        # smem pool: a single unified addrspace(3) global backing all smem
        # allocations. Segments are placed by liveness-guided interval packing
        # (see _compute_smem_layout): non-interfering allocations reuse the same
        # byte range, so the pool holds max(overlapping segments) rather than the
        # sum. Each segment is aligned to its element rule and to the widest
        # alignment its accesses claim (see _compute_smem_layout).
        # Each _op_tile_smem_* method emits a byte-level GEP to its segment
        # base before the typed aggregate GEP, so the typed addressing is
        # unchanged. The pool alignment bounds every segment alignment (an
        # access claims at most the pool alignment; see _lds_access_align).
        if self._smem_globals:
            out.append(
                f"{self._smem_pool_name} = internal unnamed_addr addrspace(3) "
                f"global [{self._smem_pool_size} x i8] poison, "
                f"align {SMEM_POOL_ALIGN}"
            )
            out.append("")

        # The GPU-check word, when a gpu_checked_value failure path stores to
        # it: zero at load, read and cleared by the host after the launch.
        if self._gpu_check_word is not None:
            out.append(
                f"@{self._gpu_check_word} = protected addrspace(1) "
                "externally_initialized global i32 0, align 4"
            )
            out.append("")

        # Intrinsic declarations actually used. ``self._decls`` is
        # the flavor-specific dict assembled in ``_Lowerer.__init__``.
        for key, decl in self._decls.items():
            if self._needs_intrin.get(key):
                out.append(decl)
        if self._needs_intrin:
            out.append("")

        # Function header. Pointer parameters can override their address
        # space via the ``addr_space`` attr (P17): ``"constant"`` →
        # ``ptr addrspace(4)`` for descriptor tables, otherwise the
        # default ``ptr addrspace(1)`` (global).
        params = [
            f"{_param_llvm_type(p)}{_param_attrs(p.attrs, p.type)} %{p.name}"
            for p in self.kernel.params
        ]
        sub = (
            f" !dbg !{self._debug.subprogram_id}"
            if self._debug is not None and self._debug.has_locations
            else ""
        )
        out.append(
            f"define amdgpu_kernel void @{self.kernel.name}"
            f"({', '.join(params)}) #0{sub} {{"
        )

        for blk in self._blocks:
            out.append(f"{blk.label}:")
            out.extend(blk.lines)

        out.append("}")
        out.append("")
        max_wg = self.kernel.max_workgroup_size
        # LLVM discards inverted ranges, losing the declared resource limit.
        min_wg = min(self._backend.arch.wave_size, max_wg)
        attr_parts = [
            '"uniform-work-group-size"="true"',
            f'"amdgpu-flat-work-group-size"="{min_wg},{max_wg}"',
        ]
        scheduler_strategy = codegen_policy_for_kernel(self.kernel).scheduler_strategy
        if scheduler_strategy is not None:
            attr_parts.append(f'"amdgpu-sched-strategy"="{scheduler_strategy}"')
        # Optional explicit waves-per-EU occupancy hint, the AMDGPU
        # equivalent of CUDA's ``__launch_bounds__(NUM_THREADS, MIN_BLOCKS_PER_SM)``.
        # The AMDGPU backend reads this to size the register file
        # allocation per workgroup so we hit the target occupancy.
        waves_per_eu = self.kernel.attrs.get("waves_per_eu")
        if waves_per_eu is not None:
            lo, hi = (
                waves_per_eu
                if isinstance(waves_per_eu, (tuple, list))
                else (waves_per_eu, waves_per_eu)
            )
            attr_parts.append(f'"amdgpu-waves-per-eu"="{int(lo)},{int(hi)}"')
        agpr_alloc = self.kernel.attrs.get("agpr_alloc")
        if agpr_alloc is not None:
            attr_parts.append(f'"amdgpu-agpr-alloc"="{_format_agpr_alloc(agpr_alloc)}"')
        # gfx1250 workgroup-cluster shape. The backend copies it to the
        # code-object ``.cluster_dims`` metadata without range checks, so it
        # is validated here; the launch must pass the same shape.
        cluster_dims = self.kernel.attrs.get("cluster_dims")
        if cluster_dims is not None:
            self._require_llvm23_target_fact(
                "cluster_dims", _OpTargetFact.CLUSTER_LAUNCH
            )
            cx, cy, cz = check_cluster_dims(cluster_dims)
            attr_parts.append(f'"amdgpu-cluster-dims"="{cx},{cy},{cz}"')
        out.append(
            "attributes #0 = { " + " ".join(attr_parts) + " norecurse nounwind }"
        )
        out.append("")
        # Empty metadata node referenced by f32 ``atomicrmw fadd`` to opt
        # into the native hardware FP atomic (see
        # ``_op_memref_global_atomic_add``).
        if self._needs_fp_atomic_md:
            out.append("!1 = !{}")
            out.append("")
        if self._needs_av_scope_md:
            out.append('!3 = !{!"agent"}')
            out.append("")
        if self._needs_nontemporal_md:
            out.append("!5 = !{i32 1}")
            out.append("")
        if self._lds_aa_used:
            out.extend(self._lds_aa_render())
            out.append("")
        if self._debug is not None:
            out.extend(self._debug.render())
        return "\n".join(out)


def _format_agpr_alloc(value: object) -> str:
    """Format a kernel ``agpr_alloc`` attr for LLVM's AMDGPU backend."""

    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "none":
            raise ValueError("agpr_alloc string must be 'min,max', not empty/'none'")
        parts = text.split(",")
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        parts = [value[0], value[1]]
    else:
        raise ValueError("agpr_alloc must be a (min, max) pair or 'min,max' string")

    try:
        lo, hi = (int(parts[0]), int(parts[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("agpr_alloc must contain two unsigned integers") from exc
    if lo < 0 or hi < 0:
        raise ValueError("agpr_alloc values must be unsigned")
    if lo > hi:
        raise ValueError("agpr_alloc min must be <= max")
    return f"{lo},{hi}"


def _param_attrs(attrs: Dict[str, object], t: Type) -> str:
    out: List[str] = []
    if attrs.get("inreg"):
        # Python engine only (ir.PYTHON_ONLY_PARAM_ATTRS): kernarg preload into
        # user SGPRs on gfx940/gfx950 (the code object keeps a fallback prologue
        # for firmware without preload)
        out.append("inreg")
    if not isinstance(t, PtrType):
        return (" " + " ".join(out)) if out else ""
    if attrs.get("noalias"):
        out.append("noalias")
    if attrs.get("readonly"):
        out.append("readonly")
    if attrs.get("writeonly"):
        out.append("writeonly")
    if attrs.get("nocapture", True):
        out.append("nocapture")
    if attrs.get("nonnull"):
        out.append("nonnull")
    if "align" in attrs and attrs["align"] is not None:
        out.append(f"align {int(attrs['align'])}")
    if "dereferenceable" in attrs and attrs["dereferenceable"] is not None:
        out.append(f"dereferenceable({int(attrs['dereferenceable'])})")
    return (" " + " ".join(out)) if out else ""


def _encode_waitcnt_gfx9_10(vmcnt: int, expcnt: int, lgkmcnt: int) -> int:
    """Encode an AMDGPU ``s_waitcnt`` immediate for gfx9/gfx10-style ISAs.

    The gfx9/gfx10 encoding is not just a 4-bit VMCNT. LLVM's
    ``AMDGPUBaseInfo::encodeWaitcnt`` splits VMCNT across low bits
    ``[3:0]`` and high bits ``[15:14]`` for major versions 9 and 10.
    gfx950 uses that layout, and its VMCNT is 6 bits wide. If we mask
    ``vmcnt=16`` with ``0xf`` it becomes ``vmcnt(0)``, turning the 2D
    attention kernel's intended "leave next K in flight" partial wait
    into a full VMEM drain.

    ``-1`` means "no wait" and is encoded as the architectural maximum
    for each counter. Explicit values are clamped to the maximum instead
    of wrapping to zero; wrapping ``lgkmcnt=16`` to ``lgkmcnt(0)`` has
    the same full-drain bug for async global-to-LDS traffic.
    """

    vm_b = 0x3F if vmcnt < 0 else min(max(vmcnt, 0), 0x3F)
    ec_b = 0x7 if expcnt < 0 else min(max(expcnt, 0), 0x7)
    lk_b = 0xF if lgkmcnt < 0 else min(max(lgkmcnt, 0), 0xF)
    vm_lo = vm_b & 0xF
    vm_hi = (vm_b >> 4) & 0x3
    return vm_lo | (ec_b << 4) | (lk_b << 8) | (vm_hi << 14)


def _encode_waitcnt_gfx11(vmcnt: int, expcnt: int, lgkmcnt: int) -> int:
    """Encode an AMDGPU ``s_waitcnt`` immediate for the RDNA3 (gfx11) ISA.

    The gfx11 ``s_waitcnt`` field layout is *different* from the gfx9/gfx10
    split that :func:`_encode_waitcnt_gfx9_10` produces. It was determined
    empirically on a gfx1151 (Strix Halo) node by assembling each counter
    in isolation with the ROCm 7.0.2 ``llvm-mc --show-encoding`` (LLVM's
    own AMDGPU ``encodeWaitcnt``); the encoded 16-bit immediates were:

    .. code-block:: text

        s_waitcnt vmcnt(0)              -> 0x03F7   (= max with vmcnt cleared)
        s_waitcnt vmcnt(1)              -> 0x07F7
        s_waitcnt lgkmcnt(0)           -> 0xFC07
        s_waitcnt lgkmcnt(1)           -> 0xFC17
        s_waitcnt expcnt(0)            -> 0xFFF0
        s_waitcnt expcnt(1)            -> 0xFFF1
        s_waitcnt vmcnt(0) lgkmcnt(0)  -> 0x0007   (expcnt left at max 7)
        s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0) -> 0x0000
        all-max                        -> 0xFFF7

    which decodes to the contiguous fields:

    * ``expcnt``  -> bits ``[2:0]``  (3 bits, max 7)
    * ``lgkmcnt`` -> bits ``[9:4]``  (6 bits, max 63)
    * ``vmcnt``   -> bits ``[15:10]`` (6 bits, max 63)

    Unlike gfx9/10, gfx11 has no split VMCNT and a 6-bit (not 4-bit)
    LGKMCNT. ``-1`` means "no wait" and is encoded as the architectural
    maximum for each counter; explicit values clamp to the field maximum
    rather than wrapping (wrapping ``lgkmcnt`` would silently turn a
    partial wait into a full LDS/scalar drain and corrupt LDS-ordered
    reductions).
    """

    vm_b = 0x3F if vmcnt < 0 else min(max(vmcnt, 0), 0x3F)
    ec_b = 0x7 if expcnt < 0 else min(max(expcnt, 0), 0x7)
    lk_b = 0x3F if lgkmcnt < 0 else min(max(lgkmcnt, 0), 0x3F)
    return (ec_b & 0x7) | ((lk_b & 0x3F) << 4) | ((vm_b & 0x3F) << 10)


# arith.cmp / vector.cmp predicate -> (signed icmp predicate, unsigned one).
_ICMP_PREDICATES = {
    # "ult" is the explicit unsigned compare: unsigned whatever the type.
    "ult": ("ult", "ult"),
    "lt": ("slt", "ult"),
    "le": ("sle", "ule"),
    "gt": ("sgt", "ugt"),
    "ge": ("sge", "uge"),
    "eq": ("eq", "eq"),
    "ne": ("ne", "ne"),
}


def _icmp_predicate(pred: str, t: Type) -> str:
    """The icmp predicate for ``pred`` on operands of type ``t``: ordered
    compares of unsigned integers are unsigned."""
    signed, unsigned = _ICMP_PREDICATES[pred]
    return unsigned if _is_unsigned(t) else signed


def _fp64_hex(x: float) -> str:
    # LLVM textual IR spells `double` hex constants as the raw IEEE-754 bits.
    import struct

    bits = struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return f"0x{bits:016X}"


def _fp32_hex(x: float) -> str:
    import struct

    # LLVM textual IR spells `float` hex constants as a 64-bit hex encoding of
    # the exact double value of the rounded fp32 constant. Clang emits e.g.
    # `1.4426950408889634f` as `0x3FF7154760000000` (not the full double
    # precision source literal).
    rounded = struct.unpack("<f", struct.pack("<f", float(x)))[0]
    bits = struct.unpack("<Q", struct.pack("<d", rounded))[0]
    return f"0x{bits:016X}"


def _fp16_hex(x: float) -> str:
    # LLVM IR accepts fp16 constants as `half 0xH<4 hex digits>`. We use
    # a numerically-correct rounding via the struct module.
    import struct

    bits = struct.unpack("<H", struct.pack("<e", float(x)))[0]
    return f"0xH{bits:04X}"


def _lower_kernel_to_llvm_python(
    kernel: KernelDef,
    *,
    llvm_flavor: Optional[str] = None,
    arch: Optional[str] = None,
) -> str:
    """Native Python lowering of a built ``KernelDef`` to AMDGPU LLVM IR text.

    This is the historical body of :func:`lower_kernel_to_llvm`; it is kept
    as a separate, always-available entry point so that the backend dispatch
    wrapper (and the ``"both"`` differential oracle) can reach the Python
    engine unconditionally regardless of the resolved default backend.
    """
    lowerer = _Lowerer(kernel, llvm_flavor=llvm_flavor, arch=arch)
    lowerer._collect_smem(kernel.body)
    lowerer._compute_smem_layout()
    lowerer._collect_index_facts()
    lowerer.lower_region(kernel.body)
    return lowerer.finalize()


def lower_kernel_to_llvm(
    kernel: KernelDef,
    *,
    llvm_flavor: Optional[str] = None,
    arch: Optional[str] = None,
) -> str:
    """Return the AMDGPU LLVM IR text for the given kernel.

    ``llvm_flavor`` overrides the autodetected default (one of
    :data:`LLVM_FLAVOR_LLVM20` / :data:`LLVM_FLAVOR_LLVM22` /
    :data:`LLVM_FLAVOR_LLVM23` / :data:`LLVM_FLAVOR_LLVM24`). Useful for tests
    that want to pin a
    specific flavor regardless of the host ROCm install.

    ``arch`` selects the ISA backend (e.g. ``"gfx942"``, ``"gfx950"``) that
    owns the datalayout, triple, and waitcnt encoding. It is required: there
    is no default target, and omitting it raises.

    Backend dispatch: this is the single chokepoint every Python-authored
    kernel funnels through. The active backend is resolved (explicit env
    ``ROCKE_BACKEND`` -> default) by :func:`rocke.core.backend.resolve_backend`:

      - ``"python"`` lowers natively (the historical, byte-identical path);
      - ``"cpp"`` serializes the kernel and lowers it through the C++ engine
        (``rocke_engine.lower_serialized_ir``), which is byte-identical to the
        native lowerer for every supported family;
      - ``"both"`` runs both and asserts byte-equality, returning the Python
        result (the differential oracle).

    The cpp / both paths are family-agnostic: they go through the serialized
    ``ck.dsl.ir/v1`` artifact, so no per-family C builder or spec object is
    needed -- any kernel the Python front end can build is lowerable. If the
    C++ engine is unavailable or rejects the IR, the dispatch records the
    reason and falls back to the native lowerer so the result is always
    well-defined (see :func:`rocke.core.backend.lower_kernel_via_backend`).
    """
    from .backend import lower_kernel_via_backend

    # Validated before dispatch, not only in the Python lowerer's constructor:
    # that constructor runs on the Python path alone, so with the C++ engine
    # (the default) the same call raised under ROCKE_BACKEND=python and
    # silently guessed a target otherwise. A requirement enforced on one of two
    # backends is not a requirement.
    if arch is None:
        raise ValueError(
            "lowering requires an explicit gfx target; "
            "pass arch=... (there is no default)"
        )
    return lower_kernel_via_backend(
        kernel,
        llvm_flavor=llvm_flavor,
        arch=arch,
        python_lower=_lower_kernel_to_llvm_python,
    )
