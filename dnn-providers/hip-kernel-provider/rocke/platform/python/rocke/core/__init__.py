# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Core IR primitives + lowering passes.

`rocke.core` is the foundation of the DSL: every higher-level helper
(``rocke.helpers``, ``rocke.instances``) builds on the SSA `IRBuilder`
defined here, and every kernel emitted by this DSL is lowered via the
passes in this package.

Modules:

  - ``dtypes``     : target-independent dtype names and alias normalization.
  - ``facts``      : `stated_facts_of(value)`, the facts a kernel parameter's
                     declaration or a range marker states for a Value.
  - ``intexpr``    : the integer-expression tree, its evaluator
                     (`eval_intexpr`) and the host-bound constructors
                     (`sum_of`, `product_of`, `quotient_of`, `difference_of`).
  - ``ir``         : `IRBuilder`, `KernelDef`, `Value`, `Op`, `Region`,
                     plus type system (`F16`, `F32`, `I32`, `I64`,
                     `VectorType`, `PtrType`, `SmemType`).
  - ``param_facts``: the facts a kernel parameter's declaration may state
                     (`FACT_WORDS`, `FACT_INT_TYPES`,
                     `int_type_limits`), their rules
                     (`declaration_errors`) and their resolved intervals.
  - ``ir_print``   : MLIR-style textual dump (`print_ir(kernel)`); human-only.
  - ``value_sources``: who can see a Value and whether an unchecked load reaches
                     it, the two walks `IRBuilder.gpu_checked_value` refuses by.
  - ``ir_serialize``: round-trippable ``ck.dsl.ir/v1`` machine format
                     (`serialize` / `parse`) with explicit SSA ids, plus
                     `canonicalize` / `canonical_equal` for semantic diff.
  - ``verify``     : LLVM-`verify`-style well-formedness pass
                     (`verify(kernel) -> list[Diagnostic]`).
  - ``lower_llvm`` : `lower_kernel_to_llvm(kernel, *, arch) -> str` AMDGPU LLVM IR
                     -- the production path, comgr-friendly.
  - ``ir_golden``  : `check_golden(path, run)` all-flavor comparator for
                     flavor-keyed IR sha256 golden fixtures, and the shared
                     writer / CLI (`write_golden_shards`, `golden_main`).
  - ``backend``    : python/cpp/both lowering selection
                     (`lower_universal_gemm`, `lower_family`, `import_engine`,
                     `lower_kernel_python`, `lower_kernel_python_ll_ir`, `name_of`, `GemmLowerResult`,
                     `Backend*` errors).
  - ``native_engine``: the C++ engine's shared library over its C ABI
                     (`lower_serialized_ir`, `lower_serialized_ir_to_hip`,
                     `native_lowering_available`), through ctypes.
  - ``lower_hip``  : `lower_kernel_to_hip(kernel) -> str` raw HIP C++
                     that mirrors the SSA IR one-to-one (compiles via
                     amdclang++; useful for IR inspection and ISA diffs).
  - ``lower_cktile``: `lower_spec_to_cktile(spec) -> str` CK Tile-shaped
                     C++ source that composes the same templates
                     (``GemmKernel<TilePartitioner, GemmPipeline,
                     GemmEpilogue>``, ``GroupedConvolutionForwardKernel<...>``)
                     a hand-written CK Tile kernel uses. Operates on the
                     instance-level spec (e.g. :class:`UniversalGemmSpec`),
                     not the post-IR ``KernelDef``.

The top-level package re-exports the most commonly-used names; this
module exists so the layering is explicit.
"""

from __future__ import annotations

from .codegen_policy import (
    CodegenPolicy,
    SchedulerStrategy,
    apply_codegen_policy,
    codegen_policy_for_kernel,
)
from .dtypes import DTypeCategory, DTypeInfo, dtype_info, normalize_dtype
from .ir import (
    BF16,
    F16,
    F32,
    F64,
    FP8E4M3,
    FP4E2M1,
    FP6E2M3,
    FP6E3M2,
    E8M0,
    E5M3,
    dtype_to_ir_type,
    I1,
    I4,
    U4,
    U8,
    I8,
    I32,
    I64,
    TF32,
    IRBuilder,
    KernelDef,
    Op,
    PtrType,
    Region,
    SmemType,
    Type,
    Value,
    VectorType,
)
from .backend import (
    BackendCoverageGap,
    BackendError,
    BackendMismatch,
    GemmLowerResult,
    import_engine,
    lower_family,
    lower_kernel_python,
    lower_kernel_python_ll_ir,
    lower_universal_gemm,
    name_of,
    resolve_backend,
)
from .facts import StatedFacts, stated_facts_of
from .ir_print import print_ir
from .ir_serialize import (
    canonical_equal,
    canonicalize,
    parse,
    serialize,
)
from .lower_cktile import (
    lower_implicit_gemm_conv_to_cktile,
    lower_spec_to_cktile,
    lower_universal_gemm_to_cktile,
)
from .lower_hip import lower_kernel_to_hip
from .lower_llvm import lower_kernel_to_llvm
from .passes import (
    PassStats,
    canonicalize_region,
    eliminate_dead_pure_ops,
    optimize_kernel,
)
from .verify import Diagnostic, verify, verify_or_raise

__all__ = [
    "normalize_dtype",
    "DTypeCategory",
    "DTypeInfo",
    "dtype_info",
    "dtype_to_ir_type",
    "FP4E2M1",
    "FP6E2M3",
    "FP6E3M2",
    "E8M0",
    "E5M3",
    "CodegenPolicy",
    "SchedulerStrategy",
    "apply_codegen_policy",
    "codegen_policy_for_kernel",
    "BF16",
    "F16",
    "F32",
    "F64",
    "FP8E4M3",
    "I1",
    "I4",
    "U4",
    "U8",
    "I8",
    "I32",
    "I64",
    "TF32",
    "IRBuilder",
    "KernelDef",
    "Op",
    "PtrType",
    "Region",
    "SmemType",
    "Type",
    "Value",
    "VectorType",
    "BackendCoverageGap",
    "BackendError",
    "BackendMismatch",
    "GemmLowerResult",
    "import_engine",
    "lower_family",
    "lower_kernel_python",
    "lower_kernel_python_ll_ir",
    "lower_universal_gemm",
    "name_of",
    "resolve_backend",
    "print_ir",
    "StatedFacts",
    "stated_facts_of",
    "serialize",
    "parse",
    "canonicalize",
    "canonical_equal",
    "Diagnostic",
    "verify",
    "verify_or_raise",
    "lower_implicit_gemm_conv_to_cktile",
    "lower_kernel_to_hip",
    "lower_kernel_to_llvm",
    "lower_spec_to_cktile",
    "lower_universal_gemm_to_cktile",
    "PassStats",
    "canonicalize_region",
    "eliminate_dead_pure_ops",
    "optimize_kernel",
]
