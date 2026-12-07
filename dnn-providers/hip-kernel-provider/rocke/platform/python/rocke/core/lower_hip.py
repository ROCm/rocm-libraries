# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Lower CK DSL IR to a HIP `__global__` kernel body.

This walks the IR tree and emits C++ statements per operation. It is
deliberately *not* an f-string template: each statement maps from a
specific IR op kind and its operands. New ops require explicit handler
entries here.

The lowering target is a HIP function whose signature is built from the
IR's `KernelDef.params`. Body locals are named after IR SSA values
(stripping the leading `%`).
"""

from __future__ import annotations

import math
from typing import List, Optional

from .arch.target import integer_mma_op_ids
from .arch.wmma_scale import gfx1250_scaled_wmma
from .dtypes import dtype_info
from .ir import (
    buffer_rsrc_word3,
    BF16,
    F16,
    I64,
    F32,
    I1,
    I16,
    I32,
    _FENCE_ORDERINGS,
    _FENCE_SCOPES,
    _FLAG_STORE_ORDERINGS,
    _ORPHAN_YIELD_ERROR,
    _FLAG_WAIT_ORDERINGS,
    F64,
    _fcmp_error,
    _int_add_wrap_error,
    _int_cmp_error,
    _operand_rules_error,
    _scf_for_error,
    _scf_if_error,
    _vector_cmp_error,
    KernelDef,
    Op,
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
    _ldexp_op_error,
    _smem_store_vN_op_error,
    _smem_store_vN_f32_op_error,
    _refuse_non_u8_source,
    _refuse_unsigned_operands,
    _sync_attr,
    _type_name_message,
    _trap_op_error,
    claimed_align,
    dpp_ctrl_attr,
    element_type,
    dpp_xor_ctrl,
    gpu_check_word_symbol,
    named_mma_op_id,
    require_streaming_arch,
)
from .mfma import validate_mfma
from .wmma import validate_scaled_wmma_sources, validate_unscaled_wmma
from .isa.backend import backend_for
from .mma_operand import (
    MmaOperandRole,
    mma_operand_needs_reinterpret,
    mma_operand_value,
)
from .tf32 import TF32_MMA, tf32_op_error

# No packed-only type has an entry: core/ir.py _refuse_packed_only_value
# keeps its values out of the IR.
_HIP_TYPE = {
    "i1": "bool",
    "i8": "int8_t",
    "u8": "uint8_t",
    "i16": "int16_t",
    "i32": "int",
    "tf32": "int",
    "i64": "int64_t",
    "f16": "fp16",
    "bf16": "bf16",
    "f32": "float",
    "f64": "double",
    "fp8e4m3": "fp8e4m3",
    "bf8e5m2": "bf8e5m2",
}


def _escape_hip_asm_string(text: str) -> str:
    """Preserve assembly bytes inside a C++ string literal, not an LLVM literal."""
    escapes = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}
    return "".join(
        escapes.get(
            char, f"\\{ord(char):03o}" if ord(char) < 32 or ord(char) == 127 else char
        )
        for char in text
    )


_HIP_ASM_OUTPUT_CONSTRAINTS = ("=v", "=s", "=a", "=&v", "=&s", "=&a")
_HIP_ASM_INPUT_CONSTRAINTS = ("v", "s", "a", "i", "n", "0")
_HIP_ASM_CLOBBERS = ("memory", "m0", "scc", "vcc", "exec")


def _hip_asm_constraint_error(entry: str) -> ValueError:
    return ValueError(
        "HIP inline asm constraint failed - "
        f'constraint="{_escape_hip_asm_string(entry)}", '
        "expected a supported output, input, tie, or clobber"
    )


def _parse_hip_asm_constraints(
    op: Op, raw: str
) -> tuple[list[str], list[str], list[str]]:
    """Partition ``raw``, ``op``'s constraints string, into the supported LLVM
    constraint subset without discarding entries.

    Outputs precede inputs, which precede clobbers. Read/write outputs and
    alternatives need a separate lowering; do not emit them as uninitialized
    GCC outputs. Numeric ties currently refer to the sole supported output.
    """
    parts = [entry.strip(" \t\r\n\v\f") for entry in raw.split(",")]
    if op.results and not any(parts):
        raise ValueError("HIP inline asm requires an output constraint")
    if len(parts) == 1 and not parts[0]:
        parts = []
    outputs: list[str] = []
    inputs: list[str] = []
    clobbers: list[str] = []
    for entry in parts:
        if not entry:
            raise _hip_asm_constraint_error(entry)
        if entry.startswith("="):
            if inputs or clobbers or entry not in _HIP_ASM_OUTPUT_CONSTRAINTS:
                raise _hip_asm_constraint_error(entry)
            outputs.append(entry)
        elif entry.startswith("~"):
            if not entry.startswith("~{") or not entry.endswith("}"):
                raise _hip_asm_constraint_error(entry)
            name = entry[2:-1]
            if name not in _HIP_ASM_CLOBBERS:
                raise _hip_asm_constraint_error(entry)
            if name not in clobbers:
                clobbers.append(name)
        else:
            if clobbers or entry not in _HIP_ASM_INPUT_CONSTRAINTS:
                raise _hip_asm_constraint_error(entry)
            if entry == "0" and (len(outputs) != 1 or entry in inputs):
                raise _hip_asm_constraint_error(entry)
            inputs.append(entry)
    if op.results and not outputs:
        raise ValueError("HIP inline asm requires an output constraint")
    if len(outputs) != len(op.results):
        raise ValueError(
            "HIP inline asm outputs failed - "
            f"constraints={len(outputs)}, expected results={len(op.results)}"
        )
    if len(inputs) != len(op.operands):
        raise ValueError(
            "HIP inline asm inputs failed - "
            f"constraints={len(inputs)}, expected operands={len(op.operands)}"
        )
    return outputs, inputs, clobbers


def _hip_scalar_type(type_name: str) -> str:
    """Return the HIP scalar spelling of the IR type named ``type_name``, or refuse it.

    Every handler that needs a scalar spelling asks here, and
    :func:`_type_to_hip` sends here every type it does not compose itself, so
    one message refuses them all (only the ``scf.for`` iter-arg declarations
    fall back to ``auto``). A type with no HIP spelling -- a logical sub-byte
    type such as ``i4`` whose values travel packed, or a vector of an unmapped
    element -- is refused with the HIP twin of the LLVM lowering's ``no LLVM
    mapping for type <name>``.
    """
    try:
        return _HIP_TYPE[type_name]
    except KeyError:
        raise NotImplementedError(f"no HIP mapping for type {type_name}") from None


_HIP_UNSIGNED_INT_TYPE = {
    "i1": "bool",
    "i8": "uint8_t",
    "u8": "uint8_t",
    "i16": "uint16_t",
    "i32": "uint32_t",
    "i64": "uint64_t",
}


def _hip_unsigned_int_type(op_name: str, type_name: str) -> str:
    """Return the unsigned HIP type of the width of ``type_name``, or refuse it.

    ``type_name`` is the element type of ``op_name``'s operand: the operand's
    own type for a scalar op, its lane type for a vector op. Every handler
    that reads an integer through the unsigned type of its own width asks
    here, so an element type that is not an integer is refused with one
    message wherever it is met (the C++ engine's twin is
    ``rocke_h_require_unsigned_int_type``). The ``nuw`` add and the ``ult``
    compare check their IR rule first (``_int_add_wrap_error``,
    ``_int_cmp_error``: i32 or i64 operands), so for them this lookup
    cannot fail. ``arith.zext`` reads the table itself: its vector source is
    valid IR that the HIP lowering has not implemented, and it refuses it as
    such.
    """
    try:
        return _HIP_UNSIGNED_INT_TYPE[type_name]
    except KeyError:
        raise TypeError(
            _type_name_message(
                f"HIP lowering of {op_name}",
                "element type",
                type_name,
                f"an integer type, one of {tuple(_HIP_UNSIGNED_INT_TYPE)}",
            )
        ) from None


def _type_to_hip(t) -> str:
    if isinstance(t, PtrType):
        if t.space in ("global", "lds"):
            return f"{_type_to_hip(t.pointee)}*"
    if isinstance(t, VectorType):
        # Naming convention matches the prologue's typedefs:
        # ``f16xN``, ``bf16xN``, ``f32xN``, ``i32xN``, ``i8xN`` for N>=1.
        # No packed-only type has an entry: core/ir.py _refuse_packed_only_value
        # keeps its values out of the IR.
        elem = t.elem.name
        if elem == "f16":
            return f"f16x{t.count}"
        if elem == "bf16":
            return f"bf16x{t.count}"
        if elem == "f32":
            return f"f32x{t.count}"
        if elem == "f64":
            return f"f64x{t.count}"
        if elem == "i64":
            return f"i64x{t.count}"
        if elem in ("i32", "tf32"):
            return f"i32x{t.count}"
        if elem == "i16":
            return f"i16x{t.count}"
        if elem == "i8":
            return f"i8x{t.count}"
        if elem == "fp8e4m3":
            return f"i8x{t.count}"  # fp8e4m3 is stored as bytes
        if elem == "bf8e5m2":
            return f"i8x{t.count}"  # bf8e5m2 is stored as bytes
        if elem == "i1":
            # i1 vectors materialise per-element predicates; lower as
            # ``boolxN`` from the prologue. The AMDGPU backend folds
            # these into VCC / s_mov_b64 mask ops the same way the
            # direct LLVM IR path does.
            return f"boolx{t.count}"
    if isinstance(t, SmemType):
        # smem allocations expand into __shared__ arrays at the top of
        # the kernel; the value at the use site is a typed pointer-ish.
        return f"{_type_to_hip(t.elem)}*"
    return _hip_scalar_type(t.name)


# Compilable-HIP prologue. Pasted at the top of every lowered source so
# the typedefs the handlers reference (``fp16``, ``bf16``, ``fNxM``)
# resolve, and the AMDGCN builtins we emit (``__builtin_amdgcn_*``,
# ``__hexp2f``, etc.) are available. The prologue is plain C++ that
# any modern hipcc / amdclang understands; no <hip/hip_runtime.h>
# dependency beyond what hipcc auto-injects for ``__global__`` kernels.
HIP_PROLOGUE = """\
// === rocke lower_hip prologue (auto-generated) ===
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

using fp16 = _Float16;
#if defined(__BF16__) || defined(__bfloat16)
using bf16 = __bf16;
#else
using bf16 = __bf16;
#endif
using fp8e4m3 = signed char; // raw byte storage; converted via amdgcn intrinsics
using bf8e5m2 = signed char; // raw byte storage; e5m2 variant (different cvt intrinsic)

// AMDGPU vector typedefs via Clang's ext_vector_type. Names match the
// fNxM convention used throughout the handlers below.
#define _ROCKE_VEC(elem_t, name, n) \\
 using name##n = elem_t __attribute__((ext_vector_type(n)))
_ROCKE_VEC(fp16, f16x, 1); _ROCKE_VEC(fp16, f16x, 2); _ROCKE_VEC(fp16, f16x, 4);
_ROCKE_VEC(fp16, f16x, 8); _ROCKE_VEC(fp16, f16x, 16);
_ROCKE_VEC(bf16, bf16x, 1); _ROCKE_VEC(bf16, bf16x, 2); _ROCKE_VEC(bf16, bf16x, 4);
_ROCKE_VEC(bf16, bf16x, 8); _ROCKE_VEC(bf16, bf16x, 16);
_ROCKE_VEC(float, f32x, 1); _ROCKE_VEC(float, f32x, 2); _ROCKE_VEC(float, f32x, 4);
_ROCKE_VEC(float, f32x, 8); _ROCKE_VEC(float, f32x, 16);
_ROCKE_VEC(double, f64x, 1); _ROCKE_VEC(double, f64x, 2); _ROCKE_VEC(double, f64x, 4);
_ROCKE_VEC(int, i32x, 1); _ROCKE_VEC(int, i32x, 2); _ROCKE_VEC(int, i32x, 3);
_ROCKE_VEC(int, i32x, 4); _ROCKE_VEC(int, i32x, 8); _ROCKE_VEC(int, i32x, 16);
_ROCKE_VEC(int16_t, i16x, 1); _ROCKE_VEC(int16_t, i16x, 2);
_ROCKE_VEC(int16_t, i16x, 4); _ROCKE_VEC(int16_t, i16x, 8);
_ROCKE_VEC(int8_t, i8x, 1); _ROCKE_VEC(int8_t, i8x, 2);
_ROCKE_VEC(int8_t, i8x, 4); _ROCKE_VEC(int8_t, i8x, 8); _ROCKE_VEC(int8_t, i8x, 16);
_ROCKE_VEC(int8_t, i8x, 32); _ROCKE_VEC(int8_t, i8x, 48); _ROCKE_VEC(int8_t, i8x, 64);
_ROCKE_VEC(bool, boolx, 2); _ROCKE_VEC(bool, boolx, 4); _ROCKE_VEC(bool, boolx, 8);
_ROCKE_VEC(bool, boolx, 16);
#undef _ROCKE_VEC

// Buffer-resource descriptor opaque type. ``__builtin_amdgcn_make_buffer_rsrc``
// returns this; the ``_ptr_`` family of buffer-load / store builtins takes
// it as the first argument. Although the IR uses ``<4 x i32>`` to model the
// 128-bit descriptor, at the C++ level we use the opaque builtin type so
// type checking lines up with the intrinsics.
using rsrc_t = __amdgpu_buffer_rsrc_t;

// LLVM intrinsics that clang 20 does NOT expose as ``__builtin_amdgcn_*``
// builtins (or whose builtins reject the size values we need). We declare
// them as ``__device__ extern "C"`` with an ``__asm`` mangling that names
// the LLVM intrinsic directly; clang lowers the call through the AMDGPU
// backend the same way it would the missing builtin. The ``__device__``
// attribute is required so HIP allows the call from a ``__global__``
// kernel context.
typedef short i16x4_raw __attribute__((ext_vector_type(4)));
__device__ extern "C" i16x4_raw _llvm_amdgcn_ds_read_tr16_b64(
 const __attribute__((address_space(3))) void*)
 __asm("llvm.amdgcn.ds.read.tr16.b64");
// ``__builtin_amdgcn_raw_ptr_buffer_load_lds`` restricts the size arg to
// {1, 2, 4} bytes; the LLVM intrinsic itself accepts {1, 2, 4, 12, 16},
// which is what async-DMA pipelines (compv4 / split-KV attention) need.
// Calling the intrinsic directly bypasses the builtin's validation.
__device__ extern "C" void _llvm_amdgcn_raw_ptr_buffer_load_lds(
 __amdgpu_buffer_rsrc_t,
 __attribute__((address_space(3))) void*,
 int /*size_bytes*/,
 int /*voffset*/,
 int /*soffset*/,
 int /*offset_imm*/,
 int /*aux_imm*/)
 __asm("llvm.amdgcn.raw.ptr.buffer.load.lds");
"""


def _name(v: Value) -> str:
    return v.name[1:] if v.name.startswith("%") else v.name


# Vector-load/store element type -> ext_vector_type prefix (see the _ROCKE_VEC
# typedefs in the prologue). fp8/bf8 share the i8 byte-storage view.
_VEC_PREFIX = {
    "f16": "f16x",
    "bf16": "bf16x",
    "f32": "f32x",
    "f64": "f64x",
    "i64": "i64x",
    "i32": "i32x",
    "tf32": "i32x",
    "i16": "i16x",
    "i8": "i8x",
    "fp8e4m3": "i8x",
    "bf8e5m2": "i8x",
}


# One buffer access per width in bytes (core/ir.py _BUFFER_ACCESS_BYTES): the
# raw buffer builtin's suffix and the integer type it loads or stores.
_HIP_BUFFER_ACCESS = {
    1: ("_b8", "unsigned char"),
    2: ("_b16", "unsigned short"),
    4: ("_b32", "int"),
    8: ("_b64", "i32x2"),
    16: ("_b128", "i32x4"),
}


def _nontemporal(op: Op) -> bool:
    """The op's ``nontemporal`` attr; absent means False, non-bool is rejected."""
    nt = op.attrs.get("nontemporal", False)
    if not isinstance(nt, bool):
        raise ValueError(f"{op.name}: nontemporal attr must be a bool, got {nt!r}")
    return nt


def _vec_prefix(elem_name: str, op_desc: str) -> str:
    """Vector prefix for a vector load/store ``elem_type``. Validate rather than
    silently falling back to f16, which would reinterpret the bits of another
    type: an ``i32`` load viewed as ``f16x4`` then assigned to an ``i32x4``
    converts the values instead of moving them."""
    try:
        return _VEC_PREFIX[elem_name]
    except KeyError:
        raise NotImplementedError(
            f"{op_desc}: unsupported element type {elem_name!r} "
            f"(supported: {sorted(_VEC_PREFIX)})"
        ) from None


def _reject_f64(op: Op, tname: str) -> None:
    """Reject an f64 operand for an op that has no f64 lowering."""
    if tname == "f64":
        raise NotImplementedError(f"{op.name} does not support f64")


def _hip_float_literal(val: float, c_type: str, suffix: str) -> str:
    """Format a Python float as a C++ literal of type ``c_type``.

    Finite values are ``repr(val)`` (the shortest round-trip form) followed by
    ``suffix``. ``repr`` spells nan and the infinities ``nan`` / ``inf``, which
    are not C++, so those become the ``<math.h>`` macros cast to ``c_type``.
    """
    if math.isnan(val):
        return f"(({c_type})NAN)"
    if math.isinf(val):
        return f"(({c_type})-INFINITY)" if val < 0 else f"(({c_type})INFINITY)"
    return f"{val!r}{suffix}"


def _f32_literal(val: float) -> str:
    """Format a Python float for C++ float literal context (``f`` suffix)."""
    return _hip_float_literal(val, "float", "f")


def _f64_literal(val: float) -> str:
    """Format a Python float for C++ double literal context (no suffix)."""
    return _hip_float_literal(val, "double", "")


def _inline_asm_string_attr(op: Op, key: str) -> str:
    """String attr ``key`` of the tile.inline_asm ``op``.

    Raises ``KeyError`` when the op has no such attr and ``TypeError`` when it
    holds something other than a string.
    """
    if key not in op.attrs:
        raise KeyError(f"tile.inline_asm: missing '{key}' attr")
    value = op.attrs[key]
    if not isinstance(value, str):
        raise TypeError(f"HIP inline asm {key} must be a string")
    return value


def _encode_waitcnt_gfx9_10(vmcnt: int, expcnt: int, lgkmcnt: int) -> int:
    """Encode `s_waitcnt` for the gfx9/gfx10 layout used by gfx950.

    VMCNT is 6 bits split between bits [3:0] and [15:14]. EXPCNT is
    bits [6:4]. LGKMCNT is bits [11:8] on gfx950. This mirrors the
    LLVM lowerer and keeps the HIP debug printer from silently turning
    partial waits such as `vmcnt=16` into full waits.
    """

    vm_b = 0x3F if vmcnt < 0 else min(max(vmcnt, 0), 0x3F)
    ec_b = 0x7 if expcnt < 0 else min(max(expcnt, 0), 0x7)
    lk_b = 0xF if lgkmcnt < 0 else min(max(lgkmcnt, 0), 0xF)
    return (vm_b & 0xF) | (ec_b << 4) | (lk_b << 8) | (((vm_b >> 4) & 0x3) << 14)


def _encode_waitcnt_gfx11(vmcnt: int, expcnt: int, lgkmcnt: int) -> int:
    """Encode `s_waitcnt` for the RDNA3 (gfx11) layout used by gfx1151.

    The gfx11 ``s_waitcnt`` field layout differs from the gfx9/gfx10 split
    that :func:`_encode_waitcnt_gfx9_10` produces: the counters are
    contiguous, there is no split VMCNT, and LGKMCNT is 6 bits (not 4):

    * ``expcnt``  -> bits ``[2:0]``  (3 bits, max 7)
    * ``lgkmcnt`` -> bits ``[9:4]``  (6 bits, max 63)
    * ``vmcnt``   -> bits ``[15:10]`` (6 bits, max 63)

    This mirrors :func:`rocke.core.lower_llvm._encode_waitcnt_gfx11` (the
    layout was read off the ROCm AMDGPU assembler on a gfx1151 node). ``-1``
    means "no wait" and is encoded as the architectural maximum; explicit
    values clamp to the field maximum rather than wrapping, so a partial
    wait never silently becomes a full LDS/VMEM drain on wave32.
    """

    vm_b = 0x3F if vmcnt < 0 else min(max(vmcnt, 0), 0x3F)
    ec_b = 0x7 if expcnt < 0 else min(max(expcnt, 0), 0x7)
    lk_b = 0x3F if lgkmcnt < 0 else min(max(lgkmcnt, 0), 0x3F)
    return (ec_b & 0x7) | ((lk_b & 0x3F) << 4) | ((vm_b & 0x3F) << 10)


# Fence / flag-op scope and ordering spellings for the HIP atomic builtins.
_HIP_ATOMIC_ORDER = {
    "monotonic": "__ATOMIC_RELAXED",
    "acquire": "__ATOMIC_ACQUIRE",
    "release": "__ATOMIC_RELEASE",
    "acq_rel": "__ATOMIC_ACQ_REL",
    "seq_cst": "__ATOMIC_SEQ_CST",
}
_HIP_FENCE_SCOPE = {"workgroup": "workgroup", "agent": "agent", "system": ""}
_HIP_MEMORY_SCOPE = {
    "workgroup": "__HIP_MEMORY_SCOPE_WORKGROUP",
    "agent": "__HIP_MEMORY_SCOPE_AGENT",
    "system": "__HIP_MEMORY_SCOPE_SYSTEM",
}

# Default arch for the HIP path. gfx950 is the historical CDNA target whose
# emitted source is the byte-identical baseline; callers that don't pass an
# arch (e.g. the in-tree coverage tests) keep getting exactly that output.
_DEFAULT_HIP_ARCH = "gfx950"

# The gfx11 integer WMMA builtins, keyed by every op_id of their catalog rows
# (one per operand signedness, integer_mma_op_ids): the builtin and the number
# of i32 words in its A and B operands. Each row lowers through the same
# builtin; only the signedness bools, read from the row, differ.
_GFX11_INTEGER_WMMA = {
    row: (builtin, words)
    for signed, bits, builtin, words in (
        ("wmma_i32_16x16x16_iu8", 8, "__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32", 4),
        ("wmma_i32_16x16x16_iu4", 4, "__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32", 2),
    )
    for row in integer_mma_op_ids(signed, bits)
}


class _Lowerer:
    def __init__(self, kernel: KernelDef, *, arch: Optional[str] = None) -> None:
        self.kernel = kernel
        self.lines: List[str] = []
        self.smem_decls: List[str] = []
        # The GPU-check word's symbol once a tile.gpu_check_failed stores to it.
        self.gpu_check_word: str | None = None
        self._indent = 1
        self._smem_counter = 0
        # Resolve the architecture seam. The HIP path has no separate ISA
        # backend class (it emits ``__builtin_amdgcn_*`` directly), so the
        # ``ArchTarget`` hardware facts drive every arch-keyed decision:
        # the ``s_waitcnt`` encoding, whether the MMA family is MFMA (CDNA)
        # or WMMA (RDNA/wave32), and whether ``ds_read_*_tr_*`` is available.
        from .arch import ArchTarget

        # Only an omitted arch (``None``) takes the baseline default; an arch
        # that was passed but is empty/unknown is a caller bug, so surface it
        # rather than silently lowering for a different target. ``from_gfx``
        # raises on an unknown gfx string.
        if arch is not None and not arch.strip():
            raise ValueError(
                "arch must be a gfx target string (e.g. 'gfx950'), not "
                f"{arch!r}; pass None to use the {_DEFAULT_HIP_ARCH} baseline"
            )
        self.arch = ArchTarget.from_gfx(arch if arch is not None else _DEFAULT_HIP_ARCH)

    # -------------------- arch seam --------------------

    def _encode_waitcnt(self, vmcnt: int, expcnt: int, lgkmcnt: int) -> int:
        """Arch-aware ``s_waitcnt`` immediate.

        CDNA (gfx9/gfx10) uses the split-VMCNT layout; RDNA gfx11 (gfx1151)
        uses the contiguous layout. Selection keys off the resolved
        :class:`ArchTarget` ``target_family`` so CDNA output is unchanged. A
        target whose ISA backend has no monolithic ``s_waitcnt`` (gfx1250) is
        refused: clang cannot select the builtin there.
        """
        if not backend_for(self.arch).emits_legacy_s_waitcnt:
            raise NotImplementedError(
                f"s_waitcnt is not available on {self.arch.gfx}: the target "
                "replaced it with split wait counters, which the HIP lowering "
                "does not emit; lower through the LLVM path"
            )
        if self.arch.target_family in ("gfx11_rdna", "gfx12_rdna"):
            return _encode_waitcnt_gfx11(vmcnt, expcnt, lgkmcnt)
        return _encode_waitcnt_gfx9_10(vmcnt, expcnt, lgkmcnt)

    def _emit(self, text: str) -> None:
        self.lines.append(" " * self._indent + text)

    def _push_indent(self) -> None:
        self._indent += 1

    def _pop_indent(self) -> None:
        self._indent -= 1

    def lower_op(self, op: Op) -> None:
        error = tf32_op_error(op)
        if error:
            raise ValueError(error)
        named_op_id = named_mma_op_id(op.name)
        if named_op_id is not None:
            backend_for(self.arch).require_mma_available(named_op_id)
        operand_error = _operand_rules_error(op)
        if operand_error is not None:
            raise operand_error
        if op.name.startswith("tile.") and gfx1250_scaled_wmma(op.name) is not None:
            self._emit_wmma_gfx1250_scaled(op)
            return
        method = getattr(self, f"_op_{op.name.replace('.', '_')}", None)
        if method is None:
            raise NotImplementedError(f"no HIP lowering for op {op.name!r}")
        method(op)

    def lower_region(self, region: Region) -> None:
        for op in region.ops:
            self.lower_op(op)

    # -------------------- arith --------------------

    def _op_arith_constant(self, op: Op) -> None:
        res = op.result
        ity = op.attrs.get("ity", "i32")
        val = op.attrs["value"]
        cpp_t = _hip_scalar_type(ity)
        if ity in ("f16", "f32"):
            literal = _f32_literal(float(val))
            if ity == "f16":
                self._emit(f"{cpp_t} {_name(res)} = (fp16){literal};")
            else:
                self._emit(f"{cpp_t} {_name(res)} = {literal};")
        elif ity == "f64":
            self._emit(f"{cpp_t} {_name(res)} = {_f64_literal(float(val))};")
        else:
            self._emit(f"{cpp_t} {_name(res)} = {val};")

    def _op_arith_constant_vec(self, op: Op) -> None:
        res = op.result
        fill = op.attrs.get("fill", 0.0)
        if not isinstance(res.type, VectorType):
            raise NotImplementedError("constant_vec result must be a vector")
        count = res.type.count
        cpp_t = _type_to_hip(res.type)
        elem_name = res.type.elem.name
        if elem_name in ("f16", "bf16", "f32"):
            item = _f32_literal(float(fill))
        else:
            item = str(int(fill))
        items = ", ".join(item for _ in range(count))
        self._emit(f"{cpp_t} {_name(res)} = {{{items}}};")

    def _binary(self, op: Op, c_op: str) -> None:
        a, b = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {_name(a)} {c_op} {_name(b)};"
        )

    def _op_arith_add(self, op: Op) -> None:
        wrap_error = _int_add_wrap_error(op.attrs, op.operands[0].type.name)
        if wrap_error:
            raise ValueError(wrap_error)
        wrap = op.attrs.get("wrap", "nsw")
        if wrap == "nsw":
            self._binary(op, "+")
            return
        # Unsigned sum, cast back: a signed ``a + b`` that passes the signed
        # maximum is undefined behaviour in C++, which clang emits as ``nsw``.
        a, b = op.operands
        width = op.result.type.name
        unsigned = _hip_unsigned_int_type(op.name, width)
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = "
            f"(int{width[1:]}_t)(({unsigned}){_name(a)} + ({unsigned}){_name(b)});"
        )

    def _op_arith_assume_range(self, op: Op) -> None:
        # A range marker is a copy of its first operand.
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {_name(op.operands[0])};"
        )

    def _op_arith_sub(self, op: Op) -> None:
        self._binary(op, "-")

    def _op_arith_mul(self, op: Op) -> None:
        self._binary(op, "*")

    def _op_arith_div(self, op: Op) -> None:
        self._binary(op, "/")

    def _op_arith_mod(self, op: Op) -> None:
        self._binary(op, "%")

    def _op_arith_cmp(self, op: Op) -> None:
        a, b = op.operands
        refusal = _int_cmp_error(op.attrs, a.type, b.type)
        if refusal:
            raise refusal
        pred = op.attrs["pred"]
        if pred == "ult":
            unsigned = _hip_unsigned_int_type(op.name, a.type.name)
            self._emit(
                f"bool {_name(op.result)} = ({unsigned}){_name(a)} < ({unsigned}){_name(b)};"
            )
            return
        c_op = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}[
            pred
        ]
        self._emit(f"bool {_name(op.result)} = {_name(a)} {c_op} {_name(b)};")

    def _op_arith_select(self, op: Op) -> None:
        cond, lhs, rhs = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {_name(cond)} ? {_name(lhs)} : {_name(rhs)};"
        )

    def _op_arith_and(self, op: Op) -> None:
        a, b = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {_name(a)} & {_name(b)};"
        )

    def _op_arith_or(self, op: Op) -> None:
        a, b = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {_name(a)} | {_name(b)};"
        )

    def _select_by_compare(self, op: Op, compare: str) -> None:
        """The maximum (``>``) or minimum (``<``) of the two operands, as a C
        ternary."""
        a, b = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = "
            f"({_name(a)} {compare} {_name(b)} ? {_name(a)} : {_name(b)});"
        )

    # smax / smin are signed, so they refuse a u8 operand; umax / umin take u8.
    # uint8_t operands promote to int, so C's own comparison and the ternary
    # are the unsigned maximum / minimum.
    def _op_arith_smax(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.umax")
        self._select_by_compare(op, ">")

    def _op_arith_smin(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.umin")
        self._select_by_compare(op, "<")

    def _op_arith_umax(self, op: Op) -> None:
        self._select_by_compare(op, ">")

    def _op_arith_umin(self, op: Op) -> None:
        self._select_by_compare(op, "<")

    def _op_arith_zext(self, op: Op) -> None:
        (v,) = op.operands
        source_unsigned = _HIP_UNSIGNED_INT_TYPE.get(v.type.name)
        if source_unsigned is None:
            raise NotImplementedError(
                f"HIP zext requires an integer scalar source, got {v.type.name!r}"
            )
        target = _type_to_hip(op.result.type)
        self._emit(
            f"{target} {_name(op.result)} = "
            f"({target})({source_unsigned}){_name(v)};"
        )

    def _op_arith_sext(self, op: Op) -> None:
        _refuse_unsigned_operands(op, "arith.zext")
        (v,) = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = ({_type_to_hip(op.result.type)}){_name(v)};"
        )

    def _op_arith_trunc(self, op: Op) -> None:
        (v,) = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = ({_type_to_hip(op.result.type)}){_name(v)};"
        )

    def _op_arith_trunc_f32_to_f16(self, op: Op) -> None:
        (v,) = op.operands
        self._emit(f"fp16 {_name(op.result)} = (fp16){_name(v)};")

    def _op_arith_trunc_f32_to_bf16(self, op: Op) -> None:
        (v,) = op.operands
        self._emit(f"bf16 {_name(op.result)} = (bf16){_name(v)};")

    # -------------------- gpu --------------------

    def _op_gpu_thread_id(self, op: Op) -> None:
        axis = op.attrs.get("axis", "x")
        self._emit(f"int {_name(op.result)} = (int)threadIdx.{axis};")

    def _op_gpu_block_id(self, op: Op) -> None:
        axis = op.attrs.get("axis", "x")
        self._emit(f"int {_name(op.result)} = (int)blockIdx.{axis};")

    # -------------------- memory --------------------

    def _op_tile_smem_alloc(self, op: Op) -> None:
        st = op.result.type
        assert isinstance(st, SmemType)
        dims = "][".join(str(d) for d in st.shape)
        elem = _hip_scalar_type(st.elem.name)
        nice = _name(op.result)
        decl = f"    __shared__ {elem} {nice}_storage[{dims}];"
        self.smem_decls.append(decl)
        # The IR uses the value as a typed token; record the storage name
        # and shape so subsequent ops can index it.
        op.attrs.setdefault("_storage", f"{nice}_storage")
        op.attrs.setdefault("_shape", list(st.shape))

    def _op_memref_global_load(self, op: Op) -> None:
        ptr, idx = op.operands
        self._emit(f"fp16 {_name(op.result)} = {_name(ptr)}[{_name(idx)}];")

    def _op_memref_global_store(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._emit(f"{_name(ptr)}[{_name(idx)}] = {_name(val)};")

    def _op_memref_global_load_vN(self, op: Op) -> None:
        ptr, idx = op.operands
        vec = int(op.attrs["vec"])
        elem_name = op.attrs.get("elem_type", "f16")
        prefix = _vec_prefix(elem_name, "global_load_vN")
        byte_count = vec * (dtype_info(elem_name).encoded_bits // 8)
        align = claimed_align(op, vec, element_type(op.result.type))
        nontemporal = _nontemporal(op)
        if nontemporal:
            require_streaming_arch(op.name, self.arch.gfx)
        if align < byte_count or byte_count & (byte_count - 1):
            if nontemporal:
                raise NotImplementedError(
                    "global_load_vN: the HIP backend does not yet lower "
                    "nontemporal on the memcpy path (under-aligned or "
                    "non-power-of-two payload)"
                )
            # Non-power-of-two vector objects include padding. Copy only the
            # payload, using only the alignment guaranteed by the IR.
            self._emit(
                f"{prefix}{vec} {_name(op.result)}; "
                f"__builtin_memcpy(&{_name(op.result)}, "
                f"__builtin_assume_aligned({_name(ptr)} + {_name(idx)}, {align}), "
                f"{byte_count});"
            )
            return
        src = f"reinterpret_cast<const {prefix}{vec}*>({_name(ptr)} + {_name(idx)})"
        if nontemporal:
            self._emit(
                f"{prefix}{vec} {_name(op.result)} = __builtin_nontemporal_load({src});"
            )
            return
        self._emit(f"{prefix}{vec} {_name(op.result)} = *{src};")

    def _op_tile_smem_store_vN(self, op: Op) -> None:
        lanes_error = _smem_store_vN_op_error(op)
        if lanes_error:
            raise ValueError(lanes_error)
        smem = op.operands[0]
        value = op.operands[-1]
        indices = op.operands[1:-1]
        vec = int(op.attrs["vec"])
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem store_vN before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        elem_name = op.attrs.get("elem_type", "f16")
        prefix = _vec_prefix(elem_name, "smem_store_vN")
        self._emit(
            f"*reinterpret_cast<{prefix}{vec}*>(&{storage}[{idx_str}]) = {_name(value)};"
        )

    def _op_tile_smem_store(self, op: Op) -> None:
        smem = op.operands[0]
        value = op.operands[-1]
        indices = op.operands[1:-1]
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem store before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        stored = _name(value)
        if isinstance(value.type, VectorType) and value.type.count == 1:
            # A one-lane vector (from smem_store_vN with n=1, say) is stored
            # as its one element, as the LLVM lowering's <1 x T> store does;
            # HIP has no implicit conversion from a vector to its element, so
            # read lane 0.
            stored += "[0]"
        self._emit(f"{storage}[{idx_str}] = {stored};")

    def _op_tile_smem_load_v4(self, op: Op) -> None:
        smem, row, col = op.operands
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem load before smem_alloc was lowered")
        nice = _name(op.result)
        self._emit(f"f16x4 {nice};")
        for i in range(4):
            self._emit(f"{nice}[{i}] = {storage}[{_name(row)}][{_name(col)} + {i}];")

    def _op_tile_mma(self, op: Op) -> None:
        """Lower the target-neutral ``tile.mma`` op for the HIP backend.

        The HIP source path has no ISA backend (it emits ``__builtin_amdgcn_*``
        directly), so the ``op_id`` is mapped back to the concrete
        ``tile.<op_id>`` op and passed through the shared operation dispatcher.
        This keeps the HIP emission identical to the legacy ISA-named path while
        the IRBuilder helpers route through :meth:`IRBuilder.mma`. An op_id the
        target cannot lower is refused before any handler emits, by the checks
        the LLVM lowering applies
        (:meth:`~rocke.core.isa.backend.ISABackend.require_mma_available`).
        """
        op_id = op.attrs["op_id"]
        from .arch.mfma_scale import (
            gfx950_scaled_mfma,
            scaled_mfma_error,
            MATRIX_FORMATS,
        )

        backend_for(self.arch).require_mma_available(op_id)
        atom = gfx950_scaled_mfma(op_id)
        if atom is not None:
            error = scaled_mfma_error(op_id, op.operands, op.results)
            if error:
                raise ValueError(error)
            a, b, c, sa, sb = op.operands
            self._emit(
                f"f32x16 {_name(op.result)} = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4("
                f"{_name(a)}, {_name(b)}, {_name(c)}, {MATRIX_FORMATS[atom.a_dtype]}, {MATRIX_FORMATS[atom.b_dtype]}, "
                f"0, {_name(sa)}, 0, {_name(sb)});"
            )
            return
        if op_id in TF32_MMA:
            validate_mfma(op)
            a, b, c = op.operands
            self._emit(
                f"f32x{TF32_MMA[op_id]} {_name(op.result)} = __builtin_amdgcn_{op_id}("
                f"__builtin_bit_cast(f32x2, {_name(a)}), "
                f"__builtin_bit_cast(f32x2, {_name(b)}), {_name(c)}, 0, 0, 0);"
            )
            return
        atom = self.arch.mma.by_op_id(op_id)
        if atom is not None and not atom.is_native:
            # The expansion exists only in the LLVM lowerer. Without this the op
            # would reach the generic dispatcher below as ``tile.<op_id>`` and fail
            # as though the HIP backend had merely forgotten a hardware atom.
            raise NotImplementedError(
                f"tile.mma {op_id}: an emulated atom ({atom.emulation.recipe} over "
                f"{atom.emulation.physical_op_id}) has no HIP lowering; lower it "
                f"through the LLVM path"
            )
        if op_id in _GFX11_INTEGER_WMMA:
            self._emit_gfx11_integer_wmma(op, op_id)
            return
        legacy = Op(
            name=f"tile.{op_id}",
            operands=list(op.operands),
            results=list(op.results),
            attrs={k: v for k, v in op.attrs.items() if k != "op_id"},
            loc=op.loc,
        )
        self.lower_op(legacy)

    def _mma_operand(
        self, op: Op, op_id: str, role: MmaOperandRole, register_type: Type
    ) -> str:
        """Return MMA operand ``role`` of ``op`` as the instruction's register type.

        The operand passes through unchanged, or is reinterpreted with one
        ``__builtin_bit_cast``, as
        :func:`~rocke.core.mma_operand.mma_operand_needs_reinterpret` decides;
        that rule also raises for an operand it refuses. The LLVM lowering
        renders the same decision as a ``bitcast``.
        """
        value = mma_operand_value(op, role)
        if mma_operand_needs_reinterpret(
            op_id, role, value.type, register_type, self.arch
        ):
            return f"__builtin_bit_cast({_type_to_hip(register_type)}, {_name(value)})"
        return _name(value)

    def _op_tile_mfma_f64_16x16x4_f64(self, op: Op) -> None:
        validate_mfma(op)
        op_id = "mfma_f64_16x16x4_f64"
        a = self._mma_operand(op, op_id, "a", F64)
        b = self._mma_operand(op, op_id, "b", F64)
        self._emit(
            f"f64x4 {_name(op.result)} = __builtin_amdgcn_mfma_f64_16x16x4f64("
            f"{a}, {b}, {_name(op.operands[2])}, 0, 0, 0);"
        )

    def _op_tile_mfma_f64_4x4x4_f64(self, op: Op) -> None:
        validate_mfma(op)
        op_id = "mfma_f64_4x4x4_f64"
        a = self._mma_operand(op, op_id, "a", F64)
        b = self._mma_operand(op, op_id, "b", F64)
        self._emit(
            f"f64x1 {_name(op.result)} = {{__builtin_amdgcn_mfma_f64_4x4x4f64("
            f"{a}, {b}, {_name(op.operands[2])}[0], 0, 0, 0)}};"
        )

    def _op_tile_mfma_f32_16x16x4_f32(self, op: Op) -> None:
        validate_mfma(op)
        op_id = "mfma_f32_16x16x4_f32"
        a = self._mma_operand(op, op_id, "a", F32)
        b = self._mma_operand(op, op_id, "b", F32)
        self._emit(
            f"f32x4 {_name(op.result)} = __builtin_amdgcn_mfma_f32_16x16x4f32("
            f"{a}, {b}, {_name(op.operands[2])}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_32x32x2_f32(self, op: Op) -> None:
        validate_mfma(op)
        op_id = "mfma_f32_32x32x2_f32"
        a = self._mma_operand(op, op_id, "a", F32)
        b = self._mma_operand(op, op_id, "b", F32)
        self._emit(
            f"f32x16 {_name(op.result)} = __builtin_amdgcn_mfma_f32_32x32x2f32("
            f"{a}, {b}, {_name(op.operands[2])}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_16x16x16_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x4 {_name(op.result)} = __builtin_amdgcn_mfma_f32_16x16x16f16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_16x16x32_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x4 {_name(op.result)} = __builtin_amdgcn_mfma_f32_16x16x32_f16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _emit_bf16_1k_mfma(self, op: Op, op_id: str, *, builtin: str) -> None:
        """Lower the bf16 MFMA ``op_id`` through its ``_1k`` builtin, which
        takes A and B as ``i16x4``: each reaches that register type through
        :meth:`_mma_operand`."""
        validate_mfma(op)
        a = self._mma_operand(op, op_id, "a", VectorType(I16, 4))
        b = self._mma_operand(op, op_id, "b", VectorType(I16, 4))
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = "
            f"__builtin_amdgcn_{builtin}("
            f"{a}, {b}, {_name(op.operands[2])}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_32x32x8_bf16(self, op: Op) -> None:
        self._emit_bf16_1k_mfma(
            op, "mfma_f32_32x32x8_bf16", builtin="mfma_f32_32x32x8bf16_1k"
        )

    def _op_tile_mfma_f32_32x32x8_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x16 {_name(op.result)} = __builtin_amdgcn_mfma_f32_32x32x8f16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_32x32x16_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x16 {_name(op.result)} = __builtin_amdgcn_mfma_f32_32x32x16_f16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_4x4x4_f16(self, op: Op) -> None:
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x4 {_name(op.result)} = __builtin_amdgcn_mfma_f32_4x4x4f16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_4x4x4_bf16(self, op: Op) -> None:
        self._emit_bf16_1k_mfma(
            op, "mfma_f32_4x4x4_bf16", builtin="mfma_f32_4x4x4bf16_1k"
        )

    # ---- WMMA f16 (RDNA3/3.5, gfx11, wave32) ----
    #
    # The RDNA half of the neutral-MMA contract. A WMMA ``op_id`` reaches this
    # handler only through ``_op_tile_mma`` (it rebuilds ``tile.<op_id>``). The
    # hardware-verified wave32 builtin on gfx1151 is
    # ``__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(<16 x half> a,
    # <16 x half> b, <8 x float> c) -> <8 x float>`` -- the same fragment
    # layout the LLVM WMMA path emits (A/B per-lane ``f16x16``, accumulator
    # ``f32x8``). It is gated to RDNA targets: MFMA-only CDNA targets have no
    # WMMA instruction, so emitting it there would mis-compile, and the
    # historical CDNA HIP source must stay MFMA. The third ``w32`` argument is
    # the wave-mode / opsel flag (false => no input/output modifiers), matching
    # clang's two-operand-flag convention for the gfx11 WMMA builtin.

    def _op_tile_wmma_f32_16x16x16_f16(self, op: Op) -> None:
        self._require_wmma_arch("wmma_f32_16x16x16_f16")
        validate_unscaled_wmma(
            op, F32, source_elem=F16, source_count=16, arch=self.arch
        )
        a, b, c = op.operands
        self._emit(
            f"f32x8 {_name(op.result)} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32("
            f"{_name(a)}, {_name(b)}, {_name(c)});"
        )

    def _op_tile_wmma_gfx12_f32_16x16x16_f16(self, op: Op) -> None:
        # RDNA4 builtin: distinct ``_gfx12`` suffix, 8-wide operands.
        self._require_wmma_arch("wmma_gfx12_f32_16x16x16_f16")
        validate_unscaled_wmma(op, F32, source_elem=F16, source_count=8, arch=self.arch)
        a, b, c = op.operands
        self._emit(
            f"f32x8 {_name(op.result)} = "
            f"__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12("
            f"{_name(a)}, {_name(b)}, {_name(c)});"
        )

    def _op_tile_wmma_gfx1250_f32_16x16x32_f16(self, op: Op) -> None:
        # gfx1250 builtin: K=32, 16-wide f16 operands, 8-operand form:
        # (negA, A, negB, B, fmt, C, reuseA, reuseB).
        self._require_wmma_arch("wmma_gfx1250_f32_16x16x32_f16")
        validate_unscaled_wmma(
            op, F32, source_elem=F16, source_count=16, arch=self.arch
        )
        a, b, c = op.operands
        self._emit(
            f"f32x8 {_name(op.result)} = "
            f"__builtin_amdgcn_wmma_f32_16x16x32_f16("
            f"false, {_name(a)}, false, {_name(b)}, (int16_t)0, "
            f"{_name(c)}, false, false);"
        )

    def _op_tile_wmma_gfx1250_f32_16x16x64_fp8_fp8(self, op: Op) -> None:
        self._emit_wmma_gfx1250_fp8(op, "fp8_fp8")

    def _op_tile_wmma_gfx1250_f32_16x16x64_fp8_bf8(self, op: Op) -> None:
        self._emit_wmma_gfx1250_fp8(op, "fp8_bf8")

    def _op_tile_wmma_gfx1250_f32_16x16x64_bf8_fp8(self, op: Op) -> None:
        self._emit_wmma_gfx1250_fp8(op, "bf8_fp8")

    def _op_tile_wmma_gfx1250_f32_16x16x64_bf8_bf8(self, op: Op) -> None:
        self._emit_wmma_gfx1250_fp8(op, "bf8_bf8")

    def _op_tile_wmma_gfx1250_f32_16x16x128_fp8_fp8(self, op: Op) -> None:
        self._emit_wmma_gfx1250_fp8(op, "fp8_fp8", k=128)

    def _emit_wmma_gfx1250_fp8(self, op: Op, ab: str, k: int = 64) -> None:
        # gfx1250 K=64 / K=128 FP8/BF8 builtin: A/B are passed as i32x8 / i32x16
        # (32 / 64 low-bit bytes per lane), 6-operand form
        # (A, B, modC, C, reuseA, reuseB).
        op_id = f"wmma_gfx1250_f32_16x16x{k}_{ab}"
        self._require_wmma_arch(op_id)
        validate_unscaled_wmma(
            op, F32, source_elem=I32, source_count=k // 8, arch=self.arch
        )
        a = self._mma_operand(op, op_id, "a", VectorType(I32, k // 8))
        b = self._mma_operand(op, op_id, "b", VectorType(I32, k // 8))
        self._emit(
            f"f32x8 {_name(op.result)} = "
            f"__builtin_amdgcn_wmma_f32_16x16x{k}_{ab}("
            f"{a}, {b}, (int16_t)0, {_name(op.operands[2])}, false, false);"
        )

    def _emit_wmma_gfx1250_scaled(self, op: Op) -> None:
        spec = gfx1250_scaled_wmma(op.name)
        if spec is None:
            raise NotImplementedError(f"unsupported scaled WMMA op {op.name!r}")
        op_id = spec.op_id
        fmt0, fmt1 = spec.matrix_formats
        self._require_wmma_arch(op_id)
        if len(op.operands) != 5 or len(op.results) != 1:
            raise ValueError(f"{op.name} expects 5 operands and 1 result")
        if op.operands[2].type != VectorType(F32, 8) or op.result.type != VectorType(
            F32, 8
        ):
            raise ValueError("scaled WMMA requires src2 and dst to be vec<f32x8>")
        validate_scaled_wmma_sources(
            op,
            (spec.atom.a_frag_len, spec.atom.b_frag_len),
            I64 if spec.scale16 else I32,
        )
        a, b, c, a_scale, b_scale = op.operands
        builtin = (
            "__builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4"
            if spec.scale16
            else "__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4"
        )
        self._emit(
            f"f32x8 {_name(op.result)} = {builtin}("
            f"{fmt0}, {_name(a)}, {fmt1}, {_name(b)}, (int16_t)0, {_name(c)}, "
            f"0, {spec.scale_formats[0]}, {_name(a_scale)}, "
            f"0, {spec.scale_formats[1]}, {_name(b_scale)}, false, false);"
        )

    def _op_tile_wmma_gfx1250_f32_16x16x32_bf16(self, op: Op) -> None:
        # Same gfx1250 K=32 ABI as the f16 form, but operands are true bf16 vectors.
        self._require_wmma_arch("wmma_gfx1250_f32_16x16x32_bf16")
        validate_unscaled_wmma(
            op, F32, source_elem=BF16, source_count=16, arch=self.arch
        )
        a, b, c = op.operands
        self._emit(
            f"f32x8 {_name(op.result)} = "
            f"__builtin_amdgcn_wmma_f32_16x16x32_bf16("
            f"false, {_name(a)}, false, {_name(b)}, (int16_t)0, "
            f"{_name(c)}, false, false);"
        )

    # ---- WMMA iu8 / iu4 (RDNA3/3.5, gfx11, wave32) -- integer matrix engine ----
    #
    # The integer twin of the f16 WMMA handler. Per-lane A/B operands are
    # ``i32x4`` (iu8: 16 int8 packed 4 per i32) or ``i32x2`` (iu4: 16 int4
    # packed 8 per i32) and the accumulator / result are ``i32x8``; packed
    # values of the same width (``i8x16``, ``u8x16``) are passed through one
    # ``__builtin_bit_cast`` (``_mma_operand``). The builtin's two leading bool
    # flags select each operand's *signedness* (``true`` => signed), read from
    # the selected catalog row (``_signedness_flags``), and the trailing bool is
    # the clamp flag (``false`` => exact i32 wrap). The LLVM-IR lowering emits
    # the same call from ``MATRIX_CALLS`` (``core/isa/matrix_calls.py``).

    def _emit_gfx11_integer_wmma(self, op: Op, op_id: str) -> None:
        builtin, words = _GFX11_INTEGER_WMMA[op_id]
        self._require_wmma_arch(op_id)
        validate_unscaled_wmma(
            op, I32, source_elem=I32, source_count=words, arch=self.arch
        )
        a = self._mma_operand(op, op_id, "a", VectorType(I32, words))
        b = self._mma_operand(op, op_id, "b", VectorType(I32, words))
        signed_a, signed_b = self._signedness_flags(op_id)
        self._emit(
            f"i32x8 {_name(op.result)} = {builtin}("
            f"{signed_a}, {a}, {signed_b}, {b}, {_name(op.operands[2])}, false);"
        )

    def _op_tile_wmma_i32_16x16x16_iu8(self, op: Op) -> None:
        self._emit_gfx11_integer_wmma(op, "wmma_i32_16x16x16_iu8")

    def _op_tile_wmma_i32_16x16x16_iu4(self, op: Op) -> None:
        self._emit_gfx11_integer_wmma(op, "wmma_i32_16x16x16_iu4")

    def _signedness_flags(self, op_id: str) -> tuple[str, str]:
        """The integer WMMA builtin's signedness bools for A and B: ``true`` for
        a signed operand, ``false`` for an unsigned one, from the operand dtypes
        of ``op_id``'s catalog row (the rule the LLVM lowering's
        :class:`~rocke.core.isa.matrix_calls.Signedness` applies)."""
        from .isa.matrix_calls import MatrixOperand, Signedness

        row = self.arch.mma.by_op_id(op_id)
        return tuple(
            "true" if Signedness(operand).flag(row) else "false"
            for operand in (MatrixOperand.A, MatrixOperand.B)
        )

    def _require_wmma_arch(self, op_id: str) -> None:
        """Reject a WMMA op on a target whose ISA has no WMMA instruction.

        WMMA is an RDNA/gfx11 instruction; CDNA/MFMA targets must never emit
        it. We key off the resolved :class:`ArchTarget` MMA catalog so the
        gate is data-driven (a future RDNA target with WMMA passes
        automatically once its catalog row exists)."""
        if self.arch.mma.by_op_id(op_id) is None:
            raise NotImplementedError(
                f"WMMA op {op_id!r} is not available on {self.arch.gfx} "
                f"(WMMA is an RDNA/gfx11 instruction; this is a "
                f"{self.arch.family.upper()} target). The MFMA atoms are the "
                f"matrix path on CDNA."
            )

    def _require_ds_read_tr(self, op_id: str) -> None:
        """Reject an LDS transpose-read on a target without ``ds_read_*_tr_*``.

        ``ds_read_b{64,128}_tr_b16`` is a gfx950-class instruction; gfx942 and
        the RDNA gfx1151 target do not have it (``memory.has_ds_read_tr`` is
        False). Gating data-driven off the :class:`ArchTarget` keeps the
        gfx950 emission unchanged while preventing a silent mis-compile on the
        other targets."""
        if not self.arch.memory.has_ds_read_tr:
            raise NotImplementedError(
                f"transpose LDS read {op_id!r} is not available on "
                f"{self.arch.gfx} (no ds_read_*_tr_* on this target); it is a "
                f"gfx950-class instruction."
            )

    # ---- FP8 / BF8 MFMA (gfx940+) ----
    #
    # IR operand types are ``<8 x fp8e4m3>`` / ``<8 x bf8e5m2>`` --
    # both map to ``i8x8`` in the HIP prologue. On ROCm clang the FP8 /
    # BF8 MFMA builtins take the packed 64-bit operand as ``long``. We
    # ``__builtin_memcpy`` the byte vector into that scalar type so the
    # generated source preserves the raw bits without relying on aliasing.

    def _emit_fp8_mfma(self, op: Op, *, out_vec: int, builtin: str) -> None:
        a, b, c = op.operands
        a_pk = f"{_name(op.result)}_a_pk"
        b_pk = f"{_name(op.result)}_b_pk"
        out_t = f"f32x{out_vec}"
        self._emit(
            f"long {a_pk}; __builtin_memcpy(&{a_pk}, &{_name(a)}, sizeof({a_pk}));"
        )
        self._emit(
            f"long {b_pk}; __builtin_memcpy(&{b_pk}, &{_name(b)}, sizeof({b_pk}));"
        )
        self._emit(
            f"{out_t} {_name(op.result)} = {builtin}("
            f"{a_pk}, {b_pk}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_16x16x32_fp8(self, op: Op) -> None:
        validate_mfma(op)
        self._emit_fp8_mfma(
            op, out_vec=4, builtin="__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8"
        )

    def _op_tile_mfma_f32_16x16x32_bf8(self, op: Op) -> None:
        validate_mfma(op)
        self._emit_fp8_mfma(
            op, out_vec=4, builtin="__builtin_amdgcn_mfma_f32_16x16x32_bf8_bf8"
        )

    def _op_tile_mfma_f32_32x32x16_fp8(self, op: Op) -> None:
        validate_mfma(op)
        self._emit_fp8_mfma(
            op, out_vec=16, builtin="__builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8"
        )

    def _op_tile_mfma_f32_32x32x16_bf8(self, op: Op) -> None:
        validate_mfma(op)
        self._emit_fp8_mfma(
            op, out_vec=16, builtin="__builtin_amdgcn_mfma_f32_32x32x16_bf8_bf8"
        )

    def _op_vector_bitcast(self, op: Op) -> None:
        (v,) = op.operands
        tgt_name = _type_to_hip(op.result.type)
        self._emit(
            f"{tgt_name} {_name(op.result)}; "
            f"__builtin_memcpy(&{_name(op.result)}, &{_name(v)}, sizeof({tgt_name}));"
        )

    def _op_tile_readfirstlane(self, op: Op) -> None:
        (v,) = op.operands
        ty = _type_to_hip(op.result.type)
        self._emit(
            f"{ty} {_name(op.result)} = __builtin_amdgcn_readfirstlane({_name(v)});"
        )

    def _op_tile_pin_sgpr(self, op: Op) -> None:
        # AMDGPU idiom: `asm volatile("" : "+s"(x))` keeps x in an
        # SGPR across uses. We emit a fresh variable initialised
        # from the input then apply the constraint to that variable.
        (v,) = op.operands
        ty = _type_to_hip(op.result.type)
        self._emit(f"{ty} {_name(op.result)} = {_name(v)};")
        self._emit(f'asm volatile("" : "+s"({_name(op.result)}));')

    def _op_tile_wave_ballot(self, op: Op) -> None:
        # HIP exposes `__ballot(int pred)` which on AMD wave64 returns
        # a 64-bit lane mask.
        (pred,) = op.operands
        self._emit(f"int64_t {_name(op.result)} = __ballot({_name(pred)});")

    def _op_tile_wave_all(self, op: Op) -> None:
        # `__all(pred)` returns 1 iff every active lane's pred is non-zero.
        (pred,) = op.operands
        self._emit(f"int32_t {_name(op.result)} = __all({_name(pred)});")

    def _op_tile_wave_any(self, op: Op) -> None:
        (pred,) = op.operands
        self._emit(f"int32_t {_name(op.result)} = __any({_name(pred)});")

    def _op_tile_smem_addr_of(self, op: Op) -> None:
        # The SSA value ``smem`` is the result of a ``tile.smem_alloc``,
        # which materialises a ``__shared__`` array named
        # ``<name>_storage`` (see ``_op_tile_smem_alloc``). The SSA value
        # name itself is NOT declared in the body, so we must convert
        # through the storage symbol.
        (smem,) = op.operands
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem_addr_of before smem_alloc was lowered")
        self._emit(f"int64_t {_name(op.result)} = (int64_t)(&{storage}[0]);")

    def _op_tile_global_addr_of(self, op: Op) -> None:
        # Integer arithmetic, not &ptr[index]: a clipped TDM fill can point past
        # the allocation, and pointer arithmetic past an object is undefined.
        ptr, index = op.operands
        self._emit(
            f"int64_t {_name(op.result)} = (int64_t)(uintptr_t){_name(ptr)} "
            f"+ (int64_t){_name(index)} * (int64_t)sizeof(*{_name(ptr)});"
        )

    def _op_tile_smem_ptr_add(self, op: Op) -> None:
        base, off = op.operands
        self._emit(f"int64_t {_name(op.result)} = {_name(base)} + {_name(off)};")

    def _op_tile_global_ptr_add(self, op: Op) -> None:
        # ptr + byte_off as a new global pointer (byte arithmetic). The
        # result feeds make_buffer_rsrc (which casts to void*), so a char*
        # is the right C++ type. byte_off is i64 -> no 2 GiB overflow.
        ptr, off = op.operands
        self._emit(
            f"const char* {_name(op.result)} = "
            f"(const char*){_name(ptr)} + (int64_t){_name(off)};"
        )

    def _op_tile_global_ptr_offset(self, op: Op) -> None:
        # ptr + byte_off in integer arithmetic: C++ pointer arithmetic that
        # leaves the allocation is undefined, and clang marks it inbounds.
        # The result keeps the pointer's element type, so indexing it counts
        # elements as it does on the operand. byte_off is i64 and may be
        # negative; the uint64_t sum wraps to the same address.
        error = _global_ptr_offset_op_error(op)
        if error:
            raise ValueError(error)
        ptr, off = op.operands
        hip_type = _type_to_hip(op.result.type)
        self._emit(
            f"{hip_type} {_name(op.result)} = "
            f"({hip_type})((uintptr_t){_name(ptr)} + (uint64_t){_name(off)});"
        )

    def _op_tile_global_ptr_to_i64(self, op: Op) -> None:
        error = _global_ptr_to_i64_op_error(op)
        if error:
            raise ValueError(error)
        (ptr,) = op.operands
        self._emit(f"int64_t {_name(op.result)} = (int64_t)(uintptr_t){_name(ptr)};")

    def _op_tile_buffer_load_vN_f16(self, op: Op) -> None:
        # Lowers to ``__builtin_amdgcn_raw_buffer_load_b{32,64,128}``,
        # which on ROCm 7 / clang 20 takes ``__amdgpu_buffer_rsrc_t`` (aka
        # ``rsrc_t`` in the prologue) and returns the matching i32 /
        # i32x2 / i32x4 raw payload. We then bitcast to ``f16xN`` via
        # memcpy because that's the canonical ABI-safe punning in HIP C++.
        rsrc, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        halves = dwords * 2
        b_suffix = {1: "_b32", 2: "_b64", 4: "_b128"}[dwords]
        raw_t = "int" if dwords == 1 else f"i32x{dwords}"
        tmp = f"_blraw_{_name(op.result).lstrip('%')}"
        self._emit(
            f"{raw_t} {tmp} = __builtin_amdgcn_raw_buffer_load{b_suffix}("
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )
        self._emit(
            f"f16x{halves} {_name(op.result)}; "
            f"__builtin_memcpy(&{_name(op.result)}, &{tmp}, {dwords * 4});"
        )

    def _op_tile_buffer_load_f16(self, op: Op) -> None:
        rsrc, voffset, soffset = op.operands
        tmp = f"_bl_{_name(op.result).lstrip('%')}"
        self._emit(
            f"unsigned int {tmp} = (unsigned int)__builtin_amdgcn_raw_buffer_load_b32("
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )
        # take low 16 bits as half (matches the LLVM lowering's i32 → i16 trunc)
        self._emit(
            f"fp16 {_name(op.result)}; "
            f"unsigned short _u16_{tmp} = (unsigned short)({tmp} & 0xFFFFu); "
            f"__builtin_memcpy(&{_name(op.result)}, &_u16_{tmp}, 2);"
        )

    def _op_tile_buffer_load_vN(self, op: Op) -> None:
        # Dtype-generic vectorised buffer load: one raw buffer load of the
        # result's width (_HIP_BUFFER_ACCESS), copied into the result vector.
        nbytes = _buffer_op_bytes(op)
        rsrc, voffset, soffset = op.operands
        result_type = op.result.type
        suffix, raw_t = _HIP_BUFFER_ACCESS[nbytes]
        tmp = f"_blraw_{_name(op.result).lstrip('%')}"
        self._emit(
            f"{raw_t} {tmp} = __builtin_amdgcn_raw_buffer_load{suffix}("
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )
        self._emit(
            f"{_type_to_hip(result_type)} {_name(op.result)}; "
            f"__builtin_memcpy(&{_name(op.result)}, &{tmp}, {nbytes});"
        )

    def _op_tile_buffer_store_vN(self, op: Op) -> None:
        # Dtype-generic vectorised buffer store: the value copied into one
        # integer of its width (_HIP_BUFFER_ACCESS) and stored. The braces
        # scope the temporary, so two stores of one value do not redeclare it.
        nbytes = _buffer_op_bytes(op)
        rsrc, voffset, soffset, val = op.operands
        suffix, raw_t = _HIP_BUFFER_ACCESS[nbytes]
        self._emit(
            f"{{ {raw_t} _bs; __builtin_memcpy(&_bs, &{_name(val)}, {nbytes}); "
            f"__builtin_amdgcn_raw_buffer_store{suffix}(_bs, "
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0); }}"
        )

    def _op_tile_buffer_load(self, op: Op) -> None:
        # Dtype-generic scalar buffer load.
        # 2-byte types (f16, bf16) → __builtin_amdgcn_raw_buffer_load_b16.
        # 4-byte types (f32, i32) → __builtin_amdgcn_raw_buffer_load_b32.
        rsrc, voffset, soffset = op.operands
        elem_type = op.attrs["elem_type"]
        if elem_type not in ("f16", "bf16", "f32", "i32"):
            raise ValueError(f"tile.buffer_load: unsupported elem_type {elem_type!r}")
        hip_t = _hip_scalar_type(elem_type)
        tmp = f"_bl_{_name(op.result).lstrip('%')}"
        if elem_type in ("f16", "bf16"):
            self._emit(
                f"unsigned short {tmp} = (unsigned short)"
                f"__builtin_amdgcn_raw_buffer_load_b16("
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )
            self._emit(
                f"{hip_t} {_name(op.result)}; "
                f"__builtin_memcpy(&{_name(op.result)}, &{tmp}, 2);"
            )
        else:
            self._emit(
                f"unsigned int {tmp} = (unsigned int)"
                f"__builtin_amdgcn_raw_buffer_load_b32("
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )
            self._emit(
                f"{hip_t} {_name(op.result)}; "
                f"__builtin_memcpy(&{_name(op.result)}, &{tmp}, 4);"
            )

    def _op_tile_buffer_store_vN_f16(self, op: Op) -> None:
        # Store ops have no SSA result; use the value operand's name to
        # disambiguate per-call temporaries (multiple store_vN ops in the
        # same block would otherwise redeclare ``_ub_x``).
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        tmp = f"_ub_{_name(val).lstrip('%')}"
        if dwords == 1:
            self._emit(
                f"unsigned int {tmp} = 0; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, 4); "
                f"__builtin_amdgcn_raw_buffer_store_b32({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )
        else:
            b_suffix = {2: "_b64", 4: "_b128"}[dwords]
            self._emit(
                f"i32x{dwords} {tmp}; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, {dwords * 4}); "
                f"__builtin_amdgcn_raw_buffer_store{b_suffix}({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )

    def _op_tile_buffer_store_f16(self, op: Op) -> None:
        rsrc, voffset, soffset, val = op.operands
        tmp = f"_u16_{_name(val).lstrip('%')}"
        self._emit(
            f"unsigned short {tmp} = 0; "
            f"__builtin_memcpy(&{tmp}, &{_name(val)}, 2); "
            f"__builtin_amdgcn_raw_buffer_store_b16({tmp}, "
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )

    def _op_tile_buffer_load_bf16(self, op: Op) -> None:
        rsrc, voffset, soffset = op.operands
        tmp = f"_bl_{_name(op.result).lstrip('%')}"
        self._emit(
            f"unsigned int {tmp} = (unsigned int)__builtin_amdgcn_raw_buffer_load_b32("
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )
        self._emit(
            f"bf16 {_name(op.result)}; "
            f"unsigned short _u16_{tmp} = (unsigned short)({tmp} & 0xFFFFu); "
            f"__builtin_memcpy(&{_name(op.result)}, &_u16_{tmp}, 2);"
        )

    def _op_tile_buffer_load_vN_bf16(self, op: Op) -> None:
        rsrc, voffset, soffset = op.operands
        dwords = int(op.attrs["dwords"])
        halves = dwords * 2
        b_suffix = {1: "_b32", 2: "_b64", 4: "_b128"}[dwords]
        raw_t = "int" if dwords == 1 else f"i32x{dwords}"
        tmp = f"_blraw_{_name(op.result).lstrip('%')}"
        self._emit(
            f"{raw_t} {tmp} = __builtin_amdgcn_raw_buffer_load{b_suffix}("
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )
        self._emit(
            f"bf16x{halves} {_name(op.result)}; "
            f"__builtin_memcpy(&{_name(op.result)}, &{tmp}, {dwords * 4});"
        )

    def _op_tile_buffer_store_bf16(self, op: Op) -> None:
        rsrc, voffset, soffset, val = op.operands
        tmp = f"_u16bf_{_name(val).lstrip('%')}"
        self._emit(
            f"unsigned short {tmp} = 0; "
            f"__builtin_memcpy(&{tmp}, &{_name(val)}, 2); "
            f"__builtin_amdgcn_raw_buffer_store_b16({tmp}, "
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )

    def _op_tile_buffer_store_vN_bf16(self, op: Op) -> None:
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        tmp = f"_ubbf16_{_name(val).lstrip('%')}"
        if dwords == 1:
            self._emit(
                f"unsigned int {tmp} = 0; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, 4); "
                f"__builtin_amdgcn_raw_buffer_store_b32({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )
        else:
            b_suffix = {2: "_b64", 4: "_b128"}[dwords]
            self._emit(
                f"i32x{dwords} {tmp}; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, {dwords * 4}); "
                f"__builtin_amdgcn_raw_buffer_store{b_suffix}({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )

    def _op_tile_buffer_store_f32(self, op: Op) -> None:
        rsrc, voffset, soffset, val = op.operands
        tmp = f"_u32_{_name(val).lstrip('%')}"
        self._emit(
            f"unsigned int {tmp} = 0; "
            f"__builtin_memcpy(&{tmp}, &{_name(val)}, 4); "
            f"__builtin_amdgcn_raw_buffer_store_b32({tmp}, "
            f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
        )

    def _op_tile_buffer_store_vN_f32(self, op: Op) -> None:
        rsrc, voffset, soffset, val = op.operands
        dwords = int(op.attrs["dwords"])
        tmp = f"_ub32_{_name(val).lstrip('%')}"
        if dwords == 1:
            self._emit(
                f"unsigned int {tmp} = 0; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, 4); "
                f"__builtin_amdgcn_raw_buffer_store_b32({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )
        else:
            b_suffix = {2: "_b64", 4: "_b128"}[dwords]
            self._emit(
                f"i32x{dwords} {tmp}; "
                f"__builtin_memcpy(&{tmp}, &{_name(val)}, {dwords * 4}); "
                f"__builtin_amdgcn_raw_buffer_store{b_suffix}({tmp}, "
                f"{_name(rsrc)}, {_name(voffset)}, {_name(soffset)}, 0);"
            )

    def _op_tile_async_buffer_load_lds_addr(self, op: Op) -> None:
        # Call the LLVM intrinsic through the prologue's ``_llvm_amdgcn_*``
        # shim. The builtin form (``__builtin_amdgcn_raw_ptr_buffer_load_lds``)
        # restricts ``size`` to {1, 2, 4}, but the LLVM intrinsic accepts
        # 12 / 16 (i.e. dwords ∈ {1, 3, 4}). compv4 and split-KV attention
        # need the 16-byte form.
        rsrc, lds_addr, voff, soff = op.operands
        dwords = int(op.attrs["dwords"])
        size_bytes = dwords * 4
        self._emit(
            f"_llvm_amdgcn_raw_ptr_buffer_load_lds("
            f"{_name(rsrc)}, "
            f"(__attribute__((address_space(3))) void*)({_name(lds_addr)}), "
            f"{size_bytes}, {_name(voff)}, {_name(soff)}, 0, 0);"
        )

    @staticmethod
    def _barrier_fence(op: Op):
        fence = op.attrs.get("fence")
        if fence not in (None, "compiler", "workgroup"):
            raise ValueError(f"{op.name}: unknown fence {fence!r}")
        return fence

    def _emit_barrier_clobber(self, op: Op) -> None:
        # ``fence`` attr: compiler memory barrier after the barrier, as in the
        # LLVM path (``__syncthreads`` carries the workgroup fences already).
        if self._barrier_fence(op) is not None:
            self._emit('__asm__ volatile("" ::: "memory");')

    def _op_tile_sync(self, op: Op) -> None:
        self._emit("__syncthreads();")
        self._emit_barrier_clobber(op)

    def _op_tile_sync_half_block(self, op: Op) -> None:
        # `if (selector) __builtin_amdgcn_s_barrier();` -- the
        # staggered half-block barrier pattern used by interwave
        # ping-pong kernels to sync only one half of the workgroup.
        (sel,) = op.operands
        self._emit(f"if ({_name(sel)}) {{ __builtin_amdgcn_s_barrier(); }}")

    def _op_tile_sync_lds_only(self, op: Op) -> None:
        # Drain LDS counter (lgkmcnt) but leave VMEM in flight, then
        # the workgroup barrier. Same encoding as ``block_sync_lds`` in
        # ``ck_tile/core/arch/arch.hpp``. Used by the async-DMA
        # ping-pong pipeline so the next iter's ``buffer_load_lds``
        # keeps streaming across this barrier.
        mask = self._encode_waitcnt(vmcnt=-1, expcnt=-1, lgkmcnt=0)
        self._emit(f"__builtin_amdgcn_s_waitcnt({mask});")
        self._emit("__syncthreads();")
        self._emit_barrier_clobber(op)

    def _op_tile_s_barrier_bare(self, op: Op) -> None:
        # Bare workgroup rendezvous, NO implicit waitcnt -- the caller
        # issues the explicit s_waitcnt counters. Mirrors the LLVM-direct
        # ``call void @llvm.amdgcn.s.barrier()`` (no preceding waitcnt).
        # ``fence="workgroup"``: the release / acquire fences of the LLVM path
        # (``__syncthreads`` above already carries them).
        workgroup = self._barrier_fence(op) == "workgroup"
        if workgroup:
            self._emit('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");')
        self._emit("__builtin_amdgcn_s_barrier();")
        if workgroup:
            self._emit('__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");')
        self._emit_barrier_clobber(op)

    def _op_tile_s_waitcnt(self, op: Op) -> None:
        vm = int(op.attrs.get("vmcnt", -1))
        lk = int(op.attrs.get("lgkmcnt", -1))
        ec = int(op.attrs.get("expcnt", -1))
        mask = self._encode_waitcnt(vm, ec, lk)
        self._emit(f"__builtin_amdgcn_s_waitcnt({mask});")

    def _op_tile_iglp_opt(self, op: Op) -> None:
        self._emit(f"__builtin_amdgcn_iglp_opt({int(op.attrs.get('level', 0))});")

    def _op_tile_sched_barrier(self, op: Op) -> None:
        self._emit(f"__builtin_amdgcn_sched_barrier({int(op.attrs.get('mask', 0))});")

    def _op_tile_trap(self, op: Op) -> None:
        error = _trap_op_error(op)
        if error:
            raise ValueError(error)
        self._emit("__builtin_trap();")

    def _op_tile_gpu_check_failed(self, op: Op) -> None:
        """Store 1 to the kernel's GPU-check word, then return from the kernel
        (the LLVM lowering's ``_op_tile_gpu_check_failed``)."""
        error = _gpu_check_failed_op_error(op)
        if error:
            raise ValueError(error)
        self.gpu_check_word = gpu_check_word_symbol(self.kernel.name)
        self._emit(
            f"__hip_atomic_store(&{self.gpu_check_word}, 1, __ATOMIC_RELAXED, "
            "__HIP_MEMORY_SCOPE_AGENT);"
        )
        self._emit("return;")

    def _op_tile_sched_group_barrier(self, op: Op) -> None:
        m = int(op.attrs["mask"])
        c = int(op.attrs["count"])
        g = int(op.attrs.get("group", 0))
        self._emit(f"__builtin_amdgcn_sched_group_barrier({m}, {c}, {g});")

    def _op_tile_s_setprio(self, op: Op) -> None:
        self._emit(f"__builtin_amdgcn_s_setprio({int(op.attrs['level'])});")

    def _op_tile_inline_asm(self, op: Op) -> None:
        """General AMDGPU inline-asm for the HIP backend (ADDITIVE).

        Emits GCC-style ``asm volatile("<tmpl>" : <out> : <ins> : <clob>)``.
        rocKE templates use LLVM ``$N`` placeholders (``$0`` = output if any,
        then inputs in operand order); GCC C++ asm uses ``%N`` so we translate.
        The supported LLVM comma list has outputs, inputs, then ``~{name}``
        clobbers. Counts must match the IR; unsupported forms are refused.
        A default ``"memory"`` clobber is added for side-effecting asm so
        raw-address ds_reads order against surrounding LDS writes/barriers.
        """
        import re as _re

        # TODO: support multi-output inline asm (inline_asm_multi) in the HIP backend.
        if len(op.results) > 1:
            raise NotImplementedError(
                "HIP backend inline asm supports at most one output; "
                f"got {len(op.results)} (inline_asm_multi not yet lowered)"
            )

        sideeffect = op.attrs.get("sideeffect", True)
        if not isinstance(sideeffect, bool):
            raise ValueError("HIP inline asm sideeffect must be a boolean")
        raw_template = _inline_asm_string_attr(op, "template")
        constraints = _inline_asm_string_attr(op, "constraints")
        if (
            len(op.results) == 1
            and len(op.operands) == 1
            and raw_template == ""
            and constraints == "=v,0"
            and not sideeffect
            and "clobber" in op.attrs
        ):
            clobber = op.attrs["clobber"]
            if not isinstance(clobber, str) or clobber != "":
                raise ValueError(
                    "HIP optimization barrier clobber must be an empty string"
                )

        template = _escape_hip_asm_string(_re.sub(r"\$(\d+)", r"%\1", raw_template))
        clob = op.attrs.get("clobber", "memory" if sideeffect else "")
        if not isinstance(clob, str):
            raise ValueError("HIP inline asm clobber must be a string")
        outputs, inputs, clobbers = _parse_hip_asm_constraints(op, constraints)
        if clob:
            if clob not in _HIP_ASM_CLOBBERS:
                raise _hip_asm_constraint_error(clob)
            if clob not in clobbers:
                clobbers.append(clob)
        clob_str = (
            " : " + ", ".join(f'"{name}"' for name in clobbers) if clobbers else ""
        )
        side = "volatile " if sideeffect else ""
        ins = ", ".join(
            f'"{constraint}"({_name(op.operands[index])})'
            for index, constraint in enumerate(inputs)
        )
        if op.results:
            res = op.results[0]
            self._emit(f"{_type_to_hip(res.type)} {_name(res)};")
            outs = f'"{outputs[0]}"({_name(res)})'
            self._emit(f'asm {side}("{template}" : {outs} : {ins}{clob_str});')
        else:
            inner = (" " + ins) if ins else ""
            self._emit(f'asm {side}("{template}" : :{inner}{clob_str});')

    def _op_vector_extract(self, op: Op) -> None:
        (v,) = op.operands
        i = op.attrs["index"]
        elem_t = v.type.elem if isinstance(v.type, VectorType) else v.type
        self._emit(
            f"{_hip_scalar_type(elem_t.name)} {_name(op.result)} = {_name(v)}[{i}];"
        )

    def _op_vector_trunc_f32_to_f16(self, op: Op) -> None:
        # Legacy op name; the post-merge IR emits ``vector.trunc_f32_to``
        # with a ``target`` attribute. Kept here for back-compat with
        # any callers still emitting the old name.
        (v,) = op.operands
        n = v.type.count if isinstance(v.type, VectorType) else 1
        nice = _name(op.result)
        self._emit(f"f16x{n} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = (fp16){_name(v)}[{i}];")

    # -------------------- arith: float --------------------

    def _op_arith_fadd(self, op: Op) -> None:
        self._binary(op, "+")

    def _op_arith_fsub(self, op: Op) -> None:
        self._binary(op, "-")

    def _op_arith_fmul(self, op: Op) -> None:
        self._binary(op, "*")

    def _op_arith_fdiv(self, op: Op) -> None:
        self._binary(op, "/")

    def _op_arith_fneg(self, op: Op) -> None:
        (v,) = op.operands
        self._emit(f"{_type_to_hip(op.result.type)} {_name(op.result)} = -{_name(v)};")

    def _op_arith_fabs(self, op: Op) -> None:
        (v,) = op.operands
        ty = _type_to_hip(op.result.type)
        if op.result.type.name == "f64":
            # The double overload stays in double; routing it through the
            # float helper below would round the value to f32.
            self._emit(f"{ty} {_name(op.result)} = fabs({_name(v)});")
            return
        # `__builtin_fabsf` lowers to a free `abs` modifier on AMDGPU
        # (exactly what the LLVM `llvm.fabs.f32` intrinsic produces);
        # for f16/bf16 the matching builtin yields the same modifier.
        helper = {
            "f32": "fabsf",
            "f16": "__builtin_fabsf",
            "bf16": "__builtin_fabsf",
        }.get(op.result.type.name, "fabsf")
        self._emit(f"{ty} {_name(op.result)} = ({ty}){helper}((float){_name(v)});")

    def _op_arith_fma(self, op: Op) -> None:
        a, b, c = op.operands
        ty = _type_to_hip(op.result.type)
        if op.result.type.name == "f64":
            self._emit(
                f"{ty} {_name(op.result)} = fma({_name(a)}, {_name(b)}, {_name(c)});"
            )
            return
        # `fmaf(a, b, c)` lowers to `v_fma_f32` on AMDGPU for f32; for
        # f16/bf16 we promote to f32, fma, and demote — semantically
        # identical to the IR-level `arith.fma` and matches the
        # `llvm.fmuladd` lowering.
        self._emit(
            f"{ty} {_name(op.result)} = ({ty})fmaf("
            f"(float){_name(a)}, (float){_name(b)}, (float){_name(c)});"
        )

    def _op_arith_fmax3(self, op: Op) -> None:
        a, b, c = op.operands
        ty = _type_to_hip(op.result.type)
        if op.result.type.name == "f64":
            # Ordered `>` ternaries are not NaN-aware: fmax3(1, 2, NaN) would
            # become NaN here instead of matching the LLVM
            # maxnum(a, maxnum(b, c)) chain, which returns 2. `fmax` is the
            # NaN-propagating double overload (one NaN operand is ignored).
            self._emit(
                f"{ty} {_name(op.result)} = "
                f"fmax({_name(a)}, fmax({_name(b)}, {_name(c)}));"
            )
            return
        # Two ternary ops in one statement; on AMDGPU the chain folds
        # into a single `v_max3_f32`.
        self._emit(
            f"{ty} {_name(op.result)} = "
            f"(({_name(b)} > {_name(c)}) ? {_name(b)} : {_name(c)});"
        )
        self._emit(
            f"{_name(op.result)} = "
            f"({_name(a)} > {_name(op.result)}) ? {_name(a)} : {_name(op.result)};"
        )

    def _op_arith_fmin3(self, op: Op) -> None:
        a, b, c = op.operands
        ty = _type_to_hip(op.result.type)
        if op.result.type.name == "f64":
            self._emit(
                f"{ty} {_name(op.result)} = "
                f"fmin({_name(a)}, fmin({_name(b)}, {_name(c)}));"
            )
            return
        self._emit(
            f"{ty} {_name(op.result)} = "
            f"(({_name(b)} < {_name(c)}) ? {_name(b)} : {_name(c)});"
        )
        self._emit(
            f"{_name(op.result)} = "
            f"({_name(a)} < {_name(op.result)}) ? {_name(a)} : {_name(op.result)};"
        )

    def _op_arith_fmax(self, op: Op) -> None:
        a, b = op.operands
        # Ternary works for fp16/bf16/f32 in C++ and folds to v_max on AMDGPU.
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = "
            f"({_name(a)} > {_name(b)}) ? {_name(a)} : {_name(b)};"
        )

    def _op_arith_fmin(self, op: Op) -> None:
        a, b = op.operands
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = "
            f"({_name(a)} < {_name(b)}) ? {_name(a)} : {_name(b)};"
        )

    def _op_arith_fcmp(self, op: Op) -> None:
        a, b = op.operands
        refusal = _fcmp_error(op.attrs, a.type, b.type)
        if refusal:
            raise refusal
        pred = op.attrs["pred"]
        # IEEE ordered predicates: ``a OP b`` evaluates to true only when
        # neither operand is NaN AND the relation holds. Ordered comparisons
        # ``< <= > >= == !=`` in C++ on float types return false when either
        # operand is NaN, which matches the LLVM ordered-predicate semantics.
        # ``ord`` / ``uno`` (NaN-test only) need explicit isnan calls.
        op_map = {
            "olt": "<",
            "ole": "<=",
            "ogt": ">",
            "oge": ">=",
            "oeq": "==",
            "one": "!=",
        }
        if pred in op_map:
            self._emit(
                f"bool {_name(op.result)} = "
                f"(!isnan(float({_name(a)})) && !isnan(float({_name(b)})) "
                f"&& ({_name(a)} {op_map[pred]} {_name(b)}));"
            )
        elif pred == "ord":
            self._emit(
                f"bool {_name(op.result)} = "
                f"(!isnan(float({_name(a)})) && !isnan(float({_name(b)})));"
            )
        elif pred == "uno":
            self._emit(
                f"bool {_name(op.result)} = "
                f"(isnan(float({_name(a)})) || isnan(float({_name(b)})));"
            )
        else:
            raise NotImplementedError(f"unknown fcmp predicate {pred!r}")

    # -------------------- arith: math (transcendentals) --------------------
    #
    # The strategy for f16/bf16 is "promote, compute, demote" via the
    # standard library f32 entry points. clang on AMDGPU folds the
    # promote-compute-demote sequence into ``__builtin_amdgcn_*`` calls
    # the same way the direct-LLVM path does, so the lowered C++ ends up
    # at the same ISA after `-O3` (the only cost is at -O0 debug-mode).
    #
    # For f32, ``exp2f`` / ``__exp2f``, ``sqrtf``, ``tanhf`` are HIP
    # device-runtime math entry points; ``__builtin_amdgcn_rcpf`` and
    # ``__builtin_amdgcn_rsqf`` are direct hardware reciprocal /
    # reciprocal-sqrt builtins (single ISA op).

    def _math1(
        self,
        op: Op,
        fn_f32: str,
        *,
        prefer_amdgcn_builtin: bool = False,
        fn_f64: Optional[str] = None,
    ) -> None:
        (v,) = op.operands
        tname = op.result.type.name
        cpp_t = _type_to_hip(op.result.type)
        if tname == "f64" and fn_f64 is not None:
            # HIP's double overload (the device math library) computes in f64.
            self._emit(f"{cpp_t} {_name(op.result)} = {fn_f64}({_name(v)});")
            return
        _reject_f64(op, tname)
        # ``__builtin_amdgcn_*`` only takes float. For non-f32 types,
        # round-trip via float so the math runs at f32 precision.
        if tname == "f32":
            self._emit(f"{cpp_t} {_name(op.result)} = {fn_f32}({_name(v)});")
        else:
            self._emit(
                f"{cpp_t} {_name(op.result)} = ({cpp_t}){fn_f32}((float){_name(v)});"
            )

    def _op_math_exp2(self, op: Op) -> None:
        # ``__exp2f`` is HIP's device runtime exp2 entry point; for fp16/bf16
        # we promote to f32 first.
        self._math1(op, "exp2f", fn_f64="exp2")

    def _op_math_exp(self, op: Op) -> None:
        self._math1(op, "expf", fn_f64="exp")

    def _op_math_log(self, op: Op) -> None:
        self._math1(op, "logf", fn_f64="log")

    def _op_math_ldexp(self, op: Op) -> None:
        error = _ldexp_op_error(op)
        if error:
            raise ValueError(error)
        value, exponent = op.operands
        self._emit(
            f"float {_name(op.result)} = __builtin_ldexpf({_name(value)}, {_name(exponent)});"
        )

    def _op_math_log2(self, op: Op) -> None:
        # ``log2f`` is HIP's device runtime base-2 log entry point; for
        # fp16/bf16 we promote to f32 first (same promote-compute-demote
        # shape as exp2 above).
        self._math1(op, "log2f", fn_f64="log2")

    def _op_math_rcp(self, op: Op) -> None:
        # AMDGPU has a hardware reciprocal; emit the builtin directly for
        # f32, promote-compute-demote for f16/bf16. f64 divides in double
        # (matching the LLVM ``fdiv``) so the result keeps f64 precision.
        (v,) = op.operands
        tname = op.result.type.name
        cpp_t = _type_to_hip(op.result.type)
        if tname == "f64":
            self._emit(f"{cpp_t} {_name(op.result)} = 1.0 / {_name(v)};")
        elif tname == "f32":
            self._emit(
                f"{cpp_t} {_name(op.result)} = __builtin_amdgcn_rcpf({_name(v)});"
            )
        else:
            self._emit(
                f"{cpp_t} {_name(op.result)} = "
                f"({cpp_t})__builtin_amdgcn_rcpf((float){_name(v)});"
            )

    def _op_math_rcp_fast(self, op: Op) -> None:
        # Identical to math.rcp on HIP: the builtin already lowers to v_rcp_f32.
        (v,) = op.operands
        tname = op.result.type.name
        cpp_t = _type_to_hip(op.result.type)
        _reject_f64(op, tname)
        if tname == "f32":
            self._emit(
                f"{cpp_t} {_name(op.result)} = __builtin_amdgcn_rcpf({_name(v)});"
            )
        else:
            self._emit(
                f"{cpp_t} {_name(op.result)} = "
                f"({cpp_t})__builtin_amdgcn_rcpf((float){_name(v)});"
            )

    def _op_math_sqrt(self, op: Op) -> None:
        self._math1(op, "sqrtf", fn_f64="sqrt")

    def _op_math_rsqrt(self, op: Op) -> None:
        # AMDGPU's reciprocal-sqrt builtin (single ISA op on gfx9+). f64
        # divides by the IEEE square root, as the LLVM lowering does.
        (v,) = op.operands
        tname = op.result.type.name
        cpp_t = _type_to_hip(op.result.type)
        if tname == "f64":
            self._emit(f"{cpp_t} {_name(op.result)} = 1.0 / sqrt({_name(v)});")
            return
        if tname == "f32":
            self._emit(
                f"{cpp_t} {_name(op.result)} = __builtin_amdgcn_rsqf({_name(v)});"
            )
        else:
            self._emit(
                f"{cpp_t} {_name(op.result)} = "
                f"({cpp_t})__builtin_amdgcn_rsqf((float){_name(v)});"
            )

    def _op_math_tanh(self, op: Op) -> None:
        self._math1(op, "tanhf", fn_f64="tanh")

    # -------------------- arith: casts and bitcast --------------------

    def _op_arith_cast_to_f32(self, op: Op) -> None:
        # Element-promote f16/bf16 -> f32. A C-style ``(float)`` cast on
        # an fp16 / bf16 scalar is the canonical lowering and folds to the
        # right cvt instruction in amdclang.
        (v,) = op.operands
        self._emit(f"float {_name(op.result)} = (float){_name(v)};")

    def _op_arith_cast_f32_to(self, op: Op) -> None:
        # f32 -> {f16, bf16}. The IR pins the target via ``target`` attr.
        (v,) = op.operands
        cpp_t = _type_to_hip(op.result.type)
        self._emit(f"{cpp_t} {_name(op.result)} = ({cpp_t}){_name(v)};")

    def _op_arith_cvt_f32_to_f64(self, op: Op) -> None:
        # f32 -> f64 is exact; the C conversion is the same fpext.
        (v,) = op.operands
        self._emit(f"double {_name(op.result)} = (double){_name(v)};")

    def _op_arith_cvt_f64_to_f32(self, op: Op) -> None:
        # f64 -> f32 rounds to nearest even, as the C conversion does.
        (v,) = op.operands
        self._emit(f"float {_name(op.result)} = (float){_name(v)};")

    def _op_arith_sitofp_f32(self, op: Op) -> None:
        # i32 -> f32. C-style cast is sufficient.
        (v,) = op.operands
        self._emit(f"float {_name(op.result)} = (float){_name(v)};")

    def _op_arith_uitofp_f32(self, op: Op) -> None:
        # u8 -> f32: a uint8_t converts exactly.
        _refuse_non_u8_source(op)
        (v,) = op.operands
        self._emit(f"float {_name(op.result)} = (float){_name(v)};")

    def _op_arith_cvt_fp8_to_f32(self, op: Op) -> None:
        # AMDGPU's per-byte fp8e4m3 -> f32 builtin.
        (v,) = op.operands
        self._emit(
            f"float {_name(op.result)} = __builtin_amdgcn_cvt_f32_fp8("
            f"(unsigned int)(unsigned char){_name(v)}, 0);"
        )

    def _op_arith_cvt_bf8_to_f32(self, op: Op) -> None:
        # AMDGPU's per-byte bf8e5m2 -> f32 builtin.
        (v,) = op.operands
        self._emit(
            f"float {_name(op.result)} = __builtin_amdgcn_cvt_f32_bf8("
            f"(unsigned int)(unsigned char){_name(v)}, 0);"
        )

    def _op_arith_cvt_f32_to_fp8(self, op: Op) -> None:
        # AMDGPU's packed f32 -> fp8e4m3 builtin. We feed one live f32
        # plus a +0.0f filler into the second slot, select word-lane 0,
        # and extract the low byte as the single-element result.
        (v,) = op.operands
        tmp = f"{_name(op.result)}_pk"
        self._emit(
            f"unsigned int {tmp} = __builtin_amdgcn_cvt_pk_fp8_f32("
            f"{_name(v)}, 0.0f, 0u, false);"
        )
        self._emit(f"fp8e4m3 {_name(op.result)} = (fp8e4m3)({tmp} & 0xffu);")

    def _op_arith_cvt_f32_to_bf8(self, op: Op) -> None:
        # AMDGPU's packed f32 -> bf8e5m2 builtin (e5m2 sibling).
        (v,) = op.operands
        tmp = f"{_name(op.result)}_pk"
        self._emit(
            f"unsigned int {tmp} = __builtin_amdgcn_cvt_pk_bf8_f32("
            f"{_name(v)}, 0.0f, 0u, false);"
        )
        self._emit(f"bf8e5m2 {_name(op.result)} = (bf8e5m2)({tmp} & 0xffu);")

    def _op_arith_cvt_pk_f32_fp8x4(self, op: Op) -> None:
        """Packed <4 x fp8e4m3> -> <4 x f32> via two
        ``__builtin_amdgcn_cvt_pk_f32_fp8`` calls.

        e4m3 sibling of :meth:`_op_arith_cvt_pk_f32_bf8x4`; mirrors the
        LLVM lowering's two-packed-cvt + concat shape but in HIP
        builtin form so the debug source compiles with hipcc. The
        result-vector C++ type is taken from
        :func:`_type_to_hip` (``f32x4``) — the historical
        ``vec<f32x4>`` spelling was not a real C++ type and broke
        ``hipcc --genco`` on the attention kernels that consume this
        cvt.
        """
        (v,) = op.operands
        nice = _name(op.result)
        packed = f"{nice}_p"
        lo = f"{nice}_lo"
        hi = f"{nice}_hi"
        res_t = _type_to_hip(op.result.type)
        pair_t = _type_to_hip(VectorType(op.result.type.elem, 2))
        self._emit(
            f"unsigned int {packed}; "
            f"__builtin_memcpy(&{packed}, &{_name(v)}, sizeof({packed}));"
        )
        self._emit(f"{pair_t} {lo} = __builtin_amdgcn_cvt_pk_f32_fp8({packed}, false);")
        self._emit(f"{pair_t} {hi} = __builtin_amdgcn_cvt_pk_f32_fp8({packed}, true);")
        self._emit(f"{res_t} {nice};")
        self._emit(f"{nice}[0] = {lo}.x;")
        self._emit(f"{nice}[1] = {lo}.y;")
        self._emit(f"{nice}[2] = {hi}.x;")
        self._emit(f"{nice}[3] = {hi}.y;")

    def _op_arith_cvt_pk_f32_bf8x4(self, op: Op) -> None:
        """e5m2 sibling of :meth:`_op_arith_cvt_pk_f32_fp8x4`."""
        (v,) = op.operands
        nice = _name(op.result)
        packed = f"{nice}_p"
        lo = f"{nice}_lo"
        hi = f"{nice}_hi"
        res_t = _type_to_hip(op.result.type)
        pair_t = _type_to_hip(VectorType(op.result.type.elem, 2))
        self._emit(
            f"unsigned int {packed}; "
            f"__builtin_memcpy(&{packed}, &{_name(v)}, sizeof({packed}));"
        )
        self._emit(f"{pair_t} {lo} = __builtin_amdgcn_cvt_pk_f32_bf8({packed}, false);")
        self._emit(f"{pair_t} {hi} = __builtin_amdgcn_cvt_pk_f32_bf8({packed}, true);")
        self._emit(f"{res_t} {nice};")
        self._emit(f"{nice}[0] = {lo}.x;")
        self._emit(f"{nice}[1] = {lo}.y;")
        self._emit(f"{nice}[2] = {hi}.x;")
        self._emit(f"{nice}[3] = {hi}.y;")

    def _op_arith_cvt_pk_fp8_f32x4(self, op: Op) -> None:
        """Packed <4 x f32> -> <4 x fp8e4m3> via two
        ``__builtin_amdgcn_cvt_pk_fp8_f32`` calls (mirrors the LLVM
        lowering's pack-byte0/1 then byte2/3 shape).

        The intrinsic returns an i32 with the chosen byte pair filled;
        the second call takes the first call's i32 as ``old`` and
        fills bytes 2,3. The final i32 is memcpy'd into the result
        vector. ``_type_to_hip`` maps ``VectorType(FP8E4M3, 4)`` to
        ``i8x4`` (fp8e4m3 is stored as raw bytes in the prologue),
        which is the type the HIP MFMA fp8 builtins also consume.
        """
        (v,) = op.operands
        nice = _name(op.result)
        lo = f"{nice}_lo"
        packed = f"{nice}_p"
        res_t = _type_to_hip(op.result.type)
        self._emit(
            f"unsigned int {lo} = __builtin_amdgcn_cvt_pk_fp8_f32("
            f"{_name(v)}[0], {_name(v)}[1], 0u, false);"
        )
        self._emit(
            f"unsigned int {packed} = __builtin_amdgcn_cvt_pk_fp8_f32("
            f"{_name(v)}[2], {_name(v)}[3], {lo}, true);"
        )
        self._emit(
            f"{res_t} {nice}; __builtin_memcpy(&{nice}, &{packed}, sizeof({nice}));"
        )

    def _op_arith_cvt_pk_bf8_f32x4(self, op: Op) -> None:
        """e5m2 sibling of :meth:`_op_arith_cvt_pk_fp8_f32x4`."""
        (v,) = op.operands
        nice = _name(op.result)
        lo = f"{nice}_lo"
        packed = f"{nice}_p"
        res_t = _type_to_hip(op.result.type)
        self._emit(
            f"unsigned int {lo} = __builtin_amdgcn_cvt_pk_bf8_f32("
            f"{_name(v)}[0], {_name(v)}[1], 0u, false);"
        )
        self._emit(
            f"unsigned int {packed} = __builtin_amdgcn_cvt_pk_bf8_f32("
            f"{_name(v)}[2], {_name(v)}[3], {lo}, true);"
        )
        self._emit(
            f"{res_t} {nice}; __builtin_memcpy(&{nice}, &{packed}, sizeof({nice}));"
        )

    def _op_arith_cvt_pk_i8_f32x4(self, op: Op) -> None:
        """Packed <4 x f32> -> <4 x i8> saturating cvt.

        Per-element ``rintf`` + clamp + cast loop; AMDGPU's pattern
        matcher in hipcc folds the chain into ``v_med3_i32`` plus a
        single ``v_perm_b32`` byte-select on the production path. Same
        semantics as the LLVM lowering's ``llvm.amdgcn.perm`` shape.
        """
        (v,) = op.operands
        nice = _name(op.result)
        res_t = _type_to_hip(op.result.type)
        self._emit(f"{res_t} {nice};")
        for i in range(4):
            r = f"{nice}_r{i}"
            ai = f"{nice}_i{i}"
            self._emit(f"float {r} = rintf({_name(v)}[{i}]);")
            self._emit(f"int {ai} = (int){r};")
            self._emit(f"{ai} = ({ai} < -128) ? -128 : (({ai} > 127) ? 127 : {ai});")
            self._emit(f"{nice}[{i}] = (int8_t){ai};")

    def _op_arith_cvt_f32_to_i8_sat(self, op: Op) -> None:
        # Saturating f32 -> i8 round-to-nearest-even. ``rintf`` honours
        # the current rounding mode (RNE by default), the explicit
        # clamp into [-128, 127] makes the trunc-to-i8 fully defined,
        # and the clamp folds into a single ``v_med3_i32`` on the
        # AMDGPU backend.
        (v,) = op.operands
        rounded = f"{_name(op.result)}_r"
        as_i32 = f"{_name(op.result)}_i"
        self._emit(f"float {rounded} = rintf({_name(v)});")
        self._emit(f"int {as_i32} = (int){rounded};")
        self._emit(
            f"int8_t {_name(op.result)} = (int8_t)({as_i32} < -128 ? -128 : "
            f"({as_i32} > 127 ? 127 : {as_i32}));"
        )

    def _op_arith_cvt_f32_to_u8_sat(self, op: Op) -> None:
        # Saturating f32 -> u8, round-to-nearest-even. The clamp into
        # [0, 255] happens in f32 so the conversion is always in range, and
        # fmaxf turns a NaN into 0, as the LLVM lowering's maxnum does.
        (v,) = op.operands
        rounded = f"{_name(op.result)}_r"
        self._emit(f"float {rounded} = rintf({_name(v)});")
        self._emit(
            f"uint8_t {_name(op.result)} = "
            f"(uint8_t)fminf(fmaxf({rounded}, 0.0f), 255.0f);"
        )

    def _op_arith_rint_f32(self, op: Op) -> None:
        (v,) = op.operands
        self._emit(f"float {_name(op.result)} = rintf({_name(v)});")

    def _op_arith_bitcast(self, op: Op) -> None:
        (v,) = op.operands
        tgt = _type_to_hip(op.result.type)
        # __builtin_bit_cast on same-sized types -> single mov in codegen.
        self._emit(
            f"{tgt} {_name(op.result)}; "
            f"__builtin_memcpy(&{_name(op.result)}, &{_name(v)}, sizeof({tgt}));"
        )

    # -------------------- arith: bitwise / int helpers --------------------

    def _op_arith_not(self, op: Op) -> None:
        # ``arith.not`` is bitwise-NOT, which on an i1 is logical NOT. An i1 is
        # a C++ ``bool``, where ``~`` promotes to int (``~true`` is -2, still
        # true), so an i1 takes ``!``.
        (v,) = op.operands
        negate = "!" if op.result.type == I1 else "~"
        self._emit(
            f"{_type_to_hip(op.result.type)} {_name(op.result)} = {negate}{_name(v)};"
        )

    def _op_arith_xor(self, op: Op) -> None:
        self._binary(op, "^")

    def _op_arith_shl(self, op: Op) -> None:
        self._binary(op, "<<")

    def _op_arith_lshr(self, op: Op) -> None:
        """A logical shift in the operand's own width, as LLVM's ``lshr``:
        ``a`` is read through the unsigned type of its width, so a negative
        i8 or i16 shifts in no sign bits and an i64 keeps its high word.
        """
        a, b = op.operands
        unsigned = _hip_unsigned_int_type(op.name, op.result.type.name)
        result_type = _type_to_hip(op.result.type)
        self._emit(
            f"{result_type} {_name(op.result)} = "
            f"({result_type})(({unsigned}){_name(a)} >> {_name(b)});"
        )

    def _op_arith_umul_hi_i32(self, op: Op) -> None:
        """High 32 bits of i32 * i32 via HIP's ``__umulhi`` builtin."""
        a, b = op.operands
        self._emit(
            f"int {_name(op.result)} = "
            f"(int)__umulhi((unsigned){_name(a)}, (unsigned){_name(b)});"
        )

    # -------------------- memref: typed loads / stores / atomics --------------------

    def _op_memref_global_load_typed(self, op: Op) -> None:
        ptr, idx = op.operands
        cpp_t = _type_to_hip(op.result.type)
        self._emit(f"{cpp_t} {_name(op.result)} = {_name(ptr)}[{_name(idx)}];")

    def _op_memref_global_atomic_add(self, op: Op) -> None:
        """Lower ``global_atomic_add`` via HIP's ``atomicAdd``.

        HIP's ``atomicAdd(ptr, val)`` returns the value at the slot
        before the add -- matches our IR contract (LLVM atomicrmw add
        semantics). Supports i32 and f32; the f32 variant uses the
        gfx940+ ``global_atomic_add_f32`` instruction under the hood.
        """
        ptr, idx, val = op.operands
        cpp_t = _type_to_hip(val.type)
        self._emit(
            f"{cpp_t} {_name(op.result)} = atomicAdd(&{_name(ptr)}[{_name(idx)}], "
            f"{_name(val)});"
        )

    def _op_memref_fence(self, op: Op) -> None:
        """Lower ``memref.fence`` via ``__builtin_amdgcn_fence``."""
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        ordering = _sync_attr(op, "ordering", _FENCE_ORDERINGS)
        self._emit(
            f"__builtin_amdgcn_fence({_HIP_ATOMIC_ORDER[ordering]}, "
            f'"{_HIP_FENCE_SCOPE[scope]}");'
        )

    def _op_memref_global_flag_store(self, op: Op) -> None:
        """Lower ``memref.global_flag_store`` via ``__hip_atomic_store``."""
        ptr, idx, val = op.operands
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        ordering = _sync_attr(op, "ordering", _FLAG_STORE_ORDERINGS)
        self._emit(
            f"__hip_atomic_store(&{_name(ptr)}[{_name(idx)}], {_name(val)}, "
            f"{_HIP_ATOMIC_ORDER[ordering]}, {_HIP_MEMORY_SCOPE[scope]});"
        )

    def _op_memref_global_flag_wait_eq(self, op: Op) -> None:
        """Lower ``memref.global_flag_wait_eq`` to an acquire-load spin loop
        (a relaxed one with the optional ``ordering="monotonic"``)."""
        ptr, idx, expect = op.operands
        scope = _sync_attr(op, "scope", _FENCE_SCOPES)
        ordering = op.attrs.get("ordering", "acquire")
        if ordering not in _FLAG_WAIT_ORDERINGS:
            raise ValueError(f"{op.name}: unknown ordering '{ordering}'")
        self._emit(
            f"while (__hip_atomic_load(&{_name(ptr)}[{_name(idx)}], "
            f"{_HIP_ATOMIC_ORDER[ordering]}, "
            f"{_HIP_MEMORY_SCOPE[scope]}) != {_name(expect)}) {{}}"
        )

    def _op_memref_global_atomic_add_pk_bf16(self, op: Op) -> None:
        """Lower the packed-bf16 atomic add via the AMDGPU builtin.

        Emits ``__builtin_amdgcn_global_atomic_fadd_v2bf16``, the HIP
        counterpart of LLVM's ``llvm.amdgcn.global.atomic.fadd.v2bf16``
        intrinsic. The input is a ``bf16x2`` and the result is the
        pre-add value at the slot.
        """
        ptr, idx, val = op.operands
        self._emit(
            f"bf16x2 {_name(op.result)} = "
            f"__builtin_amdgcn_global_atomic_fadd_v2bf16("
            f"{_name(ptr)} + {_name(idx)}, {_name(val)});"
        )

    def _op_memref_global_atomic_add_pk_f16(self, op: Op) -> None:
        """Lower the packed-fp16 atomic add via the AMDGPU builtin.

        Emits ``__builtin_amdgcn_global_atomic_fadd_v2f16``, the HIP
        counterpart of LLVM's ``llvm.amdgcn.global.atomic.fadd.v2f16``
        intrinsic (gfx940+). The input is a ``half2`` and the result is
        the pre-add value at the slot.
        """
        ptr, idx, val = op.operands
        self._emit(
            f"half2 {_name(op.result)} = "
            f"__builtin_amdgcn_global_atomic_fadd_v2f16("
            f"{_name(ptr)} + {_name(idx)}, {_name(val)});"
        )

    def _op_tile_register_p_from_qk_c(self, op: Op) -> None:
        """HIP debug shim for the P13 register permutation."""
        (qk_c,) = op.operands
        target = op.attrs["target_dtype"]
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(8):
            self._emit(f"{nice}[{i}] = ({target}){_name(qk_c)}[{i}];")

    def _op_memref_cooperative_global_store(self, op: Op) -> None:
        """HIP debug shim for P14 cooperative global store."""
        ptr, addrs, values = op.operands
        n = int(op.attrs["vec"])
        for i in range(n):
            self._emit(f"{_name(ptr)}[{_name(addrs)}[{i}]] = {_name(values)}[{i}];")

    def _op_tile_smem_store_distributed(self, op: Op) -> None:
        """HIP debug shim for P42 distributed LDS publish."""
        smem, values = op.operands
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem_store_distributed before smem_alloc was lowered")
        from ..core.ir import VectorType

        n = values.type.count if isinstance(values.type, VectorType) else 1
        for i in range(n):
            self._emit(f"{storage}[{i}] = {_name(values)}[{i}];")

    def _op_tile_lds_atomic_add(self, op: Op) -> None:
        """Lower ``lds_atomic_add`` via HIP's ``atomicAdd`` on a
        ``__shared__`` slot. The pointer is the LDS storage array
        + the rank-N linear index; ``atomicAdd`` selects the
        ``ds_add_u32`` / ``ds_pk_add_f32`` instruction at codegen.

        The historical implementation
        passed ``_name(smem)`` (the SSA name like ``lds_hist6``)
        rather than the actual ``__shared__`` array
        (``lds_hist6_storage`` from ``smem.op.attrs["_storage"]``);
        the resulting ``hipcc --compile-hip`` failed on
        ``moe_sort_histogram`` with ``use of undeclared identifier
        'lds_hist6'``. Every other smem op in this file routes
        through ``smem.op.attrs["_storage"]`` (see e.g.
        :meth:`_op_tile_smem_store`).
        """
        smem = op.operands[0]
        indices = list(op.operands[1:-1])
        val = op.operands[-1]
        cpp_t = _type_to_hip(val.type)
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("lds_atomic_add before smem_alloc was lowered")
        idx_expr = "][".join(_name(i) for i in indices)
        self._emit(
            f"{cpp_t} {_name(op.result)} = atomicAdd(&{storage}[{idx_expr}], "
            f"{_name(val)});"
        )

    def _op_memref_global_store_typed(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._emit(f"{_name(ptr)}[{_name(idx)}] = {_name(val)};")

    def _op_memref_global_store_vN(self, op: Op) -> None:
        ptr, idx, val = op.operands
        n = int(op.attrs["vec"])
        elem_name = op.attrs.get("elem_type", "f16")
        prefix = _vec_prefix(elem_name, "global_store_vN")
        byte_count = n * (dtype_info(elem_name).encoded_bits // 8)
        align = claimed_align(op, n, element_type(val.type))
        nontemporal = _nontemporal(op)
        if nontemporal:
            require_streaming_arch(op.name, self.arch.gfx)
        if align < byte_count or byte_count & (byte_count - 1):
            if nontemporal:
                raise NotImplementedError(
                    "global_store_vN: the HIP backend does not yet lower "
                    "nontemporal on the memcpy path (under-aligned or "
                    "non-power-of-two payload)"
                )
            self._emit(
                f"__builtin_memcpy("
                f"__builtin_assume_aligned({_name(ptr)} + {_name(idx)}, {align}), "
                f"&{_name(val)}, {byte_count});"
            )
            return
        dst = f"reinterpret_cast<{prefix}{n}*>({_name(ptr)} + {_name(idx)})"
        if nontemporal:
            self._emit(f"__builtin_nontemporal_store({_name(val)}, {dst});")
            return
        self._emit(f"*{dst} = {_name(val)};")

    def _op_memref_global_atomic_add_f32(self, op: Op) -> None:
        ptr, idx, val = op.operands
        self._emit(f"atomicAdd({_name(ptr)} + {_name(idx)}, {_name(val)});")

    # -------------------- tile: LDS vector load / store --------------------

    def _op_tile_smem_load_vN(self, op: Op) -> None:
        smem = op.operands[0]
        indices = op.operands[1:]
        n = int(op.attrs["vec"])
        elem_name = op.attrs.get("elem_type", "f16")
        # Validate rather than silently reinterpreting an unmapped type as f16.
        prefix = _vec_prefix(elem_name, "smem_load_vN")
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem load_vN before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        byte_count = n * (dtype_info(elem_name).encoded_bits // 8)
        if byte_count & (byte_count - 1):
            # Clang rounds vector object sizes up; LDS payloads have no padding.
            self._emit(
                f"{prefix}{n} {_name(op.result)}; "
                f"__builtin_memcpy(&{_name(op.result)}, &{storage}[{idx_str}], {byte_count});"
            )
            return
        self._emit(
            f"{prefix}{n} {_name(op.result)} = "
            f"*reinterpret_cast<const {prefix}{n}*>(&{storage}[{idx_str}]);"
        )

    def _op_tile_smem_store_vN_f32(self, op: Op) -> None:
        # The IR types the value as ``VectorType(F32, n)`` even for n=1,
        # so we always emit the ``f32xN`` vector store (the prologue
        # provides ``f32x1``). For n>1 the reinterpret-cast lets the
        # backend coalesce into ``ds_write_b{64,128}``.
        refusal = _smem_store_vN_f32_op_error(op)
        if refusal:
            raise refusal
        smem = op.operands[0]
        value = op.operands[-1]
        indices = op.operands[1:-1]
        n = int(op.attrs["vec"])
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem store_vN_f32 before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        self._emit(
            f"*reinterpret_cast<f32x{n}*>(&{storage}[{idx_str}]) = {_name(value)};"
        )

    def _op_tile_smem_load_vN_f32(self, op: Op) -> None:
        smem = op.operands[0]
        indices = op.operands[1:]
        n = int(op.attrs["vec"])
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("smem load_vN_f32 before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        self._emit(
            f"f32x{n} {_name(op.result)} = "
            f"*reinterpret_cast<const f32x{n}*>(&{storage}[{idx_str}]);"
        )

    # -------------------- tile: CDNA-specific primitives --------------------

    def _op_tile_buffer_rsrc(self, op: Op) -> None:
        # AMDGPU 128-bit buffer-resource descriptor over a global pointer.
        # The IR types this as ``<4 x i32>`` (a 128-bit token) but at the
        # C++ level the builtin uses the opaque ``__amdgpu_buffer_rsrc_t``
        # (aliased as ``rsrc_t`` in the prologue), which is also what the
        # ``raw_buffer_load/store`` family takes as its first argument.
        # Using the opaque type keeps the bitcast pun out of the user code.
        #
        # Signature on ROCm 7.1 amdclang:
        # ``__builtin_amdgcn_make_buffer_rsrc(void*, short stride,
        # int num_records, int flags)``; later clang takes a 64-bit
        # ``num_records``: ``int64_t`` in LLVM 22 and 23, ``uint64_t`` after.
        #
        # The flags word is the rsrc DWORD3. Its format / out-of-bounds
        # encoding is ISA-specific (the gfx9 value makes every raw buffer
        # access on gfx11 / gfx12 read 0 or drop the write), so it comes from
        # the target's ISA backend -- the same ``buffer_rsrc_word3`` the
        # LLVM-direct path (``lower_llvm._op_tile_buffer_rsrc``) emits. With
        # the right word, out-of-range byte offsets return 0 on load and are
        # dropped on store; without it the compiler can lower buffer loads to
        # unbounded single-dword loads with no bounds check.
        #
        # ``num_records`` is cast to ``(int)``, which either signature accepts;
        # the cast would truncate an i64 byte count, so anything but i32 is
        # refused.
        # The C++ engine refuses with the same text. A constant-space ``ptr``
        # is kept: the HIP signature declares every pointer parameter the same
        # way whatever its ``addr_space``, and the builtin takes a ``void*``.
        nb_ty = op.operands[1].type.name
        if nb_ty != "i32":
            raise ValueError(
                f"buffer_rsrc num_bytes must be i32 in the HIP lowering, got "
                f"{nb_ty}; the HIP lowering casts num_records to (int), so a wider "
                "byte count would be truncated; pass it as i32"
            )
        ptr, num_bytes = op.operands
        # ISA-specific default DWORD3; an explicit per-resource DWORD3
        # (``IRBuilder.buffer_rsrc(word3=)``) overrides it.
        word3 = buffer_rsrc_word3(op, backend_for(self.arch).buffer_rsrc_word3)
        self._emit(
            f"rsrc_t {_name(op.result)} = "
            f"__builtin_amdgcn_make_buffer_rsrc("
            f"(void*){_name(ptr)}, /*stride=*/(short)0, "
            f"/*num_records=*/(int){_name(num_bytes)}, "
            f"/*flags=*/(int)0x{word3:08X});"
        )

    def _op_tile_async_buffer_load_lds(self, op: Op) -> None:
        # The second operand is a ``smem<...>`` value, whose LDS pointer is
        # its ``__shared__`` storage, or an i64 LDS address (from
        # ``smem_addr_of`` / ``smem_ptr_add``, as the LLVM lowering also
        # accepts), cast to a pointer as the addr variant does.
        rsrc, lds_val, voff, soff = op.operands
        dwords = int(op.attrs["dwords"])
        aux = int(op.attrs.get("aux", 0))
        size_bytes = dwords * 4
        if lds_val.type == I64:
            lds_ptr = f"({_name(lds_val)})"
        else:
            storage = lds_val.op.attrs.get("_storage") if lds_val.op else None
            if storage is None:
                raise ValueError("async_buffer_load_lds before smem_alloc was lowered")
            lds_ptr = f"&{storage}[0]"
        # Same builtin-vs-intrinsic distinction as the addr variant above:
        # call the LLVM intrinsic via the prologue's ``_llvm_amdgcn_*``
        # shim so size=12 / size=16 don't trip clang's builtin validator.
        self._emit(
            f"_llvm_amdgcn_raw_ptr_buffer_load_lds("
            f"{_name(rsrc)}, "
            f"(__attribute__((address_space(3))) void*){lds_ptr}, "
            f"{size_bytes}, {_name(voff)}, {_name(soff)}, 0, {aux});"
        )

    def _op_tile_ds_bpermute(self, op: Op) -> None:
        addr, data = op.operands
        self._emit(
            f"int {_name(op.result)} = "
            f"__builtin_amdgcn_ds_bpermute({_name(addr)}, {_name(data)});"
        )

    def _op_tile_ds_bpermute_b64(self, op: Op) -> None:
        """Synthesise the 64-bit ``ds_bpermute`` from two 32-bit calls.

        Mirrors the LLVM lowering's split: take low/high 32 bits, run
        ``__builtin_amdgcn_ds_bpermute`` on each, recombine. AMDGPU
        gfx9 has no native 64-bit ``ds_bpermute``; the IR-level op
        keeps the kernel author's intent visible for future
        backends.
        """
        addr, data = op.operands
        nice = _name(op.result)
        lo = f"{nice}_lo"
        hi = f"{nice}_hi"
        plo = f"{nice}_plo"
        phi = f"{nice}_phi"
        self._emit(f"int {lo} = (int)((uint64_t){_name(data)} & 0xffffffffu);")
        self._emit(f"int {hi} = (int)((uint64_t){_name(data)} >> 32);")
        self._emit(f"int {plo} = __builtin_amdgcn_ds_bpermute({_name(addr)}, {lo});")
        self._emit(f"int {phi} = __builtin_amdgcn_ds_bpermute({_name(addr)}, {hi});")
        self._emit(
            f"int64_t {nice} = ((int64_t)(uint32_t){phi} << 32) | (uint32_t){plo};"
        )

    def _op_tile_mov_dpp(self, op: Op) -> None:
        """``v_mov_b32_dpp`` row-shift via the AMDGPU update_dpp builtin."""
        (data,) = op.operands
        bound_ctrl = bool(op.attrs.get("bound_ctrl", False))
        if "row_shr" in op.attrs:
            shift = int(op.attrs["row_shr"])
            dpp_ctrl = 0x110 | (shift & 0xF)
        else:
            shift = int(op.attrs["row_shl"])
            dpp_ctrl = 0x100 | (shift & 0xF)
        self._emit(
            f"int {_name(op.result)} = __builtin_amdgcn_update_dpp("
            f"{_name(data)}, {_name(data)}, {dpp_ctrl}, 15, 15, "
            f"{1 if bound_ctrl else 0});"
        )

    def _op_tile_dpp_xor(self, op: Op) -> None:
        """In-row XOR shuffle as one ``v_mov_b32_dpp`` (VALU, not LDS).

        :func:`~rocke.core.ir.dpp_xor_ctrl` picks the DPP control word for
        the target. See :meth:`_op_tile_dpp_xor` in ``lower_llvm.py``.
        """
        dpp_ctrl = dpp_xor_ctrl(op, self.arch)
        (data,) = op.operands
        self._emit(
            f"int {_name(op.result)} = __builtin_amdgcn_update_dpp("
            f"{_name(data)}, {_name(data)}, {dpp_ctrl}, 15, 15, 1);"
        )

    def _op_tile_quad_perm(self, op: Op) -> None:
        """Lower an eight-bit DPP quad-permute control word.

        See :meth:`_op_tile_quad_perm` in ``lower_llvm.py``: ``ctrl``
        packs four two-bit lane selectors, so ``0..255`` is the whole
        legal range and out-of-range values are malformed IR. The data and
        the result must be i32: HIP would convert between ``int`` and
        ``float`` without a word.
        """
        ctrl = dpp_ctrl_attr(op)
        (data,) = op.operands
        if not 0 <= ctrl <= 255:
            raise ValueError(f"tile.quad_perm: ctrl must be in 0..255, got {ctrl}")
        self._emit(
            f"int {_name(op.result)} = __builtin_amdgcn_update_dpp("
            f"{_name(data)}, {_name(data)}, {ctrl}, 15, 15, 1);"
        )

    def _op_tile_ds_swizzle_xor(self, op: Op) -> None:
        """``ds_swizzle_b32`` XOR butterfly via SWAP-mode encoding.

        See :meth:`_op_tile_ds_swizzle_xor` in ``lower_llvm.py`` for the
        encoding derivation. ``offset = (xor_mask << 10) | 0x1F``.
        """
        xor_mask = int(op.attrs["xor_mask"])
        offset = (xor_mask << 10) | 0x1F
        (data,) = op.operands
        self._emit(
            f"int {_name(op.result)} = "
            f"__builtin_amdgcn_ds_swizzle({_name(data)}, {offset});"
        )

    def _op_tile_permlane32_swap(self, op: Op) -> None:
        """``v_permlane32_swap_b32`` via inline asm.

        clang doesn't expose a direct builtin for the swap-style permlane;
        use inline asm. The instruction takes two i32 register operands
        and swaps their values across the wave64 32-lane halves.
        """
        lo_in, hi_in = op.operands
        r0, r1 = op.results
        self._emit(f"int {_name(r0)} = {_name(lo_in)};")
        self._emit(f"int {_name(r1)} = {_name(hi_in)};")
        self._emit(
            f'asm volatile("v_permlane32_swap_b32 %0, %1" : '
            f'"+v"({_name(r0)}), "+v"({_name(r1)}));'
        )

    def _op_tile_permlanex16(self, op: Op) -> None:
        """``v_permlanex16_b32`` swap with the ``lane ^ 16`` partner.

        Selector immediates ``0x76543210``/``0xfedcba98`` request source
        lane ``L ^ 16`` for every destination lane; ``fi=true`` reads
        across EXEC so both 16-lane halves see each other. ``old`` is a
        don't-care (all lanes overwritten) so we reuse the input.
        """
        (v,) = op.operands
        self._emit(
            f"int {_name(op.result)} = __builtin_amdgcn_permlanex16("
            f"{_name(v)}, {_name(v)}, 0x76543210u, 0xfedcba98u, false, true);"
        )

    def _op_tile_byte_perm(self, op: Op) -> None:
        """``v_perm_b32`` byte shuffle via ``__builtin_amdgcn_perm``."""
        a, b = op.operands
        sel = int(op.attrs["sel"]) & 0xFFFFFFFF
        self._emit(
            f"int {_name(op.result)} = __builtin_amdgcn_perm("
            f"{_name(a)}, {_name(b)}, {sel}u);"
        )

    def _op_tile_lane_id(self, op: Op) -> None:
        # Wave64 lane index: ``mbcnt.hi(-1, mbcnt.lo(-1, 0))``. The result
        # is a per-lane i32 in [0, 64).
        self._emit(
            f"int {_name(op.result)} = "
            f"__builtin_amdgcn_mbcnt_hi(-1, __builtin_amdgcn_mbcnt_lo(-1, 0));"
        )

    def _op_tile_perm_b32(self, op: Op) -> None:
        """``v_perm_b32`` — in-lane byte select across two VGPRs (pure VALU).

        ``__builtin_amdgcn_perm(src0, src1, sel)`` takes two i32 sources and
        an i32 byte-selector and returns the permuted i32. No cross-lane, no
        LDS, no ``lgkmcnt``.
        """
        src0, src1, sel = op.operands
        self._emit(
            f"int {_name(op.result)} = "
            f"__builtin_amdgcn_perm({_name(src0)}, {_name(src1)}, {_name(sel)});"
        )

    def _op_tile_ds_read_tr16_b64(self, op: Op) -> None:
        # ``ds_read_b64_tr_b16`` -- wave64 transpose-read of a 16x16 tile.
        # AMD's HIP headers expose this as ``__builtin_amdgcn_ds_read_tr16_b64``
        # taking a ``__local`` pointer. We materialise that pointer from
        # the typed smem storage.
        self._require_ds_read_tr("ds_read_tr16_b64")
        smem = op.operands[0]
        indices = op.operands[1:]
        storage = smem.op.attrs.get("_storage")
        if storage is None:
            raise ValueError("ds_read_tr16_b64 before smem_alloc was lowered")
        idx_str = "][".join(_name(i) for i in indices)
        elem = op.attrs.get("elem_type", "f16")
        vec_prefix = {"f16": "f16x", "bf16": "bf16x"}.get(elem, "f16x")
        # Clang 20 does not expose ``ds.read.tr16.b64`` as a builtin -- call
        # the LLVM intrinsic through the prologue's ``_llvm_amdgcn_*`` shim
        # and bitcast the ``<4 x i16>`` raw result to the matching half /
        # bfloat vector. (Matches lower_llvm.py's emit pattern.)
        nice = _name(op.result)
        raw_tmp = f"_trraw_{nice.lstrip('%')}"
        self._emit(
            f"i16x4_raw {raw_tmp} = _llvm_amdgcn_ds_read_tr16_b64("
            f"(const __attribute__((address_space(3))) void*)&{storage}[{idx_str}]);"
        )
        self._emit(f"{vec_prefix}4 {nice}; __builtin_memcpy(&{nice}, &{raw_tmp}, 8);")

    def _op_tile_mfma_f32_16x16x16_bf16(self, op: Op) -> None:
        self._emit_bf16_1k_mfma(
            op, "mfma_f32_16x16x16_bf16", builtin="mfma_f32_16x16x16bf16_1k"
        )

    def _op_tile_mfma_f32_16x16x32_bf16(self, op: Op) -> None:
        # gfx950 K-packed bf16 atom.
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x4 {_name(op.result)} = __builtin_amdgcn_mfma_f32_16x16x32_bf16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    def _op_tile_mfma_f32_32x32x16_bf16(self, op: Op) -> None:
        # gfx950 long-prefill atom used by CK Tile/Triton.
        validate_mfma(op)
        a, b, c = op.operands
        self._emit(
            f"f32x16 {_name(op.result)} = __builtin_amdgcn_mfma_f32_32x32x16_bf16("
            f"{_name(a)}, {_name(b)}, {_name(c)}, 0, 0, 0);"
        )

    # -------------------- vector helpers --------------------

    def _op_vector_concat(self, op: Op) -> None:
        a, b = op.operands
        res_t = _type_to_hip(op.result.type)
        n_a = a.type.count
        n_b = b.type.count
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n_a):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}];")
        for i in range(n_b):
            self._emit(f"{nice}[{n_a + i}] = {_name(b)}[{i}];")

    def _op_vector_insert(self, op: Op) -> None:
        # ``vector.insert(v, scalar, i)`` -> v with v[i] = scalar.
        v, scalar = op.operands
        i = int(op.attrs["index"])
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice} = {_name(v)};")
        self._emit(f"{nice}[{i}] = {_name(scalar)};")

    def _op_vector_pack(self, op: Op) -> None:
        # ``vector.pack`` packs N scalars into <N x elem> via insertelement chain.
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i, comp in enumerate(op.operands):
            self._emit(f"{nice}[{i}] = {_name(comp)};")

    def _op_vector_splat(self, op: Op) -> None:
        (scalar,) = op.operands
        n = int(op.attrs["vec"])
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(scalar)};")

    def _op_vector_select(self, op: Op) -> None:
        mask, lhs, rhs = op.operands
        res_t = _type_to_hip(op.result.type)
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        scalar_mask = not isinstance(mask.type, VectorType)
        for i in range(n):
            cond = _name(mask) if scalar_mask else f"{_name(mask)}[{i}]"
            self._emit(f"{nice}[{i}] = {cond} ? {_name(lhs)}[{i}] : {_name(rhs)}[{i}];")

    def _op_vector_sum(self, op: Op) -> None:
        (v,) = op.operands
        n = v.type.count if isinstance(v.type, VectorType) else 1
        elem_t = v.type.elem.name if isinstance(v.type, VectorType) else v.type.name
        cpp_t = _hip_scalar_type(elem_t)
        nice = _name(op.result)
        self._emit(f"{cpp_t} {nice} = {_name(v)}[0];")
        for i in range(1, n):
            self._emit(f"{nice} = {nice} + {_name(v)}[{i}];")

    def _op_vector_add(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] + {_name(bb)}[{i}];")

    def _op_vector_mul(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] * {_name(bb)}[{i}];")

    def _op_vector_sub(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] - {_name(bb)}[{i}];")

    def _op_vector_and(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] & {_name(bb)}[{i}];")

    def _op_vector_or(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] | {_name(bb)}[{i}];")

    def _op_vector_shl(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] << {_name(bb)}[{i}];")

    def _op_vector_lshr(self, op: Op) -> None:
        # A logical shift in the element's own width, as LLVM's lshr: each lane
        # is read through the unsigned type of that width, so no sign bit is
        # shifted in and no bit above the element is dropped.
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        elem = (
            op.result.type.elem
            if isinstance(op.result.type, VectorType)
            else op.result.type
        )
        unsigned = _hip_unsigned_int_type(op.name, elem.name)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(
                f"{nice}[{i}] = (({unsigned}){_name(a)}[{i}]) >> {_name(bb)}[{i}];"
            )

    def _op_vector_smax(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(
                f"{nice}[{i}] = ({_name(a)}[{i}] > {_name(bb)}[{i}]) ? "
                f"{_name(a)}[{i}] : {_name(bb)}[{i}];"
            )

    def _op_vector_smin(self, op: Op) -> None:
        a, bb = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(
                f"{nice}[{i}] = ({_name(a)}[{i}] < {_name(bb)}[{i}]) ? "
                f"{_name(a)}[{i}] : {_name(bb)}[{i}];"
            )

    def _op_vector_cmp(self, op: Op) -> None:
        a, bb = op.operands
        refusal = _vector_cmp_error(op.attrs, a.type, bb.type)
        if refusal:
            raise refusal
        pred = op.attrs.get("pred", "lt")
        cmap = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = {_name(a)}[{i}] {cmap[pred]} {_name(bb)}[{i}];")

    def _op_vector_trunc(self, op: Op) -> None:
        (v,) = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        elem_cpp = _type_to_hip(op.result.type.elem)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = ({elem_cpp}){_name(v)}[{i}];")

    def _op_vector_sext(self, op: Op) -> None:
        (v,) = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        elem_cpp = _type_to_hip(op.result.type.elem)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = ({elem_cpp}){_name(v)}[{i}];")

    def _op_vector_fma(self, op: Op) -> None:
        a, bb, cc = op.operands
        n = op.result.type.count if isinstance(op.result.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        if op.result.type.elem.name == "f64":
            for i in range(n):
                self._emit(
                    f"{nice}[{i}] = fma({_name(a)}[{i}], "
                    f"{_name(bb)}[{i}], {_name(cc)}[{i}]);"
                )
            return
        for i in range(n):
            self._emit(
                f"{nice}[{i}] = fmaf((float){_name(a)}[{i}], "
                f"(float){_name(bb)}[{i}], (float){_name(cc)}[{i}]);"
            )

    def _op_vector_reduce_max(self, op: Op) -> None:
        (v,) = op.operands
        n = v.type.count if isinstance(v.type, VectorType) else 1
        elem_t = v.type.elem.name if isinstance(v.type, VectorType) else v.type.name
        cpp_t = _hip_scalar_type(elem_t)
        nice = _name(op.result)
        self._emit(f"{cpp_t} {nice} = {_name(v)}[0];")
        for i in range(1, n):
            self._emit(
                f"{nice} = ({_name(v)}[{i}] > {nice}) ? {_name(v)}[{i}] : {nice};"
            )

    def _op_vector_trunc_f32_to(self, op: Op) -> None:
        # ``vector.trunc_f32_to`` (target carried by attr) -- the modern
        # replacement for ``vector.trunc_f32_to_f16``. Same per-element
        # cast loop, but the target type is read from the result.
        (v,) = op.operands
        n = v.type.count if isinstance(v.type, VectorType) else 1
        res_t = _type_to_hip(op.result.type)
        elem_cpp = _hip_scalar_type(op.attrs.get("target", "f16"))
        nice = _name(op.result)
        self._emit(f"{res_t} {nice};")
        for i in range(n):
            self._emit(f"{nice}[{i}] = ({elem_cpp}){_name(v)}[{i}];")

    # -------------------- control flow: function-level --------------------

    def _op_cf_return(self, op: Op) -> None:
        self._emit("return;")

    # -------------------- control flow --------------------

    def _op_scf_for(self, op: Op) -> None:
        refusal = _scf_for_error(op)
        if refusal is not None:
            raise refusal
        num_iter = op.attrs.get("num_iter_args", 0)
        lower = op.operands[0]
        upper = op.operands[1]
        step = op.operands[2]
        iter_inits = op.operands[3 : 3 + num_iter]
        iter_meta = op.attrs.get("iter_args", [])
        iv_name = op.attrs["iv"][1:]
        iv_ty = _hip_scalar_type(op.attrs["iv_type"])

        def cpp_type_for(type_name: str) -> str:
            if type_name.startswith("vec<f32x"):
                inner = type_name[len("vec<f32x") : -1]
                return f"f32x{int(inner)}"
            if type_name.startswith("vec<f16x"):
                inner = type_name[len("vec<f16x") : -1]
                return f"f16x{int(inner)}"
            return _HIP_TYPE.get(type_name, "auto")

        # Declare for-op results in the enclosing scope so subsequent uses see them.
        for meta, result in zip(iter_meta, op.results):
            self._emit(f"{cpp_type_for(meta['type'])} {_name(result)};")

        # Inner C++ block: iter_args, the loop, and assignment back to results.
        self._emit("{")
        self._push_indent()
        for meta, init in zip(iter_meta, iter_inits):
            self._emit(
                f"{cpp_type_for(meta['type'])} {meta['name'][1:]} = {_name(init)};"
            )
        self._emit(
            f"for({iv_ty} {iv_name} = {_name(lower)}; {iv_name} < {_name(upper)}; {iv_name} += {_name(step)}) {{"
        )
        self._push_indent()
        self.lower_region(op.regions[0])
        self._pop_indent()
        self._emit("}")
        for meta, result in zip(iter_meta, op.results):
            self._emit(f"{_name(result)} = {meta['name'][1:]};")
        self._pop_indent()
        self._emit("}")

    def _op_scf_yield(self, op: Op) -> None:
        # Map each yielded value to the corresponding iter_arg variable.
        # The lowering matches the yielded values to the for op's iter_args
        # attr positionally; _scf_for_error has checked that this yield ends
        # the loop body and gives one value per iter_args entry.
        parent_for = _find_enclosing_for(self.kernel.body, op)
        if parent_for is None:
            raise ValueError(_ORPHAN_YIELD_ERROR)
        meta = parent_for.attrs.get("iter_args", [])
        for m, v in zip(meta, op.operands):
            self._emit(f"{m['name'][1:]} = {_name(v)};")

    def _op_scf_if(self, op: Op) -> None:
        error = _scf_if_error(op)
        if error is not None:
            raise ValueError(error)
        (cond,) = op.operands
        self._emit(f"if({_name(cond)}) {{")
        self._push_indent()
        self.lower_region(op.regions[0])
        self._pop_indent()
        self._emit("}")

    def _op_scf_if_else(self, op: Op) -> None:
        # The results are variables declared before the ``if``; the
        # ``scf.yield`` that ends each branch assigns them.
        # First: the rule checks the condition and branch counts read below.
        then_yield, else_yield = _if_else_yields(op)
        (cond,) = op.operands
        for result in op.results:
            self._emit(f"{_type_to_hip(result.type)} {_name(result)};")
        self._emit(f"if({_name(cond)}) {{")
        self._lower_if_else_branch(op, op.regions[0], then_yield)
        self._emit("} else {")
        self._lower_if_else_branch(op, op.regions[1], else_yield)
        self._emit("}")

    def _lower_if_else_branch(self, op: Op, region: Region, yld: Optional[Op]) -> None:
        """Lower one branch of the scf.if_else ``op``; its closing ``yld``
        (None when ``op`` has no results) becomes assignments to the results."""
        self._push_indent()
        if yld is None:
            self.lower_region(region)
        else:
            for body_op in region.ops[:-1]:
                self.lower_op(body_op)
            for result, value in zip(op.results, yld.operands):
                self._emit(f"{_name(result)} = {_name(value)};")
        self._pop_indent()


def _find_enclosing_for(region: Region, target: Op) -> Optional[Op]:
    for op in region.ops:
        if op.name == "scf.for":
            for r in op.regions:
                if any(body_op is target for body_op in r.ops):
                    return op
                found = _find_enclosing_for(r, target)
                if found is not None:
                    return found
        else:
            for r in op.regions:
                found = _find_enclosing_for(r, target)
                if found is not None:
                    return found
    return None


def _extra_vector_declarations(kernel: KernelDef) -> list[str]:
    """Declare encountered widths absent from the fixed compatibility prologue."""
    declarations: dict[str, str] = {}

    def visit_type(t: Type) -> None:
        if isinstance(t, PtrType):
            visit_type(t.pointee)
        elif isinstance(t, SmemType):
            visit_type(t.elem)
        elif isinstance(t, VectorType):
            name = _type_to_hip(t)
            prefix = (
                "boolx"
                if t.elem.name == "i1"
                else _vec_prefix(t.elem.name, "vector type")
            )
            scalar = "int8_t" if prefix == "i8x" else _hip_scalar_type(t.elem.name)
            if f"_ROCKE_VEC({scalar}, {prefix}, {t.count})" not in HIP_PROLOGUE:
                declarations[name] = (
                    f"using {name} = {scalar} __attribute__((ext_vector_type({t.count})));"
                )

    def visit_region(region: Region) -> None:
        for op in region.ops:
            for value in (*op.operands, *op.results):
                visit_type(value.type)
            for child in op.regions:
                visit_region(child)

    for param in kernel.params:
        visit_type(param.type)
    visit_region(kernel.body)
    return list(declarations.values())


def lower_kernel_to_hip(
    kernel: KernelDef,
    *,
    launch_bounds: Optional[int] = None,
    include_prologue: bool = True,
    arch: Optional[str] = None,
) -> str:
    """Return a compilable HIP source for ``kernel``.

    The output is:
    1. The :data:`HIP_PROLOGUE` (typedefs + ``<hip/hip_runtime.h>``
    include + AMDGPU vector typedefs). Disable with
    ``include_prologue=False`` for embedding into a larger TU that already
    has the shared prologue. Required per-kernel vector typedefs are still
    emitted.
    2. The kernel's ``__global__`` signature, derived from
    :attr:`KernelDef.params`. Pointer params get ``__restrict__``;
    ``__launch_bounds__`` is taken from
    :attr:`KernelDef.max_workgroup_size` unless the caller
    overrides via ``launch_bounds``.
    3. The lowered kernel body, including any ``__shared__`` declarations
    emitted by ``tile.smem_alloc`` ops.

    Mirrors what CK Tile templates expand to after the
    instantiator runs: a single ``__global__`` function with explicit
    inline assembly / builtin calls. Useful for human inspection,
    diff-ing against a hand-written CK Tile kernel, and as a debug
    target for the rocke IR.

    ``arch`` selects the architecture seam that drives the arch-keyed
    decisions: the ``s_waitcnt`` encoding (gfx9/10 split-VMCNT vs gfx11
    contiguous), the MMA-builtin family (MFMA on CDNA, WMMA C++ builtins on
    RDNA/wave32 gfx1151), and whether ``ds_read_*_tr_*`` is available. It
    defaults to :data:`_DEFAULT_HIP_ARCH` (``gfx950``) so existing callers and
    the byte-identical CDNA baseline are preserved.
    """

    if launch_bounds is None:
        launch_bounds = kernel.max_workgroup_size

    sig_args = []
    for param in kernel.params:
        t = _type_to_hip(param.type)
        if "*" in t:
            sig_args.append(f"{t} __restrict__ {param.name}")
        else:
            sig_args.append(f"{t} {param.name}")
    signature = ", ".join(sig_args)
    # ``extern "C"`` keeps the kernel symbol name unmangled in the
    # emitted device ELF. Without it, hipcc / clang's C++ name mangler
    # produces something like ``_Z<len><name>P<arg-types>`` which the
    # run_manifest runner cannot look up (it keys off the IR's
    # ``KernelDef.name``).
    head = (
        f'extern "C" __global__ __launch_bounds__({int(launch_bounds)})\n'
        f"void {kernel.name}({signature})\n{{"
    )

    lowerer = _Lowerer(kernel, arch=arch)
    lowerer.lower_region(kernel.body)

    smem_block = "\n".join(lowerer.smem_decls)
    body_block = "\n".join(lowerer.lines)

    parts: List[str] = []
    if include_prologue:
        parts.append(HIP_PROLOGUE)
    parts.extend(_extra_vector_declarations(kernel))
    if lowerer.gpu_check_word is not None:
        parts.append(f"__device__ int {lowerer.gpu_check_word};")
    parts.append(head)
    if smem_block:
        parts.append(smem_block)
    parts.append(body_block)
    parts.append("}")
    return "\n".join(parts)
