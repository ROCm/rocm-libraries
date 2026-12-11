# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A small Python IR for the CK DSL.

Kernels and their bodies are first-class Python data structures (SSA
values, ops, regions), not C++ text in an f-string. Each operation
produces an SSA `Value` with a `Type`; control flow ops (`scf.for`)
carry nested `Region`s of ops.

The IR keeps its high-level CK Tile vocabulary (`tile.smem_alloc`,
`tile.smem_load_v4`, `tile.mfma_f32_16x16x16_f16`, `tile.sync`)
distinct from low-level loads/stores. A printer renders the IR in an
MLIR-like text form for inspection; a separate lowering pass walks the
IR to emit HIP.

Design constraints:
- No external dependencies; standard library only.
- Each Op records its source span (file/line) so the lowering can emit
 comments tying generated lines back to the Python authoring site.
- SSA values are uniquely named per kernel; the builder hands out
 `%vN` style identifiers.
"""

from __future__ import annotations

import enum
import operator
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import gcd as _gcd
from typing import Any, Optional

from .arch import target as _arch
from .cxx_keywords import CXX_KEYWORDS
from .dtypes import UNSIGNED_INTEGER_DTYPES, DTypeCategory, dtype_info, dtype_names
from .intexpr import IntExpr, relation_json
from .param_facts import (
    FACT_WORDS,
    LOWER_WORDS,
    UPPER_WORDS,
    bound_text,
    declaration_errors,
    int_type_limits,
    is_plain_int,
    stored_int,
    two_bounds_refusals,
)
from .storage import SCALE_ENCODINGS
from .value_sources import (
    ARITHMETIC,
    ASSUME_RANGE_OP,
    THREAD_ID_OP,
    Sources,
    first_unchecked_arithmetic,
    loaded_directly,
    sources_of,
    value_text,
)

# ----------------------------- Types --------------------------------------


@dataclass(frozen=True)
class Type:
    name: str

    def __repr__(self) -> str:
        return self.name


I1 = Type("i1")
I4 = Type("i4")
U4 = Type("u4")
U8 = Type("u8")
I8 = Type("i8")
I16 = Type("i16")
I32 = Type("i32")
I64 = Type("i64")
BF16 = Type("bf16")
F16 = Type("f16")
F32 = Type("f32")
TF32 = Type("tf32")
F64 = Type("f64")
FP8E4M3 = Type("fp8e4m3")
BF8E5M2 = Type("bf8e5m2")
FP4E2M1 = Type("fp4e2m1")
FP6E2M3 = Type("fp6e2m3")
FP6E3M2 = Type("fp6e3m2")
E8M0 = Type("e8m0")
E5M3 = Type("e5m3")


def dtype_to_ir_type(dtype: str) -> Type:
    """Resolve a logical type without claiming scalar operation support.

    Packed memory is described separately; a low-bit type is never an I8 alias.
    """
    info = dtype_info(dtype)
    types = {
        "i1": I1,
        "i4": I4,
        "u4": U4,
        "u8": U8,
        "i8": I8,
        "i16": I16,
        "i32": I32,
        "i64": I64,
        "fp16": F16,
        "bf16": BF16,
        "fp32": F32,
        "tf32": TF32,
        "fp64": F64,
        "fp8e4m3": FP8E4M3,
        "bf8e5m2": BF8E5M2,
        "fp4e2m1": FP4E2M1,
        "fp6e2m3": FP6E2M3,
        "fp6e3m2": FP6E3M2,
        "e8m0": E8M0,
        "e5m3": E5M3,
    }
    if info.name not in types:
        raise ValueError(f"no logical IR type for dtype {info.name!r}")
    return types[info.name]


# AMDGPU buffer-load cache-policy bits: the AUX operand of the
# ``raw_ptr_buffer_load[_lds]`` intrinsics. Pass one of these constants as the
# ``coherency`` argument to ``async_buffer_load_lds_addr`` / ``buffer_load_vN_*``.
# Bit 0 (1) is GLC on gfx90a and SC0 on gfx942 / gfx950; bit 1 (2) is SLC on
# gfx90a and NT on gfx942 / gfx950. On gfx942 / gfx950, SC0 selects the coherence
# scope and NT marks the data as streaming; for loads, NT caches the same with or
# without SC0.
CACHE_ALL = 0  # no bits: the default caching
CACHE_GLOBAL = 1  # GLC / SC0
CACHE_STREAM = 2  # SLC / NT: streaming (non-temporal) data
NON_TEMPORAL = 3  # GLC + SLC / SC0 + NT
#
# Not the same thing as ``TemporalHint.STREAMING`` on ``global_load_vN`` /
# ``global_store_vN``. That hint emits LLVM ``!nontemporal`` and the backend
# picks the bits per arch: on gfx942 / gfx950 it sets NT only, i.e. the bits
# of CACHE_STREAM, NOT NON_TEMPORAL (which also sets SC0).

# Policy names, as kernel spec fields spell them (e.g. ``kv_cache_policy``).
CACHE_POLICY_NAMES = ("all", "global", "stream", "nt")


def cache_policy_from_name(name: str) -> int:
    """The cache-policy bits of a :data:`CACHE_POLICY_NAMES` name: "all" ->
    :data:`CACHE_ALL`, "global" -> :data:`CACHE_GLOBAL`, "stream" ->
    :data:`CACHE_STREAM`, "nt" -> :data:`NON_TEMPORAL`.

    C twin: ``rocke_cache_policy_from_name`` in ``rocke/ir.h``.
    """
    bits = dict(
        zip(CACHE_POLICY_NAMES, (CACHE_ALL, CACHE_GLOBAL, CACHE_STREAM, NON_TEMPORAL))
    )
    if name not in bits:
        raise ValueError(
            f"cache policy must be one of {', '.join(CACHE_POLICY_NAMES)} (got {name!r})"
        )
    return bits[name]


class TemporalHint(enum.Enum):
    """Temporal-locality intent for ``global_load_vN`` / ``global_store_vN``.

    A semantic hint, not raw cache bits: the backend chooses the bits per
    arch. Lowering accepts STREAMING only on :data:`STREAMING_ARCHS`.
    C twin: ``rocke_temporal_hint_t`` in ``rocke/ir.h``.
    """

    DEFAULT = "default"  # the existing cache policy; IR unchanged
    STREAMING = "streaming"  # read/written once; lowers to LLVM !nontemporal


# Targets whose STREAMING lowering is validated (LLVM ``!nontemporal`` -> the
# ``nt`` bit). Other admitted targets map ``!nontemporal`` to different cache
# bits (gfx90a ``glc slc``, gfx1151 ``slc dlc``, gfx1201 ``th:TH_*_NT``) or
# are unverified (gfx1250), so every lowerer rejects the hint there. Mirrored
# in the C++ lowerers (``lower_llvm/mem.cpp``, ``lower_hip/lower_hip_mem.cpp``).
STREAMING_ARCHS = ("gfx942", "gfx950")


def require_streaming_arch(op_name: str, gfx: str) -> None:
    """Reject a STREAMING op lowered for a target outside STREAMING_ARCHS."""
    if gfx not in STREAMING_ARCHS:
        raise ValueError(
            f"{op_name}: temporal_hint STREAMING requires gfx942 or gfx950, got {gfx}"
        )


def dpp_ctrl_attr(op: "Op", key: str = "ctrl") -> int:
    """Return the validated int attribute ``key`` of a one-operand i32 DPP op.

    Shared by both Python lowerers for ``tile.quad_perm`` (``key="ctrl"``)
    and ``tile.dpp_xor`` (``key="xor_mask"``, through :func:`dpp_xor_ctrl`).
    The builders already guarantee all of this; the lowerers check again
    because IR can reach them without a builder (hand-built, deserialized, or
    rewritten by a pass). The checks, in order:

    * anything but exactly one operand and one result is a ``ValueError``;
    * non-i32 data or a non-i32 result is a ``ValueError`` (the DPP move is
      32-bit, f32 callers bitcast first, and HIP would otherwise convert
      between ``int`` and ``float`` silently);
    * a missing ``key`` is a ``KeyError``;
    * a ``key`` value that is not exactly ``int`` (``bool``, ``float``,
      ``str``) is a ``TypeError``; it is never coerced into a control word.

    The per-op range check stays with each lowerer. Mirrored in the C++
    lowerers (``lower_llvm/crosslane.cpp``, ``lower_hip/lower_hip_mma.cpp``),
    which return ``ROCKE_ERR_VALUE`` / ``ROCKE_ERR_KEY`` / ``ROCKE_ERR_TYPE``.
    """
    if len(op.operands) != 1 or len(op.results) != 1:
        raise ValueError(
            f"{op.name} expects one operand and one result, got "
            f"{len(op.operands)} and {len(op.results)}"
        )
    (data,) = op.operands
    if data.type.name != "i32":
        raise ValueError(f"{op.name} requires i32 data, got {data.type.name}")
    if op.result.type.name != "i32":
        raise ValueError(f"{op.name} requires an i32 result, got {op.result.type.name}")
    if key not in op.attrs:
        raise KeyError(f"{op.name}: missing '{key}'")
    value = op.attrs[key]
    if type(value) is not int:
        raise TypeError(f"{op.name}: {key} must be an int, got {type(value).__name__}")
    return value


# DPP control word of each XOR mask that has a register-only (VALU) encoding
# on a target without ``row_xmask`` -- the gfx9 CDNA family (gfx90a, gfx942,
# gfx950). Each entry makes lane ``i`` of every 16-lane row read lane
# ``i ^ mask`` of the same row, exactly, for any data:
#
# * 1, 2, 3: ``quad_perm`` (lane ``4q + j`` reads ``4q + (j ^ mask)``);
# * 7: ``row_half_mirror`` (lane ``j`` of an 8-lane half-row reads ``7 - j``,
#   and ``7 - j == j ^ 7`` for ``j`` in 0..7);
# * 8: ``row_ror:8`` (rotating 16 lanes by 8 flips lane bit 3);
# * 15: ``row_mirror`` (``15 - j == j ^ 15`` for ``j`` in 0..15).
#
# Every other mask in 1..15 needs ``row_xmask`` (gfx10 and later) or the LDS
# path (``ds_swizzle``), so it is rejected on these targets. Mirrored in C++
# (``rocke_i_dpp_xor_ctrl`` in ``core/ir/ir_flow.cpp``).
DPP_XOR_CTRL_NO_ROW_XMASK = {
    1: 0xB1,  # quad_perm [1, 0, 3, 2]
    2: 0x4E,  # quad_perm [2, 3, 0, 1]
    3: 0x1B,  # quad_perm [3, 2, 1, 0]
    7: 0x141,  # row_half_mirror
    8: 0x128,  # row_ror:8
    15: 0x140,  # row_mirror
}


def dpp_xor_ctrl(op: "Op", arch) -> int:
    """Return the DPP control word that lowers ``tile.dpp_xor`` on ``arch``.

    Shared by both Python lowerers. ``arch`` is the
    :class:`~rocke.core.arch.target.ArchTarget` being lowered for. The op is
    validated as in :func:`dpp_ctrl_attr` (``xor_mask`` in place of
    ``ctrl``), and ``xor_mask`` outside 1..15 is a ``ValueError``: the
    partner would leave the 16-lane row. Then:

    * with ``row_xmask`` (gfx10 and later, gfx1250 included) the control is
      ``0x160 | xor_mask``, for every mask;
    * without it (gfx9 CDNA) the control comes from
      :data:`DPP_XOR_CTRL_NO_ROW_XMASK`; any other mask is a ``ValueError``
      that names the supported masks and points at ``warp_shuffle_xor``.
    """
    mask = dpp_ctrl_attr(op, "xor_mask")
    if not 1 <= mask <= 15:
        raise ValueError(f"{op.name}: xor_mask must be in 1..15, got {mask}")
    if arch.has_dpp_row_xmask:
        return 0x160 | mask
    ctrl = DPP_XOR_CTRL_NO_ROW_XMASK.get(mask)
    if ctrl is None:
        raise ValueError(
            f"{op.name}: xor_mask {mask} has no register-only DPP encoding on "
            f"{arch.gfx} (no row_xmask); masks 1, 2, 3, 7, 8 and 15 do. Use "
            f"warp_shuffle_xor (ds_swizzle) for this mask"
        )
    return ctrl


def _streaming(temporal_hint: TemporalHint) -> bool:
    """True for STREAMING; any value that is not a TemporalHint is rejected."""
    if not isinstance(temporal_hint, TemporalHint):
        raise TypeError(f"temporal_hint must be a TemporalHint, got {temporal_hint!r}")
    return temporal_hint is TemporalHint.STREAMING


# LLVM ``syncscope`` values accepted by the cross-workgroup fence / flag ops.
# ``system`` renders as the empty (default) scope.
_FENCE_SCOPES = ("workgroup", "agent", "system")
# Orderings each op accepts; the verifier checks serialized IR against these.
_FENCE_ORDERINGS = ("acquire", "release", "acq_rel", "seq_cst")
_FLAG_STORE_ORDERINGS = ("monotonic", "release", "seq_cst")
_FLAG_WAIT_PREDS = ("eq", "sge")
_COMM_PROVIDERS = ("cco",)

# Element types an LDS vector access (``smem_load_vN`` and ``smem_store_vN``)
# admits, in the order its refusal lists them. One list for both directions
# keeps the pair symmetric: whatever one stores as a vector can be loaded back.
_SMEM_VECTOR_ELEMENTS = (
    "f16",
    "bf16",
    "i16",
    "f32",
    "i32",
    "tf32",
    "f64",
    "i64",
    "fp8e4m3",
    "bf8e5m2",
    "i8",
)


def _require_smem_vector_element(access: str, elem_name: str) -> None:
    """Refuse an LDS vector ``access`` of an element outside ``_SMEM_VECTOR_ELEMENTS``."""
    if elem_name not in _SMEM_VECTOR_ELEMENTS:
        raise ValueError(
            f"{access} supports {' / '.join(_SMEM_VECTOR_ELEMENTS)}, got {elem_name}"
        )


def _smem_store_lanes_error(
    store: str, value_type: Type, width: int, width_param: str
) -> str | None:
    """The error for an LDS ``store`` of ``width`` elements whose value has
    another lane count (a scalar has one), or None when they match.

    The lowerings store the value as a ``width``-element vector, so a value of
    any other lane count would be stored as a type it does not have. The
    builder names the width ``n`` and serialized IR names it ``vec``
    (``width_param``); the C++ engine (``rocke_i_smem_store_lanes_error``)
    reports the same texts.
    """
    lanes = lane_count(value_type)
    if lanes != width:
        return f"{store} failed - lanes={lanes}, expected {width_param}={width}"
    return None


def _vec_width(op: Op) -> int | None:
    """The ``vec`` attribute of the built LDS vector op ``op``, its width in
    elements, or None when it has none or it is not a plain integer."""
    width = op.attrs.get("vec")
    if not isinstance(width, int) or isinstance(width, bool):
        return None
    return width


def _smem_store_vN_op_error(op: Op) -> str | None:
    """:func:`_smem_store_lanes_error` for a built ``tile.smem_store_vN`` op,
    whose last operand is the stored value and whose ``vec`` attribute is its
    width: serialized IR reaches the verifier and the lowerings without passing
    the builder, so they all use this rule. An op without operands or without
    an integer ``vec`` has no width to compare here (C++ engine:
    ``rocke_i_smem_store_vN_op_error``)."""
    width = _vec_width(op)
    if not op.operands or width is None:
        return None
    return _smem_store_lanes_error(op.name, op.operands[-1].type, width, "vec")


def _type_name_message(what: str, param: str, type_name: str, expected: str) -> str:
    """The text of every refusal of an operand by its type that the IR rules
    make: ``what`` failed because its ``param`` is ``type_name`` where
    ``expected`` (prose) is required. Each such refusal is a ``TypeError``
    (``ROCKE_ERR_TYPE``); the C++ engine's ``rocke_i_type_name_message``
    writes the same text."""
    return f"{what} failed - {param}={type_name!r}, expected {expected}"


def _value_element_error(
    access: str, value_type: object, value_index: int, expected: str
) -> str | None:
    """The error for an LDS store ``access`` whose value (operand
    ``value_index``, of type ``value_type``) is not a scalar or vector of
    ``expected`` elements, or None when it is. The store records, and
    its lowerings emit, an access of ``expected`` elements, so the callers
    raise it as a ``TypeError``. A value with no type is refused first, with
    the operand rule's text (:func:`_untyped_value_message`), before its
    element type is read. The C++ engine (``rocke_i_value_element_error``)
    reports the same texts."""
    untyped = _untyped_value_message(
        value_type, f"{access} operand", value_index, "an IR type"
    )
    if untyped is not None:
        return untyped
    element = element_type(value_type).name
    if element == expected:
        return None
    return _type_name_message(access, "value element type", element, expected)


def _smem_store_vN_f32_error(
    store: str,
    value_type: object,
    value_index: int,
    width: int | None,
    width_param: str,
) -> TypeError | ValueError | None:
    """The refusal, for its caller to raise, of an f32 epilogue LDS ``store``
    (``smem_store_vN_f32``) of its operand ``value_index``, a value of type
    ``value_type`` and ``width`` lanes, or None when it is sound: the value is
    typed and holds f32 (:func:`_value_element_error`, a ``TypeError``) and
    has ``width`` lanes
    (:func:`_smem_store_lanes_error`, a ``ValueError``; not checked when
    ``width`` is None). The builder names the width ``n`` and serialized IR
    ``vec`` (``width_param``). The C++ engine
    (``rocke_i_smem_store_vN_f32_error``) returns the matching status and text.
    """
    error = _value_element_error(store, value_type, value_index, "f32")
    if error:
        return TypeError(error)
    if width is None:
        return None
    error = _smem_store_lanes_error(store, value_type, width, width_param)
    return ValueError(error) if error else None


def _smem_store_vN_f32_op_error(op: Op) -> TypeError | ValueError | None:
    """:func:`_smem_store_vN_f32_error` for a built ``tile.smem_store_vN_f32``
    op, whose last operand is the stored value and whose ``vec`` attribute is
    its width. Serialized IR reaches the verifier and the lowerings without
    passing the builder, so they all use this rule (C++ engine:
    ``rocke_i_smem_store_vN_f32_op_error``)."""
    if not op.operands:
        return None
    value_index = len(op.operands) - 1
    return _smem_store_vN_f32_error(
        op.name, op.operands[value_index].type, value_index, _vec_width(op), "vec"
    )


def _is_flag_ptr(t: "Type") -> bool:
    """True for the ``ptr<i32,global>`` a cross-workgroup flag op addresses.

    Both lowerers hard-code an i32 element (LLVM GEPs ``i32``; HIP indexes
    the pointer's own element type), so any other pointee would make the two
    disagree on the flag's address and width.
    """
    return isinstance(t, PtrType) and t.space == "global" and t.pointee.name == "i32"


# ``arith.cmp`` predicates: the signed orderings, equality, and one unsigned
# ordering (``ult``, which reads both operands as unsigned at their width).
_INT_CMP_PREDICATES = ("lt", "le", "gt", "ge", "eq", "ne", "ult")
# The integer element types: the integers and ``i1``, the types LLVM's integer
# ops (``icmp``, the bitwise ops and shifts) are defined on. ``arith.cmp`` and
# ``vector.cmp`` compare them (floats compare with ``arith.fcmp``), and the
# bitwise ops and shifts (_INTEGER_ELEMENT_OPS) take them. The C++ engine's
# twin is ``rocke_i_is_integer_type_name``.
_INTEGER_ELEMENT_TYPES = dtype_names(DTypeCategory.INTEGER) + dtype_names(
    DTypeCategory.PREDICATE
)
# The operand types ``arith.fcmp`` compares: the float types the IR computes in
# (LLVM half, bfloat, float and double). fp8 and tf32 values are carried in
# integer storage, so an fcmp of them would compare integers. The C++ engine's
# twin is ``k_fcmp_operand_types``.
_FCMP_OPERAND_TYPES = ("f16", "bf16", "f32", "f64")
# ``vector.cmp`` predicates: the signed orderings and equality, lane by lane
# (unsigned elements compare as unsigned). It has no unsigned form.
_VECTOR_CMP_PREDICATES = ("lt", "le", "gt", "ge", "eq", "ne")
# ``arith.fcmp`` predicates: the ordered compares, ``ord`` (neither operand is
# NaN) and ``uno`` (either is).
_FCMP_PREDICATES = ("olt", "ole", "ogt", "oge", "oeq", "one", "ord", "uno")
# ``arith.add`` overflow flag: ``nsw`` (no signed wrap, the default when the
# attr is absent) or ``nuw`` (no unsigned wrap).
_INT_ADD_WRAPS = ("nsw", "nuw")


def _missing_attr_message(op_name: str, key: str) -> str:
    """The refusal of an ``op_name`` op without its required attr ``key``. The
    verifier's required-attr check and the compare rules report it; the C++
    engine's ``rocke_i_missing_attr_message`` writes the same text."""
    return f"op {op_name!r} missing required attr {key!r}"


def _string_attr_error(
    attrs: Mapping[str, Any],
    op_name: str,
    key: str,
    allowed: Sequence[str],
    not_a_string: str,
    *,
    required: bool = False,
) -> str | None:
    """The error for the string attr ``key`` of an ``op_name`` op with
    ``attrs``, or None when it is one of ``allowed``, or absent and not
    ``required``.

    ``not_a_string`` is the error for a value of another kind. The C++ engine's
    ``string_attr_error`` is its twin; the width rule of the unsigned forms
    (``nuw``, ``ult``) is its callers'.
    """
    if key not in attrs:
        return _missing_attr_message(op_name, key) if required else None
    value = attrs[key]
    if not isinstance(value, str):
        return not_a_string
    if value not in allowed:
        return f"{op_name}: unknown {key} '{value}'"
    return None


def _unsigned_form_width_error(
    attrs: Mapping[str, Any],
    op_name: str,
    key: str,
    unsigned_value: str,
    operand_type: str,
) -> str | None:
    """The error for the unsigned form ``unsigned_value`` of the string attr
    ``key`` in an ``op_name`` op's ``attrs`` (``arith.add``'s ``nuw``,
    ``arith.cmp``'s ``ult``) on operands of type ``operand_type`` (a type
    name), or None: the unsigned forms take the builders' operands, i32 or
    i64. The C++ engine's ``unsigned_form_width_error`` writes the same text.
    """
    if attrs.get(key) != unsigned_value or operand_type in ("i32", "i64"):
        return None
    return (
        f"{op_name}: {key} '{unsigned_value}' needs i32 or i64 operands, "
        f"got {operand_type}"
    )


def _int_add_wrap_error(attrs: Mapping[str, Any], operand_type: str) -> str | None:
    """The error for the ``wrap`` attr in an ``arith.add`` op's ``attrs`` on
    operands of type ``operand_type`` (a type name), or None when it is valid.

    Absent means ``nsw``. ``nuw`` is ``add_nuw``'s form, so it takes the
    builder's operands: i32 or i64. The verifier and both lowerings use it, and
    the C++ engine reports the same texts.
    """
    error = _string_attr_error(
        attrs,
        "arith.add",
        "wrap",
        _INT_ADD_WRAPS,
        "arith.add: wrap must be the string 'nsw' or 'nuw'",
    )
    if error:
        return error
    return _unsigned_form_width_error(attrs, "arith.add", "wrap", "nuw", operand_type)


def _int_cmp_pred_error(attrs: Mapping[str, Any], operand_type: str) -> str | None:
    """The error for the ``pred`` attr in an ``arith.cmp`` op's ``attrs`` on
    operands of type ``operand_type`` (a type name), or None when it is valid:
    one of the ``arith.cmp`` predicates (required), and ``ult``, ``cmp_ult``'s
    form, only on the builder's operands, i32 or i64."""
    error = _string_attr_error(
        attrs,
        "arith.cmp",
        "pred",
        _INT_CMP_PREDICATES,
        "arith.cmp: pred must be a string",
        required=True,
    )
    if error:
        return error
    return _unsigned_form_width_error(attrs, "arith.cmp", "pred", "ult", operand_type)


# The ordinal names of an op's operands, as the operand rule's texts spell
# them (_operand_types_error). The C++ engine's twin is k_operand_ordinals.
_OPERAND_ORDINALS = ("first", "second", "third")


def _operand_types_error(op_name: str, operand_types: Sequence[Type]) -> str | None:
    """The error for an ``op_name`` op whose operands, of ``operand_types``,
    do not all have the first one's type, naming the first that differs, or
    None when they agree.

    The binary ops, the compares and the lane-wise FMA take operands of one
    type: their lowerings emit every operand at the first one's type (LLVM
    ``icmp i32``, ``lshr i64`` and so on), so an i32 and an i64 would lower to
    IR the compiler rejects. The builders refuse it as a ``TypeError``, and the
    verifier reports it and every lowering refuses it for IR that did not come
    through them: the same-type binary ops and the lane-wise FMA through
    :func:`_operand_types_op_error`, the compares through their rules
    (:func:`_int_cmp_error`, :func:`_vector_cmp_error`, :func:`_fcmp_error`).
    The rule refuses an operand with no type, with
    :func:`_untyped_value_message`'s text, before it reads any operand's type
    (a rule that its caller applies first may still read one). It takes at
    most :data:`_OPERAND_ORDINALS` operands and refuses more. The C++
    engine's ``rocke_i_operand_types_error`` writes the same texts.
    """
    if len(operand_types) > len(_OPERAND_ORDINALS):
        return (
            f"{op_name} operand rule failed - operands={len(operand_types)}, "
            f"expected at most {len(_OPERAND_ORDINALS)}"
        )
    for index, operand_type in enumerate(operand_types):
        error = _untyped_value_message(
            operand_type, f"{op_name} operand", index, "an IR type"
        )
        if error is not None:
            return error
    first_type = operand_types[0]
    for index, operand_type in enumerate(operand_types[1:], start=1):
        if operand_type != first_type:
            return _type_name_message(
                op_name,
                f"{_OPERAND_ORDINALS[index]} operand type",
                operand_type.name,
                f"the first operand's type {first_type.name!r}",
            )
    return None


def _refuse_operand_types(op_name: str, operands: Sequence["Value"]) -> None:
    """Raise ``TypeError`` with :func:`_operand_types_error`'s text when the
    ``operands`` of an ``op_name`` op do not all have one type."""
    error = _operand_types_error(op_name, [operand.type for operand in operands])
    if error:
        raise TypeError(error)


def _vector_operand_error(op_name: str, operand_type: Type) -> str | None:
    """The error for a lane-wise ``op_name`` op (``vector.and``, say) whose
    first operand, of ``operand_type``, is not a vector, or None. The builders
    refuse it as a ``TypeError``; the C++ engine's
    ``rocke_i_vector_operand_error`` writes the same text."""
    if isinstance(operand_type, VectorType):
        return None
    return _type_name_message(
        op_name, "first operand type", operand_type.name, "a vector type"
    )


def _int_cmp_error(
    attrs: Mapping[str, Any], lhs_type: Type, rhs_type: Type
) -> ValueError | TypeError | None:
    """The refusal, for its caller to raise, of an ``arith.cmp`` op with
    ``attrs`` on operands of ``lhs_type`` and ``rhs_type``, or None when it is
    valid.

    Its ``pred`` follows :func:`_int_cmp_pred_error` (a ``ValueError``); then
    its operands have one type (:func:`_operand_types_error`; a
    ``TypeError``), an integer or i1 (:data:`_INTEGER_ELEMENT_TYPES`; a
    ``TypeError``). The builders, the verifier, both lowerings and the constant
    folder use it, and the C++ engine (``rocke_i_cmp_error``) returns the
    matching status and text.
    """
    error = _int_cmp_pred_error(attrs, lhs_type.name)
    if error:
        return ValueError(error)
    error = _operand_types_error("arith.cmp", (lhs_type, rhs_type))
    if error:
        return TypeError(error)
    if lhs_type.name not in _INTEGER_ELEMENT_TYPES:
        return TypeError(
            _type_name_message(
                "arith.cmp",
                "operand type",
                lhs_type.name,
                "an integer or i1 type (compare floats with fcmp)",
            )
        )
    return None


# The binary ops whose two operands and result have one type. IRBuilder builds
# them so; for IR that did not come through it, the verifier reports operands
# of different types and every lowering refuses them
# (:func:`_operand_types_op_error`). The C++ engine's twin is
# ``rocke_i_is_same_type_binary_op``.
_SAME_TYPE_BINARY_OPS = frozenset(
    {
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "arith.mod",
        "arith.fadd",
        "arith.fsub",
        "arith.fmul",
        "arith.fdiv",
        "arith.fmax",
        "arith.fmin",
        "arith.and",
        "arith.or",
        "arith.smax",
        "arith.smin",
        "arith.umax",
        "arith.umin",
        "arith.xor",
        "arith.shl",
        "arith.lshr",
        "vector.add",
        "vector.sub",
        "vector.mul",
        "vector.and",
        "vector.or",
        "vector.shl",
        "vector.lshr",
        "vector.smax",
        "vector.smin",
        "vector.max",
    }
)


def _same_type_operand_count(op_name: str) -> int | None:
    """How many operands, all of one type, an ``op_name`` op takes: two for
    one of :data:`_SAME_TYPE_BINARY_OPS`, three for the lane-wise FMA
    (``vector.fma``), or None for any other op. The C++ engine's twin is
    ``rocke_i_same_type_operand_count``."""
    if op_name in _SAME_TYPE_BINARY_OPS:
        return 2
    if op_name == "vector.fma":
        return 3
    return None


def _operand_types_op_error(op: Op) -> str | None:
    """:func:`_operand_types_error` for a built op that takes operands of one
    type (:func:`_same_type_operand_count`), with that many operands, or None.
    The verifier reports it and every lowering refuses it as a ``TypeError``
    before it lowers an op, for IR that did not come through IRBuilder (C++
    engine: ``rocke_i_operand_types_op_error``)."""
    operand_count = _same_type_operand_count(op.name)
    if operand_count is None or len(op.operands) != operand_count:
        return None
    return _operand_types_error(op.name, [operand.type for operand in op.operands])


# The compares: two operands of one type and one i1 (or i1-vector) result.
# The C++ engine's twin is ``rocke_i_is_compare_op``.
_COMPARE_OPS = frozenset({"arith.cmp", "arith.fcmp", "vector.cmp"})


def _operand_arity_op_error(op: Op) -> str | None:
    """The error for a built op that takes operands of one type
    (:func:`_same_type_operand_count`), or is one of :data:`_COMPARE_OPS`
    (two operands), without that many operands and one result, or None. The
    verifier reports it, and every lowering and the constant folder check it
    before they read an operand it counts, for IR that did not come through
    IRBuilder (a ``ValueError``; C++ engine: ``rocke_i_operand_arity_op_error``,
    same text)."""
    expected = 2 if op.name in _COMPARE_OPS else _same_type_operand_count(op.name)
    if expected is None:
        return None
    if len(op.operands) == expected and len(op.results) == 1:
        return None
    return (
        f"{op.name} failed - operands / results={len(op.operands)} / "
        f"{len(op.results)}, expected {expected} / 1"
    )


# The bitwise ops and shifts. LLVM defines ``and`` / ``or`` / ``xor`` / ``shl`` /
# ``lshr`` on integers only, and ``arith.not`` lowers to an ``xor`` with all
# ones, so their element type must be an integer or ``i1``
# (_integer_element_error). The C++ engine's twin is
# ``rocke_i_is_integer_element_op``.
_INTEGER_ELEMENT_OPS = frozenset(
    {
        "arith.and",
        "arith.or",
        "arith.xor",
        "arith.not",
        "arith.shl",
        "arith.lshr",
        "vector.and",
        "vector.or",
        "vector.shl",
        "vector.lshr",
    }
)


def _integer_element_error(op_name: str, operand_type: Type) -> str | None:
    """The error for ``op_name``, one of :data:`_INTEGER_ELEMENT_OPS`, on
    operands of ``operand_type``, or None when its element type is an integer
    or ``i1``.

    A float operand would lower to IR the compiler rejects. IRBuilder refuses
    it when the op is built (:func:`_refuse_non_integer`); for IR that did not
    come through IRBuilder, the verifier reports it and every lowering refuses
    it (:func:`_integer_element_op_error`). The C++ engine's
    ``rocke_i_integer_element_error`` reports the same text.
    """
    element = element_type(operand_type)
    if element.name in _INTEGER_ELEMENT_TYPES:
        return None
    return _type_name_message(
        op_name, "element type", element.name, "an integer or i1 type"
    )


def _refuse_non_integer(op_name: str, operand_type: Type) -> None:
    """Raise ``TypeError`` with :func:`_integer_element_error`'s text when
    ``op_name``'s operands of ``operand_type`` are not integers or ``i1``."""
    error = _integer_element_error(op_name, operand_type)
    if error:
        raise TypeError(error)


def _integer_element_op_error(op: Op) -> str | None:
    """:func:`_integer_element_error` for a built op that is one of
    :data:`_INTEGER_ELEMENT_OPS`, on its first operand, or None. IRBuilder
    refuses such an op when it is built; the verifier reports this and every
    lowering refuses it as a ``TypeError`` before it lowers an op, for IR that
    did not come through it (C++ engine: ``rocke_i_integer_element_op_error``,
    same text)."""
    if op.name not in _INTEGER_ELEMENT_OPS or not op.operands:
        return None
    return _integer_element_error(op.name, op.operands[0].type)


def _operand_rules_error(op: Op) -> ValueError | TypeError | None:
    """The refusal, for its caller to raise, of a built op that breaks one of
    the shared operand rules (arity, integer element, operand types), or None,
    with the rules applied in one order.

    The arity rule comes first (:func:`_operand_arity_op_error`; a
    ``ValueError``), as the other rules read the operands it counts; then the
    integer-element rule (:func:`_integer_element_op_error`) and the operand
    rule (:func:`_operand_types_op_error`), each a ``TypeError``, in that order,
    as IRBuilder checks them. Every lowering raises it before it lowers an op,
    for IR that did not come through IRBuilder, and the constant folder does
    not fold an op it refuses. The C++ engine's ``rocke_i_operand_rules_error``
    returns the matching status and text.
    """
    arity_error = _operand_arity_op_error(op)
    if arity_error:
        return ValueError(arity_error)
    operand_error = _integer_element_op_error(op) or _operand_types_op_error(op)
    return TypeError(operand_error) if operand_error else None


def _vector_cmp_error(
    attrs: Mapping[str, Any], lhs_type: Type, rhs_type: Type
) -> ValueError | TypeError | None:
    """The refusal, for its caller to raise, of a ``vector.cmp`` op with
    ``attrs`` on operands of ``lhs_type`` and ``rhs_type``, or None when it is
    valid.

    Its ``pred`` is absent (``lt``) or one of the ``vector.cmp`` predicates (a
    ``ValueError``); then its operands have one type
    (:func:`_operand_types_error`; a ``TypeError``), whose lanes are integers
    or i1, as it lowers to ``icmp`` (:func:`_integer_element_error`; a
    ``TypeError``). The builder, the verifier and both lowerings use it, and
    the C++ engine (``rocke_i_vector_cmp_error``) returns the matching status
    and text. A TF32 vector meets the TF32 rule first in the verifier and the
    lowerings, which check it before any op rule.
    """
    error = _string_attr_error(
        attrs,
        "vector.cmp",
        "pred",
        _VECTOR_CMP_PREDICATES,
        "vector.cmp: pred must be a string",
    )
    if error:
        return ValueError(error)
    error = _operand_types_error("vector.cmp", (lhs_type, rhs_type)) or (
        _integer_element_error("vector.cmp", lhs_type)
    )
    return TypeError(error) if error else None


def _fcmp_error(
    attrs: Mapping[str, Any], lhs_type: Type, rhs_type: Type
) -> ValueError | TypeError | None:
    """The refusal, for its caller to raise, of an ``arith.fcmp`` op with
    ``attrs`` on operands of ``lhs_type`` and ``rhs_type``, or None when it is
    valid.

    Its ``pred`` is one of the ``arith.fcmp`` predicates and is required (a
    ``ValueError``); then its operands have one type
    (:func:`_operand_types_error`; a ``TypeError``), one of
    :data:`_FCMP_OPERAND_TYPES` (a ``TypeError``). The builder, the verifier
    and both lowerings use it, and the C++ engine (``rocke_i_fcmp_error``)
    returns the matching status and text.
    """
    error = _string_attr_error(
        attrs,
        "arith.fcmp",
        "pred",
        _FCMP_PREDICATES,
        "arith.fcmp: pred must be a string",
        required=True,
    )
    if error:
        return ValueError(error)
    error = _operand_types_error("arith.fcmp", (lhs_type, rhs_type))
    if error:
        return TypeError(error)
    if lhs_type.name not in _FCMP_OPERAND_TYPES:
        return TypeError(
            _type_name_message(
                "arith.fcmp",
                "operand type",
                lhs_type.name,
                f"{', '.join(_FCMP_OPERAND_TYPES[:-1])} or {_FCMP_OPERAND_TYPES[-1]} "
                "(compare integers with cmp)",
            )
        )
    return None


# ``arith.assume_range`` integer attrs, in the order their type is checked.
_ASSUME_RANGE_INT_ATTRS = ("multiple_of", "residue", "ge", "ge_plus", "lt", "lt_plus")
# The ``by`` of a marker IRBuilder.gpu_checked_value writes: its facts are
# checked on the GPU, and a false one fails the launch.
GPU_CHECKED_VALUE_WRITER = "gpu_checked_value"
# The writers a marker's ``by`` attr may name. Every marker states facts its
# writer checked first; ``by`` names that writer, so a reader can tell which
# check stands behind a fact.
ASSUME_RANGE_WRITERS = (GPU_CHECKED_VALUE_WRITER,)


def assume_range_bound_operands(op: Op) -> tuple[Value | None, Value | None]:
    """The ``(ge, lt)`` operands of an ``arith.assume_range`` marker, ``None``
    for an end the marker does not state as a Value.

    The ends are ``ge + ge_plus <= v < lt + lt_plus``.
    """
    return _marker_end_operands(op.attrs, op.operands)


def _marker_end_operands(
    attrs: dict[str, Any], operands: Sequence[Value]
) -> tuple[Value | None, Value | None]:
    """The one home of the marker's operand layout: the marked value, then the
    ``ge`` operand when ``ge_plus`` is present, then the ``lt`` operand when one
    operand is left."""
    rest = list(operands[1:])
    ge = rest.pop(0) if "ge_plus" in attrs and rest else None
    lt = rest.pop(0) if rest else None
    return ge, lt


@dataclass(frozen=True)
class MarkerEnd:
    """One stated end of an ``arith.assume_range`` marker: ``bound + plus``,
    where ``bound`` is an int or a Value (whose own stated facts give its
    number)."""

    bound: int | Value
    plus: int = 0


@dataclass(frozen=True)
class MarkerFacts:
    """What an ``arith.assume_range`` marker states about its value ``v``:
    ``lower <= v`` and ``v < upper`` (``None`` for a side it does not state),
    and ``v % multiple_of == residue``."""

    lower: MarkerEnd | None
    upper: MarkerEnd | None
    multiple_of: int
    residue: int

    @property
    def states_facts(self) -> bool:
        """Whether the marker states a bound or a divisibility (a marker may
        state neither)."""
        return self.lower is not None or self.upper is not None or self.multiple_of > 1


def marker_facts(op: Op) -> MarkerFacts:
    """The facts an ``arith.assume_range`` marker states, read from its attrs
    and its Value ends (:func:`assume_range_bound_operands`): the one decoder
    of the marker's facts."""
    attrs = op.attrs
    ge_operand, lt_operand = assume_range_bound_operands(op)
    lower: MarkerEnd | None = None
    if ge_operand is not None:
        lower = MarkerEnd(ge_operand, attrs.get("ge_plus", 0))
    elif "ge" in attrs:
        lower = MarkerEnd(attrs["ge"])
    upper: MarkerEnd | None = None
    if lt_operand is not None:
        upper = MarkerEnd(lt_operand, attrs.get("lt_plus", 0))
    elif "lt" in attrs:
        upper = MarkerEnd(attrs["lt"])
    return MarkerFacts(
        lower, upper, attrs.get("multiple_of", 1), attrs.get("residue", 0)
    )


def has_stated_facts(value: Value) -> bool:
    """Whether ``value`` has facts stated for it: it is a kernel parameter whose
    declaration states one of ``FACT_WORDS``, or the result of a range marker
    that states a bound or a divisibility (:attr:`MarkerFacts.states_facts`).

    These are the Values ``rocke.core.facts.stated_facts_of`` reads facts from,
    and so the Values a bound may be over: a ``gpu_checked_value`` bound and a
    range marker's Value end in the IR range walk. Defined here, beside the
    marker decoder; ``rocke.core.facts`` re-exports it as its public home.
    """
    if value.param is not None:
        return any(word in value.param.attrs for word in FACT_WORDS)
    op = value.op
    return (
        op is not None and op.name == ASSUME_RANGE_OP and marker_facts(op).states_facts
    )


def _assume_range_errors(attrs: dict[str, Any], operands: Sequence[Value]) -> list[str]:
    """Every rule an ``arith.assume_range`` marker's attrs and Value ends break,
    in order.

    The one home of the marker's rules: the builder raises the first message
    and the verifier reports all of them. The C++ engine's
    ``rocke_assume_range_errors`` gives the same texts. ``operands`` are the
    marked value and its Value ends: a ``ge`` operand (present exactly when
    ``ge_plus`` is) and an ``lt`` operand (the operand left after it). Each
    Value end has the marked value's type.
    """
    value_type = operands[0].type
    end_type_errors = [
        f"arith.assume_range: {word} operand type {end.type.name} != operand type "
        f"{value_type.name}"
        for word, end in zip(("ge", "lt"), _marker_end_operands(attrs, operands))
        if end is not None and end.type != value_type
    ]
    errors = [
        f"arith.assume_range: {key} must be an integer"
        for key in _ASSUME_RANGE_INT_ATTRS
        if key in attrs
        and (not isinstance(attrs[key], int) or isinstance(attrs[key], bool))
    ]
    if "by" in attrs:
        by = attrs["by"]
        if not isinstance(by, str):
            errors.append("arith.assume_range: by must be a string")
        elif by not in ASSUME_RANGE_WRITERS:
            errors.append(
                f"arith.assume_range: by names no marker writer: '{by}' "
                f"(one of: {', '.join(ASSUME_RANGE_WRITERS)})"
            )
    if errors:
        # The value rules below compare these attrs as integers.
        return end_type_errors + errors
    errors = end_type_errors
    multiple_of = attrs.get("multiple_of", 1)
    residue = attrs.get("residue", 0)
    if multiple_of < 1:
        errors.append(
            f"arith.assume_range: multiple_of must be >= 1, got {multiple_of}"
        )
    elif not 0 <= residue < multiple_of:
        errors.append(
            f"arith.assume_range: residue must be in [0, {multiple_of}), got {residue}"
        )
    has_ge_operand = "ge_plus" in attrs
    ends = len(operands) - 1
    if has_ge_operand and ends < 1:
        errors.append("arith.assume_range: ge_plus is given without a ge operand")
    if ends > 1 and not has_ge_operand:
        errors.append(
            "arith.assume_range: two Value ends need ge_plus (the operands are the "
            "value, the ge operand, then the lt operand)"
        )
    if "ge" in attrs and has_ge_operand and ends >= 1:
        errors.append(
            "arith.assume_range: ge is given both as an attr and as an operand; "
            "state one lower end"
        )
    has_lt_operand = ends - (1 if has_ge_operand else 0) >= 1
    if "lt" in attrs and has_lt_operand:
        errors.append(
            "arith.assume_range: lt is given both as an attr and as an operand; "
            "state one upper end"
        )
    if "lt_plus" in attrs and not has_lt_operand:
        errors.append("arith.assume_range: lt_plus is given without an lt operand")
    if "ge" in attrs and "lt" in attrs and attrs["ge"] >= attrs["lt"]:
        errors.append(
            f"arith.assume_range: ge ({attrs['ge']}) must be below lt ({attrs['lt']})"
        )
    return errors


def one_unsigned_compare_checks(end_least: int, end_most: int, t: Type) -> bool:
    """Whether ``0 <= v < end`` is exactly ``v u< end`` for an i32 or i64 ``v``
    and an ``end`` known to lie in ``[end_least, end_most]``.

    The rule every emitted bound check follows: compare, and never form a
    subtraction that can wrap (``v - lo`` overflows for a ``v`` far below
    ``lo``). One unsigned compare decides both sides when ``end`` lies in
    ``[0, 2^(bits-1))``: a negative ``v`` reads as at least ``2^(bits-1)``
    unsigned, so it fails, and so does every ``v >= end``. Otherwise each side
    takes its own signed compare. ``IRBuilder.gpu_checked_value`` and the
    tiling layer's bound checks both ask this function.
    """
    if t not in (I32, I64):
        raise ValueError(
            f"one_unsigned_compare_checks failed - t={t.name}, expected i32 or i64"
        )
    # end_most < 2^(bits-1), i.e. end_most is at most the signed maximum.
    return 0 <= end_least and end_most <= int_type_limits(t.name)[1]


def param_fact_errors(params: Sequence[Param], index: int) -> list[str]:
    """Every rule the declaration ``params[index]`` breaks, in order:
    ``rocke.core.param_facts.declaration_errors``, told whether the declaration
    has a pointer type."""
    return declaration_errors(
        params, index, is_pointer=isinstance(params[index].type, PtrType)
    )


def _check_flag_ptr(op_name: str, ptr: "Value") -> None:
    if not _is_flag_ptr(ptr.type):
        raise ValueError(f"{op_name} expects a global i32 pointer, got {ptr.type.name}")


# I4 and U4 are packed-only: their values only ever live packed in 32-bit
# words, so no IR value, scalar or vector, and no LDS tile has either element
# type. IRBuilder enforces it for every op result and kernel parameter through
# _refuse_packed_only_value, the one home of that rule; the lowerers' type
# tables have no entry for a packed-only type.
_PACKED_ONLY_SCALARS = ("i4", "u4")


def is_packed_only(t: "Type") -> bool:
    """Whether ``t``'s elements are packed-only (i4, u4): ``t`` is such a
    scalar, a vector of one, or an LDS tile of one. An untyped placeholder
    (``None``) has no elements and is not."""
    elem = t.elem if isinstance(t, (VectorType, SmemType)) else t
    return elem is not None and elem.name in _PACKED_ONLY_SCALARS


def _packed_only_value_error(op_name: str, value_type: Type) -> str | None:
    """The error for an ``op_name`` result or parameter of type ``value_type``
    whose elements are packed-only (:func:`is_packed_only`), or None. Its
    callers refuse it as a ``TypeError``."""
    if not is_packed_only(value_type):
        return None
    element = (
        value_type.elem
        if isinstance(value_type, (VectorType, SmemType))
        else value_type
    )
    return (
        f"{op_name}: {element.name} values travel packed in 32-bit words and have "
        "no scalar or vector form -- keep them in i32 storage and unpack "
        "explicitly"
    )


def _refuse_packed_only_value(op_name: str, t: "Type") -> None:
    """Raise ``TypeError`` with :func:`_packed_only_value_error`'s text for
    an ``op_name`` result or parameter of type ``t`` whose elements are
    packed-only."""
    error = _packed_only_value_error(op_name, t)
    if error is not None:
        raise TypeError(error)


# Value names. The builder names every value it makes "%<hint>_<n>": the hint the
# op chose, then "_", then a counter that never repeats inside one builder. The
# counter is always the digits after the last "_", so two builder names are equal
# only when their hints and counters are both equal: %cz16_5 and %cz1_65 cannot
# meet the way %cz165 could. The names an author picks (kernel parameters, loop
# induction variables, loop-carried values) must therefore not end in "_" and
# digits, or one could spell a builder name. The HIP lowering prints value names
# unchanged, as C++ identifiers, so they must also be identifiers and must not be
# C++ keywords (rocke.core.cxx_keywords); a builder name always ends in "_" and
# digits, so it is never a keyword. Other names the HIP output already uses (its
# type names such as uint32_t, builtins such as threadIdx, names C++ reserves
# such as __x) are not refused here. The rule binds the names given to the
# builder; the IR text parsers read the names they are given.


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENDS_IN_COUNTER = re.compile(r".*_[0-9]+")


def _refuse_value_name_hint(hint: str) -> None:
    """Refuse an empty name hint or one that starts with a digit: a value name
    must read as a hint and then its counter, and the HIP lowering prints it as
    a C identifier."""
    if not hint or hint[0] in "0123456789":
        raise ValueError(
            f"value name hint '{hint}' must be non-empty and must not start with "
            "a digit"
        )


def _refuse_declared_name(what: str, name: str) -> None:
    """Refuse an author-chosen value name (``what`` says which kind) that is not
    an identifier, that is a C++ keyword, or that ends in ``_<digits>``, which
    is reserved for the values the builder names."""
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(
            f"{what} name '{name}' is not an identifier: use letters, digits and "
            "'_', not starting with a digit"
        )
    if name in CXX_KEYWORDS:
        raise ValueError(
            f"{what} name '{name}' is a C++ keyword, and the HIP lowering prints "
            "value names as C++ identifiers; choose another name"
        )
    if _ENDS_IN_COUNTER.fullmatch(name):
        raise ValueError(
            f"{what} name '{name}' ends in '_' and digits, the form the builder "
            "gives the values it names; choose a name that does not end in "
            "'_<digits>'"
        )


# U8 and U4 hold unsigned integers. LLVM integers carry no sign, so u8 renders
# as i8 and every op whose result depends on signedness asks _is_unsigned which
# form to emit: unsigned division, remainder and ordered compares, zero rather
# than sign extension, and no signed-overflow flag on add / sub / mul. Ops that
# are signed by definition (smax, smin, sext and their vector forms) refuse an
# unsigned operand through _refuse_unsigned when they are built, and again
# through _refuse_unsigned_operands when they are lowered. U4 is packed-only
# (above), so only U8 values ever reach an op.
def _is_unsigned(t: "Type") -> bool:
    """True when ``t``, or the element of a vector ``t``, is an unsigned integer."""
    elem = t.elem if isinstance(t, VectorType) else t
    return elem.name in UNSIGNED_INTEGER_DTYPES


def _refuse_unsigned(op_name: str, t: "Type", instead: Optional[str] = None) -> None:
    """Refuse an unsigned operand of type ``t`` to ``op_name``, an op that treats
    its operands as signed; ``instead`` names the unsigned op to use, if any."""
    if _is_unsigned(t):
        elem = t.elem if isinstance(t, VectorType) else t
        message = (
            f"{op_name} treats its operands as signed, but {elem.name} is unsigned"
        )
        if instead is not None:
            message += f" -- use {instead}"
        raise TypeError(message)


def _refuse_unsigned_operands(op: "Op", instead: Optional[str] = None) -> None:
    """_refuse_unsigned for every operand of ``op``, a signed op, under the op's
    dotted name. IRBuilder refuses such an op when it is built; the lowerings
    call this for IR that did not come through it (hand-assembled or
    deserialized), so no signed op lowers on unsigned data."""
    for operand in op.operands:
        _refuse_unsigned(op.name, operand.type, instead)


def _refuse_non_u8_source(op: "Op") -> None:
    """Refuse ``op``, a u8 -> float conversion, unless its source is a u8
    scalar. IRBuilder.uitofp_f32 checks its input when the op is built; the
    lowerings call this for IR that did not come through it (hand-assembled or
    deserialized), because they would read any other source differently: LLVM's
    uitofp reads an i8 0xff as 255.0, the HIP cast of an int8_t as -1.0."""
    (source,) = op.operands
    if source.type.name != "u8":
        raise TypeError(f"{op.name} expects a u8 source, got {source.type.name}")


def _sync_attr(op: "Op", key: str, allowed: Sequence[str]) -> str:
    """Scope / ordering attr of a fence or flag op, checked for the lowerers.

    The lowerers can run on IR that never went through :func:`verify`, so a
    missing or unknown value is rejected here instead of being defaulted or
    rendered into invalid IR. The C++ engine raises the same messages.
    """
    value = op.attrs.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{op.name}: {key} attribute missing or not a string")
    if value not in allowed:
        raise ValueError(f"{op.name}: unknown {key} '{value}'")
    return value


# ----- target-neutral MMA metadata ---------------------------------------
#
# ``IRBuilder.mma`` emits a single ``tile.mma`` op keyed by ``op_id``; the ISA
# backend lowers that op_id to the matching MFMA/WMMA call. To size the result
# vector, ``mma`` needs the accumulator fragment length and dtype for the atom.
# Both are read from the arch SSOT (``core/arch/target``): fragment lengths from
# ``_MMA_FRAGMENT_INFO`` and the accumulator dtype from the JSON catalog. ir.py
# keeps *no* private copy of that data — an ``MmaOp`` object supplies both fields
# directly, and a bare op_id string is resolved through the helpers below.
# The arch module loads its JSON catalog lazily when a lookup needs it.

# op_id -> the ``result_name_hint`` the legacy ISA-named method used. This is
# purely ir-side SSA naming (not arch data), kept here so the emitted value
# numbering stays byte-identical. Most atoms used "acc"; a handful used distinct
# hints that must be preserved verbatim.
_MMA_RESULT_HINT: dict[str, str] = {
    "mfma_f32_32x32x16_bf16": "acc32",
    "mfma_f32_16x16x128_fp8": "acc128",
    "mfma_f32_16x16x128_fp4fp6fp8": "acc128",
    "mfma_scale_f32_16x16x128_f8f6f4": "mxacc",
}


# An MMA op may also be named for its atom, ``tile.<op_id>``: the legacy
# ISA-named form the lowerers' hand-written MMA handlers answer to.
_NAMED_MMA_PREFIXES = ("tile.mfma_", "tile.wmma_")


def named_mma_op_id(op_name: str) -> str | None:
    """The op_id of an MMA op named ``tile.<op_id>``, or None for any other op."""
    if op_name.startswith(_NAMED_MMA_PREFIXES):
        return op_name.removeprefix("tile.")
    return None


def _check_u16(op: str, field: str, value: int) -> int:
    """Range-check an immediate the intrinsic declares as ``i16``.

    LLVM truncates a too-wide immediate silently (``i16 70000`` becomes
    ``i16 4464``), which turns an out-of-range wait count into a *wrong* wait
    count with no diagnostic. Raise instead; masking here would be equally
    silent.
    """
    v = int(value)
    if not 0 <= v <= 0xFFFF:
        raise ValueError(f"{op} {field} must fit an unsigned i16 (0..65535), got {v}")
    return v


def _check_u32(op: str, field: str, value: int) -> int:
    """Range-check an immediate carried by an LLVM ``i32``."""
    v = int(value)
    if not 0 <= v <= 0xFFFFFFFF:
        raise ValueError(
            f"{op} {field} must fit an unsigned i32 (0..4294967295), got {v}"
        )
    return v


def fits_i32(value: int) -> bool:
    """Whether ``value`` is a signed ``i32``: -2147483648 to 2147483647. LLVM reads
    an ``i32`` literal outside that range as another number, and an ``nsw`` result
    outside it is poison."""
    return -(1 << 31) <= value < (1 << 31)


def _check_i32(op: str, field: str, value: int) -> int:
    """Range-check a signed byte offset carried by an LLVM ``i32``."""
    v = int(value)
    if not fits_i32(v):
        raise ValueError(
            f"{op} {field} must fit a signed i32 (-2147483648..2147483647), got {v}"
        )
    return v


# gfx12+ atomic cache-policy immediate (bits [2:0] th, [4:3] scope) for a
# device-scope cascade add: th = TH_ATOMIC_CASCADE (4), scope = SCOPE_DEV (2).
# The WGP and L2 caches accumulate the adds locally and write the sum back
# once, which sheds most of the global RMW traffic of a cross-workgroup
# reduction. The destination must be pre-zeroed.
CPOL_ATOMIC_CASCADE_DEV = 4 | (2 << 3)


def _check_cachepolicy(op: str, value: int) -> int:
    """Validate the gfx12+ five-bit cache-policy immediate."""
    v = int(value)
    if not 0 <= v <= 0x1F:
        raise ValueError(f"{op} cachepolicy must be in 0..31, got {v}")
    return v


def _with_cachepolicy(attrs: Optional[dict], op: str, cachepolicy: int):
    """``attrs`` plus a non-zero ``cachepolicy`` (0 leaves the op unchanged)."""
    v = _check_cachepolicy(op, cachepolicy)
    if not v:
        return attrs
    out = dict(attrs or {})
    out["cachepolicy"] = v
    return out


def _check_axis(op: str, axis: object) -> str:
    """Validate a grid axis name (``x``, ``y``, or ``z``)."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"{op} axis must be x, y, or z, got {axis!r}")
    return str(axis)


# gfx1250 workgroup-cluster shape limits, matching what clang accepts for
# ``__cluster_dims__``: each axis must fit the 4-bit field (1..15) and the
# cluster may hold at most 16 workgroups. The AMDGPU backend does not check
# ``"amdgpu-cluster-dims"`` itself, so these checks are the only guard.
MAX_CLUSTER_DIM = 15
MAX_CLUSTER_WORKGROUPS = 16


def check_cluster_dims(value: object) -> tuple[int, int, int]:
    """Validate a kernel ``cluster_dims`` attr and return it as ``(x, y, z)``.

    Accepts a list or tuple (the serializer round-trips tuples as lists). The
    error messages are mirrored by the C++ lowerer.
    """
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
    ):
        raise ValueError("cluster_dims must be three integers (x, y, z)")
    x, y, z = (int(v) for v in value)
    if min(x, y, z) < 1 or max(x, y, z) > MAX_CLUSTER_DIM:
        raise ValueError(
            f"cluster_dims ({x}, {y}, {z}): each dimension must be in "
            f"1..{MAX_CLUSTER_DIM}"
        )
    if x * y * z > MAX_CLUSTER_WORKGROUPS:
        raise ValueError(
            f"cluster_dims ({x}, {y}, {z}): {x * y * z} workgroups exceeds the "
            f"cluster limit of {MAX_CLUSTER_WORKGROUPS}"
        )
    return (x, y, z)


# Hardware-register ids for ``s_setreg``.
HW_REG_MODE = 1
# Bit in ``MODE`` that lets gfx1250 issue scalar data prefetches, taken from
# the CDNA5 ISA MODE register description. LLVM has no symbolic name for it
# (the disassembler prints ``hwreg(HW_REG_WAVE_MODE, 24, 1)``), so the toolchain
# cannot cross-check it; re-confirm against the ISA when it changes. It does not
# overlap the bit-25 ``s_setreg`` the llvm23 backend emits in every prologue.
# Mirrored by ROCKE_MODE_SCALAR_PREFETCH_EN_BIT in rocke/ir.h; tests and probes
# pin the packed selector ``hwreg(1, 24, 1) == 1537`` as a literal.
MODE_SCALAR_PREFETCH_EN_BIT = 24


def hwreg(reg_id: int, offset: int = 0, size: int = 32) -> int:
    """Pack an ``s_setreg`` / ``s_getreg`` field selector.

    Layout: ``id`` in bits [5:0], bit ``offset`` in [10:6], ``size - 1`` in
    [15:11] -- the same packing as the assembler's ``hwreg(id, offset, size)``.
    """
    reg_id, offset, size = int(reg_id), int(offset), int(size)
    if not 0 <= reg_id <= 0x3F:
        raise ValueError(f"hwreg id must be in 0..63, got {reg_id}")
    if not 0 <= offset <= 31:
        raise ValueError(f"hwreg offset must be in 0..31, got {offset}")
    if not 1 <= size <= 32 - offset:
        raise ValueError(
            f"hwreg size must be in 1..{32 - offset} for offset {offset}, got {size}"
        )
    return reg_id | (offset << 6) | ((size - 1) << 11)


# gfx1250 TDM LDS padding: the descriptor's ``pad_interval`` is 3 bits and
# ``pad_amount`` 7 bits, both counted in dwords. Mirrored by
# ROCKE_TDM_PAD_INTERVAL_MAX / ROCKE_TDM_PAD_AMOUNT_MAX in rocke/ir.h.
TDM_PAD_INTERVAL_MAX = 7
TDM_PAD_AMOUNT_MAX = 127


def encode_tdm_padding(interval_bytes: int, pad_bytes: int) -> tuple[int, int]:
    """Encode an LDS row pad as :meth:`IRBuilder.tdm_descriptor_2d`'s
    ``(pad_interval, pad_amount)``.

    The mover inserts ``pad_bytes`` of gap into the LDS destination after every
    ``interval_bytes`` of payload. Both are counted in dwords, and the interval
    is a log2 biased by one:

        ``pad_interval = log2(interval_bytes / 4) - 1``
        ``pad_amount   = pad_bytes / 4 - 1``

    Raises ``ValueError`` for a pad the fields cannot express. The error
    messages are mirrored by ``rocke_encode_tdm_padding``.
    """
    interval_bytes = int(interval_bytes)
    pad_bytes = int(pad_bytes)
    if pad_bytes <= 0:
        raise ValueError(
            "encode_tdm_padding needs a positive pad; pass no pad_interval for an "
            "unpadded tile"
        )
    if interval_bytes % 4 or pad_bytes % 4:
        raise ValueError(
            f"TDM padding is dword-granular, got interval={interval_bytes}B pad={pad_bytes}B"
        )
    interval_dwords = interval_bytes // 4
    if interval_dwords < 2 or interval_dwords & (interval_dwords - 1):
        raise ValueError(
            f"TDM pad interval must be a power-of-two dword count >= 2, got {interval_dwords}"
        )
    pad_interval = interval_dwords.bit_length() - 2
    pad_amount = pad_bytes // 4 - 1
    if pad_interval > TDM_PAD_INTERVAL_MAX:
        raise ValueError(
            f"TDM pad_interval {pad_interval} exceeds {TDM_PAD_INTERVAL_MAX} "
            f"(interval {interval_bytes}B too large)"
        )
    if pad_amount > TDM_PAD_AMOUNT_MAX:
        raise ValueError(
            f"TDM pad_amount {pad_amount} exceeds {TDM_PAD_AMOUNT_MAX} "
            f"(pad {pad_bytes}B too large)"
        )
    return pad_interval, pad_amount


def _mma_dst_frag_len(op_id: str) -> int:
    """``dst`` fragment length for ``op_id`` from the arch SSOT.

    Resolved through ``core/arch/target._frag_info`` -- ``_MMA_FRAGMENT_INFO``,
    or for an emulated atom the physical atom it expands into; ir.py holds no
    private copy. Unknown op_ids (frag length 0) raise, matching the strictness
    callers relied on.
    """
    frag_len = _arch._frag_info(op_id).dst.frag_len
    if frag_len <= 0:
        known = {*_arch._MMA_FRAGMENT_INFO, *_arch._op_id_physical_op_id()}
        raise ValueError(
            f"unknown MMA op_id {op_id!r}; pass an MmaOp or one of {sorted(known)}"
        )
    return frag_len


def _mma_dst_dtype(op_id: str) -> str:
    """The result dtype of ``op_id``, from the arch catalog.

    Sourced from ``core/arch/data/arch_specs.json`` via
    ``target._op_id_dst_dtype``. Op_ids absent from the catalog retain the
    historical fp32 result default.
    """
    return _arch._op_id_dst_dtype().get(op_id, "fp32")


def _mma_result_vector(dtype: str, frag_len: int) -> VectorType:
    """The ``tile.mma`` result type of ``frag_len`` ``dtype`` elements.

    Raises ValueError, prefixed "MMA destination dtype: ", for a dtype the IR
    cannot represent.
    """
    try:
        element = dtype_to_ir_type(dtype)
    except ValueError as exc:
        raise ValueError(f"MMA destination dtype: {exc}") from exc
    return VectorType(element, frag_len)


def mma_result_type(op_id: str) -> VectorType:
    """The result type the arch catalog gives the MMA atom ``op_id``.

    Its length is the destination fragment length and its element the
    destination dtype, FP32 when the catalog's dtype table
    (``_op_id_dst_dtype``) has no entry for ``op_id``. It is the type
    :meth:`IRBuilder.mma` gives the result of a bare ``op_id``, and the
    accumulator and result type a fixed-signature MFMA instruction takes
    (:func:`rocke.core.mfma.validate_mfma`). Raises ValueError for an op_id
    with no fragment length or a dtype the IR cannot represent. The C++
    engine's twin is ``rocke_i_mma_result_type`` (``ir_internal.h``).
    """
    frag_len = _mma_dst_frag_len(op_id)
    return _mma_result_vector(_mma_dst_dtype(op_id), frag_len)


@dataclass(frozen=True)
class VectorType(Type):
    elem: Type
    count: int

    def __init__(self, elem: Type, count: int) -> None:
        object.__setattr__(self, "name", f"vec<{elem.name}x{count}>")
        object.__setattr__(self, "elem", elem)
        object.__setattr__(self, "count", count)


@dataclass(frozen=True)
class PtrType(Type):
    pointee: Type
    space: str

    def __init__(self, pointee: Type, space: str) -> None:
        object.__setattr__(self, "name", f"ptr<{pointee.name},{space}>")
        object.__setattr__(self, "pointee", pointee)
        object.__setattr__(self, "space", space)


@dataclass(frozen=True)
class SmemType(Type):
    elem: Type
    shape: tuple[int, ...]
    # When True, the smem-pool packer must give this allocation its own
    # byte range (never reuse another allocation's slot, and never be reused).
    # Used by the cshuffle "no-alias" mode so the C tile does not overlap the
    # A/B staging bytes. Deliberately kept OUT of ``name`` so the LLVM type
    # text is unchanged for the default (exclusive=False) case -> byte-identical.
    exclusive: bool = False

    def __init__(
        self, elem: Type, shape: Sequence[int], exclusive: bool = False
    ) -> None:
        shape = tuple(int(x) for x in shape)
        s = "x".join(str(x) for x in shape)
        object.__setattr__(self, "name", f"smem<{elem.name}, [{s}]>")
        object.__setattr__(self, "elem", elem)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "exclusive", exclusive)


# Pointer widths by address space, as the AMDGPU data layout states them
# (p3 is 32 bits; global, constant and flat pointers are 64).
_POINTER_BITS = {"lds": 32}
_DEFAULT_POINTER_BITS = 64


def type_bits(t: Type) -> int:
    """The number of bits a value of IR type ``t`` occupies.

    A scalar's width comes from its format (``dtype_info``); a vector's is its
    element width times its count; a pointer's comes from its address space.
    An LDS allocation is memory, not a value, and raises ``TypeError``.
    """
    if isinstance(t, VectorType):
        return t.count * type_bits(t.elem)
    if isinstance(t, PtrType):
        return _POINTER_BITS.get(t.space, _DEFAULT_POINTER_BITS)
    if isinstance(t, SmemType):
        raise TypeError(f"{t.name} is an LDS allocation, not a value with a bit width")
    return dtype_info(t.name).encoded_bits


def element_type(t: Type) -> Type:
    """The element type of a vector type, or ``t`` itself for a scalar.

    The C++ engine's twin is ``rocke_i_elem_of``.
    """
    return t.elem if isinstance(t, VectorType) else t


def lane_count(t: Type) -> int:
    """The lane count of a vector type, or 1 for a scalar.

    The C++ engine's twin is ``rocke_i_count_of``.
    """
    return t.count if isinstance(t, VectorType) else 1


def type_bytes(t: Type) -> int:
    """The number of whole bytes a value of IR type ``t`` occupies.

    :func:`type_bits` divided by eight. Raises ``ValueError`` for a type whose
    width is not a whole number of bytes (a packed sub-byte format), which has
    no byte width to give.
    """
    bits = type_bits(t)
    if bits % 8:
        raise ValueError(
            f"type_bytes failed - type={t.name} ({bits} bits), "
            "expected a whole number of bytes"
        )
    return bits // 8


def vector_access_align(lanes: int, elem: Type) -> int:
    """The natural alignment, in bytes, of one access of ``lanes`` ``elem``
    values: its byte width when that is a power of two, else the element width
    (a 12-byte ``<3 x float>`` guarantees only element alignment).

    Raises ``ValueError`` through :func:`type_bytes` for an element with no
    whole-byte width. The C++ engine's twin is ``rocke_i_vector_access_align``.
    """
    elem_bytes = type_bytes(elem)
    width = lanes * elem_bytes
    return width if (width & (width - 1)) == 0 else elem_bytes


def smem_vector_access_align(smem_type: Type, lanes: int, elem: Type) -> int:
    """The alignment, in bytes, of one access of ``lanes`` ``elem`` values
    into LDS tile type ``smem_type``: :func:`vector_access_align`, bounded by
    what every row start of the tile guarantees.

    An LDS tile is indexed ``(..., row, col)`` with ``col`` at a byte offset
    that is a multiple of the access width (``lanes`` ``elem`` values), so the
    address advances by one row of the tile's own elements per row. When that
    row is not a multiple of the access width -- which is exactly what a
    bank-conflict pad such as ``lds_k_pad`` does -- alternate rows start off
    the natural boundary. The gcd of the access width and the row, in bytes, is
    what every row start guarantees: ``gcd(lanes, innermost)`` elements when
    the tile holds ``elem`` (the f32 epilogue ops also access tiles of other
    elements). Outer strides are products that include the innermost
    dimension, so they never bind tighter. A type with no shape (or a
    non-positive innermost dimension) gives no row bound.

    An alignment attribute is an assertion to LLVM: overstating it is undefined
    behaviour even where the hardware tolerates the access, while understating
    it only costs instruction selection. The C++ engine's twin is
    ``rocke_i_smem_vector_access_align``.
    """
    natural = vector_access_align(lanes, elem)
    shape = getattr(smem_type, "shape", None)
    innermost = int(shape[-1]) if shape else 0
    if innermost <= 0:
        return natural
    row_bytes = innermost * type_bytes(smem_type.elem)
    return min(natural, _gcd(int(lanes) * type_bytes(elem), row_bytes))


def _checked_align(op_name: str, value: object) -> int:
    """``value`` as the alignment claim of op ``op_name``, in bytes.

    Raises ``TypeError`` for a value that is not an integer (``True`` and
    ``8.0`` included) and ``ValueError`` for one that is not a positive power
    of two: converting or capping it would turn an invalid claim into a valid
    one.
    """
    # bool is an int subclass, so operator.index alone would read True as 1.
    if isinstance(value, bool):
        raise TypeError(f"{op_name} failed - align=bool, expected an integer")
    try:
        align = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{op_name} failed - align={type(value).__name__}, expected an integer"
        ) from None
    if align <= 0 or align & (align - 1):
        raise ValueError(
            f"{op_name} failed - align={align}, expected a positive power of two"
        )
    return align


def _global_vector_align(
    op_name: str, lanes: int, elem: Type, align: object | None
) -> int:
    """The ``align`` global vector access builder ``op_name`` records for
    ``lanes`` ``elem`` values: :func:`vector_access_align` when ``align`` is
    ``None``, else ``align`` as :func:`_checked_align` accepts it. The C++
    engine's twin is ``global_vector_align`` in ``ir/ir_mem.cpp``.
    """
    if align is None:
        return vector_access_align(lanes, elem)
    return _checked_align(op_name, align)


def align_attr(op: Op) -> int | None:
    """The ``align`` attribute of memory op ``op``, in bytes, or ``None`` when
    the op carries none.

    Refuses an invalid attribute as :func:`_checked_align` does (``TypeError``
    for one that is not an integer, ``ValueError`` for one that is not a
    positive power of two). The C++ engine's twin is ``rocke_i_align_attr``,
    which returns 0 for an absent attribute.
    """
    if "align" not in op.attrs:
        return None
    return _checked_align(op.name, op.attrs["align"])


def claimed_align(op: Op, lanes: int, elem: Type) -> int:
    """The alignment, in bytes, that vector access ``op`` of ``lanes`` ``elem``
    values claims: its :func:`align_attr` when it carries one, else
    :func:`vector_access_align`. The C++ engine's twin is
    ``rocke_i_claimed_align``.

    An op without ``align`` (older serialized IR, or hand-written IR) claims
    the builders' default, so it lowers as the builder would have built it.
    Like that default, the claim is a guarantee the caller gives about the
    index, not a proof about it: see :meth:`IRBuilder.global_load_vN`.
    """
    align = align_attr(op)
    return vector_access_align(lanes, elem) if align is None else align


def _check_bitcast_width(verb: str, source: Type, target: Type, hint: str) -> None:
    if isinstance(source, PtrType) or isinstance(target, PtrType):
        raise TypeError(
            f"{verb} of {source.name} to {target.name}: a bitcast does not convert "
            "pointers"
        )
    source_bits, target_bits = type_bits(source), type_bits(target)
    if source_bits != target_bits:
        raise ValueError(
            f"{verb} of {source.name} ({source_bits} bits) to {target.name} "
            f"({target_bits} bits) changes the bit width -- a bitcast keeps every "
            f"bit; {hint}"
        )


def _is_buffer_descriptor(value: "Value") -> bool:
    """True when ``value`` is a buffer descriptor: the result of a
    ``tile.buffer_rsrc`` op.

    A descriptor is a ``<4 x i32>`` in the IR but an opaque
    ``ptr addrspace(8)`` (HIP ``rsrc_t``) once lowered, so a value of that
    vector type that does not come from ``tile.buffer_rsrc`` is not one.
    """
    return value.op is not None and value.op.name == "tile.buffer_rsrc"


def _loop_carried_descriptor_message(index: int) -> str:
    """The refusal for a buffer descriptor as ``scf.for`` iter_arg ``index``,
    either as its initial value or as the value a loop iteration yields to it.

    A loop cannot carry a descriptor: the phi (LLVM) or the ``i32x4`` variable
    (HIP) that holds a loop-carried value cannot hold the lowered descriptor,
    and the compiler refuses the module. Carrying one is never needed either:
    no op edits an existing descriptor, so a loop can only use the one built
    before it (advancing the offset it passes to each access) or build a new
    one in its body.
    """
    return (
        f"scf.for iter_arg {index} is a buffer descriptor, which a loop cannot "
        "carry; build the descriptor before the loop and advance the offset, or "
        "rebuild it inside the loop body"
    )


def _reused_loop_name_message(name: str) -> str:
    """The refusal for an ``scf.for`` induction variable or carried value named
    ``name`` when that name is already taken.

    A loop names its induction variable and carried values itself (they are not
    builder-numbered), and the serialized IR refers to a value by its name. If a
    nested loop reuses the name of a value of a loop it sits in, or one loop
    gives two of its values the same name, a read of that name inside the inner
    body is ambiguous: the C++ engine, which lowers the serialized IR, reads one
    value where the Python engine reads the other, and the two engines emit
    different kernels without an error.
    """
    return (
        f"scf.for: the name '{name}' is already taken by an induction variable or "
        "carried value of this loop or of a loop it is nested in; give it a name "
        "of its own"
    )


def _untyped_loop_value_message(name: str) -> str:
    """The refusal for an ``scf.for`` induction variable or carried value named
    ``name`` whose type attr (its loop's ``iv_type`` attr or its ``iter_args``
    entry's ``type``) is not a type name.

    The IR parser refuses such a value before it binds it, and the loop rule
    (:func:`_scf_for_metadata_entry_error`) refuses such a carried value in IR
    that reaches the verifier or a lowering without passing the parser.
    """
    return (
        f"scf.for: the loop value '{name}' has no type name; its iv_type attr or "
        "iter_args entry must name its type"
    )


def _first_reused_loop_name(taken: Sequence[str], names: Sequence[str]) -> str | None:
    """The first of ``names`` that is already taken, or None when all are free.

    ``names`` are the names an ``scf.for`` gives its induction variable and
    carried values, in that order; ``taken`` are those of the loops it is
    nested in. A name is taken when it is in ``taken`` or repeats an earlier
    one of ``names``. The builder, the IR parser and the verifier all apply
    this rule and refuse with :func:`_reused_loop_name_message`.
    """
    seen = set(taken)
    for name in names:
        if name in seen:
            return name
        seen.add(name)
    return None


def _scf_for_value_names(loop: Op) -> list[str]:
    """The names the ``scf.for`` ``loop`` gives its induction variable and
    carried values, in that order: the ``iv`` attr when it is a string, then the
    ``name`` of each ``iter_args`` entry that has one.

    A name is listed whether or not its type is recorded. The builder, the IR
    parser and the verifier collect a loop's names with it.
    """
    names: list[str] = []
    iv_name = loop.attrs.get("iv")
    if isinstance(iv_name, str):
        names.append(iv_name)
    iter_args = loop.attrs.get("iter_args")
    if isinstance(iter_args, list):
        for entry in iter_args:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                names.append(entry["name"])
    return names


def _loop_with_body(region: Region, body: Region) -> Op | None:
    """Return the ``scf.for`` of ``region`` whose body is ``body``, or None.

    The loop is matched by its body, not by its place in ``region``: a loop
    handle may be created and other ops emitted after it before its body is
    entered, so the loop need not be the last op of ``region``.
    """
    for op in reversed(region.ops):
        if op.name == "scf.for" and op.regions and op.regions[0] is body:
            return op
    return None


def _scf_for_carried_descriptor_error(op: "Op") -> Optional[str]:
    """The refusal for the ``scf.for`` ``op`` when it carries a buffer
    descriptor, or None when it does not.

    It checks each iter_arg's initial value (the operands after lower, upper
    and step) and each value an ``scf.yield`` directly in the loop body yields.
    It only slices the operand list, so it accepts any operand count, as
    serialized IR reaches the verifier and the lowerings without passing the
    builder; the loop holds one body region (:func:`_scf_for_region_error`).
    :func:`_scf_for_error` applies it, and the C++ engine reports the
    same text (``rocke_i_scf_for_carried_descriptor_error``).
    """
    for index, init in enumerate(op.operands[3:]):
        if _is_buffer_descriptor(init):
            return _loop_carried_descriptor_message(index)
    for body_op in op.regions[0].ops:
        if body_op.name != "scf.yield":
            continue
        for index, value in enumerate(body_op.operands):
            if _is_buffer_descriptor(value):
                return _loop_carried_descriptor_message(index)
    return None


# The sizes one raw buffer load or store moves: the i8, i16, i32, v2i32 and v4i32
# forms of the raw buffer intrinsics. The hardware range-checks an access of 4
# bytes or more per 4-byte component and a 1- or 2-byte access whole, so the
# narrow forms are the ones that keep a byte-exact last element.
_BUFFER_ACCESS_BYTES = (1, 2, 4, 8, 16)


def _buffer_access_bytes(op_name: str, elem: Type, count: int) -> int:
    """The bytes one buffer access of ``count`` ``elem`` elements moves, or refuse it.

    The element is any scalar whose width is whole bytes and that has a value
    form (not one of ``core.storage.SCALE_ENCODINGS``, the MMA scale encodings,
    whose bytes move as u8); ``count`` is an int and ``count`` elements together
    must make one of :data:`_BUFFER_ACCESS_BYTES`.
    The C++ builder (``rocke_i_buffer_access_bytes``, whose count is a C int)
    refuses with the same texts.
    """
    if isinstance(elem, (VectorType, PtrType, SmemType)):
        raise TypeError(
            f"{op_name}: the element type must be a scalar, got {elem.name}"
        )
    if elem.name in SCALE_ENCODINGS:
        raise TypeError(
            f"{op_name}: {elem.name} is an MMA scale encoding with no value form; "
            "move its bytes as u8"
        )
    bits = type_bits(elem)
    if bits % 8 != 0:
        raise ValueError(
            f"{op_name}: {elem.name} elements are {bits} bits, not whole bytes; "
            "a buffer access moves whole bytes"
        )
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"{op_name}: n must be an int, got {count!r}")
    if count < 1:
        raise ValueError(f"{op_name}: n must be at least 1, got {count}")
    nbytes = count * bits // 8
    if nbytes not in _BUFFER_ACCESS_BYTES:
        raise ValueError(
            f"{op_name}: {count} x {elem.name} is {nbytes} bytes; a buffer access "
            "moves 1, 2, 4, 8 or 16 bytes"
        )
    return nbytes


def _buffer_vector_bytes(op_name: str, role: str, vector_type: Type) -> int:
    """The bytes a buffer access whose ``role`` (the loaded result, the stored
    value) has type ``vector_type`` moves, or refuse it.

    Both are vectors; their elements and width follow
    :func:`_buffer_access_bytes`. The C++ engine refuses with the same texts.
    """
    if not isinstance(vector_type, VectorType):
        raise TypeError(
            f"{op_name}: the {role} must be a vector, got {vector_type.name}; "
            "a one-element vector is vector_splat(x, 1)"
        )
    return _buffer_access_bytes(op_name, vector_type.elem, vector_type.count)


def _buffer_op_bytes(op: Op) -> int:
    """:func:`_buffer_vector_bytes` for a built ``tile.buffer_load_vN`` (three
    operands, one result: the loaded vector) or ``tile.buffer_store_vN`` (four
    operands, the last the stored vector, no result), after its operand and
    result counts: serialized IR reaches the verifier and the lowerings without
    passing the builder. The C++ engine (``rocke_i_buffer_op_bytes``) refuses
    with the same texts."""
    if op.name == "tile.buffer_load_vN":
        operands, results, role = 3, 1, "result"
        expected = "3 operands / 1 result"
    elif op.name == "tile.buffer_store_vN":
        operands, results, role = 4, 0, "value"
        expected = "4 operands / 0 results"
    else:
        raise ValueError(f"{op.name} is not a buffer_load_vN or buffer_store_vN op")
    if len(op.operands) != operands or len(op.results) != results:
        raise ValueError(
            f"{op.name}: expected {expected}, got {len(op.operands)} / "
            f"{len(op.results)}"
        )
    access_type = op.results[0].type if results else op.operands[3].type
    return _buffer_vector_bytes(op.name, role, access_type)


def _global_ptr_offset_error(
    ptr_type: Type, byte_off_type: Type, result_type: Optional[Type] = None
) -> Optional[str]:
    """The error for a ``global_ptr_offset`` whose operands (and, once built,
    result) have these types, or None when they are valid.

    The pointer is a global pointer and the result has its type. The offset is
    i64 and is not widened implicitly: it may be negative (the result may point
    before the allocation), and zero-extending an i32 would turn -1 into 4 GiB.
    The builder, the verifier and every lowering use this rule, and the C++
    engine (``rocke_i_global_ptr_offset_error``) reports the same texts.
    """
    if not isinstance(ptr_type, PtrType) or ptr_type.space != "global":
        return f"global_ptr_offset ptr must be a global pointer, got {ptr_type.name}"
    if byte_off_type != I64:
        return (
            f"global_ptr_offset byte_off must be i64, got {byte_off_type.name}; "
            "widen it with sext (a signed offset) or zext (an unsigned one)"
        )
    if result_type is not None and result_type != ptr_type:
        return (
            "global_ptr_offset result must have the pointer's type "
            f"{ptr_type.name}, got {result_type.name}"
        )
    return None


_COMM_PUT_TYPES = (I64, I32, I64, I64, I64, I64, I64, I32)


def _comm_provider_error(op: "Op") -> Optional[str]:
    provider = op.attrs.get("provider", "cco")
    if not isinstance(provider, str) or provider not in _COMM_PROVIDERS:
        return f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
    return None


def _comm_put_op_error(op: "Op") -> Optional[str]:
    if tuple(v.type for v in op.operands) != _COMM_PUT_TYPES or op.results:
        return "comm.put expects (i64 ctx, i32 peer, i64 dst_window, i64 dst_offset, i64 src_window, i64 src_offset, i64 nbytes, i32 queue)"
    if "remote_signal" in op.attrs and not isinstance(op.attrs["remote_signal"], bool):
        return f"comm.put remote_signal attr must be bool, got {op.attrs['remote_signal']!r}"
    return _comm_provider_error(op)


def _comm_peer_ptr_op_error(op: "Op") -> Optional[str]:
    if [v.type for v in op.operands] != [I64, I32, I64] or len(op.results) != 1:
        return "comm.peer_ptr expects (i64 window, i32 peer, i64 byte_offset) and one result"
    ty = op.results[0].type
    if not isinstance(ty, PtrType) or ty.space != "global":
        return "comm.peer_ptr expects a global pointer result"
    return _comm_provider_error(op)


def _comm_local_ptr_op_error(op: "Op") -> Optional[str]:
    if [v.type for v in op.operands] != [I64, I64] or len(op.results) != 1:
        return "comm.local_ptr expects (i64 window, i64 byte_offset) and one result"
    ty = op.results[0].type
    if not isinstance(ty, PtrType) or ty.space != "global":
        return "comm.local_ptr expects a global pointer result"
    return _comm_provider_error(op)


def _comm_quiet_op_error(op: "Op") -> Optional[str]:
    if [v.type for v in op.operands] != [I64, I32, I32] or op.results:
        return "comm.quiet expects (i64 ctx, i32 peer, i32 queue)"
    return _comm_provider_error(op)


def _global_store_ordering_error(
    val_type: Type, align: int, ordering: Any
) -> Optional[str]:
    """Validate ``ordering`` on ``memref.global_store_typed`` (LLVM atomic store)."""
    if ordering not in _FLAG_STORE_ORDERINGS:
        return f"unknown global_store ordering {ordering!r}"
    if isinstance(val_type, VectorType):
        return (
            f"global_store with ordering={ordering!r} requires a scalar value, "
            f"got {val_type.name}"
        )
    try:
        nbytes = type_bytes(val_type)
    except ValueError:
        return (
            f"global_store with ordering={ordering!r} requires a byte-sized scalar, "
            f"got {val_type.name}"
        )
    if nbytes not in (1, 2, 4, 8):
        return (
            f"global_store with ordering={ordering!r} requires a 1/2/4/8-byte scalar, "
            f"got {val_type.name} ({nbytes} bytes)"
        )
    if not isinstance(align, int) or isinstance(align, bool) or align < nbytes:
        return (
            f"global_store with ordering={ordering!r} requires align >= {nbytes} "
            f"for {val_type.name}, got align={align}"
        )
    return None


def _comm_wait_signal_op_error(op: "Op") -> Optional[str]:
    if [v.type for v in op.operands] != [I64, I32, I32, I64] or op.results:
        return (
            "comm.wait_signal expects (i64 ctx, i32 src_peer, i32 queue, i64 expected)"
        )
    return _comm_provider_error(op)


def _global_ptr_offset_op_error(op: "Op") -> Optional[str]:
    """:func:`_global_ptr_offset_error` for a built ``tile.global_ptr_offset``
    op, after its operand and result counts: serialized IR reaches the verifier
    and the lowerings without passing the builder."""
    if len(op.operands) != 2 or len(op.results) != 1:
        return "global_ptr_offset expects two operands and one result"
    ptr, byte_off = op.operands
    return _global_ptr_offset_error(ptr.type, byte_off.type, op.results[0].type)


def _global_ptr_to_i64_error(
    ptr_type: Type, result_type: Optional[Type] = None
) -> Optional[str]:
    """The error for a ``global_ptr_to_i64`` whose operand (and, once built,
    result) have these types, or None when they are valid: a global pointer
    and an i64 result. The builder, the verifier and every lowering use this
    rule, and the C++ engine (``rocke_i_global_ptr_to_i64_error``) reports the
    same texts.
    """
    if not isinstance(ptr_type, PtrType) or ptr_type.space != "global":
        return f"global_ptr_to_i64 ptr must be a global pointer, got {ptr_type.name}"
    if result_type is not None and result_type != I64:
        return f"global_ptr_to_i64 result must be i64, got {result_type.name}"
    return None


def _global_ptr_to_i64_op_error(op: "Op") -> Optional[str]:
    """:func:`_global_ptr_to_i64_error` for a built ``tile.global_ptr_to_i64``
    op, after its operand and result counts: serialized IR reaches the verifier
    and the lowerings without passing the builder."""
    if len(op.operands) != 1 or len(op.results) != 1:
        return "global_ptr_to_i64 expects one operand and one result"
    return _global_ptr_to_i64_error(op.operands[0].type, op.results[0].type)


def _trap_op_error(op: "Op") -> Optional[str]:
    """The error for a built ``tile.trap`` op that is not bare, or None.

    A trap takes no operands, defines no results and holds no regions; the
    lowerings emit only the trap call, so a result would reach its uses
    undefined. Serialized IR reaches the verifier and the lowerings without
    passing the builder, so they all use this rule, and the C++ engine
    (``rocke_i_trap_op_error``) reports the same text.
    """
    if op.operands or op.results or op.regions:
        return "trap takes no operands, results or regions"
    return None


def gpu_check_word_symbol(kernel_name: str) -> str:
    """The code-object symbol of ``kernel_name``'s GPU-check word.

    A kernel that holds a ``gpu_checked_value`` defines this i32 global, zero
    at load. A lane whose fact is false stores 1 to it and returns, so the
    launch completes and the host reads the word to fail it (``rocke.runtime``).
    Both lowerings emit it under this name, and the C++ engine
    (``rocke_i_gpu_check_word_symbol``) spells it the same way.
    """
    return f"rocke_gpu_check_failed_{kernel_name}"


# The op on a gpu_checked_value's failure path: a lane whose fact is false
# stores to the kernel's GPU-check word and returns. The builder emits it, and
# kernel_checks_on_gpu and the recipe launch plan look for it by this name.
GPU_CHECK_FAILED_OP = "tile.gpu_check_failed"


def kernel_checks_on_gpu(kernel: KernelDef) -> bool:
    """Whether ``kernel`` holds a ``tile.gpu_check_failed`` op, so a false
    ``gpu_checked_value`` fact stores to its GPU-check word.

    This is the one test of whether a kernel checks a value on the GPU, and the
    C++ engine's ``rocke_i_kernel_checks_on_gpu`` is its twin. It looks for the
    failure op, not the range marker: optimization drops a marker whose result
    nothing uses, while the failure path, which stores, stays.
    """
    return _region_checks_on_gpu(kernel.body.ops)


def _region_checks_on_gpu(ops: list[Op]) -> bool:
    return any(
        op.name == GPU_CHECK_FAILED_OP
        or any(_region_checks_on_gpu(region.ops) for region in op.regions)
        for op in ops
    )


# Why a kernel holding a gpu_checked_value must not be launched from its code
# object alone: nothing but rocke.runtime reads its GPU-check word, so a false
# fact would go unseen. Every door that hands out a code object or a plan to
# launch one refuses such a kernel with this text (ParameterContract's
# code_object_refusal and the recipe launch plans), and the C++ engine's
# recipe plan uses the same words (ROCKE_GPU_CHECK_UNREAD_REASON).
GPU_CHECK_UNREAD_REASON = (
    "only rocke's runtime reads this kernel's GPU-check word, so a false "
    "gpu_checked_value fact would go unseen"
)

# Why a kernel whose parameters state facts must not be launched from its code
# object alone or from a recipe launch plan: neither reads the facts, and only
# KernelLauncher.from_artifact checks them. Every such door refuses the kernel
# with this text (ParameterContract's code_object_refusal and the recipe launch
# plans); the C++ engine's recipe plan uses the same words
# (ROCKE_PARAM_FACTS_UNCHECKED_REASON).
PARAM_FACTS_UNCHECKED_REASON = (
    "parameters carry facts, which a launch from a code object or from a launch "
    "plan does not check"
)

# What every door that refuses a kernel tells its caller to do instead
# (ROCKE_LAUNCH_THROUGH_FROM_ARTIFACT in the C++ engine).
LAUNCH_THROUGH_FROM_ARTIFACT = "launch it through KernelLauncher.from_artifact"


def _gpu_check_failed_op_error(op: Op) -> str | None:
    """The error for a built ``tile.gpu_check_failed`` op that is not bare, or
    None (``rocke_i_gpu_check_failed_op_error`` in the C++ engine, same text).

    The lowerings emit only the store to the kernel's check word and the end
    of the wave, so an operand would be ignored and a result undefined.
    """
    if op.operands or op.results or op.regions:
        return "gpu_check_failed takes no operands, results or regions"
    return None


def _ldexp_types_error(
    value_type: Type, exponent_type: Type, result_type: Type
) -> str | None:
    """The error for ``math.ldexp`` on these types, or None: the op takes an
    f32 value and an i32 exponent and gives an f32."""
    if (
        value_type.name != "f32"
        or exponent_type.name != "i32"
        or result_type.name != "f32"
    ):
        return (
            f"ldexp takes an f32 value and an i32 exponent and gives an f32, got "
            f"{value_type.name}, {exponent_type.name} -> {result_type.name}"
        )
    return None


def _ldexp_op_error(op: Op) -> str | None:
    """The error for a built ``math.ldexp`` op, or None.

    Serialized IR reaches the verifier and the lowerings without passing the
    builder, so they all use this rule, and the C++ engine
    (``rocke_i_ldexp_op_error``) reports the same text.
    """
    if len(op.operands) != 2 or len(op.results) != 1 or op.regions:
        return "ldexp takes two operands and gives one result"
    value, exponent = op.operands
    return _ldexp_types_error(value.type, exponent.type, op.results[0].type)


# The two branches of an scf.if_else, in region order.
_IF_ELSE_BRANCHES = ("then", "else")

# The refusal for an scf.yield that is not directly in a region that takes
# yields: an scf.for body or a branch of an scf.if_else with results. The
# verifier and both lowerings report it, in both engines (the C++ engine's
# ROCKE_ORPHAN_YIELD_ERROR has the same text).
_ORPHAN_YIELD_ERROR = (
    "scf.yield must be directly in an scf.for body or in a branch of an "
    "scf.if_else with results"
)

# The refusal for an scf.for body with an scf.yield before its last op: the loop
# takes its carried values only from the yield that ends its body. The C++
# engine's rocke_i_scf_for_error reports the same text.
_LOOP_EARLY_YIELD_ERROR = (
    "scf.for body yields before its last op; a loop takes its values only from "
    "the scf.yield that ends its body"
)

# The ops whose regions take the scf.yield ops directly in them: an scf.for
# carries its body's yield into the next trip, and an scf.if_else applies its own
# rule (_if_else_error) to its branches. Every other region, the kernel body
# and an scf.if branch among them, passes a yield on to nothing.
_YIELD_OWNING_OPS = ("scf.for", "scf.if_else")


def _nested_orphan_yield(op: Op) -> Op | None:
    """The first ``scf.yield`` in a region of ``op`` that takes no yields,
    searched through every such region nested in it; None when there is none
    or ``op`` owns its regions' yields (:data:`_YIELD_OWNING_OPS`).

    The search stops at an owning op, whose own rule covers its regions.
    """
    if op.name in _YIELD_OWNING_OPS:
        return None
    for region in op.regions:
        found = _orphan_yield(region.ops)
        if found is not None:
            return found
    return None


def _orphan_yield(ops: Sequence[Op]) -> Op | None:
    """The first ``scf.yield`` among ``ops``, or in a region nested in them that
    takes no yields (:func:`_nested_orphan_yield`); None when there is none.

    Called on the ops of a region that takes no yields (the kernel body), it
    tells whether the region holds an orphan yield, and returns the first; the
    if/else rule calls it on a branch's ops.
    """
    for op in ops:
        if op.name == "scf.yield":
            return op
        found = _nested_orphan_yield(op)
        if found is not None:
            return found
    return None


def _single_region_error(op: Op, region_role: str) -> str | None:
    """The refusal for ``op`` when it does not hold exactly one region, its
    ``region_role`` region (``"body"``, ``"then"``), or None when it does.

    The rule and the lowerings of a one-region op read only that region, so a
    second one would be dropped unchecked and a missing one cannot be read.
    Serialized IR can hold any region count, so the verifier and every
    lowering check this before they read the region, in both engines
    (``single_region_error``).
    """
    if len(op.regions) != 1:
        return f"{op.name}: expected 1 {region_role} region, got {len(op.regions)}"
    return None


def _scf_for_region_error(op: Op) -> str | None:
    """The refusal for the ``scf.for`` ``op`` when it does not hold exactly one
    region, its body, or None when it does (:func:`_single_region_error`).

    The verifier checks this before it reads the body; :func:`_scf_for_error`
    checks it first.
    """
    return _single_region_error(op, "body")


def _scf_if_condition_error(op: Op) -> str | None:
    """The refusal for the ``scf.if`` ``op`` when it does not have exactly one
    condition operand, or None when it does (``rocke_i_scf_if_condition_error``
    in the C++ engine, same text). The verifier reports it beside the region
    rule; :func:`_scf_if_error` checks it first.
    """
    if len(op.operands) != 1:
        return "scf.if expects exactly 1 condition operand"
    return None


def _scf_if_region_error(op: Op) -> str | None:
    """The refusal for the ``scf.if`` ``op`` when it does not hold exactly one
    region, its then region, or None when it does
    (:func:`_single_region_error`; ``rocke_i_scf_if_region_error`` in the C++
    engine). An ``scf.if`` has no else region (``scf.if_else`` has one).
    """
    return _single_region_error(op, "then")


def _scf_if_error(op: Op) -> str | None:
    """The refusal for the ``scf.if`` ``op``, or None when it has exactly one
    condition (:func:`_scf_if_condition_error`) and one then region
    (:func:`_scf_if_region_error`), checked in that order.

    Serialized IR can hold any operand or region count, so every lowering of
    ``scf.if`` checks this before it reads the condition or the region, in
    both engines (``rocke_i_scf_if_error``).
    """
    return _scf_if_condition_error(op) or _scf_if_region_error(op)


def _scf_for_carried_count_error(op: Op) -> str | None:
    """The refusal for the ``scf.for`` ``op`` when its counts of carried values
    disagree, or None when they agree.

    The ``num_iter_args`` attr (0 when absent) gives the count, and only a
    plain int can give it (a bool, a float or a string is refused, as the C++
    engine refuses any attr but an int one); the init operands (the operands after
    lower, upper and step), the ``iter_args`` metadata list (empty when absent)
    and the results each hold one entry per carried value.
    """
    count = op.attrs.get("num_iter_args", 0)
    if not is_plain_int(count):
        return "scf.for num_iter_args must be an integer count of carried values"
    metadata = op.attrs.get("iter_args", [])
    if not isinstance(metadata, list):
        return "scf.for iter_args metadata must be a list"
    for what, actual in (
        ("init operands", len(op.operands[3:])),
        ("metadata entries", len(metadata)),
        ("results", len(op.results)),
    ):
        if actual != count:
            return f"scf.for declares {count} iter_args but has {actual} {what}"
    return None


def _untyped_value_message(
    value_type: object, what: str, index: int, expected: str
) -> str | None:
    """The refusal for value ``index`` of ``what`` (``"scf.for result"``,
    say) when its type ``value_type`` is not a :class:`Type`, or None when it
    is.

    The builders and the IR parser type every value, but a value built or
    edited by hand can lack a type. The loop rule (:func:`_scf_for_error`) and
    the if/else rule (:func:`_if_else_error`) check each value with it before
    they read its type's name, and both report it as a ``TypeError`` (a missing
    type is the wrong kind of object), as the if/else builder refuses a result
    type; the operand rule (:func:`_operand_types_error`) checks each operand
    with it too. The C++ engine (``rocke_i_untyped_value_message``) writes the
    same text, spelling its missing type ``None``, with ``ROCKE_ERR_TYPE``.
    """
    if isinstance(value_type, Type):
        return None
    return f"{what} {index} failed - type={value_type!r}, expected {expected}"


def _scf_for_metadata_entry_error(op: Op) -> ValueError | TypeError | None:
    """The refusal for the ``scf.for`` ``op``, for its caller to raise, when an
    ``iter_args`` metadata entry does not describe its carried value, or None
    when every entry does.

    The counts of carried values agree (:func:`_scf_for_carried_count_error`).
    Entry ``i`` is a map whose ``name`` is a non-empty string and whose
    ``type`` names the type of init operand ``i``; result ``i`` has that type
    too. An entry with no type name gets the IR parser's refusal
    (:func:`_untyped_loop_value_message`), so a loop gets one text whichever
    of the two meets it first. An init operand or result with no type is a
    ``TypeError`` (:func:`_untyped_value_message`), returned before its type is
    read; every other refusal is a ``ValueError``.
    """
    for index, (entry, init, result) in enumerate(
        zip(op.attrs.get("iter_args", []), op.operands[3:], op.results)
    ):
        if not isinstance(entry, dict):
            return ValueError(f"scf.for iter_arg {index} metadata must be a map")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            return ValueError(f"scf.for iter_arg {index} metadata has no name")
        type_name = entry.get("type")
        if not isinstance(type_name, str):
            return ValueError(_untyped_loop_value_message(name))
        error = _untyped_value_message(
            init.type, "scf.for init operand", index, "an IR type"
        )
        if error is not None:
            return TypeError(error)
        if type_name != init.type.name:
            return ValueError(
                f"scf.for iter_arg {name} metadata type '{type_name}' "
                f"does not match init type '{init.type.name}'"
            )
        error = _untyped_value_message(
            result.type, "scf.for result", index, init.type.name
        )
        if error is not None:
            return TypeError(error)
        if result.type != init.type:
            return ValueError(
                f"scf.for result type '{result.type.name}' does not match "
                f"iter_arg {name} type '{init.type.name}'"
            )
    return None


def _scf_for_yield_error(op: Op) -> ValueError | TypeError | None:
    """The refusal for the ``scf.yield`` ops directly in the body of the
    ``scf.for`` ``op``, for its caller to raise, whose carried-value counts
    agree (:func:`_scf_for_carried_count_error`), or None when they are sound.

    The loop takes its carried values from the one ``scf.yield`` that ends its
    body, so the body yields only at its end; it ends in a yield of one value
    per init operand, of that operand's type, whenever the loop carries any. A
    loop that carries none may end in an empty yield or in none. A yielded
    value with no type is a ``TypeError`` (:func:`_untyped_value_message`),
    returned before its type is read; every other refusal is a ``ValueError``.
    The loop holds one body region (:func:`_scf_for_region_error`).
    """
    body_ops = op.regions[0].ops
    carried = op.operands[3:]
    count = len(carried)
    if any(body_op.name == "scf.yield" for body_op in body_ops[:-1]):
        return ValueError(_LOOP_EARLY_YIELD_ERROR)
    if not body_ops or body_ops[-1].name != "scf.yield":
        if not count:
            return None
        return ValueError(
            f"scf.for carries {count} values, so its body must end in scf.yield "
            f"of {count} values"
        )
    yielded = body_ops[-1].operands
    if len(yielded) != count:
        return ValueError(
            f"scf.for carries {count} values, but its body yields {len(yielded)} values"
        )
    for index, (init, value) in enumerate(zip(carried, yielded)):
        error = _untyped_value_message(
            value.type, "scf.for body yield", index, init.type.name
        )
        if error is not None:
            return TypeError(error)
        if value.type != init.type:
            return ValueError(
                f"scf.for iter_arg {index} is {init.type.name}, but its body "
                f"yields {value.type.name}"
            )
    return None


def _scf_for_error(op: Op) -> ValueError | TypeError | None:
    """The refusal for the ``scf.for`` ``op``, for its caller to raise, or None
    when the loop is sound.

    A loop holds exactly one region, its body
    (:func:`_scf_for_region_error`); its counts of carried values agree
    (:func:`_scf_for_carried_count_error`) and its ``iter_args`` metadata
    describes them (:func:`_scf_for_metadata_entry_error`); it cannot carry a buffer
    descriptor (:func:`_scf_for_carried_descriptor_error`); its body yields
    once, at its end, the values it carries (:func:`_scf_for_yield_error`); and
    it takes only the yields directly in its body, so its body nests none in a
    region that takes no yields (an ``scf.if`` in the body, say;
    :data:`_ORPHAN_YIELD_ERROR`). It accepts any operand count and refuses any
    region count but one, as serialized IR reaches the verifier and the
    lowerings without passing the builder. A value with no type is a
    ``TypeError``, as in an if/else (:func:`_untyped_value_message`); every
    other refusal is a ``ValueError``, so the sub-rules that cannot meet a
    missing type return only its text. The verifier and every lowering of
    ``scf.for`` use it, in both engines (``rocke_i_scf_for_error``, which
    returns the matching status).
    """
    error = _scf_for_region_error(op)
    if error is not None:
        return ValueError(error)
    error = _scf_for_carried_count_error(op)
    if error is not None:
        return ValueError(error)
    refusal = _scf_for_metadata_entry_error(op)
    if refusal is not None:
        return refusal
    error = _scf_for_carried_descriptor_error(op)
    if error is not None:
        return ValueError(error)
    refusal = _scf_for_yield_error(op)
    if refusal is not None:
        return refusal
    body = op.regions[0]
    if any(_nested_orphan_yield(body_op) is not None for body_op in body.ops):
        return ValueError(_ORPHAN_YIELD_ERROR)
    return None


def _refuse_malformed_control_flow(ops: Sequence[Op]) -> None:
    """Apply the rule of every ``scf.for`` (:func:`_scf_for_error`), every
    ``scf.if`` (:func:`_scf_if_error`) and every ``scf.if_else``
    (:func:`_if_else_error`) among ``ops`` and nested in them.

    A lowering calls it on a loop body it does not lower (an unrolled loop of
    zero trips), so that body's malformed loop, scf.if or if/else is refused as
    it is wherever the body is lowered; the C++ engine's
    ``rocke_i_check_control_flow`` is its twin.
    """
    for op in ops:
        if op.name == "scf.for":
            refusal = _scf_for_error(op)
            if refusal is not None:
                raise refusal
        elif op.name == "scf.if":
            error = _scf_if_error(op)
            if error is not None:
                raise ValueError(error)
        elif op.name == "scf.if_else":
            refusal = _if_else_error(op)
            if refusal is not None:
                raise refusal
        for region in op.regions:
            _refuse_malformed_control_flow(region.ops)


def _if_else_result_type_error(
    index: int, result_type: object
) -> TypeError | ValueError | None:
    """The refusal, for its caller to raise, of an ``scf.if_else`` result
    ``index`` of type ``result_type`` that an if/else cannot carry, or None.

    A result needs a type (:func:`_untyped_value_message`, ``TypeError``);
    this comes first, so no later rule reads a missing type. A packed-only type has
    no value form (:func:`_packed_only_value_error`, ``TypeError``). An LDS
    allocation is a name the lowerings resolve to its base, not a value:
    neither the phi (LLVM) nor the variable (HIP) that holds a result can hold
    one (``ValueError``). The packed-only rule comes before the LDS rule, so an
    LDS tile of i4 gets its ``TypeError``. The builder and
    :func:`_if_else_error` use this rule, and the C++ engine
    (``rocke_i_check_if_else_result_type``) reports the same type and text.
    """
    error = _untyped_value_message(
        result_type, "scf.if_else result", index, "an IR type"
    ) or _packed_only_value_error("scf.if_else", result_type)
    if error is not None:
        return TypeError(error)
    if isinstance(result_type, SmemType):
        return ValueError(
            f"scf.if_else result {index} is an LDS allocation, which an if/else "
            "cannot carry; allocate before the if/else and yield an offset into "
            "the allocation instead"
        )
    return None


def _if_else_branch_yield_error(op: Op, branch: int) -> TypeError | ValueError | None:
    """The refusal, for its caller to raise, of branch ``branch`` (0 then, 1
    else) of the ``scf.if_else`` ``op``, whose condition and branch counts
    :func:`_if_else_error` has checked, or None when it is sound.

    Only the ``scf.yield`` that ends a branch of an if/else with results has
    its values taken, so a branch holds no other ``scf.yield``, directly or in
    a region nested in it that does not take yields (an ``scf.if``,
    :func:`_orphan_yield`); a nested ``scf.for`` or ``scf.if_else`` owns the
    yields in its regions. That closing ``scf.yield`` gives
    one value per result, of the result's type, and never a buffer descriptor
    (:func:`_is_buffer_descriptor`): neither the phi (LLVM) nor the variable
    (HIP) that holds a result can hold the lowered descriptor. A yielded value
    with no type (:func:`_untyped_value_message`) is a ``TypeError``, returned
    before any rule reads its type; every other refusal is a ``ValueError``.
    """
    name = _IF_ELSE_BRANCHES[branch]
    count = len(op.results)
    region = op.regions[branch]
    if not count:
        if _orphan_yield(region.ops) is not None:
            return ValueError(
                f"scf.if_else has no results, so its {name} branch cannot "
                "contain scf.yield"
            )
        return None
    if not region.ops or region.ops[-1].name != "scf.yield":
        return ValueError(
            f"scf.if_else has {count} results, so its {name} branch must end in "
            f"scf.yield of {count} values"
        )
    if _orphan_yield(region.ops[:-1]) is not None:
        return ValueError(
            f"scf.if_else has {count} results, so its {name} branch must yield "
            "only at its end"
        )
    yld = region.ops[-1]
    if len(yld.operands) != count:
        return ValueError(
            f"scf.if_else has {count} results, but its {name} branch yields "
            f"{len(yld.operands)} values"
        )
    for index, (result, value) in enumerate(zip(op.results, yld.operands)):
        if _is_buffer_descriptor(value):
            return ValueError(
                f"scf.if_else result {index}: its {name} branch yields a buffer "
                "descriptor, which an if/else cannot carry; yield the values the "
                "descriptor is built from and build it after the if/else"
            )
        error = _untyped_value_message(
            value.type, f"scf.if_else {name} branch yield", index, result.type.name
        )
        if error is not None:
            return TypeError(error)
        if value.type != result.type:
            return ValueError(
                f"scf.if_else result {index} is {result.type.name}, but its {name} "
                f"branch yields {value.type.name}"
            )
    return None


def _if_else_error(op: Op) -> TypeError | ValueError | None:
    """The refusal, for its caller to raise, of the ``scf.if_else`` ``op``, or
    None when it is sound.

    Every ``scf.if_else`` has one condition and two branches, and each result
    is a type an if/else can carry (:func:`_if_else_result_type_error`); each
    branch then follows :func:`_if_else_branch_yield_error`. The builder, the
    verifier and every lowering refuse anything else with these types and
    texts, in both engines (``rocke_i_if_else_yields``). The counts are checked
    first, as serialized IR reaches the verifier and the lowerings without
    passing the builder.
    """
    if len(op.operands) != 1 or len(op.regions) != 2:
        return ValueError(
            f"scf.if_else: expected 1 condition / 2 branches, got "
            f"{len(op.operands)} / {len(op.regions)}"
        )
    for index, result in enumerate(op.results):
        refusal = _if_else_result_type_error(index, result.type)
        if refusal is not None:
            return refusal
    for branch in range(len(_IF_ELSE_BRANCHES)):
        refusal = _if_else_branch_yield_error(op, branch)
        if refusal is not None:
            return refusal
    return None


def _if_else_yields(op: Op) -> tuple[Op | None, Op | None]:
    """The ``scf.yield`` that ends the then and the else branch of the
    ``scf.if_else`` ``op``; both None when ``op`` has no results. Raises the
    refusal of :func:`_if_else_error` first, so the lowerings read only a
    sound if/else."""
    refusal = _if_else_error(op)
    if refusal is not None:
        raise refusal
    if not op.results:
        return None, None
    return op.regions[0].ops[-1], op.regions[1].ops[-1]


# ----------------------------- Values / Ops ------------------------------


@dataclass
class Value:
    name: str
    type: Type
    op: Optional["Op"] = None
    # The declaration of a kernel parameter's Value (``IRBuilder.param``,
    # ``ir_serialize.parse``); ``None`` for every other Value. Its facts are read
    # through ``rocke.core.facts.stated_facts_of``.
    param: Param | None = field(default=None, compare=False, repr=False)

    def __repr__(self) -> str:
        return self.name

    def __bool__(self) -> bool:
        raise TypeError(
            "rocke SSA Value cannot be used as a Python bool. "
            "Use IRBuilder.static_if(...) for Python-time branches or "
            "IRBuilder.scf_if(...) for runtime branches."
        )


@dataclass
class Op:
    name: str
    operands: list[Value] = field(default_factory=list)
    results: list[Value] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    regions: list["Region"] = field(default_factory=list)
    loc: Optional[str] = None

    @property
    def result(self) -> Value:
        if len(self.results) != 1:
            raise ValueError(f"op {self.name!r} has {len(self.results)} results, not 1")
        return self.results[0]

    @property
    def is_pure(self) -> bool:
        if "pure" in self.attrs:
            return bool(self.attrs["pure"])
        return is_pure_op_name(self.name)


@dataclass
class Region:
    label: str
    ops: list[Op] = field(default_factory=list)


@dataclass
class Param:
    name: str
    type: Type
    attrs: dict[str, Any] = field(default_factory=dict)
    # The kernel's parameters declared before this one, the only ones a
    # relation in ``attrs`` may name. Set wherever a Param is declared
    # (``IRBuilder.param``, ``ir_serialize.parse``).
    declared_before: tuple[Param, ...] = field(default=(), compare=False, repr=False)


@dataclass
class KernelDef:
    name: str
    params: list[Param]
    body: Region
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def max_workgroup_size(self) -> int:
        """The upper bound on threads-per-block at launch time. This
        gets baked into the AMDGPU kernel attributes
        (`amdgpu-flat-work-group-size="64,N"`); launching with more
        than N threads/block triggers a HIP `unspecified launch
        failure`.

        A kernel states its block size in one of two attrs, never both (the
        verifier refuses both): ``workgroup_size`` is the exact block size the
        kernel must be launched with, and ``max_workgroup_size`` an upper bound
        it may be launched below. Either one is the bound returned here, so the
        two lower to the same bytes. Defaults to 256 for legacy kernels."""
        if "workgroup_size" in self.attrs:
            return int(self.attrs["workgroup_size"])
        return int(self.attrs.get("max_workgroup_size", 256))

    @property
    def cluster_dims(self) -> Optional[tuple[int, int, int]]:
        """The gfx1250 workgroup-cluster shape ``(x, y, z)`` the kernel must be
        launched with, or ``None`` for a kernel without one."""
        value = self.attrs.get("cluster_dims")
        return None if value is None else check_cluster_dims(value)


# -------------------------- source locations ------------------------------

# Opt-in only. Capturing a Python frame per op costs real time on dispatch
# sweeps that build thousands of kernels, and populating ``Op.loc`` makes the
# lowering emit debug metadata, which changes the emitted ``.ll`` bytes. Both
# are unwanted by default, so this stays off unless a caller asks for it.
LOC_CAPTURE_ENV = "ROCKE_DEBUG_LOC"

# Frames inside ``core/`` are the builder machinery itself (this file, the
# helpers it calls, the isa backends), never the code that asked for an op.
_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_PREFIX = _CORE_DIR + os.sep

# The rest of the rocke package -- ``helpers/``, ``instances/`` -- is authoring
# code: a shipped kernel is written there, so those frames are exactly the ones
# worth showing. Classified before the site-packages rule below, because an
# installed rocke lives in site-packages and would otherwise be mistaken for the
# harness that launched the build, ending the walk before it captured anything.
# That is what keeps a kernel's locations the same whether rocke is imported
# from a checkout or from a wheel.
_ROCKE_PREFIX = os.path.dirname(_CORE_DIR) + os.sep

# Where the authoring stack stops being the user's. Above the outermost
# interesting frame sits whatever launched the build -- runpy, unittest, a test
# runner in site-packages -- and none of it emitted any GPU instruction.
_STDLIB_DIR = os.path.dirname(os.path.abspath(os.__file__))

# A kernel built through several layers of helpers is ~8 frames deep; the cap is
# only there so a pathological recursion cannot produce unbounded metadata.
_MAX_LOC_FRAMES = 16

_ABSPATH: dict[str, str] = {}
_FRAME_ROLE: dict[str, str] = {}  # abs path -> "core" | "runner" | "user"
_CODE_POSITIONS: dict[Any, list[Any]] = {}

# Frames are joined innermost-first; each is "<abs path>:<line>:<column>:<func>".
# Packing the whole chain into the existing ``Op.loc`` string keeps the IR schema
# and the ``@loc`` serialization format unchanged, so it still round-trips to the
# C++ engine untouched. Backslash and semicolon in a path are escaped so they
# cannot be mistaken for the frame separator; see ``join_loc`` / ``split_loc``.
LOC_FRAME_SEP = ";"


def join_loc(frame_texts: Sequence[str]) -> str:
    """Join unescaped ``path:line:col:func`` frames with ``;``.

    ``\\`` and ``;`` in a path are escaped (``\\\\``, ``\\;``) so ``split_loc``
    can recover them. A frame with neither character is stored unchanged.
    """

    return LOC_FRAME_SEP.join(
        t.replace("\\", "\\\\").replace(";", "\\;") for t in frame_texts
    )


def split_loc(loc: str) -> list[str]:
    """Split an ``Op.loc`` on unescaped ``;`` and unescape each frame.

    A loc written without escaping (no ``;`` in any path) is unchanged, so
    hand-assigned ``file:line`` strings and Windows ``C:\\...`` paths still
    parse. ``\\\\`` and ``\\;`` are the only escapes; any other backslash is
    kept as a literal.
    """

    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(loc)
    while i < n:
        ch = loc[i]
        if ch == "\\" and i + 1 < n:
            nxt = loc[i + 1]
            if nxt in "\\;":
                buf.append(nxt)
            else:
                buf.append(ch)
                buf.append(nxt)
            i += 2
            continue
        if ch == ";":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def loc_capture_default() -> bool:
    """Whether ``IRBuilder`` captures source locations unless told otherwise."""

    return os.environ.get(LOC_CAPTURE_ENV, "") not in ("", "0")


def _abspath(filename: str) -> str:
    cached = _ABSPATH.get(filename)
    if cached is None:
        cached = os.path.abspath(filename)
        _ABSPATH[filename] = cached
    return cached


def _path_has_dir_component(path: str, name: str) -> bool:
    """True if ``name`` is a directory component of ``path``, not a substring.

    Splits only on this host's separators (``os.sep`` and ``os.altsep``), so a
    POSIX filename that happens to contain a backslash is not cut into
    components, and a native Windows path is.
    """

    seps = [os.sep]
    if os.altsep:
        seps.append(os.altsep)
    parts = [path]
    for sep in seps:
        parts = [p for part in parts for p in part.split(sep) if p]
    return name in parts


def _frame_role(filename: str) -> str:
    cached = _FRAME_ROLE.get(filename)
    if cached is None:
        if filename.startswith("<"):  # <frozen importlib...>, <string>, ...
            cached = "runner"
        else:
            path = _abspath(filename)
            if path.startswith(_CORE_PREFIX):
                cached = "core"
            elif path.startswith(_ROCKE_PREFIX):
                cached = "user"
            elif (
                path.startswith(_STDLIB_DIR + os.sep)
                or _path_has_dir_component(path, "site-packages")
                or _path_has_dir_component(path, "dist-packages")
            ):
                cached = "runner"
            else:
                cached = "user"
        _FRAME_ROLE[filename] = cached
    return cached


def _frame_column(frame: Any) -> int:
    """1-based column of the bytecode currently executing in ``frame``, or 0.

    Several ops routinely share one Python line here (``b.add(b.mul(x, y), z)``
    is three), so the column is what tells them apart.
    """

    code = frame.f_code
    positions = _CODE_POSITIONS.get(code)
    if positions is None:
        # co_positions() is 3.11+; without it every op on a line collapses.
        getter = getattr(code, "co_positions", None)
        positions = list(getter()) if getter is not None else []
        _CODE_POSITIONS[code] = positions
    if not positions:
        return 0
    index = frame.f_lasti // 2  # instructions are 2 bytes wide
    if not 0 <= index < len(positions):
        return 0
    col = positions[index][2]
    # co_positions is 0-based and may be None; DWARF columns are 1-based.
    return col + 1 if col is not None else 0


def current_source_loc() -> Optional[str]:
    """Return the authoring call stack as ``"file:line:col:func"`` frames.

    Innermost first, joined by ``;``. The innermost frame is what actually asked
    for the op -- often a one-line ``helpers/`` emitter -- and the frames above
    it are the call sites that lead there, which is what makes a hot line
    interpretable: 60 instructions on one ``global_load_f16`` line say nothing
    until you can see which phase of the kernel asked for them. The lowering
    turns the chain into DWARF inlining scopes.

    Paths are absolutized so a kernel built via a relative path still yields
    locations a trace viewer can resolve later.
    """

    frames: list[str] = []
    frame = sys._getframe()
    while frame is not None and len(frames) < _MAX_LOC_FRAMES:
        filename = frame.f_code.co_filename
        role = _frame_role(filename)
        if role == "runner":
            break
        if role == "user":
            frames.append(
                f"{_abspath(filename)}:{frame.f_lineno}"
                f":{_frame_column(frame)}:{frame.f_code.co_name}"
            )
        frame = frame.f_back
    return join_loc(frames) if frames else None


# ----------------------------- GPU checks ---------------------------------
#
# ``IRBuilder.gpu_checked_value``'s rules and messages. ``cpp/core/ir/gpu_check.cpp``
# gives the same texts.


def _declaration_text(param: Param) -> str:
    """``param``'s declaration as the author writes it:
    ``b.param("M", I32, ge=1, le=1048576)``."""
    facts = "".join(
        f", {word}={bound_text(param.attrs[word])}"
        for word in FACT_WORDS
        if word in param.attrs
    )
    return f'b.param("{param.name}", {param.type.name.upper()}{facts})'


def _gpu_check_form(
    value: Any, stated: dict[str, Any], multiple_of: Any
) -> tuple[int | None, int | None]:
    """Refuse a ``gpu_checked_value`` call that states no checkable fact.

    Returns the inclusive ``(lower, upper)`` the int bounds give, ``None`` for
    a side with no int bound.
    """
    if not isinstance(value, Value):
        raise TypeError(f"gpu_checked_value: value is an IR Value, got {value!r}")
    t = value.type
    if t not in (I32, I64):
        raise ValueError(
            f"gpu_checked_value: the value is {t.name} -- a GPU check takes an i32 "
            "or i64 value"
        )
    if not stated and multiple_of is None:
        raise ValueError(
            "gpu_checked_value: state at least one fact: ge, gt, le, lt or multiple_of"
        )
    refusals = two_bounds_refusals(stated)
    if refusals:
        raise ValueError(f"gpu_checked_value: {refusals[0]}")
    tmin, tmax = int_type_limits(t.name)
    if multiple_of is not None:
        if not is_plain_int(multiple_of):
            raise TypeError(
                f"gpu_checked_value: multiple_of is an int, got {multiple_of!r}"
            )
        if multiple_of < 1:
            raise ValueError(
                f"gpu_checked_value: multiple_of must be >= 1, got {multiple_of}"
            )
        if multiple_of > tmax:
            raise ValueError(
                f"gpu_checked_value: multiple_of={multiple_of} is outside the range of {t.name}"
            )
    for word, bound in stated.items():
        if isinstance(bound, IntExpr):
            text = bound.text(
                lambda leaf: value_text(leaf) if isinstance(leaf, Value) else repr(leaf)
            )
            raise ValueError(
                f"gpu_checked_value: {word}={text} is a host expression -- on the GPU a "
                "bound is an int or one Value; compute it with b.add / b.mul, where the "
                "instruction can be seen"
            )
        if isinstance(bound, Value):
            shown = value_text(bound)
            if bound.type != t:
                raise ValueError(
                    f"gpu_checked_value: {word}={shown} is {bound.type.name} and the "
                    f"value is {t.name} -- a bound has the value's type"
                )
            if not has_stated_facts(bound):
                raise ValueError(
                    f"gpu_checked_value: {word}={shown} has no stated facts -- a Value "
                    "bound is a kernel parameter whose declaration states facts, or a "
                    "Value gpu_checked_value returned"
                )
        elif is_plain_int(bound):
            if not tmin <= bound <= tmax:
                raise ValueError(
                    f"gpu_checked_value: {word}={bound} is outside the range of {t.name}"
                )
        else:
            raise TypeError(
                f"gpu_checked_value: {word} is an int or a Value, got {bound!r}"
            )
    lower = upper = None
    if is_plain_int(stated.get("ge")):
        lower = stated["ge"]
    elif is_plain_int(stated.get("gt")):
        lower = stated["gt"] + 1
    if is_plain_int(stated.get("le")):
        upper = stated["le"]
    elif is_plain_int(stated.get("lt")):
        upper = stated["lt"] - 1
    least = tmin if lower is None else lower
    most = tmax if upper is None else upper
    if least > most:
        ints = [
            f"{word}={bound}" for word, bound in stated.items() if is_plain_int(bound)
        ]
        verb = "leave" if len(ints) > 1 else "leaves"
        raise ValueError(
            f"gpu_checked_value: {' and '.join(ints)} {verb} no {t.name} value"
        )
    return lower, upper


def _stated_call_text(stated: dict[str, Any], multiple_of: int | None) -> str:
    """The words of a ``gpu_checked_value`` call, as ``le=4096, multiple_of=8``."""
    words = [
        f"{word}={value_text(bound) if isinstance(bound, Value) else bound}"
        for word, bound in stated.items()
    ]
    if multiple_of is not None:
        words.append(f"multiple_of={multiple_of}")
    return ", ".join(words)


def _gpu_check_host_visible_text(
    value: Value,
    sources: Sources,
    stated: dict[str, Any],
    multiple_of: int | None,
    upper: int | None,
) -> str:
    """Why the host already checks ``value``, and where its facts belong."""
    text = value_text(value)
    if value.param is not None:
        name = value.param.name
        count = len(stated) + (multiple_of is not None)
        fact = "facts" if count > 1 else "fact"
        return (
            f"gpu_checked_value: {name} is a kernel parameter. The host checks every "
            "fact of a kernel parameter before each launch through "
            "KernelLauncher.from_artifact and refuses the launch if one fails, so a GPU "
            "check here would only repeat that check.\n"
            f"Fix: state the {fact} where {name} is declared:\n"
            f'    b.param("{name}", {value.type.name.upper()}, '
            f"{_stated_call_text(stated, multiple_of)})\n"
            f"{name} is declared today as: {_declaration_text(value.param)}"
        )
    if sources.thread_ids:
        if (
            value.op is not None
            and value.op.name == THREAD_ID_OP
            and value.op.attrs.get("axis") == "x"
            and upper is not None
        ):
            return (
                f"gpu_checked_value: {text} is bounded by the kernel's workgroup size, "
                "which the host checks before each launch through "
                "KernelLauncher.from_artifact.\n"
                f'Fix: b.kernel.attrs["workgroup_size"] = {upper + 1}'
            )
        names = ", ".join(p.param.name for p in sources.params)
        params = f" and kernel parameters ({names})" if names else ""
        declarations = (
            ", and the parameters' facts on their declarations" if names else ""
        )
        return (
            f"gpu_checked_value: {text} is computed only from thread ids{params}, which "
            "the host bounds before each launch through KernelLauncher.from_artifact.\n"
            'Fix: state the workgroup size, b.kernel.attrs["workgroup_size"] = '
            f"<threads per workgroup>{declarations}; the IR range walk derives the "
            f"facts of {text} from them."
        )
    if not sources.params:
        return (
            f"gpu_checked_value: {text} is computed only from constants, so it is "
            "known when the kernel is built -- there is nothing to check on the GPU"
        )
    names = ", ".join(p.param.name for p in sources.params)
    declarations = ", ".join(
        f'b.param("{p.param.name}", {p.type.name.upper()}, ...)' for p in sources.params
    )
    if len(sources.params) == 1:
        fix = f"state the bound on the parameter: {declarations}"
        source = "it"
    else:
        fix = f"state the bounds on the parameters: {declarations}"
        source = "them"
    return (
        f"gpu_checked_value: {text} is computed only from kernel parameters ({names}), "
        "which the host checks before each launch through KernelLauncher.from_artifact. "
        f"Fix: {fix}. The IR range walk "
        f"derives the facts of {text} from {source}."
    )


def _gpu_check_unchecked_text(op: Op, operand: Value) -> str:
    """Why arithmetic on an unchecked loaded value comes too late to check."""
    shown = value_text(operand)
    origin = (
        "is loaded from memory"
        if loaded_directly(operand)
        else "is computed from a value loaded from memory"
    )
    arithmetic = ARITHMETIC[op.name]
    short = op.name.split(".", 1)[1]
    return (
        f"gpu_checked_value: {shown} {origin} and unchecked, and {short} uses it before "
        f"this check ({arithmetic.hazard}). Fix: check {shown} with gpu_checked_value "
        f"first, then {arithmetic.verb} the Values gpu_checked_value returned."
    )


# ----------------------------- Builder -----------------------------------

# Values of the ``fence`` attr of tile.sync / tile.sync_lds_only /
# tile.s_barrier_bare (see :meth:`IRBuilder.sync`).
BARRIER_FENCES = ("compiler", "workgroup")


class IRBuilder:
    def __init__(self, kernel_name: str, *, capture_loc: Optional[bool] = None) -> None:
        # Default of the ``fence`` argument of sync / sync_lds_only /
        # s_barrier_bare (see :meth:`sync`): None, "compiler" or "workgroup". A
        # kernel family that relies on its barriers to order LDS accesses across
        # waves sets this once after construction; None keeps the unfenced
        # emission of every other kernel.
        self.fence_barriers: Optional[str] = None
        self._counter = 0
        self._region_stack: list[Region] = []
        self._params: list[Param] = []
        self._param_values: dict[str, Value] = {}
        self.kernel = KernelDef(
            name=kernel_name,
            params=self._params,
            body=Region("entry"),
        )
        self._capture_loc = (
            loc_capture_default() if capture_loc is None else bool(capture_loc)
        )
        if self._capture_loc:
            # Carried on the kernel (not on the lowerer) so it survives
            # serialization to the C++ engine and so a kernel built with
            # locations lowers with debug info no matter which backend runs it.
            self.kernel.attrs["debug_info"] = True
        self._region_stack.append(self.kernel.body)

    # ----- naming -----

    def _fresh(self, prefix: str = "v") -> str:
        """A new value name, ``%<prefix>_<n>`` (the "Value names" note above
        says why the ``_`` is always there)."""
        _refuse_value_name_hint(prefix)
        self._counter += 1
        return f"%{prefix}_{self._counter}"

    # ----- region management -----

    def _emit(self, op: Op) -> None:
        # Every op reaches a region through here, including the control-flow ops
        # that build their Op directly rather than going through _op, so this is
        # the one place a location has to be stamped.
        if self._capture_loc and op.loc is None:
            op.loc = current_source_loc()
        self._region_stack[-1].ops.append(op)

    def push_region(self, region: Region) -> None:
        self._region_stack.append(region)

    def pop_region(self) -> None:
        self._region_stack.pop()

    # ----- params -----

    def param(
        self,
        name: str,
        t: Type,
        *,
        ge: Any = None,
        gt: Any = None,
        le: Any = None,
        lt: Any = None,
        eq: Any = None,
        multiple_of: int | None = None,
        noalias: bool | None = None,
        readonly: bool | None = None,
        writeonly: bool | None = None,
        nocapture: bool | None = None,
        nonnull: bool | None = None,
        align: int | None = None,
        dereferenceable: int | None = None,
        addr_space: str | None = None,
    ) -> Value:
        """Declare a kernel parameter, with the facts the GPU trusts.

        Facts on an integer parameter (each optional). The GPU trusts them; a
        launcher built by ``KernelLauncher.from_artifact`` checks them on the
        host before each launch. No other launch path checks them: a
        ``KernelLauncher`` built from code-object bytes and
        ``launch_torch_kernel`` launch unchecked, and ``write_artifact``,
        hkp_pack and the recipe launch plans refuse such a kernel.

        * ``ge`` / ``gt`` -- value >= / > bound (at most one of the two).
        * ``le`` / ``lt`` -- value <= / < bound (at most one of the two).
        * ``eq`` -- value == bound, a baked length; excludes every other word.
        * ``multiple_of`` -- value % n == 0, an int n >= 1.

        A bound is an int, a parameter of this kernel declared earlier (its
        Value), or ``sum_of`` / ``product_of`` / ``quotient_of`` /
        ``difference_of`` (``rocke.core.intexpr``) over those. A relation sits
        on the parameter declared last among its terms, so the declaration
        order (the kernel's argument order) is never changed:
        ``ldc = b.param("ldc", I32, ge=N)``. ``quotient_of`` needs its
        divisor's stated lower bound to be at least 1 and its dividend's at
        least 0. A side with no word has the type's limit; there is no hidden
        default.

        LLVM argument attributes on a pointer parameter, emitted by the
        lowering and never checked, except ``align``, which the host also
        checks:

        * ``noalias``, ``readonly``, ``writeonly``, ``nonnull`` (bool);
          ``nocapture`` (bool, emitted unless False).
        * ``align`` (a power of two) -- ``align N``.
        * ``dereferenceable`` (bytes) -- ``dereferenceable(N)``.
        * ``addr_space`` (str) -- override the pointee address space:
          ``"global"`` (default) -> ``ptr addrspace(1)``; ``"constant"`` ->
          ``ptr addrspace(4)`` (kernel-arg constant memory; the AMDGPU backend
          uses scalar ``s_load_dwordxN`` instead of per-lane VMEM loads), used
          by descriptor tables: grouped-GEMM ``gemm_descs_const``, per-expert
          pointer arrays, etc.

        A misspelled word is a ``TypeError``; a fact the declaration cannot
        state (a word on the wrong type, two lower bounds, a bound computed in
        the kernel) is a ``ValueError``.
        """
        _refuse_declared_name("kernel parameter", name)
        if name in self._param_values:
            raise ValueError(f"duplicate kernel parameter {name!r}")
        _refuse_packed_only_value("param", t)
        attrs: dict[str, Any] = {}
        for word, bound in (("ge", ge), ("gt", gt), ("le", le), ("lt", lt), ("eq", eq)):
            if bound is not None:
                attrs[word] = self._stored_bound(name, word, bound)
        if multiple_of is not None:
            attrs["multiple_of"] = stored_int(name, "multiple_of", multiple_of)
        for key, value in (
            ("noalias", noalias),
            ("readonly", readonly),
            ("writeonly", writeonly),
            ("nocapture", nocapture),
            ("nonnull", nonnull),
        ):
            if value is not None:
                attrs[key] = value
        if align is not None:
            attrs["align"] = stored_int(name, "align", align)
        if dereferenceable is not None:
            attrs["dereferenceable"] = stored_int(
                name, "dereferenceable", dereferenceable
            )
        if addr_space is not None:
            attrs["addr_space"] = addr_space
        declared = Param(
            name=name, type=t, attrs=attrs, declared_before=tuple(self._params)
        )
        errors = param_fact_errors([*self._params, declared], len(self._params))
        if errors:
            raise ValueError(errors[0])
        v = Value(name=f"%{name}", type=t, param=declared)
        self._param_values[name] = v
        self._params.append(declared)
        return v

    def _stored_bound(self, name: str, word: str, bound: Any) -> Any:
        """``bound`` in its stored form: an int, or a relation's canonical JSON."""
        if isinstance(bound, (Value, IntExpr)):
            subject = (
                bound.text(lambda leaf: getattr(leaf, "name", repr(leaf)).lstrip("%"))
                if isinstance(bound, IntExpr)
                else f"{word}={bound.name.lstrip('%')}"
            )
            return relation_json(
                bound.tree(lambda leaf: self._leaf_name(name, subject, leaf))
                if isinstance(bound, IntExpr)
                else {"param": self._leaf_name(name, subject, bound)}
            )
        return stored_int(name, word, bound, relations=True)

    def _leaf_name(self, name: str, subject: str, leaf: Any) -> str:
        """The parameter name a bound's leaf stands for; refuses any leaf the
        host cannot evaluate."""
        if not isinstance(leaf, Value):
            raise TypeError(
                f"param {name}: {subject} has the term {leaf!r} -- a term is an int, "
                "a parameter of this kernel, or a nested sum_of / product_of / "
                "quotient_of / difference_of"
            )
        shown = leaf.name.lstrip("%")
        if leaf.param is None:
            raise ValueError(
                f"param {name}: {subject} uses {shown}, which is computed in the "
                "kernel -- the host can only evaluate kernel parameters and ints"
            )
        if not any(leaf.param is p for p in self._params):
            raise ValueError(
                f"param {name}: {subject} uses {shown}, which is a parameter of "
                "another kernel -- the host can only evaluate this kernel's "
                "parameters and ints"
            )
        return leaf.param.name

    def get_param(self, name: str) -> Value:
        return self._param_values[name]

    # ----- compile-time loops -----

    def static_for(
        self,
        start: int,
        stop: int,
        step: int = 1,
        body: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Emit a compile-time unrolled loop.

        This intentionally emits no `scf.for`; it is a marker for kernels
        whose trip count is a Python-time constant and should become straight
        line IR.
        """
        if step == 0:
            raise ValueError("static_for step must not be 0")
        if body is None:
            return
        for i in range(start, stop, step):
            body(i)

    def unroll(self, start: int, stop: Optional[int] = None, step: int = 1) -> range:
        """Return a Python `range` and document intentional static unrolling."""
        if stop is None:
            start, stop = 0, start
        if step == 0:
            raise ValueError("unroll step must not be 0")
        return range(start, stop, step)

    # ----- generic op builder -----

    def _binary_op(
        self,
        op_name: str,
        lhs: Value,
        rhs: Value,
        result_name_hint: str,
        attrs: dict[str, Any] | None = None,
    ) -> Value:
        """The result, of their type, of one ``op_name`` (one of
        :data:`_SAME_TYPE_BINARY_OPS`) of ``lhs`` and ``rhs``.

        Raises ``ValueError`` for an ``arith.add`` whose ``wrap`` in
        ``attrs`` its first operand's type cannot take
        (:func:`_int_add_wrap_error`), as a compare's pred is checked before
        its operands; then ``TypeError`` for a bitwise op or shift
        (:data:`_INTEGER_ELEMENT_OPS`) whose operands are not integers or
        ``i1`` (:func:`_integer_element_error`), and for operands of different
        types (:func:`_operand_types_error`), checked in that order. The C++
        engine's ``rocke_i_binop`` is its twin (``rocke_b_add_nuw`` applies the
        ``wrap`` rule itself).
        """
        if op_name == "arith.add" and attrs:
            wrap_error = _int_add_wrap_error(attrs, lhs.type.name)
            if wrap_error:
                raise ValueError(wrap_error)
        if op_name in _INTEGER_ELEMENT_OPS:
            _refuse_non_integer(op_name, lhs.type)
        _refuse_operand_types(op_name, (lhs, rhs))
        return self._op(
            op_name,
            [lhs, rhs],
            [lhs.type],
            attrs=attrs,
            result_name_hint=result_name_hint,
        ).result

    def _op(
        self,
        name: str,
        operands: Sequence[Value] = (),
        result_types: Sequence[Type] = (),
        attrs: Optional[dict[str, Any]] = None,
        regions: Optional[Sequence[Region]] = None,
        result_name_hint: str = "v",
        loc: Optional[str] = None,
    ) -> Op:
        for t in result_types:
            _refuse_packed_only_value(name, t)
        results = [Value(self._fresh(result_name_hint), t) for t in result_types]
        op = Op(
            name=name,
            operands=list(operands),
            results=results,
            attrs=dict(attrs or {}),
            regions=list(regions or []),
            loc=loc,
        )
        for r in results:
            r.op = op
        self._emit(op)
        return op

    # ----- arith -----

    def const_i32(self, value: int) -> Value:
        op = self._op(
            "arith.constant",
            result_types=[I32],
            attrs={"value": int(value), "ity": "i32"},
            result_name_hint="c",
        )
        return op.result

    def const_i64(self, value: int) -> Value:
        op = self._op(
            "arith.constant",
            result_types=[I64],
            attrs={"value": int(value), "ity": "i64"},
            result_name_hint="c",
        )
        return op.result

    def const_f32(self, value: float) -> Value:
        op = self._op(
            "arith.constant",
            result_types=[F32],
            attrs={"value": float(value), "ity": "f32"},
            result_name_hint="c",
        )
        return op.result

    def const_f64(self, value: float) -> Value:
        op = self._op(
            "arith.constant",
            result_types=[F64],
            attrs={"value": float(value), "ity": "f64"},
            result_name_hint="c",
        )
        return op.result

    def add(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.add", a, b, "add")

    def add_nuw(self, a: Value, b: Value) -> Value:
        """Integer ``a + b`` that the caller knows does not wrap as unsigned.

        Lowers to ``add nuw`` (plain :meth:`add` is ``add nsw``). Use it for a
        sum of non-negative values that may pass the signed maximum but never
        the unsigned one, where ``nsw`` would make LLVM treat the result as
        poison. Operands are two i32 or two i64 values: the ``nuw`` rule
        refuses any other width (``ValueError``), then the operand rule two
        types (``TypeError``), as for :meth:`cmp_ult`.
        """
        return self._binary_op("arith.add", a, b, "add", attrs={"wrap": "nuw"})

    def sub(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.sub", a, b, "sub")

    def mul(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.mul", a, b, "mul")

    def div(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.div", a, b, "div")

    def mod(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.mod", a, b, "mod")

    def fadd(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fadd", a, b, "fadd")

    def fsub(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fsub", a, b, "fsub")

    def fmul(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fmul", a, b, "fmul")

    def fdiv(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fdiv", a, b, "fdiv")

    def fneg(self, a: Value) -> Value:
        return self._op("arith.fneg", [a], [a.type], result_name_hint="fneg").result

    def fabs(self, a: Value) -> Value:
        """Floating-point absolute value (single-instruction on AMDGPU).

        Lowers to ``llvm.fabs.f32`` (or the matching f64 / f16 / bf16
        variant; HIP uses ``fabs`` for f64). On the AMDGPU backend this becomes a free input
        modifier on the consumer or a single-cycle ``v_max_f32 a, -a``
        — strictly cheaper than the historical ``fmax(a, fneg(a))``
        idiom which materialises ``-a`` as an SSA value and prevents
        the ``abs`` modifier from firing under multi-use of ``a``.

        Used by smoothquant / moe_smoothquant / add_rmsnorm /
        layernorm / rmsnorm amax sites (~30 sites today).
        """
        return self._op("arith.fabs", [a], [a.type], result_name_hint="fabs").result

    def fma(self, a: Value, b: Value, c: Value) -> Value:
        """Floating-point fused multiply-add: ``a * b + c``.

        Lowers to ``llvm.fmuladd.f32`` so the AMDGPU MachineCombiner
        always picks ``v_fma_f32`` (vs. the bare ``fmul`` + ``fadd``
        pair, which only fuses when the scheduler can prove
        ``contract`` semantics for both ops).
        """
        if not (a.type == b.type == c.type):
            raise ValueError(
                f"fma expects matching types; got {a.type.name}, "
                f"{b.type.name}, {c.type.name}"
            )
        return self._op("arith.fma", [a, b, c], [a.type], result_name_hint="fma").result

    def fdot2(self, a: Value, b: Value, c: Value) -> Value:
        """Two-wide dot product with f32 accumulate: ``a.x*b.x + a.y*b.y + c``.

        ``a`` and ``b`` are ``vec<f16x2>`` or ``vec<bf16x2>`` (same type),
        ``c`` and the result are f32. Lowers to ``llvm.amdgcn.fdot2`` (f16)
        or ``llvm.amdgcn.fdot2.f32.bf16`` (bf16) with clamp off, which the
        gfx9 backend selects as ``v_dot2c_f32_f16`` / ``v_dot2c_f32_bf16``.
        The bf16 form is not selectable on gfx90a / gfx942 (see the
        intrinsic arch-domain artifact); among CDNA targets it needs gfx950.
        """
        ok_vec = (
            isinstance(a.type, VectorType)
            and a.type == b.type
            and a.type.count == 2
            and a.type.elem in (F16, BF16)
        )
        if not ok_vec or c.type != F32:
            raise ValueError(
                f"fdot2 expects (vec<f16|bf16 x2>, same, f32); got {a.type.name}, "
                f"{b.type.name}, {c.type.name}"
            )
        return self._op(
            "arith.fdot2", [a, b, c], [F32], result_name_hint="fdot2"
        ).result

    def fmax3(self, a: Value, b: Value, c: Value) -> Value:
        """Three-way floating-point max — ``max(a, max(b, c))``.

        Lowers to ``llvm.amdgcn.fmed3.f32`` rearranged form when the
        AMDGPU backend can prove ordered semantics, otherwise to a
        single ``v_max3_f32`` op (gfx9+). One cycle vs the two-cycle
        ``fmax(fmax(a, b), c)`` chain. Used by smoothquant /
        add_rmsnorm amax + softmax pre-reduce.
        """
        if not (a.type == b.type == c.type):
            raise ValueError(
                f"fmax3 expects matching types; got {a.type.name}, "
                f"{b.type.name}, {c.type.name}"
            )
        return self._op(
            "arith.fmax3", [a, b, c], [a.type], result_name_hint="fmax3"
        ).result

    def fmin3(self, a: Value, b: Value, c: Value) -> Value:
        """Three-way floating-point min — ``min(a, min(b, c))``.

        Sibling of :meth:`fmax3`. Lowers to ``v_min3_f32`` (single
        cycle) on AMDGPU. Used by topk / smin epilogue chains.
        """
        if not (a.type == b.type == c.type):
            raise ValueError(
                f"fmin3 expects matching types; got {a.type.name}, "
                f"{b.type.name}, {c.type.name}"
            )
        return self._op(
            "arith.fmin3", [a, b, c], [a.type], result_name_hint="fmin3"
        ).result

    def cmp_lt(self, a: Value, b: Value) -> Value:
        return self._int_cmp("lt", a, b)

    def cmp_le(self, a: Value, b: Value) -> Value:
        return self._int_cmp("le", a, b)

    def cmp_gt(self, a: Value, b: Value) -> Value:
        return self._int_cmp("gt", a, b)

    def cmp_ge(self, a: Value, b: Value) -> Value:
        return self._int_cmp("ge", a, b)

    def cmp_eq(self, a: Value, b: Value) -> Value:
        return self._int_cmp("eq", a, b)

    def cmp_ne(self, a: Value, b: Value) -> Value:
        return self._int_cmp("ne", a, b)

    def cmp_ult(self, a: Value, b: Value) -> Value:
        """Unsigned ``a < b`` (``icmp ult``): both operands read as unsigned.

        A negative value reads as a large unsigned one, so ``cmp_ult(x, n)``
        with ``n >= 0`` is ``0 <= x < n`` in one compare. Operands are two
        i32 or two i64 values: the ``ult`` rule refuses any other width
        (``ValueError``) and the operand rule two types (``TypeError``).
        """
        return self._int_cmp("ult", a, b)

    def _int_cmp(self, pred: str, a: Value, b: Value) -> Value:
        """An ``arith.cmp`` of ``a`` and ``b`` by ``pred``; refuses what
        ``_int_cmp_error`` refuses (operands of different types, or a float
        operand, say: TypeError)."""
        attrs = {"pred": pred}
        refusal = _int_cmp_error(attrs, a.type, b.type)
        if refusal:
            raise refusal
        return self._op(
            "arith.cmp", [a, b], [I1], attrs=attrs, result_name_hint=pred
        ).result

    def _assume_range(
        self,
        v: Value,
        *,
        ge: int | Value | None = None,
        ge_plus: int = 0,
        lt: int | Value | None = None,
        lt_plus: int = 0,
        multiple_of: int = 1,
        residue: int = 0,
        by: str | None = None,
    ) -> Value:
        """Return ``v`` unchanged, marked with facts its caller has checked.

        The marker records ``ge <= v`` and ``v < lt``, each end an int or a
        Value plus a constant (``ge + ge_plus``, ``lt + lt_plus``) for an end
        only known at run time, and ``v == residue (mod multiple_of)``. ``by``
        names the writer (``ASSUME_RANGE_WRITERS``) when the facts come from
        one of the checks that name themselves. It emits no instruction: both
        lowerings print ``v`` wherever the result is used. Its readers are
        ``stated_facts_of`` and the tiling layer's IR range walk, which trust
        every marker.

        Private on purpose: a fact stated here is never checked, so only
        callers that checked or proved it first may state it. Those callers
        write ``b._assume_range(...)  # noqa: SLF001``.
        """
        if v.type not in (I32, I64):
            raise ValueError(f"_assume_range: v must be i32 or i64, got {v.type.name}")
        attrs: dict[str, Any] = {"multiple_of": multiple_of, "residue": residue}
        operands = [v]
        for word, end, plus in (("ge", ge, ge_plus), ("lt", lt, lt_plus)):
            if isinstance(end, Value):
                operands.append(end)
                attrs[f"{word}_plus"] = plus
            else:
                if end is not None:
                    attrs[word] = end
                if plus != 0:
                    attrs[f"{word}_plus"] = plus
        if by is not None:
            attrs["by"] = by
        errors = _assume_range_errors(attrs, operands)
        if errors:
            raise ValueError(errors[0])
        return self._op(
            ASSUME_RANGE_OP,
            operands,
            [v.type],
            attrs=attrs,
            result_name_hint="range",
        ).result

    def gpu_checked_value(
        self,
        value: Value,
        *,
        ge: Any = None,
        gt: Any = None,
        le: Any = None,
        lt: Any = None,
        multiple_of: int | None = None,
    ) -> Value:
        """Always emitted: no build mode drops it; a false fact fails the launch.

        A lane whose value breaks a fact stops at the check, before anything
        uses the value: it stores 1 to the kernel's GPU-check word
        (:func:`gpu_check_word_symbol`) and returns from the kernel. A wave
        whose lanes have all returned has ended and does not hold the others
        at a barrier, so the launch completes, and ``rocke.runtime`` fails it:
        its next wait on the stream reads the word and raises
        ``GpuCheckFailed`` (``rocke.runtime.hip_module.GpuCheckLedger`` says
        when the word is read and cleared). The process keeps the GPU.

        **A false fact fails the launch, and every output of that launch is
        undefined**: the lanes that go on can read what a returned lane never
        wrote (LDS, a cross-lane read) and compute wrong values or addresses
        from it, and a store made before the check is not undone.

        **Check before any cross-workgroup protocol, in every wave that uses
        the value.** A returned wave or workgroup never signals again, so a
        kernel in which one waits on another's flag, semaphore or counter
        (stream-K fix-up, a persistent queue) hangs if the one it waits on
        returned; and a wave that only receives the value from one that
        checked it does not stop.

        Not checked: a wait outside the runtime (a torch synchronize, an
        event) reads nothing until ``Runtime.check_gpu_checks``; a launch
        outside ``rocke.runtime`` is never read, and its failure is silent.
        The runtime refuses to queue the kernel on a stream that is being
        captured into a graph (``GpuCheckCaptureRefused``): nothing reads the
        word after a replay.

        The check does not trap (:meth:`trap`): a taken trap does not let the
        process carry on (``tile.trap`` in
        ``dsl_docs/reference/op_vocabulary.md``), while a returned lane lets
        the launch complete.

        So the check is a last line of defence for a value the host cannot
        see, not a way to reject input; make bad input impossible upstream.

        Returns ``value`` carrying the stated facts, for a value only the GPU
        can see: one computed from a memory load or a block id, such as a
        sequence start read from ``cu_seqlens``. The facts live only on the
        returned Value (``rocke.core.facts.stated_facts_of`` reads them), so
        pass that Value on, not ``value``::

            start = b.gpu_checked_value(b.readfirstlane(b.global_load(cu, s, I32)), ge=0, le=T)

        * ``ge`` / ``gt`` -- value >= / > bound (at most one of the two).
        * ``le`` / ``lt`` -- value <= / < bound (at most one of the two).
        * ``multiple_of`` -- value % n == 0, an int n >= 1.

        At least one word is required, and exactly the stated sides are
        checked. A bound is an int, or one Value of the value's type whose
        facts are stated (a kernel parameter or a Value this method returned):
        ``le=T`` gives the one home of a maximum and states the true fact.
        ``sum_of`` / ``product_of`` / ``quotient_of`` / ``difference_of`` are
        host expressions and are refused; compute a GPU bound with ``b.add`` /
        ``b.mul``, where the instruction can be seen.

        Emitted as a compare per stated side (one unsigned compare for
        ``0 <= v < n``, see :func:`one_unsigned_compare_checks`), ``scf.if`` on
        the failure holding ``tile.gpu_check_failed``, and a range marker
        naming ``by="gpu_checked_value"``. A per-lane value is checked per
        lane; a wave-uniform value (``readfirstlane``) stops its whole wave.

        Refused, with the fix in the message:

        * a value the host already checks: a kernel parameter or a value
          computed only from parameters and constants (state the facts on the
          declaration), or from thread ids (state ``workgroup_size``);
        * a value an unchecked load reaches through an ``add``, ``sub``,
          ``mul``, ``div`` or ``mod``: that arithmetic can wrap, become poison
          or divide by zero before this check sees it. Check the loaded value
          first, then compute with the Values this method returns. A load that
          reaches the value only through conditions (a compare, a select's
          condition) does not count.
        """
        stated = {
            word: bound
            for word, bound in (("ge", ge), ("gt", gt), ("le", le), ("lt", lt))
            if bound is not None
        }
        lower, upper = _gpu_check_form(value, stated, multiple_of)
        sources = sources_of(value)
        if not sources.gpu_only:
            raise ValueError(
                _gpu_check_host_visible_text(value, sources, stated, multiple_of, upper)
            )
        unchecked = first_unchecked_arithmetic(value)
        if unchecked is not None:
            raise ValueError(_gpu_check_unchecked_text(*unchecked))
        const = self.const_i64 if value.type == I64 else self.const_i32
        type_max = int_type_limits(value.type.name)[1]
        # _gpu_check_form refused two of a kind, so each side states at most one.
        lower_word = next((w for w in LOWER_WORDS if w in stated), None)
        upper_word = next((w for w in UPPER_WORDS if w in stated), None)
        fails: list[Value] = []
        if (
            lower == 0
            and upper is not None
            and one_unsigned_compare_checks(upper + 1, upper + 1, value.type)
        ):
            fails.append(self.cmp_ult(const(upper), value))
        else:
            if lower_word is not None:
                bound = stated[lower_word]
                end = bound if isinstance(bound, Value) else const(bound)
                compare = self.cmp_lt if lower_word == "ge" else self.cmp_le
                fails.append(compare(value, end))
            if upper_word is not None:
                bound = stated[upper_word]
                end = bound if isinstance(bound, Value) else const(bound)
                compare = self.cmp_gt if upper_word == "le" else self.cmp_ge
                fails.append(compare(value, end))
        if multiple_of is not None and multiple_of > 1:
            remainder = self.mod(value, const(multiple_of))
            fails.append(self.cmp_ne(remainder, const(0)))
        if fails:
            fail = fails[0]
            for other in fails[1:]:
                fail = self.lor(fail, other)
            with self.scf_if(fail):
                self._op(GPU_CHECK_FAILED_OP)
        lower_bound = stated.get(lower_word) if lower_word is not None else None
        upper_bound = stated.get(upper_word) if upper_word is not None else None
        return self._assume_range(
            value,
            ge=lower_bound if isinstance(lower_bound, Value) else lower,
            ge_plus=1 if lower_word == "gt" and isinstance(lower_bound, Value) else 0,
            # An upper end at the type's maximum states nothing.
            lt=(
                upper_bound
                if isinstance(upper_bound, Value)
                else (None if upper is None or upper == type_max else upper + 1)
            ),
            lt_plus=1 if upper_word == "le" and isinstance(upper_bound, Value) else 0,
            multiple_of=1 if multiple_of is None else multiple_of,
            by=GPU_CHECKED_VALUE_WRITER,
        )

    def fcmp(self, pred: str, a: Value, b: Value) -> Value:
        """An ``arith.fcmp`` of ``a`` and ``b`` by ``pred``; refuses what
        ``_fcmp_error`` refuses (an unknown pred: ValueError; operands of
        different types, or an integer operand: TypeError)."""
        attrs = {"pred": pred}
        refusal = _fcmp_error(attrs, a.type, b.type)
        if refusal:
            raise refusal
        return self._op(
            "arith.fcmp", [a, b], [I1], attrs=attrs, result_name_hint="fcmp"
        ).result

    def fmax(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fmax", a, b, "fmax")

    def fmin(self, a: Value, b: Value) -> Value:
        return self._binary_op("arith.fmin", a, b, "fmin")

    def exp2(self, a: Value) -> Value:
        return self._op("math.exp2", [a], [a.type], result_name_hint="exp2").result

    def ldexp(self, value: Value, exponent: Value) -> Value:
        """``value * 2^exponent``, rounded once (``llvm.ldexp.f32.i32``,
        one ``v_ldexp_f32``).

        ``value`` is f32 and ``exponent`` i32; the result is f32. The power of
        two is never formed as a float, so any i32 exponent works:
        ``value * exp2(e)`` overflows to Inf for ``e > 127`` and flushes to zero
        for ``e < -149`` even when the product is an ordinary f32. A product
        beyond the f32 range gives the infinity of its sign, one below it a
        subnormal or a zero of its sign; NaN, Inf and zeros pass through.
        """
        error = _ldexp_types_error(value.type, exponent.type, F32)
        if error:
            raise ValueError(error)
        return self._op(
            "math.ldexp", [value, exponent], [F32], result_name_hint="ldexp"
        ).result

    def exp2_fast(self, a: Value) -> Value:
        """Native single-instruction base-2 exp: ``llvm.amdgcn.exp2.f32`` -> one
        ``v_exp_f32``. Unlike ``exp2`` (``llvm.exp2.f32``), it emits NO
        overflow/underflow guard (the ~5-VALU range-reduction clamp), so the
        caller must guarantee the argument stays in the hardware's valid range.

        Safe for softmax where the argument is always <= 0 (``s - m_new`` and
        ``m_i - m_new``): no overflow, and ``v_exp_f32`` already flushes large
        negatives to 0. Matches FlyDSL's ``rocdl.exp2`` emission. f32 only.
        """
        return self._op(
            "math.exp2_fast", [a], [a.type], result_name_hint="exp2f"
        ).result

    def log2(self, a: Value) -> Value:
        return self._op("math.log2", [a], [a.type], result_name_hint="log2").result

    def rcp(self, a: Value) -> Value:
        return self._op("math.rcp", [a], [a.type], result_name_hint="rcp").result

    def rcp_fast(self, a: Value) -> Value:
        """Fast (~1 ulp) hardware reciprocal: ``v_rcp_f32`` directly.

        Unlike :meth:`rcp` (which lowers to an IEEE-correct ``fdiv 1.0, x`` and
        gets expanded to the full ``v_div_scale``/``v_div_fmas``/``v_div_fixup``
        sequence in the LLVM backend), this maps straight to
        ``llvm.amdgcn.rcp.f32`` -- the same single-instruction reciprocal aiter
        uses in its SiLU sigmoid. f32 only.
        """
        return self._op("math.rcp_fast", [a], [a.type], result_name_hint="rcpf").result

    def sqrt(self, a: Value) -> Value:
        return self._op("math.sqrt", [a], [a.type], result_name_hint="sqrt").result

    def rsqrt(self, a: Value) -> Value:
        """1.0 / sqrt(a). Lowered to a single hardware reciprocal-sqrt on AMDGPU."""
        return self._op("math.rsqrt", [a], [a.type], result_name_hint="rsq").result

    def tanh(self, a: Value) -> Value:
        """Return the f32 hyperbolic tangent of ``a``.

        Narrow activation users must promote to f32 explicitly and cast the
        result back. Keeping the core operation f32-only prevents an invalid
        narrow intrinsic from reaching the AMDGPU lowerer.
        """
        if a.type != F32:
            raise ValueError(f"math.tanh requires f32 operand, got {a.type.name}")
        return self._op("math.tanh", [a], [a.type], result_name_hint="tanh").result

    def land(self, a: Value, b: Value) -> Value:
        """Bit-and (used for i1 conjunction and i32 masks). Raises
        ``TypeError`` unless ``a`` and ``b`` are integers or ``i1`` of one
        type."""
        return self._binary_op("arith.and", a, b, "and")

    def lor(self, a: Value, b: Value) -> Value:
        """Bit-or. Raises ``TypeError`` unless ``a`` and ``b`` are integers or
        ``i1`` of one type."""
        return self._binary_op("arith.or", a, b, "or")

    def lnot(self, a: Value) -> Value:
        """Bitwise-NOT. For an i1 input this is the logical negation. Raises
        ``TypeError`` unless ``a`` is an integer or ``i1``: it lowers to an
        ``xor`` with all ones."""
        _refuse_non_integer("arith.not", a.type)
        return self._op("arith.not", [a], [a.type], result_name_hint="not").result

    def smax(self, a: Value, b: Value) -> Value:
        """Signed maximum; an unsigned operand is refused (use :meth:`umax`)."""
        _refuse_unsigned("smax", a.type, "umax")
        _refuse_unsigned("smax", b.type, "umax")
        return self._binary_op("arith.smax", a, b, "smax")

    def smin(self, a: Value, b: Value) -> Value:
        """Signed minimum; an unsigned operand is refused (use :meth:`umin`)."""
        _refuse_unsigned("smin", a.type, "umin")
        _refuse_unsigned("smin", b.type, "umin")
        return self._binary_op("arith.smin", a, b, "smin")

    def _unsigned_min_max(self, op_name: str, a: Value, b: Value) -> Value:
        """One ``op_name`` (``arith.umax`` or ``arith.umin``) of two operands
        of one unsigned integer scalar type. Raises ``TypeError`` for operands
        of two types (:func:`_operand_types_error`), then for a type that is
        not an unsigned integer scalar. The C++ engine's ``unsigned_min_max``
        is its twin."""
        _refuse_operand_types(op_name, (a, b))
        if isinstance(a.type, VectorType) or not _is_unsigned(a.type):
            raise TypeError(
                _type_name_message(
                    op_name, "operand type", a.type.name, "an unsigned integer scalar"
                )
            )
        return self._op(
            op_name, [a, b], [a.type], result_name_hint=op_name.removeprefix("arith.")
        ).result

    def umax(self, a: Value, b: Value) -> Value:
        """Unsigned maximum of two u8 values. Lowers to ``llvm.umax``."""
        return self._unsigned_min_max("arith.umax", a, b)

    def umin(self, a: Value, b: Value) -> Value:
        """Unsigned minimum of two u8 values. Lowers to ``llvm.umin``."""
        return self._unsigned_min_max("arith.umin", a, b)

    def zext(self, v: Value, target: Type) -> Value:
        return self._op("arith.zext", [v], [target], result_name_hint="zx").result

    def sext(self, v: Value, target: Type) -> Value:
        """Sign-extend; an unsigned source is refused (use :meth:`zext`)."""
        _refuse_unsigned("sext", v.type, "zext")
        return self._op("arith.sext", [v], [target], result_name_hint="sx").result

    def trunc(self, v: Value, target: Type) -> Value:
        return self._op("arith.trunc", [v], [target], result_name_hint="tr").result

    def select(self, cond: Value, lhs: Value, rhs: Value) -> Value:
        return self._op(
            "arith.select", [cond, lhs, rhs], [lhs.type], result_name_hint="sel"
        ).result

    def masked_select(self, cond: Value, lhs: Value, rhs: Value) -> Value:
        return self.select(cond, lhs, rhs)

    def trunc_f32_to_f16(self, v: Value) -> Value:
        return self._op(
            "arith.trunc_f32_to_f16", [v], [F16], result_name_hint="t"
        ).result

    def trunc_f32_to_bf16(self, v: Value) -> Value:
        return self._op(
            "arith.trunc_f32_to_bf16", [v], [BF16], result_name_hint="t"
        ).result

    def rint_f32(self, v: Value) -> Value:
        """Round an f32 to the nearest integer (still f32), round-to-nearest-even.

        Lowers to ``llvm.rint.f32`` (``rintf`` in HIP), which honours the
        current rounding mode (RNE). Unlike :meth:`cvt_f32_to_i8_sat` this does
        not narrow to i8, so it works for the full f32 integer range -- the
        primitive an integer GEMM emulated via f16 WMMA needs to snap its
        sub-ULP-noisy accumulator back to the exact integer before requant.
        """
        if v.type.name != "f32":
            raise ValueError(f"rint_f32 expects f32 input, got {v.type.name}")
        return self._op("arith.rint_f32", [v], [F32], result_name_hint="rint").result

    def cast_to_f32(self, v: Value) -> Value:
        if v.type.name == "f32":
            return v
        if v.type.name not in ("f16", "bf16"):
            raise ValueError(f"cast_to_f32 unsupported from {v.type.name}")
        return self._op("arith.cast_to_f32", [v], [F32], result_name_hint="f32").result

    def cvt_f32_to_tf32(self, v: Value) -> Value:
        """Round f32 to TF32 precision (RNE), carried as i32 bits.

        Finite encodings have 13 zero low bits. Infinities and signed zero are
        preserved; NaNs are quieted and retain their upper payload bits.
        Use bitcast(v, TF32) to request native XF32 truncation without rounding.
        """
        if v.type != F32:
            raise ValueError("cvt_f32_to_tf32 expects f32 input")
        bits = self.bitcast(v, I32)
        magnitude_mask = self.const_i32(2147483647)
        mag = self.land(bits, magnitude_mask)
        sign_mask = self.const_i32(-2147483648)
        sign = self.land(bits, sign_mask)
        exponent_mask = self.const_i32(2139095040)
        exp = self.land(mag, exponent_mask)
        exponent_all_ones = self.const_i32(2139095040)
        special = self.cmp_eq(exp, exponent_all_ones)
        zero = self.const_i32(0)
        safe = self.select(special, zero, mag)
        discarded_bits = self.const_i32(13)
        shift = self.lshr(safe, discarded_bits)
        low_bit = self.const_i32(1)
        odd = self.land(shift, low_bit)
        rounding_bias = self.const_i32(4095)
        bias = self.add(odd, rounding_bias)
        rounded = self.add(safe, bias)
        precision_mask = self.const_i32(-8192)
        rounded = self.land(rounded, precision_mask)
        rounded = self.lor(rounded, sign)
        fraction_mask = self.const_i32(8388607)
        frac = self.land(mag, fraction_mask)
        zero_fraction = self.const_i32(0)
        is_nan = self.cmp_ne(frac, zero_fraction)
        quiet_bit = self.const_i32(4194304)
        quiet = self.lor(bits, quiet_bit)
        nan_precision_mask = self.const_i32(-8192)
        quiet = self.land(quiet, nan_precision_mask)
        nonfinite = self.select(is_nan, quiet, bits)
        result = self.select(special, nonfinite, rounded)
        result = self.bitcast(result, TF32)
        return result

    def cast_f32_to(self, v: Value, target: Type) -> Value:
        if v.type.name != "f32":
            raise ValueError("cast_f32_to expects f32 input")
        if target.name == "f32":
            return v
        if target.name not in ("f16", "bf16"):
            raise ValueError(f"cast_f32_to unsupported to {target.name}")
        return self._op(
            "arith.cast_f32_to",
            [v],
            [target],
            attrs={"target": target.name},
            result_name_hint="cast",
        ).result

    def sitofp_f32(self, v: Value) -> Value:
        """Signed-integer to f32 conversion (LLVM sitofp). Inputs must be `i32`.

        This is used by ALiBi-style biases that need `pos_in_f32 = (i32) pos`.
        """
        if v.type.name != "i32":
            raise ValueError(f"sitofp_f32 expects i32 input, got {v.type.name}")
        return self._op("arith.sitofp_f32", [v], [F32], result_name_hint="sitof").result

    def uitofp_f32(self, v: Value) -> Value:
        """Unsigned-integer to f32 conversion (LLVM uitofp) of a u8 value. Exact."""
        if isinstance(v.type, VectorType) or not _is_unsigned(v.type):
            raise ValueError(
                f"uitofp_f32 expects an unsigned integer input, got {v.type.name}"
            )
        return self._op("arith.uitofp_f32", [v], [F32], result_name_hint="uitof").result

    # f32 <-> f64 has its own opcode per direction rather than riding on
    # cast_to_f32 / cast_f32_to: those two are the f16/bf16 <-> f32 hub and
    # keep rejecting f64, so no caller widens or narrows a double by accident.
    def cvt_f32_to_f64(self, v: Value) -> Value:
        """Convert an f32 to f64. Exact; lowers to one ``fpext float to double``."""
        if v.type != F32:
            raise ValueError(f"cvt_f32_to_f64 expects f32 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f32_to_f64", [v], [F64], result_name_hint="f64"
        ).result

    def cvt_f64_to_f32(self, v: Value) -> Value:
        """Convert an f64 to f32, rounding to nearest even.

        Lowers to one ``fptrunc double to float``.
        """
        if v.type != F64:
            raise ValueError(f"cvt_f64_to_f32 expects f64 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f64_to_f32", [v], [F32], result_name_hint="f32"
        ).result

    def cvt_fp8_to_f32(self, v: Value) -> Value:
        """Convert one fp8e4m3 element to f32.

        Lowers to AMDGPU's `llvm.amdgcn.cvt.f32.fp8`. This is the foundation
        primitive for the FP8 K/V dequant path; FP8 in unified attention
        loads bytes from the cache, applies this conversion, multiplies by
        the per-tensor scale, and casts back to the Q dtype before the
        MFMA.
        """
        if v.type.name != "fp8e4m3":
            raise ValueError(f"cvt_fp8_to_f32 expects fp8e4m3 input, got {v.type.name}")
        return self._op(
            "arith.cvt_fp8_to_f32", [v], [F32], result_name_hint="dq8"
        ).result

    def cvt_bf8_to_f32(self, v: Value) -> Value:
        """Convert one bf8e5m2 element to f32. Lowers to
        ``llvm.amdgcn.cvt.f32.bf8`` (the e5m2 sibling of cvt_fp8_to_f32).
        """
        if v.type.name != "bf8e5m2":
            raise ValueError(f"cvt_bf8_to_f32 expects bf8e5m2 input, got {v.type.name}")
        return self._op(
            "arith.cvt_bf8_to_f32", [v], [F32], result_name_hint="dqb8"
        ).result

    def cvt_pk_f32_fp8x4(self, v: Value) -> Value:
        """Convert <4 x fp8e4m3> to <4 x f32> using AMDGPU's packed
        ``v_cvt_pk_f32_fp8`` (2 lowering intrinsic calls; 2x speedup vs
        4 scalar ``cvt_fp8_to_f32``).

        The hardware ``v_cvt_pk_f32_fp8`` reads an i32 containing 4 fp8
        bytes plus an i1 word-select (0 → bytes 0,1 → <2 x f32>;
        1 → bytes 2,3 → <2 x f32>). We bitcast the input <4 x fp8>
        to i32 and call the intrinsic twice to cover all 4 bytes;
        the result is a single <4 x f32>.

        Use this for FP8 K/V dequant loops where the loader gathers
        groups of 4-or-more contiguous fp8 elements per lane and then
        dequants them to f32 for the post-load scale multiply.
        Reference: AITER's ``to_float_fp8x4`` in
        ``csrc/include/attention_common.cuh`` uses the same primitive
        for its paged-attention FP8 K/V dequant chain.
        """
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "fp8e4m3"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_pk_f32_fp8x4 expects vec<fp8e4m3x4> input, got {v.type.name}"
            )
        return self._op(
            "arith.cvt_pk_f32_fp8x4",
            [v],
            [VectorType(F32, 4)],
            result_name_hint="dq8x4",
        ).result

    def cvt_pk_f32_bf8x4(self, v: Value) -> Value:
        """e5m2 sibling of :meth:`cvt_pk_f32_fp8x4`. Same packing
        scheme but using ``llvm.amdgcn.cvt.pk.f32.bf8``.
        """
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "bf8e5m2"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_pk_f32_bf8x4 expects vec<bf8e5m2x4> input, got {v.type.name}"
            )
        return self._op(
            "arith.cvt_pk_f32_bf8x4",
            [v],
            [VectorType(F32, 4)],
            result_name_hint="dqb8x4",
        ).result

    def cvt_scalef32_pk_f32_fp8x4(self, v: Value, scale_f32: Value) -> Value:
        """Convert ``<4 x fp8e4m3> -> <4 x f32>`` with **E8M0-scaled** fused
        cvt via AMDGPU's gfx950 ``v_cvt_scalef32_pk_f32_fp8``.

        Only gfx950 has the instruction, so lowering for any other target
        raises ``ValueError`` (the builder has no target to check against).

        IMPORTANT — E8M0 semantics, NOT plain f32 multiply:

            The hardware uses the f32 scale operand's *exponent bits
            only* (an E8M0 microscaling factor). The sign and mantissa
            of the f32 are SILENTLY DISCARDED. Effective scale is
            ``2^(unbiased_exp)`` rounded toward the f32's exponent
            bits. A scale of ``0.011`` (exp bits 120 ⇒ 2^-7 = 0.0078)
            produces outputs ~0.71x of expected; only power-of-two
            scales work bit-correctly.

            This is the MX (microscaling) instruction family: it's
            designed for tensors with block-scale metadata, not for
            arbitrary per-tensor f32 scales. The naming is misleading
            ("scalef32" suggests f32 mul) but matches the LLVM
            intrinsic naming.

            For arbitrary f32 scales (paged-attention
            ``k_scale``/``v_scale``), use :meth:`cvt_pk_f32_fp8x4`
            followed by an explicit ``fmul`` against the scale. The
            cost is ~4 extra packed muls per quad; correctness is
            non-negotiable.

        The intrinsic remains useful for MX-style workloads where the
        scale is naturally power-of-two. The signature accepts an f32
        scale parameter because that's what the LLVM intrinsic
        signature is; the *value* must encode an E8M0 exponent.

        ``scale_f32`` is a single ``f32`` value broadcast to all packs.
        Per AMDGPU spec, the hardware treats this as an "implicit scalar"
        per-call so the scale must be lane-uniform; pass a value loaded
        from a scalar tensor (k_scale / v_scale) which is naturally
        SGPR-resident.
        """
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "fp8e4m3"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_scalef32_pk_f32_fp8x4 expects vec<fp8e4m3x4>, got {v.type.name}"
            )
        if scale_f32.type.name != "f32":
            raise ValueError(
                f"cvt_scalef32_pk_f32_fp8x4 scale must be f32, got {scale_f32.type.name}"
            )
        return self._op(
            "arith.cvt_scalef32_pk_f32_fp8",
            [v, scale_f32],
            [VectorType(F32, 4)],
            result_name_hint="sdq8x4",
        ).result

    def cvt_scalef32_pk_f32_bf8x4(self, v: Value, scale_f32: Value) -> Value:
        """e5m2 sibling of :meth:`cvt_scalef32_pk_f32_fp8x4`."""
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "bf8e5m2"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_scalef32_pk_f32_bf8x4 expects vec<bf8e5m2x4>, got {v.type.name}"
            )
        if scale_f32.type.name != "f32":
            raise ValueError("cvt_scalef32_pk_f32_bf8x4 scale must be f32")
        return self._op(
            "arith.cvt_scalef32_pk_f32_bf8",
            [v, scale_f32],
            [VectorType(F32, 4)],
            result_name_hint="sdqb8x4",
        ).result

    def cvt_f32_to_fp8(self, v: Value) -> Value:
        """Convert one f32 element to fp8e4m3.

        Rounds to nearest even and does NOT saturate: the hardware
        conversion turns a value that rounds past the largest finite fp8
        value, and +-inf and NaN, into NaN. The encoding is the target's:
        FNUZ on gfx942 (largest value 240), OCP on gfx950 (largest 448).
        Clamp first (``clamp_f32``) for a saturating conversion.

        Lowers to AMDGPU's ``llvm.amdgcn.cvt.pk.fp8.f32`` packing
        intrinsic (two f32 per call), with the second slot held at
        +0.0f and the low byte extracted as the single-element
        result.
        """
        if v.type.name != "f32":
            raise ValueError(f"cvt_f32_to_fp8 expects f32 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f32_to_fp8", [v], [FP8E4M3], result_name_hint="q8"
        ).result

    def cvt_pk_fp8_f32x4(self, v: Value) -> Value:
        """Convert <4 x f32> to <4 x fp8e4m3> with AMDGPU's packed
        ``v_cvt_pk_fp8_f32`` instruction; out-of-range values as in
        :meth:`cvt_f32_to_fp8` (no saturation).

        The scalar :meth:`cvt_f32_to_fp8` wrapper intentionally exposes a
        simple one-element API but wastes the second conversion lane of
        the packed hardware instruction. Attention's native-fp8 path needs
        to quantise Q/P register vectors in groups of four; using this
        primitive turns four scalar cvts into two packed cvts, matching the
        FlyDSL ``pa_decode_fp8`` pattern for P->fp8 quantisation.
        """
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "f32"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_pk_fp8_f32x4 expects vec<f32x4> input, got {v.type.name}"
            )
        return self._op(
            "arith.cvt_pk_fp8_f32x4",
            [v],
            [VectorType(FP8E4M3, 4)],
            result_name_hint="q8x4",
        ).result

    def cvt_f32_to_bf8(self, v: Value) -> Value:
        """Convert one f32 element to bf8e5m2.

        Rounds to nearest even and does NOT saturate: a value that rounds
        past the largest finite bf8 value (57344) becomes NaN on gfx942
        (FNUZ) and +-inf on gfx950 (OCP); +-inf and NaN keep their class
        (NaN on gfx942). Clamp first (``clamp_f32``) for a saturating
        conversion.

        Lowers to ``llvm.amdgcn.cvt.pk.bf8.f32``; the e5m2 sibling of
        cvt_f32_to_fp8. ``bf8e5m2`` carries 5 exponent bits so its
        representable range reaches 57344 at the cost of 1 mantissa bit.
        """
        if v.type.name != "f32":
            raise ValueError(f"cvt_f32_to_bf8 expects f32 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f32_to_bf8", [v], [BF8E5M2], result_name_hint="qb8"
        ).result

    def cvt_pk_bf8_f32x4(self, v: Value) -> Value:
        """e5m2 sibling of :meth:`cvt_pk_fp8_f32x4`; out-of-range values as
        in :meth:`cvt_f32_to_bf8` (no saturation)."""
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "f32"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_pk_bf8_f32x4 expects vec<f32x4> input, got {v.type.name}"
            )
        return self._op(
            "arith.cvt_pk_bf8_f32x4",
            [v],
            [VectorType(BF8E5M2, 4)],
            result_name_hint="qb8x4",
        ).result

    def cvt_pk_i8_f32x4(self, v: Value) -> Value:
        """Round + saturate <4 x f32> to <4 x i8> as a single packed
        primitive (vs four scalar :meth:`cvt_f32_to_i8_sat`).

        The lowering uses ``llvm.rint.f32`` + ``smin`` / ``smax`` on
        the i32 result and then a ``llvm.amdgcn.perm`` byte-select to
        pack four i8 lanes into one i32, which is bitcast back to
        <4 x i8>. AMDGPU's pattern matcher folds the rint+min/max
        quad into 2-3 ``v_med3_i32`` plus a ``v_perm_b32`` -- ~6-8
        instructions vs ~20 for the scalar chain.
        """
        if (
            not isinstance(v.type, VectorType)
            or v.type.elem.name != "f32"
            or v.type.count != 4
        ):
            raise ValueError(
                f"cvt_pk_i8_f32x4 expects vec<f32x4> input, got {v.type.name}"
            )
        return self._op(
            "arith.cvt_pk_i8_f32x4",
            [v],
            [VectorType(I8, 4)],
            result_name_hint="qi8x4",
        ).result

    def cvt_f32_to_i8_sat(self, v: Value) -> Value:
        """Round + saturate one f32 element to i8 (round-to-nearest-even).

        ``(int8_t) min(127, max(-128, lrintf(v)))`` -- the canonical
        int8 dynamic-range quantisation primitive used by SmoothQuant
        and every per-row int8-quant epilogue.
        """
        if v.type.name != "f32":
            raise ValueError(f"cvt_f32_to_i8_sat expects f32 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f32_to_i8_sat", [v], [I8], result_name_hint="qi8"
        ).result

    def cvt_f32_to_u8_sat(self, v: Value) -> Value:
        """Round + saturate one f32 element to u8 (round-to-nearest-even).

        ``(uint8_t) min(255, max(0, rintf(v)))``; a NaN gives 0. The unsigned
        twin of :meth:`cvt_f32_to_i8_sat`.
        """
        if v.type.name != "f32":
            raise ValueError(f"cvt_f32_to_u8_sat expects f32 input, got {v.type.name}")
        return self._op(
            "arith.cvt_f32_to_u8_sat", [v], [U8], result_name_hint="qu8"
        ).result

    def clamp_f32(self, v: Value, lo: Value, hi: Value) -> Value:
        """``min(hi, max(lo, v))`` for f32 -- saturating clamp every
        quantisation path needs before rounding. The two ``fmin`` /
        ``fmax`` emissions fold into a single ``v_med3_f32`` on AMDGPU.
        """
        if v.type.name != "f32":
            raise ValueError(f"clamp_f32 expects f32 input, got {v.type.name}")
        return self.fmin(hi, self.fmax(lo, v))

    def xor(self, a: Value, b_v: Value) -> Value:
        """Bitwise XOR. Raises ``TypeError`` unless ``a`` and ``b_v`` are
        integers or ``i1`` of one type."""
        return self._binary_op("arith.xor", a, b_v, "xor")

    def shl(self, a: Value, b_v: Value) -> Value:
        """Logical left shift ``a << b_v``. Lowers to LLVM ``shl``.
        AMDGPU folds constant shifts into ``v_lshlrev_b32`` with the
        immediate baked in. Raises ``TypeError`` unless ``a`` and ``b_v`` are
        integers or ``i1`` of one type.
        """
        return self._binary_op("arith.shl", a, b_v, "shl")

    def lshr(self, a: Value, b_v: Value) -> Value:
        """Logical right shift ``a >> b_v`` (zero-fill). Lowers to
        LLVM ``lshr``; AMDGPU folds to ``v_lshrrev_b{32,64}``.

        Raises ``TypeError`` unless ``a`` and ``b_v`` are integers or ``i1``
        of one type: LLVM's ``lshr`` takes two integers of one width.
        """
        return self._binary_op("arith.lshr", a, b_v, "lshr")

    def umul_hi_i32(self, a: Value, b_v: Value) -> Value:
        """Unsigned high 32 bits of an i32 * i32 product.

        Returns ``((u64)a * (u64)b) >> 32`` as an i32. Used by
        Philox4x32 RNG; the AMDGPU backend lowers it to ``v_mul_hi_u32``
        (a single instruction).
        """
        if a.type.name != "i32" or b_v.type.name != "i32":
            raise ValueError(
                f"umul_hi_i32 expects i32 operands, got {a.type.name} / {b_v.type.name}"
            )
        return self._op(
            "arith.umul_hi_i32", [a, b_v], [I32], result_name_hint="umh"
        ).result

    def global_atomic_add(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        *,
        ordering: str = "monotonic",
    ) -> Value:
        """Atomic add into a global tensor; returns the value at the slot
        *before* the add (LLVM ``atomicrmw add`` semantics).

        Supports ``i32`` and ``f32`` operands. Used by the MoE sort
        kernel and FMHA backward (fp32 dQ accumulate across the K loop).
        """
        if value.type.name not in ("i32", "f32"):
            raise ValueError(
                f"global_atomic_add supports i32 / f32, got {value.type.name}"
            )
        if ordering not in ("monotonic", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"unknown ordering {ordering!r}")
        return self._op(
            "memref.global_atomic_add",
            [ptr, idx, value],
            [value.type],
            attrs={"elem_type": value.type.name, "ordering": ordering},
            result_name_hint="atom_add",
        ).result

    def lds_atomic_add(
        self,
        smem: Value,
        indices: Sequence[Value],
        value: Value,
        *,
        ordering: str = "monotonic",
    ) -> Value:
        """Atomic add into an LDS slot; returns the pre-add value.

        Used by the MoE sort histogram pass (per-block per-expert
        local counters). Lowers to ``ds_add_u32`` / ``ds_pk_add_f32``.
        """
        if value.type.name not in ("i32", "f32"):
            raise ValueError(
                f"lds_atomic_add supports i32 / f32, got {value.type.name}"
            )
        if ordering not in ("monotonic", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"unknown ordering {ordering!r}")
        return self._op(
            "tile.lds_atomic_add",
            [smem, *indices, value],
            [value.type],
            attrs={
                "elem_type": value.type.name,
                "rank": len(indices),
                "ordering": ordering,
            },
            result_name_hint="lds_atom",
        ).result

    def global_atomic_add_pk_bf16(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        *,
        ordering: str = "monotonic",
    ) -> Value:
        """Packed-bf16 atomic add: two bf16 lanes per transaction.

        Lowers to AMDGPU's ``llvm.amdgcn.global.atomic.fadd.v2bf16``
        intrinsic (gfx940+); returns the pre-add value. ``value``
        must be a ``<2 x bf16>`` vector and the pointer must reach
        into a bf16 buffer with an even element index. Used by the
        FMHA-backward kernel's dQ accumulate path for direct-to-bf16
        landing.
        """
        if ordering not in ("monotonic", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"unknown ordering {ordering!r}")
        if not isinstance(value.type, VectorType):
            raise ValueError(
                f"global_atomic_add_pk_bf16 expects <2 x bf16> input, "
                f"got {value.type.name}"
            )
        if value.type.elem != BF16 or value.type.count != 2:
            raise ValueError(
                f"global_atomic_add_pk_bf16 expects <2 x bf16> input, "
                f"got {value.type.name}"
            )
        return self._op(
            "memref.global_atomic_add_pk_bf16",
            [ptr, idx, value],
            [value.type],
            attrs={"elem_type": "bf16", "vec": 2, "ordering": ordering},
            result_name_hint="atom_bf16",
        ).result

    def global_atomic_add_pk_f16(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        *,
        ordering: str = "monotonic",
    ) -> Value:
        """Packed-fp16 atomic add: two fp16 lanes per transaction.

        Lowers to a generic ``atomicrmw fadd <2 x half>`` (agent scope)
        with the AMDGPU memory-model metadata, which the backend selects as
        ``global_atomic_pk_add_f16``; returns the pre-add value. ``value``
        must be a ``<2 x f16>`` vector and the pointer must reach
        into an fp16 buffer with an even element index.
        """
        if ordering not in ("monotonic", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"unknown ordering {ordering!r}")
        if not isinstance(value.type, VectorType):
            raise ValueError(
                f"global_atomic_add_pk_f16 expects <2 x f16> input, "
                f"got {value.type.name}"
            )
        if value.type.elem != F16 or value.type.count != 2:
            raise ValueError(
                f"global_atomic_add_pk_f16 expects <2 x f16> input, "
                f"got {value.type.name}"
            )
        return self._op(
            "memref.global_atomic_add_pk_f16",
            [ptr, idx, value],
            [value.type],
            attrs={"elem_type": "f16", "vec": 2, "ordering": ordering},
            result_name_hint="atom_f16",
        ).result

    # ----- cross-workgroup synchronisation (stream-K fixup) -----

    def fence(self, *, scope: str = "agent", ordering: str = "acq_rel") -> None:
        """Memory fence at ``scope`` (LLVM ``fence syncscope(...) <ordering>``).

        A ``release`` fence orders every prior global store of the issuing
        wave before any later flag store; an ``acquire`` fence orders a prior
        flag load before every later global load. At ``agent`` scope on
        multi-XCD CDNA parts the backend also writes back / invalidates the
        per-XCD L2, which is what makes a producer's partial tile visible to
        a consumer workgroup running on a different XCD.
        """
        if scope not in _FENCE_SCOPES:
            raise ValueError(f"unknown fence scope {scope!r}")
        if ordering not in _FENCE_ORDERINGS:
            raise ValueError(f"unknown fence ordering {ordering!r}")
        self._op("memref.fence", [], attrs={"scope": scope, "ordering": ordering})

    def comm_put(
        self,
        ctx: Value,
        peer: Value,
        dst_window: Value,
        dst_offset: Value,
        src_window: Value,
        src_offset: Value,
        nbytes: Value,
        queue: Value,
        *,
        provider: str = "cco",
        remote_signal: bool = False,
    ) -> None:
        """Issue one thread-scope asynchronous one-sided remote put.

        Both ``dst_offset`` and ``src_offset`` are byte offsets into their
        respective symmetric windows. When ``remote_signal=True``, requests
        hardware completion signaling on the target peer. ``provider`` selects
        the optional linked device-bitcode ABI (default ``"cco"``).
        """
        args = (
            ctx,
            peer,
            dst_window,
            dst_offset,
            src_window,
            src_offset,
            nbytes,
            queue,
        )
        if tuple(v.type for v in args) != _COMM_PUT_TYPES:
            raise TypeError("invalid comm_put operand types")
        if provider not in _COMM_PROVIDERS:
            raise ValueError(
                f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
            )
        if not isinstance(remote_signal, bool):
            raise TypeError(
                f"comm_put remote_signal must be a bool, got {type(remote_signal).__name__}"
            )
        attrs: Dict[str, Any] = {}
        if provider != "cco":
            attrs["provider"] = provider
        if remote_signal:
            attrs["remote_signal"] = True
        self._op("comm.put", operands=args, attrs=attrs)

    def comm_peer_ptr(
        self,
        window: Value,
        peer: Value,
        byte_offset: Value,
        pointee: Type,
        *,
        provider: str = "cco",
    ) -> Value:
        """Resolve a peer-accessible global pointer for ``(window, peer, byte_offset)``."""
        if (window.type, peer.type, byte_offset.type) != (I64, I32, I64):
            raise TypeError(
                "comm_peer_ptr expects (i64 window, i32 peer, i64 byte_offset)"
            )
        if provider not in _COMM_PROVIDERS:
            raise ValueError(
                f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
            )
        attrs: Dict[str, Any] = {"provider": provider} if provider != "cco" else {}
        return self._op(
            "comm.peer_ptr",
            [window, peer, byte_offset],
            result_types=[PtrType(pointee, "global")],
            attrs=attrs,
            result_name_hint="peer_ptr",
        ).result

    def comm_local_ptr(
        self,
        window: Value,
        byte_offset: Value,
        pointee: Type,
        *,
        provider: str = "cco",
    ) -> Value:
        """Resolve a local global pointer for ``(window, byte_offset)``."""
        if (window.type, byte_offset.type) != (I64, I64):
            raise TypeError("comm_local_ptr expects (i64 window, i64 byte_offset)")
        if provider not in _COMM_PROVIDERS:
            raise ValueError(
                f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
            )
        attrs: Dict[str, Any] = {"provider": provider} if provider != "cco" else {}
        return self._op(
            "comm.local_ptr",
            [window, byte_offset],
            result_types=[PtrType(pointee, "global")],
            attrs=attrs,
            result_name_hint="local_ptr",
        ).result

    def comm_quiet(
        self,
        ctx: Value,
        peer: Value,
        queue: Value,
        *,
        provider: str = "cco",
    ) -> None:
        """Wait for prior asynchronous transfers on ``(peer, queue)`` to complete."""
        if (ctx.type, peer.type, queue.type) != (I64, I32, I32):
            raise TypeError("comm_quiet expects (i64 ctx, i32 peer, i32 queue)")
        if provider not in _COMM_PROVIDERS:
            raise ValueError(
                f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
            )
        attrs: Dict[str, Any] = {"provider": provider} if provider != "cco" else {}
        self._op("comm.quiet", [ctx, peer, queue], attrs=attrs)

    def comm_wait_signal(
        self,
        ctx: Value,
        src_peer: Value,
        queue: Value,
        expected: Value,
        *,
        provider: str = "cco",
    ) -> None:
        """Wait until the remote completion signal for ``(src_peer, queue)`` reaches ``expected``."""
        if (ctx.type, src_peer.type, queue.type, expected.type) != (I64, I32, I32, I64):
            raise TypeError(
                "comm_wait_signal expects (i64 ctx, i32 src_peer, i32 queue, i64 expected)"
            )
        if provider not in _COMM_PROVIDERS:
            raise ValueError(
                f"unknown comm provider {provider!r}; supported: {_COMM_PROVIDERS}"
            )
        attrs: Dict[str, Any] = {"provider": provider} if provider != "cco" else {}
        self._op("comm.wait_signal", [ctx, src_peer, queue, expected], attrs=attrs)

    def global_flag_store(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        *,
        scope: str = "agent",
        ordering: str = "release",
    ) -> None:
        """Atomic i32 store of a cross-workgroup flag (``ptr[idx] = value``).

        Lowers to ``store atomic i32 ... syncscope(scope) ordering``. Pair
        with :meth:`global_flag_wait_eq` on the consumer side.
        """
        _check_flag_ptr("global_flag_store", ptr)
        if value.type.name != "i32":
            raise ValueError(
                f"global_flag_store expects an i32 value, got {value.type.name}"
            )
        if scope not in _FENCE_SCOPES:
            raise ValueError(f"unknown flag scope {scope!r}")
        if ordering not in _FLAG_STORE_ORDERINGS:
            raise ValueError(f"unknown flag store ordering {ordering!r}")
        self._op(
            "memref.global_flag_store",
            [ptr, idx, value],
            attrs={"scope": scope, "ordering": ordering},
        )

    def global_flag_wait_eq(
        self,
        ptr: Value,
        idx: Value,
        expect: Value,
        *,
        scope: str = "agent",
        pred: str = "eq",
    ) -> None:
        """Spin until the i32 flag ``ptr[idx]`` equals ``expect``.

        Lowers to a self-contained loop around an ``acquire`` atomic load at
        ``scope``, so global loads issued after the wait observe every store
        the producer released before setting the flag. The loop is the only
        data-dependent trip count in the IR; it is a leaf op so structured
        control flow stays ``scf.for`` / ``scf.if`` only.
        """
        _check_flag_ptr("global_flag_wait_eq", ptr)
        if expect.type.name != "i32":
            raise ValueError(
                f"global_flag_wait_eq expects an i32 value, got {expect.type.name}"
            )
        if scope not in _FENCE_SCOPES:
            raise ValueError(f"unknown flag scope {scope!r}")
        if pred not in _FLAG_WAIT_PREDS:
            raise ValueError(f"unknown flag wait predicate {pred!r}")
        attrs = {"scope": scope}
        if pred != "eq":
            attrs["pred"] = pred
        self._op(
            "memref.global_flag_wait_eq",
            [ptr, idx, expect],
            attrs=attrs,
        )

    def global_flag_wait_ge(
        self,
        ptr: Value,
        idx: Value,
        expect: Value,
        *,
        scope: str = "agent",
    ) -> None:
        """Spin until the i32 flag ``ptr[idx]`` is signed-greater-or-equal to ``expect``."""
        self.global_flag_wait_eq(ptr, idx, expect, scope=scope, pred="sge")

    def global_flag_wait_u64(
        self,
        ptr: Value,
        idx: Value,
        expect: Value,
        *,
        scope: str = "agent",
    ) -> None:
        """Spin until the i64 flag ``ptr[idx]`` is unsigned-greater-or-equal to ``expect``."""
        if not (
            isinstance(ptr.type, PtrType)
            and ptr.type.space == "global"
            and ptr.type.pointee.name == "i64"
        ):
            raise ValueError(
                f"global_flag_wait_u64 expects a global i64 pointer, got {ptr.type.name}"
            )
        if idx.type.name != "i32":
            raise ValueError(
                f"global_flag_wait_u64 expects an i32 index, got {idx.type.name}"
            )
        if expect.type.name != "i64":
            raise ValueError(
                f"global_flag_wait_u64 expects an i64 value, got {expect.type.name}"
            )
        if scope not in _FENCE_SCOPES:
            raise ValueError(f"unknown flag scope {scope!r}")
        self._op(
            "memref.global_flag_wait_u64",
            [ptr, idx, expect],
            attrs={"scope": scope},
        )

    def fp16_zero(self) -> Value:
        return self._op(
            "arith.constant",
            result_types=[F16],
            attrs={"value": 0.0, "ity": "f16"},
            result_name_hint="c",
        ).result

    def zero_vec_f32_4(self) -> Value:
        return self.zero_vec_f32(4)

    def zero_vec_f32(self, n: int) -> Value:
        """A `<n x float>` zero accumulator.

        16x16 MFMA atoms use n=4 (4 floats per lane); the 32x32 atoms
        used by every production CK dispatcher tile use n=16. Larger
        per-warp tiles (e.g. 4x4 MFMA per warp with the 32x32 atom)
        get one of these per atom, threaded through the K loop as
        loop-carried `iter_args`.
        """
        if n <= 0:
            raise ValueError(f"zero_vec_f32 needs positive n, got {n}")
        return self._op(
            "arith.constant_vec",
            result_types=[VectorType(F32, n)],
            attrs={"fill": 0.0, "elem": "f32", "vec": n},
            result_name_hint=f"cz{n}",
        ).result

    def zero_vec(self, elem: Type, n: int) -> Value:
        _refuse_packed_only_value("zero_vec", elem)
        if elem == F32:
            return self.zero_vec_f32(n)
        if elem in (F16, BF16, F64, FP8E4M3, BF8E5M2, I8, U8, I16, I32):
            return self._op(
                "arith.constant_vec",
                result_types=[VectorType(elem, n)],
                attrs={"fill": 0.0, "elem": elem.name, "vec": n},
                result_name_hint=f"cz{n}",
            ).result
        raise ValueError(f"zero_vec unsupported elem {elem.name}")

    # ----- gpu / runtime -----

    def thread_id_x(self) -> Value:
        return self._op(
            "gpu.thread_id",
            attrs={"axis": "x"},
            result_types=[I32],
            result_name_hint="tid",
        ).result

    def block_id_x(self) -> Value:
        return self._op(
            "gpu.block_id",
            attrs={"axis": "x"},
            result_types=[I32],
            result_name_hint="bid",
        ).result

    def block_id_y(self) -> Value:
        return self._op(
            "gpu.block_id",
            attrs={"axis": "y"},
            result_types=[I32],
            result_name_hint="bid",
        ).result

    def block_id_z(self) -> Value:
        return self._op(
            "gpu.block_id",
            attrs={"axis": "z"},
            result_types=[I32],
            result_name_hint="bid",
        ).result

    # ----- gfx1250 workgroup clusters -----
    #
    # Lowering requires a target with memory.has_cluster_launch and the llvm23
    # flavor. A launch without a cluster shape is a 1x1x1 cluster: every id and
    # max id inside the cluster reads 0 and the cluster id equals the workgroup
    # id.

    def set_cluster_dims(self, x: int, y: int = 1, z: int = 1) -> None:
        """Declare the workgroup-cluster shape this kernel must be launched with.

        Sets the kernel ``cluster_dims`` attr, which lowers to
        ``"amdgpu-cluster-dims"="x,y,z"`` and the code-object
        ``.cluster_dims`` metadata. The launch must then pass the same shape
        (``Runtime.launch(..., cluster=(x, y, z))``) and a grid divisible by
        it. Each dimension is 1..15 with at most 16 workgroups per cluster.
        """
        self.kernel.attrs["cluster_dims"] = check_cluster_dims((x, y, z))

    def _cluster_axis_read(self, name: str, axis: str, hint: str) -> Value:
        return self._op(
            f"gpu.{name}",
            attrs={"axis": _check_axis(name, axis)},
            result_types=[I32],
            result_name_hint=hint,
        ).result

    def cluster_id(self, axis: str = "x") -> Value:
        """``llvm.amdgcn.cluster.id.<axis>`` — this cluster's id in the grid."""
        return self._cluster_axis_read("cluster_id", axis, "cid")

    def cluster_workgroup_id(self, axis: str = "x") -> Value:
        """``llvm.amdgcn.cluster.workgroup.id.<axis>`` — workgroup id inside the cluster."""
        return self._cluster_axis_read("cluster_workgroup_id", axis, "cwid")

    def cluster_workgroup_max_id(self, axis: str = "x") -> Value:
        """``llvm.amdgcn.cluster.workgroup.max.id.<axis>`` — cluster size minus one."""
        return self._cluster_axis_read("cluster_workgroup_max_id", axis, "cwmax")

    def cluster_workgroup_flat_id(self) -> Value:
        """``llvm.amdgcn.cluster.workgroup.flat.id`` — flattened id inside the cluster."""
        return self._op(
            "gpu.cluster_workgroup_flat_id",
            result_types=[I32],
            result_name_hint="cwflat",
        ).result

    def cluster_workgroup_max_flat_id(self) -> Value:
        """``llvm.amdgcn.cluster.workgroup.max.flat.id`` — workgroups per cluster minus one."""
        return self._op(
            "gpu.cluster_workgroup_max_flat_id",
            result_types=[I32],
            result_name_hint="cwmaxflat",
        ).result

    def cluster_size(self, axis: str = "x") -> Value:
        """Workgroups per cluster along ``axis``: ``cluster_workgroup_max_id + 1``."""
        return self.add(self.cluster_workgroup_max_id(axis), self.const_i32(1))

    def cluster_barrier(self) -> None:
        """Barrier across every workgroup of the cluster.

        Lowers to ``fence syncscope("cluster") release``,
        ``llvm.amdgcn.s.cluster.barrier``, ``fence syncscope("cluster")
        acquire``. The fences make global stores issued before the barrier
        visible to every workgroup of the cluster after it. The intrinsic
        first synchronises the waves of the workgroup on the workgroup
        barrier, then one wave per workgroup signals the cluster barrier and
        all waves wait on it; the workgroup barrier immediates used by
        :meth:`s_barrier_signal` stay separate.
        """
        self._op("tile.cluster_barrier")

    # ----- memory -----

    def smem_alloc(
        self,
        elem: Type,
        shape: Sequence[int],
        name_hint: str = "smem",
        exclusive: bool = False,
    ) -> Value:
        t = SmemType(elem, shape, exclusive=exclusive)
        # The smem type name deliberately omits ``exclusive``; carry it as an op
        # attr so it round-trips through the ck.dsl.ir/v1 serializer (whose type
        # reconstruction is name-only). Only emitted when set -> the default
        # (exclusive=False) serialized form is unchanged / byte-identical.
        attrs = {"exclusive": True} if exclusive else None
        return self._op(
            "tile.smem_alloc",
            result_types=[t],
            attrs=attrs,
            result_name_hint=name_hint,
        ).result

    def global_load(
        self, ptr: Value, idx: Value, dtype: Type, *, align: int = 1
    ) -> Value:
        """Load one ``dtype`` value from ``ptr[idx]``.

        ``align`` is the alignment, in bytes, the caller guarantees for the
        accessed element; one that is not an integer (``True``, ``8.0``) or
        not a positive power of two is refused (:func:`_checked_align`). The typed wrappers (``global_load_f32`` ...) and
        :meth:`masked_global_load` pass their ``align`` through here.
        """
        return self._op(
            "memref.global_load_typed",
            [ptr, idx],
            [dtype],
            attrs={
                "elem_type": dtype.name,
                "align": _checked_align("memref.global_load_typed", align),
            },
            result_name_hint="gl",
        ).result

    def global_load_f16(self, ptr: Value, idx: Value, *, align: int = 2) -> Value:
        """Load one ``f16`` from ``ptr[idx]``; ``align`` as in :meth:`global_load`."""
        return self._op(
            "memref.global_load",
            [ptr, idx],
            [F16],
            attrs={"align": _checked_align("memref.global_load", align)},
            result_name_hint="gl",
        ).result

    def global_load_f32(self, ptr: Value, idx: Value, *, align: int = 4) -> Value:
        return self.global_load(ptr, idx, F32, align=align)

    def global_load_i32(self, ptr: Value, idx: Value, *, align: int = 4) -> Value:
        return self.global_load(ptr, idx, I32, align=align)

    def global_load_i64(self, ptr: Value, idx: Value, *, align: int = 8) -> Value:
        return self.global_load(ptr, idx, I64, align=align)

    def global_load_bf16(self, ptr: Value, idx: Value, *, align: int = 2) -> Value:
        return self.global_load(ptr, idx, BF16, align=align)

    def global_load_f64(self, ptr: Value, idx: Value, *, align: int = 8) -> Value:
        return self.global_load(ptr, idx, F64, align=align)

    def global_load_i8(self, ptr: Value, idx: Value, *, align: int = 1) -> Value:
        return self.global_load(ptr, idx, I8, align=align)

    def global_load_i16(self, ptr: Value, idx: Value, *, align: int = 2) -> Value:
        return self.global_load(ptr, idx, I16, align=align)

    def global_load_bf8e5m2(self, ptr: Value, idx: Value, *, align: int = 1) -> Value:
        return self.global_load(ptr, idx, BF8E5M2, align=align)

    def global_load_fp8e4m3(self, ptr: Value, idx: Value, *, align: int = 1) -> Value:
        return self.global_load(ptr, idx, FP8E4M3, align=align)

    def masked_global_load(
        self,
        ptr: Value,
        idx: Value,
        mask: Value,
        other: Value,
        dtype: Type,
        *,
        align: int = 1,
    ) -> Value:
        """OOB-safe masked global load.

        Unlike a raw global load + select, this clamps the index to a safe
        value when the mask is false. Some callers (e.g. ALiBi and QQ-bias
        in the unified attention kernels) supply indices that are negative
        or out-of-range when the mask is false; on AMDGPU a global_load with
        such an index would issue a real memory access and can fault when
        the resulting virtual address lands in unmapped memory. Clamping
        keeps the access in-bounds while still returning ``other`` for the
        masked positions.
        """
        if idx.type.name != "i32":
            raise ValueError("masked_global_load expects i32 index for clamp-safe load")
        safe_idx = self.select(mask, idx, self.const_i32(0))
        loaded = self.global_load(ptr, safe_idx, dtype, align=align)
        return self.select(mask, loaded, other)

    def global_store(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        *,
        align: int = 1,
        ordering: Optional[str] = None,
    ) -> None:
        """Store scalar ``value`` to ``ptr[idx]``.

        ``align`` is the alignment, in bytes, the caller guarantees for the
        accessed element; one that is not an integer (``True``, ``8.0``) or
        not a positive power of two is refused (:func:`_checked_align`).
        When ``ordering`` is given (e.g. ``"monotonic"``), lowers to a
        system-coherent atomic store (``global_store_* ... sc0 sc1``).
        """
        attrs: Dict[str, Any] = {
            "elem_type": value.type.name,
            "align": _checked_align("memref.global_store_typed", align),
        }
        if ordering is not None:
            err = _global_store_ordering_error(value.type, attrs["align"], ordering)
            if err is not None:
                raise ValueError(err)
            attrs["ordering"] = ordering
        self._op(
            "memref.global_store_typed",
            [ptr, idx, value],
            attrs=attrs,
        )

    def global_load_vN_f16(
        self, ptr: Value, idx: Value, n: int, *, align: Optional[int] = None
    ) -> Value:
        """Vectorised global load of N consecutive halves (N in {2,4,8})."""
        return self.global_load_vN(ptr, idx, F16, n, align=align)

    def global_load_vN(
        self,
        ptr: Value,
        idx: Value,
        dtype: Type,
        n: int,
        *,
        align: Optional[int] = None,
        temporal_hint: TemporalHint = TemporalHint.DEFAULT,
    ) -> Value:
        """Vectorised global load of N consecutive values.

        Supports f16/bf16/i16 (N in {2, 4, 6, 8, 16}), f32/i32/tf32
        (N in {2, 3, 4, 8}), f64 (N = 2), and fp8e4m3/bf8e5m2/i8
        (N in {2, 4, 8, 12, 16}). Loads exactly N elements. Instruction
        selection depends on target and alignment; 96-bit payloads do not
        require a 96-bit scalar type.

        The default alignment is :func:`vector_access_align`: the payload
        size when that is a power of two, else the element size (a 12-byte
        load claims element alignment). The recorded ``align``, given or
        default, is a caller guarantee about the address after adding idx:
        the lowering claims it, so an address that is not a multiple of it
        needs a smaller explicit ``align``. One that is not a positive power
        of two is refused as by :func:`align_attr` (``TypeError`` for a value
        that is not an integer, ``ValueError`` otherwise).

        ``temporal_hint`` states the access's temporal-locality intent.
        ``TemporalHint.STREAMING`` means the data is read once, so it should
        not displace reused lines. Today it lowers to LLVM ``!nontemporal``
        (HIP: ``__builtin_nontemporal_load``) and the AMDGPU backend chooses
        the cache-policy bits per arch -- on gfx942 / gfx950 the ``nt`` bit
        (the bits of ``CACHE_STREAM``, NOT ``NON_TEMPORAL``); lowering for
        any target outside ``STREAMING_ARCHS`` raises ``ValueError``. ``DEFAULT``
        keeps the existing policy and records nothing, so default loads are
        unchanged. Any value that is not a ``TemporalHint`` raises
        ``TypeError``.
        """
        if dtype.name in ("f16", "bf16", "i16"):
            # n=16 (32-byte `global_load_dwordx8`) is needed for the RDNA WMMA
            # <16 x half> operand fragment; AMDGPU coalesces it when aligned.
            if n not in (2, 4, 6, 8, 16):
                raise ValueError(f"unsupported vector width for global_load_vN: {n}")
        elif dtype.name in ("f32", "i32", "tf32"):
            if n not in (2, 3, 4, 8):
                raise ValueError(
                    f"unsupported vector width for {dtype.name} global_load_vN: {n}"
                )
        elif dtype.name == "f64":
            if n != 2:
                raise ValueError(
                    f"unsupported vector width for {dtype.name} global_load_vN: {n}"
                )
        elif dtype.name in ("fp8e4m3", "bf8e5m2", "i8"):
            if n not in (2, 4, 8, 12, 16):
                raise ValueError(
                    f"unsupported vector width for {dtype.name} global_load_vN: {n}"
                )
        else:
            raise ValueError(
                "global_load_vN supports f16/bf16/i16/f32/i32/tf32/f64/fp8e4m3/bf8e5m2/i8, "
                f"got {dtype.name}"
            )
        attrs = {
            "elem_type": dtype.name,
            "vec": n,
            "align": _global_vector_align("memref.global_load_vN", n, dtype, align),
        }
        if _streaming(temporal_hint):
            attrs["nontemporal"] = True
        return self._op(
            "memref.global_load_vN",
            [ptr, idx],
            [VectorType(dtype, n)],
            attrs=attrs,
            result_name_hint=f"gv{n}",
        ).result

    def vector_binary(self, op_name: str, a: Value, b: Value) -> Value:
        """Lane-wise ``vector.<op_name>`` of two vectors of one type. A first
        operand that is not a vector is a ``TypeError``. The signed ops
        (``smax``, ``smin``) refuse an unsigned element type, and the bitwise
        ops and shifts (:data:`_INTEGER_ELEMENT_OPS`) one that is not an integer
        or ``i1`` (``TypeError``); then a second operand of another type is a
        ``TypeError`` (:func:`_operand_types_error`). The rules every binary op
        shares are :meth:`_binary_op`'s, which builds the op."""
        vector_error = _vector_operand_error(f"vector.{op_name}", a.type)
        if vector_error:
            raise TypeError(vector_error)
        if op_name in ("smax", "smin"):
            _refuse_unsigned(f"vector_{op_name}", a.type)
        return self._binary_op(f"vector.{op_name}", a, b, f"v{op_name}")

    def vector_add(self, a: Value, b: Value) -> Value:
        return self.vector_binary("add", a, b)

    def vector_mul(self, a: Value, b: Value) -> Value:
        return self.vector_binary("mul", a, b)

    def vector_and(self, a: Value, b: Value) -> Value:
        return self.vector_binary("and", a, b)

    def vector_or(self, a: Value, b: Value) -> Value:
        return self.vector_binary("or", a, b)

    def vector_shl(self, a: Value, b: Value) -> Value:
        return self.vector_binary("shl", a, b)

    def vector_lshr(self, a: Value, b: Value) -> Value:
        return self.vector_binary("lshr", a, b)

    def vector_smax(self, a: Value, b: Value) -> Value:
        return self.vector_binary("smax", a, b)

    def vector_smin(self, a: Value, b: Value) -> Value:
        return self.vector_binary("smin", a, b)

    def vector_max(self, a: Value, b: Value) -> Value:
        return self.vector_binary("max", a, b)

    def vector_sub(self, a: Value, b: Value) -> Value:
        return self.vector_binary("sub", a, b)

    def vector_fma(self, a: Value, b: Value, c: Value) -> Value:
        """Packed FMA — ``a * b + c`` over matching vector operands.

        Lowers to ``llvm.fmuladd.v<N>x<elem>`` so the AMDGPU
        MachineCombiner picks ``v_pk_fma_f32`` / ``v_fma_f32`` chains
        without relying on the scheduler proving ``contract``
        semantics on a separate ``vector.mul`` + ``vector.add`` pair. A first
        operand that is not a vector, or operands of more than one type, is a
        ``TypeError`` (:func:`_vector_operand_error`,
        :func:`_operand_types_error`). For IR that did not come through it,
        the verifier reports operands of more than one type, or other than
        three, and every lowering refuses them (:func:`_operand_rules_error`).
        """
        vector_error = _vector_operand_error("vector.fma", a.type)
        if vector_error:
            raise TypeError(vector_error)
        _refuse_operand_types("vector.fma", (a, b, c))
        return self._op(
            "vector.fma", [a, b, c], [a.type], result_name_hint="vfma"
        ).result

    def vector_sum(self, v: Value) -> Value:
        if not isinstance(v.type, VectorType):
            raise ValueError("vector_sum expects vector")
        return self._op(
            "vector.sum", [v], [v.type.elem], result_name_hint="vsum"
        ).result

    def vector_reduce_max(self, v: Value) -> Value:
        if not isinstance(v.type, VectorType):
            raise ValueError("vector_reduce_max expects vector")
        return self._op(
            "vector.reduce_max", [v], [v.type.elem], result_name_hint="vmax"
        ).result

    def vector_splat(self, scalar: Value, n: int) -> Value:
        return self._op(
            "vector.splat",
            [scalar],
            [VectorType(scalar.type, n)],
            attrs={"vec": int(n)},
            result_name_hint="splat",
        ).result

    def undef_vec(self, elem: Type, n: int) -> Value:
        """Freeze-poison base for a `<n x elem>` vector that will be fully
        overwritten by subsequent inserts (never a zero substitute). Port of
        the pinned PR9710 ``vector.undef`` op; lowers to ``freeze <nxtype>
        poison``.
        """
        return self._op(
            "vector.undef",
            result_types=[VectorType(elem, n)],
            attrs={"elem": elem.name, "vec": n},
            result_name_hint=f"udf{n}",
        ).result

    def vector_select(self, mask: Value, lhs: Value, rhs: Value) -> Value:
        if lhs.type != rhs.type:
            raise ValueError("vector_select lhs/rhs type mismatch")
        return self._op(
            "vector.select", [mask, lhs, rhs], [lhs.type], result_name_hint="vsel"
        ).result

    def vector_cmp(self, pred: str, a: Value, b: Value) -> Value:
        """A lane-by-lane compare of ``a`` and ``b`` by ``pred``. A first
        operand that is not a vector is a ``TypeError``; then it refuses what
        ``_vector_cmp_error`` refuses (an unknown pred: ValueError; operands of
        different types, or lanes that are not integers or i1: TypeError)."""
        vector_error = _vector_operand_error("vector.cmp", a.type)
        if vector_error:
            raise TypeError(vector_error)
        attrs = {"pred": pred}
        refusal = _vector_cmp_error(attrs, a.type, b.type)
        if refusal:
            raise refusal
        return self._op(
            "vector.cmp",
            [a, b],
            [VectorType(I1, a.type.count)],
            attrs=attrs,
            result_name_hint=f"vcmp_{pred}",
        ).result

    def vector_trunc(self, v: Value, target: Type) -> Value:
        if not isinstance(v.type, VectorType):
            raise ValueError("vector_trunc expects vector input")
        return self._op(
            "vector.trunc",
            [v],
            [VectorType(target, v.type.count)],
            attrs={"target": target.name},
            result_name_hint=f"vtr{v.type.count}",
        ).result

    def vector_sext(self, v: Value, target: Type) -> Value:
        """Sign-extend each lane of an integer vector to a wider element type
        (e.g. ``<N x i8>`` -> ``<N x i16>``). Lowers to an LLVM vector ``sext``;
        the AMDGPU backend keeps the packed layout so a following packed op
        (``v_pk_max_i16`` etc.) can consume it."""
        if not isinstance(v.type, VectorType):
            raise ValueError("vector_sext expects vector input")
        _refuse_unsigned("vector_sext", v.type)
        return self._op(
            "vector.sext",
            [v],
            [VectorType(target, v.type.count)],
            attrs={"target": target.name},
            result_name_hint=f"vsx{v.type.count}",
        ).result

    def smem_store_f16(
        self, smem: Value, indices: Sequence[Value], value: Value
    ) -> None:
        """Store ``value``, which holds f16, whole at ``indices`` of ``smem``.

        A value with no type or of any other element type is refused with
        TypeError: the op records ``elem_type`` f16.
        """
        element_error = _value_element_error(
            "smem_store_f16", value.type, len(indices) + 1, "f16"
        )
        if element_error:
            raise TypeError(element_error)
        self._op(
            "tile.smem_store",
            [smem, *indices, value],
            attrs={"rank": len(indices), "elem_type": "f16"},
        )

    def smem_store_vN_f16(
        self, smem: Value, indices: Sequence[Value], value: Value, n: int
    ) -> None:
        """Vectorised LDS store of <n x f16> (N in {1,2,4,8}).

        The address space and alignment let the backend issue
        ds_write_b{16,32,64,128} instead of element-wise stores.
        """
        self.smem_store_vN(smem, indices, value, n)

    def smem_store_vN(
        self, smem: Value, indices: Sequence[Value], value: Value, n: int
    ) -> None:
        """Vectorised LDS store of N consecutive values.

        Supports scalar stores (`n=1`) of any element type, plus vector stores
        of the element types :meth:`smem_load_vN` accepts (the shared
        ``_SMEM_VECTOR_ELEMENTS``). For 8-bit element types, ``n=16`` maps to a
        16-byte LDS transaction, which is the native-int WMMA staging shape.

        A vector store (``n > 1``) records ``align`` =
        :func:`smem_vector_access_align` (the payload size, bounded by what
        every row start of a padded tile guarantees) and claims it, capped at
        the 16-byte pool alignment (``lower_llvm.SMEM_POOL_ALIGN``): the
        indices must address an element whose byte offset in the allocation is
        a multiple of that claim. The LLVM lowering aligns the allocation's base to it.

        The value has ``n`` lanes (a scalar or a one-lane vector for ``n=1``);
        any other lane count is refused with ValueError.
        """
        lanes_error = _smem_store_lanes_error("smem_store_vN", value.type, n, "n")
        if lanes_error:
            raise ValueError(lanes_error)
        if n == 1:
            # Single-element store; route through the scalar `tile.smem_store`.
            self._op(
                "tile.smem_store",
                [smem, *indices, value],
                attrs={"rank": len(indices), "elem_type": value.type.name},
            )
            return
        elem_name = value.type.elem.name
        _require_smem_vector_element("smem_store_vN", elem_name)
        if elem_name in ("i8", "fp8e4m3", "bf8e5m2"):
            allowed_n = (2, 4, 8, 16)
        elif elem_name in ("f64", "i64"):
            allowed_n = (2,)
        else:
            allowed_n = (2, 4, 8)
        if n not in allowed_n:
            raise ValueError(
                f"unsupported vector width for smem_store_vN of {elem_name}: {n} "
                f"(allowed: {allowed_n})"
            )
        self._op(
            "tile.smem_store_vN",
            [smem, *indices, value],
            attrs={
                "rank": len(indices),
                "elem_type": elem_name,
                "vec": n,
                "align": smem_vector_access_align(smem.type, n, value.type.elem),
            },
        )

    def smem_load_v4_f16(self, smem: Value, row: Value, col: Value) -> Value:
        return self._op(
            "tile.smem_load_v4",
            [smem, row, col],
            [VectorType(F16, 4)],
            attrs={"elem_type": "f16"},
            result_name_hint="a",
        ).result

    def smem_load_vN_f16(self, smem: Value, *indices, n: int = 0) -> Value:
        """LDS load of <N x f16> (N in {1,2,4,8}). N=8 emits `ds_read_b128`
        on AMDGPU when the address is 16-byte aligned.

        Pass one Value per array dim (1D, 2D, 3D, ...).
        N=1 returns `<1 x half>`; use `vec_extract(., 0)` to get a scalar half.
        """
        return self.smem_load_vN(smem, *indices, dtype=F16, n=n)

    def smem_load_vN(self, smem: Value, *indices, dtype: Type, n: int = 0) -> Value:
        """LDS load of ``<N x dtype>``. Supports 8-bit (fp8e4m3 / bf8e5m2 /
        i8), 16-bit (f16 / bf16 / i16), 32-bit (f32 / i32) and 64-bit (f64 /
        i64, ``n in {1, 2}``) element types; loads exactly N elements. In addition to
        power-of-two widths, accepts 96-bit payloads (12 bytes, six halfwords,
        or three words), using element alignment. The target and alignment
        determine instruction selection.

        The load claims :func:`smem_vector_access_align` (the payload size for
        a power-of-two payload, bounded by what every row start of a padded
        tile guarantees), capped at the 16-byte pool alignment: the
        indices must address an element whose byte offset in the allocation is
        a multiple of that claim, as for :meth:`smem_store_vN`.
        """
        _require_smem_vector_element("smem_load_vN", dtype.name)
        if dtype.name in ("fp8e4m3", "bf8e5m2", "i8"):
            allowed_n = (1, 2, 4, 8, 12, 16)
        elif dtype.name in ("f16", "bf16", "i16"):
            allowed_n = (1, 2, 4, 6, 8)
        elif dtype.name in ("f64", "i64"):
            allowed_n = (1, 2)
        else:
            allowed_n = (1, 2, 3, 4, 8)
        if n not in allowed_n:
            raise ValueError(
                f"unsupported vector width {n} for smem_load_vN of {dtype.name} "
                f"(allowed: {allowed_n})"
            )
        if not indices:
            raise ValueError("smem_load_vN needs at least one index")
        return self._op(
            "tile.smem_load_vN",
            [smem, *indices],
            [VectorType(dtype, n)],
            attrs={"elem_type": dtype.name, "vec": n, "rank": len(indices)},
            result_name_hint=f"av{n}",
        ).result

    # ----- target-neutral MMA -----

    def mma(
        self,
        op: Any,
        a: Value,
        b: Value,
        c: Value,
        *extra: Value,
        attrs: Optional[dict[str, Any]] = None,
    ) -> Value:
        """Target-neutral matrix-multiply-accumulate: ``D = A * B + C``.

        ``op`` is either an :class:`~rocke.core.arch.MmaOp` (preferred — its
        ``op_id`` and ``dst`` fragment metadata drive the lowering) or a raw ``op_id``
        string. This emits a single ``tile.mma`` op carrying the ``op_id`` as an
        attribute; the LLVM lowering dispatches that ``op_id`` through the ISA
        backend (:meth:`rocke.core.isa.ISABackend.emit_mma`), which emits the
        matching MFMA call on CDNA or the WMMA call on RDNA. **One kernel body,
        two ISAs.**

        The result is a vector of the resolved destination length and element type.
        For an ``MmaOp``, the element type is resolved from ``dst.dtype`` through
        ``dtype_to_ir_type``; for a raw ``op_id``, it comes from the catalog's
        destination dtype, with the historical FP32 default when no catalog entry
        exists. This includes F64 for supported FP64 MFMA atoms. When ``op`` is a
        raw ``op_id``, or its destination length is zero (unspecified), the length
        is resolved from the static MMA fragment table. Supplied lengths must be
        nonnegative integers, and destination dtypes must be recognized by
        ``dtype_to_ir_type``. Lowering enforces the selected instruction's operand
        and result types.


        The ISA-named helpers (:meth:`mfma_f32_16x16x16_f16`,
        :meth:`wmma_f32_16x16x16_f16`, …) are thin wrappers over this method,
        kept for backward compatibility; they pass the ``op_id`` that reproduces
        their historical emission byte-for-byte.

        ``*extra`` carries the additional operands the scaled MX atoms need
        (``a_scale``, ``b_scale``); ordinary atoms take exactly ``a, b, c``.
        ``attrs`` adds op attributes next to ``op_id``; the MX op uses it for
        ``a_format`` and ``b_format``. The selected ``op_id`` is reserved and
        cannot be supplied in ``attrs``.
        """
        if attrs is not None and "op_id" in attrs:
            raise ValueError("MMA attrs cannot contain the reserved op_id")
        op_id = op.op_id if hasattr(op, "op_id") else str(op)
        from .tf32 import tf32_mma_error

        from .arch.mfma_scale import scaled_mfma_error

        error = scaled_mfma_error(op_id, [a, b, c, *extra]) or tf32_mma_error(
            op_id, [a, b, c, *extra]
        )
        if error:
            raise ValueError(error)
        if hasattr(op, "dst"):
            dst_frag_len = op.dst.frag_len
            if type(dst_frag_len) is not int or dst_frag_len < 0:
                raise ValueError(
                    "MMA destination fragment length must be a nonnegative integer"
                )
            # Zero retains the historical unspecified-metadata fallback.
            if dst_frag_len == 0:
                dst_frag_len = _mma_dst_frag_len(op_id)
            dst_dtype = op.dst.dtype
            if not isinstance(dst_dtype, str):
                raise ValueError("MMA destination dtype must name an IR scalar type")
            result_type = _mma_result_vector(dst_dtype, dst_frag_len)
        else:
            result_type = mma_result_type(op_id)

        hint = (
            "mxacc"
            if _arch._op_id_family().get(op_id) in ("wmma_scaled", "mfma_scaled")
            else _MMA_RESULT_HINT.get(op_id, "acc")
        )
        return self._op(
            "tile.mma",
            [a, b, c, *extra],
            [result_type],
            attrs={"op_id": op_id, **(attrs or {})},
            result_name_hint=hint,
        ).result

    def wmma_f32_16x16x16_f16(self, a: Value, b: Value, c: Value) -> Value:
        """RDNA3/3.5 (gfx11) WMMA: D[16x16] += A[16x16] * B[16x16], f16 in / f32 acc.

        Wave32 ABI (hardware-verified on gfx1151): per lane ``a`` and ``b`` are
        ``<16 x half>`` and the accumulator ``c`` / result are ``<8 x float>``.
        Fragment layout (lane ``l``): ``a`` = row ``l%16`` (K=0..15), ``b`` =
        col ``l%16`` (K=0..15); result slot ``i`` = ``(row 2i+l/16, col l%16)``.
        Lowered via :meth:`rocke.core.isa.Gfx11RdnaBackend.emit_wmma`; CDNA
        targets reject this op. Thin wrapper over :meth:`mma`.
        """
        return self.mma("wmma_f32_16x16x16_f16", a, b, c)

    def wmma_f32_16x16x16_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """RDNA3/3.5 (gfx11) WMMA: D[16x16] += A[16x16] * B[16x16], bf16 in / f32 acc.

        Wave32 ABI (hardware-verified on gfx1151, ROCm 7.0.2 clang 20): per lane
        ``a`` and ``b`` are ``<16 x bfloat>`` and the accumulator ``c`` / result
        are ``<8 x float>``. The fragment layout matches the f16 WMMA (lane
        ``l``: ``a`` = row ``l%16`` K=0..15, ``b`` = col ``l%16`` K=0..15;
        result slot ``i`` = ``(row 2i+l/16, col l%16)``). The backend bitcasts
        the ``<16 x bfloat>`` operands to ``<16 x i16>`` for the intrinsic
        ``llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16``. Lowered via
        :meth:`rocke.core.isa.Gfx11RdnaBackend.emit_wmma`; CDNA targets reject
        this op. Thin wrapper over :meth:`mma`.
        """
        return self.mma("wmma_f32_16x16x16_bf16", a, b, c)

    def wmma_gfx12_f32_16x16x16_f16(self, a: Value, b: Value, c: Value) -> Value:
        """RDNA4 (gfx12) WMMA: D[16x16] += A[16x16] * B[16x16], f16 in / f32 acc.

        Unlike RDNA3/3.5, gfx12 drops the cross-half operand duplication: per
        lane ``a`` and ``b`` are ``<8 x half>`` and the accumulator ``c`` /
        result are ``<8 x float>``. Fragment layout (lane ``l``): ``a`` = row
        ``l%16`` K=``(l//16)*8 + i``, ``b`` = col ``l%16`` K=``(l//16)*8 + i``;
        result is column-distributed, slot ``i`` = ``(row (l//16)*8 + i,
        col l%16)``. Lowered via :meth:`rocke.core.isa.Gfx12RdnaBackend.emit_wmma`
        (intrinsic ``...v8f32.v8f16``). Thin wrapper over :meth:`mma`.
        """
        return self.mma("wmma_gfx12_f32_16x16x16_f16", a, b, c)

    def wmma_gfx12_f32_16x16x16_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """RDNA4 (gfx12) WMMA bf16 variant. Same ``<8 x half>``-style fragment
        layout as :meth:`wmma_gfx12_f32_16x16x16_f16` but with ``<8 x bfloat>``
        operands bitcast to ``<8 x i16>`` for the intrinsic
        ``llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16``. Thin wrapper over
        :meth:`mma`."""
        return self.mma("wmma_gfx12_f32_16x16x16_bf16", a, b, c)

    def wmma_gfx1250_f32_16x16x32_f16(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) WMMA: D[16x16] += A[16x32] * B[32x16], f16 in / f32 acc.

        The gfx1250 (CDNA, GFX12 programming model) fp16 WMMA atom is K=32. Per
        lane ``a`` and ``b`` are ``<16 x half>`` (16 K-elements, the K dimension
        split across the two lane-halves) and the accumulator ``c`` / result are
        ``<8 x float>`` (same 16x16 column-distributed layout as gfx12). Lowered
        via :meth:`rocke.core.isa.Gfx1250Backend.emit_wmma` to the 8-operand
        intrinsic ``llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16``. Thin
        wrapper over :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x32_f16", a, b, c)

    def wmma_gfx1250_f32_16x16x32_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) WMMA bf16 variant. Same ``<16 x half>``-style K=32
        fragment layout as :meth:`wmma_gfx1250_f32_16x16x32_f16` but with
        ``<16 x bfloat>`` operands passed directly to the intrinsic
        ``llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16`` (no i16 bitcast,
        unlike gfx11/gfx12). Thin wrapper over :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x32_bf16", a, b, c)

    def wmma_gfx1250_f32_16x16x64_fp8_fp8(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) FP8 WMMA: D[16x16] += A[16x64] * B[64x16], f32 acc.

        The gfx1250 low-bit WMMA atom is **K=64** (distinct from the gfx12
        16x16x16 FP8 form, which is not selectable on gfx1250). Per lane ``a``
        and ``b`` are 32 fp8 bytes carried as ``<8 x i32>`` and the accumulator
        ``c`` / result are ``<8 x float>``. Lowered through
        :meth:`rocke.core.isa.Gfx1250Backend.emit_wmma` to
        ``llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8.v8f32.v8i32``. Thin wrapper over
        :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x64_fp8_fp8", a, b, c)

    def wmma_gfx1250_f32_16x16x64_fp8_bf8(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) mixed FP8(A)/BF8(B) K=64 WMMA. Same ``<8 x i32>``
        fragment ABI as :meth:`wmma_gfx1250_f32_16x16x64_fp8_fp8`. Thin wrapper
        over :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x64_fp8_bf8", a, b, c)

    def wmma_gfx1250_f32_16x16x64_bf8_fp8(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) mixed BF8(A)/FP8(B) K=64 WMMA. Thin wrapper over
        :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x64_bf8_fp8", a, b, c)

    def wmma_gfx1250_f32_16x16x64_bf8_bf8(self, a: Value, b: Value, c: Value) -> Value:
        """gfx1250 (gfx1250) BF8 K=64 WMMA. Thin wrapper over :meth:`mma`."""
        return self.mma("wmma_gfx1250_f32_16x16x64_bf8_bf8", a, b, c)

    def mfma_f32_16x16x16_f16(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_16x16x16_f16", a, b, c)

    def mfma_f32_16x16x32_f16(self, a: Value, b: Value, c: Value) -> Value:
        """MFMA with K=32 per atom (gfx950 only).

        A and B per-lane operands are `<8 x half>` (vs `<4 x half>` for
        16x16x16); the accumulator stays `<4 x float>`. This halves the
        K-loop trip count for the same per-warp tile, and the wider
        operand load amortises the address arithmetic per MFMA.
        """
        return self.mma("mfma_f32_16x16x32_f16", a, b, c)

    def mfma_f32_16x16x16_bf16(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_16x16x16_bf16", a, b, c)

    def mfma_f32_16x16x32_bf16(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_16x16x32_bf16", a, b, c)

    def mfma_f32_16x16x32_fp8(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_16x16x32_fp8", a, b, c)

    def mfma_f32_16x16x32_bf8(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_16x16x32_bf8", a, b, c)

    def mfma_f32_32x32x16_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """gfx950 wider MFMA shape — 32x32 output × 16 K-step per atom.

        Per-lane operand layout:
          - A: ``<8 x bfloat>`` (32 rows × 16 K / 64 lanes = 8 cells)
          - B: ``<8 x bfloat>``
          - C/D: ``<16 x float>`` (32×32 / 64 lanes = 16 outputs per lane)

        The 16-output-per-lane accumulator is what makes Triton's
        long-prefill softmax pattern efficient: per-row max is reduced
        across 4 lanes' worth of in-lane values using chained ``v_max3``
        (15 of them fold 16 values down to 1 per row in 15 instructions),
        and then ONE ``permlane32_swap`` + ``v_max3`` combines the two
        32-lane halves. Total cross-lane traffic for a 64-lane row-reduce
        with this layout: **2 VALU ops + 1 permlane swap**, vs 64
        ``ds_swizzle``/``ds_bpermute`` ops with the 16x16x32 layout.

        Same FLOPs/cycle (1024 cycles per call either way) but half the
        instruction count vs 16x16x32, which (a) halves SIMD issue
        pressure, (b) keeps each lane's accumulator dense for in-lane
        reduce, (c) reduces total ds_read_b128 K-load count.
        """
        return self.mma("mfma_f32_32x32x16_bf16", a, b, c)

    def mfma_f32_32x32x8_f16(self, a: Value, b: Value, c: Value) -> Value:
        """The 32x32x8 f16 MFMA atom — the default warp-tile every CK
        Tile dispatcher config from `default_config.json` uses on wave64.

        Wave64 layout: A is `<4 x half>`, B is `<4 x half>` per lane,
        accumulator is `<16 x float>` per lane (32*32 = 1024 outputs /
        64 lanes). One MFMA per K-step produces 16 floats per lane that
        we then truncate to f16 for the GEMM epilogue.
        """
        return self.mma("mfma_f32_32x32x8_f16", a, b, c)

    def mfma_f32_32x32x8_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """The 32x32x8 bf16 MFMA atom (the ``.1k`` intrinsic) — CDNA3-legal.

        Unlike ``mfma_f32_32x32x16_bf16`` (CDNA4 / gfx950-only; the gfx942
        backend ``Cannot select`` it), the K=8 bf16 32x32 atom IS present on
        gfx942 (it lowers to ``llvm.amdgcn.mfma.f32.32x32x8bf16.1k`` ->
        ``v_mfma_f32_32x32x8_bf16``). It is the wide-fragment double-rate bf16
        path for gfx942 flash attention.

        Wave64 per-lane layout (identical C distribution to the f16 32x32x8 /
        32x32x16 atoms; only K-per-atom differs):
          - A: ``<4 x bfloat>`` (32 rows × 8 K / 64 lanes = 4 cells)
          - B: ``<4 x bfloat>``
          - C/D: ``<16 x float>`` (32×32 / 64 lanes = 16 outputs per lane)
        """
        return self.mma("mfma_f32_32x32x8_bf16", a, b, c)

    def mfma_f32_32x32x16_f16(self, a: Value, b: Value, c: Value) -> Value:
        """The 32x32x16 f16 MFMA atom (gfx950 only).

        Per lane: A `<8 x half>`, B `<8 x half>`, acc `<16 x float>`.
        Doubles K per atom over 32x32x8, halving the K-loop trip count
        for the same per-warp tile and the same accumulator footprint.
        """
        return self.mma("mfma_f32_32x32x16_f16", a, b, c)

    def mfma_f32_32x32x16_fp8(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_32x32x16_fp8", a, b, c)

    def mfma_f32_32x32x16_bf8(self, a: Value, b: Value, c: Value) -> Value:
        return self.mma("mfma_f32_32x32x16_bf8", a, b, c)

    def optimization_barrier(self, value: Value) -> Value:
        """Preserve a scalar value while hiding its definition from consumers.

        Use the returned value to prevent arithmetic contraction/reassociation
        across this dependency, e.g. ``fadd(optimization_barrier(fmul(a,b)),c)``.
        This preserves an intermediate rounding boundary; it does not disable
        optimization within the producer or consumer expression.

        Supports directly lowerable numeric scalars and i1 predicates. Packed
        FP4/FP6 and scale formats use their integer storage/carrier values.
        AMDGPU uses an empty
        tied-VGPR asm: no instruction is emitted by the barrier itself, but it
        can require register moves and prevent profitable instruction combines.
        It has no memory/thread ordering or side effects; unused results may
        be eliminated. Pointers and vectors are rejected; apply it to extracted
        vector elements when needed.
        """
        if value.type in (I1, I8, FP8E4M3, BF8E5M2):
            # Lane predicates and byte values cannot directly tie a VGPR.
            raw = value if value.type in (I1, I8) else self.bitcast(value, I8)
            wide = self.optimization_barrier(self.zext(raw, I32))
            narrow = self.trunc(wide, raw.type)
            return narrow if raw is value else self.bitcast(narrow, value.type)
        if value.type not in (I8, I16, I32, I64, BF16, F16, F32, FP8E4M3, BF8E5M2):
            raise ValueError(
                "optimization_barrier requires a directly lowerable scalar or i1"
            )
        return self.inline_asm("", "=v,0", [value], value.type, sideeffect=False)

    def inline_asm(
        self,
        template: str,
        constraints: str,
        operands: "Sequence[Value]" = (),
        result_type: Optional[Type] = None,
        *,
        sideeffect: bool = True,
        convergent: bool = False,
        result_name_hint: str = "asm",
    ) -> Optional[Value]:
        """General AMDGPU inline-asm IR op (ADDITIVE, golden-safe).

        Emits an LLVM ``call <ty> asm sideeffect[ convergent] "<template>",
        "<constraints>"(<typed operands>)`` at lowering time. This is the
        deterministic way to pin a machine instruction's operand register
        classes (e.g. force AGPR srcA/srcB on an MFMA via the ``a``
        constraint) which the typed intrinsics do not let us control.

        Args:
          template: the asm text with ``$0`` (output, if any) then ``$1..$N``
            inputs in the order they appear in ``operands`` (after the output).
          constraints: LLVM constraint string, e.g. ``"=v,0,a,a"``. AMDGPU
            letters: ``v``=VGPR, ``a``=AGPR, ``s``=SGPR in; ``=v``/``=a``/``=s``
            outputs; a digit (``0``) ties an input to that output.
          operands: the input Values, in constraint order (after the output).
          result_type: result Type, or ``None`` for a void asm.
          sideeffect: emit ``sideeffect`` (default True; prevents DCE/dup).
          convergent: also emit ``convergent`` (cannot be moved across waves).

        Returns the result Value, or ``None`` for a void asm.
        """
        rt = [result_type] if result_type is not None else []
        op = self._op(
            "tile.inline_asm",
            list(operands),
            rt,
            attrs={
                "template": str(template),
                "constraints": str(constraints),
                "sideeffect": bool(sideeffect),
                "convergent": bool(convergent),
            },
            result_name_hint=result_name_hint,
        )
        return op.result if result_type is not None else None

    def inline_asm_multi(
        self,
        template: str,
        constraints: str,
        operands: "Sequence[Value]" = (),
        *,
        result_types: "Sequence[Type]" = (),
        sideeffect: bool = True,
        convergent: bool = False,
        result_name_hint: str = "asm",
    ):
        """Multi-output AMDGPU inline-asm op (ADDITIVE, golden-safe).

        Same as :meth:`inline_asm` but for an asm with N (> 1) outputs, which
        LLVM models as a *literal struct* return (``{ <ty0>, <ty1>, ... }``)
        that the lowering unpacks with ``extractvalue`` (the precedent is
        :meth:`permlane32_swap`'s ``{ i32, i32 }`` asm). Returns a list of N
        result Values in declaration order. ``$0..$(N-1)`` are the outputs;
        inputs follow in ``operands`` order starting at ``$N``.

        Used by the nuclear clustered MFMA helper
        (:func:`helpers.asm.mfma_f8f6f4_agpr_cluster`) so a whole gate/up
        MFMA burst is one asm node (one schedule fence) rather than N.
        """
        rts = list(result_types)
        if len(rts) <= 1:
            r = self.inline_asm(
                template,
                constraints,
                operands,
                result_type=(rts[0] if rts else None),
                sideeffect=sideeffect,
                convergent=convergent,
                result_name_hint=result_name_hint,
            )
            return [r] if rts else []
        op = self._op(
            "tile.inline_asm",
            list(operands),
            rts,
            attrs={
                "template": str(template),
                "constraints": str(constraints),
                "sideeffect": bool(sideeffect),
                "convergent": bool(convergent),
            },
            result_name_hint=result_name_hint,
        )
        return list(op.results)

    def _gfx1250_scalar_control(self, mnemonic: str, imm: int) -> None:
        """Emit a gfx1250-only raw-u16 scalar control through ``tile.inline_asm``."""
        value = _check_u16(mnemonic, "imm", imm)
        self._op(
            "tile.inline_asm",
            attrs={
                "template": f"{mnemonic} {value}",
                "constraints": "",
                "sideeffect": True,
                "convergent": False,
                "required_arch": "gfx1250",
                "minimum_llvm_flavor": "llvm23",
            },
        )

    def s_delay_alu(self, imm: int) -> None:
        """Emit gfx1250 ``s_delay_alu`` with its raw unsigned 16-bit encoding."""
        self._gfx1250_scalar_control("s_delay_alu", imm)

    def s_wait_alu(self, imm: int) -> None:
        """Emit gfx1250 ``s_wait_alu`` with its raw unsigned 16-bit encoding."""
        self._gfx1250_scalar_control("s_wait_alu", imm)

    def s_clause(self, imm: int) -> None:
        """Emit gfx1250 ``s_clause`` with its raw unsigned 16-bit encoding."""
        self._gfx1250_scalar_control("s_clause", imm)

    def s_wait_xcnt(self, imm: int) -> None:
        """Emit gfx1250 ``s_wait_xcnt`` with its raw unsigned 16-bit encoding."""
        self._gfx1250_scalar_control("s_wait_xcnt", imm)

    def mfma_scale_f32_16x16x128_f8f6f4(
        self,
        a: Value,
        b: Value,
        c: Value,
        a_scale: Value,
        b_scale: Value,
        *,
        a_format: str = "fp8e4m3",
        b_format: str = "fp8e4m3",
    ) -> Value:
        """gfx950 16x16x128 MFMA with in-instruction E8M0 scales (the MX op).

        The instruction multiplies by ``2^(e - 127)`` for each scale byte ``e``.
        The value ``e = 0`` gives ``2^-127``, not 1.0. If both scales are
        literal 0, the backend selects the unscaled instruction instead.

        ``a_format`` and ``b_format`` name the data type of A and B: ``fp8e4m3``,
        ``bf8e5m2``, ``fp6e2m3``, ``fp6e3m2`` or ``fp4e2m1``. They set the
        ``cbsz`` and ``blgp`` format selectors.

        **A and B must use the same format in this version.** A call with
        different values raises ``ValueError``. The signature already has both
        arguments, so a later change can allow mixed formats without changing it.

        ``a`` and ``b`` hold 256 bits per lane for every format (an ``<8 x i32>``
        or any type of that width). fp8 and bf8 data fill all 8 dwords. fp6 data
        fills the low 6 dwords and fp4 data the low 4. The instruction ignores
        the remaining dwords. Any other width raises ``ValueError``. ``a_scale``
        and ``b_scale`` are i32 values. The result is ``<4 x float>``.

        For 32x32x64 with independently selected A/B formats and K32 E8M0
        scales, resolve a ``mfma_scaled`` catalog atom and call ``mma``
        with that atom and both scales. See ``reference/mma_metadata.md``.
        """
        attrs = self._f8f6f4_16x16x128_attrs(a, b, a_format, b_format)
        return self.mma(
            "mfma_scale_f32_16x16x128_f8f6f4", a, b, c, a_scale, b_scale, attrs=attrs
        )

    def mfma_f32_16x16x128_fp4fp6fp8(
        self,
        a: Value,
        b: Value,
        c: Value,
        *,
        a_format: str = "fp8e4m3",
        b_format: str = "fp8e4m3",
    ) -> Value:
        """gfx950 unscaled 16x16x128 MFMA for fp8, bf8, fp6 and fp4.

        The instruction applies no scale. The lowering passes literal 0 for both
        scale operands of ``llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4``, and
        the backend then selects the unscaled instruction
        ``v_mfma_f32_16x16x128_f8f6f4``. The op always passes the literal. A
        loaded or computed 0 would mean the factor ``2^-127``, so use
        :meth:`mfma_scale_f32_16x16x128_f8f6f4` when the scale is not a literal.

        ``a_format`` and ``b_format`` name the data type of A and B: ``fp8e4m3``,
        ``bf8e5m2``, ``fp6e2m3``, ``fp6e3m2`` or ``fp4e2m1``. They set the
        ``cbsz`` and ``blgp`` format selectors.

        **A and B must use the same format in this version.** A call with
        different values raises ``ValueError``. The signature already has both
        arguments, so a later change can allow mixed formats without changing it.

        ``a`` and ``b`` hold 256 bits per lane for every format (an ``<8 x i32>``
        or any type of that width). fp8 and bf8 data fill all 8 dwords. fp6 data
        fills the low 6 dwords and fp4 data the low 4. The instruction ignores
        the remaining dwords. Any other width raises ``ValueError``. The result
        is ``<4 x float>``.
        """
        attrs = self._f8f6f4_16x16x128_attrs(a, b, a_format, b_format)
        return self.mma("mfma_f32_16x16x128_fp4fp6fp8", a, b, c, attrs=attrs)

    def _f8f6f4_16x16x128_attrs(
        self, a: Value, b: Value, a_format: str, b_format: str
    ) -> dict[str, Any]:
        """Check the formats and operand widths; return the op attributes.

        The attributes are empty for the default formats, so existing serialized
        IR does not change.
        """
        from .arch.mfma_scale import (
            DEFAULT_MATRIX_FORMAT,
            f8f6f4_16x16x128_operand_error,
            f8f6f4_16x16x128_selectors,
        )

        f8f6f4_16x16x128_selectors(a_format, b_format)
        error = f8f6f4_16x16x128_operand_error(a, b)
        if error:
            raise ValueError(error)
        if a_format == DEFAULT_MATRIX_FORMAT and b_format == DEFAULT_MATRIX_FORMAT:
            return {}
        return {"a_format": a_format, "b_format": b_format}

    def register_p_from_qk_c(self, qk_c: Value, target_dtype: Type) -> Value:
        """Lane-XOR + bit-transpose to convert a `<16 x f32>` QK-MFMA
        accumulator into a `<8 x dtype>` PV-MFMA A-vector (P13).

        The historical implementation lives inline in
        ``attention_tiled_2d.py:_permute_p_c_to_a16 / _pack_p_a16 /
        _pack_p_a32`` (L1020-1078 of phase-0). This IR-level primitive
        wraps the lane-XOR + bit-transpose sequence so the
        ``use_register_pv`` path can be enabled by default and the
        per-element P_LDS publish is dropped from the kernel body.

        Reference: CK Tile ``block_fmha_fwd_v3_pipeline.hpp:471-479,
        700-734`` and ``MakePRegTileDistribution`` at
        ``block_fmha_fwd_v3_pipeline_default_policy.hpp:178-186``.
        """
        if target_dtype.name not in ("f16", "bf16"):
            raise ValueError(
                f"register_p_from_qk_c target must be f16/bf16, got {target_dtype.name}"
            )
        return self._op(
            "tile.register_p_from_qk_c",
            [qk_c],
            [VectorType(target_dtype, 8)],
            attrs={"target_dtype": target_dtype.name},
            result_name_hint="pa",
        ).result

    def smem_store_distributed(
        self,
        smem: Value,
        layout_attrs: dict[str, Any],
        values: Value,
    ) -> None:
        """CShuffle-style distributed LDS store (P42).

        Takes a per-lane ``<c_per_lane x dtype>`` accumulator and an
        ``LdsLayout.cshuffle`` descriptor (passed via ``layout_attrs``)
        and writes the lane's slice of the warp tile to LDS in one
        ``ds_write_b<N>``-shaped op. Replaces the per-element
        ``smem_store(..., n=1)`` chain (~64 per-element ops per warp
        tile) in the cshuffle epilogue.

        Reference: CK Tile ``cshuffle_epilogue.hpp:316-384, 661-759``.
        """
        return self._op(
            "tile.smem_store_distributed",
            [smem, values],
            attrs=dict(layout_attrs),
        )

    def cooperative_global_store(
        self,
        ptr: Value,
        addrs: Value,
        values: Value,
    ) -> None:
        """Cooperative global store with per-lane address (P14).

        Takes a per-lane vector of f32 values + a matching per-lane
        vector of i32 addresses. Issues the per-lane stores while
        letting the AMDGPU backend coalesce adjacent lanes into one
        global_store_dwordxN transaction. Replaces the per-lane
        ``global_store(workspace_acc, …)`` chain in
        ``attention_tiled_3d.py:854``.
        """
        return self._op(
            "memref.cooperative_global_store",
            [ptr, addrs, values],
            attrs={
                "vec": (
                    int(values.type.count) if isinstance(values.type, VectorType) else 1
                )
            },
        )

    def mfma_f32_4x4x4_f16(self, a: Value, b: Value, c: Value) -> Value:
        """The 4x4x4 f16 MFMA atom — 16 independent 4x4 matmuls per wave.

        Per lane on wave64: A `<4 x half>`, B `<4 x half>`, acc
        `<4 x float>`. The single MFMA emits 16 independent 4x4
        matrix products in one go, indexed by `batch = lane / 4`.
        This is what our small-channel direct-conv kernel uses: treat
        `batch` as a group-in-workgroup index and run 16 independent
        4-channel convolution groups inside one wave.

        Lowers to `@llvm.amdgcn.mfma.f32.4x4x4f16` (3 immarg).
        """
        return self.mma("mfma_f32_4x4x4_f16", a, b, c)

    def mfma_f32_4x4x4_bf16(self, a: Value, b: Value, c: Value) -> Value:
        """The 4x4x4 bf16 MFMA atom — 16 independent 4x4 matmuls per wave.

        Same lane layout as :meth:`mfma_f32_4x4x4_f16` (per lane on wave64:
        A `<4 x bfloat>`, B `<4 x bfloat>`, acc `<4 x float>`; `batch =
        lane / 4`), with bf16 operands. Lowers through the CDNA2+ `_1k`
        variant `@llvm.amdgcn.mfma.f32.4x4x4bf16.1k`: the operands are
        bitcast `<4 x bfloat>` -> `<4 x i16>` first, exactly like
        :meth:`mfma_f32_16x16x16_bf16`. Selectable on gfx942 and gfx950.
        """
        return self.mma("mfma_f32_4x4x4_bf16", a, b, c)

    # ----- vector type casts (for packed buffer-load + LDS reads) -----

    def vec_bitcast(self, v: Value, target: Type) -> Value:
        """Bitcast a vector value to a target vector type of equal size.

        Used to flip between `<N x i32>` (the result of
        `buffer_load_dwordxN`) and `<2N x f16>` (the form the MFMA wants),
        or `<N x i32>` (raw 32-bit dwords) and `<N x float>`. The LLVM
        lowering emits an `addrspacecast`-less `bitcast`; the gfx
        backend folds it away. A target of a different bit width raises.
        """
        _check_bitcast_width(
            "vec_bitcast", v.type, target, "slice or concatenate the vector first"
        )
        return self._op(
            "vector.bitcast",
            [v],
            [target],
            attrs={"target": target.name},
            result_name_hint="bc",
        ).result

    # ----- uniform / wave-scalar helpers -----

    def readfirstlane(self, v: Value) -> Value:
        """`@llvm.amdgcn.readfirstlane(v)` — make `v` scalar (SGPR) by
        broadcasting lane 0's value across the whole wave.

        Use when computing an address that *is* the same across the
        wave (e.g. the LDS base byte offset for the current wave when
        issuing `raw_ptr_buffer_load_lds`). Without this the compiler
        may keep the address in VGPRs and refuse to emit the scalar
        form of the LDS instruction.
        """
        return self._op(
            "tile.readfirstlane",
            [v],
            [v.type],
            result_name_hint="ufm",
        ).result

    def pin_sgpr(self, v: Value) -> Value:
        """No-op asm constraint that forces ``v`` to stay in an SGPR
        across uses.

        Emits the AMDGPU idiom ``asm volatile("" : "+s"(x))`` —
        without it the register allocator may copy a value produced
        by :meth:`readfirstlane` back into a VGPR before re-using it
        across many uses (e.g. an SGPR LDS-base cursor that we bump
        with ``s_add_u32`` across an unrolled K-loop). Pinning saves
        both the round-trip ``v_readfirstlane_b32`` and the VGPR
        pressure on the LDS-base.

        Typical usage::

        lds_base = b.pin_sgpr(b.readfirstlane(b.cast_i32(addr)))
        # ... subsequent uses of lds_base land in SGPR-only paths ...
        """
        return self._op(
            "tile.pin_sgpr",
            [v],
            [v.type],
            result_name_hint="sgpr",
        ).result

    def to_sgpr_u32(self, v: Value) -> Value:
        """Convenience: ``pin_sgpr(readfirstlane(v))``.

        The canonical AMDGPU "lift this value into scalar registers"
        pattern. Use whenever you have a wave-uniform i32 (an LDS
        base, a global byte offset, a tile coord) that you want to
        keep in scalar registers across many uses.
        """
        return self.pin_sgpr(self.readfirstlane(v))

    def wave_all(self, predicate: Value) -> Value:
        """Wave-wide AND vote: ``__all_sync``-style ``i32`` result.

        Returns a wave-uniform i32 that is 1 iff *every* lane's
        ``predicate`` was non-zero, 0 otherwise. Lowered to
        ``@llvm.amdgcn.ballot.i64`` compared against the full-wave mask
        (``-1`` on wave64, ``0xffffffff`` on wave32) — no ds_bpermute,
        no LDS round-trip.

        Precondition: every lane of the wave is active (full EXEC). Unlike
        HIP's ``__all``, which counts only active lanes, this returns 0
        under partial EXEC (a divergent region or a sub-wave workgroup).

        Pairs naturally with adaptive online-softmax rescaling: when
        ``wave_all(max_diff < THRESHOLD)`` is 1, the workgroup can skip
        the rescale path entirely.
        """
        return self._op(
            "tile.wave_all",
            [predicate],
            [I32],
            result_name_hint="wave_all",
        ).result

    def wave_any(self, predicate: Value) -> Value:
        """Wave-wide OR vote: 1 iff *any* lane's predicate is non-zero.

        Lowered to a wave ballot + non-zero check. Useful for early
        bailout — e.g. "are any cells of this attention row finite?".
        """
        return self._op(
            "tile.wave_any",
            [predicate],
            [I32],
            result_name_hint="wave_any",
        ).result

    def wave_ballot(self, predicate: Value) -> Value:
        """Wave-wide ballot: returns a 64-bit mask of which lanes
        satisfied the predicate.

        Lowered to ``@llvm.amdgcn.ballot.i64`` (the mask has only the low
        ``wave_size`` bits set on wave32). For boolean reductions prefer the
        higher-level :meth:`wave_all` / :meth:`wave_any` which avoid
        forcing the mask materialisation on the consumer side.
        """
        return self._op(
            "tile.wave_ballot",
            [predicate],
            [I64],
            result_name_hint="ballot",
        ).result

    def ds_bpermute(self, addr: Value, data: Value) -> Value:
        """`__builtin_amdgcn_ds_bpermute(addr, data)` — wave64 cross-lane
        broadcast permute, using LDS as the shuffle vehicle.

        `addr` is a per-lane 32-bit value where bits [7:2] index the source
        lane (i.e. each lane reads from `lane = addr >> 2`); high bits are
        ignored. `data` is the per-lane 32-bit payload to broadcast.

        CK Tile's `warp_shuffle_*` helpers wrap this primitive
        (see `core/arch/utility.hpp::warp_shuffle_down`/`warp_shuffle`).
        We expose it directly because the kernel author already knows the
        target lane and the bit-cast of `data`.

        Both `addr` and `data` must be `i32`. For non-i32 payloads, callers
        should bitcast first.

        **Performance note (gfx950).** For wave64 XOR butterflies within
        each 16-lane row-group (the standard MFMA-16x16x32 softmax
        reduction pattern), prefer :meth:`ds_swizzle_xor` which uses the
        FFT-mode swizzle and is one LDS instruction vs ds_bpermute's
        2 instructions (vgpr address compute + ds_bpermute). On the
        long-prefill ``bf16 n=16 q=1000 k=1050`` workload, ds_swizzle
        cuts the inner-loop ds-unit ops from 64 to 16.
        """
        if addr.type.name != "i32" or data.type.name != "i32":
            raise ValueError("ds_bpermute requires i32 addr + i32 data")
        return self._op(
            "tile.ds_bpermute",
            [addr, data],
            [I32],
            result_name_hint="bp",
        ).result

    def ds_swizzle_xor(self, data: Value, xor_mask: int) -> Value:
        """`__builtin_amdgcn_ds_swizzle(data, offset)` — wave-internal lane
        permutation in a single LDS instruction.

        Performs the cross-lane XOR-mask permutation: lane ``L`` reads from
        lane ``(L & 0x1F) ^ xor_mask`` within its 32-lane half (lanes 0-31
        permute independently from lanes 32-63 — wave64 ds_swizzle is
        "intra-32-lane" by design). For our attention kernel this is
        always called inside a single MFMA row-group of 16 lanes which is
        a subset of one 32-lane half, so the intra-half constraint is
        always satisfied.

        Compared to ``ds_bpermute``:
          - **1 LDS instruction** (vs 2: vgpr-addr-compute + ds_bpermute)
          - **No VGPR pressure** for an address vector
          - **Encoded mask** in the immediate offset (vs runtime addr)

        This is the gfx950-friendly equivalent of RDNA's ``v_permlanex16``
        XMASK DPP mode (which is RDNA-only — gfx950 rejects the encoding,
        verified empirically on gfx950). The data sheet calls the
        encoding "FFT mode": ``offset = 0x8000 | (0x1F << 10) | xor_mask``
        which selects ``and_mask=0x1F or_mask=0 xor_mask=k`` —
        ``lane_dst = (lane_src & 0x1F) | 0 ^ k`` = ``lane_src ^ k`` modulo
        32-lane half.

        ``xor_mask`` must be in 1..31. For wider XOR masks that need to
        cross the 32-lane boundary, use ``permlane32_swap`` (only valid
        for full-half exchange, mask=32).
        """
        if data.type.name != "i32":
            raise ValueError("ds_swizzle_xor requires i32 data")
        if not (1 <= xor_mask <= 31):
            raise ValueError(
                f"ds_swizzle_xor xor_mask must be 1..31 (intra-32-lane), got {xor_mask}"
            )
        return self._op(
            "tile.ds_swizzle_xor",
            [data],
            [I32],
            attrs={"xor_mask": int(xor_mask)},
            result_name_hint="sw",
        ).result

    def ds_swizzle(self, data: Value, offset: int) -> Value:
        """``llvm.amdgcn.ds.swizzle`` with a raw offset immediate.

        For XOR-butterfly softmax reductions prefer :meth:`ds_swizzle_xor`,
        which encodes the SWAP-mode offset. This primitive exposes the full
        ``ds_swizzle_b32`` immediate space for future relayout kernels.
        """
        if data.type.name != "i32":
            raise ValueError("ds_swizzle requires i32 data")
        return self._op(
            "tile.ds_swizzle",
            [data],
            [I32],
            attrs={"offset": int(offset) & 0xFFFFFFFF},
            result_name_hint="dssw",
        ).result

    def mov_dpp8(self, data: Value, sel: int) -> Value:
        """``llvm.amdgcn.mov.dpp8`` — 8-lane DPP gather within a row.

        ``sel`` is a 24-bit lane-select immediate (high 8 bits must be zero).
        Supports ``i32`` and ``f32`` operands.
        """
        if data.type.name not in ("i32", "f32"):
            raise ValueError("mov_dpp8 requires i32 or f32 data")
        if not (0 <= int(sel) <= 0xFFFFFF):
            raise ValueError(f"mov_dpp8 sel must fit in 24 bits, got {sel}")
        return self._op(
            "tile.mov_dpp8",
            [data],
            [data.type],
            attrs={"sel": int(sel) & 0xFFFFFF},
            result_name_hint="dpp8",
        ).result

    def wave_reduce(
        self,
        v: Value,
        reduce_op: str,
        *,
        strategy: int = 0,
    ) -> Value:
        """``llvm.amdgcn.wave.reduce.*`` — single-instruction wave reduction.

        ``reduce_op`` is one of ``fmax``, ``fadd``, ``add``, ``max``, ``min``
        (typed by ``v``: ``f32`` for float ops, ``i32`` for integer ops).
        ``strategy`` selects the lowering path (0=default, 1=iterative, 2=DPP).
        """
        ty = v.type.name
        allowed = {
            "f32": ("fmax", "fadd"),
            "i32": ("add", "max", "min"),
        }
        if ty not in allowed or reduce_op not in allowed[ty]:
            raise ValueError(
                f"wave_reduce unsupported pair reduce_op={reduce_op!r} type={ty!r}"
            )
        return self._op(
            "tile.wave_reduce",
            [v],
            [v.type],
            attrs={"reduce_op": reduce_op, "strategy": int(strategy)},
            result_name_hint="wred",
        ).result

    def readlane(self, v: Value, lane: Value) -> Value:
        """``llvm.amdgcn.readlane`` — read ``lane``'s value (uniform lane index)."""
        if v.type.name not in ("i32", "f32"):
            raise ValueError("readlane supports i32 or f32")
        if lane.type.name != "i32":
            raise ValueError("readlane lane index must be i32")
        return self._op(
            "tile.readlane",
            [v, lane],
            [v.type],
            result_name_hint="rlane",
        ).result

    def writelane(self, uniform_val: Value, lane: Value, passthrough: Value) -> Value:
        """``llvm.amdgcn.writelane`` — write ``uniform_val`` into ``lane``.

        ``uniform_val`` and ``lane`` must be uniform across the wave; other
        lanes receive ``passthrough``.
        """
        if uniform_val.type.name not in ("i32", "f32"):
            raise ValueError("writelane supports i32 or f32")
        if passthrough.type != uniform_val.type:
            raise ValueError("writelane passthrough must match uniform_val type")
        if lane.type.name != "i32":
            raise ValueError("writelane lane index must be i32")
        return self._op(
            "tile.writelane",
            [uniform_val, lane, passthrough],
            [uniform_val.type],
            result_name_hint="wlane",
        ).result

    def permlane16(
        self,
        old: Value,
        src0: Value,
        src1: Value,
        src2: Value,
        *,
        fi: bool = False,
        bound_ctrl: bool = False,
    ) -> Value:
        """``llvm.amdgcn.permlane16`` — gfx10+ 16-lane permute network."""
        for op in (old, src0, src1, src2):
            if op.type.name != "i32":
                raise ValueError("permlane16 requires i32 operands")
        return self._op(
            "tile.permlane16",
            [old, src0, src1, src2],
            [I32],
            attrs={"fi": bool(fi), "bound_ctrl": bool(bound_ctrl)},
            result_name_hint="pl16",
        ).result

    def permlane64(self, src: Value) -> Value:
        """``llvm.amdgcn.permlane64`` — gfx11 wave64 half-lane relayout."""
        if src.type.name != "i32":
            raise ValueError("permlane64 requires i32 operand")
        return self._op(
            "tile.permlane64",
            [src],
            [I32],
            result_name_hint="pl64",
        ).result

    def alignbyte(self, a: Value, b: Value, shift: Value) -> Value:
        """``llvm.amdgcn.alignbyte`` — byte-align/shift two i32 sources."""
        for op in (a, b, shift):
            if op.type.name != "i32":
                raise ValueError("alignbyte requires i32 operands")
        return self._op(
            "tile.alignbyte",
            [a, b, shift],
            [I32],
            result_name_hint="algn",
        ).result

    def s_wqm(self, mask: Value) -> Value:
        """``llvm.amdgcn.s.wqm`` — whole-quad-mode bitmask (uniform input)."""
        if mask.type.name not in ("i32", "i64"):
            raise ValueError("s_wqm requires i32 or i64 mask")
        return self._op(
            "tile.s_wqm",
            [mask],
            [mask.type],
            result_name_hint="wqm",
        ).result

    def av_load_b128(self, ptr: Value) -> Value:
        """``llvm.amdgcn.av.load.b128`` — agent-scope 128-bit vector load."""
        return self._op(
            "tile.av_load_b128",
            [ptr],
            [VectorType(I32, 4)],
            result_name_hint="avld",
        ).result

    def av_store_b128(self, ptr: Value, data: Value) -> None:
        """``llvm.amdgcn.av.store.b128`` — agent-scope 128-bit vector store."""
        if (
            not isinstance(data.type, VectorType)
            or data.type.count != 4
            or data.type.elem != I32
        ):
            raise ValueError("av_store_b128 requires <4 x i32> data")
        self._op("tile.av_store_b128", [ptr, data])

    def s_alloc_vgpr(self, count: int) -> Value:
        """``llvm.amdgcn.s.alloc.vgpr`` — dynamic VGPR allocation (gfx12+)."""
        if count <= 0:
            raise ValueError("s_alloc_vgpr count must be positive")
        return self._op(
            "tile.s_alloc_vgpr",
            [],
            [I32],
            attrs={"count": int(count)},
            result_name_hint="valloc",
        ).result

    def asyncmark(self) -> None:
        """``llvm.amdgcn.asyncmark`` — tag a point in the async LDS stream."""
        self._op("tile.asyncmark")

    def wait_asyncmark(self, n: int = 0) -> None:
        """``llvm.amdgcn.wait.asyncmark`` — wait for the Nth prior asyncmark."""
        self._op(
            "tile.wait_asyncmark",
            attrs={"n": _check_u16("wait_asyncmark", "n", n)},
        )

    def s_wait_event(self, imm: int = 0) -> None:
        """``llvm.amdgcn.s.wait.event`` — block on an export/event bitmask."""
        self._op(
            "tile.s_wait_event",
            attrs={"imm": _check_u16("s_wait_event", "imm", imm)},
        )

    def s_prefetch_inst(self, ptr: Value, length: Value) -> None:
        """``llvm.amdgcn.s.prefetch.inst`` — instruction-cache prefetch."""
        self._op("tile.s_prefetch_inst", [ptr, length])

    # ----- gfx1250 data prefetch -----
    #
    # All of these are hints: they must never change a kernel's results, only
    # when data arrives. Lowering requires a target with
    # memory.has_scalar_data_prefetch (``s_*prefetch_data``) or
    # memory.has_global_prefetch (``global``/``flat_prefetch``) and the llvm23
    # flavor.

    def s_setreg(self, simm16: int, value: Value) -> None:
        """``llvm.amdgcn.s.setreg`` — write ``value`` into a hardware-register field.

        ``simm16`` selects the register field; build it with :func:`hwreg`.
        Field layouts differ between target families, so lowering requires
        target_family gfx12_cdna.
        """
        simm16 = _check_u16("s_setreg", "simm16", simm16)
        self._check_i32_value("s_setreg", "value", value)
        self._op("tile.s_setreg", [value], attrs={"simm16": simm16})

    def enable_scalar_prefetch(self) -> None:
        """Set the ``MODE`` bit that lets ``s_prefetch_data`` issue on gfx1250.

        Scalar data prefetches are dropped until this bit is set; see
        :data:`MODE_SCALAR_PREFETCH_EN_BIT`. This only sets the bit; it does not
        add the ``s_wait_xcnt 0`` each prefetch needs (see :meth:`s_prefetch_data`).
        """
        self.s_setreg(
            hwreg(HW_REG_MODE, MODE_SCALAR_PREFETCH_EN_BIT, 1), self.const_i32(1)
        )

    def s_prefetch_data(self, ptr: Value, length: Value) -> None:
        """``llvm.amdgcn.s.prefetch.data`` — scalar data-cache prefetch.

        ``ptr`` is a flat, global, or constant pointer and must be wave-uniform:
        the instruction reads it from an SGPR pair. ``length`` is an i32 with
        value 0–31, encoding 1–32 chunks of 128 bytes (i.e., ``chunks - 1``).
        The address is rounded down to 128-byte alignment by the hardware, so
        an unaligned start needs one extra chunk to reach its last byte.
        Pass ``min(31, ceil((ptr % 128 + bytes) / 128) - 1)``; see
        ``block_scaled_gemm`` for a worked example.

        This is the raw instruction. The CDNA5 ISA requires ``s_wait_xcnt 0``
        before a scalar prefetch, and the op does not emit it; the caller must
        call :meth:`s_wait_xcnt` first. It also needs
        :meth:`enable_scalar_prefetch` earlier in the kernel.
        """
        if not isinstance(ptr.type, PtrType):
            raise TypeError(f"s_prefetch_data ptr must be a pointer, got {ptr.type}")
        self._check_i32_value("s_prefetch_data", "length", length)
        self._op("tile.s_prefetch_data", [ptr, length])

    def s_buffer_prefetch_data(
        self, rsrc: Value, length: Value, *, offset: int = 0
    ) -> None:
        """``llvm.amdgcn.s.buffer.prefetch.data`` — scalar prefetch through a buffer.

        ``rsrc`` comes from :meth:`buffer_rsrc`; ``offset`` is an immediate
        byte offset and ``length`` an i32 encoded as in :meth:`s_prefetch_data`
        (``chunks - 1``), with the same ``s_wait_xcnt 0`` prerequisite.
        """
        ty = rsrc.type
        if not isinstance(ty, VectorType) or ty.elem is not I32 or ty.count != 4:
            raise TypeError(
                f"s_buffer_prefetch_data rsrc must come from buffer_rsrc, got {ty}"
            )
        self._check_i32_value("s_buffer_prefetch_data", "length", length)
        self._op(
            "tile.s_buffer_prefetch_data",
            [rsrc, length],
            attrs={"offset": _check_i32("s_buffer_prefetch_data", "offset", offset)},
        )

    def global_prefetch(self, ptr: Value, *, cachepolicy: int = 0) -> None:
        """``llvm.amdgcn.global.prefetch`` — per-lane prefetch of a global address."""
        if not isinstance(ptr.type, PtrType) or ptr.type.space != "global":
            raise TypeError(
                f"global_prefetch ptr must be a global pointer, got {ptr.type}"
            )
        self._op(
            "tile.global_prefetch",
            [ptr],
            attrs={"cachepolicy": _check_cachepolicy("global_prefetch", cachepolicy)},
        )

    def flat_prefetch(self, ptr: Value, *, cachepolicy: int = 0) -> None:
        """``llvm.amdgcn.flat.prefetch`` — per-lane prefetch of a flat address.

        rocKE has no ``flat`` address space: the spaces that lower to a bare
        ``ptr`` (``shared``, ``private``) are the flat ones. Global pointers
        belong to :meth:`global_prefetch`.
        """
        if not isinstance(ptr.type, PtrType) or ptr.type.space in (
            "global",
            "constant",
            "lds",
        ):
            raise TypeError(f"flat_prefetch ptr must be a flat pointer, got {ptr.type}")
        self._op(
            "tile.flat_prefetch",
            [ptr],
            attrs={"cachepolicy": _check_cachepolicy("flat_prefetch", cachepolicy)},
        )

    def buffer_load_lds_async(
        self,
        rsrc: Value,
        lds_ptr: Value,
        voffset: Value,
        soffset: Value,
        dwords: int,
        coherency: int = 0,
    ) -> None:
        """LLVM 23 async-marker variant of :meth:`async_buffer_load_lds`."""
        if dwords not in (1, 3, 4):
            raise ValueError(
                f"buffer_load_lds_async dwords must be 1, 3, or 4 (got {dwords})"
            )
        if coherency not in (0, 1, 2, 3):
            raise ValueError(f"coherency must be 0..3 (got {coherency})")
        self._op(
            "tile.buffer_load_lds_async",
            [rsrc, lds_ptr, voffset, soffset],
            attrs={"dwords": int(dwords), "aux": int(coherency)},
        )

    def mov_dpp(
        self,
        data: Value,
        *,
        row_shr: Optional[int] = None,
        row_shl: Optional[int] = None,
        bound_ctrl: bool = False,
    ) -> Value:
        """``v_mov_b32_dpp`` row-shift primitive (gfx9+).

        ``row_shr={1,2,4,8,15}`` shifts each lane's value RIGHT inside
        its 16-lane row-group (lanes 0..15, 16..31, …). ``row_shl`` is
        the symmetric LEFT shift. ``bound_ctrl=True`` zero-fills lanes
        that would shift in from outside the row-group (default: passes
        the consumer's old VGPR through).

        Cycle cost on AMDGPU is ~1 (vs ~3 for ``ds_bpermute``); used by
        AITER / CK Tile cumsum + warp-XOR scan kernels for the inner
        row-shift stage. Currently only one of ``row_shr`` / ``row_shl``
        may be set per call.
        """
        if (row_shr is None) == (row_shl is None):
            raise ValueError(
                "mov_dpp requires exactly one of row_shr / row_shl to be set"
            )
        if row_shr is not None and row_shr not in (1, 2, 4, 8, 15):
            raise ValueError(
                f"mov_dpp row_shr must be in {{1,2,4,8,15}}, got {row_shr}"
            )
        if row_shl is not None and row_shl not in (1, 2, 4, 8, 15):
            raise ValueError(
                f"mov_dpp row_shl must be in {{1,2,4,8,15}}, got {row_shl}"
            )
        if data.type.name != "i32":
            raise ValueError("mov_dpp requires i32 data")
        attrs = {"bound_ctrl": bool(bound_ctrl)}
        if row_shr is not None:
            attrs["row_shr"] = int(row_shr)
        else:
            attrs["row_shl"] = int(row_shl)
        return self._op(
            "tile.mov_dpp",
            [data],
            [I32],
            attrs=attrs,
            result_name_hint="dpp",
        ).result

    def dpp_xor(self, data: Value, xor_mask: int) -> Value:
        """Cross-lane XOR permute within each 16-lane DPP row, on the
        **VALU** (NOT the LDS port). Low-level op behind
        :meth:`warp_shuffle_xor_dpp`; kernels should call that.

        Lane ``L`` reads ``data`` from lane ``(L & ~0xF) | ((L & 0xF) ^
        xor_mask)`` — i.e. an XOR butterfly *within* each 16-lane DPP row.
        ``xor_mask`` must be an ``int`` in 1..15 so the partner stays in the
        same row. Data must be ``i32``.

        The IR op ``tile.dpp_xor`` carries only the mask; the lowerer picks
        the DPP control word for the target (:func:`dpp_xor_ctrl`), always
        through ``llvm.amdgcn.update.dpp.i32`` with row/bank masks ``15, 15``
        and ``bound_ctrl`` set:

        * targets with ``row_xmask`` (gfx11, gfx12, gfx1250): ``0x160 |
          mask`` (the AMDGPU ``DPP_ROW_XMASK`` encoding), for every mask;
        * gfx9 CDNA (gfx90a, gfx942, gfx950), which has no ``row_xmask``:
          1, 2, 3 -> ``quad_perm``; 7 -> ``row_half_mirror``; 8 ->
          ``row_ror:8``; 15 -> ``row_mirror``. Each is exactly XOR with that
          mask. Any other mask fails to lower with a ``ValueError``; use
          :meth:`warp_shuffle_xor` (``ds_swizzle``) for it.

        ``ds_swizzle`` is an LDS-bus op that costs ``lgkmcnt`` and
        serialises on the LDS port; DPP runs in the VALU pipeline."""
        if data.type.name != "i32":
            raise ValueError("dpp_xor requires i32 data")
        if type(xor_mask) is not int:
            raise TypeError(f"dpp_xor xor_mask must be an int, got {xor_mask!r}")
        if not (1 <= xor_mask <= 15):
            raise ValueError(
                f"dpp_xor xor_mask must be 1..15 (intra-16-lane row), got {xor_mask}"
            )
        return self._op(
            "tile.dpp_xor",
            [data],
            [I32],
            attrs={"xor_mask": int(xor_mask)},
            result_name_hint="dppx",
        ).result

    def quad_perm(self, data: Value, perm) -> Value:
        """Intra-quad ``v_mov_b32_dpp`` permutation on the VALU.

        Lane ``4q + i`` reads ``data`` from lane ``4q + perm[i]``.
        ``perm`` is encoded in the low eight bits of the DPP control word.

        **Wave size.** The mapping is wave-size-independent: the same
        control word applies within every four-lane group, and four
        divides both 32 and 64, so a lane never addresses outside its own
        quad. Wave size changes only the *number* of quads (8 in wave32,
        16 in wave64), never the permutation a quad performs. Contrast
        :meth:`warp_shuffle_xor`, whose ``lane_xor = 32`` partner is a
        real lane in wave64 and does not exist in wave32.

        That is a property of the quad, not a claim about every target:
        the op still requires DPP-capable hardware. Base-DPP
        ``quad_perm`` is available on CDNA, where ``row_xmask`` is not.

        The op carries no lane targeting -- the control word is broadcast
        to every quad in the wave, with row and bank masks fixed at
        ``15, 15`` (all enabled) by the lowerers. Selecting a subset of
        quads is the caller's job.
        """
        perm = list(perm)
        if len(perm) != 4 or any(not (0 <= p <= 3) for p in perm):
            raise ValueError(f"quad_perm perm must be 4 values in 0..3, got {perm}")
        if data.type.name != "i32":
            raise ValueError("quad_perm requires i32 data")
        ctrl = perm[0] | (perm[1] << 2) | (perm[2] << 4) | (perm[3] << 6)
        return self._op(
            "tile.quad_perm",
            [data],
            [I32],
            attrs={"ctrl": int(ctrl)},
            result_name_hint="qperm",
        ).result

    def warp_shuffle_xor_quad(self, v: Value, xor_mask: int) -> Value:
        """XOR shuffle within a four-lane quad.

        Masks 1 and 2 stay inside the quad and use :meth:`quad_perm`. For
        other masks use :meth:`warp_shuffle_xor_dpp` (VALU) or
        :meth:`warp_shuffle_xor` (``ds_swizzle``).
        """
        if xor_mask == 1:
            perm = [1, 0, 3, 2]
        elif xor_mask == 2:
            perm = [2, 3, 0, 1]
        else:
            raise ValueError(
                f"warp_shuffle_xor_quad supports xor_mask 1 or 2, got {xor_mask}"
            )
        if v.type.name == "f32":
            return self.bitcast(self.quad_perm(self.bitcast(v, I32), perm), F32)
        if v.type.name == "i32":
            return self.quad_perm(v, perm)
        raise ValueError(f"warp_shuffle_xor_quad: unsupported type {v.type.name}")

    def ds_bpermute_b64(self, addr: Value, data: Value) -> Value:
        """Packed 64-bit ``ds_bpermute`` — single LDS op for paired
        ``(val, idx)`` cross-lane shuffles (gfx9+).

        ``addr`` is the per-lane source-lane index (same encoding as
        :meth:`ds_bpermute`). ``data`` must be ``i64`` (typically built
        from ``vec_concat(i32, i32)`` or a bitcast of two ``i32`` lanes
        of payload). Returns the permuted ``i64``; consumer can split
        back into the ``(val, idx)`` pair.

        Halves the LDS-op count vs two separate ``ds_bpermute`` calls
        in topk-softmax / argmax butterflies (``_wave_argmax_butterfly``).
        """
        if addr.type.name != "i32":
            raise ValueError("ds_bpermute_b64 requires i32 addr")
        if data.type.name != "i64":
            raise ValueError("ds_bpermute_b64 requires i64 data")
        return self._op(
            "tile.ds_bpermute_b64",
            [addr, data],
            [I64],
            result_name_hint="bp64",
        ).result

    def permlane32_swap(self, lo: Value, hi: Value):
        """`__builtin_amdgcn_permlane32_swap(lo, hi)` — swap the values
        of two registers across the 32-lane half boundary.

        After the swap: lane ``L`` in [0..31] gets the input ``hi[L+32]``
        in its ``lo`` register and ``lo[L]`` in its ``hi``; lane ``L`` in
        [32..63] gets the symmetric swap. Used for the FINAL stage of a
        wave64 softmax reduction after in-lane (or intra-32-lane) max
        chains: combines the per-row max from lanes [0..31] with the
        per-row max from lanes [32..63] in a SINGLE VALU instruction.

        Triton's long-prefill kernel uses exactly this pattern (16
        chained ``v_max3`` + 1 ``v_permlane32_swap_b32`` + 1 ``v_max3``
        per row-reduction). We use it for the same purpose in our
        rewritten 32x32x16 MFMA path.

        Returns the two swapped values as a tuple ``(new_lo, new_hi)``;
        both inputs must be ``i32`` (bitcast f32 → i32 first if needed).
        """
        if lo.type.name != "i32" or hi.type.name != "i32":
            raise ValueError("permlane32_swap requires i32 operands")
        op = self._op(
            "tile.permlane32_swap",
            [lo, hi],
            [I32, I32],
            result_name_hint="psw",
        )
        return op.results[0], op.results[1]

    def perm_b32(self, src0: Value, src1: Value, sel: Value) -> Value:
        """`__builtin_amdgcn_perm(src0, src1, sel)` = ``v_perm_b32`` — an
        in-lane byte-select across two source VGPRs (NO cross-lane, NO
        ``lgkmcnt``, pure VALU). The 8 bytes ``[src1 (bytes 0..3), src0
        (bytes 4..7)]`` are addressed by the four nibbles... err, four
        bytes of ``sel``: result byte ``i`` = byte ``(sel >> (8*i)) &
        0xFF`` of the concatenated 8-byte source (selector value 0..7
        picks a source byte; >=8 yields a sign/zero pattern per the ISA).

        This is the op CK's ``transpose_vectors`` uses for the in-register
        2x2 (f16) / 4x4 (i8) operand transpose at LDS-store time. We expose
        it so the gfx942 conflict-free-V store path can reshape V from its
        B-natural ``[HD,T+pad]`` layout into the MFMA-A operand register
        arrangement WITHOUT the ``ds_swizzle``/``warp_shuffle_xor`` L2
        serialization wall.

        All three operands must be ``i32`` (bitcast/pack f16 pairs to i32
        first). Returns the permuted ``i32``.
        """
        if src0.type.name != "i32" or src1.type.name != "i32" or sel.type.name != "i32":
            raise ValueError("perm_b32 requires i32 operands")
        return self._op(
            "tile.perm_b32",
            [src0, src1, sel],
            [I32],
            result_name_hint="perm",
        ).result

    def permlanex16(self, v: Value) -> Value:
        """`__builtin_amdgcn_permlanex16(old, v, 0x76543210, 0xfedcba98,
        false, true)` — swap each lane's value with its ``lane ^ 16``
        partner within a 32-lane group.

        This is a permute-NETWORK VALU op (NOT an LDS/ds_bpermute op): the
        two 32-bit selector immediates (``0x76543210`` for lanes 0..15,
        ``0xfedcba98`` for lanes 16..31) request, for each destination
        lane, the source lane ``L ^ 16``. ``bound_ctrl=true`` writes every
        destination lane, so the ``old`` operand is a don't-care (we reuse
        ``v``); full warps are active so ``fi=false`` is enough for both
        halves to see each other (matches CK's gfx11 usage exactly).

        This is the cheap cross-half vehicle CK's gfx11 FMHA pipelines use
        for the C→A transpose (`PermuteWarpGemmCToA`); a single VALU op,
        no LDS round-trip, no barrier. Operand must be ``i32``.
        """
        if v.type.name != "i32":
            raise ValueError("permlanex16 requires an i32 operand")
        return self._op(
            "tile.permlanex16",
            [v],
            [I32],
            result_name_hint="plx16",
        ).result

    def byte_perm(self, a: Value, b: Value, sel: int) -> Value:
        """`__builtin_amdgcn_perm(a, b, sel)` — the ``v_perm_b32`` byte
        shuffle: build a 32-bit result by selecting four bytes out of the
        eight source bytes ``{b.b0,b.b1,b.b2,b.b3, a.b0,a.b1,a.b2,a.b3}``
        (indices 0..3 = ``b`` LSB-first, 4..7 = ``a`` LSB-first).

        ``sel`` is a packed i32: result byte ``k`` (k=0 is LSB) is the
        source byte numbered ``(sel >> 8*k) & 0xff``. E.g.
        ``perm(0x11223344, 0x55667788, 0x05010400) == 0x33774488``.

        Used to interleave even/odd k0 byte-codes when assembling the
        fused conv1 A-fragment from the conv0 accumulator. ``a`` and ``b``
        must be ``i32``; ``sel`` is a compile-time constant.
        """
        if a.type.name != "i32" or b.type.name != "i32":
            raise ValueError("byte_perm requires i32 operands")
        return self._op(
            "tile.byte_perm",
            [a, b],
            [I32],
            attrs={"sel": int(sel) & 0xFFFFFFFF},
            result_name_hint="bperm",
        ).result

    def lane_id(self) -> Value:
        """`@llvm.amdgcn.mbcnt.hi(-1, @llvm.amdgcn.mbcnt.lo(-1, 0))` — the
        wave64 lane index (0..63) for the current thread.

        This is equivalent to `threadIdx.x % 64` when the workgroup has at
        most one wave, but is more direct (a single VALU op) for kernels
        that want a true lane index regardless of workgroup size.
        """
        return self._op("tile.lane_id", [], [I32], result_name_hint="lane").result

    def bitcast(self, v: Value, target: Type) -> Value:
        """Bitcast a scalar to a type of the same bit width; another width raises."""
        _check_bitcast_width(
            "bitcast", v.type, target, "convert the value to change its width"
        )
        return self._op(
            "arith.bitcast",
            [v],
            [target],
            attrs={"target": target.name},
            result_name_hint="bc",
        ).result

    def warp_shuffle_xor(self, v: Value, lane_xor: int) -> Value:
        """Cross-lane shuffle: lane `l` gets `v` from lane `l ^ lane_xor`.

        For **intra-32-lane XOR** (``lane_xor in 1..31``), uses
        :meth:`ds_swizzle_xor` — a single LDS instruction with the
        permute pattern encoded in the immediate offset. No VGPR
        address-computation pair (xor + shl) needed and the LDS unit
        completes in fewer cycles.

        For wave-wide swaps (``lane_xor in {32}``) — not used by the
        16-lane row-group butterfly attention does, but listed for
        completeness — falls back to ``ds_bpermute`` (the swizzle unit
        only permutes within a 32-lane half; cross-half needs
        permlane32_swap or ds_bpermute).

        Works for any 32-bit scalar `v` (f32, i32). For half/bfloat,
        bitcast to i32 via a 2-element vector first. An f64 `v` is split
        into two i32 halves, each shuffled on the 32-bit path.
        """
        if v.type.name == "f64":
            halves = self.bitcast(v, VectorType(I32, 2))
            lo = self.warp_shuffle_xor(self.vec_extract(halves, 0), lane_xor)
            hi = self.warp_shuffle_xor(self.vec_extract(halves, 1), lane_xor)
            return self.bitcast(self.vec_pack([lo, hi], I32), F64)
        if 1 <= lane_xor <= 31:
            # Emits `ds_swizzle` (XOR pattern in the immediate offset), NOT
            # `ds_bpermute`: 1 LDS op, no addr-compute. This is the path the
            # attention softmax reduction's 16-lane MFMA row-group butterfly
            # actually takes (lane_xor in 1..16). ds_bpermute is only the
            # wave-wide (lane_xor >= 32) fallback below.
            if v.type.name == "f32":
                v_i = self.bitcast(v, I32)
                r = self.ds_swizzle_xor(v_i, int(lane_xor))
                return self.bitcast(r, F32)
            if v.type.name == "i32":
                return self.ds_swizzle_xor(v, int(lane_xor))
            raise ValueError(f"warp_shuffle_xor: unsupported type {v.type.name}")
        # Wave-wide XOR (lane_xor >= 32): swizzle only does intra-32-lane,
        # so fall back to ds_bpermute. Kept available so callers that
        # need 64-lane XOR (e.g. cross-wave reductions) still work.
        lane = self.lane_id()
        xor_const = self.const_i32(int(lane_xor))
        addr = self._op(
            "arith.xor",
            [lane, xor_const],
            [I32],
            result_name_hint="lxor",
        ).result
        addr_shl = self._op(
            "arith.shl",
            [addr, self.const_i32(2)],
            [I32],
            result_name_hint="laddr",
        ).result
        if v.type.name == "f32":
            v_i = self.bitcast(v, I32)
            r = self.ds_bpermute(addr_shl, v_i)
            return self.bitcast(r, F32)
        if v.type.name == "i32":
            return self.ds_bpermute(addr_shl, v)
        raise ValueError(f"warp_shuffle_xor: unsupported type {v.type.name}")

    def vop2_f32_dpp_xor(self, v: Value, xor_mask: int, mnemonic: str) -> Value:
        """One softmax row-reduce stage, ``d = mnemonic(shuffle(v), v)``: the
        in-row XOR shuffle of :meth:`warp_shuffle_xor_dpp` (``row_xmask:mask``
        on targets that have it) followed by ``fmax`` (``v_max_f32``) or
        ``fadd`` (``v_add_f32``).

        LLVM's GCNDPPCombine pass folds the shuffle's ``v_mov_b32_dpp`` into the
        consumer, giving the fused ``v_add_f32_dpp`` / ``v_max_num_f32_dpp``
        (gfx1250), when both sit in the same block under the same EXEC. Some
        compilers first quiet the shuffled value for ``llvm.maxnum`` with a
        separate ``v_max_num_f32 v, v, v``, so the max stage stays a
        ``v_mov_b32_dpp`` + ``v_max_num_f32`` pair; upstream LLVM fuses it.

        This used to be inline asm (``<mnemonic>_dpp $0, $1, $1 row_xmask:..``).
        LLVM's hazard recognizer does not look inside inline asm, so on gfx1250
        the asm could overwrite a WMMA source operand before the required VALU
        gap without LLVM adding the wait states; as real instructions the DPP
        ops are covered by the WMMA co-execution hazard check.

        The DPP modifier applies to the first source, so the shuffle is the
        first operand; max and add are commutative. Operand + result are f32."""
        if v.type.name != "f32":
            raise ValueError("vop2_f32_dpp_xor requires f32 data")
        if not (1 <= xor_mask <= 15):
            raise ValueError(f"vop2_f32_dpp_xor xor_mask must be 1..15, got {xor_mask}")
        if mnemonic not in ("v_max_f32", "v_add_f32"):
            raise ValueError(
                f"vop2_f32_dpp_xor mnemonic must be v_max_f32/v_add_f32, "
                f"got {mnemonic!r}"
            )
        shuffled = self.warp_shuffle_xor_dpp(v, xor_mask)
        if mnemonic == "v_max_f32":
            return self.fmax(shuffled, v)
        return self.fadd(shuffled, v)

    def warp_shuffle_xor_dpp(self, v: Value, lane_xor: int) -> Value:
        """VALU XOR shuffle: lane ``l`` gets ``v`` from lane ``l ^ lane_xor``
        (CUDA ``__shfl_xor_sync`` within a 16-lane row), on registers only,
        with no LDS (``ds_swizzle``) traffic.

        Emits one :meth:`dpp_xor` (``tile.dpp_xor``); the lowerer picks the
        register-only DPP encoding of the mask for the target:

        ============  ==========================  ======================
        ``lane_xor``  gfx9 CDNA (gfx90a, gfx942,  gfx11, gfx12, gfx1250
                      gfx950)
        ============  ==========================  ======================
        1             ``quad_perm [1,0,3,2]``     ``row_xmask:1``
        2             ``quad_perm [2,3,0,1]``     ``row_xmask:2``
        3             ``quad_perm [3,2,1,0]``     ``row_xmask:3``
        7             ``row_half_mirror``         ``row_xmask:7``
        8             ``row_ror:8``               ``row_xmask:8``
        15            ``row_mirror``              ``row_xmask:15``
        other 1..15   rejected at lowering        ``row_xmask:<mask>``
        ============  ==========================  ======================

        Every entry is exactly XOR with the mask, for any data. On gfx9 CDNA
        a mask outside the table raises ``ValueError`` when the kernel is
        lowered (the builder does not know the target); use
        :meth:`warp_shuffle_xor` there, which goes through ``ds_swizzle``.

        The shuffle works per 16-lane DPP row (4 rows in wave64, 2 in
        wave32) and never crosses a row, so ``lane_xor`` must be an ``int``
        in 1..15. A 16-lane all-reduce is ``v = v + shuffle(v, m)`` for ``m``
        in ``1, 2, 7, 15`` (those masks span all four lane-index bits) or
        ``1, 2, 4, 8`` on targets with ``row_xmask``. As in any butterfly,
        every lane of the row must be active: each lane relays its
        partners' partial results, so one inactive lane leaves wrong totals
        in the active lanes (``bound_ctrl`` only makes a disabled source
        lane read ``0``).

        Handles f32 by bitcasting through i32 (matching
        :meth:`warp_shuffle_xor`)."""
        if type(lane_xor) is not int:
            raise TypeError(
                f"warp_shuffle_xor_dpp lane_xor must be an int, got {lane_xor!r}"
            )
        if not (1 <= lane_xor <= 15):
            raise ValueError(
                f"warp_shuffle_xor_dpp lane_xor must be 1..15, got {lane_xor}"
            )
        if v.type.name == "f32":
            v_i = self.bitcast(v, I32)
            r = self.dpp_xor(v_i, int(lane_xor))
            return self.bitcast(r, F32)
        if v.type.name == "i32":
            return self.dpp_xor(v, int(lane_xor))
        raise ValueError(f"warp_shuffle_xor_dpp: unsupported type {v.type.name}")

    def ds_read_tr16_b64(
        self, smem: Value, *indices: Value, dtype: Type = F16
    ) -> Value:
        """`ds_read_b64_tr_b16` — wave64 transpose-read of a 16x16 fp16 tile
        from LDS, returning the MFMA B-operand layout directly.

        Semantics (gfx950 wave64):
        - The LDS region at `smem[indices..., 0]` is interpreted as a
        16-row x 16-column matrix of fp16 (row-major, 32 bytes per row,
        256 bytes total).
        - After the read, lane `l = 16 * k_chunk + n` (k_chunk in 0..3,
        n in 0..15) holds 4 fp16 values:
        tile[k_chunk*4 + 0, n],
        tile[k_chunk*4 + 1, n],
        tile[k_chunk*4 + 2, n],
        tile[k_chunk*4 + 3, n]
        - Exactly the per-lane B operand of `v_mfma_f32_16x16x16_f16`.

        Use case: PV gemm where `V[T, HD]` is in LDS row-major and we want
        `B[k_chunk*4 + 0..3, n]` per lane without 4 strided `ds_read_u16`.
        """
        if not indices:
            raise ValueError("ds_read_tr16_b64 needs at least one index")
        return self._op(
            "tile.ds_read_tr16_b64",
            [smem, *indices],
            [VectorType(dtype, 4)],
            attrs={"rank": len(indices), "elem_type": dtype.name},
            result_name_hint="dtr16",
        ).result

    def ds_read_tr16_b128(
        self, smem: Value, *indices: Value, dtype: Type = F16
    ) -> Value:
        """``ds_load_tr16_b128`` — gfx1250 wide transpose-read.

        Same shape as :meth:`ds_read_tr16_b64` but reads 16 bytes per
        lane instead of 8. Per-lane result is ``<8 x f16>`` (or bf16).
        Only gfx1250 lowers this op. gfx950 has no such instruction and
        LLVM has no ``ds.read.tr16.b128``, so lowering for any other
        target raises ``NotImplementedError``. Use two
        :meth:`ds_read_tr16_b64` reads there.
        """
        if not indices:
            raise ValueError("ds_read_tr16_b128 needs at least one index")
        return self._op(
            "tile.ds_read_tr16_b128",
            [smem, *indices],
            [VectorType(dtype, 8)],
            attrs={"rank": len(indices), "elem_type": dtype.name},
            result_name_hint="dtr16w",
        ).result

    def ds_read_tr_b8(
        self, smem: Value, *indices: Value, dtype: Type = FP8E4M3
    ) -> Value:
        """`ds_read_b64_tr_b8` — gfx950 transpose-read for 8-bit LDS tiles.

        Returns ``<8 x fp8e4m3>`` (or ``<8 x bf8e5m2>``) per lane: the
        operand shape needed by ``mfma_f32_16x16x32_fp8``. This is the
        8-bit sibling of :meth:`ds_read_tr16_b64`, exposed through inline
        asm in the LLVM lowering because ROCm 7.0's public intrinsic list
        only exposes the b16 variant.
        """
        if dtype.name not in ("fp8e4m3", "bf8e5m2", "i8"):
            raise ValueError(
                f"ds_read_tr_b8 expects fp8/bf8/i8 dtype, got {dtype.name}"
            )
        if not indices:
            raise ValueError("ds_read_tr_b8 needs at least one index")
        return self._op(
            "tile.ds_read_tr_b8",
            [smem, *indices],
            [VectorType(dtype, 8)],
            attrs={"dtype": dtype.name},
            result_name_hint="dtr8",
        ).result

    # ----- LDS pointer arithmetic (for per-wave async-LDS bases) -----

    def smem_addr_of(self, smem: Value) -> Value:
        """The base i64 LDS address of an `smem_alloc` allocation.

        Equivalent to `__builtin_amdgcn_get_local_pointer(smem)`
        followed by `(uintptr_t)ptr`. Returns an i64 so caller can do
        scalar address arithmetic.
        """
        return self._op(
            "tile.smem_addr_of",
            [smem],
            [I64],
            result_name_hint="lds_addr",
        ).result

    def global_addr_of(self, ptr: Value, index: Value) -> Value:
        """The i64 address of ``ptr[index]`` in global memory.

        The TDM descriptor carries a raw 57-bit global address rather than a
        pointer, so the element GEP has to be materialised as an integer.
        """
        return self._op(
            "tile.global_addr_of",
            [ptr, index],
            [I64],
            result_name_hint="gaddr",
        ).result

    def smem_ptr_add(self, lds_addr: Value, byte_off: Value) -> Value:
        """Compute `lds_addr + byte_off` and return an i64 LDS address.

        Used to derive a per-wave base for `async_buffer_load_lds` so
        every wave writes into its own LDS region (the intrinsic always
        writes lane-contiguously, so wave-disambiguation has to live
        in the base).
        """
        return self._op(
            "tile.smem_ptr_add",
            [lds_addr, byte_off],
            [I64],
            result_name_hint="lds_addr",
        ).result

    def async_buffer_load_lds_addr(
        self,
        rsrc: Value,
        lds_addr: Value,
        voffset: Value,
        soffset: Value,
        dwords: int,
        coherency: int = 0,
    ) -> None:
        """Variant of `async_buffer_load_lds` that takes a raw i64 LDS
        address instead of a typed `smem<...>` value. This is the form
        that lets you pass a per-wave-offset LDS pointer to the
        intrinsic.

        Args:
        coherency: AMDGPU buffer-load cache-policy bits (0..3). One of
        :data:`CACHE_ALL` (0, default), :data:`CACHE_GLOBAL`
        (1, GLC / SC0), :data:`CACHE_STREAM` (2, SLC / NT),
        :data:`NON_TEMPORAL` (3, both). The bits go into the last
        (AUX) argument of ``llvm.amdgcn.raw.ptr.buffer.load[.lds]``. ``CACHE_STREAM`` is the
        right hint for one-shot streaming loads in a
        ping-pong pipeline that won't reuse the data.
        """
        if dwords not in (1, 3, 4):
            raise ValueError(
                f"async_buffer_load_lds_addr dwords must be 1, 3, or 4 (got {dwords})"
            )
        if coherency not in (0, 1, 2, 3):
            raise ValueError(f"coherency must be 0..3 (got {coherency})")
        self._op(
            "tile.async_buffer_load_lds_addr",
            [rsrc, lds_addr, voffset, soffset],
            attrs={"dwords": int(dwords), "aux": int(coherency)},
        )

    # ----- scheduler / synchronisation hints -----

    def _barrier_attrs(self, fence: Optional[str]) -> Optional[dict[str, Any]]:
        mode = self.fence_barriers if fence is None else fence
        if mode in (None, "none"):
            return None
        if mode not in BARRIER_FENCES:
            raise ValueError(f"barrier fence {mode!r} not in {BARRIER_FENCES}")
        return {"fence": mode}

    def sync(self, *, fence: Optional[str] = None) -> None:
        """Workgroup barrier draining VMEM and LDS (``s_waitcnt`` + ``s_barrier``).

        ``llvm.amdgcn.s.barrier`` does not access memory, so LLVM may move an
        LDS load or store across it (machine-level sinking moves a load above
        the barrier into a successor block when its only use is there), and
        another wave can then overwrite the bytes before the load runs.
        ``fence`` (default: :attr:`fence_barriers`; ``"none"`` forces the plain
        barrier) pins every memory access of the wave to its side:

        * ``"compiler"``: a compiler memory barrier (inline asm with a memory
          clobber, CK Tile's ``block_sync_lds``) after the barrier; no
          instruction is emitted.
        * ``"workgroup"``: additionally a ``fence syncscope("workgroup")``
          release before and acquire after the barrier (the ``__syncthreads``
          memory-model sequence). On the CDNA targets the fences cost waits
          only; with a work-group processor (gfx11 / gfx12) they also wait for
          and invalidate the vector memory caches at every barrier. The fences
          alone do not stop the machine-level sinking.
        """
        self._op("tile.sync", attrs=self._barrier_attrs(fence))

    def s_barrier_bare(self, *, fence: Optional[str] = None) -> None:
        """Bare workgroup barrier: ``s_barrier`` with NO implicit waitcnt.

        Unlike :meth:`sync` (which prepends ``s_waitcnt vmcnt(0) lgkmcnt(0)``)
        and :meth:`sync_lds_only` (which prepends ``lgkmcnt(0)``), this emits
        ONLY ``llvm.amdgcn.s.barrier()``. The caller controls the wait
        counters explicitly. This is required by the warp-specialized
        producer/consumer pipeline (``wsp3``), where the per-iteration
        rendezvous must NOT drain the producers' in-flight async global->LDS
        loads (those are gated by an explicit ``s_waitcnt(vmcnt=0)`` placed
        by the caller just before this barrier). Named/split barriers
        (``s.barrier.signal``/``wait``) ICE the gfx950 backend, so a bare
        full-CTA barrier is the mechanism (the warp-specialized reference pattern).
        ``fence`` as in :meth:`sync`.
        """
        self._op("tile.s_barrier_bare", attrs=self._barrier_attrs(fence))

    # ---- exec-mask manipulation (wavelet pipeline, MFMA targets) ----

    def exec_and_saveexec(self, load_mask: Value) -> Value:
        """``s_and_saveexec_b64 dst, load_mask``: exec = exec & load_mask; returns old exec.

        Used to restrict exec to load-wave lanes at the start of the wavelet
        exec-mask split. The returned i64 SGPR pair holds the old exec (all
        active lanes before the split) — pass it to :meth:`exec_or` at the end
        to restore the full workgroup exec.
        """
        return self._op(
            "tile.exec_and_saveexec", [load_mask], [I64], result_name_hint="exec_save"
        ).result

    def exec_xor(self, saved_exec: Value) -> Value:
        """``s_xor_b64 dst, exec, saved_exec``: returns the complement lanes.

        After :meth:`exec_and_saveexec` restricts exec to load waves,
        ``s_xor_b64 dst, exec, saved`` produces the math-wave mask
        (old_exec ^ load_exec = math_exec).
        """
        return self._op(
            "tile.exec_xor", [saved_exec], [I64], result_name_hint="exec_compl"
        ).result

    def exec_or_saveexec(self, compl: Value) -> Value:
        """``s_or_saveexec_b64 dst, compl``: exec |= compl; returns old exec.

        Widens exec back to all lanes and then switches to math-wave lanes:
        after this call, exec = old | compl = all lanes, and ``dst`` holds
        the previous (load-only) exec so a subsequent ``s_xor_b64 exec``
        can flip to math-only lanes.
        """
        return self._op(
            "tile.exec_or_saveexec", [compl], [I64], result_name_hint="exec_tmp"
        ).result

    def exec_or(self, saved_exec: Value) -> None:
        """``s_or_b64 exec, exec, saved_exec``: restore exec to all lanes (void).

        Call at the end of the wavelet exec-mask split to undo the restriction.
        """
        self._op("tile.exec_or", [saved_exec])

    def sync_half_block(self, half_selector: Value) -> None:
        """Half-block barrier: only the waves where ``half_selector``
        is non-zero participate in the workgroup barrier.

        Emits the AMDGPU idiom
        ``if (selector) __builtin_amdgcn_s_barrier()``. The ping-pong
        / interwave pattern partitions an N-wave block into two
        halves (typically ``stagger = warpid() / (N/2)``), and
        half-block barriers let one half synchronise on each of two
        independently-progressing pipelines without forcing the whole
        block to converge.

        Caveats:
        * The non-participating waves must NOT reach this point — the
        caller is responsible for ensuring all waves either enter
        this barrier or the matching companion barrier (e.g. on the
        ``stagger=0`` half). If only some waves reach an unmatched
        half-block barrier the HW will deadlock.
        * Always pair with a full :meth:`sync` at the start and end
        of the cluster so the two halves rejoin cleanly.

        Parameters
        ----------
        half_selector
        i32 SSA. Non-zero -> this wave participates in the barrier.
        Typical use: ``b.cmp_ne(stagger, b.const_i32(0))`` where
        ``stagger = warpid() / (num_warps / 2)``.
        """
        self._op("tile.sync_half_block", [half_selector])

    def sync_lds_only(self, *, fence: Optional[str] = None) -> None:
        """Workgroup barrier that drains LDS ops but NOT VMEM.

        Emits ``s_waitcnt lgkmcnt(0)`` followed by ``s_barrier`` — the
        canonical CK Tile ``block_sync_lds`` pattern. Use this in
        async-DMA pipelines where an in-flight ``raw_ptr_buffer_load_lds``
        (a VMEM op) must keep streaming while the consumer waits for
        prior ``ds_read``/``ds_write`` to settle.

        Versus :meth:`sync`: this skips ``vmcnt(0)`` so the next iter's
        async load stays in flight across the barrier, which is the
        whole point of the ping-pong overlap. ``fence`` as in :meth:`sync`.
        """
        self._op("tile.sync_lds_only", attrs=self._barrier_attrs(fence))

    def s_waitcnt(
        self, *, vmcnt: int = -1, lgkmcnt: int = -1, expcnt: int = -1
    ) -> None:
        """Insert an `s_waitcnt`. Pass -1 to leave a counter alone (no
        wait); pass 0 to fully drain that counter.

        Usage in the compv4 pipeline:
        - after issuing the async DRAM->LDS loads for the next K-tile,
        insert `s_waitcnt(vmcnt=0)` *just before* the MFMAs that
        consume the freshly-arrived data;
        - after issuing `ds_read`s, `s_waitcnt(lgkmcnt=0)` ensures
        the LDS data is in registers before MFMA.

        AMDGPU bit encoding is handled by the lowerers. For gfx950 the
        important detail is that VMCNT is 6 bits split across bits [3:0]
        and [15:14], so values such as ``vmcnt=16`` are valid partial
        waits and must not be masked down to zero. We default the not-set
        counters to their max value (no wait).
        """
        self._op(
            "tile.s_waitcnt",
            attrs={"vmcnt": int(vmcnt), "lgkmcnt": int(lgkmcnt), "expcnt": int(expcnt)},
        )

    def s_wait_asynccnt(self, n: int = 0) -> None:
        """Wait until at most ``n`` gfx1250 async global->LDS copies remain
        outstanding (``s_wait_asynccnt n``).

        gfx1250 (GFX12 / gfx1250) tracks ``global_load_async_to_lds`` /
        ``global_store_async_from_lds`` completion on a DEDICATED ``ASYNCcnt``
        counter — separate from ``loadcnt`` (VMEM register loads) and ``dscnt``
        (LDS ds_read/ds_write). This gives true partial-drain control for an
        async-DMA ping-pong: issue the next tile's copies, then
        ``s_wait_asynccnt(n_next)`` to drain the *current* tile while the next
        tile's copies keep streaming. ``n=0`` fully drains.

        On non-gfx1250 backends this is a no-op (the counter does not exist);
        callers must only emit it on the gfx1250 async-to-LDS path.
        """
        self._op(
            "tile.s_wait_asynccnt",
            attrs={"n": _check_u16("s_wait_asynccnt", "n", n)},
        )

    def s_wait_tensorcnt(self, n: int = 0) -> None:
        """Wait until at most ``n`` gfx1250 tensor operations remain outstanding."""
        self._op(
            "tile.s_wait_tensorcnt",
            attrs={"n": _check_u16("s_wait_tensorcnt", "n", n)},
        )

    def s_barrier_signal(self, barrier_type: int) -> None:
        """Signal the gfx1250 non-named split barrier selected by ``barrier_type``."""
        self._op(
            "tile.s_barrier_signal",
            attrs={
                "barrier_type": _check_u32(
                    "s_barrier_signal", "barrier_type", barrier_type
                )
            },
        )

    def s_barrier_wait(self, barrier_type: int) -> None:
        """Wait on a gfx1250 non-named split barrier."""
        self._op(
            "tile.s_barrier_wait",
            attrs={
                "barrier_type": _check_u16(
                    "s_barrier_wait", "barrier_type", barrier_type
                )
            },
        )

    def _check_local_ptr(self, op: str, ptr: Value) -> None:
        ty = ptr.type
        if ty is I64:
            return
        if isinstance(ty, PtrType) and ty.space == "local":
            return
        raise TypeError(
            f"{op} local pointer must be i64 from smem_addr_of or ptr<...,local>, got {ty}"
        )

    def _check_i32_value(self, op: str, field: str, value: Value) -> None:
        if value.type is not I32:
            raise TypeError(f"{op} {field} must be i32, got {value.type}")

    def s_barrier_init(self, barrier: Value, member_count: Value) -> None:
        """Initialize a gfx1250 named barrier in LDS."""
        self._check_local_ptr("s_barrier_init", barrier)
        self._check_i32_value("s_barrier_init", "member_count", member_count)
        self._op("tile.s_barrier_init", [barrier, member_count])

    def s_barrier_signal_var(self, barrier: Value, member_count: Value) -> None:
        """Signal a gfx1250 named barrier, optionally replacing its member count."""
        self._check_local_ptr("s_barrier_signal_var", barrier)
        self._check_i32_value("s_barrier_signal_var", "member_count", member_count)
        self._op("tile.s_barrier_signal_var", [barrier, member_count])

    def s_barrier_join(self, barrier: Value) -> None:
        """Join the gfx1250 named barrier stored at ``barrier``."""
        self._check_local_ptr("s_barrier_join", barrier)
        self._op("tile.s_barrier_join", [barrier])

    def s_wakeup_barrier(self, barrier: Value) -> None:
        """Wake waves waiting on the gfx1250 named barrier at ``barrier``."""
        self._check_local_ptr("s_wakeup_barrier", barrier)
        self._op("tile.s_wakeup_barrier", [barrier])

    def s_barrier_leave(self, barrier_type: int) -> None:
        """Leave a gfx1250 non-named barrier."""
        self._op(
            "tile.s_barrier_leave",
            attrs={
                "barrier_type": _check_u16(
                    "s_barrier_leave", "barrier_type", barrier_type
                )
            },
        )

    def global_load_async_to_lds(
        self,
        src_ptr: Value,
        src_index: Value,
        lds_smem: Value,
        lds_indices,
        *,
        width_bytes: int,
        coherency: int = 0,
        offset_bytes: int = 0,
    ) -> None:
        """gfx1250 async global->LDS copy (``global_load_async_to_lds_b{32,64,128}``).

        Each lane copies ``width_bytes`` (4/8/16) from
        ``src_ptr[src_index]`` (a ``global`` element offset) into
        ``lds_smem[*lds_indices]`` (a typed LDS element slot). Unlike the gfx9
        ``buffer_load_lds`` family — which is NOT selectable on gfx1250 — each
        lane writes its own explicit LDS address, so no ``M0`` lane-contiguous
        base trick is needed.

        Completion is tracked on the ASYNC counter; drain with
        :meth:`s_wait_asynccnt` before reading the staged LDS. ``coherency`` is
        the gfx12 cachepolicy immediate (bits[0:2]=th, bits[3:4]=scope); 0 is
        the default, 2 (``CACHE_STREAM``/SLC) suits one-shot streaming loads.
        """
        if width_bytes not in (1, 4, 8, 16):
            raise ValueError(
                f"global_load_async_to_lds width_bytes must be 1, 4, 8, or 16 "
                f"(got {width_bytes})"
            )
        if coherency not in (0, 1, 2, 3):
            raise ValueError(f"coherency must be 0..3 (got {coherency})")
        self._op(
            "tile.global_load_async_to_lds",
            [src_ptr, src_index, lds_smem, *lds_indices],
            attrs={
                "width_bytes": int(width_bytes),
                "cpol": int(coherency),
                "offset_bytes": int(offset_bytes),
            },
        )

    def global_store_async_from_lds(
        self,
        dst_ptr: Value,
        lds_ptr: Value,
        *,
        width_bytes: int,
        offset_bytes: int = 0,
        cachepolicy: int = 0,
    ) -> None:
        """Issue a gfx1250 asynchronous LDS-to-global store."""
        if width_bytes not in (1, 4, 8, 16):
            raise ValueError(
                "global_store_async_from_lds width_bytes must be 1, 4, 8, or 16 "
                f"(got {width_bytes})"
            )
        if not isinstance(dst_ptr.type, PtrType) or dst_ptr.type.space != "global":
            raise TypeError(
                "global_store_async_from_lds dst_ptr must be a global pointer, "
                f"got {dst_ptr.type}"
            )
        self._check_local_ptr("global_store_async_from_lds", lds_ptr)
        self._op(
            "tile.global_store_async_from_lds",
            [dst_ptr, lds_ptr],
            attrs={
                "width_bytes": int(width_bytes),
                "offset_bytes": _check_i32(
                    "global_store_async_from_lds", "offset_bytes", offset_bytes
                ),
                "cachepolicy": _check_cachepolicy(
                    "global_store_async_from_lds", cachepolicy
                ),
            },
        )

    def global_load_tr16_b128(self, src_ptr: Value, *, dtype: Type = F16) -> Value:
        """Load one gfx1250 transposed 128-bit global-memory fragment."""
        if dtype not in (F16, BF16, I16):
            raise TypeError(
                f"global_load_tr16_b128 dtype must be f16/bf16/i16, got {dtype}"
            )
        if not isinstance(src_ptr.type, PtrType) or src_ptr.type.space != "global":
            raise TypeError(
                f"global_load_tr16_b128 src_ptr must be a global pointer, got {src_ptr.type}"
            )
        return self._op(
            "tile.global_load_tr16_b128",
            [src_ptr],
            [VectorType(dtype, 8)],
            attrs={"dtype": dtype.name},
            result_name_hint="gtr",
        ).result

    # ----- gfx1250 cluster multicast loads -----
    #
    # One load, delivered to every workgroup of the cluster whose bit is set in
    # ``mask``. The mask goes to M0[15:0] (bit i is the workgroup whose
    # cluster_workgroup_flat_id is i); lanes of the issuing workgroup must pass
    # the same wave-uniform mask. Lowering requires a target with
    # memory.has_multicast_load and llvm23.

    def cluster_load(
        self,
        ptr: Value,
        mask: Value,
        *,
        width_bytes: int = 4,
        cachepolicy: int = 0,
    ) -> Value:
        """``llvm.amdgcn.cluster.load.b{32,64,128}`` — multicast global load.

        Returns ``i32`` for 4 bytes, ``vec<i32x2>`` for 8, ``vec<i32x4>`` for 16.
        """
        lanes = {4: 1, 8: 2, 16: 4}.get(width_bytes)
        if lanes is None:
            raise ValueError(
                f"cluster_load width_bytes must be 4, 8, or 16 (got {width_bytes})"
            )
        if not isinstance(ptr.type, PtrType) or ptr.type.space != "global":
            raise TypeError(
                f"cluster_load ptr must be a global pointer, got {ptr.type}"
            )
        self._check_i32_value("cluster_load", "mask", mask)
        result_type = I32 if lanes == 1 else VectorType(I32, lanes)
        return self._op(
            "tile.cluster_load",
            [ptr, mask],
            [result_type],
            attrs={
                "width_bytes": int(width_bytes),
                "cachepolicy": _check_cachepolicy("cluster_load", cachepolicy),
            },
            result_name_hint="cld",
        ).result

    def cluster_load_async_to_lds(
        self,
        src_ptr: Value,
        lds_ptr: Value,
        mask: Value,
        *,
        width_bytes: int,
        offset_bytes: int = 0,
        cachepolicy: int = 0,
    ) -> None:
        """``llvm.amdgcn.cluster.load.async.to.lds`` — multicast global-to-LDS copy.

        Each selected workgroup receives the data at ``lds_ptr`` in its own LDS.
        Completion is tracked by ``ASYNCcnt``; wait with ``s_wait_asynccnt``.
        """
        if width_bytes not in (1, 4, 8, 16):
            raise ValueError(
                "cluster_load_async_to_lds width_bytes must be 1, 4, 8, or 16 "
                f"(got {width_bytes})"
            )
        if not isinstance(src_ptr.type, PtrType) or src_ptr.type.space != "global":
            raise TypeError(
                "cluster_load_async_to_lds src_ptr must be a global pointer, "
                f"got {src_ptr.type}"
            )
        self._check_local_ptr("cluster_load_async_to_lds", lds_ptr)
        self._check_i32_value("cluster_load_async_to_lds", "mask", mask)
        self._op(
            "tile.cluster_load_async_to_lds",
            [src_ptr, lds_ptr, mask],
            attrs={
                "width_bytes": int(width_bytes),
                "offset_bytes": _check_i32(
                    "cluster_load_async_to_lds", "offset_bytes", offset_bytes
                ),
                "cachepolicy": _check_cachepolicy(
                    "cluster_load_async_to_lds", cachepolicy
                ),
            },
        )

    def _check_tensor_descriptor_group(
        self, op: str, field: str, value: Value, lanes: int
    ) -> None:
        ty = value.type
        if not isinstance(ty, VectorType) or ty.elem is not I32 or ty.count != lanes:
            raise TypeError(f"{op} {field} must be vec<i32x{lanes}>, got {ty}")

    def _tensor_lds_transfer(
        self,
        op_name: str,
        d0: Value,
        d1: Value,
        d2: Value,
        d3: Value,
        d4: Value,
        cachepolicy: int,
    ) -> None:
        groups = ((d0, 4), (d1, 8), (d2, 4), (d3, 4), (d4, 8))
        short_name = op_name.removeprefix("tile.")
        for index, (value, lanes) in enumerate(groups):
            self._check_tensor_descriptor_group(short_name, f"d{index}", value, lanes)
        self._op(
            op_name,
            [d0, d1, d2, d3, d4],
            attrs={"cachepolicy": _check_cachepolicy(short_name, cachepolicy)},
        )

    def tensor_load_to_lds(
        self,
        d0: Value,
        d1: Value,
        d2: Value,
        d3: Value,
        d4: Value,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Issue the low-level gfx1250 TDM tensor load using five D# groups."""
        self._tensor_lds_transfer(
            "tile.tensor_load_to_lds", d0, d1, d2, d3, d4, cachepolicy
        )

    def tensor_store_from_lds(
        self,
        d0: Value,
        d1: Value,
        d2: Value,
        d3: Value,
        d4: Value,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Issue the low-level gfx1250 TDM tensor store using five D# groups."""
        self._tensor_lds_transfer(
            "tile.tensor_store_from_lds", d0, d1, d2, d3, d4, cachepolicy
        )

    def tdm_descriptor_2d(
        self,
        global_ptr: Value,
        lds_addr: Value,
        *,
        elem_bytes: int,
        tensor_dim0: Value,
        tensor_dim1: Value,
        row_stride: Value,
        tile_dim0: int,
        tile_dim1: int,
        workgroup_mask: int = 0,
        pad_interval: int | None = None,
        pad_amount: int = 0,
    ) -> tuple[Value, Value, Value, Value, Value]:
        """Build the five D# groups for a rank-2 TDM tile transfer.

        ``global_ptr`` is a global pointer, or the i64 address of one (as
        ``global_addr_of`` returns, for an origin that may lie past the end of
        the buffer). Dimension 0 is the contiguous one. ``tensor_dim0`` /
        ``tensor_dim1`` are the extents (in elements) left from it -- the hardware
        clips the tile against them. ``row_stride`` is the element distance
        between consecutive dimension-1 rows. The tile is
        ``tile_dim1 x tile_dim0`` elements, packed row-major at ``lds_addr``
        (an i64 from ``smem_addr_of`` or an i32 LDS byte address) unless
        ``pad_interval`` is given, which enables LDS padding with the raw
        ``pad_interval`` (0..7) and ``pad_amount`` (0..127) fields;
        :func:`encode_tdm_padding` derives them from a row pad in bytes.
        ``workgroup_mask`` selects the cluster workgroups that receive the
        tile (0 = only the issuing workgroup).

        Group 0 holds the addresses, group 1 the shape and element size;
        groups 2..4 are zero (no rank > 2, no gather, no iteration). Every
        dword is made wave-uniform with ``readfirstlane``. The layout
        matches CK Tile's ``TDM_GROUP0`` / ``TDM_GROUP1``.
        """
        name = "tdm_descriptor_2d"
        is_global_ptr = (
            isinstance(global_ptr.type, PtrType) and global_ptr.type.space == "global"
        )
        if not is_global_ptr and global_ptr.type is not I64:
            raise TypeError(
                f"{name} global_ptr must be a global pointer or an i64 global "
                f"address, got {global_ptr.type}"
            )
        if lds_addr.type is not I64 and lds_addr.type is not I32:
            raise TypeError(f"{name} lds_addr must be i64 or i32, got {lds_addr.type}")
        for operand_name, value in (
            ("tensor_dim0", tensor_dim0),
            ("tensor_dim1", tensor_dim1),
            ("row_stride", row_stride),
        ):
            self._check_i32_value(name, operand_name, value)
        data_size = {1: 0, 2: 1, 4: 2, 8: 3}.get(elem_bytes)
        if data_size is None:
            raise ValueError(
                f"{name} elem_bytes must be 1, 2, 4, or 8 (got {elem_bytes})"
            )
        for operand_name, value in (("tile_dim0", tile_dim0), ("tile_dim1", tile_dim1)):
            if not 1 <= value <= 0xFFFF:
                raise ValueError(
                    f"{name} {operand_name} must be in 1..65535 (got {value})"
                )
        if not 0 <= workgroup_mask <= 0xFFFF:
            raise ValueError(
                f"{name} workgroup_mask must be in 0..65535 (got {workgroup_mask})"
            )
        pad_enable = pad_interval is not None
        if pad_enable and not 0 <= pad_interval <= TDM_PAD_INTERVAL_MAX:
            raise ValueError(
                f"{name} pad_interval must be in 0..{TDM_PAD_INTERVAL_MAX} "
                f"(got {pad_interval})"
            )
        if not 0 <= pad_amount <= TDM_PAD_AMOUNT_MAX or (pad_amount and not pad_enable):
            raise ValueError(
                f"{name} pad_amount must be in 0..{TDM_PAD_AMOUNT_MAX} and needs "
                f"pad_interval (got {pad_amount})"
            )

        def word(value: int) -> Value:
            # Descriptor words are raw bit patterns; print them as signed i32.
            return self.const_i32(value - (1 << 32) if value & 0x80000000 else value)

        c16 = self.const_i32(16)
        # Group 0: count=1 | LDS byte address | global address lo | hi[24:0], type=2.
        lds32 = lds_addr if lds_addr.type is I32 else self.trunc(lds_addr, I32)
        gaddr = self.global_ptr_to_i64(global_ptr) if is_global_ptr else global_ptr
        g_hi = self.trunc(self.lshr(gaddr, self.const_i64(32)), I32)
        group0 = (
            self.const_i32(1),
            lds32,
            self.trunc(gaddr, I32),
            self.lor(self.land(g_hi, self.const_i32(0x1FFFFFF)), word(2 << 30)),
        )
        # Group 1: flags | tensor dims split 16/16 across words | tile dims |
        # dim-0 stride = row_stride; dim-1 stride = 1, as CK Tile programs rank 2.
        flags = (
            workgroup_mask
            | data_size << 16
            | int(pad_enable) << 20
            | (pad_interval or 0) << 22
            | pad_amount << 25
        )
        group1 = (
            word(flags),
            self.shl(tensor_dim0, c16),
            self.lor(self.lshr(tensor_dim0, c16), self.shl(tensor_dim1, c16)),
            self.lor(self.lshr(tensor_dim1, c16), word(tile_dim0 << 16)),
            self.const_i32(tile_dim1),
            row_stride,
            self.const_i32(1 << 16),
            self.const_i32(0),
        )
        d0 = self.vec_pack([self.readfirstlane(v) for v in group0], I32)
        d1 = self.vec_pack([self.readfirstlane(v) for v in group1], I32)
        zero4 = self.zero_vec(I32, 4)
        return d0, d1, zero4, zero4, self.zero_vec(I32, 8)

    def iglp_opt(self, level: int = 0) -> None:
        """`__builtin_amdgcn_iglp_opt(level)`.

        Asks the AMDGPU scheduler to apply a canned instruction interleaving
        (MFMA / ds_read / ds_write / VMEM) to the scheduling region it sits
        in. ``level`` selects LLVM's strategy (0 = ``MFMASmallGemmOpt``,
        1 = ``MFMASmallGemmSingleWaveOpt``). Placed once at the top of the
        main loop body; it owns the loop schedule, so manual
        ``sched_barrier`` / ``sched_group_barrier`` hints should be
        suppressed when it is used.

        Level 1 needs ROCm 7.11 or newer, the 10.x releases included (LLVM
        commit 576e1affab35): older compilers run out of memory on a region
        with fewer than 4 LDS reads. See known issue 8 in
        ``dsl_docs/architecture/gfx_support_audit.md``.
        """
        self._op("tile.iglp_opt", attrs={"level": int(level)})

    def sched_barrier(self, mask: int = 0) -> None:
        """`__builtin_amdgcn_sched_barrier(mask)`.

        Caps instruction reordering across this point. mask=0 means
        "schedule nothing across this barrier"; non-zero mask allows
        instructions of the specified classes to cross.
        """
        self._op("tile.sched_barrier", attrs={"mask": int(mask)})

    def sched_group_barrier(self, mask: int, count: int, group: int = 0) -> None:
        """`__builtin_amdgcn_sched_group_barrier(mask, count, group)`.

        Tells the scheduler to place `count` instructions of the class
        described by `mask` at this position. Used inside CK's compv4
        HotLoopScheduler to deterministically interleave MFMA, LDS
        reads/writes, and VMEM reads.

        AMD mask bits:
        0x008 = MFMA
        0x020 = VMEM read
        0x040 = VMEM write
        0x100 = DS read
        0x200 = DS write
        """
        self._op(
            "tile.sched_group_barrier",
            attrs={"mask": int(mask), "count": int(count), "group": int(group)},
        )

    def s_setprio(self, level: int) -> None:
        """`__builtin_amdgcn_s_setprio(level)`. level in 0..3."""
        if level < 0 or level > 3:
            raise ValueError("s_setprio level must be in 0..3")
        self._op("tile.s_setprio", attrs={"level": int(level)})

    def trap(self) -> None:
        """Abort the kernel: ``call void @llvm.trap()`` (HIP
        ``__builtin_trap()``), which the AMDGPU backend emits as ``s_trap 2``
        or, on some processors, as its simulated trap. Which processors, and
        what a taken trap does on each host, is stated in the ``tile.trap``
        section of ``dsl_docs/reference/op_vocabulary.md``.

        A taken trap does not let the process carry on, so a trap is the last
        resort, for a condition the host checks before the launch and that
        must still never reach a memory access on the device. Put it under a
        branch on that condition (``scf_if``). A check the process must
        survive belongs on the host, before the launch, not in a trap.
        """
        self._op("tile.trap")

    # ----- buffer resources + async DRAM->LDS -----

    def global_ptr_add(self, ptr: Value, byte_off: Value) -> Value:
        """Return ``ptr + byte_off`` as a new global pointer (same type).

        Lowers to ``getelementptr inbounds i8, ptr addrspace(1) ptr,
        i64 byte_off`` (the offset is zero-extended to i64 if needed).
        This is the enabler for 64-bit paged-KV addressing: by folding a
        block's ``physical_block * stride`` (which overflows the i32 buffer
        voffset above a ~2 GiB cache) into a per-block 64-bit buffer
        *base*, the remaining within-block voffset stays small. Without
        this the tiled attention kernel silently corrupts loads once the
        paged cache exceeds 2 GiB (~65 K bf16 / ~131 K fp8 blocks).
        """
        return self._op(
            "tile.global_ptr_add",
            [ptr, byte_off],
            [ptr.type],
            result_name_hint="gptr",
        ).result

    def global_ptr_offset(self, ptr: Value, byte_off: Value) -> Value:
        """Return ``ptr`` moved by ``byte_off`` bytes as a new global pointer
        (same type), which may point outside the allocation ``ptr`` points into.

        Lowers to ``getelementptr i8, ptr addrspace(1) ptr, i64 byte_off``
        without ``inbounds``. :meth:`global_ptr_add` promises the compiler that
        its result stays inside the allocation (a result outside it is poison,
        and the compiler may fold on that promise); this op makes no such
        promise. Use it for an address that may land outside the tensor: one
        that is only compared, converted to an integer, or handed to a buffer
        descriptor that range-checks every access. ``byte_off`` is i64 and may
        be negative; widen an i32 offset with :meth:`sext` or :meth:`zext`.
        """
        error = _global_ptr_offset_error(ptr.type, byte_off.type)
        if error:
            raise TypeError(error)
        return self._op(
            "tile.global_ptr_offset",
            [ptr, byte_off],
            [ptr.type],
            result_name_hint="gptr",
        ).result

    def global_ptr_to_i64(self, ptr: Value) -> Value:
        """Return the 64-bit address of a global pointer (``ptrtoint``)."""
        error = _global_ptr_to_i64_error(ptr.type)
        if error:
            raise TypeError(error)
        return self._op(
            "tile.global_ptr_to_i64",
            [ptr],
            [I64],
            result_name_hint="gaddr",
        ).result

    def buffer_rsrc(self, ptr: Value, num_bytes: Value) -> Value:
        """Build an AMDGPU 128-bit buffer resource descriptor.

        Wraps `@llvm.amdgcn.make.buffer.rsrc.p1(ptr, stride=0,
        num_records=num_bytes, flags=0)`. The returned token is opaque
        (typed `<4 x i32>` here for printing; LLVM internally treats it
        as `ptr addrspace(8)`) and is consumed by `buffer_load_vN` and
        `async_buffer_load_lds`.
        """
        return self._op(
            "tile.buffer_rsrc",
            [ptr, num_bytes],
            [VectorType(I32, 4)],
            result_name_hint="rsrc",
        ).result

    def buffer_load_vN(
        self, rsrc: Value, voffset: Value, soffset: Value, dtype: "Type", n: int
    ) -> Value:
        """Dtype-generic vectorised `raw_ptr_buffer_load` of N elements.

        ``dtype`` is any scalar whose width is whole bytes (i8, u8, fp8, bf8,
        i16, f16, bf16, i32, f32, i64, f64), and the ``n`` elements together
        move 1, 2, 4, 8 or 16 bytes. The access is one ``i8``, ``i16``,
        ``i32``, ``<2 x i32>`` or ``<4 x i32>`` load, bitcast to the
        ``<n x dtype>`` result. The HIP lowering has no vector type for u8 or
        i64 elements, so those two lower through LLVM only.

        Out of range bytes read 0. The hardware checks an access of 4 bytes
        or more per 4-byte component and a 1- or 2-byte access whole, so a
        load that straddles the end of the buffer keeps only its whole
        in-range components, and only a 1- or 2-byte load reads a last
        element that ends off a 4-byte boundary.

        Attrs: ``elem_type``, and ``dwords`` for an access of whole dwords.
        Both lowerings take the access width from the result type.
        """
        nbytes = _buffer_access_bytes("buffer_load_vN", dtype, n)
        attrs: dict[str, Any] = {}
        if nbytes >= 4:
            attrs["dwords"] = nbytes // 4
        attrs["elem_type"] = dtype.name
        return self._op(
            "tile.buffer_load_vN",
            [rsrc, voffset, soffset],
            [VectorType(dtype, n)],
            attrs=attrs,
            result_name_hint=f"bl{n}",
        ).result

    def buffer_load_vN_f16(
        self, rsrc: Value, voffset: Value, soffset: Value, dwords: int
    ) -> Value:
        """Vectorised `raw_ptr_buffer_load`. dwords in {1,2,4}; each
        dword is two halves. Bounds-checked: an out-of-range voffset
        returns 0 (the runbook §6.1 lever for tail-safe loads).
        """
        if dwords not in (1, 2, 4):
            raise ValueError(f"buffer_load dwords must be 1, 2, or 4 (got {dwords})")
        halves = dwords * 2
        return self._op(
            "tile.buffer_load_vN_f16",
            [rsrc, voffset, soffset],
            [VectorType(F16, halves)],
            attrs={"dwords": int(dwords)},
            result_name_hint=f"bl{halves}",
        ).result

    def buffer_load(
        self, rsrc: Value, voffset: Value, soffset: Value, dtype: "Type"
    ) -> Value:
        """Dtype-generic scalar buffer load (single element, OOB-clamped).

        Supported dtypes: f16, bf16 (2-byte → i16 intrinsic),
        f32 / i32 (4-byte → i32 intrinsic).
        """
        _elem_bytes = {"f16": 2, "bf16": 2, "f32": 4, "i32": 4}
        if dtype.name not in _elem_bytes:
            raise ValueError(f"buffer_load: unsupported dtype {dtype.name!r}")
        return self._op(
            "tile.buffer_load",
            [rsrc, voffset, soffset],
            [dtype],
            attrs={"elem_type": dtype.name},
            result_name_hint="bl1",
        ).result

    def buffer_load_f16(self, rsrc: Value, voffset: Value, soffset: Value) -> Value:
        """Scalar f16 buffer load via `raw_ptr_buffer_load_u16` + bitcast.

        Used by the convolution kernel's epilogue and any path that
        wants a per-lane single-half load via buffer descriptor
        (the OOB-clamping protection).
        """
        return self._op(
            "tile.buffer_load_f16",
            [rsrc, voffset, soffset],
            [F16],
            result_name_hint="bl1",
        ).result

    def buffer_load_f16_d16(self, rsrc: Value, voffset: Value, soffset: Value) -> Value:
        """D16-form scalar half buffer load: ``raw_ptr_buffer_load.f16``
        returns `half` directly (no i16 + bitcast round-trip). Port of the
        pinned PR9710 ``tile.buffer_load_f16_d16`` op.
        """
        return self._op(
            "tile.buffer_load_f16_d16",
            [rsrc, voffset, soffset],
            [F16],
            result_name_hint="bld16",
        ).result

    def buffer_load_bf16(self, rsrc: Value, voffset: Value, soffset: Value) -> Value:
        """Scalar bf16 buffer load via `raw_ptr_buffer_load_u16` + bitcast.

        OOB voffset returns 0 (hardware clamp via buffer descriptor).
        """
        return self._op(
            "tile.buffer_load_bf16",
            [rsrc, voffset, soffset],
            [BF16],
            result_name_hint="bl1",
        ).result

    def buffer_load_vN_bf16(
        self, rsrc: Value, voffset: Value, soffset: Value, dwords: int
    ) -> Value:
        """Vectorised bf16 buffer load. dwords in {1,2,4}; each dword
        holds two bf16 elements. OOB voffset returns 0."""
        if dwords not in (1, 2, 4):
            raise ValueError(
                f"buffer_load_vN_bf16 dwords must be 1, 2, or 4 (got {dwords})"
            )
        halves = dwords * 2
        return self._op(
            "tile.buffer_load_vN_bf16",
            [rsrc, voffset, soffset],
            [VectorType(BF16, halves)],
            attrs={"dwords": int(dwords)},
            result_name_hint=f"bl{halves}",
        ).result

    def buffer_store_vN_f16(
        self,
        rsrc: Value,
        voffset: Value,
        soffset: Value,
        value: Value,
        dwords: int,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Vectorised `raw_ptr_buffer_store`. dwords in {1,2,4}; each
        dword is two halves. Out-of-range voffsets are *silently
        dropped* by the AMD buffer rsrc — the runbook §6.2 lever
        ("vectorise the epilogue") for tail-safe stores.

        ``cachepolicy`` is the intrinsic's aux immediate (on gfx12: bits[0:2]
        = th, bits[3:4] = scope; 1 = ``th:TH_STORE_NT``). 0 records nothing.
        """
        if dwords not in (1, 2, 4):
            raise ValueError(f"buffer_store dwords must be 1, 2, or 4 (got {dwords})")
        self._op(
            "tile.buffer_store_vN_f16",
            [rsrc, voffset, soffset, value],
            attrs=_with_cachepolicy(
                {"dwords": int(dwords)}, "buffer_store_vN_f16", cachepolicy
            ),
        )

    def buffer_store_f16(
        self,
        rsrc: Value,
        voffset: Value,
        soffset: Value,
        value: Value,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Single-half buffer store, OOB-clamped. The epilogue path
        for per-lane direct stores (4 halves per accumulator slot)
        uses this when the kernel layout doesn't align to a 32-bit
        vector boundary. ``cachepolicy`` as for :meth:`buffer_store_vN_f16`."""
        self._op(
            "tile.buffer_store_f16",
            [rsrc, voffset, soffset, value],
            attrs=_with_cachepolicy(None, "buffer_store_f16", cachepolicy),
        )

    def buffer_store_bf16(
        self,
        rsrc: Value,
        voffset: Value,
        soffset: Value,
        value: Value,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Single bf16 buffer store via raw_ptr_buffer_store.i16, OOB-dropped.
        ``cachepolicy`` as for :meth:`buffer_store_vN_f16`."""
        self._op(
            "tile.buffer_store_bf16",
            [rsrc, voffset, soffset, value],
            attrs=_with_cachepolicy(None, "buffer_store_bf16", cachepolicy),
        )

    def buffer_store_vN_bf16(
        self,
        rsrc: Value,
        voffset: Value,
        soffset: Value,
        value: Value,
        dwords: int,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """Vectorised bf16 buffer store. dwords in {1, 2, 4}; each dword
        holds two bf16 elements. OOB voffsets are silently dropped.
        ``cachepolicy`` as for :meth:`buffer_store_vN_f16`."""
        if dwords not in (1, 2, 4):
            raise ValueError(
                f"buffer_store_vN_bf16 dwords must be 1, 2, or 4 (got {dwords})"
            )
        self._op(
            "tile.buffer_store_vN_bf16",
            [rsrc, voffset, soffset, value],
            attrs=_with_cachepolicy(
                {"dwords": int(dwords)}, "buffer_store_vN_bf16", cachepolicy
            ),
        )

    def buffer_store_f32(
        self, rsrc: Value, voffset: Value, soffset: Value, value: Value
    ) -> None:
        """Single f32 buffer store via raw_ptr_buffer_store.i32, OOB-dropped."""
        self._op(
            "tile.buffer_store_f32",
            [rsrc, voffset, soffset, value],
        )

    def buffer_store_vN_f32(
        self, rsrc: Value, voffset: Value, soffset: Value, value: Value, n: int
    ) -> None:
        """Vectorised f32 buffer store. n in {1, 2, 4}; each f32 = 1 dword.
        OOB voffsets are silently dropped (buffer rsrc bounds-check)."""
        if n not in (1, 2, 4):
            raise ValueError(f"buffer_store_vN_f32 n must be 1, 2, or 4 (got {n})")
        self._op(
            "tile.buffer_store_vN_f32",
            [rsrc, voffset, soffset, value],
            attrs={"dwords": int(n)},
        )

    def buffer_store_vN(
        self, rsrc: Value, voffset: Value, soffset: Value, value: Value
    ) -> None:
        """Dtype-generic vectorised `raw_ptr_buffer_store` of a vector value.

        The store twin of :meth:`buffer_load_vN`: ``value`` is a vector of any
        scalar whose width is whole bytes, 1, 2, 4, 8 or 16 bytes in all. It is
        bitcast to one ``i8``, ``i16``, ``i32``, ``<2 x i32>`` or ``<4 x i32>``
        and stored with the matching raw buffer store.

        Out of range bytes are not written. The hardware checks a store of 4
        bytes or more per 4-byte component and a 1- or 2-byte store whole: a
        store that straddles the end of the buffer writes only its whole
        in-range components and leaves every other byte untouched.
        """
        _buffer_vector_bytes("buffer_store_vN", "value", value.type)
        self._op("tile.buffer_store_vN", [rsrc, voffset, soffset, value])

    def buffer_atomic_fadd_f32(
        self,
        rsrc: Value,
        voffset: Value,
        soffset: Value,
        value: Value,
        *,
        cachepolicy: int = 0,
    ) -> None:
        """f32 atomic add through a buffer resource (``raw_ptr_buffer_atomic_fadd``).

        ``voffset`` / ``soffset`` are byte offsets. Callers must guard invalid
        offsets (e.g. with ``scf_if``) instead of steering them out of range:
        unlike a buffer load, which reads 0 there, a buffer atomic at the
        out-of-range sentinel offset faults on gfx1250. ``cachepolicy`` is the raw
        immediate the intrinsic takes -- on gfx12+ bits [2:0] are th and [4:3]
        scope, e.g. :data:`CPOL_ATOMIC_CASCADE_DEV`. The returned pre-add value
        is discarded, so the backend selects the no-return form.
        """
        # _check_cachepolicy coerces with int(); refuse what it would round.
        if isinstance(cachepolicy, bool) or not isinstance(cachepolicy, int):
            raise ValueError(
                f"buffer_atomic_fadd_f32 cachepolicy must be an int, got {cachepolicy!r}"
            )
        self._op(
            "tile.buffer_atomic_fadd_f32",
            [rsrc, voffset, soffset, value],
            attrs={
                "cachepolicy": _check_cachepolicy("buffer_atomic_fadd_f32", cachepolicy)
            },
        )

    def zero_vec_f16(self, n: int) -> Value:
        """A `<n x half>` zero constant — the canonical "mask out OOB
        load" value, and the canonical "padding" value for direct
        conv kernels (the boundary cells of a 3x3 input get masked
        through this when the validity predicate flips false)."""
        if n <= 0:
            raise ValueError(f"zero_vec_f16 needs positive n, got {n}")
        return self.zero_vec(F16, n)

    def async_buffer_load_lds(
        self,
        rsrc: Value,
        lds_ptr: Value,
        voffset: Value,
        soffset: Value,
        dwords: int,
        coherency: int = 0,
    ) -> None:
        """Async DRAM->LDS copy via `raw_ptr_buffer_load_lds`.

        dwords in {1, 3, 4} on gfx950 (4, 12, or 16 bytes per lane).
        Each lane writes lane-contiguously into `lds_ptr + lane*dwords*4`
        — see runbook §6.3: swizzle must be expressed in *address
        arithmetic*, not by passing an arbitrary per-lane LDS pointer.

        Completion is signalled via the VMEM counter; consumers must
        place an `s_waitcnt(vmcnt=0)` before reading the LDS.

        ``coherency`` selects AUX-bit cache-coherence hints — see
        :data:`CACHE_ALL` / :data:`CACHE_GLOBAL` /
        :data:`CACHE_STREAM` / :data:`NON_TEMPORAL`.
        """
        if dwords not in (1, 3, 4):
            raise ValueError(
                f"async_buffer_load_lds dwords must be 1, 3, or 4 (got {dwords})"
            )
        if coherency not in (0, 1, 2, 3):
            raise ValueError(f"coherency must be 0..3 (got {coherency})")
        self._op(
            "tile.async_buffer_load_lds",
            [rsrc, lds_ptr, voffset, soffset],
            attrs={"dwords": int(dwords), "aux": int(coherency)},
        )

    def global_load_lds(
        self,
        src_ptr: Value,
        byte_off: Value,
        lds_addr: Value,
        size_bytes: int,
        coherency: int = 0,
    ) -> None:
        """Direct DRAM->LDS DMA via ``llvm.amdgcn.global.load.lds``.

        This is the *flat/global* (non-buffer-descriptor) sibling of
        :meth:`async_buffer_load_lds`. It bypasses the VGPR round-trip
        entirely: each lane issues ``global_load_lds_dword{,x4}`` which
        streams ``size_bytes`` directly from ``src_ptr + byte_off`` (a
        ``ptr addrspace(1)``) into the wave-uniform LDS address
        ``lds_addr`` (an i64, biased per-wave by the caller). No buffer
        resource descriptor is required.

        Parameters
        ----------
        src_ptr
            Global (``addrspace(1)``) base pointer.
        byte_off
            i32 per-lane byte offset into ``src_ptr``; folded as an i8
            GEP so the lane's source address is ``src_ptr + byte_off``.
        lds_addr
            i64 LDS (``addrspace(3)``) destination address. The intrinsic
            writes lane-contiguously starting here, so multi-wave kernels
            MUST bias this by ``wave_id * wave_bytes`` (see
            :meth:`smem_ptr_add`) or waves stomp each other.
        size_bytes
            Bytes per lane: 1, 2, 4 (``global_load_lds_dword``) or — on
            gfx950 — 12 / 16 (``global_load_lds_dwordx3/x4``). 16-byte is
            the wide direct-to-LDS path the pyisa reference uses.
        coherency
            AUX-bit cache-coherence hint (0..3): :data:`CACHE_ALL`,
            :data:`CACHE_GLOBAL`, :data:`CACHE_STREAM`,
            :data:`NON_TEMPORAL`. ``CACHE_ALL`` is the right hint for
            reused weights so they stay resident in L2.

        Completion is signalled via the VMEM counter, exactly like
        :meth:`async_buffer_load_lds`; consumers must place an
        ``s_waitcnt(vmcnt=0)`` before reading the LDS. This only WINS
        when coupled to software-prefetch (the next-tile DMA must be in
        flight during the current MFMAs); issued alone on a
        barrier-bound loop it regresses.
        """
        if size_bytes not in (1, 2, 4, 12, 16):
            raise ValueError(
                f"global_load_lds size_bytes must be 1, 2, 4, 12, or 16 "
                f"(got {size_bytes})"
            )
        if coherency not in (0, 1, 2, 3):
            raise ValueError(f"coherency must be 0..3 (got {coherency})")
        self._op(
            "tile.global_load_lds",
            [src_ptr, byte_off, lds_addr],
            attrs={"size_bytes": int(size_bytes), "aux": int(coherency)},
        )

    # ----- f32 LDS ops (cshuffle epilogue) -----

    def smem_alloc_f32(
        self, shape: Sequence[int], name_hint: str = "smem_f32"
    ) -> Value:
        """`smem_alloc` specialised to f32 — used by the cshuffle
        epilogue to LDS-stage the accumulators before wide global
        stores."""
        return self.smem_alloc(F32, shape, name_hint=name_hint)

    def smem_store_vN_f32(
        self, smem: Value, indices: Sequence[Value], value: Value, n: int
    ) -> None:
        """Store ``value``, ``n`` f32 lanes (n in {1, 2, 4}; a scalar for
        ``n=1``), at ``indices`` of ``smem``. The tile may hold any element type:
        ``indices`` address it in its own elements, and the alignment claim is
        bounded by its row starts in bytes. A value with no type or one that
        does not hold f32 is refused with TypeError, a value of another lane
        count with ValueError."""
        if n not in (1, 2, 4):
            raise ValueError(f"smem_store_vN_f32 n must be 1, 2, or 4 (got {n})")
        refusal = _smem_store_vN_f32_error(
            "smem_store_vN_f32", value.type, len(indices) + 1, n, "n"
        )
        if refusal:
            raise refusal
        self._op(
            "tile.smem_store_vN_f32",
            [smem, *indices, value],
            attrs={"rank": len(indices), "elem_type": "f32", "vec": n},
        )

    def smem_load_vN_f32(self, smem: Value, *indices, n: int = 0) -> Value:
        """Load ``n`` f32 lanes (n in {1, 2, 4}) at ``indices`` of ``smem``.
        The tile may hold any element type, as for :meth:`smem_store_vN_f32`."""
        if n not in (1, 2, 4):
            raise ValueError(f"smem_load_vN_f32 n must be 1, 2, or 4 (got {n})")
        if not indices:
            raise ValueError("smem_load_vN_f32 needs at least one index")
        return self._op(
            "tile.smem_load_vN_f32",
            [smem, *indices],
            [VectorType(F32, n)],
            attrs={"elem_type": "f32", "vec": n, "rank": len(indices)},
            result_name_hint=f"av{n}f32",
        ).result

    # ----- packed f32->f16 conversion + wide global store -----

    def vec_trunc_f32_to_f16(self, v: Value) -> Value:
        """Element-wise `fptrunc <N x float> -> <N x half>` — used by
        the f16-output cshuffle epilogue to pack one MFMA accumulator
        vector into a half vector before LDS write."""
        return self.vec_cast_f32_to(v, F16)

    def vec_trunc_f32_to_bf16(self, v: Value) -> Value:
        """Element-wise `fptrunc <N x float> -> <N x bfloat>` — used by
        the bf16-output cshuffle epilogue."""
        return self.vec_cast_f32_to(v, BF16)

    def vec_cast_f32_to(self, v: Value, target: Type) -> Value:
        """Element-wise `fptrunc <N x float> -> <N x target>`.

        Supports f16 and bf16 output vectors.
        """
        if not isinstance(v.type, VectorType) or v.type.elem.name != "f32":
            raise ValueError("vec_cast_f32_to expects <N x f32>")
        if target.name not in ("f16", "bf16"):
            raise ValueError(f"vec_cast_f32_to unsupported target {target.name}")
        return self._op(
            "vector.trunc_f32_to",
            [v],
            [VectorType(target, v.type.count)],
            attrs={"target": target.name},
            result_name_hint=f"vh{v.type.count}",
        ).result

    def global_store_vN_f16(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        n: int,
        *,
        align: Optional[int] = None,
    ) -> None:
        """Vectorised `<N x half>` global store — the runbook §6.2 lever
        ("Vectorizing the epilogue is often the single largest
        optimization for kernels that already have a good main loop.").
        """
        self.global_store_vN(ptr, idx, value, n, align=align)

    def global_store_vN(
        self,
        ptr: Value,
        idx: Value,
        value: Value,
        n: int,
        *,
        align: Optional[int] = None,
        temporal_hint: TemporalHint = TemporalHint.DEFAULT,
    ) -> None:
        """Vectorised global store of N consecutive elements.

        Supports the full element-type catalog the LLVM lowering already
        emits: ``f16`` / ``bf16`` / ``i16`` (2-byte), ``f32`` / ``i32`` / ``tf32``
        (4-byte), ``f64`` (8-byte, N in {1, 2}), ``i8`` / ``fp8e4m3`` /
        ``bf8e5m2`` (1-byte). Lowers to
        a single ``store <N x elem>`` with the supplied address alignment,
        by default :func:`vector_access_align` (the payload size), a caller
        guarantee about the address after adding idx as for
        ``global_load_vN``; one that is not a positive power of two is refused
        as by :func:`align_attr`.
        Payload width and address alignment are independent; target and
        alignment determine whether the transfer uses one machine instruction.

        ``temporal_hint`` as for ``global_load_vN``: ``TemporalHint.STREAMING``
        means the data is written once; it lowers to LLVM ``!nontemporal``
        (HIP: ``__builtin_nontemporal_store``) and the backend chooses the
        bits per arch (gfx942 / gfx950: ``nt``; other targets are rejected at
        lowering, see ``STREAMING_ARCHS``). ``DEFAULT`` records nothing.
        """
        if n not in (1, 2, 4, 8, 16):
            raise ValueError(f"global_store_vN n must be 1, 2, 4, 8, or 16 (got {n})")
        elem = element_type(value.type)
        elem_name = elem.name
        if elem_name in ("f16", "bf16", "i16", "f32", "i32", "tf32"):
            if n == 16:
                raise ValueError(f"global_store_vN n=16 not supported for {elem_name}")
        elif elem_name == "f64":
            if n > 2:
                raise ValueError(f"global_store_vN n={n} not supported for {elem_name}")
        elif elem_name not in ("i8", "fp8e4m3", "bf8e5m2"):
            raise ValueError(
                "global_store_vN supports f16/bf16/i16/f32/i32/tf32/f64/i8/fp8e4m3/bf8e5m2, "
                f"got {elem_name}"
            )
        attrs = {
            "elem_type": elem_name,
            "vec": n,
            "align": _global_vector_align("memref.global_store_vN", n, elem, align),
        }
        if _streaming(temporal_hint):
            attrs["nontemporal"] = True
        self._op("memref.global_store_vN", [ptr, idx, value], attrs=attrs)

    # ----- atomics (for split-K) -----

    def global_atomic_add_f32(self, ptr: Value, idx: Value, value: Value) -> None:
        """`atomicrmw fadd <ptr addrspace(1)>, float seq_cst` — the
        kernel-side primitive for split-K accumulation. Runbook §4.1
        flags this as the cost the algorithm has to pay; whether it's
        worth it depends on the K/MN ratio.
        """
        self._op(
            "memref.global_atomic_add_f32",
            [ptr, idx, value],
        )

    def store_f16(self, ptr: Value, idx: Value, value: Value) -> None:
        self._op(
            "memref.global_store",
            [ptr, idx, value],
            attrs={"elem_type": "f16", "align": 2},
        )

    def store(
        self,
        value: Value,
        ptr: Value,
        idx: Optional[Value] = None,
        *,
        align: Optional[int] = None,
    ) -> None:
        """Store a scalar ``value`` of any type to ``ptr[idx]`` (default idx 0).

        Unlike :meth:`store_f16` (hardcoded ``half``), this derives the element
        type from ``value`` and lowers through ``memref.global_store_typed``.
        A given ``align`` is checked as in :meth:`global_store`; without one
        the op records none.
        """
        if idx is None:
            idx = self.const_i32(0)
        attrs: dict[str, Any] = {}
        if align is not None:
            attrs["align"] = _checked_align("memref.global_store_typed", align)
        self._op("memref.global_store_typed", [ptr, idx, value], attrs=attrs)

    def ret(self) -> None:
        self._op("cf.return")

    def vec_extract(self, v: Value, i: int) -> Value:
        elem_t = v.type.elem if isinstance(v.type, VectorType) else v.type
        return self._op(
            "vector.extract",
            [v],
            [elem_t],
            attrs={"index": int(i)},
            result_name_hint="e",
        ).result

    def vec_pack(self, components: Sequence[Value], elem: Type) -> Value:
        """Pack N scalars into `<N x elem>` via insertelement chain."""
        n = len(components)
        if n == 0:
            raise ValueError("vec_pack needs at least one component")
        for c in components:
            if c.type != elem:
                raise ValueError(f"vec_pack expected {elem.name}, got {c.type.name}")
        return self._op(
            "vector.pack",
            list(components),
            [VectorType(elem, n)],
            attrs={"elem": elem.name, "vec": n},
            result_name_hint="vp",
        ).result

    def vec_concat(self, a: Value, b: Value) -> Value:
        """Concatenate two equal-typed vectors into a double-width vector."""
        if not isinstance(a.type, VectorType) or not isinstance(b.type, VectorType):
            raise ValueError("vec_concat needs vector inputs")
        if a.type.elem != b.type.elem:
            raise ValueError("vec_concat element types must match")
        n = a.type.count + b.type.count
        return self._op(
            "vector.concat",
            [a, b],
            [VectorType(a.type.elem, n)],
            attrs={"elem": a.type.elem.name, "vec": n},
            result_name_hint="vc",
        ).result

    def vec_insert(self, v: Value, scalar: Value, i: int) -> Value:
        if not isinstance(v.type, VectorType):
            raise ValueError("vec_insert expects vector")
        if scalar.type != v.type.elem:
            raise ValueError("vec_insert scalar type mismatch")
        return self._op(
            "vector.insert",
            [v, scalar],
            [v.type],
            attrs={"index": int(i)},
            result_name_hint="vi",
        ).result

    # ----- control flow -----

    def scf_for(self, lower: Value, upper: Value, step: Value, iv_name: str = "k0"):
        _refuse_declared_name("loop induction variable", iv_name)
        self._refuse_taken_loop_names([f"%{iv_name}"])
        body = Region("body")
        iv = Value(name=f"%{iv_name}", type=lower.type)
        op = Op(
            name="scf.for",
            operands=[lower, upper, step],
            attrs={"iv": iv.name, "iv_type": lower.type.name},
            regions=[body],
        )
        iv.op = op
        self._emit(op)
        return _ForBuilder(self, op, iv, body, [])

    def scf_for_iter(
        self,
        lower: Value,
        upper: Value,
        step: Value,
        iter_args: Sequence[tuple[str, Value]],
        iv_name: str = "k0",
        unroll: bool = False,
        elide_trailing_barrier: bool = True,
    ) -> "_ForBuilder":
        """Create a scf.for loop with iteration arguments.

        Args:
        lower: Loop lower bound
        upper: Loop upper bound
        step: Loop step
        iter_args: Sequence of (name, init_value) for iteration variables
        iv_name: Induction variable name (default: "k0")
        unroll: Loop unrolling hint (default: False)
        - False: emit normal loop
        - True: fully unroll if trip count is compile-time constant
        elide_trailing_barrier: Phase 4 optimization (default: True)
        - True: automatically elide trailing sync() in non-final iterations
        - False: preserve all barriers (for manually optimized kernels)

        No init may be a buffer descriptor (see
        :func:`_loop_carried_descriptor_message`), and no name may be taken by
        another value of this loop or of a loop it is nested in (see
        :func:`_reused_loop_name_message`). Each name must be an identifier
        that is not a C++ keyword and does not end in ``_<digits>`` (see the
        "Value names" note).
        """
        for index, (_, init) in enumerate(iter_args):
            if _is_buffer_descriptor(init):
                raise ValueError(_loop_carried_descriptor_message(index))
        _refuse_declared_name("loop induction variable", iv_name)
        for arg_name, _ in iter_args:
            _refuse_declared_name("loop-carried value", arg_name)
        self._refuse_taken_loop_names(
            [f"%{iv_name}"] + [f"%{arg_name}" for arg_name, _ in iter_args]
        )
        body = Region("body")
        iv = Value(name=f"%{iv_name}", type=lower.type)
        iter_vars: list[Value] = []
        iter_inits: list[Value] = []
        iter_meta: list[dict[str, Any]] = []
        for arg_name, init in iter_args:
            v = Value(name=f"%{arg_name}", type=init.type)
            iter_vars.append(v)
            iter_inits.append(init)
            iter_meta.append({"name": v.name, "type": init.type.name})
        results = [Value(self._fresh("for"), v.type) for v in iter_vars]
        op = Op(
            name="scf.for",
            operands=[lower, upper, step, *iter_inits],
            attrs={
                "iv": iv.name,
                "iv_type": lower.type.name,
                "iter_args": iter_meta,
                "num_iter_args": len(iter_args),
                "unroll": unroll,
                "elide_trailing_barrier": elide_trailing_barrier,
            },
            results=results,
            regions=[body],
        )
        for r in results:
            r.op = op
        iv.op = op
        for v in iter_vars:
            v.op = op
        self._emit(op)
        return _ForBuilder(self, op, iv, body, iter_vars)

    def scf_yield(self, *values: Value) -> None:
        """End the current region by yielding ``values`` to its owner.

        The owner is an ``scf.for`` whose body the yield is directly in, or an
        ``scf.if_else`` with results whose branch it ends; the verifier and the
        lowerings refuse a yield anywhere else (the kernel body, an ``scf.if``,
        an ``scf.if_else`` without results). In an ``scf.for`` body the values
        become the next iteration's iter_args, so none may be a buffer
        descriptor (see :func:`_loop_carried_descriptor_message`).
        """
        if self._current_region_is_loop_body():
            for index, value in enumerate(values):
                if _is_buffer_descriptor(value):
                    raise ValueError(_loop_carried_descriptor_message(index))
        self._op("scf.yield", list(values), [], attrs={"num": len(values)})

    def _refuse_taken_loop_names(self, names: Sequence[str]) -> None:
        """Refuse the names a new ``scf.for`` gives its induction variable and
        carried values (``names``, in that order) when one is already taken by
        a value of a loop the builder is emitting inside, or by an earlier name
        in ``names`` (see :func:`_first_reused_loop_name`)."""
        reused = _first_reused_loop_name(self._enclosing_loop_value_names(), names)
        if reused is not None:
            raise ValueError(_reused_loop_name_message(reused))

    def _enclosing_loop_value_names(self) -> list[str]:
        """The names of the induction variables and carried values of every
        ``scf.for`` the builder is emitting inside, at any depth: each region
        on the stack that is a loop's body (see :func:`_loop_with_body`) makes
        that loop's values (see :func:`_scf_for_value_names`) visible from here.
        """
        names: list[str] = []
        for outer, inner in zip(self._region_stack, self._region_stack[1:]):
            loop = _loop_with_body(outer, inner)
            if loop is not None:
                names.extend(_scf_for_value_names(loop))
        return names

    def _current_region_is_loop_body(self) -> bool:
        """True while the builder is emitting into an ``scf.for`` body."""
        if len(self._region_stack) < 2:
            return False
        return (
            _loop_with_body(self._region_stack[-2], self._region_stack[-1]) is not None
        )

    def static_if(
        self,
        cond: bool,
        then_body: Callable[[], None],
        else_body: Optional[Callable[[], None]] = None,
    ) -> None:
        """Python-time branch for compile-time decisions.

        Unlike Python `if value:` on an SSA `Value`, this API requires a real
        host boolean. Passing a runtime `Value` raises immediately so kernels do
        not accidentally mix host control flow with device control flow.
        """
        if isinstance(cond, Value):
            raise TypeError(
                "static_if expects a Python bool, not an SSA Value; use scf_if for runtime control flow"
            )
        if bool(cond):
            then_body()
        elif else_body is not None:
            else_body()

    def scf_if(self, cond: Value):
        """Runtime branch. Prefer static_if for Python-time decisions."""
        then_r = Region("then")
        op = Op(name="scf.if", operands=[cond], regions=[then_r])
        self._emit(op)
        return _IfBuilder(self, op, then_r)

    def scf_if_else(self, cond: Value, result_types: Sequence[Type] = ()):
        """Runtime if/else branch (converging control flow).

        Both the ``then`` and ``else`` regions converge at the same join
        block, which is the key property that prevents LLVM's
        ``simplifycfg`` from removing ``s_barrier`` / ``s_waitcnt`` calls
        placed inside either branch.  Use this instead of two consecutive
        ``scf_if`` calls when barriers must survive optimization.

        Usage::

            with b.scf_if_else(cond) as (then_ctx, else_ctx):
                with then_ctx:
                    # code executed when cond is true
                    b.sync()
                with else_ctx:
                    # code executed when cond is false
                    b.sync()

        With ``result_types`` the if/else yields one value per type: each
        branch ends in ``scf_yield`` of values of those types, and the
        returned builder's ``results`` are the values of the branch that ran
        (an LLVM ``phi``; in HIP, variables declared before the ``if`` and
        assigned in both branches)::

            branch = b.scf_if_else(ok, result_types=[VectorType(F16, 8)])
            with branch as (then_ctx, else_ctx):
                with then_ctx:
                    b.scf_yield(b.buffer_load_vN(rsrc, voffset, soffset, F16, 8))
                with else_ctx:
                    b.scf_yield(b.zero_vec_f16(8))
            (value,) = branch.results

        Leaving the ``with`` refuses a branch that does not end that way, and
        a branch of an if/else without results that holds an ``scf_yield``.
        """
        for index, result_type in enumerate(result_types):
            refusal = _if_else_result_type_error(index, result_type)
            if refusal is not None:
                raise refusal
        results = [Value(self._fresh("if"), t) for t in result_types]
        then_r = Region("then")
        else_r = Region("else")
        op = Op(
            name="scf.if_else",
            operands=[cond],
            results=results,
            regions=[then_r, else_r],
        )
        for r in results:
            r.op = op
        self._emit(op)
        return _IfElseBuilder(self, op, then_r, else_r)


PURE_OP_NAMES = {
    "arith.constant",
    "arith.constant_vec",
    "arith.add",
    "arith.sub",
    "arith.mul",
    "arith.div",
    "arith.mod",
    "arith.fadd",
    "arith.fsub",
    "arith.fmul",
    "arith.fdiv",
    "arith.fneg",
    "arith.cmp",
    "arith.fcmp",
    "arith.select",
    "arith.assume_range",
    "arith.fmax",
    "arith.fmin",
    "arith.select",
    "arith.and",
    "arith.or",
    "arith.not",
    "arith.smax",
    "arith.smin",
    "arith.zext",
    "arith.sext",
    "arith.trunc",
    "arith.trunc_f32_to_f16",
    "arith.cast_to_f32",
    "arith.cast_f32_to",
    "arith.sitofp_f32",
    "arith.cvt_f32_to_f64",
    "arith.cvt_f64_to_f32",
    "arith.cvt_fp8_to_f32",
    "arith.umax",
    "arith.umin",
    "arith.uitofp_f32",
    "arith.cvt_f32_to_u8_sat",
    "math.exp2",
    "math.ldexp",
    "math.exp2_fast",
    "math.log2",
    "math.rcp",
    "math.rcp_fast",
    "math.sqrt",
    "math.rsqrt",
    "math.tanh",
    "vector.extract",
    "vector.trunc_f32_to_f16",
    "vector.trunc_f32_to",
    "vector.bitcast",
    "vector.add",
    "vector.mul",
    "vector.and",
    "vector.or",
    "vector.shl",
    "vector.lshr",
    "vector.smax",
    "vector.smin",
    "vector.max",
    "vector.cmp",
    "vector.trunc",
    "vector.sext",
    "vector.sum",
    "vector.reduce_max",
    "vector.splat",
    "vector.select",
    "vector.pack",
    "vector.concat",
    "vector.insert",
    "gpu.thread_id",
    "gpu.block_id",
    "gpu.cluster_id",
    "gpu.cluster_workgroup_id",
    "gpu.cluster_workgroup_max_id",
    "gpu.cluster_workgroup_flat_id",
    "gpu.cluster_workgroup_max_flat_id",
    "tile.readfirstlane",
    "tile.pin_sgpr",
    "tile.wave_all",
    "tile.wave_any",
    "tile.wave_ballot",
    "tile.sync_half_block",
    "tile.smem_addr_of",
    "tile.global_addr_of",
    "tile.smem_ptr_add",
    "tile.global_ptr_to_i64",
    "tile.global_ptr_offset",
    "tile.lane_id",
    "tile.ds_bpermute",
    "tile.ds_read_tr16_b64",
    "arith.bitcast",
    "arith.xor",
    "arith.shl",
    "arith.lshr",
    "arith.umul_hi_i32",
    "arith.cvt_bf8_to_f32",
    "arith.cvt_f32_to_fp8",
    "arith.cvt_f32_to_bf8",
    "arith.cvt_f32_to_i8_sat",
    "arith.rint_f32",
    "arith.cvt_pk_f32_fp8x4",
    "arith.cvt_pk_f32_bf8x4",
    "arith.cvt_pk_fp8_f32x4",
    "arith.cvt_pk_bf8_f32x4",
    "arith.cvt_scalef32_pk_f32_fp8",
    "arith.cvt_scalef32_pk_f32_bf8",
    "arith.cvt_scalef32_pk_fp8_f32",
    "arith.cvt_scalef32_pk_bf8_f32",
    "tile.ds_read_tr_b8",
    "tile.ds_swizzle_xor",
    "tile.ds_swizzle",
    "tile.mov_dpp8",
    "tile.quad_perm",
    "tile.wave_reduce",
    "tile.readlane",
    "tile.writelane",
    "tile.permlane16",
    "tile.permlane64",
    "tile.alignbyte",
    "tile.s_wqm",
    "tile.av_load_b128",
    "tile.dpp_xor",
    "tile.permlane32_swap",
    "tile.perm_b32",
    "tile.permlanex16",
    "tile.byte_perm",
}


def is_pure_op_name(name: str) -> bool:
    return name in PURE_OP_NAMES


class _ForBuilder:
    def __init__(
        self,
        parent: IRBuilder,
        op: Op,
        iv: Value,
        body: Region,
        iter_vars: list[Value],
    ) -> None:
        self._parent = parent
        self.op = op
        self.iv = iv
        self.body = body
        self.iter_vars = iter_vars

    def __enter__(self):
        self._parent.push_region(self.body)
        if self.iter_vars:
            return self.iv, list(self.iter_vars)
        return self.iv

    def __exit__(self, exc_type, exc, tb) -> None:
        self._parent.pop_region()

    @property
    def results(self) -> list[Value]:
        return list(self.op.results)


class _IfBuilder:
    def __init__(self, parent: IRBuilder, op: Op, then_region: Region) -> None:
        self._parent = parent
        self.op = op
        self._then = then_region

    def __enter__(self) -> "_IfBuilder":
        self._parent.push_region(self._then)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._parent.pop_region()


class _ThenCtx:
    def __init__(self, parent: IRBuilder, region: Region) -> None:
        self._parent = parent
        self._region = region

    def __enter__(self) -> "_ThenCtx":
        self._parent.push_region(self._region)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._parent.pop_region()


class _ElseCtx:
    def __init__(self, parent: IRBuilder, region: Region) -> None:
        self._parent = parent
        self._region = region

    def __enter__(self) -> "_ElseCtx":
        self._parent.push_region(self._region)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._parent.pop_region()


class _IfElseBuilder:
    """Context manager returned by ``IRBuilder.scf_if_else``."""

    def __init__(
        self,
        parent: IRBuilder,
        op: Op,
        then_region: Region,
        else_region: Region,
    ) -> None:
        self._parent = parent
        self.op = op
        self._then_ctx = _ThenCtx(parent, then_region)
        self._else_ctx = _ElseCtx(parent, else_region)

    def __enter__(self):
        return self._then_ctx, self._else_ctx

    def __exit__(self, exc_type, exc, tb) -> None:
        # The regions were already popped by their own context managers. Once
        # both branches are built, refuse one that does not yield the results.
        if exc_type is None:
            refusal = _if_else_error(self.op)
            if refusal is not None:
                raise refusal

    @property
    def results(self) -> list[Value]:
        """The values the branch that ran yields, one per result type."""
        return list(self.op.results)
