# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pieces the SDPA unified and dense bindings share.

The ``SdpaRequest`` -> ``AttentionRequest`` translation, the band comparison
both gates use to refuse a band their kernels would not compute, the value
checks on carried hints, and the per-operand views the bindings copy through.

The bindings take any array :func:`rocke.runtime.device_array.array_info`
describes -- a torch tensor or a :class:`~rocke.runtime.device_array.DeviceArray`
-- and move data with the runtime's memcpy and memset
(:func:`~rocke.runtime.device_array.copy_elements`,
:func:`~rocke.runtime.device_array.zero_elements`), so they need no torch.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from rocke.core.storage import element_bytes
from rocke.runtime.device_array import (
    ArrayInfo,
    array_info,
    dense_strides,
    host_values,
    strided_view,
)
from rocke.runtime.torch_interop import resolve_stream

from dispatch.attention import AttentionMaskType, AttentionRequest
from dispatch.attention.common import Alignment, AttentionBand, band_right_bound

if TYPE_CHECKING:
    from .common import SdpaRequest, SdpaTensor

__all__ = [
    "ELEMENT_TYPES",
    "Operand",
    "asked_band",
    "band_text",
    "check_dtype",
    "declined_table",
    "dropout_dump_input",
    "dropout_launch_inputs",
    "host_ints",
    "keeps_asked_keys",
    "kept_keys",
    "launch_stream",
    "nonfinite_scale_reject",
    "require_one_device",
    "to_attention_request",
    "usable_in_place",
    "value_rejects",
]

# ``SdpaRequest`` dispatch selectors; only ``"auto"`` is served.
_DISPATCH_PINS = ("algorithm", "spec_id", "tuning_id")

# The rocKE element type (``rocke.core.dtypes`` name) of each request dtype a
# binding reads or allocates: the I/O dtypes, FP32 stats, and the integer
# lengths and ragged offsets.
ELEMENT_TYPES = {
    "fp16": "fp16",
    "bf16": "bf16",
    "fp32": "fp32",
    "int32": "i32",
    "int64": "i64",
}

# Base-pointer alignment, in bytes, the unified and dense kernels declare for
# the operands a binding hands them in place.
_KERNEL_ALIGNMENT = 16


def to_attention_request(req: SdpaRequest) -> AttentionRequest:
    """The ``AttentionRequest`` the attention candidates admit for ``req``.

    ``SdpaRequest.left_bound`` / ``right_bound`` / ``diagonal`` are in the
    same cuDNN/hipDNN band vocabulary as ``AttentionRequest.right_bound`` /
    ``diagonal_alignment``, and hipDNN ``left_bound = L`` keeps the L keys
    ending at the diagonal, which is what ``sliding_window = L`` sees, so the
    left bound passes through unchanged.
    """
    features = req.features()
    if "causal_tl" in features:
        mask_type = AttentionMaskType.TOP_LEFT_CAUSAL
    elif "causal_br" in features:
        mask_type = AttentionMaskType.BOTTOM_RIGHT_CAUSAL
    elif "window" in features:
        mask_type = AttentionMaskType.SLIDING_WINDOW
    else:
        mask_type = AttentionMaskType.NO_MASK

    is_window = mask_type == AttentionMaskType.SLIDING_WINDOW
    # The gates decline a mask together with a probability before translating,
    # so at most one dropout form reaches the attention request.
    drop = req.dropout
    if drop is not None and drop.mask is None and drop.probability is None:
        # The gates decline it (SEM-015); reading it as 0 would run without dropout.
        raise ValueError(
            "dropout without a probability or a mask has no attention request"
        )
    dropout_p = 0.0 if drop is None else drop.probability or 0.0
    return AttentionRequest(
        batch=req.batch,
        nhead_q=req.h_q,
        nhead_k=req.h_k,
        seqlen_q=req.s_q,
        seqlen_k=req.s_kv,
        hdim_q=req.d_qk,
        hdim_v=req.d_v,
        arch=req.arch,
        dtype=req.dtype,
        mask_type=mask_type,
        sliding_window=req.left_bound if is_window and req.left_bound > 0 else 0,
        right_bound=req.right_bound if is_window else -1,
        diagonal_alignment=(
            (1 if req.diagonal == "bottom_right" else 0) if is_window else None
        ),
        use_sinks=req.sink_token is not None,
        use_alibi=req.alibi,
        use_attn_bias=req.bias is not None,
        emit_lse=req.stats is not None,
        dropout_p=dropout_p,
        dropout_mask=drop is not None and drop.mask is not None,
    )


# --- band ----------------------------------------------------------------------


def kept_keys(s_q: int, s_kv: int, top_left: bool, left: int, right: int):
    """Per query row, the first and last key a band keeps (``-1`` unbounded;
    ``left = W`` is FlashAttention's window and keeps W + 1 keys). A row that keeps no key is
    ``(0, -1)``, so two bands keep the same keys iff both arrays are equal.

    A band keeps one contiguous run of keys per row, so this is O(s_q) where
    the dense s_q x s_kv mask would be quadratic.
    """
    d = np.arange(s_q, dtype=np.int64) + (0 if top_left else s_kv - s_q)
    first = np.maximum(d - left, 0) if left >= 0 else np.zeros_like(d)
    last = np.minimum(d + right, s_kv - 1) if right >= 0 else np.full_like(d, s_kv - 1)
    empty = first > last
    return np.where(empty, 0, first), np.where(empty, -1, last)


def asked_band(req: SdpaRequest) -> AttentionBand:
    """The band ``req`` names, in ``AttentionBand`` terms (``left_bound = L``
    keeps L keys there, as in hipDNN)."""
    return AttentionBand(
        left_bound=None if req.left_bound < 0 else req.left_bound,
        right_bound=band_right_bound(req.right_bound),
        alignment=(
            Alignment.TOP_LEFT if req.diagonal == "top_left" else Alignment.BOTTOM_RIGHT
        ),
    )


def keeps_asked_keys(req: SdpaRequest, band: AttentionBand) -> bool:
    """Whether a kernel computing ``band`` keeps the keys ``req`` asks for.

    Bands that differ in form but keep the same keys are equal: full vs
    bottom-right causal at ``s_q == 1`` always, and any other pair (e.g.
    top-left vs bottom-right at ``s_q == s_kv``) only for fixed lengths, since
    with per-sequence lengths the diagonal moves per batch.
    """
    asked = asked_band(req)
    if (band.left_bound, band.right_bound) == (
        asked.left_bound,
        asked.right_bound,
    ) and (band.alignment == asked.alignment or asked.is_full):
        return True
    # One query row per sequence: bottom-right causal keeps every key of each
    # sequence, whatever its length, so it is full attention.
    if (
        asked.is_full
        and req.s_q == 1
        and band.left_bound is None
        and band.right_bound == 0
        and band.alignment == Alignment.BOTTOM_RIGHT
    ):
        return True

    features = req.features()
    if "padded" in features or "ragged" in features:
        return False

    def kept(b: AttentionBand):
        return kept_keys(
            req.s_q,
            req.s_kv,
            b.alignment == Alignment.TOP_LEFT,
            -1 if b.left_bound is None else b.left_bound - 1,
            -1 if b.right_bound is None else b.right_bound,
        )

    (first_a, last_a), (first_b, last_b) = kept(band), kept(asked)
    return np.array_equal(first_a, first_b) and np.array_equal(last_a, last_b)


def band_text(b: AttentionBand) -> str:
    if b.is_full:
        return "full attention"
    return f"left={b.left_bound} right={b.right_bound} " f"{b.alignment.name.lower()}"


# --- declines --------------------------------------------------------------


# Reason text for every feature a routed family (unified, dense) might
# decline, with ``{family}`` filled in by :func:`declined_table`. A reason
# tagged ``NOT_YET_IMPLEMENTED`` names an implementation shortcut (a missing
# reference oracle, an unmapped schema) that nothing about the hardware or
# ABI rules out, as opposed to a permanent kernel/ABI limit; keep a feature's
# wording identical across families unless the kernels genuinely differ on
# it (see each gate's own ``overrides``, e.g. dense's ``d_v_differs``).
_SHARED_DECLINE_REASONS = {
    "kv_heads_differ": "the {family} request has one nhead_k for K and V",
    "dtype_mixed": "the {family} kernels read and write one dtype",
    "compute_dtype": "the {family} kernels accumulate in fp32 only",
    "scale_tensor": "NOT_YET_IMPLEMENTED: the {family} kernels take only a scalar scale",
    "bias": "NOT_YET_IMPLEMENTED: no {family} candidate declares additive-bias support",
    "bias_broadcast": "NOT_YET_IMPLEMENTED: no {family} candidate declares additive-bias support",
    "alibi": "NOT_YET_IMPLEMENTED: no {family} candidate declares alibi support",
    "sinks": "NOT_YET_IMPLEMENTED: no reference oracle for sink tokens",
    "paged": "NOT_YET_IMPLEMENTED: the page-table format is not mapped (see SdpaPaged)",
    "block_mask": "NOT_YET_IMPLEMENTED: the {family} kernels take no block mask",
    "fp8": "NOT_YET_IMPLEMENTED: the {family} kernels take no descale/scale tensors",
    "fp8_s_o": "NOT_YET_IMPLEMENTED: the {family} kernels take no softmax/output quantization",
    "max_sum_exp": "the {family} kernels write only LSE, not max and sum-exp",
}


def declined_table(
    family: str, order: Sequence[str], overrides: Mapping[str, str] = {}
) -> dict:
    """``{feature: "feature: reason"}`` for every feature in ``order``, in
    that order (a gate checks its declines in this order, so the reason it
    reports for a request that fails more than one is deterministic).

    A feature not in ``overrides`` gets the shared reason text with
    ``family`` filled in; one in ``overrides`` gets that text verbatim,
    already carrying its own feature prefix, for a reason specific to this
    family (e.g. dense's ``d_v_differs``, which unified does not decline at
    all -- it carries that feature instead).
    """
    return {
        feature: (
            overrides[feature]
            if feature in overrides
            else f"{feature}: {_SHARED_DECLINE_REASONS[feature].format(family=family)}"
        )
        for feature in order
    }


# --- carried hints -------------------------------------------------------------


def nonfinite_scale_reject(req: SdpaRequest, family: str) -> tuple[bool, str] | None:
    """Decline a NaN or infinite scale; each gate adds its kernels' own range."""
    scale = float(req.scale)
    if not math.isfinite(scale):
        return False, f"scale: the {family} kernels need a finite scale, got {scale}"
    return None


def value_rejects(req: SdpaRequest, family: str) -> tuple[bool, str] | None:
    """Declines for carried features whose value the ``family`` launch cannot
    honor: an MMA mode other than the I/O dtype, a composite implementation
    hint, a dispatch pin, and a padding mask with no lengths."""
    if req.mma_core_mode is not None and req.mma_core_mode != req.dtype:
        return False, (
            f"mma_core_mode: the {family} kernels run MMA in {req.dtype}, "
            f"not {req.mma_core_mode}"
        )
    if req.implementation == "composite":
        return False, "implementation_hint: composite was requested"
    # The launch picks its own kernel (no tuning spec), so a pin would be
    # admitted and then ignored.
    for pin in _DISPATCH_PINS:
        if getattr(req, pin) != "auto":
            return False, (
                f"dispatch_pin: {pin}={getattr(req, pin)!r} is pinned; the "
                f"{family} launch takes only the automatic route"
            )
    if req.tuning_knobs:
        return False, (
            f"dispatch_pin: tuning_knobs are set; the {family} launch takes only "
            "the automatic route"
        )
    if req.padding_mask and req.seq_len_q is None and req.seq_len_kv is None:
        return False, "padded: padding_mask is set but no seq_len tensor is given"
    return _dropout_rejects(req, family)


# hipDNN's seed and offset dtypes; the kernels take an int64 of each.
_DROPOUT_RNG_DTYPES = ("int64", "int32")


def _dropout_rejects(req: SdpaRequest, family: str) -> tuple[bool, str] | None:
    """The probability + seed + offset form the kernels draw their mask from.

    A device INT32 seed or offset is declined rather than copied: the kernels
    read 8 bytes from a device pointer, and widening it would add a copy per
    launch. A by-value one is widened on the host
    (:func:`dropout_launch_inputs`).
    """
    drop = req.dropout
    if drop is None:
        return None
    if drop.mask is not None or drop.scale is not None:
        return _dropout_mask_rejects(req, family)
    p = drop.probability
    if p is None:
        return False, (
            "dropout: a seed or offset without a dropout probability is not a "
            "dropout request hipDNN defines"
        )
    if not (math.isfinite(p) and 0.0 <= p < 1.0):
        return False, (
            f"dropout: the {family} kernels take a probability in [0, 1), got {p}"
        )
    for name in ("seed", "offset"):
        t = getattr(drop, name)
        if t is None:
            return False, (
                f"dropout: probability {p} needs both a seed and an offset tensor; "
                f"the {name} is missing"
            )
        if t.dtype not in _DROPOUT_RNG_DTYPES or t.volume != 1 or t.ragged:
            return False, (
                f"dropout: the {name} must be one INT64 or INT32 element, got "
                f"{t.dtype} of dims {t.dims}"
            )
        if t.dtype == "int32" and not t.by_value:
            return False, (
                f"dropout: NOT_YET_IMPLEMENTED: the {family} kernels read a device "
                f"{name} as int64; "
                f"a device INT32 {name} is not supported"
            )
        if t.dtype == "int64" and not t.by_value and t.alignment < 8:
            return False, (
                f"dropout: the device {name} is {t.alignment}-byte aligned; the "
                f"{family} kernels declare an 8-byte aligned pointer"
            )
    return _dropout_dump_rejects(req, family, p)


def _dropout_dump_rejects(req: SdpaRequest, family: str, p: float):
    """The dump a separate kernel writes after the attention launch: the dense
    FLOAT keep mask at the declared extents, also for ragged and padded graphs
    (SdpaSemanticsRegister SEM-015)."""
    dump = req.dropout.rng_dump
    if dump is None:
        return None
    if p == 0.0:
        return False, (
            f"dropout: NOT_YET_IMPLEMENTED: the {family} launch dumps no mask at "
            "probability 0"
        )
    expected = (req.batch, req.h_q, req.s_q, req.s_kv)
    if dump.dtype != "fp32" or dump.dims != expected or dump.ragged:
        return False, (
            f"dropout: the rng_dump must be FLOAT of dims {expected} "
            f"([B, H_q, Sq, Skv]), got {dump.dtype} of dims {dump.dims}"
        )
    row_major = dense_strides(expected)
    if any(d > 1 and s != r for d, s, r in zip(dump.dims, dump.strides, row_major)):
        return False, (
            f"dropout: the {family} launch writes a contiguous rng_dump, got "
            f"strides {dump.strides}"
        )
    if dump.alignment < 4:
        return False, (
            f"dropout: the rng_dump is {dump.alignment}-byte aligned; the dump "
            "kernel declares a 4-byte aligned pointer"
        )
    return None


def _dropout_mask_rejects(req: SdpaRequest, family: str):
    """hipDNN's explicit form (SdpaSemanticsRegister SEM-015): a FLOAT mask
    ``[B|1, H_q|1, Sq, Skv]`` that multiplies P, and a one-element FLOAT scale.
    The kernels index the mask by batch, head, query and key with the key
    stride fixed at 1 (one vector load covers a lane's consecutive keys)."""
    drop = req.dropout
    mask, scale = drop.mask, drop.scale
    if mask is None:
        return False, (
            f"dropout_scale: the {family} kernels take a dropout scale tensor only "
            "with a dropout mask"
        )
    if drop.probability or drop.seed is not None or drop.offset is not None:
        return False, (
            "dropout_mask: a dropout mask with a probability, seed or offset names "
            f"two dropout forms; the {family} kernels take one"
        )
    if drop.rng_dump is not None:
        return False, (
            "dropout_mask: a dropout mask draws nothing, so there is no rng_dump "
            "to write"
        )
    from kernels.common._attention_dropout import DROPOUT_MASK_DTYPE

    if ELEMENT_TYPES.get(mask.dtype) != DROPOUT_MASK_DTYPE:
        return False, (
            f"dropout_mask: the {family} kernels read a {DROPOUT_MASK_DTYPE} mask, "
            f"got {mask.dtype}"
        )
    b, h, s_q, s_kv = mask.dims if len(mask.dims) == 4 else (None,) * 4
    if (
        mask.ragged
        or b not in (1, req.batch)
        or h not in (1, req.h_q)
        or (s_q, s_kv) != (req.s_q, req.s_kv)
    ):
        return False, (
            f"dropout_mask: the mask must have dims [B|1, H_q|1, Sq, Skv] of "
            f"{(req.batch, req.h_q, req.s_q, req.s_kv)}, got {mask.dims}"
        )
    if s_kv > 1 and mask.strides[3] != 1:
        return False, (
            f"dropout_mask: NOT_YET_IMPLEMENTED: the {family} kernels read the mask "
            "with key stride 1, "
            f"got strides {mask.strides}"
        )
    elem_bytes = element_bytes(mask.dtype)
    if mask.alignment < elem_bytes:
        return False, (
            f"dropout_mask: the mask is {mask.alignment}-byte aligned; the "
            f"{family} kernels declare a {elem_bytes}-byte aligned pointer"
        )
    if scale is None:
        return False, (
            "dropout_scale: a dropout mask needs a one-element fp32 dropout "
            "scale; it is missing"
        )
    if scale.dtype != "fp32" or scale.volume != 1 or scale.ragged:
        return False, (
            f"dropout_scale: the scale must be one fp32 element, got {scale.dtype} "
            f"of dims {scale.dims}"
        )
    if not scale.by_value and scale.alignment < 4:
        return False, (
            f"dropout_scale: the device scale is {scale.alignment}-byte aligned; "
            f"the {family} kernels declare a 4-byte aligned pointer"
        )
    return None


# --- launch --------------------------------------------------------------------


def launch_stream(stream: Any, device: Any, family: str) -> int:
    """The stream a binding's ``launch(stream=...)`` runs on: Torch's current
    stream, whether the caller leaves ``stream`` unset (``None`` or ``0``) or
    names it by handle, as graph capture does.

    Any other stream is refused. The binding's ``pack()`` / ``unpack()`` are
    copies queued on the current stream, and its workspace buffers were
    allocated against the stream current at bind time (see
    ``resolve_stream``), so launching only the kernel on another stream would
    race on those buffers. Without torch the current stream is HIP's null
    stream.
    """
    current = resolve_stream(0, device=device)
    if stream is None or int(stream) in (0, current):
        return current
    raise NotImplementedError(
        f"the {family} SDPA binding cannot honor stream={stream!r}: it packs "
        "and unpacks on the current stream, and its workspace buffers belong "
        "to it; make the stream current (`with torch.cuda.stream(s):`) around "
        "launch() instead"
    )


def dropout_launch_inputs(req: SdpaRequest, tensors: Mapping[str, Any]) -> dict:
    """``dropout_seed`` / ``dropout_offset`` for one launch (``dropout_mask`` /
    ``dropout_scale`` for a mask request, see :func:`_dropout_mask_inputs`), or
    ``{}`` without dropout.

    Read from ``tensors`` on every launch, not once at bind: a training step
    changes them every call. A by-value seed or offset is a Python int (an
    INT32 one widened to int64), a device one a one-element int64 array the
    kernel reads (the runner checks its shape and device). Keys given for a
    request without dropout are ignored: at probability 0 hipDNN does not read
    them either.
    """
    drop = req.dropout
    if drop is None:
        return {}
    if drop.mask is not None:
        return _dropout_mask_inputs(drop, tensors)
    out = {}
    for name in ("seed", "offset"):
        key = f"dropout_{name}"
        desc = getattr(drop, name)
        if tensors.get(key) is None:
            raise ValueError(f"{key}: the request has dropout; pass tensors[{key!r}]")
        value = tensors[key]
        if not desc.by_value:
            check_dtype(key, value, desc)
            out[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(
                f"{key}: the request passes the {name} by value, so it must be an "
                f"int, got {type(value).__name__}"
            )
        value = int(value)
        if desc.dtype == "int32" and not -(1 << 31) <= value < (1 << 31):
            raise ValueError(f"{key}={value} does not fit the request's INT32")
        if desc.dtype == "int64" and not -(1 << 63) <= value < (1 << 63):
            raise ValueError(f"{key}={value} does not fit the request's INT64")
        out[key] = value
    return out


def check_dense_layout(name: str, info, desc: SdpaTensor) -> None:
    """Refuse an array whose shape or non-broadcast strides differ from the
    request's: the kernels read it in place."""
    if info.shape != tuple(desc.dims):
        raise ValueError(
            f"{name}: shape {info.shape} is not the request's dims {desc.dims}"
        )
    for n, got, want in zip(desc.dims, info.strides, desc.strides):
        if n > 1 and got != want:
            raise ValueError(
                f"{name}: strides {info.strides} are not the request's strides "
                f"{desc.strides}"
            )


def _dropout_mask_inputs(drop, tensors: Mapping[str, Any]) -> dict:
    """The caller's mask, checked against its descriptor (dtype, dims, and the
    strides of every non-broadcast dim: the kernels read it in place), and the
    scale: a Python real for a by-value scale, else a one-element FP32 array
    the kernel reads. Read per launch like seed and offset; the runner checks
    devices and the scale's value."""
    for key in ("dropout_mask", "dropout_scale"):
        if tensors.get(key) is None:
            raise ValueError(
                f"{key}: the request has a dropout mask; pass tensors[{key!r}]"
            )
    mask, desc = tensors["dropout_mask"], drop.mask
    check_dtype("dropout_mask", mask, desc)
    check_dense_layout("dropout_mask", array_info(mask), desc)
    scale = tensors["dropout_scale"]
    if drop.scale.by_value:
        if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, numbers.Real):
            raise ValueError(
                "dropout_scale: the request passes the scale by value, so it must "
                f"be a real number, got {type(scale).__name__}"
            )
        scale = float(scale)
    else:
        check_dtype("dropout_scale", scale, drop.scale)
    return {"dropout_mask": mask, "dropout_scale": scale}


def dropout_dump_input(req: SdpaRequest, tensors: Mapping[str, Any]):
    """The caller's ``rng_dump`` array (``tensors["rng_dump"]``), checked
    against its descriptor's dtype, or ``None`` when the request has none.
    Read once, at bind; the binder's dump launch checks the rest."""
    desc = None if req.dropout is None else req.dropout.rng_dump
    dump = tensors.get("rng_dump")
    if desc is None:
        if dump is not None:
            raise ValueError(
                "rng_dump: tensors['rng_dump'] given, but the request has no "
                "rng_dump; it would stay unwritten"
            )
        return None
    if dump is None:
        raise ValueError(
            "rng_dump: the request has an rng_dump; pass tensors['rng_dump']"
        )
    check_dtype("rng_dump", dump, desc)
    return dump


# The caller's arrays the attention launch touches on the device. The lengths
# and ragged offsets are read on the host at bind, so they may live anywhere.
_DROPOUT_DUMP_DISJOINT = (
    *("q", "k", "v", "o", "stats", "bias"),
    *("dropout_seed", "dropout_offset", "dropout_mask", "dropout_scale"),
)


def dropout_dump_others(tensors: Mapping[str, Any]) -> dict[str, Any]:
    """The caller's arrays ``rng_dump`` must share a device with and not
    overlap (``others`` of
    :func:`~kernels.common.attention_dropout_dump.check_dropout_dump`)."""
    return {n: tensors.get(n) for n in _DROPOUT_DUMP_DISJOINT}


# --- operands ------------------------------------------------------------------


def host_ints(array) -> list[int]:
    """The elements of a (device) array as host Python ints."""
    return [int(x) for x in host_values(array).reshape(-1).tolist()]


def check_dtype(name: str, array, desc: SdpaTensor) -> None:
    """Refuse an array whose element type is not the one its descriptor names.

    The one dtype rule for every array a binding reads: operands, stats,
    ``seq_len_*`` and ragged offsets. A lenient read would bind the wrong
    data silently: ``int()`` truncates a float offset (0.5 -> 0), and a copy
    into an FP32 workspace casts FP16 stats.
    """
    want = ELEMENT_TYPES.get(desc.dtype)
    if want is None:
        raise ValueError(f"{name}: no element type for the request's {desc.dtype}")
    got = array_info(array).dtype
    if got != want:
        raise ValueError(f"{name} must be {want} as the request describes, got {got}")


def require_one_device(tensors: Mapping[str, Any]) -> None:
    """Refuse K, V, O or stats on another device than Q (``None``: host
    memory)."""
    device = array_info(tensors["q"]).device
    for name in ("k", "v", "o", "stats"):
        if name in tensors and array_info(tensors[name]).device != device:
            raise ValueError(
                f"{name}: expected an array on device {device}, got "
                f"{array_info(tensors[name]).device}"
            )


def usable_in_place(info: ArrayInfo) -> bool:
    """Whether a binding may hand the memory ``info`` describes to a kernel as
    is: contiguous, with the 16-byte-aligned base pointer the kernels declare
    (a contiguous view one FP16 element into its allocation is not). Anything
    else is copied through a workspace buffer."""
    return info.is_contiguous() and info.data_ptr % _KERNEL_ALIGNMENT == 0


class Operand:
    """Per-batch ``(rows, heads, d)`` views of one operand.

    A dense operand is its logical BHSD array, with the request's strides. A
    ragged operand is its packed buffer plus ``B + 1`` offsets: batch ``b``
    starts at element ``offsets[b] * ragged_offset_multiplier``, as hipDNN
    reads it, and the batch stride is unused. The views are
    :class:`~rocke.runtime.device_array.ArrayInfo` descriptions of the
    operand's memory, which the bindings copy to and from; an in-place view
    is an array of the caller's kind
    (:func:`~rocke.runtime.device_array.strided_view`).
    """

    def __init__(self, name: str, desc: SdpaTensor, array, offsets=None) -> None:
        batch, heads, extent, width = desc.dims
        check_dtype(name, array, desc)
        self.name, self.desc, self.array = name, desc, array
        self.info = info = array_info(array)
        self.heads, self.extent, self.width = heads, extent, width
        self.starts: list[int] | None = None
        self.lengths: list[int] | None = None
        if not desc.ragged:
            check_dense_layout(name, info, desc)
            return
        if offsets is None:
            raise ValueError(f"ragged operand {name!r} needs its ragged offsets")
        if not info.is_contiguous():
            raise ValueError(f"{name}: a ragged buffer must be contiguous")
        _, s_h, s_s, s_d = desc.strides
        mult = int(desc.ragged_offset_multiplier)
        check_dtype(f"{name}: ragged offsets", offsets, desc.ragged_offset)
        self.starts = [o * mult for o in host_ints(offsets)]
        self.row_strides = (s_s, s_h, s_d)
        if len(self.starts) != batch + 1 or any(x % s_s for x in self.starts):
            raise ValueError(
                f"{name}: ragged offsets must be B + 1 = {batch + 1} whole sequence "
                f"rows, got element starts {self.starts}"
            )
        self.lengths = [(e - s) // s_s for s, e in pairwise(self.starts)]
        if any(n < 0 or n > extent for n in self.lengths):
            raise ValueError(
                f"{name}: ragged lengths {self.lengths} must be in [0, {extent}]"
            )

    def rows(self, b: int, n: int) -> ArrayInfo:
        """Batch ``b``'s first ``n`` rows as ``(n, heads, d)``."""
        shape = (n, self.heads, self.width)
        if self.starts is None:
            s_b, s_h, s_s, s_d = self.info.strides
            return self.info.view(shape, (s_s, s_h, s_d), offset=b * s_b)
        return self.info.view(shape, self.row_strides, offset=self.starts[b])

    def tail(self, b: int, n: int) -> ArrayInfo:
        """Dense batch ``b``'s rows from ``n`` to the extent, as
        ``(heads, extent - n, d)``: the rows past a sequence's length."""
        s_b, s_h, s_s, s_d = self.info.strides
        return self.info.view(
            (self.heads, self.extent - n, self.width),
            (s_h, s_s, s_d),
            offset=b * s_b + n * s_s,
        )

    def bshd(self) -> ArrayInfo:
        """A dense operand as ``[B, S, H, D]`` over its own memory."""
        b, h, s, d = self.info.shape
        s_b, s_h, s_s, s_d = self.info.strides
        return self.info.view((b, s, h, d), (s_b, s_s, s_h, s_d))

    def _in_place(self, shape: tuple[int, ...], rows: ArrayInfo | None = None):
        """The caller's array from its first element as dense ``shape``, when
        the memory that covers (``rows``, by default the dense view itself) is
        :func:`usable_in_place`; else ``None``."""
        strides = dense_strides(shape)
        if not usable_in_place(
            rows if rows is not None else self.info.view(shape, strides)
        ):
            return None
        return strided_view(self.array, shape, strides)

    def packed_view(self, cu: list[int]):
        """A ``(total, heads, d)`` array over the caller's memory when the
        rows already sit packed in token order (packed BSHD at full length, or
        contiguous ragged) and :func:`usable_in_place` allows it, else
        ``None`` (the caller copies through its workspace).
        """
        total, h, d = cu[-1], self.heads, self.width
        if self.starts is None:
            if any(b - a != self.extent for a, b in pairwise(cu)):
                return None
            return self._in_place((total, h, d), self.bshd())
        if self.row_strides != (h * d, d, 1) or any(
            s != c * h * d for s, c in zip(self.starts, cu)
        ):
            return None
        return self._in_place((total, h, d))

    def paged_view(self, lengths: list[int], block: int):
        """A ``(B * S / block, block, heads, d)`` paged-cache array over the
        caller's memory, for the identity block table, when the rows already
        sit there: every batch at full length (``lengths`` all equal the
        extent, a nonzero multiple of ``block``), packed in token order, and
        :func:`usable_in_place`. Else ``None`` and the caller copies into a
        zero-filled cache.

        Full length only: a kernel may read a KV tile's masked trailing rows
        (see the gfx942 4-warp body), and a masked row still reaches P @ V, so
        a NaN the caller left past a sequence's length would leak into O. The
        copy path's zero fill is what makes those rows safe.
        """
        h, d, extent = self.heads, self.width, self.extent
        if extent == 0 or extent % block or any(n != extent for n in lengths):
            return None
        shape = (len(lengths) * extent // block, block, h, d)
        if self.starts is None:
            return self._in_place(shape, self.bshd())
        if self.row_strides != (h * d, d, 1) or any(
            s != b * extent * h * d for b, s in enumerate(self.starts)
        ):
            return None
        return self._in_place(shape)
