# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""
hipdnn_torch.sdpa -- route ``F.scaled_dot_product_attention`` onto hipDNN's fused
attention, forward and backward.

**Passthrough, routed by grad-eligibility.** The override builds the SDPA graph
from Q/K/V's *actual* dims + strides -- whatever layout they arrive in (Q/K/V are
almost always permuted views of a packed QKV buffer, never contiguous BHSD) -- and
submits it, with no ``.contiguous()`` on the operands. A plain call pre-judges
nothing about which shapes an engine can serve and checks no structure (rank, GQA
head counts, D agreement): hipDNN's ``check_support`` / ``execute`` decides, and a
shape no loaded engine claims falls back to native and is counted. A grad-eligible
call is the exception: it is gated before any graph is built, because forward and
backward must land on hipDNN together. The host-only gates in ``_grad_route`` (a
float ``attn_mask`` requiring grad, deterministic algorithms, ``torch.compile``
tracing, ``sdpa_kernel`` forcing MATH, dropout under stream capture) read no operand
layout; the operand gates in ``_operand_route`` (strides, self-overlap, alignment,
and the dropout backend native would pick) run next, on the operands the graphs will
see.

Outputs are fresh dense buffers laid out in an operand's dimension order: O takes
Q's dimension order (with V's head dim), so a BSHD view in gives a BSHD view out and
contiguous BHSD in gives contiguous BHSD out; dQ, dK and dV each take their own
operand's dimension order and shape. Native PyTorch has no single output layout to
match (on ROCm torch 2.15 the math backend returns contiguous BHSD, flash follows
Q, and memory-efficient returns BSHD), so none is copied.

A call is **grad-eligible** -- ``dropout_p > 0``, or grad mode is on and any of
Q/K/V requires grad -- runs forward *and* backward on hipDNN, or both on native,
decided once at forward time: a ``torch.autograd.Function`` wraps a forward graph
with ``set_generate_stats(True)`` and a paired backward graph
(``SdpaBackwardAttributes``), probed together before either runs; either declining
sends the whole call native, so no half-native step is ever counted served (the one
exception is a failed backward *execute* at ``dropout_p == 0``, which recomputes
natively and is counted so). dO is copied into a fresh, aligned buffer in O's layout
first when its strides, overlap, or alignment would otherwise disagree with what the
backward graph declares. A saved Q/K/V/bias/O/stats that a saved-tensor hook (such
as ``save_on_cpu``) returned in another layout is copied back to the strides the
graph declares before launch (``bwd_restride`` in the census). When a saved Q, K, V
or bias needing that copy is declared with gaps (a slice of a packed QKV buffer), it
is copied compact instead and launched against a second cached backward graph
declaring compact strides (``bwd_restride_contig``). Once any one operand needs that
compact copy, Q, K, V and bias are all declared row-major in their logical dimension
order (a broadcast bias axis keeps stride 0), so an operand the gapped path would
launch uncopied is copied too unless it is already row-major. If that graph
declines, at build or execute and at any ``dropout_p``, the decline is logged at
DEBUG and counted (``bwd_contig_declined``), and the operands are copied to the
gapped declared strides and launched against the forward-probed backward graph. A
plain (non grad-eligible) call runs one forward graph under a single census row.

Dropout (``dropout_p != 0``) is always grad-eligible, whatever the grad mode, so a
reentrant checkpoint's no-grad first pass and its later recompute always decide
alike (the no-grad pass runs the stats forward graph directly, without the
``Function``, and discards the stats). Forward and backward share one Philox mask:
the seed/offset come from torch's default CUDA generator for Q's device, advanced by
the same increment native's own chosen backend (``torch._fused_sdp_choice``) would
use, so every other RNG consumer sees the same stream whether the call runs on
hipDNN or natively. ``set_dropout(p, seed, offset)`` carries it in both graphs; a
backend this override cannot mirror (native's math backend, CK-preferred flash,
stream capture, or a torch without ``_fused_sdp_choice``) sends the call native
instead. A grad-eligible call under ``torch.compile`` tracing also goes native; a
plain call is unaffected.

Under CUDA autocast, every CUDA floating operand (Q, K, V, a float ``attn_mask``)
that is not fp64 and not already the autocast dtype is cast to it (a differentiable
``.to()``, so grads return in each operand's own input dtype) on both the plain and
grad-eligible paths, so this override sees exactly what native autocast SDPA would
see. The cast runs only after every decline that needs no copy: the gate, the census
key (from the post-cast dtype, known without casting), ``_grad_route`` and a cached
graph decline all read the uncast operands; ``_operand_route`` and graph building
read the cast ones. A bool mask is never cast (never floating) and is materialized
to the additive bias from the *cast* query's dtype. Native fallbacks are called with
the original, uncast arguments: they run inside the same autocast context, so
native's own dispatch casts them.

Every torch SDPA parameter is translated into the graph:

  * **scale** (or ``1/sqrt(Dqk)`` from the *actual* Dqk) -> ``set_attn_scale``.
  * **is_causal** -> ``set_causal_mask``.
  * **attn_mask** -> ``set_bias`` (an additive score bias). A float mask passes
    through as its own additive tensor at its actual dims/strides; a bool mask is
    materialized to a 0/-inf additive tensor (``True`` keeps, ``False`` masks) --
    an intrinsic, documented materialization, the only way an additive-bias node
    can carry a boolean mask. A float mask requiring grad under grad mode is
    native-only (no dBias support here).

GQA (``H_kv < H_q``) needs no special handling -- it is simply K/V operands with a
smaller head count, described directly; dQ/dK/dV keep their own source tensor's head
count and memory order.
"""

import logging
import math
import threading

from .base import BWD_PREFIX, GRAD_PREFIX, NotApplicable, OpOverride, log

_Q_UID, _K_UID, _V_UID, _O_UID, _BIAS_UID = 1, 2, 3, 4, 5
_STATS_UID, _SEED_UID, _OFFSET_UID = 6, 7, 8
_DO_UID, _DQ_UID, _DK_UID, _DV_UID = 9, 10, 11, 12

# Backend names ``torch._fused_sdp_choice``'s int result maps to through
# ``torch.nn.attention.SDPBackend`` (verified on torch 2.15.0: MATH=0,
# FLASH_ATTENTION=1, EFFICIENT_ATTENTION=2, CUDNN_ATTENTION=3, OVERRIDEABLE=4,
# ERROR=-1), shortened to the tokens ``_dropout_advance`` compares against.
_SDP_BACKEND_TOKENS = {
    "MATH": "MATH",
    "FLASH_ATTENTION": "FLASH",
    "EFFICIENT_ATTENTION": "EFFICIENT",
    "CUDNN_ATTENTION": "CUDNN",
    "OVERRIDEABLE": "OVERRIDEABLE",
    "ERROR": "ERROR",
}

# Guards the CUDA generator's fallback seed/offset draw, used when
# ``philox_state`` is missing: the read-modify-write of a torch ``Generator``'s
# offset is not atomic on its own, unlike ``philox_state``.
_dropout_lock = threading.Lock()


def _output_layout(q_shape, q_stride, dv):
    """Dims to allocate contiguously, and the permutation that turns that
    allocation into a ``[*q_shape[:-1], dv]`` output ordered like Q in memory.

    Dims are sorted outermost-first by Q's stride; ties keep index order, so a
    contiguous Q maps to a contiguous output. Only the order is taken from Q: the
    output is always a fresh dense buffer, so gaps in Q (a slice of a packed QKV
    buffer) are fine. A Q whose elements overlap (a zero stride on a non-unit dim,
    as from ``expand``) has no memory order to copy, so the output is contiguous.
    Pure shape/stride math, so the gates tests can check it without torch.

    Also used, unchanged, to lay out dQ/dK/dV: called on a source tensor's own
    shape/stride with its own last dim, it reproduces that tensor's exact shape in
    its own memory order as a fresh dense allocation.
    """
    shape = (*q_shape[:-1], dv)
    rank = len(shape)
    order = sorted(range(rank), key=lambda i: (-q_stride[i], i))
    span = 1  # elements covered by the dims inner to the current one
    for i in reversed(order):
        if q_shape[i] == 1:
            continue
        if q_stride[i] < span:
            order = list(range(rank))  # overlapping: no order to follow
            break
        span = q_stride[i] * q_shape[i]
    alloc_dims = [shape[i] for i in order]
    inverse = [order.index(i) for i in range(rank)]
    return alloc_dims, inverse


def _view_strides(alloc_dims, inverse=None):
    """Strides of ``torch.empty(alloc_dims).permute(inverse)``, computed purely
    from shape + permutation (no allocation): the row-major strides of the dense
    allocation, read back through ``inverse`` (as :func:`_output_layout` returns
    it); ``inverse=None`` gives the row-major strides of ``alloc_dims`` itself. A
    zero extent counts as 1, as in the strides ``torch.empty`` gives. Used for
    graph descriptors and cache keys, where only the numbers -- never the buffer
    -- are needed before the tensor is actually allocated."""
    rank = len(alloc_dims)
    alloc_stride = [1] * rank
    for i in range(rank - 2, -1, -1):
        alloc_stride[i] = alloc_stride[i + 1] * max(int(alloc_dims[i + 1]), 1)
    if inverse is None:
        return tuple(alloc_stride)
    return tuple(alloc_stride[i] for i in inverse)


def _needs_restride(shape, stride, declared_stride, ptr) -> bool:
    """A tensor must be copied into a fresh, aligned buffer with ``declared_stride``
    when it would otherwise disagree with what a graph declares: True if an axis
    with extent > 1 differs in stride from the declared one, or if its pointer is
    not 16-byte aligned (every tensor is declared with the default alignment). A
    stride difference on a size-1 axis is ignored: only one row's elements are ever
    read on that axis."""
    if ptr % 16 != 0:
        return True
    for extent, s, declared in zip(shape, stride, declared_stride):
        if extent > 1 and s != declared:
            return True
    return False


def _needs_do_copy(do_shape, do_stride, o_stride, do_ptr) -> bool:
    """dO must be copied into a fresh, aligned buffer in O's layout first
    when it would otherwise disagree with what the backward graph declares (O's
    strides): :func:`_needs_restride` against O's strides, or dO self-overlaps
    (stride 0 on an axis with extent > 1, as from ``expand``)."""
    if _needs_restride(do_shape, do_stride, o_stride, do_ptr):
        return True
    return any(extent > 1 and s == 0 for extent, s in zip(do_shape, do_stride))


def _self_overlaps(shape, stride, broadcast_ok=False) -> bool:
    """Whether two distinct elements of a ``shape``/``stride`` tensor share memory:
    the axes with extent > 1, taken innermost-first by stride, must each start past
    the span of the ones inside it. A stride-0 axis (as from ``expand``) overlaps
    unless ``broadcast_ok``, which drops such axes first. Gaps are fine."""
    axes = sorted(
        (s, extent)
        for extent, s in zip(shape, stride)
        if extent > 1 and not (broadcast_ok and s == 0)
    )
    span = 1
    for s, extent in axes:
        if s < span:
            return True
        span = s * extent
    return False


def _restride(torch, t, declared_stride):
    """``(tensor, copied)``: ``t`` itself when it already matches
    ``declared_stride`` (per :func:`_needs_restride`), otherwise a fresh aligned
    copy with exactly ``declared_stride``, gaps included. An axis declared with
    stride 0 (a broadcast ``attn_mask``) is allocated with extent 1 and expanded
    back, since a stride-0 axis of extent > 1 cannot be written."""
    shape = tuple(t.shape)
    if not _needs_restride(shape, tuple(t.stride()), declared_stride, t.data_ptr()):
        return t, False
    dense = tuple(1 if s == 0 else extent for extent, s in zip(shape, declared_stride))
    fixed = torch.empty_strided(dense, declared_stride, dtype=t.dtype, device=t.device)
    fixed.copy_(t[tuple(slice(0, n) for n in dense)])
    return fixed.expand(shape), True


def _has_gaps(shape, stride) -> bool:
    """Whether a non-overlapping ``shape``/``stride`` layout spans more storage
    than its elements fill, as a slice of a packed ``[B, S, 3, H, D]`` QKV buffer
    does: the span ``1 + sum((extent - 1) * stride)`` over the axes with extent > 1
    exceeds their element count. A stride-0 (broadcast) axis is read as extent 1,
    as :func:`_restride` allocates it. Pure shape/stride math."""
    span = 1
    numel = 1
    for extent, s in zip(shape, stride):
        if extent > 1 and s != 0:
            span += (extent - 1) * s
            numel *= extent
    return span > numel


def _compact_strides(shape, declared_stride):
    """Row-major contiguous strides for ``shape`` in its logical dimension order,
    whatever order ``declared_stride`` lays the axes out in, except that an axis
    with extent > 1 declared with stride 0 (a broadcast ``attn_mask``) keeps
    stride 0 and counts as extent 1 in the strides of the axes outside it. The
    compact backward applies it to every one of Q, K, V and bias once any of them
    needs a compact copy, so all of them are declared row-major together."""
    strides = [0] * len(shape)
    step = 1
    for i in range(len(shape) - 1, -1, -1):
        if shape[i] > 1 and declared_stride[i] == 0:
            continue
        strides[i] = step
        step *= shape[i]
    return tuple(strides)


def _dropout_advance(sdp_choice, b, hq, sq, skv):
    """The Philox counter increment that mirrors native's own advance for the
    backend ``torch._fused_sdp_choice`` would pick (``sdp_choice``, one of the
    tokens in :data:`_SDP_BACKEND_TOKENS`), so hipDNN's dropout and native's draw
    from the same generator identically: ``"FLASH"`` -> ``b*hq*32`` (the query head
    count, Hq -- also under GQA, where Hkv is unrelated); ``"EFFICIENT"`` /
    ``"CUDNN"`` -> ``b*hq*sq*skv``; anything else (including ``None``, meaning no
    backend this override can mirror) -> ``None``, the whole call must go native.
    Rounded up to a multiple of 4, as torch's own ``philox_cuda_state`` does."""
    if sdp_choice == "FLASH":
        n = b * hq * 32
    elif sdp_choice in ("EFFICIENT", "CUDNN"):
        n = b * hq * sq * skv
    else:
        return None
    return (n + 3) // 4 * 4


def _unpack_philox(state):
    """Unpack ``Generator.philox_state``'s 3-tuple (seed, offset, intragraph
    offset -- zero outside CUDA-graph capture) into the ``(seed, offset)`` pair
    ``set_dropout`` takes. Host-only (``.item()`` on a CPU int64 tensor, no device
    sync). ``seed`` keeps its signed int64 bit pattern as-is: nothing here widens
    or reinterprets it."""
    seed_t, offset_t, intragraph_t = state
    return int(seed_t.item()), int(offset_t.item()) + int(intragraph_t.item())


def _autocast_cast_needed(is_cuda, is_floating, is_fp64, is_target_dtype) -> bool:
    """Whether an SDPA operand must be cast to the autocast target dtype under
    CUDA autocast: CUDA, floating point, not already fp64 (autocast never
    touches fp64), and not already the target dtype."""
    return is_cuda and is_floating and not is_fp64 and not is_target_dtype


def _needs_autocast_cast(torch, t, target) -> bool:
    """:func:`_autocast_cast_needed` for operand ``t`` (``None`` allowed) and the
    autocast ``target`` dtype (``None`` when CUDA autocast is off). Reads
    attributes only, so the post-cast dtype of every operand is known without
    casting anything."""
    if target is None or t is None:
        return False
    return _autocast_cast_needed(
        t.is_cuda, t.is_floating_point(), t.dtype == torch.float64, t.dtype == target
    )


def _math_forced(torch) -> bool:
    """Whether ``torch.nn.attention.sdpa_kernel`` (or the legacy
    ``torch.backends.cuda.sdp_kernel``) leaves native SDPA no fused backend: flash,
    memory-efficient and cuDNN all disabled, so native runs the math backend.

    Read from the public enable flags the context manager sets, not from
    ``torch._fused_sdp_choice``: at ``dropout_p == 0`` that choice also resolves
    to MATH when the fused backends are enabled but decline this particular input
    (shape, dtype, arch), which would send calls that are not forced to MATH
    native too. A flag probe that is missing or raises reads as "cannot tell",
    never as disabled, so an older torch is never treated as MATH-forced.

    Checked for every grad-eligible call, at any ``dropout_p``
    (:func:`_grad_route`). The backend an ``sdpa_kernel`` pin leaves
    ``torch._fused_sdp_choice`` to pick is read only to mirror native's dropout
    RNG advance (:meth:`SdpaOverride._sdp_choice`), so a pin that leaves any fused
    backend enabled changes no other routing."""
    cuda = getattr(getattr(torch, "backends", None), "cuda", None)
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled"):
        fn = getattr(cuda, name, None)
        if fn is None:
            return False
        try:
            if bool(fn()):
                return False
        except Exception:  # noqa: BLE001 -- a capability probe must never raise
            return False
    return True


def _grad_route(
    q,
    k,
    v,
    attn_mask,
    dropout_p,
    *,
    grad_enabled,
    deterministic,
    warn_only,
    capturing,
    compiling,
    math_forced,
    mask_requires_grad=None,
):
    """The host-only stage of the grad routing, as one pure ``(route, reason)``
    decision that reads no operand layout, so ``_call`` runs it on the caller's
    *uncast* operands before any autocast copy exists. ``route`` is ``"plain"``
    (today's non grad-eligible graph/census), ``"grad"`` (grad-eligible and past
    every host-only decline: :func:`_operand_route` runs next, on the operands
    the graphs will see), or ``"native"`` (``reason`` is one of the census reason
    strings; ``""`` otherwise).

    Only ``requires_grad`` and ``is_floating_point()`` are read from the
    operands. Both agree between an operand and its autocast copy wherever they
    matter: a differentiable ``.to()`` under grad mode requires grad exactly when
    its source does, and grad-eligibility reads ``requires_grad`` only under grad
    mode. Tensors are duck-typed, so tests drive this with fakes, no torch needed.

    A float ``attn_mask`` requiring grad forces native even when Q/K/V do not
    (whenever grad mode is on, or whenever ``dropout_p > 0`` regardless of grad
    mode), so it is checked ahead of -- not gated by -- plain ``q/k/v``
    grad-eligibility.

    ``mask_requires_grad``, when given, overrides reading ``attn_mask``'s own
    ``requires_grad`` here: under autocast, a differentiable ``.to()`` cast
    performed under ``no_grad`` silently drops ``requires_grad`` on the cast
    copy even when the caller's original mask carries it, which would
    otherwise route a reentrant checkpoint's no-grad first pass differently
    from its grad-enabled recompute. ``_call`` passes the *original* mask's
    ``requires_grad`` here for exactly that reason.

    ``math_forced`` (:func:`_math_forced`) sends every grad-eligible call native,
    at any ``dropout_p``: native's math backend is differentiable twice
    (``create_graph=True``), the ``once_differentiable`` hipDNN backward is not.
    A plain call is unaffected.
    """
    if mask_requires_grad is None:
        mask_requires_grad = (
            attn_mask is not None
            and attn_mask.is_floating_point()
            and attn_mask.requires_grad
        )
    mask_requires_grad = (
        mask_requires_grad and attn_mask is not None and (grad_enabled or dropout_p > 0)
    )
    grad_eligible = dropout_p > 0 or (
        grad_enabled and (q.requires_grad or k.requires_grad or v.requires_grad)
    )
    if not grad_eligible and not mask_requires_grad:
        return "plain", ""

    if compiling:
        return "native", "compile: tracing"
    if mask_requires_grad:
        return "native", "grad: attn_mask requires grad"
    # Warn-only deterministic mode serves on hipDNN without emitting torch's
    # nondeterminism warning.
    if (grad_enabled or dropout_p > 0) and deterministic and not warn_only:
        return "native", "grad: deterministic algorithms"
    if math_forced:
        return "native", "sdpa_kernel forces MATH"
    if dropout_p > 0 and capturing:
        return "native", "dropout: stream capturing"

    return "grad", ""


def _operand_route(q, k, v, attn_mask, dropout_p, *, sdp_choice, ck_preferred):
    """The operand stage of the grad routing, for a call :func:`_grad_route`
    already routed ``"grad"``: every remaining native-routing decline that needs
    no graph probe, read from the operands the graphs will see (after any
    autocast cast, whose copies have their own strides and pointers) and from
    ``sdp_choice`` (:meth:`SdpaOverride._sdp_choice` on those operands). Returns
    ``("grad", "")`` (probe both grad-eligible graphs) or ``("native", reason)``.
    Tensors are duck-typed (``.shape``, ``.stride()``, ``.data_ptr()``,
    ``.is_floating_point()``), so tests drive this with fakes, no torch needed."""
    for t in (q, k, v):
        if t.stride()[-1] != 1 or t.stride()[-2] < t.shape[-1]:
            return "native", "operand: stride"

    for t in (q, k, v):
        if _self_overlaps(t.shape, t.stride()):
            return "native", "grad: operand self-overlaps"
    if (
        attn_mask is not None
        and attn_mask.is_floating_point()
        and _self_overlaps(attn_mask.shape, attn_mask.stride(), broadcast_ok=True)
    ):
        return "native", "grad: operand self-overlaps"

    for t in (q, k, v, attn_mask):
        if t is None:
            continue
        if t is attn_mask and not t.is_floating_point():
            continue  # a bool mask is materialized fresh before use, always aligned
        if t.data_ptr() % 16 != 0:
            return "native", "operand: pointer not 16-byte aligned"

    if dropout_p > 0:
        if sdp_choice is None:
            return "native", "dropout: cannot mirror native RNG advance"
        if sdp_choice == "FLASH" and ck_preferred:
            return "native", "dropout: CK flash preferred"
        if sdp_choice not in ("FLASH", "EFFICIENT", "CUDNN"):
            return "native", "dropout: native math backend"

    return "grad", ""


def _dense_non_overlapping(shape, stride) -> bool:
    """torch's ``is_non_overlapping_and_dense`` from shape/stride alone: the axes
    with extent >= 2, innermost-first by stride, tile memory with no gap and no
    overlap. ``Tensor.to(dtype)`` keeps exactly these strides for such a tensor
    (``preserve_format``), so the cast copy's layout is known before casting."""
    required = 1
    for s, extent in sorted((s, n) for n, s in zip(shape, stride) if n >= 2):
        if s != required:
            return False
        required *= extent
    return True


class _CastCopy:
    """Shape/strides/dtype of the copy ``Tensor.to(target)`` makes of a dense,
    non-overlapping operand, without making it: the same shape and strides, the
    target dtype, and a fresh (aligned) allocation. Duck-types what
    :func:`_operand_route` reads."""

    __slots__ = ("shape", "_stride", "dtype")

    def __init__(self, t, target):
        self.shape = tuple(t.shape)
        self._stride = tuple(t.stride())
        self.dtype = target

    def stride(self):
        return self._stride

    def data_ptr(self):
        return 0

    def is_floating_point(self):
        return True


def _eff_scale(scale, d):
    """The attention scale a graph is built with: ``scale``, or ``1/sqrt(D)``."""
    return float(scale) if scale is not None else 1.0 / math.sqrt(int(d))


def _spec(t):
    """``(shape, stride, dtype)`` of an operand, as the graph cache keys hold it."""
    return tuple(t.shape), tuple(t.stride()), t.dtype


def _plain_graph_key(q, k, v, o_stride, eff_scale, is_causal, bias_spec):
    """The plain forward graph's cache key; ``q``/``k``/``v`` are :func:`_spec`
    tuples."""
    return (*q, *k, *v, o_stride, eff_scale, bool(is_causal), bias_spec)


def _bwd_graph_key(
    tag, q, k, v, o_stride, eff_scale, is_causal, dropout_p, bias_spec, grad_strides=()
):
    """A backward graph's cache key; ``q``/``k``/``v`` are :func:`_spec` tuples.
    ``grad_strides`` (the dQ/dK/dV strides) is keyed only where it does not follow
    from the Q/K/V strides already in the key."""
    tail = (o_stride, eff_scale, bool(is_causal), dropout_p, bias_spec)
    return (tag, *q, *k, *v, *tail, *grad_strides)


def _grad_graph_keys(
    q, k, v, o_view_stride, eff_scale, is_causal, dropout_p, bias_spec
):
    """The ``(fwd+stats, bwd)`` cache keys of a grad-eligible call's graph pair;
    ``q``/``k``/``v`` are :func:`_spec` tuples."""
    tail = (o_view_stride, eff_scale, bool(is_causal), dropout_p, bias_spec)
    bwd = _bwd_graph_key(
        "bwd", q, k, v, o_view_stride, eff_scale, is_causal, dropout_p, bias_spec
    )
    return ("fwd+stats", *q, *k, *v, *tail), bwd


def _cached_bwd(
    ov,
    tag,
    q,
    k,
    v,
    o,
    stats,
    grads,
    scale,
    causal,
    dropout_p,
    bias_spec,
    device,
    *,
    key_grads,
):
    """The cached backward graph entry :meth:`SdpaOverride._bwd_graph` builds for
    one set of declared layouts, built through ``ov._cached_graph`` on first use;
    the cache key (:func:`_bwd_graph_key`) and the graph come from the same
    records. ``q``/``k``/``v`` and ``o`` are ``(dims, strides, dtype)`` tuples (dO
    is declared like O), ``stats`` is ``(dims, strides)``, and ``grads`` holds the
    dQ/dK/dV strides, each declared with its source operand's dims and dtype.
    ``key_grads`` puts ``grads`` in the key, as needed wherever they do not follow
    from the Q/K/V strides. ``tag`` starts the key and the not-applicable
    description."""
    q_dims, q_str, q_dtype = q
    k_dims, k_str, k_dtype = k
    v_dims, v_str, v_dtype = v
    o_dims, o_str, o_dtype = o
    stats_dims, stats_str = stats
    dq_str, dk_str, dv_str = grads
    key = _bwd_graph_key(
        tag,
        q,
        k,
        v,
        o_str,
        scale,
        causal,
        dropout_p,
        bias_spec,
        grads if key_grads else (),
    )

    def build():
        return ov._bwd_graph(
            list(q_dims),
            list(q_str),
            q_dtype,
            list(k_dims),
            list(k_str),
            k_dtype,
            list(v_dims),
            list(v_str),
            v_dtype,
            list(o_dims),
            list(o_str),
            o_dtype,
            list(stats_dims),
            list(stats_str),
            list(q_dims),
            list(dq_str),
            list(k_dims),
            list(dk_str),
            list(v_dims),
            list(dv_str),
            scale,
            bool(causal),
            dropout_p,
            bias_spec,
        )

    return ov._cached_graph(
        key,
        build,
        f"{tag} {list(q_dims)}x{list(k_dims)}x{list(v_dims)} {q_dtype}",
        device,
    )


def _cached_decline(
    ov, route, operands, cast_flags, target, bool_dtype, dropout_p, is_causal, scale
):
    """The census reason a call routed ``route`` (``"plain"`` or ``"grad"``) would
    decline with because its graph key is already declined
    (``ov._known_decline``), decided before any autocast copy is made; ``None``
    when the cache does not answer it.

    ``operands`` are the caller's uncast (query, key, value, attn_mask) and
    ``cast_flags`` which of them autocast casts to ``target``. Each cast copy's
    layout is known without casting only for a dense, non-overlapping operand
    (:class:`_CastCopy`); any other cast operand, and a grad call at
    ``dropout_p > 0`` (whose operand stage needs ``_fused_sdp_choice`` on the
    cast operands), return ``None`` and are decided after casting as usual. A
    grad call answers only once its predicted operands pass
    :func:`_operand_route`, and declines on the backward key only when the
    forward graph is already built, exactly as the probe order in ``_call_grad``
    would."""
    if route == "grad" and dropout_p:
        return None
    views = []
    for t, cast in zip(operands, cast_flags):
        if not cast:
            views.append(t)
        elif _dense_non_overlapping(tuple(t.shape), tuple(t.stride())):
            views.append(_CastCopy(t, target))
        else:
            return None
    query, key, value, attn_mask = views
    q_dtype = query.dtype

    bias_spec = None
    if attn_mask is not None:
        if attn_mask.dtype == bool_dtype:
            shape = tuple(attn_mask.shape)
            bias_spec = (shape, _view_strides(shape), q_dtype)
        else:
            bias_spec = _spec(attn_mask)

    q, k, v = _spec(query), _spec(key), _spec(value)
    eff_scale = _eff_scale(scale, q[0][-1])
    alloc_dims, inverse = _output_layout(q[0], q[1], int(v[0][-1]))
    o_stride = _view_strides(alloc_dims, inverse)
    if route == "plain":
        return ov._known_decline(
            _plain_graph_key(q, k, v, o_stride, eff_scale, is_causal, bias_spec)
        )

    stage = _operand_route(
        query, key, value, attn_mask, dropout_p, sdp_choice=None, ck_preferred=False
    )
    if stage[0] != "grad":
        return None
    fwd_key, bwd_key = _grad_graph_keys(
        q, k, v, o_stride, eff_scale, is_causal, dropout_p, bias_spec
    )
    nope = ov._known_decline(fwd_key)
    if nope is not None:
        return f"grad: fwd+stats: {nope}"
    nope = ov._known_decline(bwd_key)
    if nope is not None and ov._is_cached(fwd_key):
        return f"grad: bwd: {nope}"
    return None


def _reraise_checkpoint_stop(torch, ex):
    """Let a non-reentrant ``torch.utils.checkpoint`` recompute's early-stop
    signal through any broad exception catch on this path. The recompute
    forward raises ``_StopRecomputationError`` from inside the saved-tensor pack
    hook that fires on ``ctx.save_for_backward`` (or any autograd save) once
    every tensor the checkpoint still needs has been produced
    (``torch/utils/checkpoint.py``); it is meant to propagate all the way out to
    checkpoint's own ``except _StopRecomputationError: pass`` around the whole
    recompute call. Catching and suppressing it here instead would silently run
    extra ops the recompute no longer needs and defeat the early stop."""
    checkpoint_mod = getattr(torch.utils, "checkpoint", None)
    stop_cls = getattr(checkpoint_mod, "_StopRecomputationError", None)
    if stop_cls is not None and isinstance(ex, stop_cls):
        raise ex


def _bwd_compact_entry(ov, payload, operands, strides, device):
    """The cached backward graph entry for ``operands`` (saved Q, K, V and bias
    or ``None``) launched at ``strides`` (the :func:`_compact_strides` of every
    operand, ``None`` for a missing bias) instead of the forward-time strides,
    built through :func:`_cached_bwd` on first use. Everything else the graph
    declares -- O, dO, stats and dQ/dK/dV -- keeps the layout of the
    forward-probed backward graph, taken from ``payload``, so dQ/dK/dV strides are
    part of the cache key: they follow the forward-time operand order, which the
    launched strides no longer carry."""
    query, key, value, bias = operands
    q_str, k_str, v_str, b_str = strides
    alloc_dims = list(payload["alloc_dims"])
    o_dims = [alloc_dims[i] for i in payload["inverse"]]
    stats_dims = list(payload["stats_dims"])
    bias_spec = (tuple(bias.shape), b_str, bias.dtype) if bias is not None else None
    return _cached_bwd(
        ov,
        "bwd-contig",
        (tuple(query.shape), q_str, query.dtype),
        (tuple(key.shape), k_str, key.dtype),
        (tuple(value.shape), v_str, value.dtype),
        (o_dims, tuple(payload["o_view_stride"]), payload["o_dtype"]),
        (stats_dims, _view_strides(stats_dims)),
        (
            _view_strides(*payload["dq_layout"]),
            _view_strides(*payload["dk_layout"]),
            _view_strides(*payload["dv_layout"]),
        ),
        payload["scale"],
        payload["is_causal"],
        payload["dropout_p"],
        bias_spec,
        device,
        key_grads=True,
    )


def _recompute_native(
    torch, real, query, key, value, bias, is_causal, scale, enable_gqa, do
):
    """A backward execute failure at ``dropout_p == 0`` recomputes dQ/dK/dV
    with the **saved native function** (``real``, never the patched
    ``torch.nn.functional`` attribute, which would re-enter the override) on
    detached, grad-enabled copies of Q/K/V, fed the already-materialized ``bias``
    (equivalent to the user's original mask, bool or float) and ``do`` (the
    logical-shape gradient already computed for the hipDNN attempt). CUDA autocast
    is disabled for the recompute: ``.backward()`` may run inside an autocast region
    with another target dtype, and the gradients must come back in the saved
    operands' own dtype, matching ``do``."""
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        q2 = query.detach().requires_grad_(True)
        k2 = key.detach().requires_grad_(True)
        v2 = value.detach().requires_grad_(True)
        out = real(
            q2,
            k2,
            v2,
            attn_mask=bias,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        dq, dk, dv = torch.autograd.grad(out, (q2, k2, v2), grad_outputs=do)
    return dq, dk, dv


_autograd_fn_cache = {}


def _sdpa_autograd_fn(torch):
    """Build (once per ``torch`` module) the ``autograd.Function`` that runs
    the grad-eligible forward graph and, on ``.backward()``, the paired backward
    graph. Built lazily because subclassing ``torch.autograd.Function`` needs the
    real torch module, which the rest of this file never imports at module level
    (see the module docstring / ``self.state.torch``)."""
    cached = _autograd_fn_cache.get(id(torch))
    if cached is not None:
        return cached

    once_differentiable = torch.autograd.function.once_differentiable

    class _SdpaBackwardFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, bias, seed_t, offset_t, payload):
            ov = payload["ov"]
            device = query.device
            o_dense = torch.empty(
                payload["alloc_dims"], dtype=payload["o_dtype"], device=device
            )
            stats = torch.empty(
                payload["stats_dims"], dtype=torch.float32, device=device
            )

            variant = {
                _Q_UID: query.data_ptr(),
                _K_UID: key.data_ptr(),
                _V_UID: value.data_ptr(),
                _O_UID: o_dense.data_ptr(),
                _STATS_UID: stats.data_ptr(),
            }
            if bias is not None:
                variant[_BIAS_UID] = bias.data_ptr()
            if seed_t is not None:
                variant[_SEED_UID] = seed_t.data_ptr()
                variant[_OFFSET_UID] = offset_t.data_ptr()

            ov._execute(payload["entry_fwd"], variant, device)

            # Counted immediately after a successful execute, before
            # save_for_backward: a non-reentrant torch.utils.checkpoint
            # recompute can raise _StopRecomputationError from inside the
            # saved-tensor pack hook that fires on save_for_backward, once
            # every tensor the checkpoint still needs has been produced. The
            # hipDNN forward has already run by then, so it must be counted
            # here -- waiting until after save_for_backward would lose it to
            # that signal propagating out uncounted.
            #
            # "recompute" is read from payload, not computed here:
            # torch.is_grad_enabled() is unconditionally False inside
            # Function.forward (autograd runs it under its own no-grad guard),
            # so it can never see the caller's real grad mode; _call_grad
            # computes the flag before calling apply() and threads it through.
            recompute_extra = {"recompute": 1} if payload["recompute"] else {}
            dropout_extra = {"dropout": 1} if payload["dropout_p"] else {}
            ov.note_aot(
                payload["grad_key"],
                payload["entry_fwd"]["engine"],
                **recompute_extra,
                **dropout_extra,
                **payload["mask_extras"],
            )
            # From here on the hipDNN forward has run, advanced the generator and
            # been counted, so _call_grad must not rewind, rerun natively or count
            # a native row for anything raised past this point (a saved-tensor
            # pack hook raising inside save_for_backward, such as an out-of-memory
            # pinned allocation under save_on_cpu): it propagates unchanged.
            payload["fwd_executed"] = True

            ctx.save_for_backward(
                query, key, value, o_dense, stats, bias, seed_t, offset_t
            )
            ctx.payload = payload
            return o_dense

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            query, key, value, o_dense, stats, bias, seed_t, offset_t = (
                ctx.saved_tensors
            )
            payload = ctx.payload
            ov = payload["ov"]
            device = query.device
            inverse = payload["inverse"]
            o_view_stride = payload["o_view_stride"]
            dropout_p = payload["dropout_p"]
            bwd_key = payload["bwd_key"]

            # A saved-tensor hook (save_on_cpu, offloading) may hand back tensors
            # whose strides or alignment differ from what the backward graph
            # declares. O and the stats are declared dense in their allocation
            # order, so each is copied back to that layout before launch.
            alloc_dims = list(payload["alloc_dims"])
            stats_dims = list(payload["stats_dims"])
            o_dense, o_copied = _restride(torch, o_dense, _view_strides(alloc_dims))
            stats, stats_copied = _restride(torch, stats, _view_strides(stats_dims))

            # Q/K/V/bias that need a copy are copied to their declared strides,
            # unless one of them is declared with gaps (a slice of a packed QKV
            # buffer): a copy to that layout would allocate the whole gapped span,
            # so all of them are instead launched compact (row-major in logical
            # order, each copied unless already so laid out), against a backward
            # graph declaring compact Q/K/V/bias strides.
            operands = (query, key, value, bias)
            declared = (
                payload["q_stride"],
                payload["k_stride"],
                payload["v_stride"],
                payload["bias_stride"],
            )
            use_compact = any(
                t is not None
                and _has_gaps(tuple(t.shape), s)
                and _needs_restride(tuple(t.shape), tuple(t.stride()), s, t.data_ptr())
                for t, s in zip(operands, declared)
            )

            do = grad_output.permute(inverse)
            if _needs_do_copy(
                tuple(do.shape), tuple(do.stride()), o_view_stride, do.data_ptr()
            ):
                fixed = torch.empty(
                    payload["alloc_dims"], dtype=do.dtype, device=device
                ).permute(inverse)
                fixed.copy_(do)
                do = fixed

            dq_alloc, dq_inv = payload["dq_layout"]
            dk_alloc, dk_inv = payload["dk_layout"]
            dv_alloc, dv_inv = payload["dv_layout"]
            dq = torch.empty(dq_alloc, dtype=query.dtype, device=device).permute(dq_inv)
            dk = torch.empty(dk_alloc, dtype=key.dtype, device=device).permute(dk_inv)
            dv = torch.empty(dv_alloc, dtype=value.dtype, device=device).permute(dv_inv)

            def _variant(q, k, v, b):
                variant = {
                    _Q_UID: q.data_ptr(),
                    _K_UID: k.data_ptr(),
                    _V_UID: v.data_ptr(),
                    _O_UID: o_dense.data_ptr(),
                    _DO_UID: do.data_ptr(),
                    _STATS_UID: stats.data_ptr(),
                    _DQ_UID: dq.data_ptr(),
                    _DK_UID: dk.data_ptr(),
                    _DV_UID: dv.data_ptr(),
                }
                if b is not None:
                    variant[_BIAS_UID] = b.data_ptr()
                if seed_t is not None:
                    variant[_SEED_UID] = seed_t.data_ptr()
                    variant[_OFFSET_UID] = offset_t.data_ptr()
                return variant

            def _recompute(reason, q, k, v, b):
                ov.note_native(bwd_key, reason, level=logging.WARNING)

                def _mark_recompute():
                    row = ov._row(bwd_key)
                    row["bwd_recompute"] = row.get("bwd_recompute", 0) + 1

                ov._locked(_mark_recompute)
                rq, rk, rv = _recompute_native(
                    torch,
                    payload["real"],
                    q,
                    k,
                    v,
                    b,
                    payload["is_causal"],
                    payload["scale"],
                    payload["enable_gqa"],
                    do,
                )
                return rq, rk, rv, None, None, None, None

            extras = {"dropout": 1} if dropout_p else {}
            if o_copied or stats_copied:
                extras["bwd_restride"] = 1

            if use_compact:
                compact = tuple(
                    None if t is None else _compact_strides(tuple(t.shape), s)
                    for t, s in zip(operands, declared)
                )
                # A compact graph that declines, at build or execute, at any
                # dropout_p, is logged and counted, then falls through to the
                # gapped copies below, which run the forward-probed backward graph.
                try:
                    entry = _bwd_compact_entry(ov, payload, operands, compact, device)
                    launched = tuple(
                        None if t is None else _restride(torch, t, s)[0]
                        for t, s in zip(operands, compact)
                    )
                    ov._execute(entry, _variant(*launched), device)
                except NotApplicable as na:
                    log.debug(
                        "sdpa backward: compact graph declined, launching the "
                        "gapped copy on the forward-probed graph: %s",
                        na,
                    )
                    extras["bwd_contig_declined"] = 1
                else:
                    extras["bwd_restride_contig"] = 1
                    ov.note_aot(bwd_key, entry["engine"], **extras)
                    return dq, dk, dv, None, None, None, None

            restrided = False
            relaid = []
            for t, s in zip(operands, declared):
                if t is not None:
                    t, copied = _restride(torch, t, s)
                    restrided = restrided or copied
                relaid.append(t)
            query, key, value, bias = relaid
            if restrided:
                extras["bwd_restride"] = 1
            try:
                ov._execute(
                    payload["entry_bwd"], _variant(query, key, value, bias), device
                )
            except NotApplicable as na:
                if dropout_p:
                    raise
                return _recompute(
                    f"bwd execute failed, recomputed natively: {na}",
                    query,
                    key,
                    value,
                    bias,
                )

            ov.note_aot(bwd_key, payload["entry_bwd"]["engine"], **extras)
            return dq, dk, dv, None, None, None, None

    _autograd_fn_cache[id(torch)] = _SdpaBackwardFunction
    return _SdpaBackwardFunction


class SdpaOverride(OpOverride):
    op_name = "scaled_dot_product_attention"

    def _gate(self, query, key, value, attn_mask, q_dtype):
        """The only legitimate stops: we need device pointers to execute against,
        all on the device the graph runs on, and a dtype the graph builder can
        express. ``q_dtype`` is the query's dtype after any autocast cast (which
        never changes a device), so the gate runs on the caller's uncast operands.
        Everything about size -- B, H, D, S, GQA, causal, mask, dropout -- is built
        into the graph and left to hipDNN.

        A key, value or ``attn_mask`` that is not on the query's CUDA device would
        hand the kernel a host or foreign-device pointer, so the call goes native
        and native SDPA raises its own error for the mismatch."""
        if not query.is_cuda:
            return False, "query not on cuda"  # execute() needs a device pointer
        for name, t in (("key", key), ("value", value), ("attn_mask", attn_mask)):
            if t is not None and (not t.is_cuda or t.device != query.device):
                return False, f"{name} not on query device"
        if q_dtype not in self.state.dtype_map:
            return False, f"dtype {self._tok(q_dtype)} not graph-mappable"
        return True, ""

    def _autocast_cast(self, torch, query, key, value, attn_mask):
        """Under CUDA autocast, cast every CUDA floating operand (query, key,
        value, a float ``attn_mask``) that needs it (:func:`_needs_autocast_cast`)
        to the autocast dtype with a differentiable ``.to()``; a bool mask and
        ``None`` pass through unchanged. Returns ``(query, key, value,
        attn_mask)``, cast or not."""
        target = self._autocast_target(torch)

        def _cast(t):
            return t.to(target) if _needs_autocast_cast(torch, t, target) else t

        return _cast(query), _cast(key), _cast(value), _cast(attn_mask)

    @classmethod
    def _autocast_target(cls, torch):
        """The CUDA autocast dtype, or ``None`` when CUDA autocast is off."""
        if not cls._autocast_enabled(torch):
            return None
        return cls._autocast_target_dtype(torch)

    @staticmethod
    def _autocast_enabled(torch):
        fn = getattr(torch, "is_autocast_enabled", None)
        if fn is None:
            return False
        try:
            return bool(fn("cuda"))
        except TypeError:  # pre-device-generic torch: bare call means CUDA
            return bool(fn())

    @staticmethod
    def _autocast_target_dtype(torch):
        fn = getattr(torch, "get_autocast_dtype", None)
        if fn is None:
            return torch.get_autocast_gpu_dtype()
        try:
            return fn("cuda")
        except TypeError:  # pre-device-generic torch: bare call means CUDA
            return fn()

    @staticmethod
    def _safe_bool(fn):
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001 -- a capability probe must never raise
            return False

    def _sdp_choice(
        self,
        torch,
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    ):
        """The backend name native's own dispatch (``torch._fused_sdp_choice``,
        private) would pick for this call, mapped through ``SDPBackend`` to the
        tokens :func:`_dropout_advance` and :func:`_operand_route` compare against.
        Called on the autocast-cast operands, the dtypes native's own dispatch sees
        under autocast. ``None`` only when the private API is missing or raises --
        not when it resolves to MATH/OVERRIDEABLE/ERROR, which are real
        (non-``None``) tokens so ``_operand_route`` can tell "no mirrorable backend"
        (``None``) apart from "a real backend this override does not serve"
        (``"MATH"`` etc.).

        Called only at ``dropout_p > 0``, and read only to mirror native's dropout
        RNG advance: no other routing reads the backend an ``sdpa_kernel`` pin
        selects. A pin that forces MATH is checked for every grad-eligible call
        instead, by :func:`_math_forced`."""
        fn = getattr(torch, "_fused_sdp_choice", None)
        if fn is None:
            return None
        try:
            backend = fn(
                query,
                key,
                value,
                attn_mask,
                dropout_p,
                is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
            name = torch.nn.attention.SDPBackend(int(backend)).name
        except Exception:  # noqa: BLE001 -- unresolvable choice -> native, not a crash
            return None
        return _SDP_BACKEND_TOKENS.get(name)

    def _ck_preferred(self, torch):
        fn = getattr(torch.backends.cuda, "preferred_rocm_fa_library", None)
        if fn is None:
            return False
        try:
            return fn().name == "Ck"
        except Exception:  # noqa: BLE001
            return False

    def _draw_dropout_state(self, gen, sdp_choice, b, hq, sq, skv):
        """Draw the seed/offset this call's dropout mask uses, advancing ``gen``
        exactly as native's chosen backend would, and return
        ``(seed, offset, offset_before)`` as plain ints -- no device allocation,
        so a caller can capture ``offset_before`` before attempting the
        (separate, allocation-based) :meth:`_dropout_tensors` step, which can
        fail on its own (OOM) after the generator has already advanced."""
        inc = _dropout_advance(sdp_choice, b, hq, sq, skv)
        philox_state = getattr(gen, "philox_state", None)
        if philox_state is not None:
            seed, offset = _unpack_philox(philox_state(inc))
            offset_before = offset
        else:
            with _dropout_lock:
                seed = gen.initial_seed()
                offset_before = gen.get_offset()
                gen.set_offset(offset_before + inc)
            offset = offset_before
            if seed >= (1 << 63):
                # initial_seed() can return the seed as an unsigned 64-bit
                # value; set_dropout's seed tensor is signed int64.
                seed -= 1 << 64
        return seed, offset, offset_before

    def _dropout_tensors(self, torch, seed, offset, device):
        """The device INT64 ``[1]`` tensors ``set_dropout`` takes for the
        ``seed``/``offset`` :meth:`_draw_dropout_state` already drew. A separate
        step from the draw so a caller already holds ``offset_before`` before
        this (the only allocating, OOM-risking part) runs."""
        seed_t = torch.full((1,), seed, dtype=torch.int64, device=device)
        offset_t = torch.full((1,), offset, dtype=torch.int64, device=device)
        return seed_t, offset_t

    def _materialize_bias(self, torch, query, attn_mask):
        """Translate ``attn_mask`` into the additive bias node both the plain and
        grad-eligible graphs set via ``set_bias``: a bool mask (``True`` keeps,
        ``False`` masks) is materialized into a fresh 0/-inf tensor; a float mask
        is used as-is. Returns ``(bias_tensor_or_None, bias_spec_or_None,
        extras)``."""
        if attn_mask is None:
            return None, None, {}
        if attn_mask.dtype == torch.bool:
            bias = torch.zeros(attn_mask.shape, dtype=query.dtype, device=query.device)
            bias.masked_fill_(~attn_mask, float("-inf"))
            extras = {"mask_bool": 1}
        else:
            bias = attn_mask
            extras = {"mask_additive": 1}
        bias_spec = (tuple(bias.shape), tuple(bias.stride()), bias.dtype)
        return bias, bias_spec, extras

    def _new_graph(self, q_dtype):
        """An empty graph with Q's dtype as the IO type and FLOAT compute."""
        st = self.state
        g = st.hipdnn.Graph()
        g.set_io_data_type(st.dtype_map[q_dtype])
        g.set_compute_data_type(st.hipdnn.DataType.FLOAT)
        return g

    def _declare(self, g, name, dims, strides, dtype, uid):
        """Declare a tensor on ``g``; ``dtype`` is the frontend ``DataType``."""
        return g.tensor(
            self.state.hipdnn.Tensor()
            .set_name(name)
            .set_dim(list(dims))
            .set_stride(list(strides))
            .set_data_type(dtype)
            .set_uid(uid)
        )

    def _declare_qkv(
        self,
        g,
        q_dims,
        q_str,
        q_dtype,
        k_dims,
        k_str,
        k_dtype,
        v_dims,
        v_str,
        v_dtype,
    ):
        dtype_map = self.state.dtype_map
        q_t = self._declare(g, "Q", q_dims, q_str, dtype_map[q_dtype], _Q_UID)
        k_t = self._declare(g, "K", k_dims, k_str, dtype_map[k_dtype], _K_UID)
        v_t = self._declare(g, "V", v_dims, v_str, dtype_map[v_dtype], _V_UID)
        return q_t, k_t, v_t

    @staticmethod
    def _set_scale_causal(attrs, scale, causal):
        # Scalar softmax scale. The binding is named ``set_attn_scale`` in newer
        # frontends and ``set_attn_scale_value`` in older ones (same float signature);
        # accept whichever this build exposes -- version skew, not a capability gap.
        _set_scale = (
            getattr(attrs, "set_attn_scale", None) or attrs.set_attn_scale_value
        )
        _set_scale(float(scale))
        attrs.set_causal_mask(bool(causal))

    def _declare_dropout(self, g, attrs, dropout_p):
        # Every FlyDSL forward matcher requires rank 4 (isServablePhiloxTensor with
        # SDPA_RANK in FlydslSdpaDropout.hpp); the backward matcher accepts any rank
        # whose every extent is 1 (checkSeedTensor in FlydslSdpaBwdCommon.hpp), so
        # one rank-4 declaration serves both graphs. The torch-side seed_t/offset_t
        # device tensors stay [1] int64, only the pointer is bound.
        int64 = self.state.hipdnn.DataType.INT64
        seed_t = self._declare(g, "seed", [1] * 4, [1] * 4, int64, _SEED_UID)
        offset_t = self._declare(g, "offset", [1] * 4, [1] * 4, int64, _OFFSET_UID)
        attrs.set_dropout(float(dropout_p), seed_t, offset_t)

    def _declare_bias(self, g, attrs, bias_spec):
        b_dims, b_str, b_dtype = bias_spec
        bias_t = self._declare(
            g, "bias", b_dims, b_str, self.state.dtype_map[b_dtype], _BIAS_UID
        )
        attrs.set_bias(bias_t)

    def _graph(
        self,
        q_dims,
        q_str,
        q_dtype,
        k_dims,
        k_str,
        k_dtype,
        v_dims,
        v_str,
        v_dtype,
        o_dims,
        o_str,
        o_dtype,
        scale,
        causal,
        bias_spec,
    ):
        st = self.state
        hipdnn = st.hipdnn
        g = self._new_graph(q_dtype)
        q_t, k_t, v_t = self._declare_qkv(
            g, q_dims, q_str, q_dtype, k_dims, k_str, k_dtype, v_dims, v_str, v_dtype
        )

        attrs = hipdnn.SdpaAttributes()
        self._set_scale_causal(attrs, scale, causal)
        if bias_spec is not None:
            self._declare_bias(g, attrs, bias_spec)

        o_t = g.sdpa(q_t, k_t, v_t, attrs)[0]  # [o, stats]; stats is None
        o_t.set_dim(list(o_dims))
        o_t.set_stride(list(o_str))
        o_t.set_data_type(st.dtype_map[o_dtype])
        o_t.set_uid(_O_UID)
        o_t.set_output(True)  # terminal output must be non-virtual (MIOpen requires it)
        return g

    def _fwd_stats_graph(
        self,
        q_dims,
        q_str,
        q_dtype,
        k_dims,
        k_str,
        k_dtype,
        v_dims,
        v_str,
        v_dtype,
        o_dims,
        o_str,
        o_dtype,
        stats_dims,
        stats_str,
        scale,
        causal,
        dropout_p,
        bias_spec,
    ):
        """The grad-eligible forward graph. Like :meth:`_graph`, but also
        requests stats (natural-log LSE, FLOAT, packed contiguous, explicit
        dtype) and, at ``dropout_p > 0``, wires ``set_dropout``."""
        st = self.state
        hipdnn = st.hipdnn
        g = self._new_graph(q_dtype)
        q_t, k_t, v_t = self._declare_qkv(
            g, q_dims, q_str, q_dtype, k_dims, k_str, k_dtype, v_dims, v_str, v_dtype
        )

        attrs = hipdnn.SdpaAttributes()
        self._set_scale_causal(attrs, scale, causal)
        attrs.set_generate_stats(True)
        if dropout_p:
            self._declare_dropout(g, attrs, dropout_p)
        if bias_spec is not None:
            self._declare_bias(g, attrs, bias_spec)

        o_t, stats_t = g.sdpa(q_t, k_t, v_t, attrs)
        o_t.set_dim(list(o_dims))
        o_t.set_stride(list(o_str))
        o_t.set_data_type(st.dtype_map[o_dtype])
        o_t.set_uid(_O_UID)
        o_t.set_output(True)
        stats_t.set_dim(list(stats_dims))
        stats_t.set_stride(list(stats_str))
        stats_t.set_data_type(hipdnn.DataType.FLOAT)
        stats_t.set_uid(_STATS_UID)
        stats_t.set_output(True)
        return g

    def _bwd_graph(
        self,
        q_dims,
        q_str,
        q_dtype,
        k_dims,
        k_str,
        k_dtype,
        v_dims,
        v_str,
        v_dtype,
        o_dims,
        o_str,
        o_dtype,
        stats_dims,
        stats_str,
        dq_dims,
        dq_str,
        dk_dims,
        dk_str,
        dv_dims,
        dv_str,
        scale,
        causal,
        dropout_p,
        bias_spec,
    ):
        """The paired backward graph. dO is declared in O's own dims/strides;
        dQ/dK/dV are fresh buffers in each source tensor's own memory order and
        dtype (``_output_layout`` generalised; GQA dK/dV keep Hkv)."""
        st = self.state
        hipdnn = st.hipdnn
        g = self._new_graph(q_dtype)
        q_t, k_t, v_t = self._declare_qkv(
            g, q_dims, q_str, q_dtype, k_dims, k_str, k_dtype, v_dims, v_str, v_dtype
        )
        dtype_map = st.dtype_map
        o_t = self._declare(g, "O", o_dims, o_str, dtype_map[o_dtype], _O_UID)
        do_t = self._declare(g, "dO", o_dims, o_str, dtype_map[o_dtype], _DO_UID)
        stats_t = self._declare(
            g, "stats", stats_dims, stats_str, hipdnn.DataType.FLOAT, _STATS_UID
        )

        attrs = hipdnn.SdpaBackwardAttributes()
        self._set_scale_causal(attrs, scale, causal)
        if dropout_p:
            self._declare_dropout(g, attrs, dropout_p)
        if bias_spec is not None:
            self._declare_bias(g, attrs, bias_spec)

        dq_t, dk_t, dv_t = g.sdpa_backward(q_t, k_t, v_t, o_t, do_t, stats_t, attrs)
        dq_t.set_dim(list(dq_dims))
        dq_t.set_stride(list(dq_str))
        dq_t.set_data_type(st.dtype_map[q_dtype])
        dq_t.set_uid(_DQ_UID)
        dq_t.set_output(True)
        dk_t.set_dim(list(dk_dims))
        dk_t.set_stride(list(dk_str))
        dk_t.set_data_type(st.dtype_map[k_dtype])
        dk_t.set_uid(_DK_UID)
        dk_t.set_output(True)
        dv_t.set_dim(list(dv_dims))
        dv_t.set_stride(list(dv_str))
        dv_t.set_data_type(st.dtype_map[v_dtype])
        dv_t.set_uid(_DV_UID)
        dv_t.set_output(True)
        return g

    def _call(
        self,
        real,
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        def _native():
            return real(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )

        torch = self.state.torch
        # Every decline that needs no operand copy runs before the autocast cast:
        # the post-cast dtype is known from attributes alone, so the census key,
        # the gate, the host-only route and a cached graph decline all read the
        # caller's uncast operands, and a declined call makes no `.to()` copy
        # (none traced under torch.compile either). The cast runs only once the
        # call is going to build or launch a graph, or needs the cast operands to
        # decide (their strides/pointers, native's own backend choice).
        target = self._autocast_target(torch)
        operands = (query, key, value, attn_mask)
        cast_flags = tuple(_needs_autocast_cast(torch, t, target) for t in operands)

        # Census dims are best-effort; guard the shape reads for exotic call sites.
        try:
            sq = int(query.shape[-2])
            skv = int(key.shape[-2])
            d = int(query.shape[-1])
        except Exception as ex:  # noqa: BLE001
            _reraise_checkpoint_stop(torch, ex)
            self.note_native("shape=unreadable", "operand: shape unreadable")
            return _native()
        q_dtype = target if cast_flags[0] else query.dtype
        base_key = f"Sq={sq},Skv={skv},D={d},dtype={self._tok(q_dtype)}"

        ok, reason = self._gate(query, key, value, attn_mask, q_dtype)
        if not ok:
            self.note_native(base_key, reason)
            return _native()

        dropout_p = float(dropout_p)
        grad_enabled = torch.is_grad_enabled()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        capturing = self._safe_bool(
            getattr(torch.cuda, "is_current_stream_capturing", None)
        )
        compiling = self._safe_bool(getattr(torch.compiler, "is_compiling", None))

        # Read from the ORIGINAL attn_mask, not a cast one: under autocast a
        # differentiable .to() performed under no_grad drops requires_grad on
        # the cast copy even when the user's own mask carries it, which would
        # otherwise route the no-grad first pass of a reentrant checkpoint
        # differently from its grad-enabled recompute.
        mask_requires_grad = (
            attn_mask is not None
            and attn_mask.is_floating_point()
            and attn_mask.requires_grad
        )
        route, native_reason = _grad_route(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            grad_enabled=grad_enabled,
            deterministic=deterministic,
            warn_only=warn_only,
            capturing=capturing,
            compiling=compiling,
            math_forced=_math_forced(torch),
            mask_requires_grad=mask_requires_grad,
        )
        if route == "native":
            self.note_native(GRAD_PREFIX + base_key, native_reason)
            return _native()

        row_key = base_key if route == "plain" else GRAD_PREFIX + base_key
        # Separate names: _native() reads query/key/value/attn_mask from this
        # scope and must keep calling native with the caller's uncast arguments.
        cast_query, cast_key, cast_value, cast_attn_mask = operands
        if any(cast_flags):
            cached = _cached_decline(
                self,
                route,
                operands,
                cast_flags,
                target,
                torch.bool,
                dropout_p,
                is_causal,
                scale,
            )
            if cached is not None:
                self.note_native(row_key, cached)
                return _native()
            cast_query, cast_key, cast_value, cast_attn_mask = self._autocast_cast(
                torch, query, key, value, attn_mask
            )

        if route == "plain":
            return self._call_plain(
                _native,
                cast_query,
                cast_key,
                cast_value,
                cast_attn_mask,
                is_causal,
                scale,
                base_key,
            )

        sdp_choice = None
        ck_preferred = False
        if dropout_p:
            sdp_choice = self._sdp_choice(
                torch,
                cast_query,
                cast_key,
                cast_value,
                cast_attn_mask,
                dropout_p,
                is_causal,
                scale,
                enable_gqa,
            )
            ck_preferred = self._ck_preferred(torch)
        route, native_reason = _operand_route(
            cast_query,
            cast_key,
            cast_value,
            cast_attn_mask,
            dropout_p,
            sdp_choice=sdp_choice,
            ck_preferred=ck_preferred,
        )
        if route == "native":
            self.note_native(row_key, native_reason)
            return _native()
        return self._call_grad(
            real,
            _native,
            cast_query,
            cast_key,
            cast_value,
            cast_attn_mask,
            dropout_p,
            is_causal,
            scale,
            enable_gqa,
            base_key,
            sdp_choice,
            grad_enabled,
        )

    def _call_plain(
        self, _native, query, key, value, attn_mask, is_causal, scale, base_key
    ):
        torch = self.state.torch
        eff_scale = _eff_scale(scale, query.shape[-1])
        try:
            # attn_mask -> additive bias. A bool mask (True=keep) is materialized to
            # a 0/-inf additive tensor; a float mask is used as-is. We own the
            # materialized tensor, so its strides are known.
            bias, bias_spec, extras = self._materialize_bias(torch, query, attn_mask)

            # Output takes Q's dimension order with V's head dim (Dv). We own it,
            # so its strides are known. See the module docstring for why this does
            # not copy any one native backend's layout.
            dv = int(value.shape[-1])
            alloc_dims, inverse = _output_layout(
                tuple(query.shape), tuple(query.stride()), dv
            )
            o = torch.empty(alloc_dims, dtype=query.dtype, device=query.device).permute(
                inverse
            )

            entry = self._cached_graph(
                _plain_graph_key(
                    _spec(query),
                    _spec(key),
                    _spec(value),
                    tuple(o.stride()),
                    eff_scale,
                    is_causal,
                    bias_spec,
                ),
                lambda: self._graph(
                    list(query.shape),
                    list(query.stride()),
                    query.dtype,
                    list(key.shape),
                    list(key.stride()),
                    key.dtype,
                    list(value.shape),
                    list(value.stride()),
                    value.dtype,
                    list(o.shape),
                    list(o.stride()),
                    query.dtype,
                    eff_scale,
                    bool(is_causal),
                    bias_spec,
                ),
                f"{list(query.shape)}x{list(key.shape)}x{list(value.shape)}"
                f"{' causal' if is_causal else ''} {query.dtype}",
                query.device,
            )
            variant = {
                _Q_UID: query.data_ptr(),
                _K_UID: key.data_ptr(),
                _V_UID: value.data_ptr(),
                _O_UID: o.data_ptr(),
            }
            if bias is not None:
                variant[_BIAS_UID] = bias.data_ptr()
            self._execute(entry, variant, query.device)
            self.note_aot(base_key, entry["engine"], **extras)
            return o
        except NotApplicable as na:  # no engine claims this shape -> native
            self.note_native(base_key, str(na))
            return _native()
        except (
            Exception
        ) as ex:  # noqa: BLE001 -- any failure -> native, never break the model
            _reraise_checkpoint_stop(torch, ex)
            self.note_native(
                base_key,
                f"exception: {type(ex).__name__}: {ex}",
                level=logging.WARNING,
            )
            return _native()

    def _call_grad(
        self,
        real,
        _native,
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
        base_key,
        sdp_choice,
        grad_enabled,
    ):
        torch = self.state.torch
        grad_key = GRAD_PREFIX + base_key
        bwd_key = BWD_PREFIX + base_key

        eff_scale = _eff_scale(scale, query.shape[-1])

        decline_reason = None
        try:
            bias, bias_spec, mask_extras = self._materialize_bias(
                torch, query, attn_mask
            )

            dv = int(value.shape[-1])
            alloc_dims, inverse = _output_layout(
                tuple(query.shape), tuple(query.stride()), dv
            )
            o_view_stride = _view_strides(alloc_dims, inverse)
            o_view_dims = tuple(query.shape[:-1]) + (dv,)
            stats_dims = tuple(int(s) for s in query.shape[:3]) + (1,)
            stats_stride = _view_strides(stats_dims)

            q_dq_alloc, q_dq_inv = _output_layout(
                tuple(query.shape), tuple(query.stride()), int(query.shape[-1])
            )
            k_dk_alloc, k_dk_inv = _output_layout(
                tuple(key.shape), tuple(key.stride()), int(key.shape[-1])
            )
            v_dv_alloc, v_dv_inv = _output_layout(
                tuple(value.shape), tuple(value.stride()), int(value.shape[-1])
            )
            dq_stride = _view_strides(q_dq_alloc, q_dq_inv)
            dk_stride = _view_strides(k_dk_alloc, k_dk_inv)
            dv_stride = _view_strides(v_dv_alloc, v_dv_inv)

            fwd_graph_key = _grad_graph_keys(
                _spec(query),
                _spec(key),
                _spec(value),
                o_view_stride,
                eff_scale,
                is_causal,
                dropout_p,
                bias_spec,
            )[0]

            try:
                entry_fwd = self._cached_graph(
                    fwd_graph_key,
                    lambda: self._fwd_stats_graph(
                        list(query.shape),
                        list(query.stride()),
                        query.dtype,
                        list(key.shape),
                        list(key.stride()),
                        key.dtype,
                        list(value.shape),
                        list(value.stride()),
                        value.dtype,
                        list(o_view_dims),
                        list(o_view_stride),
                        query.dtype,
                        list(stats_dims),
                        list(stats_stride),
                        eff_scale,
                        bool(is_causal),
                        dropout_p,
                        bias_spec,
                    ),
                    f"fwd+stats {list(query.shape)}x{list(key.shape)}x{list(value.shape)} {query.dtype}",
                    query.device,
                )
            except NotApplicable as na:
                decline_reason = f"grad: fwd+stats: {na}"

            if decline_reason is None:
                try:
                    entry_bwd = _cached_bwd(
                        self,
                        "bwd",
                        _spec(query),
                        _spec(key),
                        _spec(value),
                        (o_view_dims, o_view_stride, query.dtype),
                        (stats_dims, stats_stride),
                        (dq_stride, dk_stride, dv_stride),
                        eff_scale,
                        is_causal,
                        dropout_p,
                        bias_spec,
                        query.device,
                        key_grads=False,
                    )
                except NotApplicable as na:
                    decline_reason = f"grad: bwd: {na}"
        except (
            Exception
        ) as ex:  # noqa: BLE001 -- e.g. a wheel missing Graph.sdpa/sdpa_backward
            _reraise_checkpoint_stop(torch, ex)
            self.note_native(
                grad_key, f"exception: {type(ex).__name__}: {ex}", level=logging.WARNING
            )
            return _native()

        if decline_reason is not None:
            self.note_native(grad_key, decline_reason)
            return _native()

        gen = None
        offset_before = None
        seed_t = offset_t = None
        payload = None
        try:
            if dropout_p:
                gen = torch.cuda.default_generators[query.device.index]
                seed, offset, offset_before = self._draw_dropout_state(
                    gen,
                    sdp_choice,
                    int(query.shape[0]),
                    int(query.shape[1]),
                    int(query.shape[2]),
                    int(key.shape[2]),
                )
                seed_t, offset_t = self._dropout_tensors(
                    torch, seed, offset, query.device
                )

            # Computed here, not inside Function.forward: autograd always runs
            # forward() under its own no-grad guard, so torch.is_grad_enabled()
            # can never see the caller's real grad mode there. grad_enabled is
            # exactly that real mode, captured before any Function machinery
            # runs, so this is correct for both branches below.
            recompute = grad_enabled and torch._C._current_graph_task_id() != -1

            payload = {
                "ov": self,
                "entry_fwd": entry_fwd,
                "entry_bwd": entry_bwd,
                "alloc_dims": list(alloc_dims),
                "inverse": list(inverse),
                "o_dtype": query.dtype,
                "o_view_stride": o_view_stride,
                "stats_dims": stats_dims,
                "dropout_p": dropout_p,
                "is_causal": bool(is_causal),
                "scale": eff_scale,
                "enable_gqa": bool(enable_gqa),
                "real": real,
                "grad_key": grad_key,
                "bwd_key": bwd_key,
                "mask_extras": mask_extras,
                "recompute": recompute,
                "dq_layout": (q_dq_alloc, q_dq_inv),
                "dk_layout": (k_dk_alloc, k_dk_inv),
                "dv_layout": (v_dv_alloc, v_dv_inv),
                "q_stride": tuple(query.stride()),
                "k_stride": tuple(key.stride()),
                "v_stride": tuple(value.stride()),
                "bias_stride": bias_spec[1] if bias_spec is not None else None,
            }

            if not grad_enabled:
                # The no-grad first pass of a reentrant checkpoint still needs
                # the fwd-with-stats graph (to draw dropout identically to its
                # later recompute), but never runs the Function -- there is no
                # backward to attach, and the stats are simply discarded.
                device = query.device
                o_dense = torch.empty(alloc_dims, dtype=query.dtype, device=device)
                stats = torch.empty(stats_dims, dtype=torch.float32, device=device)
                variant = {
                    _Q_UID: query.data_ptr(),
                    _K_UID: key.data_ptr(),
                    _V_UID: value.data_ptr(),
                    _O_UID: o_dense.data_ptr(),
                    _STATS_UID: stats.data_ptr(),
                }
                if bias is not None:
                    variant[_BIAS_UID] = bias.data_ptr()
                if seed_t is not None:
                    variant[_SEED_UID] = seed_t.data_ptr()
                    variant[_OFFSET_UID] = offset_t.data_ptr()
                self._execute(entry_fwd, variant, device)
                recompute_extra = {"recompute": 1} if recompute else {}
                dropout_extra = {"dropout": 1} if dropout_p else {}
                self.note_aot(
                    grad_key,
                    entry_fwd["engine"],
                    **recompute_extra,
                    **dropout_extra,
                    **mask_extras,
                )
                o = o_dense.permute(inverse)
            else:
                fn = _sdpa_autograd_fn(torch)
                o_dense = fn.apply(query, key, value, bias, seed_t, offset_t, payload)
                o = o_dense.permute(inverse)
        except NotApplicable as na:
            if payload is not None and payload.get("fwd_executed"):
                raise
            if gen is not None and offset_before is not None:
                gen.set_offset(offset_before)
            self.note_native(grad_key, str(na))
            return _native()
        except (
            Exception
        ) as ex:  # noqa: BLE001 -- any failure -> native, never break the model
            _reraise_checkpoint_stop(torch, ex)
            # Raised after the hipDNN forward executed and was counted (a
            # saved-tensor pack hook in save_for_backward): the generator advance
            # and the census row stand, so nothing is rewound or rerun natively.
            if payload is not None and payload.get("fwd_executed"):
                raise
            if gen is not None and offset_before is not None:
                gen.set_offset(offset_before)
            self.note_native(
                grad_key, f"exception: {type(ex).__name__}: {ex}", level=logging.WARNING
            )
            return _native()

        return o
