# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Natural-log log-sum-exp (LSE) output from an existing base-2 softmax state.

Three consumers share the math here (``natural_lse_from_log2_stats``):

* the gfx942 / gfx950 dense prefill kernels: ``lse_store`` emits the optional
  LSE store, ``dense_row_has_key`` / ``zero_keyless_row`` the empty-row output
  masking, ``validate_dense_lse`` is the host-side contract for the
  caller-owned LSE buffer, and ``validate_dense_varlen_offsets`` the host check
  every packed varlen launch runs on its offsets (inside ``validate_dense_lse``
  with LSE, in the launcher without);
* the unified split-KV reduce and the unified tiled 2D epilogues (gfx942 /
  gfx950): the same IR helpers emit their LSE store (``reduce_lse_store`` is the
  split-KV reduce's whole lane-0 store), ``lse_row_has_mass`` the
  ``!(l == 0)`` row test, and ``validate_unified_lse`` is their host-side buffer
  contract.  Both validators sit on the common ``_check_lse_buffer``;
* the MFMA / WMMA attention forward inner bodies: ``make_*_lse_epilogue``
  produce *epilogue callables* for
  :class:`rocke.helpers.attention_fwd_ext.AttnFwdExt.epilogue_hook`.

Epilogue-hook contract
----------------------
The inner body calls the hook once per row slot after the K loop; the hook
stores one FP32 value per valid query row and returns the optional extra
row-validity predicate it was given (so the same predicate also zeroes the O
row).

* natural-log LSE: ``(m_log2 + log2(l)) * ln(2)`` where ``m_log2`` is the
  running max of the log2-domain scores and ``l`` the running sum of
  ``exp2(s - m_log2)``;
* stored as FP32;
* rows with no kept key store ``-inf``.  Whether a row is dead comes from the
  body's row validity (running-max sentinel and ``q_row < seqlen_q``) and from
  ``extra_valid`` when given -- never from ``l``;
* rows ``>= seqlen_q`` are not written at all.

The element index of row ``q_row`` of head ``h`` is
``(row_base + q_row) * row_stride + h * head_stride``.  Strides are in
elements and may be Python ints or i32 values.  Typical use:

* ``[B, H_q, S_q, 1]``: ``row_stride=1``, ``head_stride=S_q``, batch through
  ``batch_idx`` / ``batch_stride`` (a 64-bit pointer rebase);
* packed ``[T_q, H_q, 1]``: ``row_stride=H_q``, ``head_stride=1`` and
  ``row_base`` the first token of the sequence.

The MFMA accumulator replicates each row across 16 lanes and a lane owns 4
row slots; the WMMA accumulator gives a lane 8 row slots.  The body hands the
hook an ``is_row_leader`` predicate that is true on exactly one lane per row,
so every row is stored once; the two factories differ only in the slot count
they accept.  Nothing is allocated (no LDS, no scratch).
"""

from __future__ import annotations

from dataclasses import field
from typing import Any, Callable, Optional, Union

from rocke.core.ir import I16, I32, I64, IRBuilder, Value, VectorType
from rocke.helpers.attention_fwd_ext import RowEpilogue, natural_lse_from_log2_stats

from ._attention_bwd_addr import as_i32

__all__ = [
    "LSE_ROWS_PER_LANE",
    "dense_row_has_key",
    "emit_lse_field",
    "lse_row_value",
    "lse_row_has_mass",
    "lse_store",
    "reduce_lse_store",
    "make_lse_epilogue",
    "make_mfma_lse_epilogue",
    "make_wmma_lse_epilogue",
    "UNIFIED_LSE_LAYOUTS",
    "unified_lse_offset",
    "validate_dense_lse",
    "validate_dense_varlen_offsets",
    "packed_lengths",
    "check_bottom_right_lengths",
    "zero_keyless_row",
]

# Row slots a lane holds per accumulator tile.
LSE_ROWS_PER_LANE = {"mfma": 4, "wmma": 8}

# Element orders of the unified-attention LSE buffer; the first is the default.
UNIFIED_LSE_LAYOUTS = ("token_major", "head_major")


def unified_lse_offset(
    b: IRBuilder,
    layout: str,
    *,
    cu_q_start: Value,
    q_len: Value,
    pos: Value,
    head: Value,
    num_heads: Union[int, Value],
) -> Value:
    """Element index of (sequence-local row ``pos``, query head ``head``).

    token_major: ``(cu_q_start + pos) * num_heads + head``, i.e. [total_q, Hq, 1].
    head_major: ``cu_q_start * num_heads + head * q_len + pos``, each sequence a
    [Hq, q_len] block, i.e. [B, Hq, S, 1] when every sequence has length S.
    ``num_heads`` is a baked int or the kernel's runtime head-count kernarg.
    """

    def heads() -> Value:
        return b.const_i32(num_heads) if isinstance(num_heads, int) else num_heads

    # Op order is the C++ twin's (rocke_unified_lse_offset): it names the SSA values.
    if layout == "token_major":
        tok = b.add(cu_q_start, pos)
        return b.add(b.mul(tok, heads()), head)
    if layout == "head_major":
        seq_base = b.mul(cu_q_start, heads())
        head_base = b.mul(head, q_len)
        return b.add(b.add(seq_base, head_base), pos)
    raise ValueError(f"lse layout must be one of {UNIFIED_LSE_LAYOUTS}, got {layout!r}")


def lse_store(
    b: IRBuilder,
    dst: Value,
    element_offset: Value,
    m_log2: Value,
    l: Value,
    *,
    row_has_mass: Value,
) -> None:
    """Emit one FP32 store; the caller guards row existence and writer ownership."""
    safe_l = b.select(row_has_mass, l, b.const_f32(1.0))
    safe_m = b.select(row_has_mass, m_log2, b.const_f32(0.0))
    value = natural_lse_from_log2_stats(b, safe_m, safe_l)
    value = b.select(row_has_mass, value, b.const_f32(float("-inf")))
    b.global_store(dst, element_offset, value, align=4)


def lse_row_has_mass(b: IRBuilder, l: Value) -> Value:
    """``!(l == 0)``, NaN included: the exact inverse of the tiled 2D O guard
    ``fcmp("oeq", l, 0)``. A keyless row (l == 0) gets -inf; a NaN row keeps NaN.

    Built as ``one OR uno`` instead of ``lnot(oeq)``: the HIP lowerer maps i1 to
    ``bool`` and lowers ``arith.not`` to ``~x``, which is true for both inputs.
    """
    zero = b.const_f32(0.0)
    return b.lor(b.fcmp("one", l, zero), b.fcmp("uno", l, zero))


def emit_lse_field():
    """The ``emit_lse`` dataclass field of the split-KV reduce specs.

    ``emit_lse``: also write the natural-log softmax normalizer (LSE) as FP32
    ``[total_q, num_query_heads, 1]`` through a trailing ``lse_ptr`` argument. Off by
    default; off adds no LSE parameter and no LSE store.

    A factory and not a base class, so the field stays where each spec declares it:
    field order, ``spec_hash`` and cache keys do not move. Every call returns a new
    ``Field``.
    """
    return field(default=False, kw_only=True)


def reduce_lse_store(
    b: IRBuilder,
    lse: Value,
    *,
    tid: Value,
    q_token: Value,
    q_head: Value,
    num_heads: Value,
    overall_max: Value,
    overall_expsum: Value,
) -> None:
    """Lane 0 of a split-KV reduce block writes the row's LSE, token-major
    ``[total_q, Hq, 1]``.

    Every lane holds the same butterfly-reduced ``overall_max`` / ``overall_expsum``,
    so one lane writes. ``overall_max`` is in log2 units (``segm_max`` carries
    ``scale*log2e``); ``lse_store`` converts to natural log and writes -inf for a row
    with no mass (every segment empty, sum 0), whose O is already 0. A NaN sum (NaN
    query row) keeps NaN, as O does: the same ``!(l == 0)`` test the tiled 2D
    epilogues use, never ``l > 0``.

    The gfx942 and gfx950 reduce builders share this block. Keep its op order: it
    names the SSA values, and the emitted IR is compared byte for byte.
    """
    with b.scf_if(b.cmp_eq(tid, b.const_i32(0))):
        lse_index = b.add(b.mul(q_token, num_heads), q_head)
        lse_store(
            b,
            lse,
            lse_index,
            overall_max,
            overall_expsum,
            row_has_mass=lse_row_has_mass(b, overall_expsum),
        )


def dense_row_has_key(
    b, query_row, kv_length, *, causal, diagonal, window, right_bound=0
):
    """Key existence is independent of the finite score-mask sentinel.

    ``right_bound`` is the causal lookahead: the last visible key is
    ``diagonal + query_row + right_bound`` (ignored when not ``causal``).
    ``diagonal`` is a Python int when baked, or an i32 value when it differs per
    sequence (varlen bottom-right).
    """
    last_key = b.sub(kv_length, b.const_i32(1))
    if isinstance(diagonal, int):
        shifted_q = b.add(query_row, b.const_i32(diagonal)) if diagonal else query_row
    else:
        shifted_q = b.add(query_row, diagonal)
    upper_q = b.add(shifted_q, b.const_i32(right_bound)) if right_bound else shifted_q
    upper = b.smin(last_key, upper_q) if causal else last_key
    lower = (
        b.smax(b.const_i32(0), b.sub(shifted_q, b.const_i32(window - 1)))
        if window
        else b.const_i32(0)
    )
    return b.cmp_le(lower, upper)


def zero_keyless_row(b, packed, row_has_key, dtype, width=4):
    """Zero O for rows without keys by masking the packed dtype bits.

    ``packed`` holds ``width`` 16-bit values (1, 2 or 4). A float select, before
    or after the cast, lets LLVM fuse multiply and convert into
    ``v_fma_mixlo_f16``, which changes nonempty FP16 O versus LSE-off; an
    integer AND on the same bits cannot fuse.
    """
    mask = b.select(row_has_key, b.const_i32(-1), b.const_i32(0))
    if width == 1:
        lane, lanes = I16, 1
        mask = b.trunc(mask, I16)
    elif width in (2, 4):
        lane, lanes = I32, width // 2
    else:
        raise ValueError(f"unsupported O store width {width}")
    bits = b.vector_and(
        b.bitcast(packed, VectorType(lane, lanes)), b.vector_splat(mask, lanes)
    )
    return b.bitcast(bits, VectorType(dtype, width))


# What ``_check_lse_buffer`` needs from the LSE buffer before it reads anything else.
_LSE_BUFFER_ATTRS = (
    "shape",
    "dtype",
    "is_contiguous",
    "data_ptr",
    "numel",
    "element_size",
)


def _check_lse_buffer(lse, q, expected, inputs):
    """Shared caller-owned LSE buffer contract: FP32, exact shape, contiguous,
    on q's GPU, and not overlapping any input or output tensor.

    Every tensor here is a torch tensor or the device-buffer view of a caller that
    does not use torch; these are the attributes each one needs:

    * ``lse``: ``shape``, ``dtype`` (FP32 is any dtype whose ``str()`` ends in
      ``float32``: torch's or numpy's), ``is_contiguous()``, ``data_ptr()``,
      ``numel()``, ``element_size()``, ``device`` and ``is_cuda`` (True). One of the
      first six missing raises ``ValueError`` that names every one that is missing;
      a missing ``device`` raises ``AttributeError``.
    * ``q``: ``device`` and ``is_cuda`` (True); a missing ``device`` raises
      ``AttributeError``.
    * each tensor of ``inputs`` that is not None (q, k, v, out and the optional
      tensors): ``device``, ``is_cuda`` (True) and ``numel()``, and, when it has
      elements, ``shape``, ``stride()``, ``data_ptr()`` and ``element_size()``.
      Apart from ``is_cuda``, these are read without a check first, so a missing
      one raises ``AttributeError``: a caller without torch that asks for LSE
      passes views that have all of them.

    A caller that does not use torch passes views that declare ``is_cuda``; a
    tensor without it, or with it False, is refused with ``ValueError`` (a CPU
    view whose ``device`` equals q's would otherwise reach a GPU kernel by its
    host address). ``device`` is still compared with q's."""
    missing = [a for a in _LSE_BUFFER_ATTRS if not hasattr(lse, a)]
    if missing:
        raise ValueError(
            f"lse must be a tensor or a device view; it lacks {', '.join(missing)}"
        )
    if not str(lse.dtype).endswith("float32"):
        raise ValueError("lse must have dtype float32")
    if tuple(lse.shape) != expected:
        raise ValueError(f"lse shape {tuple(lse.shape)} != {expected}")
    if not lse.is_contiguous():
        raise ValueError("lse must be contiguous")
    if (
        not getattr(q, "is_cuda", False)
        or not getattr(lse, "is_cuda", False)
        or lse.device != q.device
    ):
        raise ValueError("lse and q must be GPU tensors on the same device")

    lse_start = lse.data_ptr()
    lse_end = lse_start + lse.numel() * lse.element_size()
    for name, tensor in inputs.items():
        if tensor is None:
            continue
        if not getattr(tensor, "is_cuda", False) or tensor.device != q.device:
            raise ValueError(f"{name} must be on q's GPU device")
        if not tensor.numel():
            continue
        # Torch strides are nonnegative. Include holes conservatively when
        # checking the span of an input view against the contiguous output.
        span = 1 + sum(
            (extent - 1) * stride
            for extent, stride in zip(tensor.shape, tensor.stride())
        )
        start = tensor.data_ptr()
        end = start + span * tensor.element_size()
        if lse_start < end and start < lse_end:
            raise ValueError(f"lse overlaps {name}")


def validate_dense_lse(
    spec,
    q,
    k,
    v,
    out,
    lse,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    block_tables=None,
    kv_lens=None,
    sinks=None,
    additive_bias=None,
):
    """Validate only the new output contract; disabled callers keep their path."""
    if not spec.emit_lse:
        if lse is not None:
            raise ValueError("lse requires spec.emit_lse=True")
        return
    if lse is None:
        raise ValueError("emit_lse=True requires a caller-owned lse buffer")

    expected = (
        (q.shape[0], spec.num_query_heads, 1)
        if spec.varlen
        else (spec.batch, spec.num_query_heads, spec.seqlen_q, 1)
    )
    _check_lse_buffer(
        lse,
        q,
        expected,
        {
            "q": q,
            "k": k,
            "v": v,
            "out": out,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_kv": cu_seqlens_kv,
            "block_tables": block_tables,
            "kv_lens": kv_lens,
            "sinks": sinks,
            "additive_bias": additive_bias,
        },
    )

    if not spec.varlen:
        return
    for name, tensor, heads in (
        ("q", q, spec.num_query_heads),
        ("out", out, spec.num_query_heads),
        ("k", k, spec.num_kv_heads),
        ("v", v, spec.num_kv_heads),
    ):
        if tensor.ndim != 3 or tuple(tensor.shape[1:]) != (heads, spec.head_size):
            raise ValueError(
                f"{name} must have packed [tokens, heads, head_size] shape"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if q.shape[0] != out.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("packed output/value extents must match query/key extents")
    validate_dense_varlen_offsets(
        spec,
        cu_seqlens_q,
        cu_seqlens_kv,
        q_tokens=q.shape[0],
        kv_tokens=k.shape[0],
        device=q.device,
    )


def validate_dense_varlen_offsets(
    spec: Any,
    cu_seqlens_q: Any,
    cu_seqlens_kv: Any,
    *,
    q_tokens: int,
    kv_tokens: int,
    device: Any,
) -> None:
    """Check packed varlen offsets against ``spec``: on ``device`` (the launch's Q
    device; the kernel dereferences them), int32 [batch+1], spanning the packed
    tensors, each length monotone, tile-aligned and within the spec maxima. Reads
    the offsets to host: a device sync. Malformed offsets raise ``ValueError``.

    The packed dense body has no per-sequence load-tail handling, and the paths
    that read per-sequence state (LSE, the additive bias) index it by in-sequence
    position. Two valid inputs are beyond it (implementation shortcuts, not hardware
    limits):

    * a sequence with queries and no keys. The prologue always scores KV tile 0,
      which for an empty sequence is the next sequence's keys (and, for the last
      one, K/V past the packed tensor). Without LSE this raises
      ``NotImplementedError`` (``NOT_YET_IMPLEMENTED``); with LSE it stays the
      ``ValueError`` that path has always raised;
    * with a sliding window and neither LSE nor an additive bias, a sequence whose
      last query rows see no key (``q_len - kv_len >= window``): only the LSE and
      bias epilogues zero such a row; the plain one stores the mean of V. This
      raises ``NotImplementedError``.

    With sinks and without LSE neither is refused: the sink seeds every row's
    softmax (``m`` = sink logit, ``l`` = 1), so a keyless row comes out as 0, the
    reference value. Under ``causal_bottom_right`` each sequence shifts its
    diagonal by its own ``kv_len - q_len``, and the varlen bodies take only a
    non-negative shift: ``q_len > kv_len`` raises ``ValueError``.

    A slot with no queries may have no keys, in every path: its workgroups return
    on the query-block bound before they load K/V or write a row."""
    lengths = []
    for name, tensor, extent, tile, maximum in (
        ("cu_seqlens_q", cu_seqlens_q, q_tokens, spec.block_m, spec.seqlen_q),
        ("cu_seqlens_kv", cu_seqlens_kv, kv_tokens, spec.block_n, spec.seqlen_kv),
    ):
        if tensor.device != device:
            raise ValueError(
                f"{name} must be on the same device as q, got "
                f"{tensor.device} vs {device}"
            )
        if str(tensor.dtype) != "torch.int32" or tuple(tensor.shape) != (
            spec.batch + 1,
        ):
            raise ValueError(f"{name} must be int32 [batch+1]")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        lengths.append(packed_lengths(name, tensor.tolist(), extent, maximum, tile))

    window = spec.sliding_window
    sinks_cover = spec.use_sinks and not spec.emit_lse
    check_window = (
        window
        and not spec.emit_lse
        and not spec.use_sinks
        and not getattr(spec, "use_additive_bias", False)
    )
    for i, (q_len, kv_len) in enumerate(zip(*lengths)):
        if q_len and not kv_len:
            if spec.emit_lse:
                raise ValueError("LSE-enabled packed KV sequences must be nonempty")
            if sinks_cover:
                continue
            raise NotImplementedError(
                f"NOT_YET_IMPLEMENTED: packed KV sequence {i} must be nonempty "
                f"when it has queries (q_len={q_len})"
            )
        if check_window and q_len - kv_len >= window:
            raise NotImplementedError(
                f"NOT_YET_IMPLEMENTED: sequence {i}: sliding_window={window} over "
                f"q_len={q_len}, kv_len={kv_len} leaves query rows with no key; "
                "use emit_lse"
            )
    if spec.causal_bottom_right:
        check_bottom_right_lengths(*lengths)


def packed_lengths(name: str, offsets, extent: int, maximum: int, tile: int = 1):
    """Per-sequence lengths of the host offsets ``name`` (``cu_seqlens_q`` or
    ``cu_seqlens_kv``) of a packed tensor of ``extent`` rows: the offsets span it
    in order, and each length is a multiple of ``tile`` within ``maximum`` (the
    spec's ``seqlen_q`` or ``seqlen_kv``). ``ValueError`` otherwise."""
    offsets = [int(x) for x in offsets]
    if offsets[0] != 0 or offsets[-1] != extent:
        raise ValueError(
            f"{name} endpoints must span its packed tensor: start at 0 and end at "
            f"{extent}, got {offsets[0]} .. {offsets[-1]}"
        )
    lengths = [stop - start for start, stop in zip(offsets, offsets[1:])]
    bound = name.replace("cu_seqlens", "seqlen")
    for i, length in enumerate(lengths):
        if not 0 <= length <= maximum:
            why = f"outside [0, {bound}={maximum}]"
        elif length % tile:
            why = f"not a multiple of {tile}"
        else:
            continue
        raise ValueError(
            f"{name} lengths must be monotone, tile-aligned, and within spec: "
            f"sequence {i} length {length} {why}"
        )
    return lengths


def check_bottom_right_lengths(q_lens, kv_lens) -> None:
    """Bottom-right causal shifts each sequence's diagonal by its own
    ``kv_len - q_len``, and the varlen bodies take only a non-negative shift."""
    for i, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        if q_len > kv_len:
            raise ValueError(
                f"varlen sequence {i}: q_len={q_len} > kv_len={kv_len}; "
                "bottom-right causal needs q_len <= kv_len per sequence"
            )


Stride = Union[int, Value]
ExtraValid = Callable[[IRBuilder, RowEpilogue], Optional[Value]]


def _scaled(b: IRBuilder, idx: Value, stride: Stride) -> Value:
    # A literal stride of 1 is the common contiguous case; skip the multiply.
    if isinstance(stride, int) and stride == 1:
        return idx
    return b.mul(idx, as_i32(b, stride))


def lse_row_value(b: IRBuilder, e: RowEpilogue, valid: Value) -> Value:
    """FP32 natural-log LSE of the row, ``-inf`` where ``valid`` is false."""
    return b.select(
        valid,
        natural_lse_from_log2_stats(b, e.m_log2, e.l),
        b.const_f32(float("-inf")),
    )


def make_lse_epilogue(
    b: IRBuilder,
    lse: Value,
    *,
    head_idx: Value,
    row_stride: Stride,
    head_stride: Stride,
    max_slots: int,
    row_base: Optional[Value] = None,
    batch_idx: Optional[Value] = None,
    batch_stride: Optional[Stride] = None,
    extra_valid: Optional[ExtraValid] = None,
) -> Callable[[IRBuilder, RowEpilogue], Optional[Value]]:
    """Return an epilogue hook that stores the natural-log LSE.

    ``lse`` is the FP32 output pointer.  With ``batch_idx`` and
    ``batch_stride`` (elements) the pointer is rebased once, here, with a
    64-bit byte offset, so the per-row index stays 32-bit.  ``extra_valid``
    runs once per row slot and may return an i1 that is ANDed into the row
    validity; the same i1 is returned to the body so the O row is zeroed
    consistently.  Slots at or beyond ``max_slots`` are rejected at build time.
    """
    if (batch_idx is None) != (batch_stride is None):
        raise ValueError("batch_idx and batch_stride must be given together")
    base = lse
    if batch_idx is not None:
        off = b.mul(b.zext(batch_idx, I64), b.zext(as_i32(b, batch_stride), I64))
        base = b.global_ptr_add(lse, b.mul(off, b.const_i64(4)))

    def hook(bb: IRBuilder, e: RowEpilogue) -> Optional[Value]:
        if not 0 <= e.slot < max_slots:
            raise ValueError(
                f"row slot {e.slot} outside 0..{max_slots - 1} for this body"
            )
        extra = extra_valid(bb, e) if extra_valid is not None else None
        valid = e.row_valid if extra is None else bb.land(e.row_valid, extra)
        row = e.q_row if row_base is None else bb.add(row_base, e.q_row)
        idx = bb.add(_scaled(bb, row, row_stride), _scaled(bb, head_idx, head_stride))
        store_ok = e.is_row_leader
        if e.in_range is not None:
            store_ok = bb.land(store_ok, e.in_range)
        value = lse_row_value(bb, e, valid)
        with bb.scf_if(store_ok):
            bb.global_store(base, idx, value, align=4)
        return extra

    return hook


def make_mfma_lse_epilogue(b: IRBuilder, lse: Value, **layout):
    """LSE epilogue for the MFMA body (4 row slots per lane)."""
    return make_lse_epilogue(b, lse, max_slots=LSE_ROWS_PER_LANE["mfma"], **layout)


def make_wmma_lse_epilogue(b: IRBuilder, lse: Value, **layout):
    """LSE epilogue for the WMMA body (8 row slots per lane)."""
    return make_lse_epilogue(b, lse, max_slots=LSE_ROWS_PER_LANE["wmma"], **layout)


def validate_unified_lse(
    problem,
    lse,
    *,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    sinks=None,
    alibi_slopes=None,
    qq_bias=None,
    additive_bias=None,
    lse_layout="token_major",
):
    """Caller-owned LSE contract for unified attention: FP32 [total_q, Hq, 1].

    The row extent is ``problem.total_q`` -- the reduce grid's x extent -- so the
    buffer is tied to the rows the kernel writes, not to the caller's q view.
    ``lse_layout="head_major"`` (see ``unified_lse_offset``) takes any contiguous
    view of ``total_q * Hq`` elements, e.g. [B, Hq, S, 1]."""
    if lse_layout not in UNIFIED_LSE_LAYOUTS:
        raise ValueError(
            f"lse_layout must be one of {UNIFIED_LSE_LAYOUTS}, got {lse_layout!r}"
        )
    if not problem.emit_lse:
        if lse is not None:
            raise ValueError("lse requires problem.emit_lse=True")
        return
    if lse is None:
        raise ValueError("emit_lse=True requires a caller-owned lse buffer")
    expected = (problem.total_q, problem.num_query_heads, 1)
    if lse_layout == "head_major":
        # Any contiguous view of the elements; _check_lse_buffer rejects a non-tensor.
        if hasattr(lse, "is_contiguous"):
            if not lse.is_contiguous():
                raise ValueError("lse must be contiguous")
            lse = lse.reshape(-1)
        expected = (problem.total_q * problem.num_query_heads,)
    _check_lse_buffer(
        lse,
        q,
        expected,
        {
            "q": q,
            "k": k,
            "v": v,
            "out": out,
            "cu_seqlens_q": cu_seqlens_q,
            "seqused_k": seqused_k,
            "block_table": block_table,
            "sinks": sinks,
            "alibi_slopes": alibi_slopes,
            "qq_bias": qq_bias,
            "additive_bias": additive_bias,
        },
    )
