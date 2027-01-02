# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks of a packed varlen dense-attention launch (gfx950 dense prefill).

Packed varlen q/k/v/out are ``[tokens, heads, head_size]``; sequence ``s`` holds
the rows ``cu_seqlens[s]`` up to ``cu_seqlens[s + 1]``. The kernel takes each
workgroup's sequence bounds from these runtime offsets and bounds its K/V buffer
by the end of its own sequence, and nothing on the device checks the offsets
against the tensors. The packed body also has no per-sequence tail: it runs
``kv_len // block_n`` KV tiles and stores every row of a ``block_m`` query tile.
So an offset array that disagrees with the tensors reads past the allocation or
another sequence's rows, and a length that is not a whole number of tiles
drops keys or writes into the next sequence's output rows, with no error.
:func:`validate_varlen_offsets` is the one home of those rules, with or without
the LSE output.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kernels.common.attention_dense_spec import AttentionDenseSpec

__all__ = ["check_bottom_right_lengths", "sequence_lengths", "validate_varlen_offsets"]


def _offsets_failure(detail: str) -> ValueError:
    """A refusal of the launch's offsets, worded as the launch's other checks
    (``attention_dense_spec.validate_dense_tensor_shapes``) are."""
    return ValueError(f"attention_dense launch failed - {detail}")


def _packed_lengths(
    spec: AttentionDenseSpec,
    cu_seqlens_q: object,
    cu_seqlens_kv: object,
    *,
    q_tokens: int,
    kv_tokens: int,
    device: int | None,
) -> tuple[list[int], list[int]]:
    """Check both ``cu_seqlens`` arrays of a packed launch; return the lengths.

    Each array must be a contiguous int32 ``[batch + 1]`` array (anything
    :func:`rocke.runtime.device_array.array_info` describes) on ``device``, the
    launch's q device (the kernel dereferences the offsets). Its first offset is
    0, it never decreases, and its last offset is the packed tensor's token count
    (``q_tokens`` for ``cu_seqlens_q``, ``kv_tokens`` for ``cu_seqlens_kv``).
    Every sequence length is at most the spec's maximum (``seqlen_q`` /
    ``seqlen_kv``) and a multiple of the spec's tile (``block_m`` / ``block_n``).
    Raises ``ValueError`` naming the array, the entry and the rule it breaks.
    Copies both arrays to the host (a device->host sync).

    Returns ``(q_lengths, kv_lengths)``, one entry per sequence.
    """
    from rocke.runtime.device_array import array_info, host_values

    lengths = []
    for name, offsets_array, tokens, tile_name, maximum_name in (
        ("cu_seqlens_q", cu_seqlens_q, q_tokens, "block_m", "seqlen_q"),
        ("cu_seqlens_kv", cu_seqlens_kv, kv_tokens, "block_n", "seqlen_kv"),
    ):
        tile = getattr(spec, tile_name)
        maximum = getattr(spec, maximum_name)
        info = array_info(offsets_array)
        if info.device != device:
            raise _offsets_failure(
                f"{name}.device={info.device}, expected q's device {device}"
            )
        if info.dtype != "i32":
            raise _offsets_failure(f"{name}.dtype={info.dtype!r}, expected 'i32'")
        if info.shape != (spec.batch + 1,):
            raise _offsets_failure(
                f"{name}.shape={info.shape}, expected (batch+1,)=({spec.batch + 1},)"
            )
        if not info.is_contiguous():
            raise _offsets_failure(
                f"{name}.strides={info.strides}, expected a contiguous array"
            )
        lengths.append(
            sequence_lengths(
                name,
                host_values(offsets_array).tolist(),
                tokens,
                maximum=maximum,
                maximum_name=maximum_name,
                tile=tile,
                tile_name=tile_name,
            )
        )
    return lengths[0], lengths[1]


def sequence_lengths(
    name: str,
    offsets: list[int],
    tokens: int,
    *,
    maximum: int,
    maximum_name: str,
    tile: int = 1,
    tile_name: str = "",
) -> list[int]:
    """Per-sequence lengths of the host offsets ``name`` of a packed tensor of
    ``tokens`` rows: the offsets start at 0, never decrease and end at
    ``tokens``, and each length is at most ``maximum`` and a multiple of
    ``tile``. Raises ``ValueError`` naming the entry and the rule it breaks."""
    if offsets[0] != 0:
        raise _offsets_failure(f"{name}[0]={offsets[0]}, expected 0")
    if offsets[-1] != tokens:
        raise _offsets_failure(
            f"{name}[{len(offsets) - 1}]={offsets[-1]}, expected the packed tensor's "
            f"token count {tokens}"
        )
    lengths = []
    for index, (start, stop) in enumerate(itertools.pairwise(offsets)):
        length = stop - start
        if length < 0:
            raise _offsets_failure(
                f"{name}[{index + 1}]={stop}, expected at least "
                f"{name}[{index}]={start} (non-decreasing offsets)"
            )
        if length > maximum:
            raise _offsets_failure(
                f"{name} lengths[{index}]={length}, expected at most "
                f"{maximum_name}={maximum}"
            )
        if length % tile:
            raise _offsets_failure(
                f"{name} lengths[{index}]={length}, expected a multiple of "
                f"{tile_name}={tile} (the packed body has no per-sequence tail)"
            )
        lengths.append(length)
    return lengths


def check_bottom_right_lengths(q_lengths: list[int], kv_lengths: list[int]) -> None:
    """Bottom-right causal shifts each sequence's diagonal by its own
    ``kv_len - q_len``, and the varlen bodies take only a non-negative shift."""
    for index, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        if q_len > kv_len:
            raise _offsets_failure(
                f"varlen sequence {index}: q_len={q_len} > kv_len={kv_len}; "
                "bottom-right causal needs q_len <= kv_len per sequence"
            )


def validate_varlen_offsets(
    spec: AttentionDenseSpec,
    cu_seqlens_q: object,
    cu_seqlens_kv: object,
    *,
    q_tokens: int,
    kv_tokens: int,
    device: int | None,
) -> None:
    """Host check of a packed varlen launch's offsets, with or without LSE.

    ``q_tokens`` and ``kv_tokens`` are the packed q and K/V tensors' token
    counts and ``device`` is q's device. The offsets must be contiguous int32
    ``[batch + 1]`` arrays on that device that start at 0, never decrease and end
    at those counts, with every sequence length at most the spec's ``seqlen_q`` /
    ``seqlen_kv`` and a multiple of its ``block_m`` / ``block_n``; a malformed
    array raises ``ValueError``.

    Then the empty sequences. The prologue always scores KV tile 0, which for a
    sequence with queries and no keys is the next sequence's keys (or, for the
    last one, K/V past the packed tensor): with LSE that is a ``ValueError``,
    without it a ``NotImplementedError`` (``NOT_YET_IMPLEMENTED``). A slot with
    no queries returns on the query-block bound before it loads K/V or writes a
    row, so it may have no keys in every path. With a sliding window and neither
    LSE nor an additive bias, a sequence whose last query rows see no key
    (``q_len - kv_len >= window``) is a ``NotImplementedError`` too: only the
    LSE and bias epilogues zero such a row; the plain one stores the mean of V.
    Both ``NotImplementedError`` refusals are implementation shortcuts of the
    packed body, not hardware limits. With sinks and without LSE neither is
    refused: the sink seeds every row's softmax (``m`` = sink logit, ``l`` = 1),
    so a keyless row comes out as 0, the reference value. Under
    ``causal_bottom_right`` each sequence shifts its diagonal by its own
    ``kv_len - q_len``, and the varlen bodies take only a non-negative shift:
    ``q_len > kv_len`` raises ``ValueError``.

    Copies both offset arrays to the host (a device->host sync).
    """
    q_lengths, kv_lengths = _packed_lengths(
        spec,
        cu_seqlens_q,
        cu_seqlens_kv,
        q_tokens=q_tokens,
        kv_tokens=kv_tokens,
        device=device,
    )
    window = spec.sliding_window
    # The additive bias is a field of the arch specs (gfx942, gfx950), not of the
    # shared AttentionDenseSpec.
    biased = getattr(spec, "use_additive_bias", False)
    sinks_cover = spec.use_sinks and not spec.emit_lse
    check_window = window and not spec.emit_lse and not spec.use_sinks and not biased
    for index, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        if q_len > 0 and kv_len == 0:
            if sinks_cover:
                continue
            if spec.emit_lse:
                raise _offsets_failure(
                    f"cu_seqlens_kv lengths[{index}]=0, expected a nonempty KV "
                    "sequence with emit_lse"
                )
            raise NotImplementedError(
                f"NOT_YET_IMPLEMENTED: packed KV sequence {index} must be nonempty "
                "without LSE"
            )
        if check_window and q_len - kv_len >= window:
            raise NotImplementedError(
                f"NOT_YET_IMPLEMENTED: sequence {index}: sliding_window={window} over "
                f"q_len={q_len}, kv_len={kv_len} leaves query rows with no key; "
                "use emit_lse"
            )
    if spec.causal_bottom_right:
        check_bottom_right_lengths(q_lengths, kv_lengths)
