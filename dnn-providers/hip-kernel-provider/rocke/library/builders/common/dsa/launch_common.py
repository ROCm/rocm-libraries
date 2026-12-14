# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Launch-time helpers the DSA manifests share.

The indexer manifest and the top-k manifest both pack a v1 manifest for the
numpy ``run_manifest`` path, so the pieces that are genuinely the same live here
rather than in two copies that drift apart.

What is NOT here, deliberately: the ``q_pos_base`` bound. Each kernel forms a
different largest position, so a shared function would have to be wrong for one
of them.

* The indexer's MFMA body computes ``q_pos_base + q_tile_base + 15`` for its
  causal skip, with ``q_tile_base`` a multiple of 16 and a ceiling grid, so it
  reaches ``q_pos_base + round_up(seqlen_q, 16) - 1``.
* Top-k's candidate count is the position *plus one* and it has no tile, so it
  reaches ``q_pos_base + seqlen_q``.

Both bounds were wrong before, and in the same way: each was written as
``I32_MAX - (seqlen_q - 1)``, the ceiling for the last *real* query row, which
is neither kernel's largest position. Top-k inherited it by transcription from
the indexer. Each now lives beside the kernel whose arithmetic it bounds, in
``kernels.common.dsa_topk.validate_causal_base`` and in this package's
``manifest._validate_q_pos_base``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

I32_MAX = 2**31 - 1


def with_size_bytes(signature: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate a kernel signature with the byte width of each argument.

    The remote runner packs the kernarg buffer from this, so a missing width is
    a silently misaligned launch rather than an error. Pointers are 8 bytes,
    i32 and f32 are 4, and anything else is assumed 8 rather than guessed
    narrower: over-reserving misaligns nothing, under-reserving does.
    """
    out: List[Dict[str, Any]] = []
    for arg in signature:
        item = dict(arg)
        ty = str(item["type"])
        if ty.startswith("ptr"):
            item.setdefault("size_bytes", 8)
        elif ty in ("i32", "f32"):
            item.setdefault("size_bytes", 4)
        else:
            item.setdefault("size_bytes", 8)
        out.append(item)
    return out


def resolve_shape(
    manifest: Mapping[str, Any],
    shape: Optional[Tuple[int, int, int]],
    *,
    kind: str,
    dims: str,
) -> Tuple[int, int, int]:
    """Pick the shape to launch: ``--shape`` when given, else the default.

    ``(0, 0, 0)`` counts as not given, because the remote CLI passes it for an
    omitted ``--shape`` rather than omitting the key. ``kind`` and ``dims``
    only name the manifest and its three dimensions in the error, which is the
    sole thing the indexer and top-k copies of this differed by.
    """
    if shape is None or shape == (0, 0, 0):
        ds = manifest.get("default_shape")
        if ds is None or len(ds) != 3:
            raise ValueError(f"{kind} default_shape must be [{dims}], got {ds!r}")
        return int(ds[0]), int(ds[1]), int(ds[2])
    return int(shape[0]), int(shape[1]), int(shape[2])
