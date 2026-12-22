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

Neither is ``I32_MAX - (seqlen_q - 1)``, the ceiling for the last *real* query
row, which is the tempting bound and is neither kernel's largest position. Each
bound lives beside the kernel whose arithmetic it limits, in
``kernels.common.dsa_topk.validate_causal_base`` and in this package's
``manifest._validate_q_pos_base``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kernels.common.dsa_topk import int_field_errors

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
    default: Optional[Sequence[int]] = None,
) -> Tuple[int, int, int]:
    """Pick the shape to launch: ``--shape`` when given, else the default.

    ``(0, 0, 0)`` counts as not given, because the remote CLI passes it for an
    omitted ``--shape`` rather than omitting the key. ``kind`` and ``dims``
    name the manifest and its three dimensions in the error.

    ``default`` is the shape to use when the manifest carries no
    ``default_shape`` at all. Each caller passes its own, so a manifest without
    the key still runs, and the fallback is an explicit argument rather than a
    constant hidden in here. With no ``default`` either, a missing key raises.

    Dimensions are type-checked, not coerced, the same way
    ``kernels.common.dsa_topk`` does it: a ``--shape`` of ``1024.9`` must not
    truncate and ``True`` must not pass as 1.
    """
    if shape is None or shape == (0, 0, 0):
        ds = manifest.get("default_shape", default)
        if ds is None or len(ds) != 3:
            raise ValueError(f"{kind} default_shape must be [{dims}], got {ds!r}")
        shape = (ds[0], ds[1], ds[2])
    bad = int_field_errors(**{d.strip(): v for d, v in zip(dims.split(","), shape)})
    if bad:
        raise ValueError(f"{kind} shape: {bad}")
    return int(shape[0]), int(shape[1]), int(shape[2])
