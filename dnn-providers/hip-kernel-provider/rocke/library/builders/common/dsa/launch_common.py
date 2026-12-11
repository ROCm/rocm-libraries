# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Launch-time helpers the DSA manifests share.

The indexer manifest and the top-k manifest both pack a v1 manifest for the
numpy ``run_manifest`` path, so the pieces that are genuinely the same live here
rather than in two copies that drift apart.

What is NOT here, deliberately: the ``q_pos_base`` bound. The two kernels need
different bounds and look identical only by accident. The indexer needs
``q_pos_base + q`` to fit i32, so its ceiling is ``I32_MAX - (seqlen_q - 1)``.
The top-k kernel's candidate count is the position *plus one*, so it needs
``q_pos_base + seqlen_q`` to fit, one tighter. The top-k copy started as a
transcription of the indexer's and inherited the looser bound, which let the
last row's count wrap. Sharing one function would have forced one of the two to
be wrong, so each keeps its own next to the kernel whose arithmetic it bounds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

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
