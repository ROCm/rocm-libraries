# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side pieces the gfx942 and gfx950 chunkwise KDA / GDN builders share.

Torch-free: inputs are seeded numpy arrays in the kernels' storage types (bf16
as raw ``uint16`` bits, :mod:`rocke.numeric.storage`), the per-chunk tile
workspace is device memory the rocKE runtime allocates, and a parity check is
scored by :func:`score`. The references themselves live in
:mod:`rocke.numeric.gated_delta`.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.numeric.gated_delta import CHUNKWISE_TILES, chunkwise_tiles, l2_normalize
from rocke.runtime.device_array import DeviceArray

__all__ = [
    "ChunkTiles",
    "I32_MAX",
    "check_i32_index_span",
    "check_prep",
    "dense_inputs",
    "initial_state",
    "score",
    "tile_inputs",
    "worst_relative_error",
]

#: Floor of the peak a relative error divides by, so an all-zero reference
#: yields the absolute error rather than a division by zero.
_PEAK_FLOOR = 1e-30

#: The tiles stored as bf16, in pool order; ``dec`` is a separate fp32 buffer.
_BF16_TILES = tuple(name for name in CHUNKWISE_TILES if name != "dec")

#: Signed 32-bit integer maximum; every element offset in the chunkwise KDA /
#: GDN kernels is computed in i32, so any tensor with element count above this
#: bound wraps negative or modulo 2^32.
I32_MAX = (1 << 31) - 1


def check_i32_index_span(
    *,
    head_k: int,
    head_v: int,
    chunk: int,
    batch: int | None = None,
    heads: int | None = None,
    tseq: int | None = None,
    bh: int | None = None,
    nc: int | None = None,
    num_tiles: int | None = None,
    kv_group: int = 1,
) -> int:
    """Reject shapes whose i32 element indices would overflow in the kernel.

    Checks every global tensor span indexed with 32-bit signed arithmetic:

    - Raw token-major ``[B, T, Hk, DK]`` (``q``/``k``/``g``):
      ``batch * tseq * (heads // kv_group) * head_k``
    - Raw token-major ``[B, T, H, DV]`` (``v``/``o``):
      ``batch * tseq * heads * head_v``
    - Flat chunk-packed ``[NT, C * D]`` (inputs, outputs, workspace tiles):
      ``num_tiles * chunk * max(head_k, head_v, chunk)``
    - State ``[BH, DV, DK]`` (``h0``/``ht``):
      ``bh * head_v * head_k``

    ``head_v`` and ``chunk`` are required: pass ``head_v=0`` when the launch
    reads no DV-sized buffer and ``chunk=0`` when it has no packed tiles. Each
    input family must be supplied whole, or a :class:`ValueError` names what
    is missing:

    - raw token-major: ``batch``, ``heads`` and ``tseq`` (``batch``/``heads``
      always travel together);
    - packed tiles (``chunk > 0``): ``num_tiles``, otherwise ``bh`` (or
      ``batch`` + ``heads``) plus ``nc`` or ``tseq``;
    - state (``head_v > 0``): ``bh`` (or ``batch`` + ``heads``).

    Raises :class:`ValueError` if any span exceeds :data:`I32_MAX`
    (``2**31 - 1``), or if the call formed no span at all. Returns the maximum
    element count checked.
    """
    kv_group_i = int(kv_group)
    if kv_group_i <= 0:
        raise ValueError(f"kv_group must be positive, got {kv_group}")
    dk = int(head_k)
    dv = int(head_v)
    c = int(chunk)
    spans: dict[str, int] = {}

    if (batch is None) != (heads is None):
        missing = "heads" if heads is None else "batch"
        raise ValueError(
            f"check_i32_index_span: batch and heads go together; {missing} is missing"
        )
    if tseq is not None and batch is None and bh is None:
        raise ValueError(
            "check_i32_index_span: tseq given without batch+heads (raw token-major) "
            "or bh (packed tiles); the other half of the family is missing"
        )

    raw_complete = batch is not None and heads is not None and tseq is not None
    if raw_complete:
        b_i, h_i, t_i = int(batch), int(heads), int(tseq)
        hk_i = h_i // kv_group_i
        spans["raw q/k"] = b_i * t_i * hk_i * dk
        spans["raw beta/a"] = b_i * t_i * h_i
        if dv > 0:
            spans["raw v/o"] = b_i * t_i * h_i * dv

    bh_eff = (
        int(bh)
        if bh is not None
        else (
            int(batch) * int(heads) if batch is not None and heads is not None else None
        )
    )

    nt_eff = None
    if num_tiles is not None:
        if c <= 0:
            raise ValueError(
                f"check_i32_index_span: num_tiles={num_tiles} given but chunk={chunk}; "
                "packed tiles need chunk > 0"
            )
        nt_eff = int(num_tiles)
    elif nc is not None:
        if bh_eff is None:
            raise ValueError(
                "check_i32_index_span: nc given without bh (or batch+heads); "
                "packed tiles need the head count"
            )
        if c <= 0:
            raise ValueError(
                f"check_i32_index_span: nc={nc} given but chunk={chunk}; "
                "packed tiles need chunk > 0"
            )
        nt_eff = bh_eff * int(nc)
    elif c > 0 and bh_eff is not None and tseq is not None:
        nt_eff = bh_eff * (int(tseq) // c)

    state_formed = bh_eff is not None and dv > 0
    if c > 0 and nt_eff is None:
        raise ValueError(
            f"check_i32_index_span: chunk={chunk} given but no packed form is "
            "complete (need num_tiles, or bh/batch+heads with nc or tseq); "
            "pass chunk=0 for a launch with no packed tiles"
        )
    if tseq is not None and not raw_complete and nt_eff is None:
        raise ValueError(
            f"check_i32_index_span: tseq={tseq} given but it feeds no span; the raw "
            "token-major family needs batch and heads as well, and the packed form "
            f"needs chunk > 0 (got chunk={chunk}) with bh or batch+heads"
        )

    if nt_eff is not None:
        spans["packed tiles (C*DK)"] = nt_eff * c * dk
        spans["packed tiles (C*C)"] = nt_eff * c * c
        if dv > 0:
            spans["packed v/o (C*DV)"] = nt_eff * c * dv

    if state_formed:
        spans["state (DV*DK)"] = bh_eff * dv * dk

    if not spans:
        raise ValueError(
            "check_i32_index_span: no span formed; supply raw (batch, heads, tseq), "
            "packed (num_tiles, or bh with nc/tseq, and chunk > 0) or state "
            "(bh with head_v > 0) arguments"
        )
    worst_name, worst_elems = max(spans.items(), key=lambda kv: kv[1])
    if worst_elems > I32_MAX:
        raise ValueError(
            f"{worst_name} element span {worst_elems} exceeds signed i32 "
            f"index limit {I32_MAX} (2**31 - 1); kernel addressing would wrap"
        )
    return worst_elems


def dense_inputs(
    batch: int,
    heads: int,
    tokens: int,
    head_k: int,
    head_v: int,
    *,
    gate_low: float = -0.5,
    seed: int = 0,
) -> tuple[np.ndarray, ...]:
    """``(q, k, v, g, beta)`` for ``[B, H, T, *]`` chunkwise KDA.

    ``q``/``k`` are L2-normalised normals and ``v`` normals scaled by 0.2, all
    bf16 bits; ``g`` (the per-channel log decay) is uniform in
    ``(gate_low, 0]`` and ``beta`` uniform in ``[0, 1)``, both fp32.
    """
    rng = np.random.default_rng(seed)
    q = l2_normalize(rng.standard_normal((batch, heads, tokens, head_k)))
    k = l2_normalize(rng.standard_normal((batch, heads, tokens, head_k)))
    v = 0.2 * rng.standard_normal((batch, heads, tokens, head_v))
    g = gate_low * rng.random((batch, heads, tokens, head_k))
    beta = rng.random((batch, heads, tokens))
    return (
        storage.encode(q, "bf16"),
        storage.encode(k, "bf16"),
        storage.encode(v, "bf16"),
        storage.encode(g, "fp32"),
        storage.encode(beta, "fp32"),
    )


def tile_inputs(
    num_tiles: int, chunk: int, head_k: int, *, gate_low: float = -0.5, seed: int = 0
) -> tuple[np.ndarray, ...]:
    """``(q, k, g, beta)`` for ``num_tiles`` independent chunks: ``[NT, C, DK]``
    and ``[NT, C]``, drawn as in :func:`dense_inputs` (no ``v``)."""
    rng = np.random.default_rng(seed)
    q = l2_normalize(rng.standard_normal((num_tiles, chunk, head_k)))
    k = l2_normalize(rng.standard_normal((num_tiles, chunk, head_k)))
    g = gate_low * rng.random((num_tiles, chunk, head_k))
    beta = rng.random((num_tiles, chunk))
    return (
        storage.encode(q, "bf16"),
        storage.encode(k, "bf16"),
        storage.encode(g, "fp32"),
        storage.encode(beta, "fp32"),
    )


def initial_state(
    batch: int, heads: int, head_k: int, head_v: int, *, seed: int = 7
) -> np.ndarray:
    """A non-zero fp32 state ``[B, H, DK, DV]`` carried into prefill."""
    rng = np.random.default_rng(seed)
    return storage.encode(
        0.1 * rng.standard_normal((batch, heads, head_k, head_v)), "fp32"
    )


class ChunkTiles:
    """Device memory for the six per-chunk tiles of ``num_tiles`` chunks.

    ``a``/``aqk`` ``[NT, C, C]``, ``gk``/``gq`` ``[NT, C, DK]`` and ``kt``
    ``[NT, DK, C]`` are bf16 views of one allocation (six separate allocations
    show up on the host critical path at short sequences, and the tiles are
    always produced and consumed together); ``dec`` ``[NT, DK]`` is fp32.
    ``self[name]`` is a tile's :class:`DeviceArray`, for a launcher's values.
    Zero-filled until a prep kernel writes it.
    """

    def __init__(self, num_tiles: int, chunk: int, head_k: int) -> None:
        self.shapes = {
            "a": (num_tiles, chunk, chunk),
            "gk": (num_tiles, chunk, head_k),
            "gq": (num_tiles, chunk, head_k),
            "aqk": (num_tiles, chunk, chunk),
            "kt": (num_tiles, head_k, chunk),
            "dec": (num_tiles, head_k),
        }
        counts = [int(np.prod(self.shapes[name])) for name in _BF16_TILES]
        pool = DeviceArray.zeros((sum(counts),), "bf16")
        self._tiles = {}
        offset = 0
        for name, count in zip(_BF16_TILES, counts, strict=True):
            self._tiles[name] = pool.view(self.shapes[name], offset=offset)
            offset += count
        self._tiles["dec"] = DeviceArray.zeros(self.shapes["dec"], "fp32")

    def __getitem__(self, name: str) -> DeviceArray:
        return self._tiles[name]

    def read(self) -> dict[str, np.ndarray]:
        """Every tile's values as fp32 host arrays (blocking copies)."""
        tiles = {
            name: storage.decode(self[name].values(), "bf16") for name in _BF16_TILES
        }
        tiles["dec"] = self["dec"].values()
        return {name: tiles[name] for name in CHUNKWISE_TILES}


def worst_relative_error(
    pairs: Iterable[tuple[str, np.ndarray, np.ndarray]], *, verbose: bool = False
) -> float:
    """The worst :func:`rocke.numeric.compare.peak_relative_error` over
    ``(name, got, ref)`` pairs (the peak floored at ``1e-30``).

    NaN when any ``got`` holds a NaN, so a NaN never passes a ``<=`` test.
    With ``verbose`` it prints one line per pair.
    """
    worst = 0.0
    for name, got, ref in pairs:
        rel = peak_relative_error(got, ref, floor=_PEAK_FLOOR)
        worst = rel if np.isnan(rel) else max(worst, rel)
        if verbose:
            peak = max(float(np.abs(ref).max()), _PEAK_FLOOR)
            print(
                f"  {name:12s} max_abs={rel * peak:.3e} rel={rel:.3e} "
                f"ref_absmax={peak:.3e} finite={bool(np.isfinite(got).all())}"
            )
    return worst


def score(
    pairs: Iterable[tuple[str, np.ndarray, np.ndarray]],
    tol: float,
    *,
    verbose: bool = True,
) -> float:
    """:func:`worst_relative_error` of ``pairs``; with ``verbose`` it also
    prints the verdict against ``tol``."""
    worst = worst_relative_error(pairs, verbose=verbose)
    if verbose:
        verdict = "PASS" if worst <= tol else "FAIL"
        print(f"  -> worst rel {worst:.3e}  tol {tol:.1e}  {verdict}")
    return worst


def check_prep(
    spec, run_prep, num_tiles: int, *, gate_low: float, tol: float, verbose: bool
) -> bool:
    """Run a prep kernel (``run_prep``, the arch builder's launch) on
    :func:`tile_inputs` and score all six tiles against
    :func:`rocke.numeric.gated_delta.chunkwise_tiles`; True when every tile is
    within ``tol``."""
    chunk, head_k = spec.tile.chunk, spec.head_k
    q, k, g, beta = tile_inputs(num_tiles, chunk, head_k, gate_low=gate_low)
    scale = head_k**-0.5
    tiles = ChunkTiles(num_tiles, chunk, head_k)
    run_prep(
        spec,
        DeviceArray(q.reshape(num_tiles, -1), "bf16"),
        DeviceArray(k.reshape(num_tiles, -1), "bf16"),
        DeviceArray(g.reshape(num_tiles, -1)),
        DeviceArray(beta),
        tiles,
        scale,
    )
    got = tiles.read()
    ref = chunkwise_tiles(
        storage.decode(q, "bf16"), storage.decode(k, "bf16"), g, beta, scale
    )
    pairs = [(name, got[name], ref[name]) for name in ref]
    # A's diagonal is beta and dominates its magnitude, so scoring the whole
    # tile against its own absmax would hide the off-diagonal terms -- which are
    # the part that actually came out of the solve. Score them separately.
    pairs.append(("a_low", np.tril(got["a"], -1), np.tril(ref["a"], -1)))
    return score(pairs, tol, verbose=verbose) <= tol
