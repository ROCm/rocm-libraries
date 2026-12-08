# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the gfx1250 MX TDM GEMM pipelines' Python modules share (mx_tdm_scheduled, mx_tdm_ring).

The problem extents that bound an instance's offsets and the cluster's tile grid rule, as the C++
side's MxTdmProblemSpans and MxTdmClusterDividesGrid (include/ck_tile/ops/gemm/pipeline/
mx_gemm_tdm_problem.hpp), and the expansion of a ``tuning_config`` section. Each module loads this
file by its path, as the dispatcher and the parity generators load the modules.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

#: Offsets past this are not 32-bit.
I32_SPAN = 1 << 31
#: K values per word of the K-major scales ([ceil(K / 128)][M or N][4]).
SCALE_K_STEP = 128


def ceil_div(v: int, d: int) -> int:
    return (v + d - 1) // d


def round_up(v: int, m: int) -> int:
    return ceil_div(v, m) * m


def packed_k(k: int, bits: int) -> int:
    """Bytes of k K values of an A or B row of bits-bit elements: 6-bit elements take 3 bytes per
    4 values."""
    return k // 4 * 3 if bits == 6 else k // (8 // bits)


class Spans(NamedTuple):
    """The extents of an M x N x K problem that bound an instance's offsets (MxTdmProblemSpans): M
    and N rounded up to whole tiles (a partial last tile's rows reach the next whole tile), the
    bytes of an A or B row and the K steps of the K-major scales."""

    span_m: int
    span_n: int
    packed_k: int
    k_steps: int

    def wide_a(self) -> bool:
        """A's byte offsets pass 2^31 (WideA)."""
        return self.span_m * self.packed_k > I32_SPAN

    def wide_b(self) -> bool:
        """B's byte offsets pass 2^31 (WideB)."""
        return self.span_n * self.packed_k > I32_SPAN

    def wide_d(self) -> bool:
        """D's element offsets pass 2^31 (WideD)."""
        return self.span_m * self.span_n > I32_SPAN

    def scale_span(self) -> bool:
        """The K-major scales of A or B pass 2^31 bytes; their offsets stay 32-bit."""
        return max(self.span_m, self.span_n) * self.k_steps * 4 > I32_SPAN


def spans(M: int, N: int, K: int, tile_m: int, tile_n: int, bits: int) -> Spans:
    """The Spans of an M x N x K problem on a tile_m x tile_n tile of bits-bit A and B."""
    return Spans(
        round_up(M, tile_m),
        round_up(N, tile_n),
        packed_k(K, bits),
        ceil_div(K, SCALE_K_STEP),
    )


def cluster_divides_grid(
    M: int, N: int, tile_m: int, tile_n: int, cluster_dim: Sequence[int]
) -> bool:
    """Whether the cluster (x N tiles by y M tiles) divides the grid of an M x N problem's tiles
    (a partial last tile counts): MxTdmClusterDividesGrid."""
    cx, cy = cluster_dim[0], cluster_dim[1]
    return ceil_div(N, tile_n) % cx == 0 and ceil_div(M, tile_m) % cy == 0


def expand_tuning_config(
    tuning_config: Optional[Dict],
    normalize: Callable[[Dict], Dict[str, object]],
    label: str = "tuning_config.",
) -> List[Dict[str, object]]:
    """The product of a tuning section ({"key": {"values": [...]}}), each combination normalized
    by the pipeline's normalize; label prefixes a key in the error of a key without values."""
    tuning_config = tuning_config or {}
    keys = sorted(tuning_config)
    values = []
    for key in keys:
        entry = tuning_config[key]
        vals = entry.get("values") if isinstance(entry, dict) else entry
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"{label}{key} must be {{'values': [...]}} with a value")
        values.append(vals)
    return [normalize(dict(zip(keys, combo))) for combo in itertools.product(*values)]


def cpp_cluster_sequence(cluster_dim: Sequence[int]) -> str:
    """The ClusterTileGemmShape cluster of a cluster_dim (x, y, 1): (M tiles, N tiles, 1)."""
    return f"ck_tile::sequence<{cluster_dim[1]}, {cluster_dim[0]}, 1>"


__all__ = [
    "I32_SPAN",
    "SCALE_K_STEP",
    "Spans",
    "ceil_div",
    "cluster_divides_grid",
    "cpp_cluster_sequence",
    "expand_tuning_config",
    "packed_k",
    "round_up",
    "spans",
]
