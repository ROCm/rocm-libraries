# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Online-softmax atom (AICK-3607, F8): `OnlineSoftmax`, the running max, the probabilities, the running
sum and the rescale of a flash-attention loop.

One KV tile does, per query (one accumulator column):

1. `step`: the tile max (`RowReduce` max), the new running max `m_new`, and `alpha = 2^(m - m_new)`.
2. `prob`: `p = 2^(s - m_new)` per score. The row sum of `p` uses `RowReduce` sum (`fold`, `across`).
3. `update_l`: `l_new = l * alpha + l_tile`. `rescale`: `O *= alpha`.

After the loop, `finish` gives `1 / l`.

Two forms of the scale exist. Both are arch facts of the kernel, not tuning knobs:

| `scale_at` | Scores        | Row max              | Exp argument               | Kernel   |
|------------|---------------|----------------------|----------------------------|----------|
| `"score"`  | already scaled | `max(s)`            | `s - m_new`                | gfx942   |
| `"max"`    | raw           | `max(s) * scale`     | `fma(s, scale, -m_new)`    | gfx950   |

`"max"` needs `scale > 0`: the max commutes with the scale only then. The author states this with
`scale_positive=True`; without it the atom refuses `"max"`.

**exp** `"fast"` emits `exp2_fast` (one `v_exp_f32`, no range reduction). It needs small arguments: no
overflow. The atom builds every argument itself. `m - m_new <= 0` and `s - m_new <= 0` (`m_new >= every
s`) in the `"score"` form. In the `"max"` form `m_new` is a rounded product, so `fma(s, scale, -m_new)`
can be one rounding step above 0. With **lazy** the row keeps its max while the tile max is at most
`lazy` above it; then the argument is at most `lazy`, and `p` is at most `2^lazy`. The atom refuses
`lazy >= 16`: `p` must fit the f16 operand (max 65504). **lazy** also gives `skip`: true when every row of
the wave keeps its max. `rescale_lazy` then skips the O and l rescale through a 0/1-trip loop.

The row sum folds one `p` at a time (`sum_reduce.fold`) in the order the kernel gives. A kernel that
sums pairs of `<2 x f32>` in a tree has other bits; it is not this atom.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from .epilogue import AccLayout, Elementwise
from .reduce import RowReduce

__all__ = ["OnlineSoftmax"]

LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class OnlineSoftmax:
    """Online softmax over the columns of the score layout `acc` (rows are keys)."""

    acc: AccLayout
    scale_at: str = "score"
    exp: str = "fast"
    lazy: Optional[float] = None
    scale_positive: bool = False

    def __post_init__(self) -> None:
        if self.scale_at not in ("score", "max"):
            raise ValueError(
                f"scale_at must be 'score' or 'max', got {self.scale_at!r}"
            )
        if self.exp not in ("fast", "exact"):
            raise ValueError(f"exp must be 'fast' or 'exact', got {self.exp!r}")
        if self.scale_at == "max" and not self.scale_positive:
            raise ValueError(
                "scale_at='max' scales the row max: it is the max of the scaled scores only when "
                "scale > 0. State it with scale_positive=True"
            )
        if self.lazy is not None and not 0 <= self.lazy < 16:
            raise ValueError(
                f"lazy must be in [0, 16): p reaches 2^lazy and must fit f16, got {self.lazy}"
            )

    @staticmethod
    def log2_scale(b: Any, scale: Any) -> Any:
        """`scale * log2(e)`: the scale of the scores in the base-2 exponential."""
        return b.fmul(scale, b.const_f32(LOG2E))

    @property
    def max_reduce(self) -> RowReduce:
        return RowReduce(self.acc, "max")

    @property
    def sum_reduce(self) -> RowReduce:
        return RowReduce(self.acc, "sum")

    def exp2(self, b: Any, x: Any) -> Any:
        return b.exp2_fast(x) if self.exp == "fast" else b.exp2(x)

    # -- per tile ---------------------------------------------------------------------------------
    def step(
        self,
        b: Any,
        scores: Sequence[Sequence[Any]],
        m_i: Any,
        fill: Any,
        scale: Any = None,
    ) -> Tuple[Any, Any, Any]:
        """`(m_new, alpha, skip)` for one tile. `fill` is the start of the max fold (the mask fill).
        `skip` is `None` without `lazy`."""
        red = self.max_reduce
        x = fill
        for regs in scores:
            for v in regs:
                x = red.fold(b, x, v)
        tile_max = red.across(b, x)
        if self.scale_at == "max":
            tile_max = b.fmul(tile_max, self._scale(scale))
        if self.lazy is not None:
            within = b.fcmp("ole", b.fsub(tile_max, m_i), b.const_f32(self.lazy))
            below = b.select(within, b.const_i32(1), b.const_i32(0))
            skip = b.cmp_ne(b.wave_all(below), b.const_i32(0))
            m_new = b.select(within, m_i, b.fmax(m_i, tile_max))
        else:
            within = skip = None
            m_new = b.fmax(m_i, tile_max)
        alpha = self.exp2(b, b.fsub(m_i, m_new))
        if within is not None:
            alpha = b.select(within, b.const_f32(1.0), alpha)
        return m_new, alpha, skip

    def neg_max(self, b: Any, m_new: Any) -> Any:
        """`-m_new`, the addend of the fused exp argument (`scale_at="max"`). Emit it once per tile."""
        return b.fneg(m_new)

    def prob(
        self, b: Any, s: Any, m_new: Any = None, scale: Any = None, neg_m: Any = None
    ) -> Any:
        """`p = 2^(s - m_new)`. `"score"` takes `m_new`; `"max"` takes `scale` and `neg_m`."""
        if self.scale_at == "score":
            return self.exp2(b, b.fsub(s, m_new))
        if neg_m is None:
            raise ValueError("scale_at='max' needs neg_m (neg_max(m_new))")
        return self.exp2(b, b.fma(s, self._scale(scale), neg_m))

    def add_sum(self, b: Any, l_i: Any, l_tile: Any) -> Any:
        """`l_i + l_tile`: the running sum after a lazy rescale (the rescale already did `l * alpha`)."""
        return b.fadd(l_i, l_tile)

    def update_l(self, b: Any, l_i: Any, alpha: Any, l_tile: Any) -> Any:
        """`l_i * alpha + l_tile` (in this operand order)."""
        return b.fadd(b.fmul(l_i, alpha), l_tile)

    def rescale(self, b: Any, accs: List[Any], alpha: Any) -> List[Any]:
        """`O *= alpha` on each accumulator vector."""
        scale = Elementwise(lambda b, x, _r: b.fmul(x, alpha))
        return [scale.apply(b, a, self.acc.regs) for a in accs]

    def rescale_lazy(
        self, b: Any, accs: List[Any], l_i: Any, alpha: Any, skip: Any, tag: str
    ) -> Tuple[List[Any], Any]:
        """`(O * alpha, l * alpha)` inside a 0/1-trip loop that runs when `skip` is false. `tag` makes
        the loop names unique in the kernel."""
        trips = b.select(skip, b.const_i32(0), b.const_i32(1))
        args = [(f"ro{i}_{tag}", a) for i, a in enumerate(accs)]
        args.append((f"rl_{tag}", l_i))
        loop = b.scf_for_iter(
            b.const_i32(0), trips, b.const_i32(1), args, iv_name=f"rs{tag}"
        )
        n = len(accs)
        with loop as (_iv, carry):
            scaled = self.rescale(b, list(carry[:n]), alpha)
            b.scf_yield(*scaled, b.fmul(carry[n], alpha))
        return list(loop.results[:n]), loop.results[n]

    # -- after the loop ---------------------------------------------------------------------------
    def finish(self, b: Any, l_i: Any, safe: bool = False) -> Any:
        """`1 / l`. `safe` uses 1 for `l <= 0` (a row with no key)."""
        if safe:
            positive = b.fcmp("ogt", l_i, b.const_f32(0.0))
            return b.rcp(b.select(positive, l_i, b.const_f32(1.0)))
        return b.rcp(l_i)

    def _scale(self, scale: Any) -> Any:
        if scale is None:
            raise ValueError("scale_at='max' needs the scale value")
        return scale
