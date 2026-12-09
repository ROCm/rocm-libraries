# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Epilogue movers (A3 R2G movers, the tail of the pipeline) and the cast atom (AICK-3607, WP6).

The accumulators of a wave are `m_sub x n_sub` matrix atoms of 16 x 16. In the kernel convention
of the tiling GEMMs (A and B swapped, C stored with M contiguous), lane `l` of atom `(mi, nj)` holds
4 consecutive M values: M `mi * 16 + 4 * (l // 16) .. + 3` at N `nj * 16 + l % 16`. `AccLayout`
states this layout once; the movers read it.

| Mover            | Atoms                         | Store width | Use                                     |
|------------------|-------------------------------|-------------|-----------------------------------------|
| `DirectStore`    | `cast` + `R2G(8)`             | 8 bytes     | no LDS needed                           |
| `LdsStagedStore` | `cast` + `R2L(8)`, `L2R(16)`, `R2G(16)` | 16 bytes | full 16-byte rows of C; gfx942 K64 |
| `PermlaneWideStore` | `cast` + `LaneSwap` + `R2G(16)` | 16 bytes | gfx950, whole tiles |
| `FragmentStore`  | the tiling verb `store_fragment` | per layout | any atom layout, clips ragged edges |

`select_c_store` picks `PermlaneWideStore` or `FragmentStore` from the target and the problem.

Both clip rows and columns past `M` and `N` when the grid is ragged. `LdsStagedStore` cuts the tile
into passes of N columns when the LDS buffer is smaller than the padded tile.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

from .sync import barrier

__all__ = ["cast", "AccLayout", "DirectStore", "LdsStagedStore"]


@functools.lru_cache(maxsize=None)
def _permlane_ok(gfx: str) -> bool:
    from ..core.arch import domain

    for flavor in domain.committed_flavors():
        column = domain.load(flavor)
        cell = column.lookup("amdgcn.permlane32.swap", gfx) if column else None
        if cell is not None and cell.status == "ok":
            return True
    return False


def cast(b: Any, value: Any, dtype: Any) -> Any:
    """Elementwise cast of an f32 fragment to `dtype` (f16 or bf16)."""
    return b.vec_cast_f32_to(value, dtype)


@dataclass(frozen=True)
class AccLayout:
    """The accumulators of one wave: `m_sub x n_sub` atoms of `atom x atom`, `per_lane` M values per lane.

    **encoding** is the C layout of one atom (a `WarpDistributionEncoding`). `for_atom` sets it from
    an `MmaAtom`. With it, `coords` and `coords_int` give `(row, col)` of each accumulator register in
    the atom for any atom shape (for example the 32 x 32 attention scores). The GEMM kernels build
    `AccLayout(m_sub, n_sub)` without it (16 x 16, `lane_coords`).
    """

    m_sub: int
    n_sub: int
    atom: int = 16
    per_lane: int = 4
    encoding: Any = None

    @classmethod
    def for_atom(cls, mma: Any, m_sub: int = 1, n_sub: int = 1) -> "AccLayout":
        """The layout of `m_sub x n_sub` atoms of the `MmaAtom` `mma`. The encoding is the C layout
        of one atom of `mma` (`TileMma.c_layout`)."""
        from .mma_atom import MmaAtom

        m, n, _k = mma.shape
        if m != n:
            raise ValueError(f"AccLayout needs a square atom, got {m} x {n}")
        one = mma
        if tuple(mma.warp) != (m, n):
            one = MmaAtom(mma.target, mma.a, mma.b, mma.c, mma.shape, (m, n))
        enc = one.tile_mma.c_layout
        per_lane = enc.bucket_length(*_last_register_bucket(enc))
        return cls(m_sub, n_sub, atom=m, per_lane=per_lane, encoding=enc)

    def _enc(self):
        if self.encoding is None:
            raise ValueError(
                "this AccLayout has no encoding: build it with AccLayout.for_atom"
            )
        return self.encoding

    @property
    def regs(self) -> int:
        """Accumulator registers per lane for one atom (16 for 32 x 32, 4 for 16 x 16)."""
        return self.atom * self.atom // 64

    @property
    def groups(self) -> int:
        """Groups of `per_lane` consecutive rows per lane in one atom (4 for 32 x 32)."""
        return self.regs // self.per_lane

    @property
    def group_stride(self) -> int:
        """Row distance between two groups of one lane (8 for 32 x 32, 0 with one group)."""
        if self.groups == 1:
            return 0
        return self.coords_int(0, self.per_lane)[0] - self.coords_int(0, 0)[0]

    def coords_int(self, lane: int, reg: int) -> tuple:
        """Host form of `coords`: `(row, col)` in the atom of register `reg` of lane `lane`."""
        from .register_mapper import RegisterMapper

        r, c = RegisterMapper(self._enc()).matrix_coordinates(lane, reg)[:2]
        return int(r), int(c)

    def lane_parts(self, b: Any, lane: Any) -> dict:
        """The lane terms of the coordinates (`lane % 32` and `lane // 32` for 32 x 32). Emit them
        once and pass them to `coords`: then each register adds only constants."""
        from .emit import emit_lane_contributors

        return emit_lane_contributors(b, self._enc(), lane)

    def coords(self, b: Any, parts: dict, reg: int) -> tuple:
        """`(row, col)` in the atom of register `reg`, as IR values. `parts` comes from `lane_parts`."""
        from .emit import emit_coordinates_for_register

        return emit_coordinates_for_register(b, self._enc(), parts, reg)

    def col_token(self, b: Any, parts: dict, origin: Any) -> Any:
        """`origin + column` of the lane in the atom (the query token of the lane for the transposed
        scores). `parts` comes from `lane_parts`."""
        return b.add(origin, self.coords(b, parts, 0)[1])

    def lane_coords(self, b: Any, lane: Any):
        """`(n in atom, M group)` of lane `lane`: `lane % atom` and `lane // atom`. The first M of the
        lane is `per_lane` times the M group; the movers do that multiplication."""
        c = b.const_i32
        return b.mod(lane, c(self.atom)), b.div(lane, c(self.atom))

    def index(self, mi: int, nj: int) -> int:
        return mi * self.n_sub + nj

    def check_problem(self, M: int, N: int) -> None:
        """The clipping is per atom: M and N must be whole atoms, or a lane writes past a row of C."""
        if M % self.atom or N % self.atom:
            raise ValueError(
                f"the epilogue clips whole {self.atom} x {self.atom} atoms: M and N must be "
                f"multiples of {self.atom}, got M={M}, N={N}"
            )


def _last_register_bucket(enc: Any) -> tuple:
    """The innermost register bucket: consecutive registers walk it first."""
    return enc.register_to_rh_major[-1], enc.register_to_rh_minor[-1]


def _guarded(b: Any, conds: Sequence[Any], body: Callable[[], None]) -> None:
    """Run `body` inside one `scf_if` per condition. A callable condition is emitted inside the
    `scf_if` of the condition before it (the hand-written kernels nest the compares that way).
    """
    if not conds:
        body()
        return
    cond = conds[0]() if callable(conds[0]) else conds[0]
    with b.scf_if(cond):
        _guarded(b, conds[1:], body)


@dataclass(frozen=True)
class _Wave:
    """Where one wave's accumulators sit: wave index, wave tile, lane coordinates."""

    wm: Any
    wn: Any
    warp_m: int
    warp_n: int
    r16: Any  # N within the atom
    g: Any  # M group within the atom


@dataclass(frozen=True)
class DirectStore:
    """Store each lane's 4 M values straight to C (`(N, M)` row-major, M contiguous)."""

    acc: AccLayout
    M: int
    N: int
    dtype: Any
    ragged: bool

    def __post_init__(self) -> None:
        self.acc.check_problem(self.M, self.N)

    def emit(
        self, b: Any, c_ptr: Any, res: List[Any], m_macro: Any, n_macro: Any, w: _Wave
    ) -> None:
        c = b.const_i32
        a = self.acc
        m_lane = b.add(
            b.add(m_macro, b.mul(w.wm, c(w.warp_m))), b.mul(w.g, c(a.per_lane))
        )
        n_lane = b.add(b.add(n_macro, b.mul(w.wn, c(w.warp_n))), w.r16)
        base = b.add(b.mul(n_lane, c(self.M)), m_lane)
        for mi in range(a.m_sub):
            for nj in range(a.n_sub):

                def store(mi=mi, nj=nj):
                    v = cast(b, res[a.index(mi, nj)], self.dtype)
                    b.global_store_vN(
                        c_ptr,
                        b.add(base, c(nj * a.atom * self.M + mi * a.atom)),
                        v,
                        a.per_lane,
                        align=8,
                    )

                if not self.ragged:
                    store()
                    continue
                m0 = b.add(b.add(m_macro, b.mul(w.wm, c(w.warp_m))), c(mi * a.atom))
                n0 = b.add(b.add(n_macro, b.mul(w.wn, c(w.warp_n))), c(nj * a.atom))
                _guarded(
                    b,
                    [
                        lambda m0=m0: b.cmp_lt(m0, c(self.M)),
                        lambda n0=n0: b.cmp_lt(n0, c(self.N)),
                    ],
                    store,
                )


@dataclass(frozen=True)
class LdsStagedStore:
    """Transpose the tile through LDS, then store full 16-byte rows of C.

    **tile_m**, **tile_n** are the workgroup tile. **lds_elems** is the LDS buffer size in elements
    (the mover reuses the mainloop buffer). **pad** elements per LDS row avoid bank conflicts.
    **threads** is the workgroup size.
    """

    acc: AccLayout
    M: int
    N: int
    dtype: Any
    ragged: bool
    tile_m: int
    tile_n: int
    lds_elems: int
    threads: int
    pad: int = 8

    def __post_init__(self) -> None:
        self.acc.check_problem(self.M, self.N)

    @property
    def pitch(self) -> int:
        return self.tile_m + self.pad

    @property
    def columns_per_pass(self) -> int:
        pn = min(self.tile_n, (self.lds_elems // self.pitch) // 16 * 16)
        if pn < 16:
            raise ValueError("LdsStagedStore: LDS too small for one 16-column pass")
        return pn

    @property
    def passes(self) -> int:
        return -(-self.tile_n // self.columns_per_pass)

    def emit(
        self,
        b: Any,
        c_ptr: Any,
        lds: Any,
        res: List[Any],
        m_macro: Any,
        n_macro: Any,
        tid: Any,
        w: _Wave,
    ) -> None:
        c = b.const_i32
        a = self.acc
        pitch, chunks = self.pitch, self.tile_m // 8
        pn, n_pass = self.columns_per_pass, self.passes
        for ps in range(n_pass):
            p0 = ps * pn
            rows_p = min(pn, self.tile_n - p0)
            barrier(b)  # the previous reads of LDS are done
            for mi in range(a.m_sub):
                for nj in range(a.n_sub):

                    def write(mi=mi, nj=nj):
                        row = b.add(
                            b.add(b.mul(w.wn, c(w.warp_n)), c(nj * a.atom - p0)), w.r16
                        )
                        col = b.add(
                            b.add(b.mul(w.wm, c(w.warp_m)), b.mul(w.g, c(a.per_lane))),
                            c(mi * a.atom),
                        )
                        v = cast(b, res[a.index(mi, nj)], self.dtype)
                        b.smem_store_vN(
                            lds, [b.add(b.mul(row, c(pitch)), col)], v, a.per_lane
                        )

                    if n_pass == 1:
                        write()
                        continue
                    base_n = b.add(b.mul(w.wn, c(w.warp_n)), c(nj * a.atom))
                    _guarded(
                        b,
                        [b.cmp_ge(base_n, c(p0)), b.cmp_lt(base_n, c(p0 + rows_p))],
                        write,
                    )
            barrier(b)
            total = rows_p * chunks  # 16-byte pieces in this pass
            for it in range(-(-total // self.threads)):
                flat = b.add(tid, c(it * self.threads))
                row = b.div(flat, c(chunks))
                cchunk = b.mod(flat, c(chunks))
                n_g = b.add(b.add(n_macro, c(p0)), row)
                m_g = b.add(m_macro, b.mul(cchunk, c(8)))

                def read_store(row=row, cchunk=cchunk, n_g=n_g, m_g=m_g):
                    v = b.smem_load_vN(
                        lds,
                        b.add(b.mul(row, c(pitch)), b.mul(cchunk, c(8))),
                        dtype=self.dtype,
                        n=8,
                    )
                    idx = b.add(b.mul(n_g, c(self.M)), m_g)
                    b.global_store_vN(c_ptr, idx, v, 8, align=16)

                conds = []
                if (it + 1) * self.threads > total:
                    conds.append(b.cmp_lt(flat, c(total)))
                if self.ragged:
                    conds += [b.cmp_lt(n_g, c(self.N)), b.cmp_lt(m_g, c(self.M))]
                _guarded(b, conds, read_store)


Wave = _Wave
__all__.append("Wave")


@dataclass(frozen=True)
class PermlaneWideStore:
    """Store the accumulators as 16-byte rows of C without LDS (gfx950: `v_permlane32_swap`).

    A lane holds 4 M values of one atom. Two atoms `2p` and `2p + 1` give 8 values per lane after one
    `permlane32_swap` of each dword pair, if the A rows of each 16-row atom were read in the order of
    `row_permutation` (bits 2 and 3 of the row swapped). Then lane `l` holds M
    `32p + 8 * (l // 16) .. + 7` of column `l % 16`: one 16-byte store.

    The mover needs `LaneSwap` (`permlane32_swap`) on the target, an even `m_sub`, and a grid of
    whole tiles (it does not clip). **streaming** sets the non-temporal store hint.
    """

    acc: AccLayout
    M: int
    dtype: Any
    streaming: bool = False

    def __post_init__(self) -> None:
        if self.acc.m_sub % 2:
            raise ValueError(
                f"PermlaneWideStore pairs atoms along M: m_sub {self.acc.m_sub} is odd"
            )

    @staticmethod
    def supported(target: Any) -> bool:
        """Whether `llvm.amdgcn.permlane32.swap` compiles for `target`: the arch-domain table
        (`core.arch.domain`) says `ok` for it in at least one committed LLVM flavor."""
        gfx = target if isinstance(target, str) else target.gfx
        return _permlane_ok(
            gfx.split(":")[0]
        )  # drop target features such as ":sramecc+"

    @staticmethod
    def row_permutation(b: Any, r16: Any) -> Any:
        """The A-row order the mover needs: swap bits 2 and 3 of the row inside the 16-row atom."""
        c = b.const_i32
        return b.add(
            b.add(b.mod(r16, c(4)), b.mul(b.div(r16, c(8)), c(4))),
            b.mul(b.mod(b.div(r16, c(4)), c(2)), c(8)),
        )

    def emit(
        self, b: Any, c_ptr: Any, res: List[Any], m0: Any, n0: Any, lane: Any
    ) -> None:
        """`m0`, `n0`: the first M and N of the wave's accumulator tile (IR values)."""
        from ..core.ir import I32, TemporalHint, VectorType

        c = b.const_i32
        a = self.acc
        hint = TemporalHint.STREAMING if self.streaming else TemporalHint.DEFAULT
        m_lane = b.add(m0, b.mul(b.div(lane, c(16)), c(8)))
        n_lane = b.add(n0, b.mod(lane, c(16)))
        base = b.add(b.mul(n_lane, c(self.M)), m_lane)

        def dwords(acc):
            packed = b.vec_bitcast(cast(b, acc, self.dtype), VectorType(I32, 2))
            return b.vec_extract(packed, 0), b.vec_extract(packed, 1)

        for p in range(a.m_sub // 2):
            for nj in range(a.n_sub):
                x0, x1 = dwords(res[a.index(2 * p, nj)])
                y0, y1 = dwords(res[a.index(2 * p + 1, nj)])
                x0, y0 = b.permlane32_swap(x0, y0)
                x1, y1 = b.permlane32_swap(x1, y1)
                value = b.vec_bitcast(
                    b.vec_pack([x0, x1, y0, y1], I32), VectorType(self.dtype, 8)
                )
                index = b.add(base, c(nj * a.atom * self.M + 2 * a.atom * p))
                b.global_store_vN(c_ptr, index, value, 8, align=16, temporal_hint=hint)


__all__.append("PermlaneWideStore")


def _concat_all(b: Any, pieces: Sequence[Any]) -> Any:
    """Balanced `vec_concat` of a list of vectors."""
    pieces = list(pieces)
    while len(pieces) > 1:
        pieces = [
            b.vec_concat(pieces[i], pieces[i + 1]) if i + 1 < len(pieces) else pieces[i]
            for i in range(0, len(pieces), 2)
        ]
    return pieces[0]


@dataclass(frozen=True)
class FragmentStore:
    """Store the accumulators with the tiling verb `store_fragment`: C is `(N, M)` row-major (M
    contiguous). The verb follows the MMA's C layout `c_desc` and clips rows and columns past `M`
    and `N`. **acc_dtype** is the accumulator element type."""

    c_desc: Any
    M: int
    N: int
    dtype: Any
    acc_dtype: Any

    def emit(
        self, b: Any, c_ptr: Any, res: List[Any], m0: Any, n0: Any, tid: Any
    ) -> None:
        """`m0`, `n0`: the first M and N of the wave's accumulator tile (IR values)."""
        from .descriptors import make_tensor_desc, make_window
        from .emit import store_fragment
        from .fragments import make_fragment

        c_td = make_tensor_desc((self.N, self.M), (self.M, 1), self.dtype).permute(
            [1, 0]
        )
        frag = make_fragment(self.c_desc, self.acc_dtype, _concat_all(b, res))
        store_fragment(b, c_ptr, make_window(c_td, (m0, n0)), frag, tid)


def select_c_store(
    kind: str, target: Any, M: int, N: int, tile_m: int, tile_n: int, acc: AccLayout
) -> str:
    """Name the C mover for `kind` (`"wide"`, `"wide_nt"`, or another kind) on `target`:
    `"permlane_wide"` when the target has `LaneSwap`, the grid holds whole tiles, and `m_sub` is even;
    else `"fragment"`. The kernel holds no target test."""
    if (
        kind in ("wide", "wide_nt")
        and M % tile_m == 0
        and N % tile_n == 0
        and acc.m_sub % 2 == 0
        and PermlaneWideStore.supported(target)
    ):
        return "permlane_wide"
    return "fragment"


__all__ += ["FragmentStore", "select_c_store"]


# -- elementwise epilogue (AICK-3607 WP8) ---------------------------------------------------------
_GELU_C = 0.7978845608028654  # sqrt(2 / pi)


@dataclass(frozen=True)
class BiasActivation:
    """`act(acc + bias[m])` on the f32 accumulators, before a C mover (A4 `Elementwise`).

    The bias runs along the kernel M axis (the contiguous axis of C, the output feature of a linear
    layer), so a lane's 4 accumulator values of one atom take 4 consecutive bias values: one 8-byte
    `G2R` per atom row block, out-of-bounds lanes read zeros. **act** is `"none"`, `"relu"` or
    `"gelu"` (the tanh form, as hipBLASLt `GELU`). **row_perm** is the A-row permutation of the
    operand reader (it must keep the two low bits of the row). **bias** `False`: activation only.
    """

    acc: AccLayout
    M: int
    dtype: Any
    act: str = "none"
    bias: bool = True
    row_perm: Optional[Callable[[Any, Any], Any]] = None

    ACTS = ("none", "relu", "gelu")

    def __post_init__(self) -> None:
        if self.act not in self.ACTS:
            raise ValueError(f"act must be one of {self.ACTS}, got {self.act!r}")

    def _activate(self, b: Any, x: Any) -> Any:
        if self.act == "relu":
            return b.fmax(x, b.const_f32(0.0))
        if self.act == "gelu":
            x3 = b.fmul(b.fmul(x, x), x)
            inner = b.fmul(b.const_f32(_GELU_C), b.fma(b.const_f32(0.044715), x3, x))
            half_x = b.fmul(b.const_f32(0.5), x)
            return b.fma(half_x, b.tanh(inner), half_x)
        return x

    def apply(
        self, b: Any, res: List[Any], bias_ptr: Any, m0: Any, lane: Any
    ) -> List[Any]:
        """New accumulators. `m0`: the first kernel-M row of the wave's tile (IR value)."""
        from .copy import G2R, GlobalMatrix

        if self.act == "none" and not self.bias:
            return list(res)
        c = b.const_i32
        a = self.acc
        rows = None
        if self.bias:
            g4 = b.mul(b.div(lane, c(a.atom)), c(a.per_lane))
            if self.row_perm is not None:
                g4 = self.row_perm(b, g4)
            rsrc = GlobalMatrix(1, self.M, self.dtype).resource(b, bias_ptr)
            load = G2R(a.per_lane * 2)
            eb = 2
            first = b.mul(b.add(m0, g4), c(eb))
            rows = [
                load.emit(b, rsrc, first, c(mi * a.atom * eb), self.dtype)
                for mi in range(a.m_sub)
            ]
        out = list(res)
        for mi in range(a.m_sub):
            row = rows[mi] if rows is not None else None

            def fn(b: Any, x: Any, v: int, row: Any = row) -> Any:
                if row is not None:
                    x = b.fadd(x, b.cast_to_f32(b.vec_extract(row, v)))
                return self._activate(b, x)

            for nj in range(a.n_sub):
                i = a.index(mi, nj)
                out[i] = Elementwise(fn).apply(b, res[i], a.per_lane)
        return out


@dataclass(frozen=True)
class Elementwise:
    """`fn(b, x, reg)` on each register of an f32 accumulator vector (A4 `Elementwise`).

    **fn** is a build-time callable. It gets the builder, the f32 value of register `reg`, and `reg`.
    `values` returns the new scalars; `apply` packs them back into an f32 vector. The emitted form is
    `vec_extract`, `fn`, then one `vec_pack`: the form of the hand-written kernels.
    """

    fn: Callable[[Any, Any, int], Any]

    def values(self, b: Any, vec: Any, n: int) -> List[Any]:
        return [self.fn(b, b.vec_extract(vec, r), r) for r in range(n)]

    def apply(self, b: Any, vec: Any, n: int) -> Any:
        from ..core.ir import F32

        return b.vec_pack(self.values(b, vec, n), F32)


@dataclass(frozen=True)
class GroupStore:
    """Store scaled accumulators as `per_lane` consecutive rows per global store (AICK-3607, F8).

    The accumulator layout `acc` has `groups` groups of `per_lane` consecutive rows per lane (4 groups
    of 4 at row stride 8 in the 32 x 32 atom). For each accumulator `i` (an `atom` rows block),
    each group, and each chunk of `width` rows, the atom emits `fmul(acc, scale)`, `cast_f32_to`, one
    `vec_pack`, and one `global_store_vN(width)` at element index `base + row`. The attention
    kernels store `O^T` this way: row = head dim, so `width` dims are contiguous in memory.

    **width** divides `per_lane` (4: one 8-byte store of f16). **base** is the element index of the
    lane's query row (IR value). `parts` is `acc.lane_parts(b, lane)`.
    """

    acc: AccLayout
    dtype: Any
    width: int = 4

    def __post_init__(self) -> None:
        if self.acc.per_lane % self.width:
            raise ValueError(
                f"width {self.width} does not divide {self.acc.per_lane} rows"
            )

    def emit(
        self, b: Any, ptr: Any, base: Any, parts: dict, accs: Sequence[Any], scale: Any
    ) -> None:
        from ..core.ir import type_bytes

        a, c = self.acc, b.const_i32
        row0 = a.coords(b, parts, 0)[0]  # the lane's first row in the atom
        for i, vec in enumerate(accs):
            for g in range(a.groups):
                for k in range(0, a.per_lane, self.width):
                    off = c(i * a.atom + g * a.group_stride + k)
                    addr = b.add(base, b.add(off, row0))
                    vals = [
                        b.cast_f32_to(
                            b.fmul(b.vec_extract(vec, g * a.per_lane + j), scale),
                            self.dtype,
                        )
                        for j in range(k, k + self.width)
                    ]
                    b.global_store_vN(
                        ptr,
                        addr,
                        b.vec_pack(vals, self.dtype),
                        self.width,
                        align=type_bytes(self.dtype) * self.width,
                    )


__all__ += ["BiasActivation", "Elementwise", "GroupStore"]
