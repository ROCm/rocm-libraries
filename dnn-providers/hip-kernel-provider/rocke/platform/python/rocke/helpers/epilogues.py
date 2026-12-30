# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Epilogue helpers: accumulators -> global memory.

Two epilogues are exposed:

* `DirectEpilogue` — per-lane stores from the MFMA's accumulator at the
  position the atom dictates. Best when:
    - the atom's per-lane output layout already matches the global
      store layout (CK Tile's "no shuffle needed" case);
    - the per-lane output width matches a natural store vector
      (vec-1, vec-2, vec-4, vec-8 halves) and the in-lane elements
      are contiguous in the output;
    - the LDS bandwidth is the bottleneck and the cshuffle staging
      pass would add a barrier without much coalescing win.

* `CShuffleEpilogue` — the LDS-stage shuffle. Per the runbook §9.3:
    1. Each warp converts its `<c_per_lane x f32>` accumulator vector
       to `<c_per_lane x f16>` and writes the halves into a per-block
       LDS region at the *MFMA output layout* (consecutive lanes hold
       consecutive N-direction elements).
    2. `block_sync_lds` (s_barrier).
    3. A flat distribution of `STORE_VECS = (tile_m * tile_n) /
       store_vec` threads reads `<store_vec x f16>` from LDS in
       row-major order and issues one wide global store per thread.
  Best when:
    - the atom's per-lane output layout is *not* contiguous in N (the
      common case for 16x16 atoms; lane 0 holds N=0 but lane 1 holds
      N=1 which is 2 bytes away — fine — but lane 16 holds N=0 again,
      which is a different M row and *not* contiguous);
    - direct vector stores would issue `c_per_lane` scalar
      `buffer_store_short`s per atom, none of which coalesce.

Both helpers take three pieces of authoring input:

  - `atom`        : `MfmaAtom`, supplies the lane->output mapping
  - `grid`        : a *bound* `WarpGrid` for the per-warp offsets
  - `addr_fn`     : `(b, m_global, n_global) -> (off_elements, valid)`
                    callback the kernel provides to map (M, N) into
                    the output's linear offset. For plain GEMM this is
                    just `row * N + col`; for NHWK conv this is the
                    D descriptor's `offset(m, k_out)`.

`bounds` is the (M, N) tuple of i32 SSA values used to OOB-mask the
per-element validity. For tiles that always divide M and N evenly,
pass `None` to skip the mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple, Union

from ..core.ir import BF16, F16, F32, IRBuilder, Value
from .atoms import MfmaAtom

if TYPE_CHECKING:
    from ..core.arch.target import MmaOp
from .distribution import (
    LoadStoreTraits,
    TileDistribution,
    TileDistributionEncoding,
    make_static_distributed_tensor,
    make_static_tile_distribution,
    store_tile_cshuffle,
)
from .geometry import WarpGrid
from .layouts import LdsLayout
from .tensor_view import make_lds_view


AddrFn = Callable[[IRBuilder, Value, Value], Tuple[Value, Optional[Value]]]


@dataclass(frozen=True)
class DirectEpilogue:
    """Per-lane direct global store using the atom's `lane_to_output` map.

    Authoring usage:

        epi = DirectEpilogue(atom=atom, grid=grid)
        epi.store(b, accs=accs, addr_fn=d_off,
                  d_rsrc=d_rsrc, bounds=(M, N))

    The store issues, per (mi, ni) MFMA-tile and per lane, one packed
    `<c_per_lane x half>` value. When the atom's `lane_to_output` puts
    those `c_per_lane` elements at consecutive positions along the *N*
    axis, we issue a single `buffer_store_vN_f16` per lane (the
    runbook §6.2 lever — `~95 -> ~213 TFLOPS` on the 16c direct conv).
    When they are not consecutive (16x16 / 32x32 atoms) we fall back to
    `c_per_lane` scalar `buffer_store_short`s; for that case use
    `CShuffleEpilogue` instead.
    """

    atom: MfmaAtom
    grid: WarpGrid
    out_dtype: str = "f16"

    @property
    def _row_stride_per_slot(self) -> int:
        """How many output ROWS the per-lane accumulator vector spans.

        - 16x16: `c_per_lane = 4` and `acc[i]` lives at `row = m_blk*4 + i`,
          so 4 distinct rows per lane (consecutive rows).
        - 32x32: 16 elements per lane spread over 8 distinct rows
          (rb=0..3 * 8 + ri=0..3 + m_blk*4); not row-contiguous.
        - 4x4:   `c_per_lane = 4` and `acc[i]` lives at `row = i`,
          col fixed; 4 distinct rows per lane.

        For 4x4 the 4 elements ARE contiguous in N (col = lane_in_batch
        is constant across i); for 16x16 the 4 elements are contiguous
        in *M* (rows i = 0..3 at fixed N); for 32x32 they are
        scattered.
        """
        if (self.atom.m, self.atom.n) == (16, 16):
            return 4  # 4 consecutive M rows per lane
        if (self.atom.m, self.atom.n) == (4, 4):
            return 4  # 4 consecutive M rows per lane
        return 0  # 32x32: scattered

    @property
    def _is_col_contiguous(self) -> bool:
        """True when acc[0..c_per_lane-1] are contiguous in *columns*.

        For 4x4 atom: lane has 4 elements at (row=i, col=lane_in_batch).
        Each lane's 4 elements are at the *same col*, different rows.
        Hmm — that's not col-contiguous. Let me re-read the
        `lane_to_output` mapping in `atoms.py`:
            4x4: row = i, col = lane_in_batch
        So the 4 elements per lane are at (0,c), (1,c), (2,c), (3,c)
        — same col c, different rows i. Not col-contiguous.

        For direct conv 4c, the *output* layout is NHWK with k_out
        sweeping fastest, so the consumer kernel maps these 4 acc
        elements to `D[n, h, w, g*kpg + i]` — *i* sweeps the fastest
        output index. So in the *consumer*'s addressing the 4 acc
        elements ARE consecutive in the fastest output dim — but
        that's a consumer-side property, not an atom-side property.

        For now we keep the helper simple: only emit a wide vec store
        when the user explicitly opts in by setting `vec_in_acc=True`
        (the 4c direct conv case).
        """
        return False

    def store(
        self,
        b: IRBuilder,
        *,
        accs: Sequence[Value],
        addr_fn: AddrFn,
        d_rsrc: Value,
        bounds: Optional[Tuple[Value, Value]] = None,
        vec_in_acc: bool = False,
    ) -> None:
        """Issue all per-(mi, ni)-tile stores.

        `accs` is the flat list of accumulator SSA values, in row-major
        order over (mi, ni). Length must equal
        `mfmas_per_warp_m * mfmas_per_warp_n`.

        `vec_in_acc=True`: the caller asserts that the
        `c_per_lane` accumulator elements are contiguous in the global
        output's fastest dim (true for the direct conv 4c case where
        `i` -> `k_out`). When true, we emit one `buffer_store_vN_f16`
        per atom-tile per lane instead of `c_per_lane` scalar stores.

        `bounds`: `(M, N)` i32 SSA values; if provided, per-element
        stores are guarded by `m < M && n < N`. Pass `None` for
        always-in-bounds tiles.
        """
        atom = self.atom
        grid = self.grid
        if not grid.is_bound:
            raise RuntimeError("DirectEpilogue: grid must be bound first")

        mfmas_m = grid.mfmas_per_warp_m
        mfmas_n = grid.mfmas_per_warp_n
        if len(accs) != mfmas_m * mfmas_n:
            raise ValueError(
                f"DirectEpilogue: expected {mfmas_m * mfmas_n} accs, got {len(accs)}"
            )

        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        _fp32_out = self.out_dtype == "fp32"
        _bf16_out = self.out_dtype == "bf16"
        c_elem_bytes = b.const_i32(4 if _fp32_out else 2)
        oob_sentinel = b.const_i32((1 << 31) - 1)

        for mi in range(mfmas_m):
            for ni in range(mfmas_n):
                acc = accs[mi * mfmas_n + ni]
                atom_m_off = b.add(
                    b.add(grid.block_m_off, warp_m_off),
                    b.const_i32(mi * atom.m),
                )
                atom_n_off = b.add(
                    b.add(grid.block_n_off, warp_n_off),
                    b.const_i32(ni * atom.n),
                )

                if vec_in_acc:
                    # Emit one wide vec store per lane (4 elements per
                    # 4x4 atom). The `addr_fn` is called at the
                    # *first* output element (i=0); the contiguous
                    # `c_per_lane - 1` more elements come from the
                    # accumulator's vector layout.
                    row_off, col_off = atom.lane_to_output(b, grid.lane, 0)
                    m_val = b.add(atom_m_off, row_off)
                    n_val = b.add(atom_n_off, col_off)
                    ok = self._bounds_check(
                        b, m_val, n_val, bounds, vec_n=atom.c_per_lane
                    )
                    off_elems, valid = addr_fn(b, m_val, n_val)
                    if ok is not None:
                        ok = b.land(ok, valid) if valid is not None else ok
                    else:
                        ok = valid
                    off_bytes = b.mul(off_elems, c_elem_bytes)
                    safe = (
                        b.select(ok, off_bytes, oob_sentinel)
                        if ok is not None
                        else off_bytes
                    )
                    if _fp32_out:
                        # fp32 output: store accumulator elements directly as f32.
                        # c_per_lane elements = c_per_lane dwords.
                        n_elems = atom.c_per_lane
                        if n_elems not in (1, 2, 4):
                            raise ValueError(
                                f"vec_in_acc=True fp32 with c_per_lane={n_elems} unsupported"
                            )
                        b.buffer_store_vN_f32(
                            d_rsrc, safe, b.const_i32(0), acc, n_elems
                        )
                    elif _bf16_out:
                        acc_bf = b.vec_trunc_f32_to_bf16(acc)
                        # 4 bfloats -> 2 dwords; 8 -> 4.
                        if atom.c_per_lane == 4:
                            b.buffer_store_vN_bf16(
                                d_rsrc, safe, b.const_i32(0), acc_bf, 2
                            )
                        elif atom.c_per_lane == 8:
                            b.buffer_store_vN_bf16(
                                d_rsrc, safe, b.const_i32(0), acc_bf, 4
                            )
                        else:
                            raise ValueError(
                                f"vec_in_acc=True bf16 with c_per_lane={atom.c_per_lane} unsupported"
                            )
                    else:
                        acc_h = b.vec_trunc_f32_to_f16(acc)
                        # Choose dword width based on c_per_lane.
                        # 4 halves -> 2 dwords; 8 -> 4; 16 -> not supported
                        # as a single store (the 32x32 atom is unreachable here).
                        if atom.c_per_lane == 4:
                            b.buffer_store_vN_f16(
                                d_rsrc, safe, b.const_i32(0), acc_h, 2
                            )
                        elif atom.c_per_lane == 8:
                            b.buffer_store_vN_f16(
                                d_rsrc, safe, b.const_i32(0), acc_h, 4
                            )
                        else:
                            raise ValueError(
                                f"vec_in_acc=True with c_per_lane={atom.c_per_lane} unsupported"
                            )
                else:
                    for i in range(atom.c_per_lane):
                        row_off, col_off = atom.lane_to_output(b, grid.lane, i)
                        m_val = b.add(atom_m_off, row_off)
                        n_val = b.add(atom_n_off, col_off)
                        ok = self._bounds_check(b, m_val, n_val, bounds, vec_n=1)
                        off_elems, valid = addr_fn(b, m_val, n_val)
                        if ok is not None:
                            ok = b.land(ok, valid) if valid is not None else ok
                        else:
                            ok = valid
                        v_f32 = b.vec_extract(acc, i)
                        off_bytes = b.mul(off_elems, c_elem_bytes)
                        safe = (
                            b.select(ok, off_bytes, oob_sentinel)
                            if ok is not None
                            else off_bytes
                        )
                        if _fp32_out:
                            b.buffer_store_f32(d_rsrc, safe, b.const_i32(0), v_f32)
                        elif _bf16_out:
                            v_bf16 = b.trunc_f32_to_bf16(v_f32)
                            b.buffer_store_bf16(d_rsrc, safe, b.const_i32(0), v_bf16)
                        else:
                            v_f16 = b.trunc_f32_to_f16(v_f32)
                            b.buffer_store_f16(d_rsrc, safe, b.const_i32(0), v_f16)

    @staticmethod
    def _bounds_check(
        b: IRBuilder,
        m: Value,
        n: Value,
        bounds: Optional[Tuple[Value, Value]],
        *,
        vec_n: int = 1,
    ) -> Optional[Value]:
        """Compute `m < M && (n + vec_n - 1) < N` (or None)."""
        if bounds is None:
            return None
        M, N = bounds
        m_ok = b.cmp_lt(m, M)
        if vec_n > 1:
            n_end = b.add(n, b.const_i32(vec_n))
            n_ok = b.cmp_le(n_end, N)
        else:
            n_ok = b.cmp_lt(n, N)
        return b.land(m_ok, n_ok)


def _cshuffle_acc_distribution(c_per_lane: int) -> TileDistribution:
    """Register-container distribution for one warp tile's accumulator.

    A single X dim is decomposed as ``(c_per_lane, 1)`` with one Y per
    level: the outer Y (length ``c_per_lane``) enumerates the per-lane
    accumulator register slots, and the inner Y (length 1) is the scalar
    publish unit. ``y_to_linear((i, 0)) == i`` so slot ``i`` maps to
    accumulator element ``i``. The distribution is used only as the
    :class:`StaticDistributedTensor` shape / iteration order; the actual
    LDS coordinate is supplied by the epilogue's ``coord_fn`` (the MFMA
    output layout is not a clean ``unmerge`` of the lane id).
    """
    enc = TileDistributionEncoding(
        Hs=((int(c_per_lane), 1),),
        Ys2RHs_major=(1, 1),
        Ys2RHs_minor=(0, 1),
    )
    return make_static_tile_distribution(enc)


@dataclass(frozen=True)
class CShuffleEpilogue:
    """LDS-staged C-shuffle epilogue (runbook §9.3).

    Three-stage pattern:
      1. Each lane converts its `<c_per_lane x f32>` accumulator to
         `<c_per_lane x f16>` and writes the halves into LDS at the
         *MFMA output layout* positions:
           - 16x16: `LDS[m_blk*4 + i + warp_m_off + mi*16, n_in_atom + warp_n_off + ni*16]`
           - 32x32: `LDS[(i//4)*8 + m_blk*4 + (i%4) + warp_m_off + mi*32, n_in_atom + warp_n_off + ni*32]`
         All threads write c_per_lane halves with one `ds_write_b16`
         per slot.
      2. `block_sync_lds` (`s_barrier`).
      3. A flat distribution of `block_size` threads reads
         `<store_vec x f16>` from LDS at consecutive row-major
         positions and issues one wide `buffer_store_vN_f16` per
         thread. Each thread handles
         `vecs_per_thread = tile_m * tile_n / store_vec / block_size`
         output rows.
    """

    grid: WarpGrid
    store_vec: int = 8  # halves per wide store
    smem_name_hint: str = "C_smem"
    # P41: output dtype the per-thread wide store produces. ``"f16"`` is
    # the default and uses the f16 ``buffer_store_vN_f16`` intrinsic;
    # ``"bf16"`` swaps the LDS staging element type to bf16 and
    # uses the matching store; ``"fp8e4m3"`` / ``"bf8e5m2"`` emit
    # 1-byte stores via ``global_store_vN`` (no buffer-store fp8
    # intrinsic exists today on the AMDGPU LLVM target).
    out_dtype: str = "f16"
    # cshuffle "no-alias" mode: when True the C staging tile gets its own
    # exclusive LDS bytes (not aliased onto the A/B pool) and the step-0 reuse
    # barrier is elided -> lower small-tile latency, more LDS. Default False
    # keeps the aliased/low-LDS behavior (byte-identical).
    no_alias: bool = False
    # Number of step-0 WAR barriers to emit when no_alias=False.
    # Single-role pipelines (all waves are math waves): 1.
    # Wavelet pipeline (split load/math waves): 2 —
    #   barrier 0: MFMAs done; load waves may exit.
    #   barrier 1: load waves exited; safe to overwrite A/B LDS with C writes.
    war_barriers: int = 1
    # PROTOTYPE: stage the C tile through LDS in ``m_chunks``
    # row slabs (each warp's mfmas_m split into m_chunks groups) so the
    # staging buffer is tile_m/m_chunks rows -> less LDS, more occupancy.
    m_chunks: int = 1
    # atomic_store's packed 16-bit atomics: LLVM sync scope (None = system,
    # the default; "agent" = device scope, performed in the L2 on gfx94x).
    atomic_syncscope: Optional[str] = None
    # atomic_store (bf16, unchunked): one packed pair per lane per atomic,
    # consecutive lanes on consecutive pairs of a row, so one atomic
    # instruction covers 64 x 4 contiguous bytes (2 cache lines) instead of
    # 64 pairs at a store_vec stride (store_vec/2 times the lines touched).
    atomic_pair_lanes: bool = False
    # Every barrier of the epilogue LDS-only (``lgkmcnt(0)`` + ``s_barrier``)
    # instead of draining the vector memory counter too: the C staging
    # buffer is ordered by LDS ops alone, and a full drain makes each m-chunk
    # (and the step after the K loop) wait for the previous chunk's global
    # stores / atomics and the loop's last prefetch.
    lds_barriers: bool = False
    # atomic_pair_lanes: a workgroup whose tile is wholly in bounds (one
    # uniform branch) skips the per-pair bounds checks and walks its pairs at
    # a constant row step (one add per atomic instead of the row/column
    # decode and a branch per pair).
    atomic_fast_full: bool = False
    # atomic_pair_lanes with a row_map and wave-uniform rows (tile_n / 2 a
    # multiple of the wave, at most one atomic iteration per lane): map all
    # iterations' rows at once (lane e = iteration e) and v_readlane each,
    # instead of a scalar map (and its wait) per atomic.
    atomic_row_batch: bool = False
    # store(): when ``fast_ok`` (an i1 the caller computes: tile in bounds and
    # D rows ``fast_row_pitch`` elements apart, offset = m * pitch + n +
    # ``fast_col_base``) holds, the bf16 wide stores walk the tile at a
    # constant row step instead of decoding every vector's address.
    fast_ok: Optional[Value] = None
    fast_row_pitch: Optional[Value] = None
    fast_col_base: Optional[Value] = None
    # MFMA path: set by from_grid(); drives lane_to_output in store().
    atom: Optional[MfmaAtom] = None
    # WMMA path: set by from_grid_op(); uses dst.frag_len / dst_layout().coord().
    mma_op: Optional["MmaOp"] = None
    # M-major store (0 = off, the default N-major store above): the C tile is
    # staged transposed (``[tile_n, tile_m + pad]``) and each thread stores
    # ``m_major_vec`` consecutive GEMM-M elements of one GEMM-N column, for an
    # output whose M axis is the contiguous one (an NCHW Y / dX: M = (n, h, w),
    # N = channel). ``addr_fn`` returns the first element's offset; the caller
    # guarantees the ``m_major_vec`` elements are contiguous (the spatial
    # extent of one image is a multiple of it). MFMA only.
    m_major_vec: int = 0
    # M-major store with an interleave (0 = off): the staged tile's GEMM-N rows
    # come in runs of ``m_major_x`` adjacent rows that are one output row's
    # ``m_major_x`` interleaved columns (patch dgrad: a filter row's taps), and
    # each thread stores ``m_major_vec`` elements made of ``m_major_vec //
    # m_major_x`` consecutive GEMM-M positions times those columns, position
    # major (element ``i * m_major_x + x`` = position ``i``, column ``x``).
    # ``addr_fn`` gets the first position and the first row of the run. MFMA
    # only, needs ``m_major_vec``.
    m_major_x: int = 0

    @property
    def barrier_count(self) -> int:
        """Total number of ``s_barrier`` ops emitted by :meth:`store`.

        Equals ``war_barriers`` (step-0 WAR reuse barriers, elided when
        ``no_alias=True``) plus 1 (step-2 RAW barrier — always emitted).
        Use this in place of hand-maintained constants when the load branch
        of a split-role pipeline must mirror the epilogue barrier count exactly.
        """
        return CShuffleEpilogue.compute_barrier_count(self.no_alias, self.war_barriers)

    def _sync(self, b) -> None:
        if self.lds_barriers:
            b.sync_lds_only()
        else:
            b.sync()

    @staticmethod
    def compute_barrier_count(no_alias: bool, war_barriers: int) -> int:
        """Return the number of barriers :meth:`store` will emit.

        This is the canonical formula — call it from K-loop setup code that needs
        to know the count *before* building the epilogue IR, so both the math
        branch and the load branch in a split-role pipeline use the same number.
        """
        return (0 if no_alias else war_barriers) + 1

    @staticmethod
    def pick_store_vec(
        *,
        tile_m: int,
        tile_n: int,
        block_size: int,
        max_store_vec: int = 8,
        out_dtype: str = "f16",
    ) -> int:
        """Widest `store_vec` (<= 8, or <= 4 for fp32 output) that spreads the
        ``tile_m x tile_n`` tile evenly over ``block_size`` threads.

        The single store-width rule: :meth:`from_grid`, :meth:`from_grid_op`
        and callers that must know the width before building the epilogue
        (e.g. split-K validators) all use it.
        """
        v = min(max_store_vec, 4) if out_dtype == "fp32" else min(max_store_vec, 8)
        while v > 1:
            elems = tile_m * tile_n
            if (
                tile_n % v == 0
                and elems // v >= block_size
                and (elems // v) % block_size == 0
            ):
                break
            v //= 2
        return v

    @classmethod
    def from_grid_op(
        cls,
        *,
        op: "MmaOp",
        grid: WarpGrid,
        max_store_vec: int = 8,
        out_dtype: str = "f16",
        no_alias: bool = False,
    ) -> "CShuffleEpilogue":
        """Construct for a WMMA (``MmaOp``) result layout.

        Uses ``op.dst.frag_len`` / ``op.dst_layout()`` for the LDS scatter in
        place of the MFMA-specific ``atom.lane_to_output``.
        """
        v = cls.pick_store_vec(
            tile_m=grid.tile_m,
            tile_n=grid.tile_n,
            block_size=grid.block_size,
            max_store_vec=max_store_vec,
            out_dtype=out_dtype,
        )
        return cls(
            grid=grid, store_vec=v, out_dtype=out_dtype, mma_op=op, no_alias=no_alias
        )

    @classmethod
    def from_grid(
        cls,
        *,
        atom: MfmaAtom,
        grid: WarpGrid,
        max_store_vec: int = 8,
        out_dtype: str = "f16",
        no_alias: bool = False,
    ) -> "CShuffleEpilogue":
        """Pick the widest `store_vec` that distributes the tile evenly.

        For fp32 output the LDS tile is stored in f32 elements (4 bytes
        each), so `store_vec` counts f32 elements and is capped at 4
        (= 16 bytes, the hardware buffer_store limit).
        """
        v = cls.pick_store_vec(
            tile_m=grid.tile_m,
            tile_n=grid.tile_n,
            block_size=grid.block_size,
            max_store_vec=max_store_vec,
            out_dtype=out_dtype,
        )
        return cls(
            atom=atom, grid=grid, store_vec=v, out_dtype=out_dtype, no_alias=no_alias
        )

    def store(
        self,
        b: IRBuilder,
        *,
        accs: Sequence[Value],
        addr_fn: AddrFn,
        d_rsrc: Value,
        bounds: Optional[Tuple[Value, Value]] = None,
    ) -> None:
        atom = self.atom
        op = self.mma_op
        grid = self.grid
        if not grid.is_bound:
            raise RuntimeError("CShuffleEpilogue: grid must be bound first")
        if atom is None and op is None:
            raise RuntimeError(
                "CShuffleEpilogue: must set either atom (MFMA) or mma_op (WMMA)"
            )
        if self.m_major_vec:
            self._store_m_major(
                b, accs=accs, addr_fn=addr_fn, d_rsrc=d_rsrc, bounds=bounds
            )
            return

        # Resolve per-lane count and atom tile size from whichever ISA is active.
        if op is not None:
            _c_per_lane = op.dst.frag_len
            _atom_m = op.m
            _atom_n = op.n
            _c_layout = op.dst_layout()
        else:
            _c_per_lane = atom.c_per_lane
            _atom_m = atom.m
            _atom_n = atom.n
            _c_layout = None

        mfmas_m = grid.mfmas_per_warp_m
        mfmas_n = grid.mfmas_per_warp_n
        if len(accs) != mfmas_m * mfmas_n:
            raise ValueError(
                f"CShuffleEpilogue: expected {mfmas_m * mfmas_n} accs, got {len(accs)}"
            )

        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        _fp32_out = self.out_dtype == "fp32"
        _bf16_out = self.out_dtype == "bf16"
        _lds_dtype = F32 if _fp32_out else (BF16 if _bf16_out else F16)
        if self.m_chunks > 1:
            return self._store_m_chunked(
                b,
                accs=accs,
                addr_fn=addr_fn,
                d_rsrc=d_rsrc,
                bounds=bounds,
                lds_dtype=_lds_dtype,
                bf16_out=_bf16_out,
                fp32_out=_fp32_out,
                warp_n_off=warp_n_off,
            )

        # ---- step 1: publish accs to LDS at the MMA output layout. ----
        #
        # The LDS staging region is a plain ``[tile_m, tile_n]`` row-major
        # buffer (``LdsLayout.cshuffle``); each lane writes its
        # ``c_per_lane`` accumulator elements at the exact MMA *output*
        # coordinate the atom/op dictates, so the subsequent row-major
        # stage-3 read reconstructs the global tile. The per-warp-tile
        # accumulator is carried in a :class:`StaticDistributedTensor`
        # and published through :func:`store_tile_cshuffle`.
        #
        # The MMA output layout (``atom.lane_to_output`` / ``op.dst_layout().coord()``)
        # is not a clean ``unmerge`` of the lane id, so the LDS coordinate is
        # supplied via an explicit ``coord_fn`` rather than ``calculate_x``.
        lds_layout = LdsLayout.cshuffle(tile_m=grid.tile_m, tile_n=grid.tile_n)
        lds_layout.validate()
        c_view = make_lds_view(
            b,
            dtype=_lds_dtype,
            shape=lds_layout.storage_shape(grid.tile_m),
            name_hint=self.smem_name_hint,
            exclusive=self.no_alias,
        )
        c_smem = c_view.base
        # A full-extent LDS window; per-(mi, ni) origins move within it.
        c_window = c_view.tile(
            list(lds_layout.storage_shape(grid.tile_m)),
            [b.const_i32(0), b.const_i32(0)],
        )

        # One distributed-tensor container per warp tile: a single X dim
        # decomposed as ``(c_per_lane, 1)`` with one Y per level, so the
        # outer Y enumerates the ``c_per_lane`` register slots and the
        # inner (vector) Y is the scalar publish unit. ``y_to_linear`` of
        # ``(i, 0)`` is exactly the accumulator index ``i``.
        dist = _cshuffle_acc_distribution(_c_per_lane)
        traits = LoadStoreTraits(distribution=dist, vector_dim_y=1, scalar_per_vector=1)

        # ---- step 0: reuse barrier(s). ----
        # The common-LDS packer aliases this C staging tile onto the A/B
        # staging bytes (non-interfering in program order).
        # war_barriers controls how many are emitted:
        #   1 (default) — single-role pipelines: one barrier drains last LDS
        #                 reads before C scatter writes begin.
        #   2 (wavelet) — split load/math waves need two:
        #                 barrier 0: MFMAs done; load waves may exit.
        #                 barrier 1: load waves exited; A/B LDS safe to overwrite.
        # With ``no_alias`` the C tile never overlaps A/B so all are elided.
        # The step-2 C-write->C-read barrier is a genuine RAW and always stays.
        if not self.no_alias:
            for _ in range(self.war_barriers):
                self._sync(b)

        for mi in range(mfmas_m):
            for ni in range(mfmas_n):
                acc = accs[mi * mfmas_n + ni]
                if _fp32_out:
                    # For fp32 output keep accumulator as f32 in LDS.
                    acc_staged = acc
                    dt = make_static_distributed_tensor(dist, dtype=F32)
                elif _bf16_out:
                    acc_staged = b.vec_trunc_f32_to_bf16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=BF16)
                else:
                    acc_staged = b.vec_trunc_f32_to_f16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=F16)
                for i in range(_c_per_lane):
                    dt.set([i, 0], b.vec_extract(acc_staged, i))

                tile_m_base = b.add(warp_m_off, b.const_i32(mi * _atom_m))
                tile_n_base = b.add(warp_n_off, b.const_i32(ni * _atom_n))

                if _c_layout is not None:
                    # WMMA path: use op.dst_layout().coord() for the LDS scatter.
                    def coord_fn(
                        b_,
                        y_base,
                        k,
                        *,
                        _mb=tile_m_base,
                        _nb=tile_n_base,
                        _layout=_c_layout,
                        _lane=grid.lane,
                    ):
                        i = int(y_base[0])
                        row_in_atom, col_in_atom = _layout.coord(b_, _lane, i)
                        return [b_.add(_mb, row_in_atom), b_.add(_nb, col_in_atom)]

                else:
                    # MFMA path: use atom.lane_to_output().
                    def coord_fn(
                        b_,
                        y_base,
                        k,
                        *,
                        _mb=tile_m_base,
                        _nb=tile_n_base,
                        _atom=atom,
                        _lane=grid.lane,
                    ):
                        i = int(y_base[0])
                        row_in_atom, col_in_atom = _atom.lane_to_output(b_, _lane, i)
                        return [b_.add(_mb, row_in_atom), b_.add(_nb, col_in_atom)]

                store_tile_cshuffle(b, c_window, dt, traits=traits, coord_fn=coord_fn)

        # ---- step 2: barrier. ----
        self._sync(b)

        # ---- step 3: wide global stores from LDS. ----
        threads = grid.block_size
        sv = self.store_vec
        if (
            grid.tile_n % sv
            or (grid.tile_m * grid.tile_n) // sv < threads
            or ((grid.tile_m * grid.tile_n) // sv) % threads
        ):
            raise ValueError(
                f"store_vec {sv} does not distribute over tile "
                f"{grid.tile_m}x{grid.tile_n} and block_size {threads}"
            )
        vecs_per_thread = (grid.tile_m * grid.tile_n // sv) // threads
        vpr = grid.tile_n // sv
        if self.fast_ok is not None and _bf16_out and sv > 1 and threads % vpr == 0:
            c_tile_n_div_vec = b.const_i32(vpr)
            c_elem_bytes = b.const_i32(2)
            with b.scf_if_else(self.fast_ok) as (fast_ctx, slow_ctx):
                with fast_ctx:
                    rpe = threads // vpr
                    r0 = b.div(grid.tid, c_tile_n_div_vec)
                    col0 = b.mul(b.mod(grid.tid, c_tile_n_div_vec), b.const_i32(sv))
                    base = b.add(
                        b.mul(b.add(grid.block_m_off, r0), self.fast_row_pitch),
                        b.add(grid.block_n_off, col0),
                    )
                    if self.fast_col_base is not None:
                        base = b.add(base, self.fast_col_base)
                    base_b = b.mul(base, c_elem_bytes)
                    step_b = b.mul(self.fast_row_pitch, b.const_i32(2 * rpe))
                    for e in range(vecs_per_thread):
                        row = b.add(r0, b.const_i32(e * rpe)) if e else r0
                        off_b = (
                            b.add(base_b, b.mul(step_b, b.const_i32(e)))
                            if e
                            else base_b
                        )
                        vbf = b.smem_load_vN(c_smem, row, col0, dtype=BF16, n=sv)
                        b.buffer_store_vN_bf16(
                            d_rsrc, off_b, b.const_i32(0), vbf, sv // 2
                        )
                with slow_ctx:
                    self._store_vectors(
                        b,
                        c_smem=c_smem,
                        addr_fn=addr_fn,
                        d_rsrc=d_rsrc,
                        bounds=bounds,
                        fp32_out=_fp32_out,
                        bf16_out=_bf16_out,
                    )
            return
        self._store_vectors(
            b,
            c_smem=c_smem,
            addr_fn=addr_fn,
            d_rsrc=d_rsrc,
            bounds=bounds,
            fp32_out=_fp32_out,
            bf16_out=_bf16_out,
        )

    def _store_vectors(self, b, *, c_smem, addr_fn, d_rsrc, bounds, fp32_out, bf16_out):
        """store() step 3: the per-vector decoded, bounds-checked stores."""
        _fp32_out, _bf16_out = fp32_out, bf16_out
        grid = self.grid
        threads = grid.block_size
        sv = self.store_vec
        vecs_per_thread = (grid.tile_m * grid.tile_n // sv) // threads
        c_threads = b.const_i32(threads)
        c_tile_n_div_vec = b.const_i32(grid.tile_n // sv)
        c_elem_bytes = b.const_i32(4 if _fp32_out else 2)
        oob_sentinel = b.const_i32((1 << 31) - 1)

        for e in range(vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
            row = b.div(vec_idx, c_tile_n_div_vec)
            col_v = b.mod(vec_idx, c_tile_n_div_vec)
            col = b.mul(col_v, b.const_i32(sv)) if sv > 1 else col_v

            m_val = b.add(grid.block_m_off, row)
            n_val = b.add(grid.block_n_off, col)
            ok = DirectEpilogue._bounds_check(b, m_val, n_val, bounds, vec_n=sv)
            off_elems, valid = addr_fn(b, m_val, n_val)
            ok = (
                b.land(ok, valid)
                if (ok is not None and valid is not None)
                else (ok if ok is not None else valid)
            )

            off_bytes = b.mul(off_elems, c_elem_bytes)
            safe = (
                b.select(ok, off_bytes, oob_sentinel) if ok is not None else off_bytes
            )

            if _fp32_out:
                # fp32 output: load sv f32 elements from LDS, store as f32.
                if sv == 1:
                    vf32 = b.smem_load_vN(c_smem, row, col, dtype=F32, n=1)
                    b.buffer_store_f32(
                        d_rsrc, safe, b.const_i32(0), b.vec_extract(vf32, 0)
                    )
                else:
                    vf32 = b.smem_load_vN(c_smem, row, col, dtype=F32, n=sv)
                    b.buffer_store_vN_f32(d_rsrc, safe, b.const_i32(0), vf32, sv)
            elif _bf16_out:
                # bf16 output: load sv bf16 elements from LDS, store as bf16.
                if sv == 1:
                    vbf = b.smem_load_vN(c_smem, row, col, dtype=BF16, n=1)
                    b.buffer_store_bf16(
                        d_rsrc, safe, b.const_i32(0), b.vec_extract(vbf, 0)
                    )
                else:
                    vbf = b.smem_load_vN(c_smem, row, col, dtype=BF16, n=sv)
                    dwords = sv // 2
                    b.buffer_store_vN_bf16(d_rsrc, safe, b.const_i32(0), vbf, dwords)
            else:
                if sv == 1:
                    v = b.smem_load_vN_f16(c_smem, row, col, n=1)
                    h = b.vec_extract(v, 0)
                    b.buffer_store_f16(d_rsrc, safe, b.const_i32(0), h)
                else:
                    if sv == 4:
                        v = b.smem_load_v4_f16(c_smem, row, col)
                    else:
                        v = b.smem_load_vN_f16(c_smem, row, col, n=sv)
                    dwords = sv // 2
                    b.buffer_store_vN_f16(d_rsrc, safe, b.const_i32(0), v, dwords)

    # Row pad (elements) of the transposed M-major staging tile: 16 bytes keeps
    # every row start 16-byte aligned for the wide reads and shifts each row by
    # 4 banks (tile_m % 32 == 0), so the 16 column-writers of a 16x16 MFMA atom
    # land on distinct banks of gfx950's 64. A 32x32 atom has 32 writers and
    # the 4-bank shift gives only 16 distinct banks: lanes l and l + 16 share
    # one (a two-way conflict on the staging writes).
    M_MAJOR_LDS_PAD = 8

    def _store_m_major(
        self,
        b: IRBuilder,
        *,
        accs: Sequence[Value],
        addr_fn: AddrFn,
        d_rsrc: Value,
        bounds: Optional[Tuple[Value, Value]] = None,
    ) -> None:
        """:meth:`store` with the tile staged ``[N][M]`` and M-contiguous stores."""
        atom = self.atom
        grid = self.grid
        if atom is None or self.mma_op is not None:
            raise ValueError("CShuffleEpilogue: m_major_vec is MFMA-only")
        if self.out_dtype not in ("f16", "fp16", "bf16"):
            raise ValueError("CShuffleEpilogue: m_major_vec needs a 16-bit output")
        sv = int(self.m_major_vec)
        if sv not in (1, 2, 4, 8) or grid.tile_m % sv:
            raise ValueError(f"m_major_vec {sv} does not divide tile_m {grid.tile_m}")
        mfmas_m = grid.mfmas_per_warp_m
        mfmas_n = grid.mfmas_per_warp_n
        if len(accs) != mfmas_m * mfmas_n:
            raise ValueError(
                f"CShuffleEpilogue: expected {mfmas_m * mfmas_n} accs, got {len(accs)}"
            )
        _bf16_out = self.out_dtype == "bf16"
        _lds_dtype = BF16 if _bf16_out else F16
        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        row_stride = grid.tile_m + self.M_MAJOR_LDS_PAD
        c_view = make_lds_view(
            b,
            dtype=_lds_dtype,
            shape=(grid.tile_n, row_stride),
            name_hint=self.smem_name_hint,
            exclusive=self.no_alias,
        )
        c_smem = c_view.base
        c_window = c_view.tile(
            [grid.tile_n, row_stride], [b.const_i32(0), b.const_i32(0)]
        )
        dist = _cshuffle_acc_distribution(atom.c_per_lane)
        traits = LoadStoreTraits(distribution=dist, vector_dim_y=1, scalar_per_vector=1)
        if not self.no_alias:
            for _ in range(self.war_barriers):
                b.sync()
        for mi in range(mfmas_m):
            for ni in range(mfmas_n):
                acc = accs[mi * mfmas_n + ni]
                if _bf16_out:
                    acc_staged = b.vec_trunc_f32_to_bf16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=BF16)
                else:
                    acc_staged = b.vec_trunc_f32_to_f16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=F16)
                for i in range(atom.c_per_lane):
                    dt.set([i, 0], b.vec_extract(acc_staged, i))
                tile_m_base = b.add(warp_m_off, b.const_i32(mi * atom.m))
                tile_n_base = b.add(warp_n_off, b.const_i32(ni * atom.n))

                def coord_fn(
                    b_,
                    y_base,
                    k,
                    *,
                    _mb=tile_m_base,
                    _nb=tile_n_base,
                    _atom=atom,
                    _lane=grid.lane,
                ):
                    i = int(y_base[0])
                    row_in_atom, col_in_atom = _atom.lane_to_output(b_, _lane, i)
                    # Transposed: LDS row = GEMM-N, column = GEMM-M.
                    return [b_.add(_nb, col_in_atom), b_.add(_mb, row_in_atom)]

                store_tile_cshuffle(b, c_window, dt, traits=traits, coord_fn=coord_fn)
        b.sync()

        threads = grid.block_size
        sx = int(self.m_major_x) or 1
        if sx > 1 and (sv % sx or grid.tile_n % sx):
            raise ValueError(
                f"m_major_x {sx} must divide m_major_vec {sv} and tile_n {grid.tile_n}"
            )
        q = sv // sx  # GEMM-M positions per stored vector
        if grid.tile_m % q:
            raise ValueError(
                f"{q} positions per vector do not divide tile_m {grid.tile_m}"
            )
        m_vecs = grid.tile_m // q
        total = (grid.tile_n // sx) * m_vecs
        vecs_per_thread = -(-total // threads)
        c_threads = b.const_i32(threads)
        c_m_vecs = b.const_i32(m_vecs)
        c_total = b.const_i32(total)
        c_elem_bytes = b.const_i32(2)
        oob_sentinel = b.const_i32((1 << 31) - 1)
        for e in range(vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
            # Clamp the LDS index of a thread past the tile's last vector (its
            # store is masked below) so its read stays inside the tile.
            in_tile = None
            if total % threads:
                in_tile = b.cmp_lt(vec_idx, c_total)
                vec_idx = b.select(in_tile, vec_idx, b.const_i32(0))
            row = b.div(vec_idx, c_m_vecs)  # run of GEMM-N rows within the tile
            if sx > 1:
                row = b.mul(row, b.const_i32(sx))
            col_v = b.mod(vec_idx, c_m_vecs)
            col = b.mul(col_v, b.const_i32(q)) if q > 1 else col_v  # GEMM-M
            m_val = b.add(grid.block_m_off, col)
            n_val = b.add(grid.block_n_off, row)
            ok = DirectEpilogue._bounds_check(b, m_val, n_val, bounds, vec_n=1)
            if in_tile is not None:
                ok = b.land(ok, in_tile) if ok is not None else in_tile
            off_elems, valid = addr_fn(b, m_val, n_val)
            ok = (
                b.land(ok, valid)
                if (ok is not None and valid is not None)
                else (ok if ok is not None else valid)
            )
            off_bytes = b.mul(off_elems, c_elem_bytes)
            safe = (
                b.select(ok, off_bytes, oob_sentinel) if ok is not None else off_bytes
            )
            if sx > 1:
                runs = [
                    b.smem_load_vN(
                        c_smem, b.add(row, b.const_i32(x)), col, dtype=_lds_dtype, n=q
                    )
                    for x in range(sx)
                ]
                comps = [b.vec_extract(runs[x], i) for i in range(q) for x in range(sx)]
                v = b.vec_pack(comps, _lds_dtype)
            else:
                v = b.smem_load_vN(c_smem, row, col, dtype=_lds_dtype, n=sv)
            if sv == 1:
                h = b.vec_extract(v, 0)
                if _bf16_out:
                    b.buffer_store_bf16(d_rsrc, safe, b.const_i32(0), h)
                else:
                    b.buffer_store_f16(d_rsrc, safe, b.const_i32(0), h)
            elif _bf16_out:
                b.buffer_store_vN_bf16(d_rsrc, safe, b.const_i32(0), v, sv // 2)
            else:
                b.buffer_store_vN_f16(d_rsrc, safe, b.const_i32(0), v, sv // 2)

    def _store_m_chunked(
        self,
        b,
        *,
        accs,
        addr_fn,
        d_rsrc,
        bounds,
        lds_dtype,
        bf16_out,
        fp32_out,
        warp_n_off,
        atomic=None,
    ) -> None:
        """PROTOTYPE: :meth:`store` through a tile_m/m_chunks-row LDS slab.

        ``atomic=(dw_ptr, wg_N, col_offset)``: :meth:`atomic_store`'s packed
        bf16 atomic-adds in place of the buffer stores."""
        atom = self.atom
        grid = self.grid
        if (
            atom is None
            or (fp32_out and atomic is not None)
            or not (bf16_out or fp32_out)
        ):
            raise ValueError(
                "m_chunks > 1: MFMA bf16 (or fp32 buffer-store) output only (prototype)"
            )
        # fp32 output (the f32 partial slabs of a deterministic split-K):
        # the slab is staged in f32 and stored with 16-byte f32 stores.
        _st_dt = F32 if fp32_out else BF16
        mc = self.m_chunks
        mfmas_m = grid.mfmas_per_warp_m
        mfmas_n = grid.mfmas_per_warp_n
        if mfmas_m % mc:
            raise ValueError(
                f"m_chunks {mc} does not divide mfmas_per_warp_m {mfmas_m}"
            )
        cm = mfmas_m // mc
        am = atom.m
        rows_c = grid.tile_m // mc
        threads = grid.block_size
        sv = self.store_vec
        if (
            rows_c * grid.tile_n // sv
        ) % threads or rows_c * grid.tile_n // sv < threads:
            raise ValueError("m_chunks: slab does not distribute over the block")
        lds_layout = LdsLayout.cshuffle(tile_m=rows_c, tile_n=grid.tile_n)
        c_view = make_lds_view(
            b,
            dtype=lds_dtype,
            shape=lds_layout.storage_shape(rows_c),
            name_hint=self.smem_name_hint,
            exclusive=self.no_alias,
        )
        c_smem = c_view.base
        c_window = c_view.tile(
            list(lds_layout.storage_shape(rows_c)), [b.const_i32(0), b.const_i32(0)]
        )
        dist = _cshuffle_acc_distribution(atom.c_per_lane)
        traits = LoadStoreTraits(distribution=dist, vector_dim_y=1, scalar_per_vector=1)
        warp_m_off_c = b.mul(grid.warp_m_idx, b.const_i32(cm * am))
        c_threads = b.const_i32(threads)
        c_tile_n_div_vec = b.const_i32(grid.tile_n // sv)
        c_elem_bytes = b.const_i32(4 if fp32_out else 2)
        oob_sentinel = b.const_i32((1 << 31) - 1)
        c_slab = b.const_i32(cm * am)
        c_wrows = b.const_i32(mfmas_m * am)
        vecs_per_thread = (rows_c * grid.tile_n // sv) // threads
        for c in range(mc):
            if c > 0 or not self.no_alias:
                for _ in range(self.war_barriers if c == 0 else 1):
                    self._sync(b)
            for mi_l in range(cm):
                mi = c * cm + mi_l
                for ni in range(mfmas_n):
                    acc = accs[mi * mfmas_n + ni]
                    acc_staged = acc if fp32_out else b.vec_trunc_f32_to_bf16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=_st_dt)
                    for i in range(atom.c_per_lane):
                        dt.set([i, 0], b.vec_extract(acc_staged, i))
                    tile_m_base = b.add(warp_m_off_c, b.const_i32(mi_l * am))
                    tile_n_base = b.add(warp_n_off, b.const_i32(ni * atom.n))

                    def coord_fn(
                        b_,
                        y_base,
                        k,
                        *,
                        _mb=tile_m_base,
                        _nb=tile_n_base,
                        _atom=atom,
                        _lane=grid.lane,
                    ):
                        i = int(y_base[0])
                        r, cc = _atom.lane_to_output(b_, _lane, i)
                        return [b_.add(_mb, r), b_.add(_nb, cc)]

                    store_tile_cshuffle(
                        b, c_window, dt, traits=traits, coord_fn=coord_fn
                    )
            self._sync(b)
            if atomic is not None and self.atomic_pair_lanes:
                # One bf16 pair per lane, lanes contiguous along N.
                dw_ptr, wg_N, col_offset = atomic[:3]
                pl_row_map = atomic[3] if len(atomic) > 3 else None
                M_bound, N_bound = bounds if bounds is not None else (None, None)
                c_ppr = b.const_i32(grid.tile_n // 2)
                n_pairs = rows_c * grid.tile_n // 2
                if n_pairs % threads:
                    raise ValueError("m_chunks: pairs do not distribute over the block")
                scope = (
                    {"syncscope": self.atomic_syncscope}
                    if self.atomic_syncscope
                    else {}
                )
                if self.atomic_row_batch:
                    self._atomic_pairs_batched(
                        b,
                        c_smem=c_smem,
                        dw_ptr=dw_ptr,
                        wg_N=wg_N,
                        col_offset=col_offset,
                        row_map=pl_row_map,
                        M_bound=M_bound,
                        N_bound=N_bound,
                        n_iter=n_pairs // threads,
                        scope=scope,
                        g_row_fn=lambda b_, row, _c=c: b_.add(
                            b_.add(
                                b_.mul(b_.div(row, c_slab), c_wrows),
                                b_.const_i32(_c * cm * am),
                            ),
                            b_.sub(row, b_.mul(b_.div(row, c_slab), c_slab)),
                        ),
                    )
                    continue
                for e in range(n_pairs // threads):
                    pidx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
                    row = b.div(pidx, c_ppr)
                    col = b.mul(b.mod(pidx, c_ppr), b.const_i32(2))
                    w = b.div(row, c_slab)
                    r_in = b.sub(row, b.mul(w, c_slab))
                    g_row = b.add(
                        b.add(b.mul(w, c_wrows), b.const_i32(c * cm * am)), r_in
                    )
                    m_val = b.add(grid.block_m_off, g_row)
                    n_even = b.add(grid.block_n_off, col)
                    m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
                    n_ok = (
                        b.cmp_lt(b.add(n_even, b.const_i32(1)), N_bound)
                        if N_bound is not None
                        else None
                    )
                    okp = (
                        b.land(m_ok, n_ok)
                        if (m_ok is not None and n_ok is not None)
                        else (m_ok if m_ok is not None else n_ok)
                    )
                    c_off = b.add(
                        b.mul(
                            (
                                pl_row_map(
                                    b,
                                    (
                                        b.readfirstlane(m_val)
                                        if (grid.tile_n // 2) % grid.wave_size == 0
                                        else m_val
                                    ),
                                )
                                if pl_row_map is not None
                                else m_val
                            ),
                            wg_N,
                        ),
                        n_even,
                    )
                    if col_offset is not None:
                        c_off = b.add(c_off, col_offset)

                    def _emit_pl(_row=row, _col=col, _coff=c_off):
                        vec = b.smem_load_vN(c_smem, _row, _col, dtype=BF16, n=2)
                        b.global_atomic_add_pk_bf16(dw_ptr, _coff, vec, **scope)

                    if okp is not None:
                        with b.scf_if(okp):
                            _emit_pl()
                    else:
                        _emit_pl()
                continue
            for e in range(vecs_per_thread):
                vec_idx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
                row = b.div(vec_idx, c_tile_n_div_vec)
                col_v = b.mod(vec_idx, c_tile_n_div_vec)
                col = b.mul(col_v, b.const_i32(sv)) if sv > 1 else col_v
                w = b.div(row, c_slab)
                r_in = b.sub(row, b.mul(w, c_slab))
                g_row = b.add(b.add(b.mul(w, c_wrows), b.const_i32(c * cm * am)), r_in)
                m_val = b.add(grid.block_m_off, g_row)
                n_val = b.add(grid.block_n_off, col)
                if atomic is not None:
                    dw_ptr, wg_N, col_offset = atomic[:3]
                    row_map = atomic[3] if len(atomic) > 3 else None
                    M_bound, N_bound = bounds if bounds is not None else (None, None)
                    m_row = row_map(b, m_val) if row_map is not None else m_val
                    for pr in range(sv // 2):
                        n_even = b.add(n_val, b.const_i32(2 * pr))
                        m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
                        n_ok = (
                            b.cmp_lt(b.add(n_even, b.const_i32(1)), N_bound)
                            if N_bound is not None
                            else None
                        )
                        okp = (
                            b.land(m_ok, n_ok)
                            if (m_ok is not None and n_ok is not None)
                            else (m_ok if m_ok is not None else n_ok)
                        )
                        c_off = b.add(b.mul(m_row, wg_N), n_even)
                        if col_offset is not None:
                            c_off = b.add(c_off, col_offset)

                        def _emit_pair(
                            _row=row, _c=b.add(col, b.const_i32(2 * pr)), _coff=c_off
                        ):
                            v_e = b.vec_extract(
                                b.smem_load_vN(c_smem, _row, _c, dtype=BF16, n=1), 0
                            )
                            v_o = b.vec_extract(
                                b.smem_load_vN(
                                    c_smem,
                                    _row,
                                    b.add(_c, b.const_i32(1)),
                                    dtype=BF16,
                                    n=1,
                                ),
                                0,
                            )
                            b.global_atomic_add_pk_bf16(
                                dw_ptr,
                                _coff,
                                b.vec_pack([v_e, v_o], v_e.type),
                                **(
                                    {"syncscope": self.atomic_syncscope}
                                    if self.atomic_syncscope
                                    else {}
                                ),
                            )

                        if okp is not None:
                            with b.scf_if(okp):
                                _emit_pair()
                        else:
                            _emit_pair()
                    continue
                ok = DirectEpilogue._bounds_check(b, m_val, n_val, bounds, vec_n=sv)
                off_elems, valid = addr_fn(b, m_val, n_val)
                ok = (
                    b.land(ok, valid)
                    if (ok is not None and valid is not None)
                    else (ok if ok is not None else valid)
                )
                off_bytes = b.mul(off_elems, c_elem_bytes)
                safe = (
                    b.select(ok, off_bytes, oob_sentinel)
                    if ok is not None
                    else off_bytes
                )
                if fp32_out:
                    vf = b.smem_load_vN(c_smem, row, col, dtype=F32, n=sv)
                    b.buffer_store_vN_f32(d_rsrc, safe, b.const_i32(0), vf, sv)
                    continue
                vbf = b.smem_load_vN(c_smem, row, col, dtype=BF16, n=sv)
                b.buffer_store_vN_bf16(d_rsrc, safe, b.const_i32(0), vbf, sv // 2)

    def _atomic_pairs(
        self, b, *, c_smem, dw_ptr, wg_N, bounds, col_offset, row_map=None
    ) -> None:
        """atomic_store step 3 with :attr:`atomic_pair_lanes`: bf16 pairs,
        lane-contiguous along N (one 4-byte LDS read per pair)."""
        grid = self.grid
        threads = grid.block_size
        pairs_per_row = grid.tile_n // 2
        total = grid.tile_m * pairs_per_row
        if grid.tile_n % 2 or total % threads:
            raise ValueError(
                f"atomic_pair_lanes: tile {grid.tile_m}x{grid.tile_n} does not "
                f"distribute over {threads} threads"
            )
        c_threads = b.const_i32(threads)
        c_ppr = b.const_i32(pairs_per_row)
        M_bound, N_bound = bounds if bounds is not None else (None, None)
        scope = {"syncscope": self.atomic_syncscope} if self.atomic_syncscope else {}
        if (
            self.atomic_fast_full
            and threads % pairs_per_row == 0
            and bounds is not None
            and row_map is None
        ):
            full = b.land(
                b.cmp_le(b.add(grid.block_m_off, b.const_i32(grid.tile_m)), M_bound),
                b.cmp_le(b.add(grid.block_n_off, b.const_i32(grid.tile_n)), N_bound),
            )
            with b.scf_if_else(full) as (full_ctx, edge_ctx):
                with full_ctx:
                    rpe = threads // pairs_per_row
                    r0 = b.div(grid.tid, c_ppr)
                    col0 = b.mul(b.mod(grid.tid, c_ppr), b.const_i32(2))
                    base = b.add(
                        b.mul(b.add(grid.block_m_off, r0), wg_N),
                        b.add(grid.block_n_off, col0),
                    )
                    if col_offset is not None:
                        base = b.add(base, col_offset)
                    step = b.mul(wg_N, b.const_i32(rpe))
                    for e in range(total // threads):
                        row = b.add(r0, b.const_i32(e * rpe)) if e else r0
                        off = b.add(base, b.mul(step, b.const_i32(e))) if e else base
                        vec = b.smem_load_vN(c_smem, row, col0, dtype=BF16, n=2)
                        b.global_atomic_add_pk_bf16(dw_ptr, off, vec, **scope)
                with edge_ctx:
                    self._atomic_pairs_checked(
                        b,
                        c_smem=c_smem,
                        dw_ptr=dw_ptr,
                        wg_N=wg_N,
                        bounds=bounds,
                        col_offset=col_offset,
                    )
            return
        self._atomic_pairs_checked(
            b,
            c_smem=c_smem,
            dw_ptr=dw_ptr,
            wg_N=wg_N,
            bounds=bounds,
            col_offset=col_offset,
            row_map=row_map,
        )

    def _atomic_pairs_batched(
        self,
        b,
        *,
        c_smem,
        dw_ptr,
        wg_N,
        col_offset,
        row_map,
        M_bound,
        N_bound,
        n_iter,
        scope,
        g_row_fn,
    ) -> None:
        """atomic_row_batch: the pair atomics with every LDS read issued first
        (one VGPR per pair, so the reads overlap instead of each atomic
        waiting for its own) and, when a row spans whole waves and there is at
        most one iteration per lane, the rows' map done once (lane e =
        iteration e) and read back with v_readlane. ``g_row_fn`` maps the
        staged row to the tile row (m-chunked staging), None = identity."""
        grid = self.grid
        threads = grid.block_size
        pairs_per_row = grid.tile_n // 2
        c_threads = b.const_i32(threads)
        c_ppr = b.const_i32(pairs_per_row)

        def coords(e_val):
            pidx = b.add(b.mul(e_val, c_threads), grid.tid)
            row = b.div(pidx, c_ppr)
            col = b.mul(b.mod(pidx, c_ppr), b.const_i32(2))
            g_row = g_row_fn(b, row) if g_row_fn is not None else row
            return (
                row,
                col,
                b.add(grid.block_m_off, g_row),
                b.add(grid.block_n_off, col),
            )

        uniform = pairs_per_row % grid.wave_size == 0
        pre = None
        if row_map is not None and uniform and n_iter <= grid.wave_size:
            lane_e = b.smin(
                b.mod(grid.tid, b.const_i32(grid.wave_size)), b.const_i32(n_iter - 1)
            )
            pre = row_map(b, coords(lane_e)[2])
        items = []
        for e in range(n_iter):
            row, col, m_val, n_even = coords(b.const_i32(e))
            items.append(
                (
                    row,
                    col,
                    m_val,
                    n_even,
                    b.smem_load_vN(c_smem, row, col, dtype=BF16, n=2),
                )
            )
        for e, (row, col, m_val, n_even, vec) in enumerate(items):
            m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
            n_ok = (
                b.cmp_lt(b.add(n_even, b.const_i32(1)), N_bound)
                if N_bound is not None
                else None
            )
            ok = (
                b.land(m_ok, n_ok)
                if (m_ok is not None and n_ok is not None)
                else (m_ok if m_ok is not None else n_ok)
            )
            if pre is not None:
                mapped = b.readlane(pre, b.const_i32(e))
            elif row_map is not None:
                mapped = row_map(b, b.readfirstlane(m_val) if uniform else m_val)
            else:
                mapped = m_val
            c_off = b.add(b.mul(mapped, wg_N), n_even)
            if col_offset is not None:
                c_off = b.add(c_off, col_offset)
            if ok is not None:
                with b.scf_if(ok):
                    b.global_atomic_add_pk_bf16(dw_ptr, c_off, vec, **scope)
            else:
                b.global_atomic_add_pk_bf16(dw_ptr, c_off, vec, **scope)

    def _atomic_pairs_checked(
        self, b, *, c_smem, dw_ptr, wg_N, bounds, col_offset, row_map=None
    ) -> None:
        """:meth:`_atomic_pairs` with a bounds check per pair."""
        grid = self.grid
        threads = grid.block_size
        pairs_per_row = grid.tile_n // 2
        total = grid.tile_m * pairs_per_row
        c_threads = b.const_i32(threads)
        c_ppr = b.const_i32(pairs_per_row)
        M_bound, N_bound = bounds if bounds is not None else (None, None)
        scope = {"syncscope": self.atomic_syncscope} if self.atomic_syncscope else {}
        if self.atomic_row_batch:
            self._atomic_pairs_batched(
                b,
                c_smem=c_smem,
                dw_ptr=dw_ptr,
                wg_N=wg_N,
                col_offset=col_offset,
                row_map=row_map,
                M_bound=M_bound,
                N_bound=N_bound,
                n_iter=total // threads,
                scope=scope,
                g_row_fn=None,
            )
            return
        for e in range(total // threads):
            pair_idx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
            row = b.div(pair_idx, c_ppr)
            col = b.mul(b.mod(pair_idx, c_ppr), b.const_i32(2))
            m_val = b.add(grid.block_m_off, row)
            n_even = b.add(grid.block_n_off, col)
            m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
            n_ok = (
                b.cmp_lt(b.add(n_even, b.const_i32(1)), N_bound)
                if N_bound is not None
                else None
            )
            ok = (
                b.land(m_ok, n_ok)
                if (m_ok is not None and n_ok is not None)
                else (m_ok if m_ok is not None else n_ok)
            )
            # A row spans whole waves when pairs_per_row is a multiple of the
            # wave: the mapped row is wave-uniform (scalar map / table load).
            c_off = b.add(
                b.mul(
                    (
                        row_map(
                            b,
                            (
                                b.readfirstlane(m_val)
                                if pairs_per_row % grid.wave_size == 0
                                else m_val
                            ),
                        )
                        if row_map is not None
                        else m_val
                    ),
                    wg_N,
                ),
                n_even,
            )
            if col_offset is not None:
                c_off = b.add(c_off, col_offset)

            def _emit(_row=row, _col=col, _coff=c_off):
                vec = b.smem_load_vN(c_smem, _row, _col, dtype=BF16, n=2)
                b.global_atomic_add_pk_bf16(dw_ptr, _coff, vec, **scope)

            if ok is not None:
                with b.scf_if(ok):
                    _emit()
            else:
                _emit()

    def atomic_store(
        self,
        b: IRBuilder,
        *,
        accs: Sequence[Value],
        dw_ptr: Value,
        wg_N: Optional[Value] = None,
        bounds: Optional[Tuple[Value, Value]] = None,
        addr_fn=None,
        col_offset: Optional[Value] = None,
        row_map=None,
    ) -> None:
        """Split-K variant: cshuffle scatter + barrier, then atomic-adds into dW.

        Steps 1 and 2 are identical to :meth:`store` (scatter MFMA accumulators
        to LDS in row-major order, then barrier).  Step 3 replaces the wide
        buffer_store with atomic-adds:

          fp32 — ``global_atomic_add`` (scalar fadd) per element.
          bf16 — ``global_atomic_add_pk_bf16`` (<2 x bfloat>) per pair.
          fp16 — ``global_atomic_add_pk_f16`` (<2 x half>) per pair.

        For bf16/fp16: after the cshuffle, each thread holds ``sv`` consecutive
        N-position elements in one row, so adjacent pairs (col, col+1) are both
        in the same row and adjacent in N — a genuine <2 x dtype> pair without
        zero-fill.  ``sv`` must be even (guaranteed by :meth:`from_grid` for the
        fp16/bf16 path since ``tile_n % sv == 0`` and ``tile_n`` is even from the
        ``cpg % 2 == 0`` constraint).

        ``dw_ptr``  — pointer to the dW global buffer (not a buffer-resource).
        ``wg_N``    — i32 SSA value: wgrad GEMM-N (row stride of dW in elements).
        ``bounds``  — (M, N) i32 pair for OOB guard; same contract as :meth:`store`.
        ``addr_fn`` — optional ``(b, m, n) -> (element_offset, valid)`` for an
        output that is not a flat ``m * wg_N + n`` matrix (dgrad's dX); ``valid``
        (or None) is folded into the guard. A pair's partner is ``offset + 1``,
        so ``n`` must be contiguous in memory over the store vector.
        ``col_offset`` — optional i32 added to every destination offset after
        the bounds check (e.g. a conv group's output-channel slab base when
        ``wg_N`` is the full row stride). ``None`` emits nothing.
        ``row_map`` — optional ``(b, m) -> row``: the destination row of tile
        row ``m`` (rows not contiguous in the output); ``None`` uses ``m``.

        The caller must zero-initialise dW before launch (atomic-adds only,
        no unconditional store).
        """
        atom = self.atom
        op = self.mma_op
        grid = self.grid
        if not grid.is_bound:
            raise RuntimeError("CShuffleEpilogue.atomic_store: grid must be bound")
        if atom is None and op is None:
            raise RuntimeError(
                "CShuffleEpilogue.atomic_store: must set atom (MFMA) or mma_op (WMMA)"
            )

        if op is not None:
            _c_per_lane = op.dst.frag_len
            _atom_m = op.m
            _atom_n = op.n
            _c_layout = op.dst_layout()
        else:
            _c_per_lane = atom.c_per_lane
            _atom_m = atom.m
            _atom_n = atom.n
            _c_layout = None

        mfmas_m = grid.mfmas_per_warp_m
        mfmas_n = grid.mfmas_per_warp_n
        if len(accs) != mfmas_m * mfmas_n:
            raise ValueError(
                f"CShuffleEpilogue.atomic_store: expected {mfmas_m * mfmas_n} accs, "
                f"got {len(accs)}"
            )

        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        _fp32_out = self.out_dtype == "fp32"
        _bf16_out = self.out_dtype == "bf16"
        _lds_dtype = F32 if _fp32_out else (BF16 if _bf16_out else F16)
        if self.m_chunks > 1:
            return self._store_m_chunked(
                b,
                accs=accs,
                addr_fn=None,
                d_rsrc=None,
                bounds=bounds,
                lds_dtype=_lds_dtype,
                bf16_out=_bf16_out,
                fp32_out=_fp32_out,
                warp_n_off=warp_n_off,
                atomic=(dw_ptr, wg_N, col_offset)
                + ((row_map,) if row_map is not None else ()),
            )

        # ---- step 1: scatter accs to LDS (identical to store()). ----
        lds_layout = LdsLayout.cshuffle(tile_m=grid.tile_m, tile_n=grid.tile_n)
        lds_layout.validate()
        c_view = make_lds_view(
            b,
            dtype=_lds_dtype,
            shape=lds_layout.storage_shape(grid.tile_m),
            name_hint=self.smem_name_hint,
            exclusive=self.no_alias,
        )
        c_smem = c_view.base
        c_window = c_view.tile(
            list(lds_layout.storage_shape(grid.tile_m)),
            [b.const_i32(0), b.const_i32(0)],
        )

        dist = _cshuffle_acc_distribution(_c_per_lane)
        traits = LoadStoreTraits(distribution=dist, vector_dim_y=1, scalar_per_vector=1)

        if not self.no_alias:
            for _ in range(self.war_barriers):
                self._sync(b)

        for mi in range(mfmas_m):
            for ni in range(mfmas_n):
                acc = accs[mi * mfmas_n + ni]
                if _fp32_out:
                    acc_staged = acc
                    dt = make_static_distributed_tensor(dist, dtype=F32)
                elif _bf16_out:
                    acc_staged = b.vec_trunc_f32_to_bf16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=BF16)
                else:
                    acc_staged = b.vec_trunc_f32_to_f16(acc)
                    dt = make_static_distributed_tensor(dist, dtype=F16)
                for i in range(_c_per_lane):
                    dt.set([i, 0], b.vec_extract(acc_staged, i))

                tile_m_base = b.add(warp_m_off, b.const_i32(mi * _atom_m))
                tile_n_base = b.add(warp_n_off, b.const_i32(ni * _atom_n))

                if _c_layout is not None:

                    def coord_fn(
                        b_,
                        y_base,
                        k,
                        *,
                        _mb=tile_m_base,
                        _nb=tile_n_base,
                        _layout=_c_layout,
                        _lane=grid.lane,
                    ):
                        i = int(y_base[0])
                        row_in_atom, col_in_atom = _layout.coord(b_, _lane, i)
                        return [b_.add(_mb, row_in_atom), b_.add(_nb, col_in_atom)]

                else:

                    def coord_fn(
                        b_,
                        y_base,
                        k,
                        *,
                        _mb=tile_m_base,
                        _nb=tile_n_base,
                        _atom=atom,
                        _lane=grid.lane,
                    ):
                        i = int(y_base[0])
                        row_in_atom, col_in_atom = _atom.lane_to_output(b_, _lane, i)
                        return [b_.add(_mb, row_in_atom), b_.add(_nb, col_in_atom)]

                store_tile_cshuffle(b, c_window, dt, traits=traits, coord_fn=coord_fn)

        # ---- step 2: barrier. ----
        self._sync(b)

        # ---- step 3: atomic-adds from LDS. ----
        if self.atomic_pair_lanes and _bf16_out:
            self._atomic_pairs(
                b,
                c_smem=c_smem,
                dw_ptr=dw_ptr,
                wg_N=wg_N,
                bounds=bounds,
                col_offset=col_offset,
                row_map=row_map,
            )
            return
        # After the shuffle each thread holds sv consecutive N-position elements
        # in one row.  For bf16/fp16: sv is even (enforced by from_grid / cpg%2==0),
        # so we can pair adjacent elements (col, col+1) into a genuine <2 x dtype>
        # packed atomic — no zero-fill needed.
        threads = grid.block_size
        sv = self.store_vec
        if (
            grid.tile_n % sv
            or (grid.tile_m * grid.tile_n) // sv < threads
            or ((grid.tile_m * grid.tile_n) // sv) % threads
        ):
            raise ValueError(
                f"store_vec {sv} does not distribute over tile "
                f"{grid.tile_m}x{grid.tile_n} and block_size {threads}"
            )
        if not _fp32_out and sv % 2 != 0:
            raise ValueError(
                f"atomic_store with bf16/fp16 requires even store_vec (got {sv})"
            )

        vecs_per_thread = (grid.tile_m * grid.tile_n // sv) // threads
        c_threads = b.const_i32(threads)
        c_tile_n_div_vec = b.const_i32(grid.tile_n // sv)

        M_bound, N_bound = bounds if bounds is not None else (None, None)
        if addr_fn is None and wg_N is None:
            raise ValueError("CShuffleEpilogue.atomic_store: pass wg_N or addr_fn")

        def _addr(m: Value, n: Value) -> Tuple[Value, Optional[Value]]:
            if addr_fn is None:
                return b.add(b.mul(m, wg_N), n), None
            return addr_fn(b, m, n)

        def _and(x: Optional[Value], y: Optional[Value]) -> Optional[Value]:
            if x is None:
                return y
            return x if y is None else b.land(x, y)

        for e in range(vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), grid.tid)
            row = b.div(vec_idx, c_tile_n_div_vec)
            col_v = b.mod(vec_idx, c_tile_n_div_vec)
            col = b.mul(col_v, b.const_i32(sv)) if sv > 1 else col_v

            m_val = b.add(grid.block_m_off, row)

            if _fp32_out:
                # Scalar atomic per element within the sv-wide chunk.
                for s in range(sv):
                    n_val = b.add(b.add(grid.block_n_off, col), b.const_i32(s))
                    m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
                    n_ok = b.cmp_lt(n_val, N_bound) if N_bound is not None else None
                    if addr_fn is not None:
                        c_off, a_ok = _addr(m_val, n_val)
                        m_ok = _and(m_ok, a_ok)
                    if m_ok is not None or n_ok is not None:
                        ok = (
                            b.land(m_ok, n_ok)
                            if (m_ok is not None and n_ok is not None)
                            else (m_ok if m_ok is not None else n_ok)
                        )
                        with b.scf_if(ok):
                            c_smem_col = b.add(col, b.const_i32(s))
                            v_f32 = b.vec_extract(
                                b.smem_load_vN(c_smem, row, c_smem_col, dtype=F32, n=1),
                                0,
                            )
                            if addr_fn is None:
                                c_off = b.add(b.mul(m_val, wg_N), n_val)
                            if col_offset is not None:
                                c_off = b.add(c_off, col_offset)
                            b.global_atomic_add(dw_ptr, c_off, v_f32)
                    else:
                        c_smem_col = b.add(col, b.const_i32(s))
                        v_f32 = b.vec_extract(
                            b.smem_load_vN(c_smem, row, c_smem_col, dtype=F32, n=1),
                            0,
                        )
                        if addr_fn is None:
                            c_off = b.add(b.mul(m_val, wg_N), n_val)
                        if col_offset is not None:
                            c_off = b.add(c_off, col_offset)
                        b.global_atomic_add(dw_ptr, c_off, v_f32)
            else:
                # Paired pk_atomic for bf16/fp16: sv/2 pairs per thread.
                # Each pair (col+2p, col+2p+1) is in the same row and adjacent in N.
                for p in range(sv // 2):
                    n_even = b.add(b.add(grid.block_n_off, col), b.const_i32(2 * p))
                    n_odd = b.add(n_even, b.const_i32(1))
                    m_ok = b.cmp_lt(m_val, M_bound) if M_bound is not None else None
                    # Guard the pair on the even element (odd is always m_val+1 which
                    # cpg%2==0 guarantees stays in-bounds whenever even is).
                    n_ok = b.cmp_lt(n_odd, N_bound) if N_bound is not None else None
                    ok = (
                        b.land(m_ok, n_ok)
                        if (m_ok is not None and n_ok is not None)
                        else (m_ok if m_ok is not None else n_ok)
                    )

                    smem_col_e = b.add(col, b.const_i32(2 * p))
                    smem_col_o = b.add(col, b.const_i32(2 * p + 1))
                    if addr_fn is None:
                        c_off_even = b.add(
                            b.mul(
                                row_map(b, m_val) if row_map is not None else m_val,
                                wg_N,
                            ),
                            n_even,
                        )
                    else:
                        c_off_even, a_ok = _addr(m_val, n_even)
                        ok = _and(ok, a_ok)
                    if col_offset is not None:
                        c_off_even = b.add(c_off_even, col_offset)

                    def _emit_pair(
                        _cs=c_smem,
                        _row=row,
                        _sce=smem_col_e,
                        _sco=smem_col_o,
                        _coff=c_off_even,
                        _dptr=dw_ptr,
                        _bf16=_bf16_out,
                        _b=b,
                    ):
                        if _bf16:
                            v_e = _b.vec_extract(
                                _b.smem_load_vN(_cs, _row, _sce, dtype=BF16, n=1), 0
                            )
                            v_o = _b.vec_extract(
                                _b.smem_load_vN(_cs, _row, _sco, dtype=BF16, n=1), 0
                            )
                            vec = _b.vec_pack([v_e, v_o], v_e.type)
                            _b.global_atomic_add_pk_bf16(
                                _dptr,
                                _coff,
                                vec,
                                **(
                                    {"syncscope": self.atomic_syncscope}
                                    if self.atomic_syncscope
                                    else {}
                                ),
                            )
                        else:
                            v_e = _b.vec_extract(
                                _b.smem_load_vN_f16(_cs, _row, _sce, n=1), 0
                            )
                            v_o = _b.vec_extract(
                                _b.smem_load_vN_f16(_cs, _row, _sco, n=1), 0
                            )
                            vec = _b.vec_pack([v_e, v_o], v_e.type)
                            _b.global_atomic_add_pk_f16(_dptr, _coff, vec)

                    if ok is not None:
                        with b.scf_if(ok):
                            _emit_pair()
                    else:
                        _emit_pair()
