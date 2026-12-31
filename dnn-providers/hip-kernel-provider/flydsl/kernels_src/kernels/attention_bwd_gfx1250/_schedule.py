# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Wave32 geometry and LDS records for the qualified gfx1250 backward schedules."""

from dataclasses import dataclass

TARGET = "gfx1250"
ROWS_PER_WAVE = 16
WARP_SIZE = 32
LDS_PAD = 4
PDS_SLOT_F32 = RED_LANE_F32 = 256
ELEM_BYTES = 2
LDS_LIMIT = 320 * 1024
D_CHUNK = 32
LDS_PITCH = D_CHUNK + 1


def _up(n, m):
    return (n + m - 1) // m * m


@dataclass(frozen=True)
class LdsLayout:
    """Element offsets (16-bit elements) of the dK/dV LDS block, and its extent. Shared by the kernel and `lds_bytes`, so the
    legality check and the allocation cannot drift apart."""

    qrm_base: int
    qrm_stride: int
    qtr_base: int
    qtr_stride: int
    dorm_base: int
    dorm_stride: int
    dotr_base: int
    dotr_stride: int
    rowq_base: int  # LSE (f32 x block_q) then Delta (f32 x block_q), as 2 * block_q f32 = 4 * block_q elements
    pds_base: int  # team exchange; f32 slots, `pds_bufs` buffers of `num_waves` slots of `PDS_SLOT_F32` values
    pds_bufs: int
    pds_slot_f32: int
    total: int  # elements


def dkdv_lds_layout(
    block_q, hd, hdv, num_waves, split_head_dim, transposed_source, transpose_load=False
):
    padding = 8 if transpose_load else LDS_PAD
    qrm_stride, dorm_stride = hd + padding, hdv + padding
    qtr_stride = dotr_stride = block_q + LDS_PAD
    keep_tr = transposed_source == "tile"
    qrm_base = 0
    qtr_base = qrm_base + block_q * qrm_stride
    dorm_base = qtr_base + (hd * qtr_stride if keep_tr else 0)
    dotr_base = dorm_base + block_q * dorm_stride
    rowq_base = _up(dotr_base + (hdv * dotr_stride if keep_tr else 0), 8)
    pds_base = _up(rowq_base + 4 * block_q, 8)
    pds_bufs = 2 if (split_head_dim and block_q > 16) else 1
    pds_slot_f32 = PDS_SLOT_F32
    pds_elems = pds_bufs * num_waves * pds_slot_f32 * 2 if split_head_dim else 0
    return LdsLayout(
        qrm_base,
        qrm_stride,
        qtr_base,
        qtr_stride,
        dorm_base,
        dorm_stride,
        dotr_base,
        dotr_stride,
        rowq_base,
        pds_base,
        pds_bufs,
        pds_slot_f32,
        pds_base + pds_elems,
    )


@dataclass(frozen=True)
class BwdDkDvKnobs:
    """Resolved dK/dV tile and wave ownership."""

    arch: str
    grid_order: str
    num_waves: int
    waves_per_eu: int | None
    block_q: int
    split_head_dim: bool
    contraction_shards: int
    transposed_source: str  # "tile" | "derived"
    sched_strategy: (
        str | None
    )  # None = the compiler's default (Spec spelling `default`)
    dump: bool
    rne: bool  # bf16 P / dS narrowing: round-to-nearest-even (True) or the legacy round-toward-zero truncation (False)
    block_dmodel: int  # compiled tile widths (hdim_qk and hdim_vo of an exact object)
    block_dmodel_v: int
    team_waves: int
    block_kv: int  # BLOCK_KV = 16 * num_waves / team_waves
    lds_bytes: int
    legal: bool
    illegal_reason: str = ""
    bias_f32: bool = False  # the bias is FLOAT beside 16-bit Q/K/V; bias builds only
    u2: str = (
        ""  # Hk != Hv: "dk" (dK only), "dv" (dV only; `num_head_v` kernarg and a grid over V heads); "" for the one-head-count build
    )
    transpose_load: bool = False


@dataclass(frozen=True)
class BwdDqKnobs:
    arch: str
    dtype: str
    tile: int
    num_waves: int
    waves_per_eu: int
    block_m: int
    block_n: int
    contraction_shards: int
    kt_lds_layout: str
    lpt_tile_order: bool
    store_db: bool
    bias_stage: str  # "" (no bias input) or "direct" (per-element bias loads: no alignment or stride contract, no `bias_chunk_contract_ok`)
    dump: bool
    rne: bool  # bf16 dS narrowing: round-to-nearest-even (True) or the legacy round-toward-zero truncation (False)
    fp_mode: str
    BLOCK_M: int  # 16 * num_waves / contraction_shards
    slice: int  # tile / contraction_shards
    lds_bytes: int
    legal: bool
    why: str  # the broken rule when `legal` is False, else ""
    bias_f32: bool = False  # the bias (and the dB store) are FLOAT; bias builds only
    u2: str = ""  # "dq": V heads (`num_head_v` kernarg); "" otherwise
    # The LLVM `amdgpu-sched-strategy` of the build; "" leaves the option unset.
    sched_strategy: str = ""

    transpose_load: bool = False


def dq_lds_bytes(tile, num_waves, shards, block_n, kt_lds_layout):
    """Workgroup LDS of the kernel: the K and V tiles (row-major, `tile + 4` per row), the staged K^T tile (`kt_lds_layout == "staged"`), the
    cross-shard S/dP reduction buffer. The reduction buffer holds one private slot of `2 * (block_n / 16) * RED_LANE_F32` f32
    (256 per wave: 8 per lane on 32 lanes, 4 per lane on 64) per wave; it lives in the V tile's storage when it fits there (V is dead once GEMM2 is done and K is not), else after the other
    regions. No reduction (one shard) allocates none."""
    k_tile = block_n * (tile + LDS_PAD)
    v_tile = block_n * (tile + LDS_PAD)
    kt_tile = tile * (block_n + LDS_PAD) if kt_lds_layout == "staged" else 0
    red = 0
    if shards > 1:
        red_bytes = num_waves * 2 * (block_n // 16) * RED_LANE_F32 * 4
        red = 0 if red_bytes <= v_tile * ELEM_BYTES else red_bytes
    return (k_tile + v_tile + kt_tile) * ELEM_BYTES + red


def reduction_aliases_v(tile, num_waves, shards, block_n):
    """Whether the cross-shard reduction buffer shares the V tile's storage (`shards == 1` has no reduction, trivially True)."""
    return (
        shards == 1
        or num_waves * 2 * (block_n // 16) * RED_LANE_F32 * 4
        <= block_n * (tile + LDS_PAD) * ELEM_BYTES
    )


def chunks(hd):
    """Widths of the head-dim slabs of a tile: 32 each, then a trailing 16."""
    assert hd > 0 and hd % 16 == 0, hd
    return (D_CHUNK,) * (hd // D_CHUNK) + ((16,) if hd % D_CHUNK else ())


def cols_per_thread(width, tpr):
    assert width % tpr == 0, (width, tpr)
    return width // tpr


# ---- thread maps: integer arithmetic only, shared by the kernel (FlyDSL integers) and the model (numpy arrays) ----


def owner_of(tid, tpr):
    """(owner kv row, column part) of a thread: a row is owned by `tpr` consecutive threads, which hold its columns `cpart + j tpr`."""
    return tid // tpr, tid % tpr


def stage_rc(idx, width):
    """(row, column) inside a slab of the `idx`-th staged element (consecutive threads on consecutive columns)."""
    return idx // width, idx % width


def pair_mn(slot, block_kv):
    """(q row, kv row) inside the tile of a pair slot."""
    return slot // block_kv, slot % block_kv


def pair_slot(m, n, block_kv):
    """LDS slot (within the P / dS block) of the pair (m, n)."""
    return m * block_kv + n


@dataclass(frozen=True)
class Geometry:
    block_q: int
    block_kv: int
    num_waves: int
    tile: int

    @property
    def T(self):
        return WARP_SIZE * self.num_waves

    @property
    def tpr(self):
        """Threads per owner row."""
        return self.T // self.block_kv

    @property
    def npair(self):
        """(q, kv) pairs per thread per loop step."""
        return self.block_q * self.block_kv // self.T

    @property
    def chunks(self):
        return chunks(self.tile)

    def acc_per_tensor(self):
        """Accumulators per thread of one of dK / dV: `cols_per_thread` per slab."""
        return sum(cols_per_thread(w, self.tpr) for w in self.chunks)

    def lds(self):
        return f32_dkdv_lds_layout(self.block_q, self.block_kv)


@dataclass(frozen=True)
class F32LdsLayout:
    """Word offsets (fp32) of the LDS block: Q, dO slabs (block_q rows), K, V slabs (block_kv rows), P and dS of the pair tile."""

    o_q: int
    o_do: int
    o_k: int
    o_v: int
    o_p: int
    o_ds: int
    total: int  # words


def f32_dkdv_lds_layout(block_q, block_kv):
    o_q = 0
    o_do = o_q + block_q * LDS_PITCH
    o_k = o_do + block_q * LDS_PITCH
    o_v = o_k + block_kv * LDS_PITCH
    o_p = o_v + block_kv * LDS_PITCH
    o_ds = o_p + block_q * block_kv
    return F32LdsLayout(o_q, o_do, o_k, o_v, o_p, o_ds, o_ds + block_q * block_kv)


def f32_dkdv_lds_bytes(block_q, block_kv):
    return 4 * f32_dkdv_lds_layout(block_q, block_kv).total


@dataclass(frozen=True)
class BwdDkDvF32Knobs:
    """The resolved configuration of one fp32 dK/dV object (the record `bwd_dkdv_knobs` returns)."""

    arch: str  # the Philox width table's key
    num_waves: int
    waves_per_eu: int | None
    block_q: int
    block_kv: int
    sched_strategy: (
        str | None
    )  # None = the compiler's default (Spec spelling `default`)
    dump: bool
    block_dmodel: int  # compiled tile widths (hdim_qk and hdim_vo of an exact object)
    block_dmodel_v: int
    lds_bytes: int
    legal: bool
    illegal_reason: str = ""

    @property
    def geometry(self):
        return Geometry(self.block_q, self.block_kv, self.num_waves, self.block_dmodel)


@dataclass(frozen=True)
class BwdDqF32Knobs:
    arch: str
    dtype: str
    tile: int
    num_waves: int
    waves_per_eu: int  # 0 = unset
    block_m: int
    block_n: int
    lpt_tile_order: bool
    store_db: bool
    dump: bool
    fp_mode: str
    d_chunk: int
    lds_bytes: int
    legal: bool
    why: str  # the broken rule when `legal` is False, else ""


def d_chunk(tile):
    """Head-dim slab width: 32, or 16 for a rung that is not a multiple of 32 (16, 48, 80)."""
    return 32 if tile % 32 == 0 else 16


def f32_dq_lds_bytes(tile, block_m, block_n):
    """Workgroup LDS: the Q and dO slabs (`block_m` x (D_CHUNK + 1)), the K and V slabs (`block_n` x (D_CHUNK + 1)) and dS (`block_m` x `block_n`), fp32."""
    dcp = d_chunk(tile) + 1
    return 4 * (2 * block_m * dcp + 2 * block_n * dcp + block_m * block_n)


def resolve_dkdv(
    dtype,
    tile,
    cls,
    hdv,
    *,
    num_waves,
    block_q,
    block_kv,
    transposed_source="tile",
    rne=False,
    bias_f32=False,
    u2="",
):
    if num_waves < 1 or block_q < 16 or block_q % 16 or block_kv < 16 or block_kv % 16:
        raise ValueError("illegal gfx1250 dK/dV wave or tile size")
    teams, remainder = divmod(ROWS_PER_WAVE * num_waves, block_kv)
    split = teams != 1
    shards = teams // 2 if split else 1
    if (
        dtype not in ("bf16", "f16")
        or remainder
        or not teams
        or (
            split
            and (
                teams != 2 * shards
                or shards & (shards - 1)
                or tile != hdv
                or tile % (ROWS_PER_WAVE * shards)
            )
        )
        or (bias_f32 and cls != "bias")
        or u2 not in ("", "dk", "dv")
        or (u2 and cls == "bias")
        or transposed_source not in ("tile", "derived")
    ):
        raise ValueError("illegal gfx1250 dK/dV geometry or feature combination")
    lds = (
        2
        * dkdv_lds_layout(block_q, tile, hdv, num_waves, split, transposed_source).total
    )
    if lds > LDS_LIMIT:
        raise ValueError(f"gfx1250 dK/dV requires {lds} bytes of LDS")
    return BwdDkDvKnobs(
        arch=TARGET,
        grid_order="kv_fastest",
        num_waves=num_waves,
        waves_per_eu=None,
        block_q=block_q,
        split_head_dim=split,
        contraction_shards=shards,
        transposed_source=transposed_source,
        sched_strategy="max-memory-clause",
        dump=False,
        rne=rne,
        block_dmodel=tile,
        block_dmodel_v=hdv,
        team_waves=teams,
        block_kv=block_kv,
        lds_bytes=lds,
        legal=True,
        bias_f32=bias_f32,
        u2=u2,
    )


def resolve_dq(
    dtype,
    tile,
    cls,
    *,
    num_waves,
    block_m,
    block_n,
    rne=False,
    bias_f32=False,
    u2="",
    store_db=False,
    waves_per_eu=2,
):
    if not 1 <= num_waves <= 16 or block_m < 16 or block_m % 16:
        raise ValueError("illegal gfx1250 dQ wave or tile size")
    shards, remainder = divmod(ROWS_PER_WAVE * num_waves, block_m)
    if (
        dtype not in ("bf16", "f16")
        or block_n not in (16, 32)
        or remainder
        or shards < 1
        or shards & (shards - 1)
        or tile % (ROWS_PER_WAVE * shards)
        or ((bias_f32 or store_db) and cls != "bias")
        or u2 not in ("", "dq")
        or (u2 and cls == "bias")
    ):
        raise ValueError("illegal gfx1250 dQ geometry or feature combination")
    lds = dq_lds_bytes(tile, num_waves, shards, block_n, "scalar")
    if lds > LDS_LIMIT:
        raise ValueError(f"gfx1250 dQ requires {lds} bytes of LDS")
    return BwdDqKnobs(
        arch=TARGET,
        dtype=dtype,
        tile=tile,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
        block_m=block_m,
        block_n=block_n,
        contraction_shards=shards,
        kt_lds_layout="scalar",
        lpt_tile_order=True,
        store_db=store_db,
        bias_stage="direct" if cls == "bias" else "",
        dump=False,
        rne=rne,
        fp_mode="noninf",
        BLOCK_M=block_m,
        slice=tile // shards,
        lds_bytes=lds,
        legal=True,
        why="",
        bias_f32=bias_f32,
        u2=u2,
    )


def resolve_f32_dkdv(tile, *, num_waves, block_q, block_kv):
    return BwdDkDvF32Knobs(
        arch=TARGET,
        num_waves=num_waves,
        waves_per_eu=None,
        block_q=block_q,
        block_kv=block_kv,
        sched_strategy="max-memory-clause",
        dump=False,
        block_dmodel=tile,
        block_dmodel_v=tile,
        lds_bytes=f32_dkdv_lds_bytes(block_q, block_kv),
        legal=True,
    )


def resolve_f32_dq(tile, *, num_waves, block_m, block_n, store_db, waves_per_eu):
    return BwdDqF32Knobs(
        arch=TARGET,
        dtype="fp32",
        tile=tile,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
        block_m=block_m,
        block_n=block_n,
        lpt_tile_order=True,
        store_db=store_db,
        dump=False,
        fp_mode="noninf",
        d_chunk=d_chunk(tile),
        lds_bytes=f32_dq_lds_bytes(tile, block_m, block_n),
        legal=True,
        why="",
    )
