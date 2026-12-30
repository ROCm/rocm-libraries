# Not vendored: written for this provider from the FlyDSL SDPA backward sweep (see README.md); it has no upstream.
"""Shared core of the native-f32-MFMA SDPA backward family (gfx950): lane maps, 4-byte LDS tile layout, MFMA issue, 4-byte global addressing.

Used by `fmha_f32_perwave_gfx950` and `fmha_f32_dsplit_gfx950` (the two operand layers) and by the fp32 dK/dV and dQ kernels built on them.
`Philox` is re-exported from `attention_rdna4/philox.py`.

--- MFMA lane maps (wave64, one fp32 register per lane for A and for B) -----

  16x16x4   v_mfma_f32_16x16x4_f32   A[m = l%16][k = l//16]   B[k = l//16][n = l%16]   acc i of lane l = D[4 (l//16) + i][l % 16]
  32x32x2   v_mfma_f32_32x32x2_f32   A[m = l%32][k = l//32]   B[k = l//32][n = l%32]   acc i of lane l = D[8 (i//4) + 4 (l//32) + i%4][l % 32]

Both maps are verified on hardware (0 of 64 lanes mismatch for each shape); a host model of the same maps (`fp32_mfma_emulation`) is the
reference the host check of this module (`fp32_core_check`) runs the emitters against.

--- LDS tiles ----------------------------------------------------------------

A staged tile is a sequence of 16 x 16 fp32 *chunks* (1 KiB, one 64-lane x 16 B global->LDS DMA: lane l lands at chunk word 4 l, i.e. row l//4,
columns 4 (l%4) .. +3), `CHUNK_STRIDE` = 272 words apart (a pad of `CHUNK_PAD` = 16 words = 64 B per chunk). Offsets are in fp32 words everywhere.

  - **b128 operand read** (the A operand of `S = Q K^T`, `dP = dO V^T`, `S^T = K Q^T`, ...): lane (g = l//16, m = l%16) reads the four d of
    row `q(m)` at column 4 g, `q(m) = m//4 + 4 (m%4)`. MFMA step j of the four then holds column 4 g + j: the lane's A element for contraction
    index k = g at step j. The row permutation makes the accumulator row of lane (g, i) the tile row `g + 4 i`.
  - **b32 column read** (the A operand of `dV^T += dO^T P`, `dK^T += Q^T dS`, `dQ^T += K^T dS`): step i reads word `64 i + l` of the chunk: row
    `g + 4 i`, column m. The 16 lanes of a group read 16 consecutive words: conflict-free on 32 and on 64 banks.
  - **accumulator reuse**: an S (or dP) accumulator, whose lane holds rows `g + 4 i` of column m, is the *next* GEMM's B operand with no repack:
    step i of the contraction (k = g) is the lane's accumulator register i.
  - **accumulator tile in LDS (transpose-on-write)**: `ACC_PITCH` = 17 words per row (a tile is 272 words = one chunk stride). Lane (g, m)
    writes accumulator register i to row `g + 4 i`, column m (row orientation) or row m, column `g + 4 i` (transposed orientation) with `ds_write_b32`;
    lane l then reads row l//4, columns 4 (l%4) .. +3 with four `ds_read_b32` and stores them as one 128-bit global store. Pitch 17 makes the writes
    of both orientations and the reads conflict-free per 16-lane group on 32 and 64 banks.

--- Global addressing --------------------------------------------------------

Elements are 4 bytes; strides and sizes are in elements with unit column stride. Vector accesses are 4 fp32 = 128 bit and need a 16-byte aligned
row (`stride % 4 == 0`, 16-byte aligned base: `variant.alignment_for`). An unaligned tail (padded head dim not a multiple of 4, or a slice past
the head dim) is described by a `ColMask` and handled as follows:

  - resident registers and stores: masked element-wise forms (`ldg_v4_masked`, `stg_v4_masked`);
  - staged tiles: *bounded buffer DMA* (`stage_panel` with `bound`), the 16-bit family's mechanism: the buffer resource's `num_records` ends the
    (batch, head) slab on its last accessed element, `slab_span` = `(rows - 1) * stride_seq + ceil4(hdim)` elements (the 16-bit modules'
    `_slab_span_elems` round to 8, the 8xD input contract of those modules granting `ceil8(hdim)` contiguous elements per row; the fp32 contract needs only a smallest stride of `ceil4(hdim)` (DT-8), and a 16 B chunk starts on a multiple of 4 elements so lies wholly inside or outside a ceil4 bound). The bound only protects the end of the slab (those
    lanes read 0); a row's columns past `hdim` read whatever follows in memory (slack, or the next row), so
  - the A operand of every contraction over d (`scores_block`, the dQ `scores`) is masked on the read side (`mask_a`): panels entirely below
    `ColMask.floor` skip it. Column reads (`col_read`) feed output rows d, so their garbage stays in unstored columns.

--- Backends -----------------------------------------------------------------

Every emitter takes an `ops` object. `DeviceOps` emits FlyDSL; the host check (`fp32_core_check`) supplies a host `ops` that runs the same emitters on numpy
lane arrays over the fp32-MFMA emulation, which is how the emitters are checked without a GPU. `ops` offers: `i64`, `imin`, `sel`, `zero`,
`elem`, `vec`, `vadd`, `lds_ld(off, n)`, `lds_st(off, v, pred)`, `dma(name, goff, lds_off, pred)`, `dma_bounded(name, base, off, lds_off, span, pred)`, `ldg(name, goff, n)`, `stg(name, goff, v, pred)`,
`mfma16`, `mfma32`, `sync`, `wait_dma`, `barrier`. `n` is 1 (fp32), 4 or 16 (vector of fp32).
"""

from dataclasses import dataclass
from typing import NamedTuple

from kernels.attention_bwd_cdna.gfx950_standalone import (
    buffer_ops,
    dualwave,
)  # noqa: E402
from kernels.attention_rdna4.philox import (
    Philox,
)  # noqa: E402,F401  re-exported for the kernels

import flydsl.expr as fx  # noqa: E402
from flydsl._mlir import ir  # noqa: E402
from flydsl._mlir.dialects import rocdl as R  # noqa: E402
from flydsl._mlir.dialects import scf as _scf  # noqa: E402
from flydsl.expr.rocdl import _blgp_attr, cdna3  # noqa: E402
from flydsl.expr.typing import Vector as Vec  # noqa: E402

ELEM_BYTES = 4
VEC = 4  # fp32 per 128-bit access
WAVE = 64
ARCHES = ("gfx950", "gfx942", "gfx90a")
# Per arch: bytes of one buffer->LDS DMA lane (gfx950 moves 16 B; gfx90a / gfx942 only 4 B, so a 16 x 16 chunk is four DMAs) and the workgroup LDS cap.
DMA_BYTES = {"gfx950": 16, "gfx942": 4, "gfx90a": 4}
LDS_LIMIT_BYTES = {"gfx950": 163840, "gfx942": 65536, "gfx90a": 65536}
# D-split tiles (block_q 16) whose q tile is staged in two halves of each wave's head-dim slice, per arch: on the 64 KiB arches
# halving lifts occupancy on 128 (occ 2->3) and 256 (occ 1->2) and fits 512 (43,008 B vs 77,824 B); gfx950 never halves.
HALF_TILES = {"gfx950": (), "gfx942": (128, 256, 512), "gfx90a": (128, 256, 512)}


def dma_bytes(arch):
    """Bytes per lane of a buffer->LDS DMA on `arch` (16 or 4)."""
    return DMA_BYTES[arch]


def lds_limit(arch):
    """Workgroup LDS cap of `arch`, in bytes."""
    return LDS_LIMIT_BYTES[arch]


PANEL = 16  # rows and columns of one chunk
CHUNK = PANEL * PANEL  # words
CHUNK_PAD = 16  # words
CHUNK_STRIDE = CHUNK + CHUNK_PAD
ACC_PITCH = (
    PANEL + 1
)  # words per row of an accumulator tile staged for a transposing store
ACC_TILE = PANEL * ACC_PITCH  # == CHUNK_STRIDE

MFMA16 = "16x16x4"
MFMA32 = "32x32x2"
MFMA_SHAPES = {
    MFMA16: dict(M=16, N=16, K=4, nacc=4),
    MFMA32: dict(M=32, N=32, K=2, nacc=16),
}

TILES = (32, 64, 96, 128, 160, 192, 224, 256, 512)
# (BLOCK_M, BLOCK_N) -> q rows of the staged tile (dK/dV `block_q`) / of the workgroup (dQ `block_m`)
GEOMETRIES = {(32, 16): 32, (16, 16): 16}
SCHEDULES = ("pw", "ds")
WAVE_COUNTS = (2, 4)


# ------------------------------------------------------------------ lane maps (polymorphic: python ints, numpy int arrays, fx.Int32)
def a_pos(shape, lane):
    """(m, k) of the A element held in `lane`'s register."""
    n = MFMA_SHAPES[shape]["M"]
    return lane % n, lane // n


def b_pos(shape, lane):
    """(k, n) of the B element held in `lane`'s register."""
    n = MFMA_SHAPES[shape]["N"]
    return lane // n, lane % n


def acc_pos(shape, lane, i):
    """(row, col) of D held in accumulator register `i` of `lane`."""
    if shape == MFMA16:
        return 4 * (lane // 16) + i, lane % 16
    return 8 * (i // 4) + 4 * (lane // 32) + i % 4, lane % 32


def row_perm(m):
    """Tile row fed to A-operand row m: `m//4 + 4 (m%4)`. Accumulator row 4 g + i then holds tile row `g + 4 i`."""
    return m // 4 + 4 * (m % 4)


def acc_tile_row(lane, i):
    """Tile row (q for S, kv for S^T) of accumulator register i of a lane, under `row_perm` on the A operand: `g + 4 i`."""
    return lane // 16 + 4 * i


# ------------------------------------------------------------------ LDS word offsets
def chunk_off(idx):
    """Word offset of chunk `idx` of a staged tile."""
    return idx * CHUNK_STRIDE


def dma_src(lane):
    """(row, col) inside the chunk of the 16 B the lane fetches; its LDS destination is word `4 lane`."""
    return lane // 4, (lane % 4) * 4


def a_read(lane):
    """Word offset in a chunk of the lane's b128 operand read: row `row_perm(m)`, column 4 g."""
    return row_perm(lane % 16) * PANEL + (lane // 16) * 4


def col_read(lane, i):
    """Word offset in a chunk of the lane's step-i b32 column read: row g + 4 i, column m (= word 64 i + lane)."""
    return 64 * i + (lane // 16) * PANEL + lane % 16


def kv_step32(jp):
    """Row offset (before + lane//32) of 32x32x2 contraction step jp (0..7) of a 16-row K tile: `2 (jp//4) + 4 (jp%4)`."""
    return 2 * (jp // 4) + 4 * (jp % 4)


def col_read32(lane, jp):
    """Word offset from the first chunk of a 32-column (two-chunk) unit of the lane's 32x32x2 step-jp b32 column read:
    row `lane//32 + kv_step32(jp)`, column `lane % 16` of chunk `(lane % 32) // 16`."""
    m32 = lane % 32
    return (m32 // 16) * CHUNK_STRIDE + (lane // 32 + kv_step32(jp)) * PANEL + m32 % 16


def acc_tile_write(lane, i, transposed):
    """Word offset in an accumulator tile of register i of the lane: row `g + 4 i`, column m (row orientation), or the transpose."""
    r, c = acc_tile_row(lane, i), lane % 16
    return c * ACC_PITCH + r if transposed else r * ACC_PITCH + c


def acc_tile_read(lane, e):
    """Word offset in an accumulator tile of element e (0..3) of the lane's 128-bit row segment: row l//4, column 4 (l%4) + e.
    (global row, column) offsets inside the 16 x 16 block are `dma_src(lane)`."""
    r, c = dma_src(lane)
    return r * ACC_PITCH + c + e


def chunks_bytes(n):
    """LDS bytes of `n` staged chunks."""
    return n * CHUNK_STRIDE * ELEM_BYTES


# ------------------------------------------------------------------ bank model
def bank_conflict_degree(words, banks, group=16):
    """Worst-case number of lanes of one `group` (consecutive lanes) that fall on one bank for a 4-byte-per-lane LDS access at `words`.
    1 = conflict-free."""
    worst = 1
    for g0 in range(0, len(words), group):
        seen = {}
        for w in words[g0 : g0 + group]:
            seen[int(w) % banks] = seen.get(int(w) % banks, 0) + 1
        worst = max(worst, max(seen.values()))
    return worst


# ------------------------------------------------------------------ family parameters and the Spec round trip
@dataclass(frozen=True)
class Family:
    """One fp32 variant's layout parameters.

    `arch` selects the DMA width, the LDS cap and the half-head tiles (`DMA_BYTES`, `LDS_LIMIT_BYTES`, `HALF_TILES`).
    kernel 'dkdv' | 'dq'; `tile` = head dim (hdim rides the tile; tile % 32 == 0); `bq` = q rows of the staged tile (dK/dV `block_q`) or of the
    workgroup (dQ `block_m`), 16 or 32 (geometry (BLOCK_M, BLOCK_N) = (bq, 16)); `sched` 'pw' (per-wave dK/dV: wave owns 16 KV rows x full d)
    or 'ds' (D-split: workgroup owns 16 KV rows (dK/dV) / `bq` q rows (dQ), wave owns a d-slice; dQ is always 'ds'); `waves` 2 or 4.
    """

    kernel: str
    tile: int
    bq: int
    sched: str
    waves: int
    arch: str

    def __post_init__(self):
        if self.arch not in ARCHES:
            raise ValueError(f"arch {self.arch!r} is not one of {ARCHES}")
        if (
            self.kernel not in ("dkdv", "dq")
            or self.bq not in (16, 32)
            or self.sched not in SCHEDULES
            or self.waves not in WAVE_COUNTS
        ):
            raise ValueError(f"family {self}")
        if self.tile not in TILES:
            raise ValueError(f"tile {self.tile}")
        if self.kernel == "dq" and self.sched != "ds":
            raise ValueError("dQ is a d-split at every tile")

    @property
    def dma_bytes(self):
        """Bytes per lane of this variant's buffer->LDS DMA."""
        return DMA_BYTES[self.arch]

    @property
    def lds_limit(self):
        """Workgroup LDS cap of this variant's arch, in bytes."""
        return LDS_LIMIT_BYTES[self.arch]

    @property
    def rb(self):
        """16-row blocks of the q tile."""
        return self.bq // 16

    @property
    def unit(self):
        """d granule of a slice: 32 for dQ at `block_m` 32 (the 32x32x2 accumulation tile), else 16."""
        return 32 if (self.kernel == "dq" and self.bq == 32) else 16

    @property
    def panels_total(self):
        """16-column panels of the head dim."""
        return self.tile // PANEL

    @property
    def d_wave(self):
        """d per wave (the busiest wave's slice for an uneven split)."""
        if self.sched == "pw":
            return self.tile
        return self.unit * -(-self.tile // (self.unit * self.waves))

    @property
    def dsu(self):
        """Panels per wave slice (resident panels per lane)."""
        return self.d_wave // PANEL

    @property
    def uneven(self):
        """True when `d_wave * waves != tile`: the last wave(s) own fewer (or no) panels; their other panels are masked."""
        return self.sched == "ds" and self.d_wave * self.waves != self.tile

    @property
    def halves(self):
        """Passes over a wave's head-dim slice per staged tile: 2 stages the slice in two halves through one half-size buffer (`HALF_TILES` of the arch), else 1."""
        if not (
            self.sched == "ds" and self.bq == 16 and self.tile in HALF_TILES[self.arch]
        ):
            return 1
        if self.uneven or self.dsu % 2:
            raise ValueError(
                f"tile {self.tile}: a wave's {self.dsu} panels do not split in two halves"
            )
        return 2

    @property
    def dsu_h(self):
        """Panels of a wave's slice resident in LDS at once."""
        return self.dsu // self.halves

    @property
    def panels_lds(self):
        """Panels of one staged tensor tile in LDS: the head dim for per-wave, `dsu_h * waves` for a d-split (an uneven split pads the last slices)."""
        return self.panels_total if self.sched == "pw" else self.dsu_h * self.waves

    @property
    def block(self):
        return WAVE * self.waves

    @property
    def geometry(self):
        return f"{self.bq}x16"

    def wave_panels(self, wave):
        """(first panel, owned panels) of `wave`."""
        if self.sched == "pw":
            return 0, self.panels_total
        p0 = wave * self.dsu
        return p0, max(0, min(self.dsu, self.panels_total - p0))

    def mfma_counts(self):
        """(16x16x4, 32x32x2) MFMAs one wave issues per loop iteration (the busiest wave's, for an uneven split)."""
        d, rb = self.dsu, self.rb
        if self.kernel == "dkdv":
            return rb * d * 4 * 2 + d * rb * 4 * 2, 0
        scores = rb * d * 4 * 2
        return (scores + d * 4, 0) if self.bq == 16 else (scores, (d // 2) * 8)

    def spec_knobs(self):
        """The canonical fp32 knob set the tuning table pins for this variant (schedule and waves are table entries, not Spec keys)."""
        if self.kernel == "dkdv":
            return {"mfma_rows": 16, "block_q": self.bq, "num_stream_buffers": 1}
        return {"block_m": self.bq, "block_n": 16}


# ------------------------------------------------------------------ lane coordinates
@dataclass(frozen=True)
class Lane:
    """Per-lane coordinates the emitters index with: `lane` (0..63), `wave`, and the 16x16x4 split `g = lane//16`, `m = lane%16`."""

    lane: object
    wave: object
    g: object
    m: object

    @staticmethod
    def of(lane, wave):
        return Lane(lane, wave, lane // 16, lane % 16)


# ------------------------------------------------------------------ global addressing
def gaddr(ops, base, row, stride_seq, col):
    """Element offset (64-bit) of `(row, col)` of a tensor whose row 0 is at `base` elements: `base + row * stride_seq + col`."""
    return base + ops.i64(row) * stride_seq + ops.i64(col)


def vec_aligned(*strides):
    """A 128-bit access is legal when every row stride is a multiple of VEC elements."""
    return all(s % VEC == 0 for s in strides)


class ColMask(NamedTuple):
    """Real column extent of a padded head dim: columns >= `limit` are not data. `whole`: `limit` is a multiple of 4. `floor`: columns below it are
    always real (a lower bound on the head dim, the rung below the tile), so whole panels under it skip read-side masking.
    """

    limit: object
    whole: bool
    floor: int = 0


def slab_span(ops, rows, stride_seq, hdim):
    """Elements of a (batch, head) slab ending on its last accessed element: `(rows - 1) * stride_seq + ceil4(hdim)`, 0 for no rows. The
    `num_records` of a bounded buffer DMA is `4 * slab_span`. The 16-bit modules' `_slab_span_elems` rounds to 8; 16 B chunks start on multiples of 4 elements, so ceil4 bounds them exactly.
    """
    r = ops.i64(rows)
    span = (r - 1) * ops.i64(stride_seq) + (ops.i64(hdim) + 3) // 4 * 4
    return ops.sel(r > 0, span, ops.i64(0))


# A bounded buffer DMA describes its slab by `num_records` = 4 `slab_span` bytes and addresses a lane by the byte offset `4 off`: both are 32-bit fields,
# so a slab of 2^30 elements or more (4 GiB) cannot be described and its staged rows would read wrong. Exact objects stage through 64-bit pointers (`global_load_lds`: 16 B on gfx950, 4 B on gfx942; gfx90a has no such instruction and refuses exact fp32 objects, `BwdDkDvKnobs` / `BwdDqKnobs`).
SLAB_SPAN_LIMIT = 1 << 30


def check_slab_span(name, rows, stride_seq, hdim):
    """Refuse a (batch, head) slab of a padded object whose `slab_span` reaches `SLAB_SPAN_LIMIT` elements (host-side, plain ints)."""
    span = (rows - 1) * stride_seq + (hdim + 3) // 4 * 4 if rows > 0 else 0
    if span >= SLAB_SPAN_LIMIT:
        raise ValueError(
            f"{name}: a (batch, head) slab of {rows} rows x row stride {stride_seq} elements spans {span} elements; "
            f"a padded fp32 object describes a slab with 32-bit byte fields and supports fewer than {SLAB_SPAN_LIMIT}"
        )


def check_head_dim_floor(name, hdim, floor):
    """Refuse a launch whose real head dim `hdim` is not above the `floor` the object was built on: whole panels under the floor skip the read-side mask."""
    if floor and hdim <= floor:
        raise ValueError(
            f"{name}={hdim} is at or below this object's hdim_qk_floor {floor}: the object skips the column mask under it"
        )


def launch_ints(jit_function, args, kwargs):
    """The plain-int launch values of a call to `jit_function` (name -> int); pointers, floats and traced values are left out."""
    import inspect

    names = list(inspect.signature(jit_function.func).parameters)
    bound = dict(zip(names, args))
    bound.update(kwargs)
    return {
        k: v for k, v in bound.items() if isinstance(v, int) and not isinstance(v, bool)
    }


def mask_a(ops, a_v4, p_first, c, g, mask):
    """Zero the elements of a b128 A-operand read (panel `p_first + c`, lane group g) whose column is >= `mask.limit`. Panels entirely below
    `mask.floor` (static `p_first`) are returned as read."""
    if mask is None:
        return a_v4
    if isinstance(p_first, int) and (p_first + c + 1) * PANEL <= mask.floor:
        return a_v4
    col = (p_first + c) * PANEL + g * 4
    zero = ops.zero(1)
    return ops.vec(
        [ops.sel((col + j) < mask.limit, ops.elem(a_v4, j), zero) for j in range(VEC)]
    )


def ldg_v4_masked(ops, name, row_off, col, limit, whole):
    """4 fp32 at columns `col .. col + 3` of the row at element offset `row_off`, zero where the column is >= `limit`. Never reads past the row's
    first `limit` columns. `whole`: `limit` is a multiple of 4 (and `col` is), so a vector is valid or not as a whole; one 128-bit load.
    """
    zero = ops.zero(1)
    if whole:
        ok = col < limit
        v = ops.ldg(name, row_off + ops.i64(ops.sel(ok, col, 0)), 4)
        return ops.vec([ops.sel(ok, ops.elem(v, e), zero) for e in range(VEC)])
    out = []
    for e in range(VEC):
        ok = (col + e) < limit
        x = ops.ldg(name, row_off + ops.i64(ops.sel(ok, col + e, 0)), 1)
        out.append(ops.sel(ok, x, zero))
    return ops.vec(out)


def stg_v4_masked(ops, name, row_off, col, limit, whole, v, pred=None):
    """Store 4 fp32 at columns `col .. col + 3`, only where the column is < `limit` (and `pred`, a row/validity predicate, holds)."""
    if whole:
        ok = col < limit
        ops.stg(name, row_off + ops.i64(col), v, ok if pred is None else (ok & pred))
        return
    for e in range(VEC):
        ok = (col + e) < limit
        ops.stg(
            name,
            row_off + ops.i64(col + e),
            ops.elem(v, e),
            ok if pred is None else (ok & pred),
        )


def stage_row_off(ops, row, row_last, stride_seq, lane):
    """Element offset, from the slab base, of the row the lane fetches when staging chunks of the 16 rows starting at `row`. 16 B DMA: row
    `row + lane//4`. 4 B DMA (`ops.dma_bytes == 4`, gfx90a / gfx942) j (word 64 j + lane of the chunk): a list of four, row `row + 4 j + lane//16`. Rows clamp to `row_last`.
    """
    if ops.dma_bytes == 4:
        return [
            ops.i64(ops.imin(row + 4 * j + lane // 16, row_last)) * ops.i64(stride_seq)
            for j in range(4)
        ]
    return ops.i64(ops.imin(row + lane // 4, row_last)) * ops.i64(stride_seq)


def stage_panel_rsrc(ops, rsrc, lds_off, row_off, panel_col, lane, pred=None):
    """Stage one 16 x 16 chunk through the buffer resource `rsrc` (`ops.buf_rsrc`)."""
    if ops.dma_bytes == 4:
        for j in range(4):
            ops.dma_rsrc(
                rsrc,
                row_off[j] + ops.i64(panel_col + lane % 16),
                lds_off + 64 * j,
                pred,
            )
    else:
        ops.dma_rsrc(rsrc, row_off + ops.i64(panel_col + (lane % 4) * 4), lds_off, pred)


def stage_panel(
    ops, name, lds_off, base, row_off, panel_col, lane, bound=None, pred=None
):
    """Stage one 16 x 16 chunk of tensor `name` at LDS word `lds_off`: the lane's 16 B are columns `panel_col + 4 (lane%4) ..` of the row at
    `row_off` (`stage_row_off`) of the slab at element offset `base`. `bound` None: one global->LDS DMA (the row has at least `panel_col + 16`
    columns in memory). Otherwise a bounded buffer DMA through a resource of `4 * bound` bytes over the slab (`bound` = `slab_span`): lanes
    whose 16 B lie past it read 0 and touch no memory. `pred` (wave-uniform) skips the DMA of a chunk the wave does not own.
    """
    if ops.dma_bytes == 4:
        if bound is None:
            # exact head: four 64-bit-pointer 4 B DMAs (gfx942 `global_load_lds_dword`); no buffer resource, so no 2^30-element slab limit
            for j in range(4):
                ops.dma(
                    name,
                    base + row_off[j] + ops.i64(panel_col + lane % 16),
                    lds_off + 64 * j,
                    pred,
                )
            return
        stage_panel_rsrc(
            ops,
            ops.buf_rsrc(name, base, bound),
            lds_off,
            row_off,
            panel_col,
            lane,
            pred,
        )
        return
    off = row_off + ops.i64(panel_col + (lane % 4) * 4)
    if bound is None:
        ops.dma(name, base + off, lds_off, pred)
    else:
        ops.dma_bounded(name, base, off, lds_off, bound, pred)


# ------------------------------------------------------------------ MFMA issue (shared by both operand layers)
def mfma_dot_panel(ops, acc, a_v4, b_v4):
    """acc += A B over one 16-column panel: four 16x16x4 steps, step j contracts column 4 g + j."""
    for j in range(4):
        acc = ops.mfma16(ops.elem(a_v4, j), ops.elem(b_v4, j), acc)
    return acc


def scores_block(
    ops, L, tq, s, rb, ncols, tile_f, K, V, p_first=0, mq=None, mv=None, init=None
):
    """S and dP accumulators of 16-row block s of a staged q tile at LDS word `tq` (this wave's first panel), over `ncols` resident panels.

    A = the tile rows `row_perm` read b128 (Q, dO), B = the resident K, V panels: lane (g, i) of the result holds S[tile row 16 s + g + 4 i][kv m].
    Chunk of (panel c, block s) is `c * rb + s`; the dO tile is `tile_f` words after the Q tile. `p_first` = head-dim panel of the first resident panel;
    `mq` / `mv`: `ColMask` of the Q / dO side (A reads masked past the head dim, see the module docstring).
    """
    sa, da = (ops.zero(4), ops.zero(4)) if init is None else init
    a = a_read(L.lane)
    for c in range(ncols):
        off = tq + chunk_off(c * rb + s) + a
        sa = mfma_dot_panel(
            ops, sa, mask_a(ops, ops.lds_ld(off, 4), p_first, c, L.g, mq), K[c]
        )
        da = mfma_dot_panel(
            ops, da, mask_a(ops, ops.lds_ld(off + tile_f, 4), p_first, c, L.g, mv), V[c]
        )
    return sa, da


def accumulate_cols(ops, L, tq, rb, ncols, tile_f, Pm, dS, dK, dV):
    """dV^T += dO^T P and dK^T += Q^T dS over this wave's `ncols` panels: A = the staged tile read as b32 columns (step i = row g + 4 i),
    B = P / dS in the S accumulator layout (`Pm[s][i]`, `dS[s][i]`: lane value for tile row 16 s + g + 4 i). dV[t], dK[t] are 16x16x4
    accumulators: lane (g, i) = dV[kv m][d 16 t + 4 g + i]."""
    for t in range(ncols):
        for s in range(rb):
            for i in range(4):
                off = tq + chunk_off(t * rb + s) + col_read(L.lane, i)
                dV[t] = ops.mfma16(ops.lds_ld(off + tile_f, 1), Pm[s][i], dV[t])
                dK[t] = ops.mfma16(ops.lds_ld(off, 1), dS[s][i], dK[t])


def load_resident_panels(ops, L, name, row_off, p_first, ncols, masked=None):
    """Resident panels of tensor `name`: `ncols` V4 registers, panel c = columns `16 (p_first + c) + 4 g .. +3` of the row at element offset
    `row_off` (lane's KV or q row). `masked` None: plain 128-bit loads. Else `(limit, whole)`: columns >= `limit` read as zero.
    """
    out = []
    for c in range(ncols):
        col = (p_first + c) * PANEL + L.g * 4
        if masked is None:
            out.append(ops.ldg(name, row_off + ops.i64(col), 4))
        else:
            out.append(ldg_v4_masked(ops, name, row_off, col, masked[0], masked[1]))
    return out


def store_resident_panels(ops, L, name, row_off, p_first, regs, masked=None, pred=None):
    """Store accumulator V4s (lane (g, i) = d `16 (p_first + t) + 4 g + i` of the lane's row) as one 128-bit store per panel; columns >= the
    `masked` limit (and rows where `pred` is false) are skipped."""
    for t, v in enumerate(regs):
        col = (p_first + t) * PANEL + L.g * 4
        if masked is None:
            ops.stg(name, row_off + ops.i64(col), v, pred)
        else:
            stg_v4_masked(ops, name, row_off, col, masked[0], masked[1], v, pred)


def acc_tile_to_rows(ops, L, base, accs, transposed):
    """Transpose-on-write of one 16 x 16 accumulator tile through LDS at word `base` (`ACC_TILE` words): write register i of every lane, then
    return the lane's V4 row segment (row l//4, columns 4 (l%4) ..). The caller separates the two phases with `ops.sync()` when waves share
    the region; a one-wave region needs none. Global store: `stg_v4_masked`/`ops.stg` at `dma_src(lane)` of the block.
    """
    for i in range(4):
        ops.lds_st(base + acc_tile_write(L.lane, i, transposed), ops.elem(accs, i))
    return ops.vec([ops.lds_ld(base + acc_tile_read(L.lane, e), 1) for e in range(4)])


# ------------------------------------------------------------------ device backend
def _ir(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


class DeviceOps:
    """FlyDSL backend of the emitters. `lbuf`: pointer to the workgroup's fp32 LDS buffer; `gptrs`: name -> global fp32 pointer
    (`fx.recast_iter(f32 global ptr type, arg)`), indexed by 64-bit element offsets."""

    def __init__(self, lbuf, gptrs, dma_bytes=16):
        self.lbuf = lbuf
        self.g = gptrs
        self.dma_bytes = (
            dma_bytes  # bytes per lane of a buffer->LDS DMA (`Family.dma_bytes`)
        )

    # integers and predicates
    @staticmethod
    def i64(x):
        return fx.Int64(x)

    @staticmethod
    def imin(a, b):
        return fx.min(a, b)

    @staticmethod
    def sel(cond, a, b):
        return cond.select(
            a if not isinstance(a, int) else fx.Int32(a),
            b if not isinstance(b, int) else fx.Int32(b),
        )

    @staticmethod
    def if_then(cond, fn):
        op = _scf.IfOp(fx.as_ir_value(cond), results_=[], has_else=False)
        with ir.InsertionPoint(op.then_block):
            fn()
            _scf.YieldOp([])

    @staticmethod
    def if_else(cond, then_fn, else_fn):
        op = _scf.IfOp(fx.as_ir_value(cond), results_=[], has_else=True)
        with ir.InsertionPoint(op.then_block):
            then_fn()
            _scf.YieldOp([])
        with ir.InsertionPoint(op.else_block):
            else_fn()
            _scf.YieldOp([])

    # values
    @staticmethod
    def zero(n):
        return fx.Float32(0.0) if n == 1 else Vec.filled(n, 0.0, fx.Float32).ir_value()

    @staticmethod
    def elem(v, j):
        return Vec(v)[j]

    @staticmethod
    def vec(elems):
        return Vec.from_elements([_ir(e) for e in elems], fx.Float32).ir_value()

    @staticmethod
    def vadd(a, b):
        return (Vec(a) + Vec(b)).ir_value()

    # LDS
    def lds_ld(self, off, n):
        ty = fx.Float32 if n == 1 else Vec.make_type(n, fx.Float32)
        return fx.ptr_load(self.lbuf + fx.Int32(off), ty)

    def lds_st(self, off, v, pred=None):
        if pred is None:
            fx.ptr_store(_ir(v), self.lbuf + fx.Int32(off))
            return
        op = _scf.IfOp(fx.as_ir_value(pred), results_=[], has_else=False)
        with ir.InsertionPoint(op.then_block):
            fx.ptr_store(_ir(v), self.lbuf + fx.Int32(off))
            _scf.YieldOp([])

    def dma(self, name, goff, lds_off, pred=None):
        if pred is None:
            R.global_load_lds(
                (self.g[name] + goff).llvm_ptr,
                (self.lbuf + fx.Int32(lds_off)).llvm_ptr,
                self.dma_bytes,
                0,
            )
            return
        op = _scf.IfOp(fx.as_ir_value(pred), results_=[], has_else=False)
        with ir.InsertionPoint(op.then_block):
            R.global_load_lds(
                (self.g[name] + goff).llvm_ptr,
                (self.lbuf + fx.Int32(lds_off)).llvm_ptr,
                self.dma_bytes,
                0,
            )
            _scf.YieldOp([])

    def buf_rsrc(self, name, base, span):
        """Buffer resource over the slab of tensor `name` at element `base`, `num_records` = 4 `span` bytes (built once, outside a loop, for `dma_rsrc`)."""
        addr = fx.Int64(fx.ptrtoint(self.g[name])) + fx.Int64(base) * 4
        return fx.rocdl.get_buffer_rsrc(
            buffer_ops.create_buffer_resource_from_addr(
                _ir(addr), num_records_bytes=_ir(fx.Int64(span) * 4)
            )
        )

    def dma_bounded(self, name, base, off, lds_off, span, pred=None):
        """Buffer DMA of 16 B per lane through a resource over the slab at element `base`, `num_records` = 4 `span` bytes, lane byte offset `4 off`."""
        self.dma_rsrc(self.buf_rsrc(name, base, span), off, lds_off, pred)

    def dma_rsrc(self, rsrc, off, lds_off, pred=None):
        """`dma_bounded` through a resource built by `buf_rsrc`."""
        lds_ptr = (self.lbuf + fx.Int32(lds_off)).llvm_ptr

        def issue():
            fx.rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                lds_ptr,
                fx.Int32(self.dma_bytes),
                fx.Int32(off * 4),
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(1),
            )

        if pred is None:
            issue()
            return
        op = _scf.IfOp(fx.as_ir_value(pred), results_=[], has_else=False)
        with ir.InsertionPoint(op.then_block):
            issue()
            _scf.YieldOp([])

    # global
    def ldg(self, name, goff, n):
        ty = fx.Float32 if n == 1 else Vec.make_type(n, fx.Float32)
        return fx.ptr_load(self.g[name] + goff, ty)

    def stg(self, name, goff, v, pred=None):
        p = self.g[name] + goff
        if pred is None:
            fx.ptr_store(_ir(v), p)
            return
        # an explicit `scf.if` (this module's helpers are not rewritten from Python `if`)
        op = _scf.IfOp(fx.as_ir_value(pred), results_=[], has_else=False)
        with ir.InsertionPoint(op.then_block):
            fx.ptr_store(_ir(v), p)
            _scf.YieldOp([])

    # MFMA
    @staticmethod
    def mfma16(a, b, c):
        return R.mfma_f32_16x16x4f32(
            Vec.make_type(4, fx.Float32), _ir(a), _ir(b), _ir(c), 0, 0, _blgp_attr(0)
        ).result

    @staticmethod
    def mfma32(a, b, c):
        return R.mfma_f32_32x32x2f32(
            Vec.make_type(16, fx.Float32), _ir(a), _ir(b), _ir(c), 0, 0, _blgp_attr(0)
        ).result

    # synchronisation
    @staticmethod
    def sync():
        """Wait for this wave's outstanding global->LDS DMA, then a workgroup barrier."""
        dualwave._waitcnt_vm_n(0)
        fx.gpu.barrier()

    @staticmethod
    def wait_dma():
        """Wait for this wave's outstanding global->LDS DMA (no barrier)."""
        dualwave._waitcnt_vm_n(0)

    @staticmethod
    def wait_lds():
        """Wait for this wave's outstanding LDS reads and writes (`s_waitcnt lgkmcnt(0)`)."""
        cdna3.s_waitcnt(lgkmcnt=0)

    @staticmethod
    def barrier():
        fx.gpu.barrier()
