# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Implicit-GEMM backward-weight convolution on native NCDHW tensors (gfx950, gfx942).

3x1x1, 1 x ky x kx, 3 x ky x kx and strided 1x1x1 filters: X, dY and dW are read and written
in place (NCDHW, NCDHW, KCZYX), no layout copy before or after.

* **Axes.** M = (input channel, filter element), the element fastest, as dW
  stores it; N = output channel; the reduction K is dY's pixels.
* **Lines.** The filter spans ``tr`` *rows* and ``tc`` *columns*. A 3x1x1 filter
  has its three taps on the rows: a row is a whole depth plane, whose pixels are
  one contiguous line of ``Ho * Wo``. The other filters take the image rows as
  they are. The images (batch, and the planes the filter does not span) are
  independent parts of the reduction.
* **K tile = ``rt`` output rows x ``ct`` pixels.** The pixels of a row are
  contiguous in both tensors, so every read and every LDS store is 16 bytes of
  one K run and nothing is transposed. Pixels past the end of a row are zero in
  dY's tile.
* **X is staged per input row, not per filter element.** The tile holds
  ``rt`` rows' worth of input rows once per filter column (shifted by it), and
  the row taps are offsets into it: a third or less of the stores a GEMM operand
  would need. The strides of that tile are chosen so the eight lanes one LDS
  cycle serves read eight different 16-byte columns.
* **K loop.** The reads of the next ``ahead`` tiles are in flight under a tile's
  MFMAs.
* **Filter planes.** A filter of ``tz`` planes of rows and columns is ``C * tz`` input
  channels: row group ``c * tz + z``, dW's own order, reads channel ``c`` one plane per
  ``z`` further on, and zeros where that plane is outside the volume.
* **Split.** With ``split`` the reduction's tiles are dealt to ``pieces``
  workgroups per output tile as contiguous ranges; each writes its fp32 partial
  into a workspace and :func:`build_igw_fold` adds them up into dW. Without it
  the one piece writes dW.

AOT: every extent, the channel counts and the piece count are kernargs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.core.ir import VectorType
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.magic_division import calculate_magic_numbers
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.spec import ceil_div, kernel_name_join
from rocke.helpers.spec import require_annotated_bool_fields
from rocke.helpers.split_k import num_cus

from kernels.common._conv_implicit_gemm_common import magic_divmod
from kernels.common.conv_direct_nchw_common import WideKMfma, ncdhw_arch_reason

__all__ = [
    "IgwFoldSpec",
    "IgwProblem",
    "IgwSpec",
    "build_igw_fold",
    "build_igw_ncdhw",
    "igw_arg_names",
    "igw_arg_values",
    "igw_fold_arg_names",
    "igw_fold_arg_values",
    "igw_fold_reason",
    "igw_pieces",
    "igw_reason",
]

_WAVE = 64
_RUN = 8  # elements of a 16-byte access
_CHIPLETS = 8
_OOB = (1 << 31) - 1
I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class IgwProblem:
    """The layer: X ``[N][C][Di][Hi][Wi]``, dW ``[K][C][Z][Y][X]``, dY
    ``[N][K][Do][Ho][Wo]``; the pads are the "same" ones of an odd filter."""

    N: int
    C: int
    K: int
    Di: int
    Hi: int
    Wi: int
    Z: int = 1
    Y: int = 1
    X: int = 1
    sD: int = 1
    sH: int = 1  # rows and columns
    dtype: str = "fp16"

    @property
    def Do(self) -> int:
        return (self.Di - 1) // self.sD + 1

    @property
    def Ho(self) -> int:
        return (self.Hi - 1) // self.sH + 1

    @property
    def Wo(self) -> int:
        return (self.Wi - 1) // self.sH + 1


@dataclass(frozen=True)
class IgwSpec:
    tr: int = 3  # filter rows, columns
    tc: int = 1
    sr: int = 1  # row, column stride
    sc: int = 1
    nc: int = 32  # input channels of a tile
    tile_n: int = 64
    rt: int = 4  # output rows of a K tile
    ct: int = 16  # pixels of a row it covers
    warp_m: int = 2
    warp_n: int = 2
    atom: Tuple[int, int, int] = (16, 16, 32)
    ahead: int = 1
    split: bool = False
    local: bool = False  # split: a chiplet's workgroups share whole pieces
    out: bool = False  # store dW in whole lines through LDS
    depth: bool = False  # the filter's rows are depth planes
    dtype: str = "fp16"
    tz: int = 1  # filter planes of an image filter: ``nc`` counts (channel, plane)
    name: str = "igw_ncdhw"

    def __post_init__(self) -> None:
        require_annotated_bool_fields(self)

    @property
    def taps(self) -> int:
        return self.tr * self.tc

    @property
    def rows_m(self) -> int:
        """dW elements of one output channel the tile covers."""
        return self.nc * self.taps

    @property
    def tile_m(self) -> int:
        """``rows_m`` rounded up to whole atoms; the extra rows are dropped."""
        g = self.warp_m * self.atom[0]
        return ceil_div(self.rows_m, g) * g

    @property
    def tile_k(self) -> int:
        return self.rt * self.ct

    @property
    def threads(self) -> int:
        return self.warp_m * self.warp_n * _WAVE

    @property
    def row_step(self) -> int:
        """Input rows between two rows of X's tile: 2 when stride 2 skips rows."""
        return self.sr if self.tr == 1 else 1

    @property
    def patch_rows(self) -> int:
        return (self.rt - 1) * self.sr // self.row_step + self.tr

    def mfma(self) -> MfmaAtom:
        return mfma_atom(self.dtype, *self.atom)

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            (f"f{self.tz}x" if self.tz > 1 else "f")
            + f"{self.tr}x{self.tc}s{self.sr}x{self.sc}",
            f"t{self.nc}x{self.tile_n}",
            f"k{self.rt}x{self.ct}",
            f"w{self.warp_m}x{self.warp_n}",
            f"a{self.atom[0]}",
            f"pg{self.ahead}",
            flags={
                "z": self.depth,
                "sp": self.split,
                "xl": self.local,
                "ol": self.out,
                "bf16": self.dtype == "bf16",
            },
        )

    def view(self, p: IgwProblem) -> Dict[str, int]:
        """``p`` as images of rows: extents, and strides in elements."""
        x_pln, y_pln = p.Hi * p.Wi, p.Ho * p.Wo
        if self.depth:
            return dict(
                Dm=1, Ri=p.Di, Ro=p.Do, Li=x_pln, Lo=y_pln, x_dep=0, y_dep=0,
                x_row=x_pln, y_row=y_pln,
            )  # fmt: skip
        return dict(
            Dm=p.Do, Ri=p.Hi, Ro=p.Ho, Li=p.Wi, Lo=p.Wo,
            x_dep=p.sD * x_pln, y_dep=y_pln, x_row=p.Wi, y_row=p.Wo,
        )  # fmt: skip

    def tiles(self, p: IgwProblem) -> int:
        """K tiles of the whole reduction."""
        v = self.view(p)
        return p.N * v["Dm"] * ceil_div(v["Ro"], self.rt) * ceil_div(v["Lo"], self.ct)

    def grid(self, p: IgwProblem, pieces: int = 1) -> Tuple[int, int, int]:
        return ceil_div(p.K, self.tile_n), ceil_div(p.C * self.tz, self.nc), pieces


@lru_cache(maxsize=None)
def _strides(tr: int, tc: int, patch_rows: int, nc: int, base: int):
    # Columns repeat after eight channels.
    rows_m = min(nc, 8) * tr * tc
    groups = [
        [(q // (tr * tc), q % (tr * tc) // tc, q % tc) for q in range(g, g + 8)]
        for g in range(0, rows_m - 7, 8)
    ]
    best = None
    for sx in range(base, base + (8 if tc > 1 else 1)):
        for sr in range(tc * sx, tc * sx + 8):
            for sc in range(patch_rows * sr, patch_rows * sr + 8):
                if sc > 1.34 * patch_rows * tc * base + 1:
                    break
                hits = 0
                for g in groups:
                    hits += 8 - len({(c * sc + y * sr + x * sx) % 8 for c, y, x in g})
                if best is None or (hits, sc) < best[0]:
                    best = (hits, sc), (sc, sr, sx)
    return best[1]


def _x_strides(spec: IgwSpec) -> Tuple[int, int, int]:
    """Strides, in 16-byte columns, of a channel, an input row and a filter
    column in X's LDS tile: the smallest for which the eight lanes an LDS cycle
    serves (eight neighbouring M rows) read eight different columns of the 32
    banks, or the fewest collisions within a third more LDS."""
    return _strides(spec.tr, spec.tc, spec.patch_rows, spec.nc, spec.ct // _RUN)


def _lds_x(spec: IgwSpec) -> int:
    return spec.nc * _x_strides(spec)[0] * _RUN


def _y_stride(spec: IgwSpec) -> int:
    """Elements of a dY row in LDS: an odd number of 16-byte columns."""
    return (spec.tile_k // _RUN | 1) * _RUN


def _out_stride(spec: IgwSpec) -> int:
    """Elements of an output row in LDS: an odd number of 16-byte columns."""
    run = 4 if spec.split else 8
    return (ceil_div(spec.tile_m, run) | 1) * run


def igw_reason(spec: IgwSpec, p=None, arch: str = "gfx950") -> "str | None":
    """Why ``spec`` cannot be built, or cannot serve ``p``; None when it can."""
    why = ncdhw_arch_reason(arch)
    if why:
        return why
    if spec.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    if spec.atom not in ((32, 32, 16), (16, 16, 32)):
        return "atom must be 32x32x16 or 16x16x32"
    if not (spec.tr % 2 and spec.tc % 2) or max(spec.tr, spec.tc) > 7:
        return "odd filters up to 7x7"
    if spec.sr not in (1, 2) or spec.sc not in (1, 2):
        return "strides 1 and 2"
    if spec.depth and (spec.tc, spec.sc) != (1, 1):
        return "a depth filter has one column"
    if spec.tc > 1 and spec.rt * spec.sr <= spec.tr // 2:
        return "only a column's first tile may read the first input row"
    if spec.tz not in (1, 3) or (spec.tz > 1 and (spec.depth or spec.tc == 1)):
        return "filter planes"
    if spec.tile_n % (spec.warp_n * spec.atom[1]):
        return "tile_n does not divide into the waves' atoms"
    if spec.ct % _RUN or spec.tile_k % spec.atom[2]:
        return "the K tile must hold whole 16-byte runs and whole atoms"
    if spec.threads > 1024 or not 1 <= spec.ahead <= 4:
        return "threads or ahead"
    if spec.local and not spec.split:
        return "local needs split"
    if min(spec.nc, spec.rt, spec.ct) < 1:
        return "empty tile"
    lds = 2 * (_lds_x(spec) + spec.tile_n * _y_stride(spec))
    if spec.out:
        lds += spec.tile_n * _out_stride(spec) * (4 if spec.split else 2)
    if not ArchTarget.from_gfx(arch).fits_lds(lds):
        return "LDS too small"
    if p is None:
        return None
    filt = (p.Y, p.Z, p.X) if spec.depth else (p.Z, p.Y, p.X)
    if filt != (spec.tz, spec.tr, spec.tc):
        return "another filter"
    if p.dtype != spec.dtype:
        return "another data type"
    if spec.depth:
        if p.sH != 1 or p.sD != spec.sr:
            return "stride"
    elif (p.sH, p.sH) != (spec.sr, spec.sc) or p.sD not in (1, 2):
        return "stride"
    if min(p.N, p.C, p.K, p.Di, p.Hi, p.Wi) < 1:
        return "empty tensor"
    v = spec.view(p)
    # Only a row's first and last tile hold pixels outside it.
    last = (ceil_div(v["Lo"], spec.ct) - 1) * spec.ct
    if last and (last - 1) * spec.sc + spec.tc // 2 >= v["Li"]:
        return "a filter column leaves the row before its last tile"
    x = p.N * p.C * p.Di * p.Hi * p.Wi
    # Without filter columns X's tile keeps what follows a row, times dY's zeros. The
    # element past the end of an odd tensor (its last dword) is patched in the last row
    # only, so the row before must not reach it.
    reach = ceil_div(v["Lo"], spec.ct) * spec.ct
    if spec.tc * spec.sc == 1 and x % 2 and reach > 2 * v["Li"]:
        return "a row's tiles reach past the end of an odd tensor"
    y = p.N * p.K * p.Do * p.Ho * p.Wo
    if 2 * max(x, y, p.K * p.C * spec.tz * spec.taps) > I32_MAX - 64:
        return "a tensor exceeds the i32 buffer range"
    return None


def igw_pieces(spec: IgwSpec, p: IgwProblem, arch: str = "gfx950") -> int:
    """The pieces the engine deals the reduction to: as many per chiplet as bring it
    nearest to one workgroup per compute unit; 0 when there are too few K tiles for a
    piece per chiplet. gfx942 runs one round of workgroups, and a second one only where
    the first leaves over a third of the units idle."""
    if not spec.split:
        return 1
    gn, gm, _ = spec.grid(p)
    units, tiles = num_cus(arch) // _CHIPLETS, gn * gm
    if arch == "gfx942":
        each = units // tiles
        each += 3 * each * tiles < 2 * units
    else:
        each = max(1, (units + tiles // 2) // tiles)
    return _CHIPLETS * min(each, spec.tiles(p) // _CHIPLETS)


_DIVS = ("p_Dm", "p_rw", "p_cw", "p_P", "p_gn", "p_gt")
_INTS = (
    "A_bytes B_bytes D_bytes p_C p_K x_img x_dep x_ch x_row y_img y_dep y_ch y_row "
    "p_N p_Ri p_Ro p_Li p_Lo p_T p_Dm p_rw p_cw p_P p_gn p_gm"
).split() + [f"{d}_{s}" for d in _DIVS for s in ("mult", "shift")]


def igw_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("B", "b"), ("D", "d")] + [(n, "i32") for n in _INTS]


def igw_arg_values(spec: IgwSpec, p: IgwProblem, pieces: int = 1) -> Dict[str, int]:
    """The int kernargs of ``spec`` on ``p`` (the host mirrors this)."""
    v = spec.view(p)
    gn, gm, _ = spec.grid(p)
    x_ch, y_ch = p.Di * p.Hi * p.Wi, p.Do * p.Ho * p.Wo
    # The reads' buffer ranges end on a whole dword: the hardware drops a dword
    # that is not all in range, and with it the last element of an odd count.
    out = dict(
        A_bytes=ceil_div(p.N * p.C * x_ch, 2) * 4,
        B_bytes=ceil_div(p.N * p.K * y_ch, 2) * 4,
        D_bytes=p.K * p.C * spec.tz * spec.taps * (4 * pieces if spec.split else 2),
        p_C=p.C * spec.tz, p_K=p.K, x_img=p.C * x_ch, x_dep=v["x_dep"], x_ch=x_ch,
        x_row=v["x_row"], y_img=p.K * y_ch, y_dep=v["y_dep"], y_ch=y_ch,
        y_row=v["y_row"], p_N=p.N, p_Ri=v["Ri"], p_Ro=v["Ro"], p_Li=v["Li"], p_Lo=v["Lo"],
        p_T=spec.tiles(p), p_Dm=v["Dm"], p_rw=ceil_div(v["Ro"], spec.rt),
        p_cw=ceil_div(v["Lo"], spec.ct), p_P=pieces, p_gn=gn, p_gm=gm,
    )  # fmt: skip
    for name in _DIVS:
        mult, shift = calculate_magic_numbers(gn * gm if name == "p_gt" else out[name])
        out[name + "_mult"] = mult - (1 << 32) if mult >= 1 << 31 else mult
        out[name + "_shift"] = shift
    return out


def build_igw_ncdhw(spec: IgwSpec, *, arch: str = "gfx950") -> KernelDef:
    why = igw_reason(spec, None, arch)
    if why:
        raise ValueError(f"igw_ncdhw: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    ptr = PtrType(ty, "global")
    A = b.param("A", ptr, noalias=True, readonly=True, align=16)
    Bp = b.param("B", ptr, noalias=True, readonly=True, align=16)
    dptr = PtrType(F32, "global") if spec.split else ptr
    D = b.param("D", dptr, noalias=True, writeonly=True, align=16)
    P = {n: b.param(n, I32) for n in _INTS}
    ci = b.const_i32
    c0, c1, c2, oob = ci(0), ci(1), ci(2), ci(_OOB)
    threads, atom = spec.threads, spec.mfma()
    mma = WideKMfma(arch, atom)
    RT, CT, TR, TC, SR, SC = spec.rt, spec.ct, spec.tr, spec.tc, spec.sr, spec.sc
    TN, TK, segs = spec.tile_n, spec.tile_k, spec.ct // _RUN
    grid = WarpGrid.from_atom(
        atom, tile_m=spec.tile_m, tile_n=TN, tile_k=TK,
        warp_m=spec.warp_m, warp_n=spec.warp_n,
    ).bind(b)  # fmt: skip
    tid, lane = grid.tid, grid.lane
    tile_x, tile_y, piece = b.block_id_x(), b.block_id_y(), b.block_id_z()
    if spec.local:
        # Workgroups are dealt to the eight chiplets in turn. Slot i of a chiplet
        # is output tile i % tiles of the chiplet's piece i / tiles.
        flat = b.add(tile_x, b.mul(P["p_gn"], b.add(tile_y, b.mul(P["p_gm"], piece))))
        slot, chip = b.lshr(flat, ci(3)), b.land(flat, ci(_CHIPLETS - 1))
        q, tile = magic_divmod(
            b, slot, P["p_gt_mult"], P["p_gt_shift"], b.mul(P["p_gn"], P["p_gm"])
        )
        piece = b.add(b.mul(q, ci(_CHIPLETS)), chip)
        tile_y, tile_x = magic_divmod(
            b, tile, P["p_gn_mult"], P["p_gn_shift"], P["p_gn"]
        )
    n0, ch0 = b.mul(tile_x, ci(TN)), b.mul(tile_y, ci(spec.nc))
    ra, rb = b.buffer_rsrc(A, P["A_bytes"]), b.buffer_rsrc(Bp, P["B_bytes"])
    rd = b.buffer_rsrc(D, P["D_bytes"])

    def dm(v: Value, n: str) -> Tuple[Value, Value]:
        return magic_divmod(b, v, P[n + "_mult"], P[n + "_shift"], P[n])

    s_c, s_r, s_x = (v * _RUN for v in _x_strides(spec))
    s_y = _y_stride(spec)
    A_lds = b.smem_alloc(ty, [1, spec.nc * s_c], name_hint="X_smem")
    B_lds = b.smem_alloc(ty, [1, TN * s_y], name_hint="Y_smem")

    # ---- masks -----------------------------------------------------------------
    v4i, v8 = VectorType(I32, 4), VectorType(ty, _RUN)

    def keep(count: Value) -> List[Value]:
        """Dword masks that keep the first ``count`` elements of a run."""
        ones, half = ci(-1), ci(0xFFFF)
        out = []
        for j in range(4):
            left = b.sub(count, ci(2 * j))
            some = b.select(b.cmp_ge(left, c2), ones, half)
            out.append(b.select(b.cmp_ge(left, c1), some, c0))
        return out

    def masked(v: Value, mask: List[Value]) -> Value:
        d = b.vec_bitcast(v, v4i)
        d = [b.land(b.vec_extract(d, j), mask[j]) for j in range(4)]
        return b.vec_bitcast(b.vec_pack(d, I32), v8)

    # ---- K tile decode (uniform) -----------------------------------------------
    def tile_at(t: Value) -> Tuple[Value, ...]:
        """tile -> (live, X offset, first output row, dY offset, first pixel, batch,
        offset of the output plane's input plane)."""
        q, cw = dm(t, "p_cw")
        q, rw = dm(q, "p_rw")
        n, d = dm(q, "p_Dm") if not spec.depth else (q, c0)
        w0, r0 = b.mul(cw, ci(CT)), b.mul(rw, ci(RT))
        x = b.add(b.mul(n, P["x_img"]), b.mul(w0, ci(SC)))
        y = b.add(b.mul(n, P["y_img"]), w0)
        plane = c0
        if not spec.depth:
            plane = b.mul(d, P["x_dep"])
            x, y = b.add(x, plane), b.add(y, b.mul(d, P["y_dep"]))
        return b.cmp_lt(t, t_end), x, r0, y, w0, n, plane

    t0, _ = dm(b.mul(piece, P["p_T"]), "p_P")
    t_end, _ = dm(b.mul(b.add(piece, c1), P["p_T"]), "p_P")

    # A read is range checked per dword from its own start: when a run starts on an
    # odd element, the tensor's last element shares its dword with bytes past the
    # end and reads zero. The thread that stored its place in LDS stores it again.
    def last_of(rsrc: Value, count: Value) -> Value:
        return b.buffer_load(rsrc, b.mul(b.sub(count, c1), c2), c0, ty)

    x_last = last_of(ra, b.mul(P["p_N"], P["x_img"]))
    y_last = last_of(rb, b.mul(P["p_N"], P["y_img"]))
    t_last = b.sub(P["p_T"], b.mul(P["p_rw"], P["p_cw"]))  # the last image's tiles

    def split_index(i: Value, dims: List[int]) -> List[Value]:
        """``i`` as an index into ``dims``, the last dimension fastest."""
        out = []
        for d in reversed(dims[1:]):
            q = b.div(i, ci(d)) if d > 1 else i
            out.append(b.sub(i, b.mul(q, ci(d))) if d > 1 else c0)
            i = q
        return [i, *reversed(out)]

    def deal(dims: List[int]) -> List[List[Value]]:
        """The threads' shares of ``dims``: neighbouring lanes take neighbouring
        runs of a row, which one cache line access serves. Spare threads of the
        last round repeat a run."""
        total = 1
        for d in dims:
            total *= d
        out = []
        for e in range(ceil_div(total, threads)):
            i = b.add(tid, ci(e * threads))
            if (e + 1) * threads > total:
                i = b.mod(i, ci(total))
            out.append(split_index(i, dims))
        return out

    # ---- X loader --------------------------------------------------------------
    # With a column stride of 2 one read of 16 pixels serves two filter columns.
    pairs = ceil_div(TC, SC)
    pad_r, pad_c = TR // 2, TC // 2

    def half_up(v: Value) -> Value:  # ceil(v / 2) of a small signed value
        return b.sub(b.lshr(b.add(v, ci(1025)), c1), ci(512))

    w_last = b.mul(b.sub(P["p_cw"], c1), ci(CT))  # the last tile's first pixel

    def edges(tile) -> Tuple[Value, Value]:
        """All ones in a tile that is not a row's first, not its last."""
        return (
            b.select(b.cmp_gt(tile[4], c0), ci(-1), c0),
            b.select(b.cmp_lt(tile[4], w_last), ci(-1), c0),
        )

    TZ = spec.tz
    x_pln = b.mul(P["p_Ri"], P["x_row"]) if TZ > 1 else None

    def taken(c: Value) -> Tuple[Value, Value]:
        """X's channel and plane shift (in elements) of the tile's row group ``c``."""
        at = b.add(ch0, c)
        if TZ == 1:
            return at, c0
        ch = b.div(at, ci(TZ))
        z = b.sub(at, b.mul(ch, ci(TZ)))
        return ch, b.mul(b.sub(z, ci(TZ // 2)), x_pln)

    x_slots, x_from = [], []
    for c, pr, gx, q in deal([spec.nc, spec.patch_rows, pairs, segs]):
        at = b.add(b.mul(c, ci(s_c)), b.mul(pr, ci(s_r)))
        at = b.add(b.add(at, b.mul(gx, ci(SC * s_x))), b.mul(q, ci(_RUN)))
        # the run's first pixel in its row
        px = b.add(b.mul(q, ci(_RUN * SC)), b.sub(b.mul(gx, ci(SC)), ci(pad_c)))
        row = b.mul(pr, ci(spec.row_step))
        ch, shift = taken(c)
        x_from.append((ch, shift))
        off = b.add(b.mul(ch, P["x_ch"]), b.mul(row, P["x_row"]))
        if TZ > 1:
            off = b.add(off, shift)
        masks = []
        for s in range(min(SC, TC)) if TC > 1 else ():
            first = b.add(px, ci(s))
            # pixels up to the row's end, in its last tile
            left = b.sub(b.sub(P["p_Li"], b.mul(w_last, ci(SC))), first)
            skip = b.sub(c0, first)  # and before its start, in its first
            if SC == 2:
                left, skip = half_up(left), half_up(skip)
            masks.append(([b.xor(v, ci(-1)) for v in keep(skip)], keep(left)))
        x_slots.append((at, b.add(off, px), c, row, gx, q, masks))

    def load_x(tile) -> List[Value]:
        live, x0, r0, _y, _w, _n, plane = tile
        first = b.sub(b.mul(r0, ci(SR)), ci(pad_r))
        base = b.add(x0, b.mul(first, P["x_row"]))
        out = []
        for (_at, off, _c, pr, _gx, _q, _m), (_ch, shift) in zip(x_slots, x_from):
            ok = b.land(live, b.cmp_ult(b.add(first, pr), P["p_Ri"]))
            if TZ > 1:  # the volume's first and last planes have no neighbour
                ok = b.land(ok, b.cmp_ult(b.add(plane, shift), P["x_ch"]))
            o = b.add(off, base)
            if TC > 1:  # the tensor's first run starts left of it: head_x
                ok = b.land(ok, b.cmp_ge(o, c0))
            a = b.select(ok, b.mul(o, c2), oob)
            for s in range(SC):
                out.append(
                    b.buffer_load_vN(ra, b.add(a, ci(16 * s)) if s else a, c0, ty, _RUN)
                )
        return out

    def store_x(tile, vals: List[Value]) -> None:
        inner = edges(tile) if TC > 1 else None
        for n, (at, _off, _c, _pr, gx, _q, masks) in enumerate(x_slots):
            parts = vals[n * SC : (n + 1) * SC]
            if SC == 2:
                el = [b.vec_extract(v, j) for v in parts for j in range(_RUN)]
                parts = [b.vec_pack(el[s::2], ty) for s in range(min(SC, TC))]
            for s in reversed(range(len(parts))):
                v = parts[s]
                if TC > 1:
                    pair = zip(*masks[s])
                    v = masked(
                        v,
                        [
                            b.land(b.lor(lo, inner[0]), b.lor(hi, inner[1]))
                            for lo, hi in pair
                        ],
                    )
                to = at
                if s:  # the last pair has one column only: overwritten below
                    to = b.select(b.cmp_lt(gx, ci(pairs - 1)), b.add(at, ci(s_x)), at)
                b.smem_store_vN(A_lds, [c0, to], v, _RUN)

    zero = b.vec_extract(b.zero_vec(ty, 1), 0)
    x_head = []
    if TC > 1:
        x_head = [b.buffer_load_vN(ra, ci(16 * s), c0, ty, _RUN) for s in range(SC)]

    def head_x(t: Value, tile) -> None:
        """The runs that start left of the tensor's first pixel."""
        live, _x, r0, _y, w0, n, plane = tile
        first = b.cmp_eq(t, c0)
        if TZ > 1:  # the first plane serves several output planes
            first = b.cmp_eq(b.lor(b.lor(n, r0), w0), c0)
        with b.scf_if(b.land(live, first)):
            el = [b.vec_extract(v, j) for v in x_head for j in range(_RUN)]
            for (at, _off, _c, pr, gx, q, _m), (ch, shift) in zip(x_slots, x_from):
                own = b.land(b.cmp_eq(ch, c0), b.cmp_eq(q, c0))
                if TZ > 1:
                    own = b.land(own, b.cmp_eq(b.add(plane, shift), c0))
                own = b.land(own, b.cmp_eq(pr, ci(pad_r)))
                for g in range(ceil_div(pad_c, SC)):
                    with b.scf_if(b.land(own, b.cmp_eq(gx, ci(g)))):
                        for s in range(SC):
                            u = [SC * j + g * SC + s - pad_c for j in range(_RUN)]
                            v = b.vec_pack([zero if x < 0 else el[x] for x in u], ty)
                            b.smem_store_vN(
                                A_lds, [c0, b.add(at, ci(s * s_x))], v, _RUN
                            )

    def patch_x(t: Value, tile) -> None:
        live, _x, r0, _y, w0, n, plane = tile
        row = b.sub(b.sub(P["p_Ri"], c1), b.sub(b.mul(r0, ci(SR)), ci(pad_r)))
        col = b.sub(b.sub(P["p_Li"], c1), b.mul(w0, ci(SC)))
        if TZ == 1:
            # A depth stride may leave X's last plane out.
            held = b.add(
                b.mul(b.sub(P["p_Dm"], c1), P["x_dep"]), b.mul(P["p_Ri"], P["x_row"])
            )
            live = b.land(live, b.cmp_eq(held, P["x_ch"]))
            live = b.land(live, b.cmp_ge(t, t_last))
        else:  # the last plane serves several output planes
            live = b.land(live, b.cmp_eq(n, b.sub(P["p_N"], c1)))
            live = b.land(live, b.cmp_lt(row, ci(spec.patch_rows)))
            # a tile's last pixel, by its last filter column
            live = b.land(live, b.cmp_lt(col, ci((CT - 1) * SC + TC - pad_c)))
        with b.scf_if(live):
            for (at, _off, _c, pr, gx, q, _m), (ch, shift) in zip(x_slots, x_from):
                if TZ == 1:
                    own = b.cmp_eq(ch, b.sub(P["p_C"], c1))
                else:
                    own = b.cmp_eq(b.add(b.mul(ch, ci(TZ)), ci(TZ)), P["p_C"])
                    end = b.add(b.add(plane, shift), x_pln)
                    own = b.land(own, b.cmp_eq(end, P["x_ch"]))
                own = b.land(own, b.cmp_eq(pr, row))
                for s in range(min(SC, TC)):
                    x = b.add(b.mul(gx, ci(SC)), ci(s))
                    j = b.add(b.sub(col, x), ci(pad_c))
                    ok = b.land(own, b.cmp_lt(x, ci(TC)))
                    if SC == 2:
                        ok = b.land(ok, b.cmp_eq(b.land(j, c1), c0))
                        j = b.lshr(j, c1)  # a negative j ends up out of the run
                    j = b.sub(j, b.mul(q, ci(_RUN)))
                    with b.scf_if(b.land(ok, b.cmp_ult(j, ci(_RUN)))):
                        to = b.add(b.add(at, ci(s * s_x)), j)
                        b.smem_store_vN(A_lds, [c0, to], x_last, 1)
                        if TC * SC == 1:
                            # The other half of that dword is past the tensor's end:
                            # a zero, as an Inf or NaN there outlives dY's zeros.
                            with b.scf_if(b.cmp_lt(j, ci(_RUN - 1))):
                                b.smem_store_vN(A_lds, [c0, b.add(to, c1)], zero, 1)

    # ---- dY loader -------------------------------------------------------------
    y_slots = []
    for nn, r, q in deal([TN, RT, segs]):
        g = b.add(b.mul(r, ci(CT)), b.mul(q, ci(_RUN)))
        at = b.add(b.mul(nn, ci(s_y)), g)
        k = b.add(n0, nn)
        off = b.add(b.mul(k, P["y_ch"]), b.mul(r, P["y_row"]))
        off = b.add(off, b.mul(q, ci(_RUN)))
        mask = keep(b.sub(P["p_Lo"], b.add(w_last, b.mul(q, ci(_RUN)))))
        y_slots.append((at, off, nn, r, q, b.cmp_lt(k, P["p_K"]), mask))

    def load_y(tile) -> List[Value]:
        live, _x, r0, y0, _w0, _n, _p = tile
        base = b.add(y0, b.mul(r0, P["y_row"]))
        out = []
        for _at, off, _nn, r, _q, own, _m in y_slots:
            ok = b.land(b.land(live, own), b.cmp_lt(b.add(r0, r), P["p_Ro"]))
            a = b.select(ok, b.mul(b.add(off, base), c2), oob)
            out.append(b.buffer_load_vN(rb, a, c0, ty, _RUN))
        return out

    def store_y(tile, vals: List[Value]) -> None:
        inner = edges(tile)[1]
        for v, (at, *_rest, mask) in zip(vals, y_slots):
            mask = [b.lor(m, inner) for m in mask]
            b.smem_store_vN(B_lds, [c0, at], masked(v, mask), _RUN)

    def patch_y(t: Value, tile) -> None:
        live, _x, r0, _y, w0, _n, _p = tile
        row = b.sub(b.sub(P["p_Ro"], c1), r0)
        col = b.sub(b.sub(P["p_Lo"], c1), w0)
        with b.scf_if(b.land(live, b.cmp_ge(t, t_last))):
            for at, _off, nn, r, q, _own, _m in y_slots:
                j = b.sub(col, b.mul(q, ci(_RUN)))
                own = b.cmp_eq(b.add(n0, nn), b.sub(P["p_K"], c1))
                own = b.land(own, b.land(b.cmp_eq(r, row), b.cmp_ult(j, ci(_RUN))))
                with b.scf_if(own):
                    b.smem_store_vN(B_lds, [c0, b.add(at, j)], y_last, 1)

    # ---- MFMAs -----------------------------------------------------------------
    MM, NN = grid.mfmas_per_warp_m, grid.mfmas_per_warp_n
    dec = decode_mfma_lanes(b, atom, lane)
    wm, wn = grid.warp_m_off(b), grid.warp_n_off(b)
    per_atom = atom.k // _RUN

    def x_row_at(m: Value) -> Value:
        """LDS element of M row ``m``'s first pixel."""
        if spec.tile_m > spec.rows_m:
            m = b.smin(m, ci(spec.rows_m - 1))
        c = b.div(m, ci(spec.taps)) if spec.taps > 1 else m
        out = b.mul(c, ci(s_c))
        if spec.taps > 1:
            t = b.sub(m, b.mul(c, ci(spec.taps)))
            y = b.div(t, ci(TC)) if TC > 1 else t
            out = b.add(out, b.mul(y, ci(s_r)))
            if TC > 1:
                out = b.add(out, b.mul(b.sub(t, b.mul(y, ci(TC))), ci(s_x)))
        return out

    def seg_off(g: int) -> int:
        return g // segs * (SR // spec.row_step) * s_r + g % segs * _RUN

    # A lane's run of atom kk: the constant part, and what depends on the lane.
    parts = []
    for kk in range(TK // atom.k):
        g0 = kk * per_atom
        parts.append(
            (seg_off(g0), [seg_off(g0 + j) - seg_off(g0) for j in range(per_atom)])
        )
    lane_off = {}
    for _base, rel in parts:
        key = tuple(rel)
        if key not in lane_off:
            v = ci(rel[-1])
            for j in range(per_atom - 1):
                v = b.select(b.cmp_eq(dec.k_blk, ci(j)), ci(rel[j]), v)
            lane_off[key] = v
    m_at = [
        x_row_at(b.add(b.add(wm, dec.m_in_atom), ci(i * atom.m))) for i in range(MM)
    ]
    m_at = {key: [b.add(a, v) for a in m_at] for key, v in lane_off.items()}
    n_at = [
        b.add(b.mul(b.add(b.add(wn, dec.n_in_atom), ci(i * atom.n)), ci(s_y)),
              b.mul(dec.k_blk, ci(_RUN)))
        for i in range(NN)
    ]  # fmt: skip

    def mfma_phase(accs: List[Value]) -> List[Value]:
        accs = list(accs)
        for kk, (base, rel) in enumerate(parts):
            fa = [
                b.smem_load_vN(A_lds, c0, b.add(a, ci(base)), dtype=ty, n=_RUN)
                for a in m_at[tuple(rel)]
            ]
            fb = [
                b.smem_load_vN(B_lds, c0, b.add(a, ci(kk * atom.k)), dtype=ty, n=_RUN)
                for a in n_at
            ]
            for x in range(MM * NN):
                accs[x] = mma.emit(b, fa[x // NN], fb[x % NN], accs[x])
        return accs

    acc0 = b.zero_vec_f32(atom.c_per_lane)
    nx, ahead = MM * NN, spec.ahead
    nxv = len(x_slots) * SC

    def load(t: Value) -> List[Value]:
        tile = tile_at(t)
        return load_x(tile) + load_y(tile)

    first = [load(b.add(t0, ci(q)) if q else t0) for q in range(ahead)]
    per = len(first[0])
    names = [f"acc{i}" for i in range(nx)] + [f"pg{i}" for i in range(ahead * per)]
    init = [acc0] * nx + [v for tile in first for v in tile]
    # One phase per tile in flight: every tile keeps its registers, so no
    # pending read is moved.
    loop = b.scf_for_iter(t0, t_end, ci(ahead), list(zip(names, init)), iv_name="t")
    with loop as (t, it):
        accs, pending = list(it[:nx]), []
        for q in range(ahead):
            tq = b.add(t, ci(q)) if q else t
            vals = it[nx + q * per : nx + (q + 1) * per]
            tile = tile_at(tq)
            store_x(tile, vals[:nxv])
            store_y(tile, vals[nxv:])
            if TC > 1:
                head_x(tq, tile)
            patch_x(tq, tile)
            patch_y(tq, tile)
            b.sync_lds_only()
            pending += load(b.add(tq, ci(ahead)))
            accs = mfma_phase(accs)
            b.sync_lds_only()
        b.scf_yield(*accs, *pending)
    accs = list(loop.results)[:nx]

    # ---- output ----------------------------------------------------------------
    row_w = b.mul(P["p_C"], ci(spec.taps))
    slab = b.mul(b.mul(piece, P["p_K"]), row_w) if spec.split else c0
    m0 = b.mul(ch0, ci(spec.taps))
    size = ci(4 if spec.split else 2)
    oty = F32 if spec.split else ty
    # The dW elements this tile holds: fewer past the last input channel.
    m_end = b.smin(ci(spec.rows_m), b.sub(row_w, m0))

    def out(k: Value, m: Value, v: Value) -> None:
        """Store a run of dW elements of output channel ``k`` from tile row ``m``."""
        n = v.type.count
        k = b.add(n0, k)
        ok = b.cmp_lt(k, P["p_K"])
        off = b.add(b.add(slab, b.mul(k, row_w)), b.add(m0, m))
        whole = b.land(ok, b.cmp_le(b.add(m, ci(n)), m_end))
        b.buffer_store_vN(rd, b.select(whole, b.mul(off, size), oob), c0, v)
        part = b.land(ok, b.cmp_lt(m, m_end))
        with b.scf_if(b.land(part, b.cmp_gt(b.add(m, ci(n)), m_end))):
            for j in range(n - 1):
                here = b.cmp_lt(b.add(m, ci(j)), m_end)
                o = b.select(here, b.mul(b.add(off, ci(j)), size), oob)
                b.buffer_store_vN(rd, o, c0, b.vec_pack([b.vec_extract(v, j)], oty))

    # A lane's accumulators are runs of 4 elements of dW.
    runs = []
    for x, acc in enumerate(accs):
        if not spec.split:
            acc = (
                b.vec_trunc_f32_to_bf16(acc)
                if ty is BF16
                else b.vec_trunc_f32_to_f16(acc)
            )
        for i in range(0, atom.c_per_lane, 4):
            r, col = atom.lane_to_output(b, lane, i)
            k = b.add(wn, b.add(ci(x % NN * atom.n), col))
            m = b.add(wm, b.add(ci(x // NN * atom.m), r))
            v = b.vec_pack([b.vec_extract(acc, i + j) for j in range(4)], oty)
            runs.append((k, m, v))
    if not spec.out:
        for k, m, v in runs:
            out(k, m, v)
    else:
        s_o, run = _out_stride(spec), 4 if spec.split else 8
        O_lds = b.smem_alloc(oty, [1, TN * s_o], name_hint="W_smem")
        b.sync_lds_only()
        for k, m, v in runs:
            b.smem_store_vN(O_lds, [c0, b.add(b.mul(k, ci(s_o)), m)], v, 4)
        b.sync_lds_only()
        cols = ceil_div(spec.rows_m, run)
        for e in range(ceil_div(TN * cols, threads)):
            i = b.add(tid, ci(e * threads))
            k = b.div(i, ci(cols))
            m = b.mul(b.sub(i, b.mul(k, ci(cols))), ci(run))
            with b.scf_if(b.cmp_lt(k, ci(TN))):
                at = b.add(b.mul(k, ci(s_o)), m)
                out(k, m, b.smem_load_vN(O_lds, c0, at, dtype=oty, n=run))
    b.ret()
    return b.kernel


# ---- fold: dW = the sum of the pieces' partials --------------------------------


@dataclass(frozen=True)
class IgwFoldSpec:
    unroll: int = 8  # partials in flight
    threads: int = 256
    dtype: str = "fp16"
    ways: int = 1  # threads that share an element's partials, then add up in LDS
    name: str = "igw_fold"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name, f"u{self.unroll}", f"b{self.threads}",
            flags={f"y{self.ways}": self.ways > 1, "bf16": self.dtype == "bf16"},
        )  # fmt: skip

    def grid(self, elems: int) -> Tuple[int, int, int]:
        return ceil_div(elems, _RUN * (self.threads // self.ways)), 1, 1


def igw_fold_reason(spec: IgwFoldSpec) -> "str | None":
    """Why the fold cannot be built; None when it can."""
    if not 1 <= spec.unroll <= 32:
        return "unroll"
    if spec.ways < 1 or not 1 <= spec.threads <= 1024 or spec.threads % spec.ways:
        return "the ways must divide a workgroup of at most 1024 threads"
    return None


def igw_fold_arg_names() -> List[Tuple[str, str]]:
    return [("S", "s"), ("D", "d"), ("p_E", "i32"), ("p_P", "i32")]


def igw_fold_arg_values(p: IgwProblem, pieces: int) -> Dict[str, int]:
    return dict(p_E=p.K * p.C * p.Z * p.Y * p.X, p_P=pieces)


def build_igw_fold(spec: IgwFoldSpec, *, arch: str = "gfx950") -> KernelDef:
    """``D[e] = sum(S[p][e] for p in range(P))``, fp32 partials to 16 bits. With
    ``ways`` > 1 as many threads each read every ``ways``-th partial of an element and
    the first one adds up their sums, through LDS."""
    why = igw_fold_reason(spec)
    if why:
        raise ValueError(f"igw_fold: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    S = b.param("S", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(ty, "global"), noalias=True, writeonly=True, align=16)
    E, PP = b.param("p_E", I32), b.param("p_P", I32)
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    ci = b.const_i32
    c0, oob = ci(0), ci(_OOB)
    tid = b.thread_id_x()
    runs, way, slot = spec.threads // spec.ways, c0, tid
    if spec.ways > 1:
        way = b.div(tid, ci(runs))
        slot = b.sub(tid, b.mul(way, ci(runs)))
    e = b.mul(b.add(b.mul(b.block_id_x(), ci(runs)), slot), ci(_RUN))
    rs = b.buffer_rsrc(S, b.mul(b.mul(E, PP), ci(4)))
    rd = b.buffer_rsrc(D, b.mul(E, ci(2)))
    own = b.cmp_lt(e, E)
    zero = b.zero_vec_f32(4)
    # Past the end of a slab a read returns the next slab's elements, or zeros:
    # the store drops those lanes.
    loop = b.scf_for_iter(
        c0, PP, ci(spec.unroll * spec.ways), [("lo", zero), ("hi", zero)], iv_name="p"
    )
    with loop as (p, (lo, hi)):
        got = []
        for u in range(spec.unroll):
            q = b.add(p, ci(u * spec.ways))
            if spec.ways > 1:
                q = b.add(q, way)
            ok = b.land(own, b.cmp_lt(q, PP))
            o = b.select(ok, b.mul(b.add(b.mul(q, E), e), ci(4)), oob)
            got.append((
                b.buffer_load_vN(rs, o, c0, F32, 4),
                b.buffer_load_vN(rs, b.add(o, ci(16)), c0, F32, 4),
            ))  # fmt: skip
        for a, c in got:
            lo, hi = b.fadd(lo, a), b.fadd(hi, c)
        b.scf_yield(lo, hi)
    sums = list(loop.results)[:2]
    if spec.ways > 1:
        lds = b.smem_alloc(F32, [1, spec.threads * _RUN], name_hint="sum_smem")
        at = b.mul(tid, ci(_RUN))
        for i, v in enumerate(sums):
            b.smem_store_vN(lds, [c0, b.add(at, ci(4 * i))], v, 4)
        b.sync_lds_only()
        own = b.land(own, b.cmp_eq(way, c0))
        for w in range(1, spec.ways):
            there = [b.add(at, ci(w * runs * _RUN + 4 * i)) for i in range(2)]
            sums = [
                b.fadd(v, b.smem_load_vN(lds, c0, i, dtype=F32, n=4))
                for i, v in zip(there, sums)
            ]
    parts = []
    for v in sums:
        parts.append(
            b.vec_trunc_f32_to_bf16(v) if ty is BF16 else b.vec_trunc_f32_to_f16(v)
        )
    v = b.vec_concat(*parts)
    whole = b.cmp_le(b.add(e, ci(_RUN)), E)
    if spec.ways > 1:
        whole = b.land(whole, own)
    b.buffer_store_vN(rd, b.select(whole, b.mul(e, ci(2)), oob), c0, v)
    part = b.land(own, b.cmp_gt(b.add(e, ci(_RUN)), E))
    with b.scf_if(part):
        for j in range(_RUN - 1):
            o = b.add(e, ci(j))
            o = b.select(b.cmp_lt(o, E), b.mul(o, ci(2)), oob)
            b.buffer_store_vN(rd, o, c0, b.vec_pack([b.vec_extract(v, j)], ty))
    b.ret()
    return b.kernel
