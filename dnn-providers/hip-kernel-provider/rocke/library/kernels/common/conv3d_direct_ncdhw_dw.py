# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCDHW depthwise 3-D direct convolution (gfx950, VALU, fp16 / bf16).

The 3-D sibling of :mod:`kernels.common.conv_direct_nchw_dw_fwd` and
:mod:`kernels.common.conv_direct_nchw_dw_bwd` (``groups == C``, one input and
one output channel per group): every ``(n, c)`` volume of X and Y is
contiguous, so the convolution is a 3-D stencil per volume. All three
directions run as one launch on the tensors as the graph holds them: X / dX
``[N][C][D][H][W]``, W / dW ``[C][1][KD][KH][KW]``, Y / dY
``[N][C][Do][Ho][Wo]``. No layout copy, no workspace, no atomics.

* **fwd / dgrad**: a workgroup owns ``planes`` consecutive ``(n, c)`` volumes
  and one ``tile_d x tile_h x tile_w`` output tile of each; it stages the input
  window of the tile in LDS (fp32, element-masked loads: anything outside the
  image reads zero, so any extent and padding is taken) and each thread computes
  ``deps x rows x vec`` outputs, which share the window rows they read across
  depth and height. The dgrad gathers: the taps ``k`` with ``(i + PAD - k) % S
  == 0`` of an output are build-time constants because the tile and the thread's
  block are multiples of the stride.
* **wgrad**: ``dW[c, k] = sum dY[n, c, o] X[n, c, o S - PAD + k]``. A workgroup
  owns one channel (``split_z``: one channel and one depth tap ``kz``) and loops
  over its work units, a unit being one dY tile of ``planes`` consecutive
  images. Each thread accumulates every tap in fp32; the workgroup then reduces
  its threads (ds_swizzle butterfly, half waves through LDS) and stores its dW
  entries in the storage type. The result is bitwise deterministic.

Kernargs: :data:`ARG_NAMES`. Batch, channels and extents are runtime; filter,
stride and padding are baked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Tuple

from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.helpers.spec import ceil_div, kernel_name_join

from kernels.common.conv_direct_grouped import _scalar_load, _scalar_store
from kernels.common.conv_direct_nchw_common import (
    DTYPES,
    OOB_BASE,
    launch_arch_reason,
)

_V = 4  # fp32 elements of one 16-byte LDS read
_MAX_ACC = 64
_MAX_TAPS = 64

DIRECTIONS = ("fwd", "dgrad", "wgrad")

#: The kernarg block, in order: A, B, D are X, W, Y (fwd), dY, W, dX (dgrad)
#: and dY, X, dW (wgrad); D is stored whole.
ARG_NAMES: Tuple[str, ...] = (
    "A",
    "B",
    "D",
    "A_bytes",
    "B_bytes",
    "D_bytes",
    "p_N",
    "p_C",
    "p_Di",
    "p_Hi",
    "p_Wi",
    "p_Do",
    "p_Ho",
    "p_Wo",
)


@dataclass(frozen=True)
class Conv3dDwProblem:
    """A depthwise 3-D problem; extents are X's (the forward input)."""

    N: int
    C: int
    D: int
    H: int
    W: int
    filt: Tuple[int, int, int] = (3, 3, 3)
    stride: Tuple[int, int, int] = (1, 1, 1)
    pad: Tuple[int, int, int] = (1, 1, 1)
    dtype: str = "fp16"

    @property
    def in_dhw(self) -> Tuple[int, int, int]:
        return self.D, self.H, self.W

    @property
    def out_dhw(self) -> Tuple[int, int, int]:
        return tuple(
            (i + 2 * p - k) // s + 1
            for i, p, k, s in zip(self.in_dhw, self.pad, self.filt, self.stride)
        )


@dataclass(frozen=True)
class _Axis:
    """Window index math of one spatial axis: a tile of ``tile`` outputs, ``rep``
    per thread, of a ``k``-tap filter with stride ``s`` and padding ``p``."""

    tile: int
    rep: int
    k: int
    s: int
    p: int
    gather: bool  # dgrad

    @property
    def y0(self) -> int:
        """Window start relative to ``o0 * s`` (gather: ``o0 / s``)."""
        return -((self.k - 1 - self.p) // self.s) if self.gather else -self.p

    @property
    def base_step(self) -> int:
        """Window start per tile index."""
        return self.tile // self.s if self.gather else self.tile * self.s

    def _extent(self, n: int) -> int:
        if self.gather:
            return (n - 1 + self.p) // self.s - self.y0 + 1
        return (n - 1) * self.s + self.k

    @property
    def win(self) -> int:
        return self._extent(self.tile)

    @property
    def span(self) -> int:
        """Window extent one thread reads."""
        return self._extent(self.rep)

    @property
    def step(self) -> int:
        """Window distance between neighbouring threads."""
        return self.rep // self.s if self.gather else self.rep * self.s

    def pos(self, j: int, t: int):
        """Window position (relative to the thread) tap ``t`` of output ``j``
        reads; None when the tap is not in the output's stride phase."""
        if not self.gather:
            return j * self.s + t
        q = j + self.p - t
        return q // self.s - self.y0 if q % self.s == 0 else None

    def taps_at(self, j: int, w: int) -> List[int]:
        return [t for t in range(self.k) if self.pos(j, t) == w]


@dataclass(frozen=True)
class DirectNcdhwDwSpec:
    """One native-NCDHW depthwise configuration (see the module docstring)."""

    problem: Conv3dDwProblem
    direction: str = "fwd"
    tile_d: int = 4
    tile_h: int = 16
    tile_w: int = 32
    deps: int = 1
    rows: int = 2
    vec: int = 4
    planes: int = 1
    #: wgrad: one workgroup per (channel, depth tap) instead of per channel.
    split_z: bool = False
    #: wgrad: issue the next unit's global loads before computing the current
    #: one (registers), store them to LDS after the compute.
    prefetch: bool = False
    wave_size: int = 64
    name: str = field(default="conv3d_direct_ncdhw_dw")

    @property
    def dgrad(self) -> bool:
        return self.direction == "dgrad"

    @property
    def axes(self) -> Tuple[_Axis, _Axis, _Axis]:
        p = self.problem
        k = p.filt
        if self.split_z:
            k = (1,) + k[1:]
        return tuple(
            _Axis(t, r, kk, s, pp, self.dgrad)
            for t, r, kk, s, pp in zip(
                (self.tile_d, self.tile_h, self.tile_w),
                (self.deps, self.rows, self.vec),
                k,
                p.stride,
                p.pad,
            )
        )

    @property
    def taps(self) -> int:
        z, y, x = self.axes
        return z.k * y.k * x.k

    @property
    def threads_dhw(self) -> Tuple[int, int, int]:
        return tuple(a.tile // a.rep for a in self.axes)

    @property
    def threads_per_volume(self) -> int:
        d, h, w = self.threads_dhw
        return d * h * w

    @property
    def threads_per_block(self) -> int:
        return self.planes * self.threads_per_volume

    @property
    def n_waves(self) -> int:
        return self.threads_per_block // self.wave_size

    @property
    def win_z_step(self) -> int:
        """Image planes between two staged ones (``split_z`` skips the planes its
        depth tap does not read)."""
        return self.problem.stride[0] if self.split_z else 1

    @property
    def win(self) -> Tuple[int, int, int]:
        z, y, x = self.axes
        return (self.tile_d if self.split_z else z.win), y.win, x.win

    @property
    def z_step(self) -> int:
        return self.deps if self.split_z else self.axes[0].step

    @property
    def z_span(self) -> int:
        return self.deps if self.split_z else self.axes[0].span

    def z_taps_at(self, j: int, w: int) -> List[int]:
        if self.split_z:
            return [0] if j == w else []
        return self.axes[0].taps_at(j, w)

    @property
    def seg_reads(self) -> int:
        return ceil_div(self.axes[2].span, _V)

    @property
    def row_stride(self) -> int:
        return _row_stride(self)

    @property
    def lds_x_elems(self) -> int:
        d, h, _ = self.win
        return self.planes * d * h * self.row_stride + _V

    @property
    def w_stride(self) -> int:
        return ceil_div(self.taps, _V) * _V

    @property
    def lds_w_elems(self) -> int:
        """Taps per volume (wgrad: the half waves' partial sums)."""
        if self.direction == "wgrad":
            return 2 * self.n_waves * self.taps
        return self.planes * self.w_stride + _V

    @property
    def lds_bytes(self) -> int:
        return 4 * (self.lds_x_elems + self.lds_w_elems)

    def grid(self) -> Tuple[int, int, int]:
        p = self.problem
        if self.direction == "wgrad":
            return (p.C, p.filt[0] if self.split_z else 1, 1)
        out = p.in_dhw if self.dgrad else p.out_dhw
        n = ceil_div(p.N * p.C, self.planes)
        for e, a in zip(out, self.axes):
            n *= ceil_div(e, a.tile)
        return (n, 1, 1)

    def kernel_name(self) -> str:
        p = self.problem

        def j(v):
            return "x".join(str(i) for i in v)

        return kernel_name_join(
            f"{self.name}_{self.direction}",
            f"f{j(p.filt)}s{j(p.stride)}p{j(p.pad)}",
            f"t{self.tile_d}x{self.tile_h}x{self.tile_w}",
            f"d{self.deps}r{self.rows}v{self.vec}",
            f"pl{self.planes}",
            "sz" if self.split_z else "",
            "pf" if self.prefetch else "",
            "bf16" if p.dtype == "bf16" else "",
        )

    def validate(self) -> None:
        p = self.problem
        if self.direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {self.direction!r}")
        if p.dtype not in DTYPES:
            raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
        if any(s not in (1, 2) for s in p.stride):
            raise ValueError(f"stride {p.stride} not supported (1 or 2)")
        if any(not 0 <= pp < k for pp, k in zip(p.pad, p.filt)):
            raise ValueError("padding must be in [0, filter)")
        if min(p.N, p.C, *p.in_dhw, *p.out_dhw) < 1:
            raise ValueError("empty tensor")
        if self.split_z and self.direction != "wgrad":
            raise ValueError("split_z is a wgrad knob")
        if self.prefetch and self.direction != "wgrad":
            raise ValueError("prefetch is a wgrad knob")
        if min(self.tile_d, self.tile_h, self.tile_w, self.planes) < 1:
            raise ValueError("tiles and planes must be >= 1")
        if self.deps not in (1, 2, 4) or self.rows not in (1, 2, 4):
            raise ValueError("deps and rows must be 1, 2 or 4")
        if self.vec not in (4, 8):
            raise ValueError("vec must be 4 or 8")
        for a in self.axes:
            if a.tile % a.rep:
                raise ValueError("a tile must be a multiple of the thread's block")
            if self.dgrad and a.rep % a.s:
                raise ValueError("a dgrad thread's block must be a multiple of stride")
        if self.axes[2].step % _V:
            raise ValueError("the thread column step must be whole 16-byte LDS reads")
        if self.threads_per_block % self.wave_size or self.wave_size != 64:
            raise ValueError("threads per block must be whole wave64 waves")
        if self.threads_per_block > 1024:
            raise ValueError("too many threads")
        if self.deps * self.rows * self.vec > _MAX_ACC or self.taps > _MAX_TAPS:
            raise ValueError("too many accumulators or taps")
        vol = p.N * p.C
        for d, h, w in (p.in_dhw, p.out_dhw):
            if 2 * vol * d * h * w > OOB_BASE:
                raise ValueError("tensors must fit below the masked-access offset")


def is_valid_direct_ncdhw_dw_spec(spec: DirectNcdhwDwSpec, arch: str = "gfx950"):
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
        spec.validate()
        why = launch_arch_reason(
            target, spec.wave_size, spec.threads_per_block, spec.lds_bytes
        )
        if why:
            return False, why
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


def _read_ways(spec: DirectNcdhwDwSpec, rs: int) -> int:
    """Worst bank-conflict degree of the first 16-byte window read at row stride
    ``rs`` (16-lane phases, addresses that agree modulo 256 bytes conflict)."""
    wd, wh, _ = spec.win
    _, ay, ax = spec.axes
    _, th, tw = spec.threads_dhw
    phases: Dict[Tuple[int, int], set] = {}
    for tid in range(spec.threads_per_block):
        pl, rem = divmod(tid, spec.threads_per_volume)
        tz, rem = divmod(rem, th * tw)
        ty, tx = divmod(rem, tw)
        row = (pl * wd + tz * spec.z_step) * wh + ty * ay.step
        addr = 4 * (row * rs + tx * ax.step)
        phases.setdefault((tid // 16, addr % 256), set()).add(addr)
    return max(len(v) for v in phases.values())


@lru_cache(maxsize=None)
def _row_stride(spec: DirectNcdhwDwSpec) -> int:
    ax = spec.axes[2]
    last = (spec.threads_dhw[2] - 1) * ax.step
    base = max(last + _V * spec.seg_reads, ceil_div(spec.win[2], _V) * _V)
    return min((_read_ways(spec, rs), rs) for rs in range(base, base + 64, _V))[1]


def _params(b: IRBuilder, dtype: str) -> Dict[str, Value]:
    io = PtrType({"fp16": F16, "bf16": BF16}[dtype], "global")
    out: Dict[str, Value] = {}
    for name in ARG_NAMES:
        if name in ("A", "B"):
            out[name] = b.param(name, io, noalias=True, readonly=True, align=2)
        elif name == "D":
            out[name] = b.param(name, io, noalias=True, writeonly=True, align=2)
        else:
            out[name] = b.param(name, I32)
    return out


def build_direct_conv3d_ncdhw_dw(
    spec: DirectNcdhwDwSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCDHW depthwise kernel."""
    ok, why = is_valid_direct_ncdhw_dw_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNcdhwDwSpec for {arch}: {why}")
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block
    params = _params(b, spec.problem.dtype)
    _Body(b, spec, params).build()
    return b.kernel


class _Body:
    def __init__(self, b: IRBuilder, spec: DirectNcdhwDwSpec, params) -> None:
        self.b, self.s, self.p = b, spec, params
        self.dtype = spec.problem.dtype
        self.c0, self.eb, self.oob = self.k(0), self.k(2), self.k(OOB_BASE)
        self.a = b.buffer_rsrc(params["A"], params["A_bytes"])
        self.bb = b.buffer_rsrc(params["B"], params["B_bytes"])
        self.d = b.buffer_rsrc(params["D"], params["D_bytes"])
        self.i_dhw = [params[n] for n in ("p_Di", "p_Hi", "p_Wi")]
        self.o_dhw = [params[n] for n in ("p_Do", "p_Ho", "p_Wo")]
        self.x_lds = b.smem_alloc(F32, [1, spec.lds_x_elems], name_hint="lds_x")
        self.w_lds = b.smem_alloc(F32, [1, spec.lds_w_elems], name_hint="lds_w")
        self.tid = b.thread_id_x()
        # Thread -> (volume, block of the tile).
        rem = b.mod(self.tid, self.k(spec.threads_per_volume))
        self.tp = b.div(self.tid, self.k(spec.threads_per_volume))
        _, th, tw = spec.threads_dhw
        self.tz = b.div(rem, self.k(th * tw))
        rem = b.mod(rem, self.k(th * tw))
        self.ty = b.div(rem, self.k(tw))
        self.tx = b.mod(rem, self.k(tw))

    def k(self, v: int) -> Value:
        return self.b.const_i32(v)

    def n_tiles(self, extent: Value, tile: int) -> Value:
        return self.b.div(self.b.add(extent, self.k(tile - 1)), self.k(tile))

    def masked_off(self, ok: Value, elem: Value) -> Value:
        return self.b.select(ok, self.b.mul(elem, self.eb), self.oob)

    def in_range(self, v: Value, hi: Value) -> Value:
        return self.b.land(self.b.cmp_ge(v, self.c0), self.b.cmp_lt(v, hi))

    def stage(self, rsrc: Value, org, ext, volume) -> None:
        """The window ``win`` from the image position ``org`` of every volume into
        LDS; ``volume(j)`` gives a volume's index and whether it exists."""
        b, s, k = self.b, self.s, self.k
        wd, wh, ww = s.win
        T, rs = s.threads_per_block, s.row_stride
        rows = s.planes * wd * wh
        tasks = rows * ww
        dump = k(s.lds_x_elems - _V)
        for i in range(ceil_div(tasks, T)):
            e = b.add(self.tid, k(i * T)) if i else self.tid
            row = b.div(e, k(ww))
            x = b.sub(e, b.mul(row, k(ww)))
            pz = b.div(row, k(wh))
            y = b.sub(row, b.mul(pz, k(wh)))
            pj = b.div(pz, k(wd))
            z = b.sub(pz, b.mul(pj, k(wd)))
            g, ok = volume(pj)
            iz = b.add(org[0], b.mul(z, k(s.win_z_step)))
            iy, ix = b.add(org[1], y), b.add(org[2], x)
            for v, hi in zip((iz, iy, ix), ext):
                ok = b.land(ok, self.in_range(v, hi))
            idx = b.add(b.mul(row, k(rs)), x)
            if (i + 1) * T > tasks:
                live = b.cmp_lt(e, k(tasks))
                ok = b.land(ok, live)
                idx = b.select(live, idx, dump)
            elem = b.add(b.mul(b.add(b.mul(g, ext[0]), iz), ext[1]), iy)
            elem = b.add(b.mul(elem, ext[2]), ix)
            v = _scalar_load(b, self.dtype, rsrc, self.masked_off(ok, elem), self.c0)
            b.smem_store_vN(self.x_lds, [self.c0, idx], b.cast_to_f32(v), 1)

    def stage_loads(self, rsrc: Value, org, ext, volume):
        """The loads of :meth:`stage` without the LDS stores: ``(idx, value)``."""
        b, s, k = self.b, self.s, self.k
        wd, wh, ww = s.win
        T, rs = s.threads_per_block, s.row_stride
        rows = s.planes * wd * wh
        tasks = rows * ww
        dump = k(s.lds_x_elems - _V)
        out = []
        for i in range(ceil_div(tasks, T)):
            e = b.add(self.tid, k(i * T)) if i else self.tid
            row = b.div(e, k(ww))
            x = b.sub(e, b.mul(row, k(ww)))
            pz = b.div(row, k(wh))
            y = b.sub(row, b.mul(pz, k(wh)))
            pj = b.div(pz, k(wd))
            z = b.sub(pz, b.mul(pj, k(wd)))
            g, ok = volume(pj)
            iz = b.add(org[0], b.mul(z, k(s.win_z_step)))
            iy, ix = b.add(org[1], y), b.add(org[2], x)
            for v, hi in zip((iz, iy, ix), ext):
                ok = b.land(ok, self.in_range(v, hi))
            idx = b.add(b.mul(row, k(rs)), x)
            if (i + 1) * T > tasks:
                live = b.cmp_lt(e, k(tasks))
                ok = b.land(ok, live)
                idx = b.select(live, idx, dump)
            elem = b.add(b.mul(b.add(b.mul(g, ext[0]), iz), ext[1]), iy)
            elem = b.add(b.mul(elem, ext[2]), ix)
            v = _scalar_load(b, self.dtype, rsrc, self.masked_off(ok, elem), self.c0)
            out.append((idx, v))
        return out

    def stage_stores(self, loaded) -> None:
        for idx, v in loaded:
            self.b.smem_store_vN(self.x_lds, [self.c0, idx], self.b.cast_to_f32(v), 1)

    def thread_base(self) -> Value:
        """LDS element of the first window value the thread reads."""
        b, s, k = self.b, self.s, self.k
        wd, wh, _ = s.win
        _, ay, ax = s.axes
        z = b.add(b.mul(self.tp, k(wd)), b.mul(self.tz, k(s.z_step)))
        row = b.add(b.mul(z, k(wh)), b.mul(self.ty, k(ay.step)))
        return b.add(b.mul(row, k(s.row_stride)), b.mul(self.tx, k(ax.step)))

    def read(self, lds: Value, idx: Value, reads: int) -> List[Value]:
        out: List[Value] = []
        for t in range(reads):
            v = self.b.smem_load_vN(
                lds, self.c0, self.b.add(idx, self.k(t * _V)), dtype=F32, n=_V
            )
            out += [self.b.vec_extract(v, q) for q in range(_V)]
        return out

    def window_rows(self, base: Value):
        """``(lz, ly, values)`` of every window row the thread reads."""
        s = self.s
        wh = s.win[1]
        for lz in range(s.z_span):
            for ly in range(s.axes[1].span):
                off = self.k((lz * wh + ly) * s.row_stride)
                yield lz, ly, self.read(self.x_lds, self.b.add(base, off), s.seg_reads)

    def outputs(self, org, ext, vol: Value, vok: Value):
        """``(iz, iy, ix, byte offset)`` of the thread's outputs, masked."""
        b, s, k = self.b, self.s, self.k
        t0 = [
            b.add(o, b.mul(t, k(a.rep)))
            for o, t, a in zip(org, (self.tz, self.ty, self.tx), s.axes)
        ]
        xs = [b.add(t0[2], k(j)) for j in range(s.vec)]
        xok = [b.cmp_lt(x, ext[2]) for x in xs]
        for i in range(s.deps):
            z = b.add(t0[0], k(i))
            zok = b.land(vok, b.cmp_lt(z, ext[0]))
            zbase = b.mul(b.add(b.mul(vol, ext[0]), z), ext[1])
            for j in range(s.rows):
                y = b.add(t0[1], k(j))
                yok = b.land(zok, b.cmp_lt(y, ext[1]))
                row = b.mul(b.add(zbase, y), ext[2])
                for q in range(s.vec):
                    ok = b.land(yok, xok[q])
                    yield i, j, q, self.masked_off(ok, b.add(row, xs[q]))

    def tile_origin(self, tiles):
        """Output origin and window origin of a tile."""
        b, s, k = self.b, self.s, self.k
        org = [b.mul(t, k(a.tile)) for t, a in zip(tiles, s.axes)]
        win = [b.add(b.mul(t, k(a.base_step)), k(a.y0)) for t, a in zip(tiles, s.axes)]
        return org, win

    def split_tiles(self, idx: Value, ext):
        """``idx`` -> (outer index, [tile z, y, x]), x fastest."""
        b = self.b
        tiles = []
        for e, a in reversed(list(zip(ext, self.s.axes))):
            n = self.n_tiles(e, a.tile)
            tiles.insert(0, b.mod(idx, n))
            idx = b.div(idx, n)
        return idx, tiles

    def build(self) -> None:
        if self.s.direction == "wgrad":
            self.build_wgrad()
        else:
            self.build_window()

    def build_window(self) -> None:
        b, s, k = self.b, self.s, self.k
        P, KK, WS, T = s.planes, s.taps, s.w_stride, s.threads_per_block
        i_ext, o_ext = (self.o_dhw, self.i_dhw) if s.dgrad else (self.i_dhw, self.o_dhw)
        C = self.p["p_C"]
        NC = b.mul(self.p["p_N"], C)
        pg, tiles = self.split_tiles(b.block_id_x(), o_ext)
        org, win = self.tile_origin(tiles)
        g0 = b.mul(pg, k(P))

        w_dump = k(s.lds_w_elems - _V)
        for i in range(ceil_div(P * WS, T)):
            e = b.add(self.tid, k(i * T)) if i else self.tid
            pw = b.div(e, k(WS))
            tap = b.mod(e, k(WS))
            g = b.add(g0, pw)
            live = b.cmp_lt(e, k(P * WS))
            ok = b.land(live, b.land(b.cmp_lt(tap, k(KK)), b.cmp_lt(g, NC)))
            elem = b.add(b.mul(b.mod(g, C), k(KK)), tap)
            v = _scalar_load(b, self.dtype, self.bb, self.masked_off(ok, elem), self.c0)
            idx = b.select(live, e, w_dump)
            b.smem_store_vN(self.w_lds, [self.c0, idx], b.cast_to_f32(v), 1)

        def volume(pj: Value):
            g = b.add(g0, pj)
            return g, b.cmp_lt(g, NC)

        self.stage(self.a, win, i_ext, volume)
        b.sync()

        w = self.read(self.w_lds, b.mul(self.tp, k(WS)), WS // _V)
        _, ay, ax = s.axes
        zero = b.const_f32(0.0)
        acc = {
            (i, j, q): zero
            for i in range(s.deps)
            for j in range(s.rows)
            for q in range(s.vec)
        }
        for lz, ly, seg in self.window_rows(self.thread_base()):
            for i in range(s.deps):
                for tz in s.z_taps_at(i, lz):
                    for j in range(s.rows):
                        for ty in ay.taps_at(j, ly):
                            for q in range(s.vec):
                                v = acc[i, j, q]
                                for tx in range(ax.k):
                                    pos = ax.pos(q, tx)
                                    if pos is None:
                                        continue
                                    tap = (tz * ay.k + ty) * ax.k + tx
                                    v = b.fma(w[tap], seg[pos], v)
                                acc[i, j, q] = v
        g = b.add(g0, self.tp)
        for i, j, q, off in self.outputs(org, o_ext, g, b.cmp_lt(g, NC)):
            _scalar_store(b, self.dtype, self.d, off, self.c0, acc[i, j, q])

    def build_wgrad(self) -> None:
        b, s, k = self.b, self.s, self.k
        P, KK, T = s.planes, s.taps, s.threads_per_block
        _, ay, ax = s.axes
        N, C = self.p["p_N"], self.p["p_C"]
        c = b.block_id_x()
        kz = b.block_id_y() if s.split_z else None
        n_units = self.n_tiles(N, P)
        for e, a in zip(self.o_dhw, s.axes):
            n_units = b.mul(n_units, self.n_tiles(e, a.tile))
        base = self.thread_base()
        zero = b.const_f32(0.0)

        def unit(u: Value):
            """Window origin, dY offsets and volume of work unit ``u``."""
            ng, tiles = self.split_tiles(u, self.o_dhw)
            org, win = self.tile_origin(tiles)
            if kz is not None:
                win[0] = b.add(win[0], kz)
            n0 = b.mul(ng, k(P))

            def volume(pj: Value):
                n = b.add(n0, pj)
                return b.add(b.mul(n, C), c), b.cmp_lt(n, N)

            return org, win, volume

        def dy_loads(org, volume):
            g, gok = volume(self.tp)
            return {
                (i, j, q): b.cast_to_f32(
                    _scalar_load(b, self.dtype, self.a, off, self.c0)
                )
                for i, j, q, off in self.outputs(org, self.o_dhw, g, gok)
            }

        def compute(acc, dy):
            for lz, ly, seg in self.window_rows(base):
                for i in range(s.deps):
                    for tz in s.z_taps_at(i, lz):
                        for j in range(s.rows):
                            for ty in ay.taps_at(j, ly):
                                for tx in range(ax.k):
                                    t = (tz * ay.k + ty) * ax.k + tx
                                    v = acc[t]
                                    for q in range(s.vec):
                                        v = b.fma(dy[i, j, q], seg[ax.pos(q, tx)], v)
                                    acc[t] = v

        if s.prefetch:
            org0, win0, vol0 = unit(self.c0)
            self.stage(self.bb, win0, self.i_dhw, vol0)
            dy0 = dy_loads(org0, vol0)
            b.sync()
            dkeys = list(dy0)
            loop = b.scf_for_iter(
                self.c0,
                n_units,
                k(1),
                [(f"dwa{t}", zero) for t in range(KK)]
                + [(f"dwy{n}", dy0[key]) for n, key in enumerate(dkeys)],
                iv_name="dwu",
                elide_trailing_barrier=False,
            )
            with loop as (u, state):
                acc = list(state[:KK])
                dy = {key: state[KK + n] for n, key in enumerate(dkeys)}
                # The next unit's loads are in flight during the compute; past
                # the last unit its volume index is out of range (masked).
                org1, win1, vol1 = unit(b.add(u, k(1)))
                nxt = self.stage_loads(self.bb, win1, self.i_dhw, vol1)
                dy1 = dy_loads(org1, vol1)
                compute(acc, dy)
                b.sync()
                self.stage_stores(nxt)
                b.sync()
                b.scf_yield(*acc, *[dy1[key] for key in dkeys])
            acc = list(loop.results[:KK])
        else:
            loop = b.scf_for_iter(
                self.c0,
                n_units,
                k(1),
                [(f"dwa{t}", zero) for t in range(KK)],
                iv_name="dwu",
                elide_trailing_barrier=False,
            )
            with loop as (u, acc_in):
                acc = list(acc_in)
                org, win, volume = unit(u)
                # The previous unit's window reads are done before it is replaced.
                b.sync()
                self.stage(self.bb, win, self.i_dhw, volume)
                dy = dy_loads(org, volume)
                b.sync()
                compute(acc, dy)
                b.scf_yield(*acc)
            acc = list(loop.results)

        # ---- reduce the workgroup's threads, store dW in the storage type -----
        for m in (1, 2, 4, 8, 16):
            acc = [b.fadd(a, b.warp_shuffle_xor(a, m)) for a in acc]
        half = b.div(self.tid, k(32))
        with b.scf_if(b.cmp_eq(b.mod(self.tid, k(32)), self.c0)):
            r_base = b.mul(half, k(KK))
            for t in range(KK):
                b.smem_store_vN(self.w_lds, [self.c0, b.add(r_base, k(t))], acc[t], 1)
        b.sync()
        slot = b.mul(c, k(s.problem.filt[0]))
        if kz is not None:
            slot = b.add(slot, kz)
        slot = b.mul(slot, k(ay.k * ax.k))
        for t0 in range(0, KK, T):
            tap = b.add(self.tid, k(t0))
            with b.scf_if(b.cmp_lt(tap, k(KK))):
                tot = None
                for h in range(2 * s.n_waves):
                    v = b.smem_load_vN(
                        self.w_lds, self.c0, b.add(tap, k(h * KK)), dtype=F32, n=1
                    )
                    v = b.vec_extract(v, 0)
                    tot = v if tot is None else b.fadd(tot, v)
                off = b.mul(b.add(slot, tap), self.eb)
                _scalar_store(b, self.dtype, self.d, off, self.c0, tot)


__all__ = [
    "ARG_NAMES",
    "Conv3dDwProblem",
    "DIRECTIONS",
    "DirectNcdhwDwSpec",
    "build_direct_conv3d_ncdhw_dw",
    "is_valid_direct_ncdhw_dw_spec",
]
