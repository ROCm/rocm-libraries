# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW depthwise forward (``direct_nchw_dw_fwd``): host checks.

CPU only. Besides validation, the AOT grid, selection and shape invariance,
the builder is executed op by op on a numpy model of one workgroup (every
lane at once; the IR is straight-line with one barrier) with the buffer
resources' out-of-bounds rule, and the result is compared with a reference
depthwise convolution. This checks the kernel's own index math -- staging
segments, LDS layout and dump slots, tap staging, masked epilogue -- on odd
extents, per-axis padding, stride 2 and partial plane groups. GPU runs live in
the harness, not here.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from kernels.common import conv_direct_nchw_dw_fwd as dw
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DW_FWD,
    DIRECT_NCHW_FWD,
    PER_AXIS_PAD_VARIANTS,
    direct_spec_for_problem,
    make_direct_spec,
    validate_direct_spec,
    variant_layout,
)
from tests import _direct_nchw_numeric as dnum
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"


def _problem(**kw) -> DirectConvProblem:
    shape = dict(N=2, H=13, W=19, groups=6, cpg=1, kpg=1, KH=3, KW=3, PAD=1)
    shape.update(kw)
    return DirectConvProblem(**shape)


# ---------------------------------------------------------------------------
# numpy model of one workgroup
# ---------------------------------------------------------------------------


class _Kernel:
    def __init__(self):
        self.attrs = {}


class _Rsrc:
    def __init__(self, buf: np.ndarray, nbytes: int):
        self.buf, self.nbytes = buf, nbytes


class _Lds:
    def __init__(self, n: int):
        self.data = np.full(n, np.nan, dtype=np.float32)


class _FakeBuilder:
    """Executes the IRBuilder calls the family makes, one numpy array per
    value (one element per lane)."""

    def __init__(self, threads, block_id, args, buffers, dtype):
        self.kernel = _Kernel()
        self.T, self.bid = threads, block_id
        self.args, self.buffers, self.dtype = args, buffers, dtype
        self.max_dump_writes = 0

    def __call__(self, name):  # IRBuilder(name)
        return self

    def param(self, name, *_a, **_k):
        return self.buffers.get(name, self.args.get(name))

    def const_i32(self, v):
        return np.int64(v)

    def const_f32(self, v):
        return np.full(self.T, v, dtype=np.float32)

    def thread_id_x(self):
        return np.arange(self.T, dtype=np.int64)

    def block_id_x(self):
        return np.int64(self.bid)

    add = staticmethod(lambda a, b: np.asarray(a + b, dtype=np.int64))
    sub = staticmethod(lambda a, b: np.asarray(a - b, dtype=np.int64))
    mul = staticmethod(lambda a, b: np.asarray(a * b, dtype=np.int64))

    @staticmethod
    def div(a, b):  # sdiv: truncation towards zero
        a, b = np.asarray(a), np.asarray(b)
        return np.asarray(np.sign(a) * (np.abs(a) // b), dtype=np.int64)

    @staticmethod
    def mod(a, b):
        a = np.asarray(a)
        return np.asarray(a - _FakeBuilder.div(a, b) * b, dtype=np.int64)

    cmp_lt = staticmethod(lambda a, b: np.asarray(a < b))
    cmp_ge = staticmethod(lambda a, b: np.asarray(a >= b))
    land = staticmethod(lambda a, b: np.asarray(a & b))

    @staticmethod
    def select(c, a, b):
        return np.where(c, a, b)

    def buffer_rsrc(self, buf, nbytes):
        return _Rsrc(buf, int(nbytes))

    def _load(self, rsrc, voff, soff):
        off = np.broadcast_to(np.asarray(voff + soff, dtype=np.int64), (self.T,))
        ok = (off >= 0) & (off + 2 <= rsrc.nbytes)
        assert np.all(off[ok] % 2 == 0)
        idx = np.where(ok, off // 2, 0)
        return np.where(ok, rsrc.buf[idx], 0).astype(np.float32)

    buffer_load_f16 = _load
    buffer_load_bf16 = _load

    def _store(self, rsrc, voff, soff, val):
        off = np.broadcast_to(np.asarray(voff + soff, dtype=np.int64), (self.T,))
        ok = (off >= 0) & (off + 2 <= rsrc.nbytes)
        idx = off[ok] // 2
        assert len(set(idx.tolist())) == len(idx), "two lanes store one output"
        rsrc.buf[idx] = np.broadcast_to(val, (self.T,))[ok]

    buffer_store_f16 = _store
    buffer_store_bf16 = _store

    @staticmethod
    def cast_to_f32(v):
        return np.asarray(v, dtype=np.float32)

    trunc_f32_to_f16 = staticmethod(lambda v: v)
    trunc_f32_to_bf16 = staticmethod(lambda v: v)

    @staticmethod
    def fma(a, b, c):
        return np.asarray(a * b + c, dtype=np.float32)

    def smem_alloc(self, elem, shape, name_hint="", exclusive=False):
        return _Lds(int(np.prod(shape)))

    def smem_store_vN(self, lds, indices, val, n):
        assert n == 1
        idx = np.broadcast_to(indices[1], (self.T,))
        assert idx.min() >= 0 and idx.max() < lds.data.size
        lds.data[idx] = np.broadcast_to(val, (self.T,))

    def smem_load_vN(self, lds, row, idx, *, dtype, n):
        idx = np.broadcast_to(idx, (self.T,))
        assert np.all(idx % n == 0), "16-byte LDS read not aligned"
        assert idx.min() >= 0 and idx.max() + n <= lds.data.size
        return np.stack([lds.data[idx + t] for t in range(n)], axis=1)

    @staticmethod
    def vec_extract(v, t):
        return v[:, t]

    def sync(self, **_):
        pass


def _run_model(spec: dw.DirectNchwDwFwdSpec, x: np.ndarray, w: np.ndarray):
    p = spec.problem
    y = np.full(p.N * p.total_c * p.Ho * p.Wo, np.nan, dtype=np.float32)
    bufs = {"A": x.ravel().astype(np.float32), "B": w.ravel().astype(np.float32)}
    bufs["D"] = y
    args = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
        1, 2, 3, 2 * x.size, 2 * w.size, 2 * y.size
    )
    orig = dw.IRBuilder
    try:
        for bid in range(spec.grid()[0]):
            fb = _FakeBuilder(spec.threads_per_block, bid, args, bufs, p.dtype)
            dw.IRBuilder = fb
            dw.build_direct_conv_nchw_dw_fwd(spec, _ARCH)
    finally:
        dw.IRBuilder = orig
    return y.reshape(p.N, p.total_c, p.Ho, p.Wo)


def _reference(p: DirectConvProblem, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return dnum.nchw_fwd_reference(p, x, w)


def _check(p: DirectConvProblem, knobs: dict) -> None:
    spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
    ok, why = validate_direct_spec(DIRECT_NCHW_DW_FWD, spec, _ARCH)
    assert ok, why
    rng = np.random.default_rng(0)
    x = rng.integers(-4, 5, (p.N, p.total_c, p.H, p.W)).astype(np.float32)
    w = rng.integers(-3, 4, (p.total_c, 1, p.KH, p.KW)).astype(np.float32)
    got = _run_model(spec, x, w)
    assert not np.isnan(got).any(), "unwritten outputs"
    np.testing.assert_array_equal(got, _reference(p, x, w))


_SMALL_KNOBS = (
    dict(tile_h=4, tile_w=8, rows=2, vec=4, planes=16),
    dict(tile_h=2, tile_w=16, rows=1, vec=8, planes=16),
    dict(tile_h=8, tile_w=8, rows=2, vec=4, planes=16),
)


@pytest.mark.parametrize("knobs", _SMALL_KNOBS)
@pytest.mark.parametrize(
    "shape",
    [
        dict(),  # 3x3 s1 p1, odd extents, 12 planes (partial plane group)
        dict(stride=2, H=14, W=17),
        dict(KH=5, KW=5, PAD=2, stride=2, H=9, W=11, groups=5),
        dict(KH=7, KW=7, PAD=3, H=7, W=7, N=1, groups=3),
        dict(KH=7, KW=7, PAD=0, H=9, W=8, N=1, groups=4),
        dict(KH=1, KW=7, PAD=0, pad_w=3, H=1, W=21, N=3, groups=2),
    ],
)
def test_model_matches_reference(shape, knobs):
    _check(_problem(**shape), knobs)


#: Geometries cached only for the Toeplitz MFMA path (one wave per 16-row
#: band: their scalar-path thread count would exceed a workgroup).
_MFMA_ONLY_GEOMS = {
    n for rows in daj._NCHW_DW_MFMA.values() for names in rows.values() for n in names
}


@pytest.mark.parametrize("name", sorted(set(daj._DW_GEOMS) - _MFMA_ONLY_GEOMS))
def test_model_grid_geometries(name):
    """Every cached geometry of the scalar path on a shape that leaves a
    partial tile in both axes and a partial plane group."""
    th, tw, rows, vec, planes = daj._DW_GEOMS[name]
    knobs = dict(tile_h=th, tile_w=tw, rows=rows, vec=vec, planes=planes)
    if th == 1:
        p = _problem(KH=1, KW=31, PAD=0, pad_w=15, H=1, W=tw + 9, N=1, groups=3)
    else:
        p = _problem(H=th + 3, W=tw + 5, N=1, groups=planes + 1)
    _check(p, knobs)


def test_col_segments_cover_the_window():
    for width in range(1, 300):
        segs = dw._col_segments(width, 64)
        assert segs[0][0] == 0 and sum(s[1] for s in segs) == width
        assert all(64 % lpr == 0 for _, _, lpr in segs)
        assert len(segs) <= 2


# ---------------------------------------------------------------------------
# validation / grid / selection
# ---------------------------------------------------------------------------


def test_validation_refusals():
    good = dict(tile_h=16, tile_w=32, rows=2, vec=4, planes=4)
    for prob, why in (
        (_problem(cpg=2, kpg=2), "depthwise"),
        (_problem(groups=2, cpg=1, kpg=2), "depthwise"),
        (_problem(groups=2, cpg=2, kpg=1), "depthwise"),
        (_problem(stride=3), "stride"),
        (_problem(dil_h=2, dil_w=2), "dilation"),
        (_problem(dtype="fp32"), "dtype"),
        (_problem(N=4096, groups=1024, H=512, W=512), "masked-access"),
    ):
        spec = dw.DirectNchwDwFwdSpec(problem=prob, **good)
        ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)
        assert not ok and why in msg, (prob, msg)
    for knobs in (
        dict(good, vec=2),
        dict(good, tile_w=30),
        dict(good, planes=3),  # 192 threads: whole waves, ok -> check below
        dict(good, planes=40),  # > 1024 threads
    ):
        spec = dw.DirectNchwDwFwdSpec(problem=_problem(), **knobs)
        ok, _ = dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)
        assert ok == (knobs.get("planes") == 3), knobs


def test_the_forward_builder_refuses_the_backward_specs():
    """The dgrad and wgrad specs subclass the forward one, so each has its own
    builder; the forward builder refuses them instead of emitting a forward
    kernel under their names."""
    from kernels.common import conv_direct_nchw_dw_bwd as dwb

    for cls in (dwb.DirectNchwDwDgradSpec, dwb.DirectNchwDwWgradSpec):
        with pytest.raises(TypeError, match="expected a DirectNchwDwFwdSpec"):
            dw.build_direct_conv_nchw_dw_fwd(cls(problem=_problem()), _ARCH)


def test_layout_and_per_axis_padding():
    assert variant_layout(DIRECT_NCHW_DW_FWD) == "NCHW"
    assert DIRECT_NCHW_DW_FWD in PER_AXIS_PAD_VARIANTS


def test_grid_probe_and_count():
    """The caps rows, their geometries, a depthwise probe that every knob
    validates on, identities that round-trip, and the instance count."""
    direction, rows = daj.DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_DW_FWD]
    assert direction == "fwd"
    keys = {(c.KH, c.KW, c.PAD, c.PAD_W, c.stride) for c in rows}
    assert keys == {
        (3, 3, 1, 1, 1),
        (3, 3, 1, 1, 2),
        (5, 5, 2, 2, 1),
        (5, 5, 2, 2, 2),
        (7, 7, 3, 3, 1),
        (7, 7, 0, 0, 1),
        (11, 11, 5, 5, 1),
        (1, 31, 0, 15, 1),
    }
    n = 0
    for c in rows:
        assert (c.cpg, c.kpg) == (1, 1)
        _, jobs = daj._caps_jobs(_ARCH, 64, DIRECT_NCHW_DW_FWD, "fwd", c, "fp16")
        grid = list(daj._knob_grid(DIRECT_NCHW_DW_FWD, _ARCH, "fp16", c))
        assert len(jobs) == len(grid)
        for _, job in jobs:
            probe = daj.probe_problem(c, "fp16", DIRECT_NCHW_DW_FWD, job.spec_kwargs)
            assert probe.cpg == probe.kpg == 1 and probe.groups > 1
            assert daj.direct_job_for_identity(job.identity).spec_kwargs == (
                job.spec_kwargs
            )
        n += len(jobs)
    # 26 scalar-path geometries + the packed (dot2) and Toeplitz MFMA ones.
    assert n == 43


def test_ir_is_shape_invariant():
    """Batch, channels and extents are kernargs: one binary per caps row."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.conv.direct_variants import select_direct_kernel_builder

    for c in daj.DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_DW_FWD][1][:2]:
        knobs = next(daj._knob_grid(DIRECT_NCHW_DW_FWD, _ARCH, "fp16", c))
        probe = daj.probe_problem(c, "fp16", DIRECT_NCHW_DW_FWD, knobs)
        shas = set()
        for N, H, W, G in ((1, 64, 64, 256), (3, 17, 23, 5), (2, 30, 30, 960)):
            p = replace(probe, N=N, H=H, W=W, groups=G)
            spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
            kd = select_direct_kernel_builder(DIRECT_NCHW_DW_FWD, spec, _ARCH)
            ir = lower_kernel_to_llvm(kd, arch=_ARCH)
            shas.add(hashlib.sha256(ir.encode()).hexdigest())
        assert len(shas) == 1, c


def test_selection():
    """Depthwise (multiplier 1) problems validate on the family; dense,
    grouped and multiplier-2 ones do not, and the dense native-NCHW forward
    still refuses depthwise."""
    knobs = dict(tile_h=16, tile_w=32, rows=2, vec=4, planes=4)
    for p in (
        _problem(N=128, H=30, W=30, groups=960),
        _problem(N=1, H=7, W=7, groups=512, KH=7, KW=7, PAD=3),
        _problem(H=1, W=200, groups=80, KH=1, KW=31, PAD=0, pad_w=15),
        _problem(H=60, W=80, groups=256, stride=2),
    ):
        spec, why = direct_spec_for_problem(DIRECT_NCHW_DW_FWD, p, knobs, _ARCH, 64)
        assert spec is not None, why
        dense_spec, _ = direct_spec_for_problem(DIRECT_NCHW_FWD, p, {}, _ARCH, 64)
        assert dense_spec is None
    for p in (
        _problem(groups=1, cpg=64, kpg=64),
        _problem(groups=4, cpg=16, kpg=16),
        _problem(groups=16, cpg=1, kpg=2),
    ):
        spec, _ = direct_spec_for_problem(DIRECT_NCHW_DW_FWD, p, knobs, _ARCH, 64)
        assert spec is None, p


def test_front_end_takes_depthwise_column_padding():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    p, dt, _ = parse_miopen_cmd_direct(
        "convbfp16 -F 1 -n 16 -c 80 -k 80 -H 1 -W 200 -y 1 -x 31 -p 0 -q 15 "
        "-u 1 -v 1 -l 1 -j 1 -g 80 -m conv -I NHWC -O NHWC -f NHWC"
    )
    assert (p.groups, p.cpg, p.kpg, p.PAD, p.PAD_W, dt) == (80, 1, 1, 0, 15, "bf16")
    # The depthwise wgrad takes it too (test_conv_direct_nchw_dw_bwd); a
    # grouped, not depthwise, wgrad does not.
    with pytest.raises(ValueError, match="one padding"):
        parse_miopen_cmd_direct(
            "convbfp16 -F 4 -n 16 -c 80 -k 80 -H 1 -W 200 -y 1 -x 31 -p 0 -q 15 "
            "-u 1 -v 1 -l 1 -j 1 -g 16 -m conv -I NHWC -O NHWC -f NHWC"
        )


def test_read_conflict_model_picks_a_free_stride():
    """Conflict-free window reads at stride 1 up to 8 planes per workgroup;
    at most 2-way otherwise (stride 2: a 32-byte lane stride; 32 planes: two
    planes per 16-lane phase)."""
    for c in daj.DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_DW_FWD][1]:
        for knobs in daj._knob_grid(DIRECT_NCHW_DW_FWD, _ARCH, "fp16", c):
            if knobs.get("dot2") or knobs.get("mfma"):
                continue  # their own LDS layouts (d2_row_stride / mf_row_stride)
            probe = daj.probe_problem(c, "fp16", DIRECT_NCHW_DW_FWD, knobs)
            spec = make_direct_spec(DIRECT_NCHW_DW_FWD, probe, knobs, 64)
            assert spec.row_stride % 4 == 0 and spec.row_stride >= spec.win_w
            ways = dw.read_conflict_ways(spec)
            assert ways <= 2, (c, knobs)
            if c.stride == 1 and spec.planes <= 8:
                assert ways == 1, (c, knobs)


# ---------------------------------------------------------------------------
# GPU (gfx950): Y against a numpy depthwise reference. Reuses the numpy
# launcher of the shared NCHW helpers (same direct-conv ABI).
# ---------------------------------------------------------------------------


def _gpu_skip_reason() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs a {_ARCH} GPU (got {arch!r})"
    return ""


_GPU_SHAPES = [
    dict(N=2, H=30, W=30, groups=96),
    dict(N=1, H=7, W=7, groups=200, KH=7, KW=7, PAD=3),
    dict(N=3, H=33, W=45, groups=40, KH=5, KW=5, PAD=2, stride=2),
    dict(N=2, H=1, W=200, groups=80, KH=1, KW=31, PAD=0, pad_w=15),
]


def _gpu_inputs(p: DirectConvProblem, dtype: str):
    """Device arrays X (NCHW), W (C, 1, KH, KW), the fp64 reference Y and its
    magnitude (the reference on the operands' absolute values)."""
    X, x32 = nref.device_array(nref.seeded_uniform((p.N, p.total_c, p.H, p.W)), dtype)
    W, w32 = nref.device_array(
        nref.seeded_uniform((p.total_c, 1, p.KH, p.KW), 1), dtype
    )
    y = dnum.nchw_fwd_reference(p, x32, w32)
    return X, W, y, dnum.nchw_fwd_reference(p, np.abs(x32), np.abs(w32))


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_inputs_build_on_cpu(shape, dtype):
    p = _problem(dtype=dtype, **shape)
    X, W, y, _ = _gpu_inputs(p, dtype)
    assert y.shape == (p.N, p.total_c, p.Ho, p.Wo) and np.isfinite(y).all()
    assert X.shape == (p.N, p.total_c, p.H, p.W) and W.shape[0] == p.total_c


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_matches_reference(shape, dtype):
    why = _gpu_skip_reason()
    if why:
        pytest.skip(why)
    from rocke import compile_kernel

    p = _problem(dtype=dtype, **shape)
    X, W, y, mag = _gpu_inputs(p, dtype)
    for knobs in daj._nchw_dw_knobs(None):
        spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
        art = compile_kernel(dw.build_direct_conv_nchw_dw_fwd(spec, _ARCH), arch=_ARCH)
        out = nref.launch_direct(
            art,
            p,
            spec.threads_per_block,
            spec.grid(),
            X,
            W,
            nref.nan_fill(y.shape, dtype),
        )
        dnum.assert_sum_of_products_close(
            nref.from_device(out, dtype),
            y,
            mag,
            dtype,
            p.KH * p.KW,
            context=spec.kernel_name(),
        )


# The opt-in paths of the "same"-padded rows: packed 16-bit pairs (dot2) and
# the Toeplitz MFMA (stride 1), every AOT geometry of the row.
_GPU_OPT_IN_SHAPES = [
    dict(N=2, H=56, W=56, groups=64),
    dict(N=1, H=28, W=28, groups=96),
    dict(N=2, H=112, W=112, groups=32, stride=2),
    dict(N=1, H=56, W=56, groups=48, KH=7, KW=7, PAD=3),
    dict(N=2, H=24, W=24, groups=40, KH=7, KW=7, PAD=3),
    dict(N=1, H=15, W=15, groups=64, KH=5, KW=5, PAD=2, stride=2),
    # Wo % 4 != 0: the vec-2 (Wo % 4 == 2) and scalar (odd Wo) store tails of
    # both paths, which the shapes above (Wo % 4 == 0) never reach.
    dict(N=1, H=27, W=27, groups=64, KH=7, KW=7, PAD=3),
    dict(N=1, H=30, W=30, groups=32),
    dict(N=2, H=27, W=27, groups=32, stride=2),
    dict(N=1, H=29, W=29, groups=40, stride=2),
]


def _opt_in_knobs(p: DirectConvProblem):
    caps = daj.DirectCaps(KH=p.KH, PAD=p.PAD, stride=p.stride, cpg=1, kpg=1)
    return [k for k in daj._nchw_dw_knobs(caps) if k.get("dot2") or k.get("mfma")]


def test_opt_in_paths_validate_and_name():
    """Every dot2 / mfma geometry of the rows validates on its row's shapes
    and names its path; mfma refuses stride 2, both together are refused."""
    seen = set()
    for shape in _GPU_OPT_IN_SHAPES:
        p = _problem(**shape)
        for knobs in _opt_in_knobs(p):
            spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
            ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)
            assert ok, (spec.kernel_name(), why)
            assert spec.kernel_name().endswith("_d2" if knobs.get("dot2") else "_mf")
            seen.add("dot2" if knobs.get("dot2") else "mfma")
    assert seen == {"dot2", "mfma"}
    p = _problem(N=1, H=56, W=56, groups=8, stride=2)
    base = dict(tile_h=32, tile_w=64, rows=1, vec=4, planes=4)
    ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(
        make_direct_spec(DIRECT_NCHW_DW_FWD, p, dict(base, mfma=True), 64), _ARCH
    )
    assert not ok and "stride 1" in why
    p1 = _problem(N=1, H=56, W=56, groups=8)
    ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(
        make_direct_spec(DIRECT_NCHW_DW_FWD, p1, dict(base, mfma=True, dot2=True), 64),
        _ARCH,
    )
    assert not ok and "exclusive" in why


def test_toeplitz_path_is_refused_without_the_16x16x32_atom():
    """The Toeplitz MFMA issues gfx950's 16x16x32 atom: every mfma geometry
    of the rows, valid on gfx950, is refused on gfx942, which lacks it."""
    checked = 0
    for shape in _GPU_OPT_IN_SHAPES:
        p = _problem(**shape)
        for knobs in _opt_in_knobs(p):
            if not knobs.get("mfma"):
                continue
            spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
            assert dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)[0]
            ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(spec, "gfx942")
            assert not ok and "16x16x32" in why, (spec.kernel_name(), why)
            checked += 1
    assert checked


def test_opt_in_paths_refuse_unsupported_targets():
    """mfma needs gfx950's wave64 16x16x32 atom and bf16 dot2 gfx950's
    v_dot2c_f32_bf16; fp16 dot2 is left to the launch limits. rows is checked
    before the mfma tiling divides by it."""
    base = dict(tile_h=32, tile_w=64, rows=1, vec=4, planes=4)

    def check(knobs, arch, dtype="fp16", wave=64):
        q = _problem(N=1, H=56, W=56, groups=8, dtype=dtype)
        spec = make_direct_spec(DIRECT_NCHW_DW_FWD, q, knobs, 64)
        return dw.is_valid_direct_nchw_dw_fwd_spec(replace(spec, wave_size=wave), arch)

    assert check(dict(base, mfma=True), _ARCH)[0]
    ok, why = check(dict(base, mfma=True), "gfx942")
    assert not ok and "mfma" in why
    ok, why = check(dict(base, mfma=True), _ARCH, wave=32)
    assert not ok and "wave64" in why
    d2 = dict(base, vec=8, dot2=True)
    assert check(d2, _ARCH, "bf16")[0]
    ok, why = check(d2, "gfx942", "bf16")
    assert not ok and "bf16 dot2" in why
    ok, why = check(dict(base, rows=0, mfma=True), _ARCH)
    assert not ok and "rows" in why


@pytest.mark.parametrize(
    "shape, knobs, reason",
    [
        ({}, dict(vec=8), "mfma: vec must be 4"),
        ({}, dict(tile_w=40), "mfma: tile_w a multiple of 16"),
        ({}, dict(tile_h=16, rows=2), "mfma: tile_w a multiple of 16"),
        (dict(KH=1, KW=11, PAD=0, pad_w=1), {}, "mfma: a filter row must fit"),
        (dict(KH=17, KW=1, PAD=8, pad_w=0), {}, "mfma: filter too large"),
    ],
)
def test_mfma_tiling_refusals(shape, knobs, reason):
    """Each Toeplitz MFMA rule refuses on its own: the base spec is valid and
    one knob or filter extent trips exactly the rule named."""
    base = dict(tile_h=32, tile_w=64, rows=1, vec=4, planes=4, mfma=True)
    p = _problem(N=1, H=56, W=56, groups=8)
    ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(
        dw.DirectNchwDwFwdSpec(problem=p, **base), _ARCH
    )
    assert ok, why
    spec = dw.DirectNchwDwFwdSpec(problem=replace(p, **shape), **dict(base, **knobs))
    ok, why = dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)
    assert not ok and why.startswith(reason), why


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_OPT_IN_SHAPES)
def test_gpu_opt_in_paths_match_reference(shape, dtype):
    why = _gpu_skip_reason()
    if why:
        pytest.skip(why)
    from rocke import compile_kernel

    p = _problem(dtype=dtype, **shape)
    X, W, y, mag = _gpu_inputs(p, dtype)
    knobs_list = _opt_in_knobs(p)
    assert knobs_list
    for knobs in knobs_list:
        spec = make_direct_spec(DIRECT_NCHW_DW_FWD, p, knobs, 64)
        art = compile_kernel(dw.build_direct_conv_nchw_dw_fwd(spec, _ARCH), arch=_ARCH)
        out = nref.launch_direct(
            art,
            p,
            spec.threads_per_block,
            spec.grid(),
            X,
            W,
            nref.nan_fill(y.shape, dtype),
        )
        dnum.assert_sum_of_products_close(
            nref.from_device(out, dtype),
            y,
            mag,
            dtype,
            p.KH * p.KW,
            context=spec.kernel_name(),
        )
