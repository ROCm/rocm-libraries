# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU correctness of the native-NCHW tap-GEMM dgrad and the 1x1 stride-2
``pw:`` / ``dpw:`` recipes (gfx950).

The parity configs prove the C++ builders emit what the Python ones do; this
checks what both emit against the float64 references of
:mod:`tests._direct_nchw_numeric`, every output element on its own
(:func:`assert_sum_of_products_close`, NaN-poisoned outputs).

* **Shipped instances.** Every instance of the ``nchw_native_tg`` /
  ``nchw_native_pw`` / ``nchw_native_dpw`` packs (:data:`TG_SHIPPED`,
  :data:`PW_SHIPPED`, :data:`DPW_SHIPPED`; checked against the packs' KDPs when
  their DVC ``artifacts/`` are checked out) is built by the builder hkp_pack
  calls (``builders/common/convolution_nchw_native.py``) -- on rocKE's probe
  problem, as packaged -- and launched on real problems with the grid and
  kernargs of :func:`kernels.conv.direct_variants.direct_spec_for_problem`
  (the run side's spec), after :func:`check_nchw_launch` of the probe-built
  spec: a binary is only launched where its baked fields hold.
* **Tap-GEMM knobs** the packs do not ship (:data:`TG_EXTRA`): a column group
  form whose last group is partial, C 1 / 4, ``w_tail`` on other filters,
  built on the problem itself.
* ``pw:``: ``Xs = X[:, :, ::2, ::2]`` (``conv_nchw_subsample2``), then the
  label's 1x1 stride-1 forward over the flat ``Xs`` (``pw_s2_problem(p,
  flat=True)``). ``dpw:``: the label's forward over the flat ``dY`` with the
  filter transposed (``pw_s2_dgrad_problem``), then ``conv_nchw_scatter2``.
  The intermediate goes through the host between the two launches.
* **NCHW-output twins** (``onchw<v>``, ``kernels/conv/out_nchw_cells.py``): one
  twin per (direction, dtype, store width, kind) built as rocKE's AOT cache
  builds it and launched with the dispatcher's plan, its output compared
  channels-first.

The tables are the shipped instances; launching them through hipDNN's host
(the engines' kernargs, workspaces and filter staging) is the census and
integration suites' part, not this file's.

Run as a module from ``library/`` if pytest reports "No HIP GPUs are
available"::

    python -m tests.test_conv_direct_nchw_stem_pw_gpu
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import get_device_arch
from rocke.runtime.launcher import KernelLauncher, LaunchConfig
from rocke.tests.lanes import SOURCE_TREE, skip_needing_arch, skip_until

from builders.common.convolution_nchw_native import (
    Gfx950ConvNchwNativeAotSpec,
    build_gfx950_conv_nchw_native_aot,
    build_gfx950_conv_nchw_native_aot_scatter2,
    build_gfx950_conv_nchw_native_aot_subsample2,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_common import (
    check_nchw_launch,
    nchw_operand_bytes,
)
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    build_direct_conv_nchw_dgrad,
    is_valid_direct_nchw_dgrad_spec,
    repack_weights_cyxk,
)
from kernels.common.conv_direct_nchw_fwd import repack_weights_krsc
from kernels.common.conv_direct_nchw_phase import (
    ScatterSpec,
    SubsampleSpec,
    pw_s2_dgrad_problem,
    pw_s2_problem,
    scatter_signature,
    scatter_values,
    subsample_signature,
    subsample_values,
)
from kernels.conv.direct_aot_jobs import (
    DirectCaps,
    direct_job_for_identity,
    probe_problem,
)
from kernels.conv.direct_variants import (
    direct_spec_for_problem,
    make_direct_spec,
)
from kernels.conv.kernel_identity import KernelIdentity

from ._direct_conv_numeric import launch_direct_conv
from ._direct_nchw_numeric import (
    assert_sum_of_products_close,
    nchw_dgrad_reference,
    nchw_fwd_reference,
    poisoned,
    stored_uniform,
)

pytestmark = pytest.mark.gpu

ARCH = "gfx950"
DTYPES = ("fp16", "bf16")
_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)

# ---------------------------------------------------------------------------
# The shipped instances (``{dt}``: fp16 / bf16) and the problems each runs on:
# (N, H, W, C, K).
# ---------------------------------------------------------------------------

_TG = "dgrad-direct_nchw_dgrad-{dt}-2d-f{f}x{f}-p{p}x{p}-s2x2-d1x1-c0k0-atom=16x16x32-ck=32-tap_gemm=3-{knobs}-wave64-gfx950-llvm24"
TG_SHIPPED = {
    # chunked, w_tail: the 299-wide "valid" stem (odd W, Wo 149).
    _TG.format(
        dt="{dt}", f=3, p=0, knobs="tile_i=4-tile_j=64-w_tail=true-waves_m=1-waves_n=4"
    ): (
        (1, 299, 299, 3, 32),
        (2, 35, 35, 3, 64),
        (1, 37, 101, 3, 96),
    ),
    # chunked: K any multiple of ck (one, two, three chunks).
    _TG.format(dt="{dt}", f=3, p=1, knobs="tile_i=4-tile_j=64-waves_m=1-waves_n=4"): (
        (1, 224, 224, 3, 32),
        (2, 64, 64, 3, 64),
        (1, 34, 48, 3, 96),
    ),
    # column groups, two K chunks (K 64).
    _TG.format(
        dt="{dt}",
        f=3,
        p=1,
        knobs="tg_kchunks=2-tg_ng=1-tile_i=8-tile_j=64-waves_m=1-waves_n=8",
    ): (
        (1, 224, 224, 3, 64),
        (2, 50, 80, 3, 64),
    ),
    # column groups, one K chunk (K 32).
    _TG.format(
        dt="{dt}", f=3, p=1, knobs="tg_ng=1-tile_i=8-tile_j=64-waves_m=1-waves_n=8"
    ): (
        (1, 224, 224, 3, 32),
        (2, 66, 48, 3, 32),
    ),
    # 7x7 stems (147 (tap, channel) columns: a partial last N tile), K 64.
    _TG.format(
        dt="{dt}",
        f=7,
        p=3,
        knobs="tg_kchunks=2-tg_ng=1-tile_i=4-tile_j=64-waves_m=1-waves_n=4",
    ): (
        (1, 224, 224, 3, 64),
        (2, 62, 96, 3, 64),
    ),
    _TG.format(
        dt="{dt}",
        f=7,
        p=3,
        knobs="tg_kchunks=2-tg_ng=1-tile_i=8-tile_j=32-waves_m=1-waves_n=4",
    ): (
        (1, 224, 224, 3, 64),
        (2, 70, 48, 3, 64),
    ),
}

_PW = "fwd-direct_nchw_fwd-{dt}-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j={tj}-tile_k=256-{wt}waves_m=4-waves_n=1-wave64-gfx950-llvm24"
# (N, H, W, C, K) of the 1x1 stride-2 forward; Ho * Wo % 8 picks w_tail or not.
_PW_PLAIN = ((2, 56, 56, 256, 512), (1, 32, 32, 64, 128), (2, 28, 40, 96, 64))
_PW_TAIL = ((2, 28, 28, 512, 1024), (1, 14, 14, 256, 128), (2, 35, 35, 64, 96))
PW_SHIPPED = {
    "pw:" + _PW.format(dt="{dt}", tj=128, wt="w_tail=true-"): _PW_TAIL,
    "pw:" + _PW.format(dt="{dt}", tj=128, wt=""): _PW_PLAIN,
}
# dpw: dX has an even W (pw_s2_dgrad_reason).
_DPW_PLAIN = ((2, 56, 56, 256, 512), (1, 32, 32, 64, 128), (2, 28, 48, 96, 64))
_DPW_TAIL = ((2, 28, 28, 512, 1024), (1, 14, 14, 256, 128), (2, 34, 34, 64, 96))
DPW_SHIPPED = {
    "dpw:" + _PW.format(dt="{dt}", tj=128, wt="w_tail=true-"): _DPW_TAIL,
    "dpw:" + _PW.format(dt="{dt}", tj=128, wt=""): _DPW_PLAIN,
    "dpw:" + _PW.format(dt="{dt}", tj=64, wt="w_tail=true-"): _DPW_TAIL,
}

# Tap-GEMM knobs no pack ships, built on the problem: (F, P, knobs, problems).
_TG_BASE = dict(atom="16x16x32", waves_m=1, waves_n=4, ck=32)
TG_EXTRA = (
    # 7x7: 10 N tiles in groups of 3 -- the last group holds one tile.
    (7, 3, dict(tile_i=4, tile_j=64, tg_ng=3, tg_kchunks=2), ((1, 96, 96, 3, 64),)),
    # 5x5: 5 N tiles in groups of 2, one K chunk.
    (5, 2, dict(tile_i=4, tile_j=64, tg_ng=2), ((2, 64, 80, 3, 32),)),
    # 3x3 "same", w_tail with an odd W (Wo 113 / 9).
    (
        3,
        1,
        dict(tile_i=4, tile_j=64, w_tail=True),
        ((1, 225, 225, 3, 64), (2, 17, 17, 3, 32)),
    ),
    # 7x7 column groups with w_tail (W 230: Wo 115, even W).
    (
        7,
        3,
        dict(tile_i=4, tile_j=64, tg_ng=1, tg_kchunks=2, w_tail=True),
        ((1, 230, 230, 3, 64),),
    ),
    # C 1 and C 4.
    (3, 1, dict(tile_i=4, tile_j=64), ((2, 64, 64, 1, 64),)),
    (3, 1, dict(tile_i=8, tile_j=32), ((1, 48, 64, 4, 96),)),
    # 8 waves, chunked, 3 K chunks.
    (3, 1, dict(tile_i=8, tile_j=64, waves_n=8), ((1, 112, 112, 3, 96),)),
)

GPU_ARCH = get_device_arch(0)


@pytest.fixture(autouse=True)
def _needs_gfx950(request):
    if request.node.originalname == "test_tables_are_the_shipped_instances":
        return  # host only
    if GPU_ARCH != ARCH:
        skip_needing_arch(
            (ARCH,), f"gfx950-only MFMA atoms (this GPU: {GPU_ARCH or 'none'})"
        )


def _problem(N, H, W, C, K, F, P, stride, dtype) -> DirectConvProblem:
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=F,
        KW=F,
        PAD=P,
        stride=stride,
        dtype=dtype,
    )


_ARTIFACTS: dict = {}


def _artifact(key: str, build):
    """``build()`` compiled for gfx950, once per ``key``."""
    from rocke import compile_kernel

    if key not in _ARTIFACTS:
        _ARTIFACTS[key] = compile_kernel(build(), arch=ARCH)
    return _ARTIFACTS[key]


def _errors(out, ref, dtype) -> tuple[float, float]:
    vals = storage.decode(out, dtype).astype(np.float64)
    if not np.isfinite(vals).all():
        return float("inf"), float("inf")
    err = np.abs(vals - ref)
    return float(err.max()), float(err.max() / max(np.abs(ref).max(), 1.0))


def _check(
    out, ref, mag, dtype, products, context, restored=False
) -> tuple[float, float]:
    abs_err, rel = _errors(out, ref, dtype)
    print(f"{context}: max abs {abs_err:.3e}, peak rel {rel:.3e}")
    assert np.isfinite(abs_err), f"{context}: non-finite / unwritten output"
    assert_sum_of_products_close(
        storage.decode(out, dtype).astype(np.float64),
        ref,
        mag,
        dtype,
        products,
        restored=restored,
        context=context,
    )
    return abs_err, rel


def _launch_raw(artifact, signature, values, grid, block) -> None:
    KernelLauncher(
        hsaco=artifact.hsaco, kernel_name=artifact.kernel_name, signature=signature
    )(values, config=LaunchConfig(grid=grid, block=block, fence=True))


# ---------------------------------------------------------------------------
# Tap-GEMM dgrad
# ---------------------------------------------------------------------------


def _dgrad_data(p, seed=0):
    rng = np.random.default_rng(seed)
    dY = stored_uniform(rng, (p.N, p.total_k, p.Ho, p.Wo), p.dtype)
    W = stored_uniform(rng, (p.total_k, p.cpg, p.KH, p.KW), p.dtype)
    dy, w = storage.decode(dY, p.dtype), storage.decode(W, p.dtype)
    ref = nchw_dgrad_reference(p, dy, w)
    mag = nchw_dgrad_reference(p, np.abs(dy), np.abs(w))
    return dY, W, ref, mag


def _run_tapgemm(artifact, launch_spec, p, context) -> tuple[float, float]:
    dY, W, ref, mag = _dgrad_data(p)
    out = launch_direct_conv(
        artifact,
        p,
        (dY, repack_weights_cyxk(W, launch_spec.weight_k_align)),
        poisoned((p.N, p.total_c, p.H, p.W), p.dtype),
        grid=launch_spec.grid(),
        block=(launch_spec.threads_per_block, 1, 1),
    )
    # Each dX element sums at most K * ceil(KH / 2) * ceil(KW / 2) products.
    products = p.total_k * (-(-p.KH // 2)) * (-(-p.KW // 2))
    return _check(out, ref, mag, p.dtype, products, context)


def _shipped_cases(table):
    return [
        pytest.param(
            iid.format(dt=dt), dt, shape, id=f"{dt}-{i}-{'x'.join(map(str, shape))}"
        )
        for dt in DTYPES
        for i, (iid, shapes) in enumerate(table.items())
        for shape in shapes
    ]


def _identity(instance_id: str) -> KernelIdentity:
    return Gfx950ConvNchwNativeAotSpec(instance_id=instance_id).identity()


def _probe_spec(identity: KernelIdentity):
    """The spec the packaged binary is built from (rocKE's probe problem)."""
    job = direct_job_for_identity(identity)
    variant = identity.algorithm
    probe = probe_problem(
        DirectCaps(**job.caps), identity.dtype_a, variant, job.spec_kwargs
    )
    return make_direct_spec(variant, probe, job.spec_kwargs, identity.wave_size)


def _shipped_artifact(
    instance_id: str, dtype: str, builder=build_gfx950_conv_nchw_native_aot
):
    spec = Gfx950ConvNchwNativeAotSpec(instance_id=instance_id, dtype=dtype)
    return _artifact(
        f"{builder.__name__}:{instance_id}", lambda: builder(spec, arch=ARCH)
    )


def _run_spec(identity, variant, p):
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    spec, why = direct_spec_for_problem(variant, p, knobs, ARCH, identity.wave_size)
    assert spec is not None, f"{identity.label()} does not serve {p}: {why}"
    a_bytes, d_bytes = nchw_operand_bytes(spec, p)
    check_nchw_launch(_probe_spec(identity), p, a_bytes=a_bytes, d_bytes=d_bytes)
    return spec, knobs


@pytest.mark.parametrize("instance_id,dtype,shape", _shipped_cases(TG_SHIPPED))
def test_shipped_tapgemm_dgrad(instance_id, dtype, shape):
    identity = _identity(instance_id)
    N, H, W, C, K = shape
    p = _problem(N, H, W, C, K, identity.filter_h, identity.pad_h, 2, dtype)
    spec, _ = _run_spec(identity, "direct_nchw_dgrad", p)
    _run_tapgemm(
        _shipped_artifact(instance_id, dtype), spec, p, f"shipped {instance_id} {shape}"
    )


@pytest.mark.parametrize("instance_id,dtype,shape", _shipped_cases(TG_SHIPPED))
def test_problem_built_tapgemm_dgrad(instance_id, dtype, shape):
    """The shipped knobs, built on the problem itself (C++ == Python parity
    covers the probe build; this the same knobs at other baked extents)."""
    identity = _identity(instance_id)
    N, H, W, C, K = shape
    p = _problem(N, H, W, C, K, identity.filter_h, identity.pad_h, 2, dtype)
    _, knobs = _run_spec(identity, "direct_nchw_dgrad", p)
    _check_built(p, knobs, f"built {instance_id} {shape}")


def _check_built(p, knobs, context):
    spec = DirectNchwDgradSpec(problem=p, **knobs)
    ok, why = is_valid_direct_nchw_dgrad_spec(spec, ARCH)
    assert ok, f"{context}: {why}"
    artifact = _artifact(
        f"built:{spec.kernel_name()}:{p}",
        lambda: build_direct_conv_nchw_dgrad(spec, arch=ARCH),
    )
    return _run_tapgemm(artifact, spec, p, context)


@pytest.mark.parametrize(
    "dtype,F,P,knobs,shape",
    [
        pytest.param(
            dt,
            F,
            P,
            kn,
            shape,
            id=f"{dt}-f{F}p{P}-{'-'.join(f'{k}{v}' for k, v in kn.items())}-{'x'.join(map(str, shape))}",
        )
        for dt in DTYPES
        for F, P, kn, shapes in TG_EXTRA
        for shape in shapes
    ],
)
def test_tapgemm_extra_knobs(dtype, F, P, knobs, shape):
    N, H, W, C, K = shape
    p = _problem(N, H, W, C, K, F, P, 2, dtype)
    _check_built(p, dict(_TG_BASE, tap_gemm=C, **knobs), f"extra f{F} {knobs} {shape}")


# ---------------------------------------------------------------------------
# pw: (forward) and dpw: (dgrad) recipes
# ---------------------------------------------------------------------------


def _fwd_conv(instance_id, dtype, flat, A, Wkcyx):
    """The label's 1x1 stride-1 forward on the flat problem ``flat``; returns
    its output and whether the binary is a ``w_tail`` one (it re-reads one
    partial sum stored in ``dtype``: the ``restored`` bound)."""
    label = instance_id.partition(":")[2]
    identity = KernelIdentity.from_label(label)
    spec, knobs = _run_spec(identity, "direct_nchw_fwd", flat)
    out = launch_direct_conv(
        _shipped_artifact(instance_id, dtype),
        flat,
        (A, repack_weights_krsc(Wkcyx, spec.weight_c_align)),
        poisoned((flat.N, flat.total_k, flat.Ho, flat.Wo), dtype),
        grid=spec.grid(),
        block=(spec.threads_per_block, 1, 1),
    )
    return out, bool(knobs.get("w_tail"))


@pytest.mark.parametrize("instance_id,dtype,shape", _shipped_cases(PW_SHIPPED))
def test_shipped_pw_fwd(instance_id, dtype, shape):
    N, H, W, C, K = shape
    p = _problem(N, H, W, C, K, 1, 0, 2, dtype)
    rng = np.random.default_rng(1)
    X = stored_uniform(rng, (N, C, H, W), dtype)
    Wt = stored_uniform(rng, (K, C, 1, 1), dtype)

    # Launch 1: Xs = X[:, :, ::2, ::2] (z8 = 0: no Z to zero).
    sub = _shipped_artifact(
        instance_id, dtype, build_gfx950_conv_nchw_native_aot_subsample2
    )
    x_dev = DeviceArray(X, dtype)
    xs_dev = DeviceArray(poisoned((N, C, p.Ho, p.Wo), dtype), dtype)
    z_dev = DeviceArray(np.zeros(8, storage.host_dtype(dtype)), dtype)
    _launch_raw(
        sub,
        subsample_signature(SubsampleSpec(dtype=dtype)),
        subsample_values(x_dev.data_ptr(), xs_dev.data_ptr(), z_dev.data_ptr(), p),
        SubsampleSpec.grid(p),
        SubsampleSpec.block(),
    )
    Xs = xs_dev.read()
    assert np.array_equal(
        Xs.view(np.uint16), X[:, :, ::2, ::2].view(np.uint16)
    ), "subsample2 differs from X[:, :, ::2, ::2]"

    # Launch 2: the 1x1 stride-1 forward over the flat Xs.
    flat = pw_s2_problem(p, flat=True)
    Y, restored = _fwd_conv(instance_id, dtype, flat, Xs.reshape(N, C, 1, -1), Wt)
    Y = Y.reshape(N, K, p.Ho, p.Wo)
    x, w = storage.decode(X, dtype), storage.decode(Wt, dtype)
    ref = nchw_fwd_reference(p, x, w)
    mag = nchw_fwd_reference(p, np.abs(x), np.abs(w))
    _check(Y, ref, mag, dtype, C, f"shipped {instance_id} {shape}", restored)


@pytest.mark.parametrize("instance_id,dtype,shape", _shipped_cases(DPW_SHIPPED))
def test_shipped_dpw_dgrad(instance_id, dtype, shape):
    N, H, W, C, K = shape
    p = _problem(N, H, W, C, K, 1, 0, 2, dtype)
    rng = np.random.default_rng(2)
    dY = stored_uniform(rng, (N, K, p.Ho, p.Wo), dtype)
    Wt = stored_uniform(rng, (K, C, 1, 1), dtype)

    # Launch 1: dXs = W^T dY through the forward (filter transposed: [C][K]).
    flat = pw_s2_dgrad_problem(p)
    dXs, restored = _fwd_conv(
        instance_id,
        dtype,
        flat,
        dY.reshape(N, K, 1, -1),
        np.ascontiguousarray(Wt.transpose(1, 0, 2, 3)),
    )
    # Launch 2: dX[:, :, ::2, ::2] = dXs, zero elsewhere.
    sc = _shipped_artifact(
        instance_id, dtype, build_gfx950_conv_nchw_native_aot_scatter2
    )
    xs_dev = DeviceArray(dXs.reshape(N, C, p.Ho * p.Wo), dtype)
    dx_dev = DeviceArray(poisoned((N, C, H, W), dtype), dtype)
    _launch_raw(
        sc,
        scatter_signature(ScatterSpec(dtype=dtype)),
        scatter_values(xs_dev.data_ptr(), dx_dev.data_ptr(), p),
        ScatterSpec.grid(p),
        ScatterSpec.block(),
    )
    dX = dx_dev.read()
    dy, w = storage.decode(dY, dtype), storage.decode(Wt, dtype)
    ref = nchw_dgrad_reference(p, dy, w)
    mag = nchw_dgrad_reference(p, np.abs(dy), np.abs(w))
    _check(dX, ref, mag, dtype, K, f"shipped {instance_id} {shape}", restored)


# ---------------------------------------------------------------------------
# NCHW-output twins (onchw<v>) of the implicit-GEMM fwd / dgrad labels
# ---------------------------------------------------------------------------


def _onchw_kind(label: str) -> str:
    for kind in ("patch", "halo", "tapk", "ukd"):
        if f"-{kind}" in label:
            return kind
    return "plain"


def _onchw_twins() -> list:
    """One twin per (direction, dtype, store width, kind) of OUT_NCHW_CELLS."""
    from kernels.conv.out_nchw_cells import OUT_NCHW_CELLS

    picked = {}
    for label in sorted(OUT_NCHW_CELLS):
        for v in OUT_NCHW_CELLS[label]:
            d, _, dt = label.split("-")[:3]
            picked.setdefault((d, dt, v, _onchw_kind(label)), (label, v))
    return [
        pytest.param(label, v, id=f"{d}-{dt}-onchw{v}-{kind}")
        for (d, dt, v, kind), (label, v) in sorted(picked.items())
    ]


def _onchw_problems(identity) -> list:
    """(N, C, K, H, W, F, P, S): stride-1 problems (and a stride-2 forward;
    the patch dgrad twins on their 2x2 stride-2 patch geometry)."""
    import re

    label = identity.label()
    if identity.direction == "fwd":
        return [
            (2, 72, 96, 14, 20, 3, 1, 1),
            (2, 64, 128, 32, 32, 3, 1, 2),
            (1, 64, 64, 13, 11, 1, 0, 1),
        ]
    if "-patch" in label:
        return [(2, 64, 96, 32, 32, 2, 0, 2), (1, 32, 64, 16, 24, 2, 0, 2)]
    m = re.search(r"-f(\d+)x\d+-", label)
    F = int(m.group(1)) if m else 3
    return [
        (2, 72, 96, 14, 20, F, F // 2, 1),
        (1, 40, 128, 12, 18, F, F // 2, 1),
        (2, 40, 128, 12, 16, F, F // 2, 1),
        (1, 64, 64, 13, 11, 1, 0, 1),
    ]


@pytest.mark.parametrize("label,v", _onchw_twins())
def test_onchw_twin(label, v):
    """The twin built as rocKE's AOT cache builds it (kernel_for_job), launched
    with the dispatcher's plan (launch_plan_for: the width-folded problem's
    kernargs and grid) on NHWC X / dY and the filter as the host stages it
    (KYXC; a patch dgrad twin reads it in place, KCYX), its output NCHW. Every
    problem the twin's store width serves runs; at least one must."""
    import dataclasses

    from rocke.numeric import conv as nconv
    from rocke.numeric.tolerance import sum_of_products_tolerance
    from rocke.numeric.compare import assert_within_tolerance

    from dispatch import grouped_convolution as gc
    from kernels.conv.aot_jobs import job_for_identity, kernel_for_job
    from kernels.conv.kernel_identity import identity_supports_problem

    identity = dataclasses.replace(KernelIdentity.from_label(label), out_nchw=v)
    dtype = identity.dtype_a
    kernel = kernel_for_job(job_for_identity(identity), ARCH, dtype)
    kernel = kernel[0] if isinstance(kernel, tuple) else kernel
    artifact = _artifact(f"onchw:{identity.label()}", lambda: kernel)
    spec = gc.ConvInstanceSpec(
        name=identity.label(),
        identity=identity,
        block=gc._instance_block(identity),
        helpers=gc._instance_helpers(identity),
    )
    ran = 0
    for N, C, K, H, W, F, P, S in _onchw_problems(identity):
        req = gc.ConvGroupedRequest(
            N=N, C=C, K=K, Hi=H, Wi=W, Y=F, X=F, arch=ARCH, stride_h=S,
            stride_w=S, pad_h=P, pad_w=P, dtype=dtype, direction=identity.direction,
        )  # fmt: skip
        # The host gates the patch twins on the unfolded problem, the rest
        # run unfolded (stride 1) or fold to themselves.
        if not (
            identity_supports_problem(identity, gc._gemm_problem(req))[0]
            or identity_supports_problem(identity, gc._conv_problem(req))[0]
        ):
            continue
        plan = gc.launch_plan_for(req, spec)
        assert len(plan.steps) == 1 and not plan.workspaces
        rng = np.random.default_rng(3)
        Ho, Wo = (H + 2 * P - F) // S + 1, (W + 2 * P - F) // S + 1
        w = stored_uniform(rng, (K, F, F, C), dtype)
        if identity.direction == "fwd":
            a = stored_uniform(rng, (N, H, W, C), dtype)
            shape, names = (N, K, Ho, Wo), ("x", "w", "y")

            def ref_of(a_, w_):
                return nconv.conv_fwd(a_, w_, stride=S, padding=P)

        else:
            a = stored_uniform(rng, (N, Ho, Wo, K), dtype)
            shape, names = (N, C, H, W), ("dy", "w", "dx")

            def ref_of(a_, w_):
                return nconv.conv_dgrad(a_, w_, in_spatial=(H, W), stride=S, padding=P)

        ad, wd = storage.decode(a, dtype), storage.decode(w, dtype)
        ref = ref_of(ad, wd).transpose(0, 3, 1, 2)
        mag = ref_of(np.abs(ad), np.abs(wd)).transpose(0, 3, 1, 2)
        if "-patch" in label:
            w = np.ascontiguousarray(w.transpose(0, 3, 1, 2))
        bufs = {
            names[0]: DeviceArray(a, dtype),
            names[1]: DeviceArray(w, dtype),
            names[2]: DeviceArray(poisoned(shape, dtype, 0xFF), dtype),
        }
        if plan.num_sub_gemms:
            bufs["sub_gemms"] = DeviceArray(
                np.asarray(plan.sub_gemm_table, np.int32), "i32"
            )
        (step,) = plan.steps
        values = plan.values(
            step,
            {k: b.data_ptr() for k, b in bufs.items()},
            {k: b.nbytes for k, b in bufs.items()},
        )
        _launch_raw(artifact, list(step.signature), values, step.grid, step.block)
        out = bufs[names[2]].read()
        context = f"{identity.label()} {(N, C, K, H, W, F, P, S)}"
        abs_err, rel = _errors(out, ref, dtype)
        print(f"{context}: max abs {abs_err:.3e}, peak rel {rel:.3e}")
        assert_within_tolerance(
            storage.decode(out, dtype).astype(np.float64),
            ref,
            sum_of_products_tolerance(dtype, mag, partial_roundings=2 * K * F * F),
            context=context,
        )
        ran += 1
    assert ran, f"no problem of the table is served by {identity.label()}"


# ---------------------------------------------------------------------------
# The tables above are the packs' instances.
# ---------------------------------------------------------------------------

_PACKS = {
    "gfx950_conv_dgrad_aot/artifacts/gfx950_conv_dgrad_aot_nchw_native_tg_{dt}.kdp.json": TG_SHIPPED,
    "gfx950_conv_fwd_aot/artifacts/gfx950_conv_fwd_aot_nchw_native_pw_{dt}.kdp.json": PW_SHIPPED,
    "gfx950_conv_dgrad_aot/artifacts/gfx950_conv_dgrad_aot_nchw_native_dpw_{dt}.kdp.json": DPW_SHIPPED,
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("pack", sorted(_PACKS))
def test_tables_are_the_shipped_instances(pack, dtype):
    path = _DESCRIPTORS / pack.format(dt=dtype)
    if not path.is_file():
        skip_until(
            SOURCE_TREE,
            reason=f"{path.name} not checked out (dvc pull its artifacts.dvc)",
        )
    kdp = json.loads(path.read_text(encoding="utf-8"))
    shipped = {kd["metadata"]["instance_id"] for kd in kdp["kernelDescriptors"]}
    assert shipped == {iid.format(dt=dtype) for iid in _PACKS[pack]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
