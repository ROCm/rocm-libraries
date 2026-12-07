# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the LayerNorm2D forward ``stats_dtype`` lever.

``stats_dtype`` picks the dtype of the saved ``Mean`` / ``InvStd`` outputs:
``"io"`` (the default, byte-identical to the pre-lever emission) truncates them
to the I/O dtype, ``"f32"`` stores the f32 values untruncated -- the form
hipDNN's training forward declares them in. The structure / validity /
signature tests need no GPU; the numeric test launches the dynamic kernel
against a float64 numpy reference and is skipped without a gfx950 device.
Byte-identity with the C++ engine is covered by
``parity/layernorm2d_emit.{py,c}`` (configs 43..46).
"""

from __future__ import annotations

import numpy as np
import pytest

from rocke.core.verify import verify
from rocke.instances.common.layernorm2d import (
    LayerNorm2DSpec,
    build_layernorm2d,
    build_rocke_layernorm_fwd_inference,
    build_rocke_layernorm_fwd_training,
    is_valid_spec,
    layernorm2d_signature,
)


def _spec(**kw) -> LayerNorm2DSpec:
    kw.setdefault("n_per_block", 4096)
    kw.setdefault("save_mean_invstd", True)
    return LayerNorm2DSpec(**kw)


def _stats_types(spec: LayerNorm2DSpec):
    kernel = build_layernorm2d(spec)
    return {
        p.name: p.type.pointee.name
        for p in kernel.params
        if p.name in ("Mean", "InvStd")
    }


@pytest.mark.parametrize("dynamic", [False, True])
def test_default_stats_follow_the_io_dtype(dynamic):
    spec = _spec(dtype="bf16", dynamic=dynamic)
    assert spec.stats_dtype == "io"
    assert _stats_types(spec) == {"Mean": "bf16", "InvStd": "bf16"}


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_f32_stats_are_f32_pointers(dtype, dynamic):
    spec = _spec(dtype=dtype, dynamic=dynamic, stats_dtype="f32")
    assert _stats_types(spec) == {"Mean": "f32", "InvStd": "f32"}
    assert verify(build_layernorm2d(spec)) == []


def test_kernel_name_flags_f32_stats_only():
    base = _spec(dynamic=True)
    assert base.kernel_name() == "rocke_layernorm2d_fwd_f16_N4096_b256_v4_smv_dyn"
    f32 = _spec(dynamic=True, stats_dtype="f32")
    assert f32.kernel_name() == "rocke_layernorm2d_fwd_f16_N4096_b256_v4_smv_sf32_dyn"


def test_signature_declares_the_stats_dtype():
    io_sig = layernorm2d_signature(_spec(dtype="bf16"))
    f32_sig = layernorm2d_signature(_spec(dtype="bf16", stats_dtype="f32"))
    stats = lambda sig: [e["type"] for e in sig if e["name"] in ("Mean", "InvStd")]
    assert stats(io_sig) == ["ptr<bf16, global>"] * 2
    assert stats(f32_sig) == ["ptr<f32, global>"] * 2
    # The lever moves nothing else: same names in the same order.
    assert [e["name"] for e in io_sig] == [e["name"] for e in f32_sig]


def test_stats_dtype_is_validated():
    assert is_valid_spec(_spec(dynamic=True, stats_dtype="f32"))[0]
    ok, why = is_valid_spec(_spec(dynamic=True, stats_dtype="f64"))
    assert not ok and "stats_dtype" in why
    ok, why = is_valid_spec(
        _spec(dynamic=True, save_mean_invstd=False, stats_dtype="f32")
    )
    assert not ok and "save_mean_invstd" in why


def test_the_default_emission_is_untouched_by_the_lever():
    from rocke.core.ir_serialize import serialize

    explicit = _spec(dynamic=True, stats_dtype="io")
    implicit = _spec(dynamic=True)
    assert serialize(build_layernorm2d(explicit)) == serialize(
        build_layernorm2d(implicit)
    )


def test_training_wrapper_needs_saved_statistics():
    spec = _spec(dynamic=True, stats_dtype="f32")
    assert (
        build_rocke_layernorm_fwd_training(spec, arch="gfx950").name
        == spec.kernel_name()
    )
    with pytest.raises(ValueError, match="save_mean_invstd"):
        build_rocke_layernorm_fwd_training(_spec(dynamic=True, save_mean_invstd=False))
    # The inference wrapper is the plain builder: no statistics.
    plain = _spec(dynamic=True, save_mean_invstd=False)
    assert (
        build_rocke_layernorm_fwd_inference(plain, arch="gfx950").name
        == plain.kernel_name()
    )


def _gfx950_or_skip():
    from rocke.runtime.hip_module import get_device_arch

    try:
        arch = get_device_arch(0)
    except Exception as exc:  # no HIP runtime at all
        pytest.skip(f"no HIP device: {exc}")
    if arch != "gfx950":
        pytest.skip("numeric case compiled for gfx950")
    return arch


@pytest.mark.parametrize("stats_dtype", ["io", "f32"])
@pytest.mark.parametrize("rows,cols", [(8, 4096), (3, 130)])
def test_numeric_f16_statistics(stats_dtype, rows, cols):
    arch = _gfx950_or_skip()
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import (
        DeviceMem,
        KernelLauncher,
        LaunchConfig,
        synchronize_and_release,
    )

    eps = 1e-5
    spec = LayerNorm2DSpec(
        n_per_block=4096,
        block_size=256,
        vec=4,
        dtype="f16",
        save_mean_invstd=True,
        dynamic=True,
        stats_dtype=stats_dtype,
    )
    rng = np.random.default_rng(rows * 7919 + cols)
    x = rng.standard_normal((rows, cols)).astype(np.float16)
    gamma = (rng.random(cols) + 0.5).astype(np.float16)
    beta = (rng.random(cols) - 0.5).astype(np.float16)
    stats_np = np.float32 if stats_dtype == "f32" else np.float16
    y = np.full((rows, cols), np.nan, dtype=np.float16)
    mean = np.full(rows, np.nan, dtype=stats_np)
    inv_std = np.full(rows, np.nan, dtype=stats_np)

    rt = Runtime()
    stream = rt.create_stream()
    try:
        buffers = {}
        for name, host in (
            ("X", x),
            ("Gamma", gamma),
            ("Beta", beta),
            ("Y", y),
            ("Mean", mean),
            ("InvStd", inv_std),
        ):
            buffers[name] = DeviceMem(host.nbytes)
            rt.memcpy_h2d(buffers[name].ptr(), as_u8_buffer(host), host.nbytes)
        artifact = compile_kernel(
            build_rocke_layernorm_fwd_training(spec, arch=arch), arch=arch
        )
        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=layernorm2d_signature(spec),
        )
        launcher(
            {**buffers, "M": rows, "N": cols, "eps": eps},
            config=LaunchConfig(
                grid=(rows, 1, 1), block=(spec.block_size, 1, 1), stream=stream
            ),
        )
        synchronize_and_release()
        for name, host in (("Y", y), ("Mean", mean), ("InvStd", inv_std)):
            rt.memcpy_d2h(as_u8_buffer(host), buffers[name].ptr(), host.nbytes)
    finally:
        rt.destroy_stream(stream)

    xf = x.astype(np.float64)
    ref_mean = xf.mean(axis=1)
    ref_inv_std = 1.0 / np.sqrt(xf.var(axis=1) + eps)
    ref_y = (xf - ref_mean[:, None]) * ref_inv_std[:, None] * gamma.astype(
        np.float64
    ) + beta.astype(np.float64)
    # f32 statistics only differ from fp64 by the reduction order; io statistics also carry
    # the f16 round-trip.
    stat_rtol = 1e-4 if stats_dtype == "f32" else 2e-3
    np.testing.assert_allclose(
        mean.astype(np.float64), ref_mean, rtol=stat_rtol, atol=stat_rtol
    )
    np.testing.assert_allclose(inv_std.astype(np.float64), ref_inv_std, rtol=stat_rtol)
    np.testing.assert_allclose(y.astype(np.float64), ref_y, rtol=0, atol=5e-3)
