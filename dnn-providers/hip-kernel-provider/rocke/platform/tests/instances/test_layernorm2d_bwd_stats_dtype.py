# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the LayerNorm2D backward ``stats_dtype`` lever.

``stats_dtype`` picks the dtype the ``dx`` and ``dwdb`` parts read the saved
``Mean`` / ``Rstd`` in: ``"io"`` (the default, byte-identical to the pre-lever
emission) or ``"f32"``, the form hipDNN's training forward saves them in. The
structure / signature tests need no GPU; the numeric test launches all three
parts against a float64 numpy reference and is skipped without a gfx950
device. Byte-identity with the C++ engine is covered by
``parity/layernorm2d_bwd_emit.{py,c}`` (configs 12..16).
"""

from __future__ import annotations

import numpy as np
import pytest

from rocke.core.ir_serialize import serialize
from rocke.core.verify import verify
from rocke.instances.common.layernorm2d_bwd import (
    PARTS,
    LayerNorm2DBwdSpec,
    build_layernorm2d_bwd,
    build_rocke_layernorm_bwd,
    is_valid_spec,
    layernorm2d_bwd_grid,
    layernorm2d_bwd_signature,
    layernorm2d_bwd_workspace_bytes,
)

STATS_READERS = {"dx": ("Mean", "Rstd"), "dwdb": ("Mean", "Rstd")}


def _pointee(spec: LayerNorm2DBwdSpec, name: str) -> str:
    kernel = build_layernorm2d_bwd(spec)
    return next(p.type.pointee.name for p in kernel.params if p.name == name)


@pytest.mark.parametrize("part", ["dx", "dwdb"])
def test_default_stats_follow_the_io_dtype(part):
    spec = LayerNorm2DBwdSpec(part=part, dtype="bf16")
    assert spec.stats_dtype == "io"
    assert [_pointee(spec, n) for n in STATS_READERS[part]] == ["bf16", "bf16"]


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_f32_stats_are_f32_pointers_where_read(part, dtype):
    spec = LayerNorm2DBwdSpec(part=part, dtype=dtype, stats_dtype="f32")
    assert is_valid_spec(spec) == (True, "")
    assert verify(build_layernorm2d_bwd(spec)) == []
    for name in STATS_READERS.get(part, ()):
        assert _pointee(spec, name) == "f32"
    # Only the statistics change type: the other pointers keep the I/O dtype.
    for name in ("DY", "X", "DX", "DW", "DB"):
        kernel = build_layernorm2d_bwd(spec)
        for p in kernel.params:
            if p.name == name:
                assert p.type.pointee.name == dtype


def test_kernel_names_flag_f32_stats_only():
    assert (
        LayerNorm2DBwdSpec(
            part="dx", dtype="bf16", block_size=64, vec=8, fast_reduce=True
        ).kernel_name()
        == "rocke_layernorm2d_bwd_dx_bf16_b64_v8_fr"
    )
    assert (
        LayerNorm2DBwdSpec(
            part="dx",
            dtype="bf16",
            block_size=64,
            vec=8,
            fast_reduce=True,
            stats_dtype="f32",
        ).kernel_name()
        == "rocke_layernorm2d_bwd_dx_bf16_b64_v8_sf32_fr"
    )
    assert (
        LayerNorm2DBwdSpec(part="dwdb", unroll=2, stats_dtype="f32").kernel_name()
        == "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u2_sf32"
    )


def test_signatures_declare_the_stats_dtype():
    stats = lambda sig: [e["type"] for e in sig if e["name"] in ("Mean", "Rstd")]
    for part in ("dx", "dwdb"):
        io_sig = layernorm2d_bwd_signature(LayerNorm2DBwdSpec(part=part, dtype="bf16"))
        f32_sig = layernorm2d_bwd_signature(
            LayerNorm2DBwdSpec(part=part, dtype="bf16", stats_dtype="f32")
        )
        assert stats(io_sig) == ["ptr<bf16, global>"] * 2
        assert stats(f32_sig) == ["ptr<f32, global>"] * 2
        assert [e["name"] for e in io_sig] == [e["name"] for e in f32_sig]
    # dwdb_reduce reads no statistic.
    reduce_sig = layernorm2d_bwd_signature(
        LayerNorm2DBwdSpec(part="dwdb_reduce", stats_dtype="f32")
    )
    assert stats(reduce_sig) == []


def test_stats_dtype_is_validated():
    ok, why = is_valid_spec(LayerNorm2DBwdSpec(stats_dtype="f64"))
    assert not ok and "stats_dtype" in why


@pytest.mark.parametrize("part", PARTS)
def test_the_default_emission_is_untouched_by_the_lever(part):
    explicit = LayerNorm2DBwdSpec(part=part, stats_dtype="io")
    implicit = LayerNorm2DBwdSpec(part=part)
    assert serialize(build_layernorm2d_bwd(explicit)) == serialize(
        build_layernorm2d_bwd(implicit)
    )


def test_the_packaging_builder_is_the_plain_builder():
    spec = LayerNorm2DBwdSpec(part="dwdb", stats_dtype="f32")
    assert build_rocke_layernorm_bwd(spec, arch="gfx950").name == spec.kernel_name()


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
@pytest.mark.parametrize("rows,cols,splits", [(64, 1280, 1), (96, 1000, 4)])
def test_numeric_f16(stats_dtype, rows, cols, splits):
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

    rng = np.random.default_rng(rows * 7919 + cols)
    x = rng.standard_normal((rows, cols)).astype(np.float16)
    dy = rng.standard_normal((rows, cols)).astype(np.float16)
    gamma = (rng.random(cols) + 0.5).astype(np.float16)
    xf = x.astype(np.float64)
    stats_np = np.float32 if stats_dtype == "f32" else np.float16
    mean = xf.mean(axis=1).astype(stats_np)
    rstd = (1.0 / np.sqrt(xf.var(axis=1) + 1e-5)).astype(stats_np)
    dx = np.full((rows, cols), np.nan, dtype=np.float16)
    dw = np.full(cols, np.nan, dtype=np.float16)
    db = np.full(cols, np.nan, dtype=np.float16)
    ws_bytes = layernorm2d_bwd_workspace_bytes(cols=cols, splits=splits)
    ws = np.zeros(max(1, ws_bytes // 4), dtype=np.float32)

    rt = Runtime()
    stream = rt.create_stream()
    try:
        dev = {}
        for name, host in (
            ("DY", dy),
            ("X", x),
            ("Gamma", gamma),
            ("Mean", mean),
            ("Rstd", rstd),
            ("DX", dx),
            ("DW", dw),
            ("DB", db),
            ("WS", ws),
        ):
            dev[name] = DeviceMem(host.nbytes)
            rt.memcpy_h2d(dev[name].ptr(), as_u8_buffer(host), host.nbytes)

        def run(spec, values):
            artifact = compile_kernel(
                build_rocke_layernorm_bwd(spec, arch=arch), arch=arch
            )
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=layernorm2d_bwd_signature(spec),
            )
            grid = layernorm2d_bwd_grid(spec, rows=rows, cols=cols, splits=splits)
            launcher(
                {**{k: dev[k] for k in dev}, **values},
                config=LaunchConfig(
                    grid=grid, block=(spec.block_size, 1, 1), stream=stream
                ),
            )

        common = dict(dtype="f16", stats_dtype=stats_dtype, block_size=64)
        run(LayerNorm2DBwdSpec(part="dx", vec=4, **common), {"M": rows, "N": cols})
        run(
            LayerNorm2DBwdSpec(part="dwdb", vec=4, unroll=2, **common),
            {"M": rows, "N": cols, "P": splits},
        )
        if splits > 1:
            run(
                LayerNorm2DBwdSpec(part="dwdb_reduce", vec=4, unroll=2, **common),
                {"N": cols, "P": splits},
            )
        synchronize_and_release()
        for name, host in (("DX", dx), ("DW", dw), ("DB", db)):
            rt.memcpy_d2h(as_u8_buffer(host), dev[name].ptr(), host.nbytes)
    finally:
        rt.destroy_stream(stream)

    m = mean.astype(np.float64)[:, None]
    r = rstd.astype(np.float64)[:, None]
    xhat = (xf - m) * r
    dyf = dy.astype(np.float64)
    dyg = dyf * gamma.astype(np.float64)
    ref = {
        "dx": (
            dx,
            r
            * (
                dyg
                - dyg.mean(axis=1, keepdims=True)
                - xhat * (dyg * xhat).mean(axis=1, keepdims=True)
            ),
        ),
        "dgamma": (dw, (dyf * xhat).sum(axis=0)),
        "dbeta": (db, dyf.sum(axis=0)),
    }
    for name, (got, want) in ref.items():
        rel = float(np.abs(got.astype(np.float64) - want).max() / np.abs(want).max())
        assert (
            rel <= 4e-3
        ), f"{name} rows={rows} cols={cols} P={splits} stats={stats_dtype}: {rel}"
