# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The resource budget check (`rocke.tiling.budget`). No GPU needed: the kernels compile, never run."""

from __future__ import annotations

import pytest

from rocke.core.arch import ArchTarget
from rocke.helpers.tiling.kernels.tiling_gemm_general import (
    build_dma_gemm,
    build_general_gemm,
)
from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import (
    build_gfx942_gemm,
    build_gfx942_gemm_k64,
    select_config_gfx942,
)
from rocke.tiling.budget import ResourceError, Resources, check_budget, kernel_resources

GFX942 = ArchTarget.from_gfx("gfx942")
GFX950 = ArchTarget.from_gfx("gfx950")

# 128x128x64 tile with two LDS stages and 8 elements of padding: 2 x 36848 bytes.
OVER_BUDGET = dict(
    tile_m=128,
    tile_n=128,
    tile_k=64,
    waves_m=2,
    waves_n=2,
    atom=(16, 16, 16),
    lds_pad=8,
)


def test_over_budget_gfx942_config_raises_a_readable_error():
    """Before: COMGR reported `status=1`. Now the builder names the size, the limit and the buffers."""
    with pytest.raises(ResourceError) as excinfo:
        build_general_gemm(1024, 1024, 1024, arch="gfx942", **OVER_BUDGET)

    err = excinfo.value
    assert (err.resource, err.need, err.limit, err.target) == (
        "lds_bytes",
        73696,
        65536,
        "gfx942",
    )
    message = str(err)
    assert "LDS needs 73696 bytes" in message
    assert "gfx942 allows 65536" in message
    assert "over by 8160" in message
    assert "lds_a" in message and "lds_b" in message
    assert "Reduce" in message


def test_the_same_config_fits_on_gfx950():
    kernel, _ = build_general_gemm(
        1024, 1024, 1024, arch="gfx950", **{**OVER_BUDGET, "atom": (16, 16, 32)}
    )

    assert kernel_resources(kernel, GFX950).lds_bytes <= GFX950.lds_capacity_bytes


def test_a_kernel_that_uses_all_the_lds_is_allowed():
    cfg = select_config_gfx942(4096, 4096, 4096)
    cfg.pop("k64", None)
    kernel, _ = build_gfx942_gemm_k64(4096, 4096, 4096, **cfg)

    resources = kernel_resources(kernel, GFX942)

    assert resources.lds_bytes == GFX942.lds_capacity_bytes == 65536


def test_planned_lds_equals_the_lds_of_the_compiled_code_object():
    """The check is exact: it is the size the backend allocates, not an estimate."""
    from rocke.analysis.hot_loop import _find_tool
    from rocke.analysis.isa import analyze_hsaco
    from rocke.helpers.compile import compile_kernel

    try:
        objdump, readelf = _find_tool("llvm-objdump"), _find_tool("llvm-readelf")
    except FileNotFoundError:
        pytest.skip("llvm-objdump or llvm-readelf is missing")
    cases = [
        (
            "gfx942",
            build_gfx942_gemm(
                1024, 1024, 1024, tile_m=256, tile_n=256, waves_m=4, waves_n=2
            )[0],
        ),
        (
            "gfx950",
            build_dma_gemm(
                1024,
                1024,
                1024,
                arch="gfx950",
                tile_m=64,
                tile_n=64,
                tile_k=64,
                waves_m=2,
                waves_n=2,
                stages=2,
            )[0],
        ),
    ]
    for arch, kernel in cases:
        planned = kernel_resources(kernel, ArchTarget.from_gfx(arch)).lds_bytes
        art = compile_kernel(kernel, arch=arch)
        data = (
            art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
        )
        import tempfile, pathlib

        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "k.hsaco"
            path.write_bytes(data)
            compiled = analyze_hsaco(
                path, objdump=objdump, readelf=readelf
            ).resources.lds_bytes
        assert planned == compiled, (arch, planned, compiled)


def test_threads_above_the_target_limit_raise():
    limit = GFX942.limits.max_threads_per_block

    with pytest.raises(ResourceError) as excinfo:
        check_budget(Resources(lds_bytes=0, threads=limit + 64), GFX942, what="probe")

    assert excinfo.value.resource == "threads"
    assert str(excinfo.value).startswith("probe: ")


def test_resources_within_the_limits_are_returned_unchanged():
    resources = Resources(lds_bytes=1024, threads=256)

    assert check_budget(resources, GFX942) is resources


def test_the_decorator_keeps_the_builder_name_and_signature():
    import inspect

    assert build_gfx942_gemm.__name__ == "build_gfx942_gemm"
    assert "arch" in inspect.signature(build_gfx942_gemm).parameters
    assert build_gfx942_gemm.__wrapped__ is not None
