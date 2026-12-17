# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native vs Python when SEVERAL numeric fields leave the small range together.

The single-field probes (``test_batched_contraction_cpp_bounds.py``) cannot see
a product of fields: ``block_size`` derives ``warp_m * warp_n * warp_k *
wave_size`` (an unbounded Python int), the validator multiplies tile and warp
sizes, the LDS budget multiplies tile, pad and element bytes. Here the warp
counts, the tile sizes and the wave size move together through 1, 65536, 2**20,
2**30 and INT_MAX, and a seeded random sweep of several thousand specs mixes
every numeric field. For each spec the verdict and text of ``is_valid``, the
kernel name, the grid, and (for a spec that builds) the lowered LLVM and the
serialized IR are those of Python through routed ``cpp``: the same value or the
same exception type and message. A block_size past a C int travels as its
clamp plus its exact text, so the reasons that print it print Python's number.
"""

from __future__ import annotations

import itertools
import random

import pytest
import rocke_engine  # noqa: F401 -- a missing engine is an error at collection, never a skip

from rocke.core.backend import BACKEND_PYTHON, import_engine
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.instances.common.batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    is_valid_spec,
)
from rocke.instances.common.batched_contraction_bridge import (
    batched_contraction_grid_routed,
    batched_contraction_is_valid,
    batched_contraction_kernel_name,
    batched_contraction_spec_to_dict,
    lower_batched_contraction,
)
from rocke.instances.common.gemm_universal import TileSpec

INT_MAX = 2**31 - 1
STEPS = (1, 65536, 2**20, 2**30, INT_MAX)


def _outcome(fn):
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001 - the outcome is the exception
        return ("err", type(e).__name__, str(e))


def _tile(wm, wn, wk, tm, tn, tk=32, wtm=32, wtn=32, wtk=16):
    return TileSpec(
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        warp_m=wm,
        warp_n=wn,
        warp_k=wk,
        warp_tile_m=wtm,
        warp_tile_n=wtn,
        warp_tile_k=wtk,
    )


def _check(make):
    """Python's outcome == routed cpp's, for every operation, for one spec."""
    try:
        spec, arch, m, n = make()
    except Exception:  # noqa: BLE001 - Python's constructor refuses: no engine call
        return
    ops = {
        "is_valid": (
            lambda: is_valid_spec(spec, arch),
            lambda: batched_contraction_is_valid(spec, arch, backend="cpp"),
        ),
        "kernel_name": (
            lambda: spec.kernel_name(),
            lambda: batched_contraction_kernel_name(spec, backend="cpp"),
        ),
        "grid": (
            lambda: batched_contraction_grid(spec, m, n),
            lambda: batched_contraction_grid_routed(spec, m, n, backend="cpp"),
        ),
    }
    for name, (py_fn, cpp_fn) in ops.items():
        py, cpp = _outcome(py_fn), _outcome(cpp_fn)
        if (
            name == "grid"
            and cpp[:2] == ("err", "NotImplementedError")
            and py[0] == "ok"
            and "z extent" in cpp[2]
        ):
            continue  # a launch grid whose z extent no C int holds: documented
        assert py == cpp, (name, spec, arch, py, cpp)
    ok, _why = is_valid_spec(spec, arch)
    if not ok:
        py, cpp = (
            _outcome(lambda: build_batched_contraction(spec, arch)),
            _outcome(lambda: lower_batched_contraction(spec, arch=arch, backend="cpp")),
        )
        assert py[0] == "err" and cpp[0] == "err" and py[1:] == cpp[1:], (spec, py, cpp)
        return

    def py_build():
        k = build_batched_contraction(spec, arch)
        return (
            lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON),
            serialize(k),
        )

    def cpp_build():
        res = lower_batched_contraction(spec, arch=arch, backend="cpp", want_ir=True)
        return res.llvm_text, res.ir_text

    assert _outcome(py_build) == _outcome(cpp_build), (spec, arch)


def _spec(wm, wn, wk, wave, tm, tn, block_size=0, batch=(2, 3)):
    return (
        BatchedContractionSpec(
            tile=_tile(wm, wn, wk, tm, tn),
            batch_shape=batch,
            wave_size=wave,
            block_size=block_size,
        ),
        "gfx950",
        4096,
        4096,
    )


_WARPS = list(itertools.product(STEPS, STEPS, STEPS))


@pytest.mark.parametrize("wm, wn, wk", _WARPS, ids=lambda v: str(v))
def test_warp_count_products_native_equals_python(wm, wn, wk):
    # the tile is the smallest one the warp counts divide, as far as a C int
    # allows (so the validator reaches the block_size check), and also a plain 64
    for tm, tn in (
        (64, 64),
        (min(wm * 32, INT_MAX), min(wn * 32, INT_MAX)),
    ):
        for wave in (64, 1, 2**20, INT_MAX):
            _check(lambda: _spec(wm, wn, wk, wave, tm, tn))
            _check(lambda: _spec(wm, wn, wk, wave, tm, tn, block_size=2**40))
            _check(lambda: _spec(wm, wn, wk, wave, tm, tn, block_size=-(2**33)))


def test_the_reason_without_a_block_size_is_carried_not_refused():
    # warp_m = warp_n = 65536, warp_k = 1, block_size derived (= 2**38 for wave
    # 64): the tile 64x64 is not a multiple of warp_m * warp_tile_m, and that
    # reason does not print the block size
    spec, arch, _, _ = _spec(65536, 65536, 1, 64, 64, 64)
    py = is_valid_spec(spec, arch)
    assert py == (
        False,
        "base batched_gemm spec invalid: tile_m not divisible by warp_m * warp_tile_m",
    )
    assert batched_contraction_is_valid(spec, arch, backend="cpp") == py


def test_a_reason_that_prints_the_block_size_prints_python_s_number():
    spec, arch, _, _ = _spec(65536, 65536, 1 << 30, 64, 65536 * 32, 65536 * 32)
    py = is_valid_spec(spec, arch)
    assert "block_size 295147905179352825856 != warp_m*warp_n*wave_size = " in py[1]
    assert batched_contraction_is_valid(spec, arch, backend="cpp") == py


def _random_spec(rng):
    def pick():
        return rng.choice(
            (
                1,
                2,
                3,
                4,
                8,
                16,
                32,
                64,
                128,
                256,
                65535,
                65536,
                65537,
                2**20,
                2**24,
                2**30,
                INT_MAX,
            )
        )

    wm, wn, wk = pick(), pick(), pick()
    wave = rng.choice((64, 32, 1, 2**10, pick()))
    wtm, wtn, wtk = (
        rng.choice((16, 32, 64)),
        rng.choice((16, 32, 64)),
        rng.choice((8, 16)),
    )
    tm = rng.choice((64, 128, 256, min(wm * wtm, INT_MAX), pick()))
    tn = rng.choice((64, 128, 256, min(wn * wtn, INT_MAX), pick()))
    tk = rng.choice((16, 32, 64, 128, pick()))
    block = rng.choice((0, 0, 0, 64, 256, 1024, 2**31, -(2**31), 2**40, 2**62, 10**30))
    batch = tuple(
        rng.choice((1, 2, 3, 7, 4096, 65536, 2**20, INT_MAX))
        for _ in range(rng.choice((1, 2, 3)))
    )
    trait = {}
    spec = BatchedContractionSpec(
        tile=_tile(wm, wn, wk, tm, tn, tk, wtm, wtn, wtk),
        batch_shape=batch,
        wave_size=wave,
        block_size=block,
        **trait,
    )
    return spec, rng.choice(("gfx950", "gfx942", "gfx90a")), pick(), pick()


@pytest.mark.parametrize("seed", range(8))
def test_random_multi_field_sweep(seed):
    rng = random.Random(0xB0C0 + seed)
    for _ in range(600):  # 4800 specs over the 8 seeds
        _check(lambda: _random_spec(rng))


@pytest.mark.parametrize("wm, wn, wk", _WARPS, ids=lambda v: str(v))
def test_the_direct_binding_derives_and_judges_the_block_size_exactly(wm, wn, wk):
    """The raw dict the C++ binding reads, with block_size 0 (derive): the
    verdict and text are Python's, however far the derived product is past a C
    int (the binding used to refuse such a derived value)."""
    engine = import_engine()
    for tm, tn in ((64, 64), (min(wm * 32, INT_MAX), min(wn * 32, INT_MAX))):
        for wave in (64, 1, 2**20, INT_MAX):
            try:
                spec, arch, _, _ = _spec(wm, wn, wk, wave, tm, tn)
            except Exception:  # noqa: BLE001 - Python's constructor refuses
                continue
            raw = dict(batched_contraction_spec_to_dict(spec), block_size=0)
            py = is_valid_spec(spec, arch)
            got = engine.batched_contraction_is_valid(raw, arch)
            assert (bool(got[0]), got[1]) == py, (spec, py, got)
