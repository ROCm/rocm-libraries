# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Seeded differential test of the universal GEMM validity gate: Python
``gemm_universal.is_valid_spec`` against the C++ engine's
``rocke_gemm_universal_is_valid_spec`` (through ``rocke_engine.gemm_is_valid``).

Each item draws a fixed set of random specs from a seed: a base body (the
DirectToLDS ring, the row-interleave body, stream-K, cshuffle, ...), a tile,
a dtype and an arch, with a few random fields of the C++-mirrored TraitSpec
set to a value from a small pool (defaults, explicit zeros, negatives, out of
range values). Both engines must give the same verdict and, on a refusal, the
same reason. The byte-identity gate compares only specs both engines build, so
it cannot see a verdict or reason drift; this test does. It skips where the
binding is not built (CI); ``rocke_gemm_universal_rule_home`` holds the rule
home's C++ callers to their reasons there.

The Python-engine-only levers (core.backend._PYTHON_ONLY_GEMM_LEVERS) stay at
their defaults: the binding does not carry them.
"""

from __future__ import annotations

import dataclasses
import random
import warnings

import pytest

from rocke.core import backend
from rocke.core.backend import _PYTHON_ONLY_GEMM_LEVER_NAMES
from rocke.instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    is_valid_spec,
)

_TILES = (
    (256, 256, 64, 2, 2, 1, 16, 16, 32),
    (128, 128, 64, 2, 2, 1, 16, 16, 32),
    (128, 128, 128, 1, 1, 1, 16, 16, 16),
    (256, 256, 64, 4, 4, 1, 16, 16, 32),
    (128, 128, 32, 2, 2, 1, 32, 32, 16),
    (256, 128, 64, 2, 2, 1, 32, 32, 16),
    (64, 64, 64, 1, 1, 1, 16, 16, 32),
    (256, 256, 64, 2, 2, 1, 16, 16, 16),
    (128, 256, 64, 2, 4, 1, 16, 16, 32),
    (256, 512, 64, 2, 2, 1, 16, 16, 32),
)
# weighted toward the 16-bit MFMA bodies, where most of the rules apply
_DTYPES = (
    (("fp16", "fp16"),) * 4
    + (("bf16", "bf16"),) * 4
    + (
        ("fp32", "fp32"),
        ("fp8e4m3", "bf16"),
    )
)
_ARCHS = ("gfx950",) * 4 + ("gfx942",) * 2 + ("gfx1250",)
_RING = dict(
    pipeline="compv4",
    epilogue="default",
    direct_to_lds=True,
    dtl_prefetch=True,
    dtl_cache_a=0,
    dtl_cache_b=0,
)
_RILV = dict(
    _RING,
    dtl_stages=2,
    acc_agpr=True,
    dtl_frag_prefetch=True,
    mfma_interleave=True,
    dtl_hoist=True,
    lds_row_interleave=True,
    rilv_vec_epilogue=True,
)
_BASES = (
    dict(_RING, lds_swizzle=True),
    dict(_RING, dtl_stages=2),
    _RILV,
    dict(_RILV, hb_sched=True, hb_read_every=2, rilv_pad=32),
    dict(_RILV, pad_n=True, dtl_tight_rsrc=True, pad_fast_tile=True, rve_pad=1),
    dict(_RING, dtl_stages=2, persistent_ctas=256, streamk=True),
    dict(pipeline="compv4", epilogue="cshuffle"),
    dict(pipeline="mem", epilogue="default"),
    dict(pipeline="compv4", epilogue="default", vgpr_prefetch=3),
    dict(
        pipeline="compv4", epilogue="default", vgpr_prefetch=4, ab_double_buffer=False
    ),
)
# Value pools of the fields whose generic pool would miss their interesting values.
_POOLS = {
    "pipeline": ("compv4", "compv3", "mem", "wmma_v1"),
    "scheduler": ("intrawave", "interwave"),
    "epilogue": ("default", "cshuffle"),
    "waves_per_eu": (None, 0, 1, 2, 4),
    "ab_load_elem_bytes": (None, 0, 2, 4, 8, 16),
    "ab_double_buffer": (None, True, False),
    "emit_sched_hints": (None, True, False),
    "iglp_opt": (None, 0, 1, 2, 7),
    "dtl_stages": (0, 1, 2, 3, 4),
    "persistent_ctas": (0, 256, 512, 1024, -1),
    "lds_swizzle_r": (-1, 0, 1, 2, 5),
    "lds_swizzle_l": (-1, 0, 1, 3, 5),
    "rilv_pad": (16, 0, 8, 32, 64),
    "rve_pad": (0, 1, 2, 3),
    "kloop_unroll": (1, 0, 2, 4),
    "mn_pad": (32, 0, 16),
    "vgpr_prefetch": (0, 1, 2, 3, 4, 5),
    "vgpr_prefetch_depth": (1, 0, 2, 3, 4),
    "vp_release_atoms": (1, 0, 2),
    "split_k": (1, 0, 2, 4),
    "split_k_serial": (0, 1, 2, 3, 4),
    "tdm_depth": (1, 0, 2),
    "chiplet_num_xcds": (8, 0, 4),
}
_INT_POOL = (0, 1, 2, 3, 4, 8, -1)
_MIRRORED = tuple(
    f
    for f in dataclasses.fields(TraitSpec)
    if f.name not in _PYTHON_ONLY_GEMM_LEVER_NAMES
)
_SEEDS = tuple(range(8))
_PER_SEED = 500


def _value(rng: random.Random, f: dataclasses.Field):
    if f.name in _POOLS:
        return rng.choice(_POOLS[f.name])
    if isinstance(f.default, bool):
        return not f.default
    if isinstance(f.default, int):
        return rng.choice((f.default,) + _INT_POOL)
    return f.default


def _spec(rng: random.Random) -> tuple[UniversalGemmSpec, str]:
    kw = dict(rng.choice(_BASES))
    for _ in range(rng.choice((0, 1, 2, 3, 4, 6))):
        f = rng.choice(_MIRRORED)
        kw[f.name] = _value(rng, f)
    a, c = rng.choice(_DTYPES)
    spec = UniversalGemmSpec(
        name="diff",
        tile=TileSpec(*rng.choice(_TILES)),
        trait=TraitSpec(**kw),
        data=DataSpec(dtype_a=a, dtype_b=a, dtype_c=c),
        wave_size=64,
        batched=rng.random() < 0.1,
    )
    return spec, rng.choice(_ARCHS)


@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("rocke_engine", reason="rocke_engine binding not built")


@pytest.mark.parametrize("seed", _SEEDS)
def test_python_and_cpp_validators_agree(engine, seed):
    rng = random.Random(1000 + seed)
    diffs = []
    n_valid = 0
    for i in range(_PER_SEED):
        spec, arch = _spec(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            py_ok, py_why = is_valid_spec(spec, arch)
        c_ok, c_why = engine.gemm_is_valid(
            backend.universal_gemm_spec_to_dict(spec), arch
        )
        n_valid += py_ok
        if bool(c_ok) != py_ok or (not py_ok and c_why != py_why):
            diffs.append(
                (i, arch, spec.kernel_name(), py_ok, py_why, bool(c_ok), c_why)
            )
    assert not diffs, "\n".join(map(repr, diffs[:10]))
    # the draw must reach both verdicts, or the comparison proves nothing
    assert 0 < n_valid < _PER_SEED
