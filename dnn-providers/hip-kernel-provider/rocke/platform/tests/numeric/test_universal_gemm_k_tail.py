# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The universal GEMM's K tail: which loader masks it, and the refused pairing.

The K loop runs whole ``tile_k`` tiles. With ``pad_k`` the VGPR loader masks
the elements of the last tile past K; the direct-to-LDS loader has no K mask, so
``is_valid_spec`` refuses it with ``pad_k`` in both engines, for every dtype,
instead of building a kernel that ignores the flag and reads the next row. The
host cases check that refusal.

The device cases run each engine's kernel on gfx942 or gfx950 and compare it
with a float64 reference: the masked VGPR loader with a K that is not a multiple
of ``tile_k``, and both loaders with one that is. The inputs are small integers,
so every product and partial sum is exact in fp16 with fp32 accumulation and the
comparison is exact.
"""

from __future__ import annotations

import numpy as np
import pytest
from rocke.instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_universal_gemm,
    is_valid_spec,
)
from rocke.tests.arch_marks import arch_specific
from rocke.tests.engines import available_builder_engines
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.universal_gemm import (
    assert_both_engines_refuse_universal_gemm,
    launch_universal_gemm,
    lower_universal_gemm,
)

DTL_PAD_K_REFUSAL = (
    "pad_k=True, expected False with direct_to_lds: the direct-to-LDS loader has "
    "no K mask (use direct_to_lds=False for a K that is not a multiple of tile_k)"
)

# The targets with a direct-to-LDS loader that these cases run on.
K_TAIL_ARCHS = ("gfx942", "gfx950")

# A tile geometry and MFMA atom every K_TAIL_ARCHS target builds for each dtype.
_GEOMETRY = {
    "fp16": ((64, 64, 64, 2, 2), (16, 16, 16), "fp32"),
    "bf16": ((64, 64, 64, 2, 2), (16, 16, 16), "fp32"),
    "fp64": ((64, 64, 16, 2, 2), (16, 16, 4), "fp64"),
}


def _spec(
    dtype: str = "fp16", *, pipeline: str = "compv4", **trait
) -> UniversalGemmSpec:
    (tile_m, tile_n, tile_k, warp_m, warp_n), warp_tile, acc = _GEOMETRY[dtype]
    return UniversalGemmSpec(
        name="k_tail",
        tile=TileSpec(tile_m, tile_n, tile_k, warp_m, warp_n, 1, *warp_tile),
        trait=TraitSpec(pipeline=pipeline, epilogue="default", **trait),
        data=DataSpec(dtype, dtype, dtype, acc),
    )


@pytest.mark.parametrize("arch", K_TAIL_ARCHS)
@pytest.mark.parametrize("dtype", sorted(_GEOMETRY))
def test_direct_to_lds_refuses_pad_k(arch, dtype):
    """Both engines refuse the pairing on every dtype, and it is the only
    reason: the same spec without ``pad_k`` is admitted."""
    unmasked = _spec(dtype, direct_to_lds=True)
    assert is_valid_spec(unmasked, arch=arch) == (True, "ok")
    padded = _spec(dtype, direct_to_lds=True, pad_k=True)
    assert_both_engines_refuse_universal_gemm(padded, arch, DTL_PAD_K_REFUSAL)


def test_building_direct_to_lds_with_pad_k_raises():
    spec = _spec(direct_to_lds=True, pad_k=True)
    with pytest.raises(ValueError) as caught:
        build_universal_gemm(spec, arch="gfx950")
    assert str(caught.value) == f"invalid GEMM spec: {DTL_PAD_K_REFUSAL}"


# (case id, trait knobs, K past the last whole tile). The tile is 64 deep, so a
# tail of 8 or 32 leaves a partial last tile only the pad_k mask can handle.
_DEVICE_CASES = [
    ("vgpr_pad_k_tail8", {"pad_k": True}, 8),
    ("vgpr_pad_k_tail32", {"pad_k": True}, 32),
    ("vgpr_pad_k_whole", {"pad_k": True}, 0),
    ("vgpr_whole", {}, 0),
    ("dtl_whole", {"direct_to_lds": True}, 0),
    ("dtl_prefetch_whole", {"direct_to_lds": True, "dtl_prefetch": True}, 0),
    ("dtl_mem_whole", {"direct_to_lds": True, "pipeline": "mem"}, 0),
]


@pytest.mark.gpu
@arch_specific(K_TAIL_ARCHS, reason="the direct-to-LDS K tail ran on these targets")
@pytest.mark.parametrize(
    "trait, k_tail",
    [case[1:] for case in _DEVICE_CASES],
    ids=[case[0] for case in _DEVICE_CASES],
)
def test_k_tail_numeric(trait, k_tail):
    arch = current_device_arch_in(K_TAIL_ARCHS, subject="this K tail case")
    spec = _spec(**trait)
    assert is_valid_spec(spec, arch=arch) == (True, "ok")
    tile = spec.tile
    m, n, k = 2 * tile.tile_m, 3 * tile.tile_n, 4 * tile.tile_k + k_tail
    rng = np.random.default_rng(k)
    a_int = rng.integers(-2, 3, (m, k))
    bt_int = rng.integers(-2, 3, (n, k))
    # |sum| <= 4 * k < 2048: exact in fp16, so any read past K shows up.
    expected = a_int.astype(np.float64) @ bt_int.astype(np.float64).T
    a, bt = a_int.astype(np.float16), bt_int.astype(np.float16)
    for engine in available_builder_engines():
        llvm_ir = lower_universal_gemm(spec, engine, arch=arch)
        result = launch_universal_gemm(llvm_ir, spec, a, bt, arch=arch)
        np.testing.assert_array_equal(result.astype(np.float64), expected, engine)
