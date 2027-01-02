# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""IR snapshot of the in-tree tiling demos.

Each tracked demo configuration is built (no GPU, no compile) and its printed IR, ``print_ir(kernel)``,
is hashed. The printed IR carries every op, operand, attribute and result type, so it also catches an
LDS allocation that changes shape (``str(kernel)`` does not show result types). The hash must match
the stored one, so any change to the IR a tiling demo emits -- through the demo itself or through the
tiling verbs, descriptors and layouts it is built from -- is caught here, even on a host with no GPU
to run the bit-exact demo tests.

Two kinds of configuration are tracked:

- global-only: data moves only between global memory and registers (the manual demo);
- LDS-staged: data passes through LDS (the LDS-staged, interleaved and CRC demos, and the
  bank-conflict probe kernels), one configuration per staging knob.

When a change is meant to move the IR, regenerate the hashes with ``python <this file>``, replace only
the entries of the configurations the change is meant to move, and say why in the commit message. An
entry that changes without a reason is a regression.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import pytest

pytest.importorskip(
    "rocke.core.ir", reason="rocke IR substrate required (build only; no GPU)"
)

from rocke.core.ir import F16
from rocke.core.ir_print import print_ir
from rocke.helpers.tiling import lds_conflict
from rocke.helpers.tiling.kernels.tiling_gemm_crc_demo.crc_interleaved_gemm import (
    _macro_coop_descs_crc,
    build_crc_gemm,
)
from rocke.helpers.tiling.kernels.tiling_gemm_interleaved_demo import (
    _transpose_desc,
    _wave_descs_interleaved,
    b32_swizzle,
    b64_swizzle,
    build_interleaved_gemm,
    build_lds_staged_gemm,
)
from rocke.helpers.tiling.kernels.tiling_gemm_manual_demo import (
    build_manual_gemm,
)

_ARCH = "gfx90a"
_SHAPE = (256, 256, 256)


def _interleaved(**kwargs):
    return build_interleaved_gemm(*_SHAPE, arch=_ARCH, **kwargs)[0]


def _crc(**kwargs):
    return build_crc_gemm(256, 256, 64, arch=_ARCH, **kwargs)[0]


def _probe(mode: str, *, lds_pad: int = 0, force_vw: int = 0):
    """A bank-conflict probe at the geometry the probe tests build: a 256 x 32 tile staged by 16 waves,
    each reading a 64-wide wave tile."""
    descs = lds_conflict.ProbeDescs.from_coop(
        _macro_coop_descs_crc(256, 32, 16),
        _wave_descs_interleaved(4, 4, 2)[0],
        transpose=_transpose_desc,
    )
    return lds_conflict.build_probe(
        descs,
        mode,
        tile_free=256,
        tile_k=32,
        n_waves=16,
        warp_free=64,
        dtype=F16,
        wave_size=lds_conflict.GFX90A.WAVE,
        lds_pad=lds_pad,
        lds_swizzle=False,
        force_vw=force_vw,
    )


# label -> builder of the configuration's KernelDef. Global-only configurations first.
_CONFIGS: dict[str, Callable[[], object]] = {
    "manual": lambda: build_manual_gemm(*_SHAPE, arch=_ARCH)[0],
    "lds_staged": lambda: build_lds_staged_gemm(*_SHAPE, arch=_ARCH)[0],
    "interleaved_1wave": lambda: _interleaved(),
    "interleaved_1wave_k32": lambda: _interleaved(tile_k=32),
    "interleaved_4waves": lambda: _interleaved(
        tile_m=128, tile_n=128, waves_m=2, waves_n=2
    ),
    "interleaved_canonical": lambda: _interleaved(
        prefetch="canonical", mma_layout="canonical"
    ),
    # Crossed prefetch / MMA layouts are built for single-atom wave tiles only.
    "interleaved_prefetch_canonical_mma_interleaved": lambda: _interleaved(
        tile_m=16, tile_n=16, prefetch="canonical"
    ),
    "interleaved_prefetch_interleaved_mma_canonical": lambda: _interleaved(
        tile_m=16, tile_n=16, mma_layout="canonical"
    ),
    "interleaved_single_buffer": lambda: _interleaved(single_buffer=True),
    "interleaved_reg_prefetch": lambda: _interleaved(
        tile_m=128, tile_n=128, waves_m=2, waves_n=2, reg_prefetch=True
    ),
    "interleaved_mac_prio": lambda: _interleaved(mac_prio=1),
    "interleaved_pad": lambda: _interleaved(lds_pad=8),
    "interleaved_canonical_pad": lambda: _interleaved(
        prefetch="canonical", mma_layout="canonical", lds_pad=8
    ),
    "interleaved_builtin_swizzle": lambda: _interleaved(lds_swizzle=True),
    "interleaved_b32_swizzle": lambda: _interleaved(lds_swizzle=b32_swizzle),
    "crc": lambda: _crc(),
    "crc_ab_swap": lambda: _crc(ab_swap=True),
    "crc_single_buffer": lambda: _crc(single_buffer=True),
    "crc_b64_swizzle": lambda: _crc(lds_swizzle=b64_swizzle),
    "probe_store": lambda: _probe("store"),
    "probe_read": lambda: _probe("read"),
    "probe_read_pad": lambda: _probe("read", lds_pad=8),
    "probe_store_narrow": lambda: _probe("store", force_vw=2),
}

_GOLDEN: dict[str, str] = {
    "manual": "ca99c14d5629ff5ad8252e0799cdf45006bfb25aa1b5a9a914a0858248150f8f",
    "lds_staged": "006461318caf2172039adbe564aa8427f00ab600e69353e7299c3144cef67a72",
    "interleaved_1wave": "b4cedae64cc8bf80b5b16957c617f4b81bdd94f8624c466ab41cbd2dc4ac0660",
    "interleaved_1wave_k32": "6cc983d4ef386bdeb81d487921df0f969bb3ddb162eb35c75bf1b6408aa7020f",
    "interleaved_4waves": "88d23606df94dacab987178a8af2c2fda908b10806efd1b7f65d07e0717cfa9f",
    "interleaved_canonical": "8e1bb5b182909ef3aea51bb4227348d750ccdff4dd2c4d2075b518b505cda1fd",
    "interleaved_prefetch_canonical_mma_interleaved": "b4962c098f26478783291db29b104ba266fd35ce5fa74d0d72751d5c94ab8fe6",
    "interleaved_prefetch_interleaved_mma_canonical": "8edd4e7cfac710c26cf8bc2b050a053ffe3b5dee5ac6a6d0b3ba29de204038d1",
    "interleaved_single_buffer": "031a43daf44298e98c9938ab7ba3deded679a520790834c7bef6b40aba9e2e2d",
    "interleaved_reg_prefetch": "1632c651c726192bc44af10488fb79032e36b1b1b54a781924ca3c6a8106276b",
    "interleaved_mac_prio": "a6ac05ed1fea8d6e694ce39ff63ade13c6dd59fa9e71818fbadd0862a3be22b1",
    "interleaved_pad": "d50aab4ed7c3e16c3b4b445645aec190fdf72657ab4fb52a24ceba1ef50ebc0b",
    "interleaved_canonical_pad": "b727731359881c8a49fb638394c70399f15fc8d4ea56564d9e283fcbdeaf27a7",
    "interleaved_builtin_swizzle": "354a4d3676ebe1a537d77409dff6c8011fd66e06bdfc58567524fbab46020702",
    "interleaved_b32_swizzle": "e7fa12bae87575cb3e4a1a6c75f817f9a39b455b5c0c2db2c9127f4a3c8f8051",
    "crc": "0f8010d3ea624f2632ee0817277c351678053661411f4940123da1882eae7e8a",
    "crc_ab_swap": "432d5745c37c5540caf5de3e7bc80bca18f55ff78bfdbbaec39761ef3b7522f7",
    "crc_single_buffer": "183913dd6a15eb8daef39276ba9c7ec9d208e6739eefe8163d07eb0fffa888e8",
    "crc_b64_swizzle": "aa033e17839d602d60631cbc0c6aeca16edf945ca20bf9f7f603b14b899ef677",
    "probe_store": "3f9b83e252a428a2ffe315a23da9498b79e82dedc876ed9b84a831a050a8f25b",
    "probe_read": "d930fd45c12c319eab583164fc344a6549d60dc5d205b4239542d60240c11b65",
    "probe_read_pad": "93dbf47120476da162dd245e9435f7a79384e20e6ffbf678e372ea63b6898ded",
    "probe_store_narrow": "10781a2daff1c9ce59b9e35b88fdf35cd577677c26411f639aee3951f7233535",
}


def _ir_sha256(label: str) -> str:
    return hashlib.sha256(print_ir(_CONFIGS[label]()).encode()).hexdigest()


def test_every_tracked_configuration_has_a_stored_hash() -> None:
    assert sorted(_GOLDEN) == sorted(_CONFIGS), (
        "the stored hashes and the tracked configurations disagree: "
        f"no hash for {sorted(set(_CONFIGS) - set(_GOLDEN))}, "
        f"hash for no configuration {sorted(set(_GOLDEN) - set(_CONFIGS))}"
    )


@pytest.mark.parametrize("label", list(_CONFIGS))
def test_demo_ir_matches_its_snapshot(label: str) -> None:
    actual = _ir_sha256(label)
    assert actual == _GOLDEN.get(label), (
        f"the IR of tiling demo configuration {label!r} changed.\n"
        f"  stored sha256 {_GOLDEN.get(label)}\n"
        f"  actual sha256 {actual}\n"
        "If the change is intended, regenerate the hashes (`python <this file>`), replace this "
        "configuration's entry and give the reason in the commit message; otherwise find the change."
    )


if (
    __name__ == "__main__"
):  # regeneration helper: `python <this file>` prints fresh hashes
    print("_GOLDEN: dict[str, str] = {")
    for _label in _CONFIGS:
        print(f"    {_label!r}: {_ir_sha256(_label)!r},")
    print("}")
