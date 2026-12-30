# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# benchmark_implicit_gemm_conv._dxi_shell_bad: the dx_interior verify's shell
# check holds in every output dtype (the sentinel is compared bytewise).
# Host-only.

from __future__ import annotations

import numpy as np
import pytest
from rocke.numeric import storage

from benchmarks.common.benchmark_implicit_gemm_conv import (
    _DXI_SENTINEL_BYTE,
    _dxi_shell_bad,
)

_SHAPE = (1, 4, 4, 4, 8)


def _filled(dtype):
    """A stored-``dtype`` output buffer whose every byte is the sentinel."""
    zeros = storage.encode(np.zeros(_SHAPE), dtype)
    out = np.empty_like(zeros)
    out.view(np.uint8)[...] = _DXI_SENTINEL_BYTE
    return out


def _halo():
    halo = np.ones(_SHAPE[:-1], dtype=bool)
    halo[:, 1:3, 1:3, 1:3] = False
    return halo


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_untouched_shell_passes_in_every_dtype(dtype):
    out = _filled(dtype)
    halo = _halo()
    out[~halo] = storage.encode(np.full(out[~halo].shape, 1.5), dtype)  # interior
    assert _dxi_shell_bad(out, halo, zero=False) == 0
    out[0, 0, 0, 0, 3] = storage.encode(np.array(2.0), dtype)  # one shell voxel
    assert _dxi_shell_bad(out, halo, zero=False) == 1


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_zero_fill_shell(dtype):
    out = storage.encode(np.zeros(_SHAPE), dtype)
    halo = _halo()
    out[~halo] = storage.encode(np.full(out[~halo].shape, 1.5), dtype)
    assert _dxi_shell_bad(out, halo, zero=True) == 0
    out[0, 3, 3, 3, 0] = storage.encode(np.array(1.0), dtype)
    assert _dxi_shell_bad(out, halo, zero=True) == 1
