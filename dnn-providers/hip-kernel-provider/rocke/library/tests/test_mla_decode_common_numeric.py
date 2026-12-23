# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU check that the IR route-split arithmetic equals its Python model.

A probe kernel built from :func:`emit_split_work` (see ``test_mla_decode_common``)
stores ``t0, t1, len, slot, direct, kv_row0`` of every (batch, split) workgroup;
the values must equal :func:`split_ranges` for random ragged batches, including
empty splits, ``len 0`` / ``len 1`` rows and ``S`` larger than the tile count.
Skips without a gfx942 / gfx950 device.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from rocke.tests.gpu import probe_device_arch

_ARCH = probe_device_arch()[0]
requires_gpu = pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="needs a gfx942 or gfx950 GPU"
)
pytestmark = pytest.mark.gpu


def _probe(spec, lens, S):
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from builders.mla.mla_decode_runner import DeviceBuffers
    from test_mla_decode_common import _probe_kernel

    B = len(lens)
    indptr = np.zeros(B + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(lens)
    launcher = KernelLauncher.from_artifact(
        compile_kernel(_probe_kernel(spec), arch=spec.arch, capture_ir_text=False)
    )
    with DeviceBuffers() as dev:
        buf = {
            n: dev.empty(256) for n in ("q", "kv", "kv_indices", "out", "lse", "part_o")
        }
        d_indptr = dev.upload(indptr)
        d_probe = dev.empty(B * S * 6 * 4)
        launcher(
            {
                **buf,
                "kv_indptr": d_indptr,
                "part_lse": d_probe,
                "sm_scale": 1.0,
                "kv_row_stride": 576,
                "num_batches": B,
                "num_splits": S,
            },
            config=LaunchConfig(grid=(1, B, S), block=(spec.threads(), 1, 1)),
        )
        got = dev.download(d_probe, (B * S, 6), np.float32)
    return got, indptr


@requires_gpu
@pytest.mark.parametrize("bn", [16, 32])
def test_emit_split_work_matches_model(bn):
    from kernels.mla._mla_decode_common import MlaDecodeSpec, split_ranges

    spec = MlaDecodeSpec(arch=_ARCH, num_heads=128, block_n=bn)
    rng = random.Random(bn)
    for S in (1, 2, 3, 7, 16):
        lens = [0, 1, bn - 1, bn, bn + 1, rng.randint(2, 3000), rng.randint(0, 600)]
        got, indptr = _probe(spec, lens, S)
        want = split_ranges(lens, S, bn)
        for b, n in enumerate(lens):
            for s, (t0, t1) in enumerate(want[b]):
                row = got[b * S + s]
                assert tuple(row[:5]) == (t0, t1, n, b * S + s, float(S == 1)), (
                    b,
                    s,
                    row,
                )
                assert row[5] == indptr[b]
