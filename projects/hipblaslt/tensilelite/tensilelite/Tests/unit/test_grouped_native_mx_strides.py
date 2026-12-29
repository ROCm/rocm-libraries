# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The MX scale strides the native grouped arguments derive from K match those
packGroupedRecords writes, up to the largest K a gemm can have."""

import numpy as np
import pytest

from gpu_test_helpers import (
    GFX_TARGET,
    assemble_kernel,
    generate_kernel_asm,
    generate_load_params,
    hip,
    init_rocisa,
    run_on_gpu,
)
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        hip is None or GFX_TARGET not in ("gfx942", "gfx950"),
        reason="requires HIP and a native grouped arguments target (gfx942 or gfx950)",
    ),
]


def k_blocks_kernel():
    """Each workgroup writes the two strides (s13, s14) of the K at its index."""
    init_rocisa()
    writer = object.__new__(KernelWriterAssembly)
    writer.sgprs = {}
    prologue = generate_load_params(
        [
            (4, 2, 0, "K values"),
            (6, 2, 8, "strides"),
            (8, 1, 16, "MX parameters"),
        ]
    )
    inner = (
        str(prologue)
        + """
  s_lshl_b32 s12, s2, 2
  s_load_dword s10, s[4:5], s12
  s_waitcnt lgkmcnt(0)
"""
        + str(writer.groupedNativeMXKBlocks(10, 8, 11, [13, 14]))
        + """
  s_mov_b64 exec, 1
  s_lshl_b32 s12, s2, 3
  v_mov_b32 v0, s12
  v_mov_b32 v2, s13
  v_mov_b32 v3, s14
  global_store_dwordx2 v0, v[2:3], s[6:7]
"""
    )
    args = (
        ("ks", 8, "global_buffer", "u32"),
        ("output", 8, "global_buffer", "u32"),
        ("params", 4, "by_value", "u32"),
    )
    return generate_kernel_asm(inner, writer, args, num_threads=64)


def mx_params(block, kBlockMultiple):
    """As hipBLASLt encodes them, with a free dimension multiple of 1."""
    return (block.bit_length() - 1) | (block * kBlockMultiple - 1) << 16


def pack_k_blocks(k, block, kBlockMultiple):
    blocks = (k + block - 1) // block
    return (blocks + kBlockMultiple - 1) // kBlockMultiple * kBlockMultiple


# (K elements per scale, K block multiple) as hipBLASLt sets them.
@pytest.mark.parametrize("block, kBlockMultiple", [(32, 4), (32, 8), (16, 8)])
def test_k_blocks_match_the_pack(block, kBlockMultiple, tmp_path):
    co = str(tmp_path / "k_blocks.co")
    assemble_kernel(k_blocks_kernel(), co)
    unit = block * kBlockMultiple
    # Each side of a scale block and of a padded block, and K where adding the
    # padding before dividing wraps.
    ks = {0, 1, block - 1, block, block + 1, unit - 1, unit, unit + 1, (1 << 31) - 1, 1 << 31}
    ks |= {(1 << 32) - d for d in (unit + 1, unit, unit - 1, block + 1, block, block - 1, 2, 1)}
    ks |= set(np.random.default_rng(6116).integers(0, 1 << 32, 64).tolist())
    ks = np.array(sorted(ks), dtype=np.uint32)
    expected = np.repeat([pack_k_blocks(int(k), block, kBlockMultiple) for k in ks], 2).astype(np.uint32)
    raw = run_on_gpu(
        co,
        expected.nbytes,
        inputs=(ks,),
        scalars=(mx_params(block, kBlockMultiple),),
        num_threads=64,
        grid=len(ks),
    )
    actual = np.frombuffer(raw, dtype=np.uint32)
    np.testing.assert_array_equal(actual.reshape(-1, 2), expected.reshape(-1, 2))
