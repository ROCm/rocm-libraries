# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Focused CPU wiring checks for the public GDN decode dispatch result."""

from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode
from dispatch.gdn.common import GDN_ABI_VERSION
from kernels.gfx950.gdn_decode import gdn_decode_grid, gdn_decode_signature, is_valid_spec


def test_public_auto_result_is_buildable_and_launch_complete():
    result = dispatch_gdn_decode(GdnDecodeRequest(batch=16, arch="gfx950"))
    ok, why = is_valid_spec(result.spec, arch="gfx950")
    assert ok, why
    assert result.kernel_id.abi_version == GDN_ABI_VERSION
    assert result.grid == gdn_decode_grid(16, result.spec)
    assert result.block == (result.spec.block_size, 1, 1)
    assert tuple(result.signature) == tuple(gdn_decode_signature(result.spec))
    assert result.build().name == result.spec.kernel_name()


def test_public_explicit_pin_reaches_exact_tile():
    result = dispatch_gdn_decode(
        GdnDecodeRequest(
            batch=64,
            arch="gfx950",
            algorithm="warp_tiled",
            spec_id="nw4_wtk16_bpv8",
        )
    )
    assert result.candidate.spec_id == "nw4_wtk16_bpv8"
    assert (
        result.spec.num_warps,
        result.spec.warp_threads_k,
        result.spec.blocks_per_v_dim,
    ) == (4, 16, 8)
