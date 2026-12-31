# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the scalar-FMA implicit-GEMM forward convolution dispatcher
(:mod:`dispatch.conv_fwd_fma_igemm`).

* what is registered, and the declared-coverage invariants of the registry;
* ``algorithm="auto"`` picks the fitted-tile candidate and never a pinned tile;
* the fitted tile follows one group's output channels and, on the arches the
  kernel was timed on, the multiprocessors of the request's device;
* the sweep entry points list the pinned tiles, and the pinned request of each
  sweep result selects the binary that ran;
* the request reaches the spec, the grid, the block and the kernel arguments;
* the refusals, each with its reason.
"""

from __future__ import annotations

import dataclasses

import pytest

from dispatch import conv_fwd_fma_igemm as fd
from kernels.common.conv_fwd_fma_igemm import (
    BLOCK_SIZE,
    TILE_M,
    TILE_N_CHOICES,
    ConvFwdFmaIgemmSpec,
    conv_fwd_fma_igemm_signature,
)
from rocke.core.arch import ArchTarget, known_arches, listed_arch_for
from rocke.dispatch.core import PinRefused

_ARCH = "gfx1151"
_SERVED_ARCHES = (
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    "gfx1100",
    "gfx1151",
    "gfx1201",
)
_PINNED_NAMES = tuple(f"conv_fwd_fma_igemm_n{tile_n}" for tile_n in TILE_N_CHOICES)


def _req(**kw):
    fields = dict(N=2, C=64, K=96, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1, arch=_ARCH)
    fields.update(kw)
    return fd.ConvFwdFmaIgemmRequest(**fields)


def _req_3d(**kw):
    fields = dict(Di=8, Z=3, stride_d=2, pad_d=1, dilation_d=1)
    fields.update(kw)
    return _req(**fields)


def _pin(req, tile_n):
    return dataclasses.replace(
        req, algorithm=fd.PINNED_TILE_ALGORITHM, spec_id=f"n{tile_n}"
    )


# ---------------------------------------------------------------------------
# Registration and declared coverage
# ---------------------------------------------------------------------------


def test_registered_candidates():
    candidates = fd.conv_fwd_fma_igemm_candidates()
    assert [c.name for c in candidates] == [*_PINNED_NAMES, "conv_fwd_fma_igemm"]
    fitted = candidates[-1]
    assert (fitted.algorithm, fitted.spec_id) == (
        fd.FITTED_TILE_ALGORITHM,
        "fitted_tile",
    )
    assert not fitted.opt_in
    for candidate, tile_n in zip(candidates, TILE_N_CHOICES):
        assert candidate.opt_in
        assert candidate.algorithm == fd.PINNED_TILE_ALGORITHM
        assert candidate.spec_id == f"n{tile_n}"
        assert candidate.priority < fitted.priority
    for candidate in candidates:
        assert candidate.family == "conv_fwd_fma_igemm"
        assert candidate.abi_version == fd.CONV_FWD_FMA_IGEMM_ABI_VERSION
        assert candidate.capability is not None


def test_no_candidate_admits_an_architecture_it_did_not_declare():
    for candidate in fd.conv_fwd_fma_igemm_candidates():
        for arch in known_arches():
            if listed_arch_for(arch, candidate.capability.arches) is not None:
                continue
            ok, why = candidate.admits(_req(arch=arch))
            assert not ok, f"{candidate.name} wrongly admits {arch}"
            assert why.startswith("capability: arch "), why


def test_candidates_span_a_single_wave_size():
    for candidate in fd.conv_fwd_fma_igemm_candidates():
        waves = {ArchTarget.from_gfx(a).wave_size for a in candidate.capability.arches}
        assert waves == {32}, f"{candidate.name} straddles {waves}"


def test_for_arch_agrees_with_what_each_candidate_declares():
    for arch in known_arches():
        declared = {
            c.name
            for c in fd.conv_fwd_fma_igemm_candidates()
            if listed_arch_for(arch, c.capability.arches) is not None
        }
        registered = {c.name for c in fd.CONV_FWD_FMA_IGEMM_REGISTRY.for_arch(arch)}
        assert registered == declared, arch


@pytest.mark.parametrize("arch", _SERVED_ARCHES)
def test_every_candidate_is_reachable_on_a_served_arch(arch):
    req = _req(arch=arch)
    assert fd.dispatch_conv_fwd_fma_igemm(req).candidate.name == "conv_fwd_fma_igemm"
    for tile_n, name in zip(TILE_N_CHOICES, _PINNED_NAMES):
        assert fd.dispatch_conv_fwd_fma_igemm(_pin(req, tile_n)).candidate.name == name


def test_manifest_names_the_declared_coverage():
    manifest = fd.CONV_FWD_FMA_IGEMM_REGISTRY.coverage()["candidates"]
    assert len(manifest) == 1 + len(TILE_N_CHOICES)
    for entry in manifest:
        capability = entry["capability"]
        assert capability["arches"] == [
            "gfx10-3-generic",
            "gfx11-generic",
            "gfx12-generic",
        ]
        assert capability["dtypes"] == ["fp32", "fp16", "bf16"]
        assert capability["layouts"] == ["NHWC", "NCHW"]


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "k, groups, tile_n",
    [
        (16, 1, 32),
        (32, 1, 32),
        (33, 1, 64),
        (64, 1, 64),
        (65, 1, 128),
        (200, 1, 128),
        (64, 2, 32),
        (256, 4, 64),
    ],
)
def test_auto_fits_the_tile_to_one_groups_output_channels(k, groups, tile_n):
    res = fd.dispatch_conv_fwd_fma_igemm(_req(K=k, G=groups))
    assert res.candidate.name == "conv_fwd_fma_igemm"
    assert res.spec.tile_n == tile_n


@pytest.mark.parametrize(
    "arch, num_cus, tile_n",
    [
        # Two compute units per multiprocessor.
        ("gfx1151", 42, 32),
        ("gfx1151", 40, 64),
        ("gfx1151", 28, 64),
        ("gfx1151", 26, 128),
        ("gfx1100", 96, 32),
        ("gfx1201", 64, 32),
        # A count the request does not carry narrows nothing.
        ("gfx1151", 0, 128),
        ("gfx1100", 0, 128),
        ("gfx1201", 0, 128),
        # Nor does one on an arch the kernel was not timed on.
        ("gfx1031", 64, 128),
        ("gfx1200", 64, 128),
        ("gfx11-generic", 96, 128),
    ],
)
def test_auto_narrows_the_tile_of_a_launch_within_the_multiprocessors(
    arch, num_cus, tile_n
):
    # 7 workgroups along the output positions: 21 at tile 32, 14 at tile 64.
    res = fd.dispatch_conv_fwd_fma_igemm(_req(N=1, arch=arch, num_cus=num_cus))
    assert res.candidate.name == "conv_fwd_fma_igemm"
    assert res.spec.tile_n == tile_n
    assert res.grid == (7, -(-96 // tile_n), 1)


@pytest.mark.parametrize(
    "arch, num_cus, fields, tile_n",
    [
        # 10 and 11 workgroups along the output positions, 2 channel tiles.
        ("gfx1151", 40, dict(Hi=35, Wi=36), 32),
        ("gfx1151", 40, dict(Hi=36, Wi=36), 64),
        # 24 and 25.
        ("gfx1100", 96, dict(Hi=55, Wi=55), 32),
        ("gfx1100", 96, dict(Hi=56, Wi=56), 64),
        # 16 and 17.
        ("gfx1201", 64, dict(Hi=45, Wi=45), 32),
        ("gfx1201", 64, dict(Hi=46, Wi=45), 64),
        # 7 workgroups along the output positions, 2 groups of 2 channel tiles.
        ("gfx1151", 40, dict(K=128, G=2), 64),
        ("gfx1100", 96, dict(K=128, G=2), 32),
        ("gfx1201", 64, dict(K=128, G=2), 32),
    ],
)
def test_the_multiprocessor_count_is_inclusive_and_counts_the_groups(
    arch, num_cus, fields, tile_n
):
    req = _req(**{**dict(N=1, K=64, arch=arch, num_cus=num_cus), **fields})
    assert fd.dispatch_conv_fwd_fma_igemm(req).spec.tile_n == tile_n


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16", "FP16"])
@pytest.mark.parametrize(
    "layout, channels_last", [("NHWC", True), ("NCHW", False), ("nchw", False)]
)
def test_element_type_and_layout_reach_the_spec(dtype, layout, channels_last):
    spec = fd.dispatch_conv_fwd_fma_igemm(_req(dtype=dtype, layout=layout)).spec
    assert spec.dtype == dtype.lower()
    assert spec.channels_last is channels_last


@pytest.mark.parametrize(
    "tail",
    [
        dict(),
        dict(has_bias=True),
        dict(has_bias=True, has_act=True),
        dict(has_bias=True, has_act=True, has_residual=True),
    ],
)
def test_fused_tail_reaches_the_spec_and_the_signature(tail):
    res = fd.dispatch_conv_fwd_fma_igemm(_req(**tail))
    expected = ConvFwdFmaIgemmSpec(tile_n=128, **tail)
    assert res.spec == expected
    assert list(res.signature) == conv_fwd_fma_igemm_signature(expected)
    kernel = res.build()
    assert kernel.name == expected.kernel_name()


def test_grid_and_block():
    req = _req(N=3, K=200, G=1, Hi=30, Wi=17, stride_h=2)
    res = fd.dispatch_conv_fwd_fma_igemm(req)
    output_points = 3 * 15 * 17
    assert res.grid == (-(-output_points // TILE_M), 2, 1)
    assert res.block == (BLOCK_SIZE, 1, 1)
    # A pinned tile changes the grid's channel axis only.
    narrow = fd.dispatch_conv_fwd_fma_igemm(_pin(req, 32))
    assert narrow.grid == (res.grid[0], 7, 1)
    grouped = fd.dispatch_conv_fwd_fma_igemm(_req(K=96, G=2))
    assert grouped.grid[1] == 2 and grouped.spec.tile_n == 64


def test_kernargs_name_the_signature_scalars():
    res = fd.dispatch_conv_fwd_fma_igemm(_req())
    scalars = [p["name"] for p in res.signature if p["type"] == "i32"]
    assert list(fd.conv_fwd_fma_igemm_kernargs(_req())) == scalars


def test_kernargs_of_a_2d_request_pass_a_unit_depth_axis():
    args = fd.conv_fwd_fma_igemm_kernargs(
        _req(N=2, C=64, K=96, Hi=28, Wi=20, Y=3, X=5, stride_h=2, pad_w=2, dilation_w=2)
    )
    assert (args["p_Di"], args["p_Z"], args["p_Do"]) == (1, 1, 1)
    assert (args["p_sD"], args["p_pD"], args["p_dD"]) == (1, 0, 1)
    assert (args["p_Hi"], args["p_Wi"], args["p_Y"], args["p_X"]) == (28, 20, 3, 5)
    assert (args["p_sH"], args["p_sW"]) == (2, 1)
    assert (args["p_pH"], args["p_pW"]) == (1, 2)
    assert (args["p_dH"], args["p_dW"]) == (1, 2)
    assert (args["p_Ho"], args["p_Wo"]) == (14, 16)
    assert (args["p_N"], args["p_C"], args["p_K"], args["p_groups"]) == (2, 64, 96, 1)


def test_3d_request():
    req = _req_3d()
    res = fd.dispatch_conv_fwd_fma_igemm(req)
    args = fd.conv_fwd_fma_igemm_kernargs(req)
    assert (args["p_Di"], args["p_Z"], args["p_Do"]) == (8, 3, 4)
    assert (args["p_sD"], args["p_pD"], args["p_dD"]) == (2, 1, 1)
    assert res.grid == (-(-(2 * 4 * 28 * 28) // TILE_M), 1, 1)
    assert req.dims()["Do"] == 4


def test_1d_request_is_a_2d_one_of_unit_height():
    req = _req(Hi=1, Y=1, pad_h=0)
    res = fd.dispatch_conv_fwd_fma_igemm(req)
    assert res.grid == (-(-(2 * 28) // TILE_M), 1, 1)
    assert fd.conv_fwd_fma_igemm_kernargs(req)["p_Ho"] == 1


# ---------------------------------------------------------------------------
# Sweep coverage
# ---------------------------------------------------------------------------


def test_auto_never_selects_a_pinned_tile():
    for k in (16, 48, 96, 400):
        res = fd.dispatch_conv_fwd_fma_igemm(_req(K=k))
        assert not res.candidate.opt_in


def test_sweep_lists_the_pinned_tiles_production_dispatch_hides():
    req = _req()
    combos = fd.registered_conv_fwd_fma_igemm_combos(req)
    assert [c.name for c, _ in combos] == [*_PINNED_NAMES, "conv_fwd_fma_igemm"]
    assert [spec.tile_n for _, spec in combos] == [*TILE_N_CHOICES, 128]
    # The fitted tile is one of the pinned ones, so the distinct specs are the
    # tile widths.
    assert [s.tile_n for s in fd.conv_fwd_fma_igemm_sweep_space(req)] == list(
        TILE_N_CHOICES
    )
    results = fd.dispatch_conv_fwd_fma_igemm_all(req)
    assert [(r.candidate.name, r.spec) for r in results] == [
        (c.name, s) for c, s in combos
    ]
    assert len({r.kernel_id.cache_key for r in results}) == len(results)


def test_a_sweep_result_request_selects_the_binary_that_ran():
    for result in fd.dispatch_conv_fwd_fma_igemm_all(_req(K=40)):
        again = fd.dispatch_conv_fwd_fma_igemm(result.request)
        assert again.candidate.name == result.candidate.name
        assert again.spec == result.spec
        assert again.kernel_id.cache_key == result.kernel_id.cache_key


@pytest.mark.parametrize("tile_n", TILE_N_CHOICES)
def test_a_pinned_request_runs_that_tile_whatever_the_channel_count(tile_n):
    for k in (16, 96, 400):
        res = fd.dispatch_conv_fwd_fma_igemm(_pin(_req(K=k), tile_n))
        assert res.candidate.name == f"conv_fwd_fma_igemm_n{tile_n}"
        assert res.spec.tile_n == tile_n
        assert res.grid[1] == -(-k // tile_n)


def test_a_spec_id_pin_without_the_algorithm_is_refused():
    with pytest.raises(PinRefused):
        fd.dispatch_conv_fwd_fma_igemm(_req(spec_id="n64"))


def test_an_unknown_pin_is_refused():
    with pytest.raises(PinRefused):
        fd.dispatch_conv_fwd_fma_igemm(_pin(_req(), 16))
    with pytest.raises(ValueError, match="request algorithm 'winograd'"):
        fd.dispatch_conv_fwd_fma_igemm(_req(algorithm="winograd"))


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields, reason",
    [
        (dict(arch="gfx942"), "capability: arch 'gfx942'"),
        (dict(dtype="fp64"), "capability: dtype 'fp64'"),
        (dict(layout="NDHWC"), "capability: layout 'NDHWC'"),
        (dict(has_act=True), "has_act requires has_bias"),
        (dict(has_bias=True, has_residual=True), "has_residual requires has_act"),
        (dict(C=64, K=64, G=64), "1 output channels per group"),
        (dict(C=64, K=60, G=4), "15 output channels per group"),
        (
            dict(K=32 * 65536, algorithm=fd.PINNED_TILE_ALGORITHM, spec_id="n32"),
            "grid y 65536",
        ),
        (dict(N=2**20, Hi=2**10, Wi=2**10, Y=1, X=1, pad_h=0, pad_w=0), "grid x"),
        (dict(C=2**20, Hi=2**12, Wi=2**12, Y=2**8, X=2**8), "reduction steps"),
    ],
)
def test_refusals_carry_their_reason(fields, reason):
    req = _req(**fields)
    with pytest.raises(ValueError, match=reason):
        fd.dispatch_conv_fwd_fma_igemm(req)


def test_the_grid_limits_are_inclusive():
    widest = TILE_N_CHOICES[-1]
    assert fd.dispatch_conv_fwd_fma_igemm(_req(K=widest * 65535)).grid[1] == 65535
    with pytest.raises(ValueError, match="grid y 65536"):
        fd.dispatch_conv_fwd_fma_igemm(_req(K=widest * 65535 + 1))


def test_a_narrow_group_is_served_ungrouped_only():
    assert fd.dispatch_conv_fwd_fma_igemm(_req(K=8)).spec.tile_n == 32
    assert fd.dispatch_conv_fwd_fma_igemm(_req(C=64, K=64, G=4)).spec.tile_n == 32


@pytest.mark.parametrize(
    "fields, reason",
    [
        (dict(N=0), "N must be positive"),
        (dict(G=0), "G must be positive"),
        (dict(stride_h=0), "stride_h must be positive"),
        (dict(dilation_w=0), "dilation_w must be positive"),
        (dict(pad_w=-1), "pad_w must not be negative"),
        (dict(num_cus=-1), "num_cus must not be negative"),
        (dict(C=64, K=96, G=5), "must both be divisible by G=5"),
        (dict(Hi=2, Y=5, pad_h=0), "degenerate output spatial dims"),
        (dict(Di=4), "3D fields must all be set or all be None"),
        (dict(Di=2, Z=5, stride_d=1, pad_d=0, dilation_d=1), "degenerate output depth"),
        (
            dict(Di=4, Z=3, stride_d=0, pad_d=1, dilation_d=1),
            "stride_d must be positive",
        ),
        (
            dict(Di=4, Z=3, stride_d=1, pad_d=-1, dilation_d=1),
            "pad_d must not be negative",
        ),
        (dict(arch="gfx0000"), "gfx0000"),
        (dict(op="conv_grouped"), "unsupported op 'conv_grouped'"),
    ],
)
def test_malformed_requests(fields, reason):
    req = _req(**fields)
    with pytest.raises(ValueError, match=reason):
        fd.dispatch_conv_fwd_fma_igemm(req)
    with pytest.raises(ValueError, match=reason):
        fd.conv_fwd_fma_igemm_kernargs(req)
    assert fd.registered_conv_fwd_fma_igemm_combos(req) == ()
    assert fd.conv_fwd_fma_igemm_sweep_space(req) == ()
    assert fd.dispatch_conv_fwd_fma_igemm_all(req) == ()
    for candidate in fd.conv_fwd_fma_igemm_candidates():
        assert not candidate.admits(req)[0]
