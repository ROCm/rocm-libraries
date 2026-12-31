# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the direct-conv kernel cache: what gets built, which
cached binary is offered for which problem, and what a launch plan binds.

Nothing is compiled -- the cache is filled with placeholder HSACOs -- and no
GPU is touched.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import replace

import pytest

from benchmarks.common import direct_kernel_sweep as dks
from benchmarks.common.kernel_cache import KernelCache
from kernels.conv.direct_aot_jobs import (
    _DENSE_MFMA_DGRAD_CHANNELS,
    PYTHON_ONLY_DIRECT_VARIANTS,
    _knob_grid,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv.direct_aot_jobs import _knob_grid
from kernels.conv.direct_variants import (
    DIRECT_DGRAD_FLEX_MFMA,
    DIRECT_DGRAD_PATCH_WMMA,
    DIRECT_DGRAD_SMALLC_WMMA,
    DIRECT_DGRAD_WMMA,
    DIRECT_DW_FWD_WMMA,
    DIRECT_FWD_FLEX_MFMA,
    DIRECT_FWD_GSTREAM_WMMA,
    DIRECT_FWD_PP_MFMA,
    DIRECT_FWD_ROWSTREAM_MFMA,
    DIRECT_FWD_RR_MFMA,
    DIRECT_FWD_SMALLC_WMMA,
    DIRECT_FWD_SMALLK_WMMA,
    DIRECT_FWD_TAP1D_MFMA,
    DIRECT_FWD_TAPOUTER_WMMA,
    DIRECT_FWD_WMMA,
    DIRECT_WAVE_PARAMETRIC,
    direct_entry_wave_reason,
    direct_mfma_knobs_reason,
    direct_spec_for_problem,
    direct_spec_takes_target_wave,
)
from rocke.core.arch import ArchTarget
from rocke.runtime.packing import compile_packer
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"
# Variants the grid builds only for wave32 targets.
_WAVE32_ONLY_FWD = {
    DIRECT_FWD_WMMA,
    DIRECT_FWD_SMALLC_WMMA,
    DIRECT_FWD_SMALLK_WMMA,
    DIRECT_DW_FWD_WMMA,
    DIRECT_FWD_GSTREAM_WMMA,
    DIRECT_FWD_TAPOUTER_WMMA,
}
_WAVE32_ONLY = {
    DIRECT_DGRAD_WMMA,
    DIRECT_DGRAD_PATCH_WMMA,
    DIRECT_DGRAD_SMALLC_WMMA,
} | _WAVE32_ONLY_FWD

#: The dgrad kernels only, without the WIP dgrad via forward.
_NO_VIA_FWD = dks.PlanOptions(dgrad_via_fwd=False)


@pytest.fixture(scope="module")
def jobs():
    return dks.enumerate_direct_jobs(
        arch=_ARCH,
        target=ArchTarget.from_gfx(_ARCH),
        directions=("fwd", "dgrad", "wgrad"),
    )


def _problem(**kw) -> DirectConvProblem:
    shape = dict(
        N=2, H=28, W=28, groups=16, cpg=16, kpg=16, KH=3, KW=3, PAD=1, stride=1
    )
    shape.update(kw)
    return DirectConvProblem(**shape)


# The column-streamed depthwise kernel bounds its output rows against p_Ho
# instead of streaming them by input row, so it is the one padding-generic
# forward kernel.
# The small-channel MFMA forward kernels (gfx950) bound their windows by the
# runtime extents and take the stems' / layers' own padding ("valid" stems,
# 1x7 with column padding).
# The flattened-pixel MFMA forward (gfx950) indexes its im2col by output pixel
# and takes any padding, stride and dilation.
# The tap-reuse forward (gfx950) takes its 1 x S rows' own column padding and
# dilation.
_PADDING_GENERIC_FWD = {
    "direct_depthwise_col",
    "direct_fwd_flex_mfma",
    "direct_fwd_smallc_mfma",
    "direct_fwd_smallk_mfma",
    # rows padding 0..2 baked (pad 2: the forward over dY of a pad-0 dgrad)
    DIRECT_FWD_RR_MFMA,
    DIRECT_FWD_TAP1D_MFMA,
}


def test_forward_entries_only_use_same_padding(jobs):
    """Row-streaming forward kernels are wrong for any other padding, so none
    may be built. The non-grouped kernel bounds its rows by the runtime output
    extents; its dilated rows take the padding their workloads use. The
    ping-pong MFMA forward also takes valid padding (it bounds its tiles by
    Ho x Wo)."""
    fwd = [
        j.identity
        for j in jobs
        if j.identity.direction == "direct_fwd"
        and j.identity.algorithm not in _PADDING_GENERIC_FWD
        and not (
            j.identity.algorithm == "direct_nongrouped"
            and j.identity.dilation_h * j.identity.dilation_w > 1
        )
        and not (j.identity.algorithm == DIRECT_FWD_PP_MFMA and j.identity.pad_h == 0)
    ]
    assert fwd
    assert all(i.pad_h == (i.filter_h - 1) // 2 for i in fwd)
    assert all(i.filter_h % 2 == 1 for i in fwd)


def test_only_the_nongrouped_kernel_is_dilated(jobs):
    """On gfx950 (``_ARCH``) the non-grouped kernel and the flattened-pixel
    MFMA forward are the direct variants with dilated rows in the shipped grid
    (the 1-D tap-reuse MFMA forward has some too, but is Python-only and
    out of it); the gfx1250 WMMA variants add their own."""
    dilated = [
        j.identity for j in jobs if j.identity.dilation_h * j.identity.dilation_w > 1
    ]
    assert dilated
    assert {i.algorithm for i in dilated} == {
        "direct_nongrouped",
        DIRECT_FWD_FLEX_MFMA,
        "direct_fwd_tap1d_mfma",
    }


def test_python_only_families_stay_out_of_the_shipped_grid(jobs, monkeypatch):
    """The forward family with no C++ mirror (rowstream) and the WIP strided
    dgrad pass of the flex-MFMA kernel (dgrad_flex_mfma) are not in the grid
    ``enumerate_direct_jobs`` walks by default (the one the hipDNN packaging
    enumerates); the benchmark's ``compile_all_direct`` still builds them. The
    rr forward, its filter format and the tap-reuse forward ship (C++ mirror,
    parity and golden in place)."""
    from kernels.conv.direct_aot_jobs import direct_grid_variants
    from kernels.conv.direct_variants import DIRECT_FWD_RR_WFMT

    assert PYTHON_ONLY_DIRECT_VARIANTS == {
        DIRECT_FWD_ROWSTREAM_MFMA,
        DIRECT_DGRAD_FLEX_MFMA,
    }
    shipped = {j.identity.algorithm for j in jobs}
    assert not shipped & PYTHON_ONLY_DIRECT_VARIANTS
    assert {DIRECT_FWD_RR_MFMA, DIRECT_FWD_RR_WFMT, DIRECT_FWD_TAP1D_MFMA} <= shipped
    assert set(direct_grid_variants(True)) - set(direct_grid_variants()) == (
        PYTHON_ONLY_DIRECT_VARIANTS
    )
    assert dks.count_direct_jobs(("fwd",), _ARCH, python_only=True) > (
        dks.count_direct_jobs(("fwd",), _ARCH)
    )
    assert dks.count_direct_jobs(("dgrad",), _ARCH, python_only=True) > (
        dks.count_direct_jobs(("dgrad",), _ARCH)
    )
    # Each still has buildable jobs for the benchmark sweep.
    for variant in PYTHON_ONLY_DIRECT_VARIANTS:
        direction, caps_list = dks.DIRECT_CAPABILITIES[variant]
        assert dks._caps_jobs(_ARCH, 64, variant, direction, caps_list[0], "fp16")[1]
    seen = {}

    def enumerate_direct_jobs(**kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(dks, "enumerate_direct_jobs", enumerate_direct_jobs)
    monkeypatch.setattr(dks, "compile_jobs", lambda **kw: 0)
    dks.compile_all_direct(
        cache=None,
        arch=_ARCH,
        target=ArchTarget.from_gfx(_ARCH),
        directions=("dgrad",),
        log=lambda *_: None,
    )
    assert seen["python_only"] is True


@pytest.mark.parametrize(
    "pad, stride, dil_h, dil_w", [(1, 1, 3, 1), (4, 1, 1, 4), (2, 1, 2, 2)]
)
def test_dilated_problem_gets_only_its_dilation(cache, pad, stride, dil_h, dil_w):
    """A dilated problem is served by the non-grouped binaries baked for its
    dilation only, and an undilated one never by a dilated binary."""
    problem = _problem(
        N=8,
        H=14,
        W=14,
        groups=1,
        cpg=512,
        kpg=512,
        PAD=pad,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
    )
    plans, _ = dks.direct_plans(cache, problem, "fwd", _ARCH)
    assert plans
    assert {(p.identity.dilation_h, p.identity.dilation_w) for p in plans} == {
        (dil_h, dil_w)
    }
    (step,) = plans[0].steps
    assert step.conv_args.geom.Ho == problem.Ho and step.conv_args.geom.Wo == problem.Wo
    plans, _ = dks.direct_plans(
        cache, _problem(groups=1, cpg=512, kpg=512), "fwd", _ARCH
    )
    assert plans and all(
        p.identity.dilation_h == p.identity.dilation_w == 1 for p in plans
    )


def test_padding_generic_forward_entries_cover_other_paddings(jobs):
    pads = {
        (j.identity.filter_h, j.identity.stride_h, j.identity.pad_h)
        for j in jobs
        if j.identity.algorithm in _PADDING_GENERIC_FWD
    }
    # "valid" and "same" padding at both strides; intermediate paddings are
    # not cached.
    assert {(5, 1, 0), (5, 1, 2), (5, 2, 0), (5, 2, 2)} <= pads
    assert (5, 2, 1) not in pads


def test_every_capability_row_is_built(jobs):
    built = {
        (
            j.identity.algorithm,
            j.identity.filter_h,
            j.identity.pad_h,
            j.identity.stride_h,
            j.identity.cpg,
            j.identity.kpg,
        )
        for j in jobs
    }
    for variant, (_, caps_list) in dks.DIRECT_CAPABILITIES.items():
        if variant in PYTHON_ONLY_DIRECT_VARIANTS:
            # Built by the benchmark sweep only (the test above).
            continue
        if variant in _WAVE32_ONLY:
            # No tuning for this arch at all (see the gfx1250 test below).
            assert not any(True for _ in _knob_grid(variant, _ARCH, "fp16"))
            continue
        if not any(True for _ in _knob_grid(variant, _ARCH, "fp16")):
            # A wave32-only wgrad variant (see the gfx1250 wgrad tests below).
            continue
        for c in caps_list:
            assert (variant, c.KH, c.PAD, c.stride, c.cpg, c.kpg) in built, (variant, c)


def test_wave32_only_capability_rows_are_built_on_gfx1250():
    jobs = dks.enumerate_direct_jobs(
        arch="gfx1250",
        target=ArchTarget.from_gfx("gfx1250"),
        directions=("dgrad",),
    )
    built = {
        (
            j.identity.algorithm,
            j.identity.filter_h,
            j.identity.pad_h,
            j.identity.stride_h,
            j.identity.cpg,
            j.identity.kpg,
        )
        for j in jobs
        if j.identity.algorithm == DIRECT_DGRAD_WMMA
    }
    # Packed small groups (stride 1 and 2) bake their channel counts.
    for c in dks.DIRECT_CAPABILITIES[DIRECT_DGRAD_WMMA][1]:
        key = (DIRECT_DGRAD_WMMA, c.KH, c.PAD, c.stride, c.cpg, c.kpg)
        assert key in built, c


def test_wave32_only_fwd_capability_rows_are_built_on_gfx1250():
    jobs = dks.enumerate_direct_jobs(
        arch="gfx1250",
        target=ArchTarget.from_gfx("gfx1250"),
        directions=("fwd",),
    )
    built = {
        (
            j.identity.algorithm,
            j.identity.filter_h,
            j.identity.pad_h,
            j.identity.stride_h,
            j.identity.cpg,
            j.identity.kpg,
            j.identity.dilation_h or 1,
            j.identity.dilation_w or 1,
        )
        for j in jobs
        if j.identity.algorithm in _WAVE32_ONLY_FWD
    }
    for variant in _WAVE32_ONLY_FWD:
        for c in dks.DIRECT_CAPABILITIES[variant][1]:
            key = (variant, c.KH, c.PAD, c.stride, c.cpg, c.kpg, c.dil_h, c.dil_w)
            if variant == "direct_fwd_smallc_wmma" and c.cpg % 8 == 0:
                # Tap-major small C is register-staged (gfx12 RDNA) only.
                assert key not in built, (variant, c)
                continue
            assert key in built, (variant, c)


def test_rdna_only_smallc_rows_are_built_on_gfx1201():
    jobs = dks.enumerate_direct_jobs(
        arch="gfx1201",
        target=ArchTarget.from_gfx("gfx1201"),
        directions=("fwd",),
    )
    built = {
        (j.identity.filter_h, j.identity.pad_h, j.identity.stride_h, j.identity.cpg)
        for j in jobs
        if j.identity.algorithm == "direct_fwd_smallc_wmma"
    }
    for c in dks.DIRECT_CAPABILITIES["direct_fwd_smallc_wmma"][1]:
        if c.cpg % 8 == 0:
            assert (c.KH, c.PAD, c.stride, c.cpg) in built, c


def test_identities_are_unique(jobs):
    hashes = [j.identity.stable_hash() for j in jobs]
    assert len(hashes) == len(set(hashes))


class _InMemoryEntriesCache(KernelCache):
    """A cache whose entries are held in memory, all linked to one placeholder
    binary on disk.

    Each entry's metadata is what :meth:`KernelCache.link` would write. One
    metadata file per job is over ten thousand small files, and writing then
    parsing them outlasts the per-test timeout on slow filesystems (Windows
    CI). The tests that build their own cache cover the on-disk layout.
    ``extra_meta`` is added to every entry's metadata.
    """

    def __init__(self, root, arch, identities, extra_meta=None):
        super().__init__(root, arch)
        key = hashlib.sha256(b"placeholder").hexdigest()
        # The binary's symbol is the first identity's, as when each is put.
        self._blob = self.put_blob(key, b"placeholder", identities[0].label())
        self._metas = {
            ident: {
                "identity": ident.to_dict(),
                "blob": key,
                "hsaco_bytes": self._blob.stat().st_size,
                "kernel_name": self.blob_kernel_name(key),
                **(extra_meta or {}),
            }
            for ident in identities
        }

    def meta(self, identity):
        return self._metas.get(identity)

    def _load(self, subdir):
        # In metadata file-name order, as the on-disk walk yields them.
        return sorted(
            (
                (ident, self._blob, meta)
                for ident, meta in self._metas.items()
                if self._dir_for(ident).name == subdir
            ),
            key=lambda entry: entry[0].stable_hash(),
        )


@pytest.fixture(scope="module")
def cache(tmp_path_factory, jobs):
    """A cache holding every job with a placeholder binary.

    The tests that take it only read it (the ones that add or discard entries
    build their own), so the module shares one.
    """
    return _InMemoryEntriesCache(
        tmp_path_factory.mktemp("direct_cache"), _ARCH, [j.identity for j in jobs]
    )


def _variants(plans):
    return {p.identity.algorithm for p in plans}


def test_padding_zero_is_a_baked_value(cache):
    """PAD=0 must not read as "runtime": a same-padding binary is wrong for it."""
    plans, _ = dks.direct_plans(cache, _problem(PAD=0), "fwd", _ARCH)
    assert plans == []
    plans, _ = dks.direct_plans(cache, _problem(PAD=0), "dgrad", _ARCH)
    assert plans and all(p.identity.pad_h == 0 for p in plans)


@pytest.mark.parametrize("groups", [1, 3, 16, 48])
def test_group_count_is_runtime(cache, groups):
    """Any group count is served; only tiles that do not divide it drop out.

    The LDS-halo kernels (dense, and grouped through merging) and the dense
    LDS-DMA forwards and the dense MFMA register forwards (rr, rowstream,
    tap1d) have
    shape rules of their own -- merge degree, chunk and tile fits, channel
    blocks, groups == 1 -- so they are left out.
    """
    plans, rejected = dks.direct_plans(cache, _problem(groups=groups), "fwd", _ARCH)
    assert plans
    assert all(
        "block_groups" in why
        for ident, why in rejected
        if ident.algorithm
        not in (
            *dks._HALO_VARIANTS,
            DIRECT_FWD_PP_MFMA,
            DIRECT_FWD_FLEX_MFMA,
            DIRECT_FWD_RR_MFMA,
            DIRECT_FWD_ROWSTREAM_MFMA,
            DIRECT_FWD_TAP1D_MFMA,
        )
    )


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("groups", [3, 9])
def test_small_group_depthwise_offers_spatial(cache, groups, stride):
    """A depthwise problem with fewer groups than a wave gets the spatial
    kernel, launched for its own group count: the binary was compiled on the
    groups=8 probe, but each wave covers ``wave_size // groups`` columns of
    the real problem."""
    # At W=226 every grid differs from the one the groups=8 probe would get.
    problem = _problem(H=8, W=226, groups=groups, cpg=1, kpg=1, stride=stride)
    plans, _ = dks.direct_plans(cache, problem, "fwd", _ARCH)
    spatial = [p for p in plans if p.identity.algorithm == "direct_depthwise_spatial"]
    assert {json.loads(p.identity.knobs)["block_waves"] for p in spatial} == set(
        dks.DW_BLOCK_WAVES
    )
    for plan in spatial:
        waves = json.loads(plan.identity.knobs)["block_waves"]
        block_w = waves * (plan.identity.wave_size // groups)
        (step,) = plan.steps
        assert step.grid == (-(-problem.Wo // block_w), 1, problem.N)
        assert step.block == (waves * plan.identity.wave_size, 1, 1)
        probe_w = waves * (plan.identity.wave_size // 8)
        assert step.grid[0] != -(-problem.Wo // probe_w)


@pytest.mark.parametrize("stride", [1, 2])
def test_large_depthwise_filters_get_the_tiled_kernel(cache, stride):
    """Filters past the row-streaming grid (13x13 .. 31x31) are served by the
    output-stationary kernel, launched with one block per output-row tile.
    At stride 1 the column-streamed kernel competes with it (the spatial one
    too, but only below a wave of groups)."""
    problem = _problem(
        N=2, H=28, W=28, groups=192, cpg=1, kpg=1, KH=31, KW=31, PAD=15, stride=stride
    )
    plans, _ = dks.direct_plans(cache, problem, "fwd", _ARCH)
    expected = {"direct_depthwise_tiled"}
    if stride == 1:
        expected.add("direct_depthwise_col")
    assert plans and _variants(plans) == expected
    for plan in plans:
        if plan.identity.algorithm != "direct_depthwise_tiled":
            continue
        knobs = json.loads(plan.identity.knobs)
        (step,) = plan.steps
        assert step.grid == (
            -(-problem.Wo // knobs["block_w"]),
            -(-problem.groups // (64 * knobs["block_waves"] * knobs.get("cpl", 1))),
            problem.N * -(-problem.Ho // knobs["block_h"]),
        )


def test_no_spilling_row_streaming_depthwise_is_built(jobs):
    """A row-streaming depthwise kernel past the register file takes minutes
    to build and loses to the tiled kernel, so the grid leaves it out."""
    from kernels.common.conv_direct_grouped import (
        DirectDepthwiseSpec,
        depthwise_stream_register_reason,
    )

    stream = [j for j in jobs if j.identity.algorithm == "direct_depthwise"]
    assert stream
    for job in stream:
        caps = dks.DirectCaps(**job.caps)
        spec = DirectDepthwiseSpec(
            problem=dks.probe_problem(caps, "fp16", "direct_depthwise"),
            **job.spec_kwargs,
        )
        assert depthwise_stream_register_reason(spec) is None, job.identity.label()


_WIN = "direct_depthwise_dgrad_win"


def _win(plans):
    return [p for p in plans if p.identity.algorithm == _WIN]


@pytest.mark.parametrize("KH,PAD", [(3, 1), (7, 3), (5, 0), (11, 7)])
def test_windowed_depthwise_dgrad_serves_stride_1(cache, KH, PAD):
    """Stride-1 depthwise dgrad gets the windowed kernel beside the streaming
    one, at every padding; each plan is one dgrad-ABI launch whose grid is
    decoded from the runtime problem (row tiles of block_h, images folded by
    w_fold in the MFMA form)."""
    problem = _problem(N=3, H=13, W=17, groups=136, cpg=1, kpg=1, KH=KH, KW=KH, PAD=PAD)
    plans, _ = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    assert {_WIN, "direct_depthwise_dgrad"} <= _variants(plans)
    for plan in _win(plans):
        knobs = json.loads(plan.identity.knobs)
        (step,) = plan.steps
        assert step.buffers == ("dy", "w", "dx")
        assert [e["name"] for e in step.signature][:3] == ["A", "B", "D"]
        h_tiles = -(-problem.H // knobs["block_h"])
        if knobs.get("mfma"):
            fold = knobs["w_fold"]
            assert step.grid == (
                -(-problem.W // (32 // fold)),
                -(-problem.groups // (8 * knobs["block_waves"])),
                -(-problem.N // fold) * h_tiles,
            )
        else:
            assert step.grid == (
                -(-problem.W // knobs["block_w"]),
                -(
                    -problem.groups
                    // (64 * knobs["block_waves"] * knobs["ch_per_lane"])
                ),
                problem.N * h_tiles,
            )


def test_windowed_depthwise_dgrad_stride_2_is_mfma_only(cache):
    """Stride 2 is served by the MFMA form over the zero-upsampled dY only,
    from its own stride-2 binaries; the VALU form stays stride 1."""
    problem = _problem(groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=2, stride=2)
    plans, _ = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    win = _win(plans)
    assert win
    assert all(json.loads(p.identity.knobs).get("mfma") for p in win)
    assert all(p.identity.stride_h == 2 for p in win)


def test_windowed_depthwise_dgrad_cached_scope(jobs):
    """The cache holds the knob image of the tile policy, not a product: dot2
    exactly where it pairs taps, channel pairs only for 3x3, the MFMA form
    only for "same"-padded 3x3..9x9 and the valid 7x7, and every tile within
    the unroll budget."""
    from kernels.conv.direct_aot_jobs import DW_WIN_MFMA_VALID_CAPS

    win = [j for j in jobs if j.identity.algorithm == _WIN]
    assert win
    mfma = [j for j in win if j.spec_kwargs.get("mfma")]
    valu = [j for j in win if not j.spec_kwargs.get("mfma")]
    assert {(j.identity.filter_h, j.identity.pad_h) for j in mfma} == {
        (k, (k - 1) // 2) for k in (3, *dks.DW_WIN_MFMA_FILTERS)
    } | set(DW_WIN_MFMA_VALID_CAPS)
    for j in valu:
        kw, knobs = j.identity.filter_w, j.spec_kwargs
        assert knobs["dot2"] == (kw >= 5)
        assert knobs["ch_per_lane"] == 1 or kw == 3
        fmas = knobs["block_h"] * kw * kw * knobs["block_w"] * knobs["ch_per_lane"]
        assert fmas <= dks.DW_WIN_UNROLL_BUDGET
    # Every capability row has a binary (the smallest tile fits any filter).
    assert {(j.identity.filter_h, j.identity.pad_h) for j in valu} == {
        (c.KH, c.PAD) for c in dks.DIRECT_CAPABILITIES[_WIN][1]
    }


def test_windowed_depthwise_dgrad_mfma_needs_groups_multiple_of_8(cache):
    problem = _problem(groups=60, cpg=1, kpg=1, KH=7, KW=7, PAD=3)
    plans, rejected = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    assert _win(plans) and not any(
        json.loads(p.identity.knobs).get("mfma") for p in _win(plans)
    )
    assert any(
        "groups % 8" in why
        for ident, why in rejected
        if ident.algorithm == _WIN and json.loads(ident.knobs).get("mfma")
    )


def test_windowed_depthwise_dgrad_binary_is_found_by_identity():
    """direct_job_for_identity rebuilds a windowed job from its identity alone
    (both forms), as --compile-all does for a named kernel."""
    target = ArchTarget.from_gfx(_ARCH)
    cells = [
        job
        for caps in dks.DIRECT_CAPABILITIES[_WIN][1]
        if (caps.KH, caps.PAD) == (7, 3)
        for _, job in dks._caps_jobs(
            _ARCH, target.wave_size, _WIN, "dgrad", caps, "bf16"
        )[1]
    ]
    assert any(j.spec_kwargs.get("mfma") for j in cells)
    for job in cells:
        assert dks.direct_job_for_identity(job.identity).identity == job.identity


def test_windowed_depthwise_dgrad_wmma_cached_scope(jobs):
    """gfx1250 caches the Toeplitz form on the wave32 WMMA: 'same'-padded 3x3,
    5x5 and 7x7 (9x9 exceeds the wave32 fragment budget), with the taller 28- and
    32-row tiles on top of the MFMA grid's; the gfx950 MFMA grid keeps its
    own row tiles. Every WMMA binary is built at wave size 32."""
    from kernels.conv.direct_aot_jobs import DW_WIN_MFMA_BLOCK_H, DW_WIN_WMMA_BLOCK_H

    wmma = [
        j
        for j in dks.enumerate_direct_jobs(
            arch="gfx1250",
            target=ArchTarget.from_gfx("gfx1250"),
            directions=("dgrad",),
        )
        if j.identity.algorithm == _WIN and j.spec_kwargs.get("mfma")
    ]
    assert {(j.identity.filter_h, j.identity.pad_h) for j in wmma} == {
        (3, 1),
        (5, 2),
        (7, 3),
    }
    assert {j.spec_kwargs["block_h"] for j in wmma} == set(
        DW_WIN_MFMA_BLOCK_H + DW_WIN_WMMA_BLOCK_H
    )
    for job in wmma:
        assert job.identity.wave_size == 32
        spec = dks.make_spec(
            _WIN,
            dks.probe_problem(
                dks.DirectCaps(**job.caps), dks.DIRECT_DTYPE, _WIN, job.spec_kwargs
            ),
            job.spec_kwargs,
            job.identity.wave_size,
        )
        assert spec.wave_size == 32, job.identity.label()
    # gfx950's depthwise stride-1 grid: its own row tiles, besides the WIP tall
    # tiles of the wave64 MFMA (_dw_win_mfma_tall)
    from kernels.conv.direct_aot_jobs import _dw_win_mfma_tall

    mfma = [
        j for j in jobs if j.identity.algorithm == _WIN and j.spec_kwargs.get("mfma")
    ]
    depthwise = [
        j
        for j in mfma
        if (caps := dks.DirectCaps(**j.caps)).cpg <= 1
        and caps.stride == 1
        and (j.spec_kwargs["block_waves"], j.spec_kwargs["block_h"])
        not in _dw_win_mfma_tall(caps)
    ]
    assert {j.spec_kwargs["block_h"] for j in depthwise} == set(DW_WIN_MFMA_BLOCK_H)


def _windowed_cell_jobs(arch: str, KH: int, PAD: int):
    """The windowed depthwise dgrad jobs of one 'same'-padded filter cell."""
    target = ArchTarget.from_gfx(arch)
    return [
        job
        for caps in dks.DIRECT_CAPABILITIES[_WIN][1]
        if (caps.KH, caps.PAD) == (KH, PAD)
        for _, job in dks._caps_jobs(
            arch, target.wave_size, _WIN, "dgrad", caps, dks.DIRECT_DTYPE
        )[1]
    ]


def test_windowed_toeplitz_build_records_its_wave_size():
    """The Toeplitz form's spec takes the target's wave size, so its build
    records it like the wave-parametric variants' (direct_spec_takes_target_wave
    is the one rule for the spec, the record and the cache guard): 32 for the
    gfx1250 WMMA binaries, 64 for the gfx950 MFMA ones. The VALU form keeps
    its logical wave64 spec default and records nothing."""
    from kernels.conv.direct_aot_jobs import direct_kernel_for_job

    for arch, wave in (("gfx1250", 32), ("gfx950", 64)):
        jobs = _windowed_cell_jobs(arch, 5, 2)
        toeplitz = [j for j in jobs if j.spec_kwargs.get("mfma")]
        valu = [j for j in jobs if not j.spec_kwargs.get("mfma")]
        assert toeplitz and valu, arch
        for job in toeplitz[:2] + valu[:2]:
            assert direct_spec_takes_target_wave(_WIN, job.spec_kwargs) == bool(
                job.spec_kwargs.get("mfma")
            )
            _, meta = direct_kernel_for_job(job, arch, dks.DIRECT_DTYPE)
            expected = {"spec_wave_size": wave} if job.spec_kwargs.get("mfma") else {}
            assert meta == expected, job.identity.label()


def test_legacy_windowed_wmma_entries_are_not_launched(tmp_path):
    """The cache guard covers the Toeplitz form too: a gfx1250 entry without
    the recorded wave size is rejected with a rebuild hint, and an entry that
    records wave size 32 is offered. The VALU form's entries need no record."""
    jobs = _windowed_cell_jobs(_WAVE32_ARCH, 5, 2)
    toeplitz = [j for j in jobs if j.spec_kwargs.get("mfma")]
    assert toeplitz
    problem = _problem(H=28, W=28, groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=2)

    legacy = _wave32_cache(tmp_path / "legacy", toeplitz, None)
    plans, rejected = dks.direct_plans(legacy, problem, "dgrad", _WAVE32_ARCH)
    assert plans == []
    assert rejected and all("--compile-all" in why for _, why in rejected)
    recorded = _wave32_cache(tmp_path / "recorded", toeplitz, 32)
    plans, _ = dks.direct_plans(recorded, problem, "dgrad", _WAVE32_ARCH)
    assert plans and _variants(plans) == {_WIN}
    for plan in plans:
        (step,) = plan.steps
        waves = json.loads(plan.identity.knobs)["block_waves"]
        assert step.block == (waves * 32, 1, 1), plan.identity.label()
    assert (
        direct_entry_wave_reason(_WIN, 32, {"kernel_name": "k"}, {"mfma": False})
        is None
    )


_4C = "direct_grouped_dgrad_4c"
_FUSED = "direct_grouped_dgrad_fused"


@pytest.mark.parametrize("KH", [1, 3])
def test_dgrad_cpg4_offers_the_4c_kernel(cache, KH):
    """A stride-1 "same"-padded cpg = kpg = 4 dgrad gets the 4c kernel: one
    forward-ABI launch over the transposed problem that reads the original
    weights itself (no transform helper, no workspace), with the 4c grid
    (column tiles, group blocks, images). 3x3 also keeps the existing
    variants; a 1x1 has only the 4c one. (The dgrad kernels only: the WIP
    dgrad via forward, test_dgrad_via_fwd_runs_forward_kernels, is off.)"""
    problem = _problem(
        N=3, H=13, W=17, groups=64, cpg=4, kpg=4, KH=KH, KW=KH, PAD=KH // 2
    )
    plans, _ = dks.direct_plans(cache, problem, "dgrad", _ARCH, options=_NO_VIA_FWD)
    expected = {_4C, _FUSED}
    if KH == 3:
        expected |= {
            "direct_grouped_dgrad",
            "direct_grouped_dgrad_mfma",
            "direct_dgrad_mfma_rtc",
        }
    assert _variants(plans) == expected
    fourc = [p for p in plans if p.identity.algorithm == _4C]
    assert fourc
    for plan in fourc:
        knobs = json.loads(plan.identity.knobs)
        (step,) = plan.steps
        assert plan.workspaces == {}
        assert step.buffers == ("dy", "w", "dx")
        # Forward ABI: the A/D stride triples are the forward ones.
        names = [e["name"] for e in step.signature]
        assert "p_A_stride_n" in names and "p_dY_stride_n" not in names
        threads = (knobs["block_groups"] // 16) * 64
        if knobs["stage_rows"]:
            threads *= knobs["block_q"] // 4
        assert step.block == (threads, 1, 1)
        assert step.grid == (
            -(-problem.W // knobs["block_q"]),
            problem.groups // knobs["block_groups"],
            problem.N,
        )
        # The transposed problem: dY in, dX out (cpg and kpg swap).
        assert step.conv_args.to_launch_values(1, 2, 3, 4, 5, 6)["p_Hi"] == problem.H


def test_dgrad_cpg4_4c_cached_scope(jobs):
    """The 4c dgrad cache is the policy image: block_q in {4, 8, 16}, block
    groups in {16, 32, 64}, gathered weights, LDS-staged weights and the
    row-staged form (one q wave per 4 columns); 1x1 and 3x3, stride 1, "same"
    padding, cpg = kpg = 4."""
    fourc = [j for j in jobs if j.identity.algorithm == _4C]
    assert {
        (j.identity.filter_h, j.identity.pad_h, j.identity.stride_h) for j in fourc
    } == {(1, 0, 1), (3, 1, 1)}
    assert {(j.identity.cpg, j.identity.kpg) for j in fourc} == {(4, 4)}
    knobs = {json.dumps(j.spec_kwargs, sort_keys=True) for j in fourc}
    assert len(knobs) == len(dks.DGRAD_4C_BLOCK_Q) * len(
        dks.DGRAD_4C_BLOCK_GROUPS
    ) * len(dks.DGRAD_4C_FORMS)
    assert any(j.spec_kwargs["stage_rows"] for j in fourc)


def test_dgrad_cpg4_4c_rejects_shapes_it_cannot_serve(cache):
    """groups must divide block_groups; the rejected binaries say why."""
    problem = _problem(groups=48, cpg=4, kpg=4)
    plans, rejected = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    fourc = [p for p in plans if p.identity.algorithm == _4C]
    assert fourc
    assert all(json.loads(p.identity.knobs)["block_groups"] == 16 for p in fourc)
    assert any(
        "not divisible by block_groups" in why
        for ident, why in rejected
        if ident.algorithm == _4C
    )
    # No 4c kernel for stride 2 or a 5x5 filter (no such capability row).
    for kw in ({"stride": 2}, {"KH": 5, "KW": 5, "PAD": 2}):
        plans, _ = dks.direct_plans(
            cache, _problem(groups=64, cpg=4, kpg=4, **kw), "dgrad", _ARCH
        )
        assert _4C not in _variants(plans)


def test_dgrad_cpg4_4c_lds_forms_are_gfx950_only():
    """gfx942 has no transpose LDS reads: its 4c cache is the gathered form."""
    target = ArchTarget.from_gfx("gfx942")
    for caps in dks.DIRECT_CAPABILITIES[_4C][1]:
        cell = dks._caps_jobs("gfx942", target.wave_size, _4C, "dgrad", caps, "fp16")[1]
        assert cell
        assert not any(j.spec_kwargs["dgrad_weights_lds"] for _, j in cell)


def test_dgrad_cpg4_4c_binary_is_found_by_identity():
    target = ArchTarget.from_gfx(_ARCH)
    for caps in dks.DIRECT_CAPABILITIES[_4C][1]:
        for _, job in dks._caps_jobs(
            _ARCH, target.wave_size, _4C, "dgrad", caps, "bf16"
        )[1]:
            assert dks.direct_job_for_identity(job.identity).identity == job.identity


def _fused_knobs(job_or_plan):
    return json.loads(job_or_plan.identity.knobs)


@pytest.mark.parametrize(
    "KH,cpg,kpg", [(3, 16, 16), (3, 12, 28), (1, 32, 8), (5, 8, 20), (7, 16, 4)]
)
def test_dgrad_fused_offers_one_forward_kernel(cache, KH, cpg, kpg):
    """A stride-1 "same"-padded dgrad with channel counts in 4-channel steps
    up to 32 (cpg != kpg too) gets the fused generic kernel: one forward-ABI
    launch over the transposed problem, binding the original weights (no
    transform helper, no workspace), with the generic grid over the
    transposed problem's tiles."""
    problem = _problem(
        N=3, H=13, W=17, groups=8, cpg=cpg, kpg=kpg, KH=KH, KW=KH, PAD=KH // 2
    )
    plans, _ = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    fused = [p for p in plans if p.identity.algorithm == _FUSED]
    assert fused
    for plan in fused:
        knobs = _fused_knobs(plan)
        (step,) = plan.steps
        assert plan.workspaces == {}
        assert step.buffers == ("dy", "w", "dx")
        names = [e["name"] for e in step.signature]
        assert "p_A_stride_n" in names and "p_dY_stride_n" not in names
        assert step.block == (knobs["block_groups"] * 64, 1, 1)
        assert step.grid == (
            -(-problem.W // knobs["block_q"]),
            problem.groups // knobs["block_groups"],
            problem.N * -(-problem.H // knobs["block_h"]),
        )
        values = step.conv_args.to_launch_values(1, 2, 3, 4, 5, 6)
        # The transposed problem: dY in (kpg channels), dX out (cpg).
        assert values["p_total_c"] == problem.groups * kpg
        assert values["p_total_k"] == problem.groups * cpg


def test_dgrad_fused_cached_scope(jobs):
    """The fused cache is the generic dgrad policy's image: 16-column strips
    (32 only on 4/8-row tiles with wide channel groups), block_groups at or
    below the per-channel rule (halved for 5x5/7x7), 4..32-row tiles (4/8 for
    5x5/7x7), every tile with the row guard, fold_k32 exactly where kpg
    allows it, LDS-staged weights on gfx950 and the waves-per-EU hint only
    for the 16-wide atom forms with a small weight footprint."""
    fused = [j for j in jobs if j.identity.algorithm == _FUSED]
    assert {(j.identity.filter_h, j.identity.stride_h) for j in fused} == {
        (k, 1) for k in dks.DGRAD_FUSED_FILTERS
    }
    assert all(j.identity.pad_h == j.identity.filter_h // 2 for j in fused)
    chans = set(dks.DGRAD_FUSED_CHANNELS)
    assert {(j.identity.cpg, j.identity.kpg) for j in fused} == {
        (c, k) for c in chans for k in chans
    }
    assert any(j.identity.cpg != j.identity.kpg for j in fused)
    for j in fused:
        knobs, i = j.spec_kwargs, j.identity
        caps = dks._caps_of(i)
        assert knobs["block_groups"] <= dks._dgrad_fused_rule_block_groups(caps)
        if i.filter_h >= 5:
            assert knobs["block_h"] in dks.DGRAD_FUSED_BLOCK_H_LARGE
        else:
            assert knobs["block_h"] in dks.DGRAD_FUSED_BLOCK_H
        if knobs["block_q"] == 32:
            assert knobs["block_h"] in (4, 8)
        # Whole-image tiles leave the workgroup once the image is done.
        assert knobs.get("row_exit", False) == (
            knobs["block_h"] in dks.DGRAD_FUSED_EXIT_BLOCK_H
        )
        assert knobs["fold_k32"] == (i.kpg % 32 == 0)
        assert knobs["dgrad_weights_lds"]
        if knobs["fold_k32"]:
            assert knobs["waves_per_eu"] == 0
        if "prefetch_rows" in knobs:
            # The row-stream stack: square groups on 16-column strips, the
            # two-row prefetch, LDS-only barrier and XCD order, with the
            # column pad the staged row's width calls for (or none).
            assert i.cpg == i.kpg and knobs["block_q"] == 16
            assert knobs["prefetch_rows"] == 2
            assert knobs["lds_only_sync"] and knobs["xcd_tiles"]
            assert knobs["lds_pad"] in (0, dks.DGRAD_FUSED_LDS_PAD)
            assert not (knobs["stage_out"] and knobs["lds_pad"] == 0) or (
                knobs["block_groups"] * i.kpg * 2 % 32 != 0
            )
    assert any("prefetch_rows" in j.spec_kwargs for j in fused)
    # Low thousands per arch and dtype, not a product of every knob.
    assert len(fused) < 4000


def test_dgrad_fused_cached_scope_gfx942():
    """gfx942 has neither transpose LDS reads nor the 16x16x32 atom: its
    fused cache takes the gathered weights and 16-wide atoms throughout, and
    no row-stream stack (the XCD order is gfx950-only)."""
    target = ArchTarget.from_gfx("gfx942")
    for caps in dks.DIRECT_CAPABILITIES[_FUSED][1]:
        cell = dks._caps_jobs(
            "gfx942", target.wave_size, _FUSED, "dgrad", caps, "fp16"
        )[1]
        assert cell, caps
        for _, j in cell:
            assert not j.spec_kwargs["dgrad_weights_lds"]
            assert not j.spec_kwargs["fold_k32"]
            # The XCD row-band order is built for gfx950 only, and the
            # row-stream stack needs it.
            assert "prefetch_rows" not in j.spec_kwargs


def test_dgrad_fused_rows_fit_the_weight_register_budget():
    """A 5x5 / 7x7 row is listed only where its fused weights fit the
    preload register budget at some knob (the rest is the pre-pass's)."""
    from kernels.common.conv_direct_grouped import PRELOAD_WEIGHT_VGPR_BUDGET

    rows = dks.DIRECT_CAPABILITIES[_FUSED][1]
    assert {(c.KH, c.cpg, c.kpg) for c in rows if c.KH == 7} == {
        (7, c, k) for c in (4, 8, 12, 16) for k in (4, 8, 12, 16)
    }
    for c in rows:
        regs = c.KH * c.KW * -(-c.kpg // 16) * -(-c.cpg // 16) * 2
        assert regs <= PRELOAD_WEIGHT_VGPR_BUDGET


def test_dgrad_fused_rejects_shapes_it_cannot_serve(cache):
    """groups must divide block_groups (plan_for re-validates on the real
    shape); stride 2, a channel count off the 4-channel grid and a 9x9 filter
    have no row."""
    problem = _problem(groups=3, cpg=8, kpg=8)
    plans, rejected = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    fused = [p for p in plans if p.identity.algorithm == _FUSED]
    assert fused
    assert all(_fused_knobs(p)["block_groups"] == 1 for p in fused)
    assert any(
        "not divisible by block_groups" in why
        for ident, why in rejected
        if ident.algorithm == _FUSED
    )
    for kw in (
        {"stride": 2},
        {"cpg": 6, "kpg": 6},
        {"cpg": 64, "kpg": 64},
        {"KH": 9, "KW": 9, "PAD": 4},
        {"KH": 3, "KW": 3, "PAD": 0},
    ):
        plans, _ = dks.direct_plans(cache, _problem(**kw), "dgrad", _ARCH)
        assert _FUSED not in _variants(plans), kw


def test_dgrad_fused_binary_is_found_by_identity():
    target = ArchTarget.from_gfx(_ARCH)
    rows = dks.DIRECT_CAPABILITIES[_FUSED][1]
    for caps in rows[::7]:
        for _, job in dks._caps_jobs(
            _ARCH, target.wave_size, _FUSED, "dgrad", caps, "bf16"
        )[1]:
            assert dks.direct_job_for_identity(job.identity).identity == job.identity


def _generic_dgrad_policy_knobs(p: DirectConvProblem) -> dict:
    """The knobs the generic direct-MFMA dgrad policy picks for ``p`` (the
    fused, single-kernel form on gfx950), with a whole-image pick
    (``block_h = 0``) mapped to the cached tile height that serves it.

    A test-side statement of the policy so the enumeration can be checked
    against it until the policy itself lands in dispatch: per-channel
    block_groups (halved for 5x5/7x7, then halved until it divides groups),
    whole image or 8/4-row tiles, 32-column strips on tiled images with wide
    channel groups and enough waves, fold_k32 where kpg allows it, LDS-staged
    weights and the waves-per-EU hint on small 16-wide-atom footprints.
    """
    from kernels.common import conv_direct_grouped as dc

    caps = dks.DirectCaps(KH=p.KH, PAD=p.PAD, stride=1, cpg=p.cpg, kpg=p.kpg)
    # The short-image cost model scales by the per-channel row (unhalved).
    rule_bg = dks._dgrad_fused_rule_block_groups(replace(caps, KH=3))
    bg = dks._dgrad_fused_rule_block_groups(caps)
    while p.groups % bg:
        bg //= 2
    q_cols = -(-p.Wo // 16) * p.groups * p.N
    if p.H <= 8:
        bh = 0
    elif p.KH >= 5:
        bh = 4
    elif p.H <= 16:
        slots = 1024 * rule_bg
        costs = [
            ((h or p.H) + p.KH - 1) * max(slots, q_cols * (-(-p.H // h) if h else 1))
            for h in (0, 8, 4)
        ]
        bh = (0, 8, 4)[costs.index(min(costs))]
    else:
        bh = 4
        for h in (0, 8) if p.H <= 64 else (8,):
            if q_cols * (-(-p.H // h) if h else 1) >= 3072:
                bh = h
                break
    bq = 16
    chans = max(p.cpg, p.kpg)
    if (
        bh
        and -(-p.Wo // 32) * 32 <= -(-p.Wo // 16) * 16
        and (chans >= 16 or (p.KH >= 5 and chans >= 8))
        and -(-p.Wo // 32) * p.groups * p.N * -(-p.H // bh) >= 768
    ):
        bq = 32
    k32 = p.kpg % 32 == 0
    knobs = {
        "block_q": bq,
        "block_groups": bg,
        "block_h": bh or dc.dgrad_fused_block_h(p.H),
        "fold_k32": k32,
        "dgrad_weights_lds": True,
        "waves_per_eu": 0,
    }
    if knobs["block_h"] in dks.DGRAD_FUSED_EXIT_BLOCK_H:
        knobs["row_exit"] = True
    if not k32:
        main = dks.make_spec(_FUSED, p, knobs)
        if dc.preload_weight_vgprs(main) <= dks.DGRAD_FUSED_WPE_MAX_VGPRS:
            knobs["waves_per_eu"] = dks.DGRAD_FUSED_WPE
    return _generic_dgrad_stream_knobs(p, knobs, untiled=bh == 0)


def _fused_valid(p: DirectConvProblem, knobs: dict) -> bool:
    return dks.validate_spec(_FUSED, dks.make_spec(_FUSED, p, knobs), _ARCH)[0]


def _generic_dgrad_stream_knobs(p: DirectConvProblem, knobs: dict, untiled: bool):
    """The policy's row-stream stack on top of ``knobs`` (see
    _generic_dgrad_policy_knobs): square channel groups on 16-column strips
    in its measured box, not where waves_m = 2 is valid, only with the XCD
    row-band order valid; then the first of (pad, staged output), (pad,
    unstaged), (no pad, unstaged) that adds no launch rounds."""
    from kernels.common import conv_direct_grouped as dc

    if p.cpg != p.kpg or knobs["block_q"] != 16:
        return knobs
    if (p.Wo > 64) if untiled else (p.KH == 1 and p.cpg < 12):
        return knobs
    base = {**knobs, "prefetch_rows": 2, "lds_only_sync": True}
    if not _fused_valid(p, base) or _fused_valid(p, {**base, "waves_m": 2}):
        return knobs

    def rounds(kn):
        spec = dks.make_spec(_FUSED, p, kn)
        target = ArchTarget.from_gfx(_ARCH)
        per_cu = min(
            target.lds_capacity_bytes // dc.direct_conv_lds_bytes(spec),
            32 // (spec.threads_per_block // target.wave_size),
        )
        gx, gy, gz = dc.direct_conv_grid(spec)
        return -(-(gx * gy * gz) // (max(per_cu, 1) * 256))

    floor = rounds(base)
    stack = {**base, "xcd_tiles": True, "lds_pad": 0, "stage_out": False}
    if not _fused_valid(p, stack):
        return knobs
    pad = 8 if knobs["block_groups"] * p.kpg * 2 % 32 == 0 else 0
    for lds_pad, stage_out in ((pad, True), (pad, False)):
        cand = {**stack, "lds_pad": lds_pad, "stage_out": stage_out}
        if cand != stack and _fused_valid(p, cand) and rounds(cand) <= floor:
            return cand
    return stack


def test_dgrad_fused_policy_image_is_enumerated():
    """Every pick of the generic direct dgrad policy on a spread of grouped
    stride-1 problems is a cached identity of the fused variant, and that
    binary is valid on the problem (the guard that keeps the enumeration the
    policy's image: dispatch can only pick what was built)."""
    import random

    target = ArchTarget.from_gfx(_ARCH)
    rows = set(dks.DIRECT_CAPABILITIES[_FUSED][1])
    cached: dict = {}
    rng = random.Random(1)
    checked = streamed = 0
    for _ in range(300):
        KH = rng.choice((1, 3, 5, 7))
        p = _problem(
            N=rng.choice((1, 2, 8, 64)),
            H=rng.choice((3, 7, 8, 9, 12, 13, 15, 17, 28, 50, 64, 70)),
            W=rng.choice((5, 14, 17, 33, 64)),
            groups=rng.choice((1, 2, 3, 6, 8, 24)),
            cpg=rng.choice(dks.DGRAD_FUSED_CHANNELS),
            kpg=rng.choice(dks.DGRAD_FUSED_CHANNELS),
            KH=KH,
            KW=KH,
            PAD=KH // 2,
        )
        caps = dks.DirectCaps(KH=KH, PAD=KH // 2, stride=1, cpg=p.cpg, kpg=p.kpg)
        if caps not in rows:
            continue  # past the fused register budget: the pre-pass serves it
        if caps not in cached:
            cached[caps] = [
                json.loads(job.identity.knobs)
                for _, job in dks._caps_jobs(
                    _ARCH, target.wave_size, _FUSED, "dgrad", caps, "bf16"
                )[1]
            ]
        knobs = _generic_dgrad_policy_knobs(p)
        streamed += "prefetch_rows" in knobs
        assert knobs in cached[caps], (p, knobs)
        spec = dks.make_spec(_FUSED, p, knobs)
        assert dks.validate_spec(_FUSED, spec, _ARCH)[0], (p, knobs)
        checked += 1
    assert checked > 100
    assert streamed > 10


def _nongrouped(plans):
    return [p for p in plans if p.identity.algorithm == "direct_nongrouped"]


@pytest.mark.parametrize(
    "C,K,H,W", [(64, 64, 56, 56), (640, 640, 64, 64), (96, 352, 28, 48)]
)
def test_nongrouped_channels_are_runtime(cache, C, K, H, W):
    """One non-grouped binary per tile serves any C/K it divides."""
    problem = _problem(groups=1, cpg=C, kpg=K, H=H, W=W)
    plans = _nongrouped(dks.direct_plans(cache, problem, "fwd", _ARCH)[0])
    assert plans
    assert all(p.identity.cpg == 0 and p.identity.kpg == 0 for p in plans)
    # Only the widths a sweep for this Wo would try are offered.
    from kernels.common.conv_direct_nongrouped import tile_w_candidates

    for plan in plans:
        spec = dks.make_spec(
            "direct_nongrouped", problem, json.loads(plan.identity.knobs)
        )
        assert spec.tile_w in tile_w_candidates(problem.Wo, spec.atom_tile)
        if spec.split_c == 1:
            (step,) = plan.steps
            assert step.grid == spec.grid()
            continue
        # Split-C: the conv pass fills the fp32 workspace, the reduction
        # folds it into y.
        conv, fold = plan.steps
        assert conv.grid == spec.grid()
        assert conv.buffers == ("x", "w", "ws_split")
        assert fold.buffers == ("ws_split", "w", "y")
        assert plan.workspaces == {"ws_split": spec.workspace_bytes}


def test_every_split_kernel_has_its_reduction(jobs):
    """A split-C kernel (non-grouped, flex MFMA forward and dgrad) is useless
    without the reduction of its degree, so the grid builds one per degree
    they use -- and only those."""
    degrees = {
        json.loads(j.identity.knobs or "{}").get("split_c", 1)
        for j in jobs
        if j.identity.algorithm != "direct_split_reduce"
    } - {1}
    assert degrees
    reduces = [j for j in jobs if j.identity.algorithm == "direct_split_reduce"]
    assert {json.loads(j.identity.knobs)["split_c"] for j in reduces} == degrees
    for job in reduces:
        assert dks.direct_job_for_identity(job.identity) == job


def test_grouped_halo_serves_grouped_problems_only(cache):
    """The grouped LDS-halo kernel is offered to grouped problems, with merge
    degrees that make the merged channels fit its chunks; a dense problem gets
    the non-grouped kernel instead."""
    problem = _problem(groups=32, cpg=4, kpg=4, H=56, W=56)
    plans = dks.direct_plans(cache, problem, "fwd", _ARCH)[0]
    halo = [p for p in plans if p.identity.algorithm == "direct_grouped_halo"]
    assert halo
    for plan in halo:
        knobs = json.loads(plan.identity.knobs)
        spec = dks.make_spec("direct_grouped_halo", problem, knobs)
        assert (problem.cpg * knobs["group_merge"]) % spec.ck == 0
        assert spec.tile_k <= spec.merged_k
        (step,) = plan.steps
        assert step.grid == spec.grid()
    dense = dks.direct_plans(cache, _problem(groups=1, cpg=64, kpg=64), "fwd", _ARCH)[0]
    assert "direct_grouped_halo" not in _variants(dense)


def test_large_batch_is_split_into_launches(cache):
    """A batch whose activations pass the kernels' 32-bit buffer range runs as
    balanced per-chunk launches over windows of the same buffers."""
    problem = _problem(N=8, H=768, W=768, groups=1, cpg=256, kpg=128)
    assert dks._batch_chunks(problem) == [4, 4]
    assert dks._batch_chunks(replace(problem, N=2)) is None
    plans = _nongrouped(dks.direct_plans(cache, problem, "fwd", _ARCH)[0])
    assert plans
    in_img = 2 * 768 * 768 * 256
    out_img = 2 * 768 * 768 * 128
    for plan in plans:
        assert json.loads(plan.identity.knobs).get("split_c", 1) == 1
        assert [st.views for st in plan.steps] == [
            ((0, 4 * in_img), None, (0, 4 * out_img)),
            ((4 * in_img, 4 * in_img), None, (4 * out_img, 4 * out_img)),
        ]
        values = dks.launch_values(
            plan.steps[1], {"x": 0x1000, "w": 0x2000, "y": 0x3000}, {"w": 1 << 20}
        )
        assert values["A"] == 0x1000 + 4 * in_img
        assert values["A_bytes"] == 4 * in_img
        assert values["p_N"] == 4


@pytest.mark.parametrize("dtype", ["fp32", "tf32"])
def test_large_fp32_batch_views_use_4_byte_elements(tmp_path, dtype):
    """fp32 / tf32 store 4-byte elements, so the per-chunk windows of the
    same batch advance twice as far as fp16's and it takes three launches."""
    jobs = dks.enumerate_direct_jobs(
        arch=_ARCH,
        target=ArchTarget.from_gfx(_ARCH),
        directions=("fwd",),
        dtype=dtype,
    )
    cache = _InMemoryEntriesCache(tmp_path, _ARCH, [j.identity for j in jobs])
    problem = _problem(N=8, H=768, W=768, groups=1, cpg=256, kpg=128, dtype=dtype)
    assert dks._batch_chunks(problem) == [3, 3, 2]
    plans = _nongrouped(dks.direct_plans(cache, problem, "fwd", _ARCH)[0])
    assert plans
    in_img = 4 * 768 * 768 * 256
    out_img = 4 * 768 * 768 * 128
    for plan in plans:
        assert [st.views for st in plan.steps] == [
            ((0, 3 * in_img), None, (0, 3 * out_img)),
            ((3 * in_img, 3 * in_img), None, (3 * out_img, 3 * out_img)),
            ((6 * in_img, 2 * in_img), None, (6 * out_img, 2 * out_img)),
        ]
        values = dks.launch_values(
            plan.steps[2], {"x": 0x1000, "w": 0x2000, "y": 0x3000}, {"w": 1 << 20}
        )
        assert values["A"] == 0x1000 + 6 * in_img
        assert values["D_bytes"] == 2 * out_img
        assert values["p_N"] == 2


def test_nongrouped_grid_skips_spilling_tiles(jobs):
    """Tiles that would spill are not cached, and the cut leaves both atoms and
    both strides covered."""
    from kernels.common.conv_direct_nongrouped import (
        DirectNongroupedConvSpec,
        nongrouped_register_reason,
    )

    built = [j for j in jobs if j.identity.algorithm == "direct_nongrouped"]
    assert built
    for job in built:
        caps = dks.DirectCaps(**job.caps)
        spec = dks.make_spec(
            "direct_nongrouped",
            dks.probe_problem(caps, dks.DIRECT_DTYPE, "direct_nongrouped"),
            job.spec_kwargs,
        )
        assert nongrouped_register_reason(spec, _ARCH) is None, spec.kernel_name()
    assert {json.loads(j.identity.knobs)["atom"] for j in built} == {
        "32x32x16",
        "16x16x32",
    }
    assert {j.identity.stride_h for j in built} == {1, 2}

    # A tile filling the whole accumulator file is rejected however few waves
    # share the SIMD: it spilled in every such build on gfx950.
    full = DirectNongroupedConvSpec(
        problem=_problem(groups=1, cpg=64, kpg=256),
        tile_h=8,
        tile_w=32,
        tile_k=256,
        ck=16,
        waves_m=2,
        waves_n=2,
    )
    assert full.acc_vgprs == 256
    assert "accumulator file" in nongrouped_register_reason(full, _ARCH)


def _code_object(text: bytes, scratch: int = 0, entry: int = 0) -> bytes:
    """A minimal ELF64 code object: ``.text`` and one 64-byte ``k.kd``."""
    import struct

    kd = bytearray(64)
    struct.pack_into("<I", kd, 4, scratch)
    struct.pack_into("<q", kd, 16, entry)
    kd_addr = 0x1000
    strtab = b"\0k.kd\0"
    symtab = bytes(24) + struct.pack("<IBBHQQ", 1, 0x11, 0, 2, kd_addr, 64)
    names = [b".text", b".rodata", b".symtab", b".strtab", b".shstrtab"]
    shstrtab = b"\0" + b"".join(n + b"\0" for n in names)
    name_off = [1 + sum(len(n) + 1 for n in names[:i]) for i in range(len(names))]
    blobs = [text, bytes(kd), symtab, strtab, shstrtab]
    # (type, addr, link): .text, .rodata, .symtab -> .strtab, .strtab, .shstrtab
    kinds = [(1, 0, 0), (1, kd_addr, 0), (2, 0, 4), (3, 0, 0), (3, 0, 0)]
    body, offsets = b"", []
    for blob in blobs:
        offsets.append(64 + len(body))
        body += blob
    shoff = 64 + len(body)
    sections = bytes(64)
    for (sh_type, addr, link), off, blob, name in zip(kinds, offsets, blobs, name_off):
        sections += struct.pack(
            "<IIQQQQIIQQ", name, sh_type, 0, addr, off, len(blob), link, 0, 1, 0
        )
    header = b"\x7fELF\x02\x01\x01" + bytes(9)
    header += struct.pack(
        "<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 6, 5
    )
    return header + body + sections


def test_code_facts_read_text_descriptor_and_scratch():
    code, scratch = dks._elf_code_facts(_code_object(b"\x01\x02", scratch=12))
    assert scratch == 12
    assert len(code) == 32  # a SHA-256 digest, not the code itself
    # The entry-point offset is file layout, not code.
    assert dks._elf_code_facts(_code_object(b"\x01\x02", entry=256))[0] == (
        dks._elf_code_facts(_code_object(b"\x01\x02"))[0]
    )
    assert dks._elf_code_facts(_code_object(b"\x01\x03"))[0] != code
    assert dks._elf_code_facts(b"placeholder") is None


def _hint_pairs(jobs, kind):
    """``(waves_per_eu=None, waves_per_eu=3)`` identity pairs of one kernel kind:
    ``halo`` (grouped), ``split`` (split-C) or ``dense`` (unsplit non-grouped)."""
    by_key = {}
    for job in jobs:
        ident = job.identity
        if ident.algorithm not in dks._HALO_VARIANTS:
            continue
        knobs = json.loads(ident.knobs)
        if ident.algorithm == "direct_grouped_halo":
            this = "halo"
        else:
            this = "split" if knobs.get("split_c", 1) > 1 else "dense"
        if this != kind:
            continue
        we = knobs.pop("waves_per_eu", None)
        key = replace(ident, knobs=json.dumps(knobs, sort_keys=True))
        by_key.setdefault(key, {})[we] = ident
    return [(p[None], p[3]) for p in by_key.values() if set(p) == {None, 3}]


def test_prune_drops_spilling_and_hint_duplicate_new_entries(tmp_path, jobs):
    """A grouped-halo or split-C waves_per_eu=3 entry whose code equals its
    default twin's goes, as does one that spills; a hint that changed the code
    stays, entries without an ELF binary are left alone, and the dense unsplit
    grid is never touched."""
    (same_none, same_3), (diff_none, diff_3) = _hint_pairs(jobs, "halo")[:2]
    (spill_none, spill_3), (split_none, split_3) = _hint_pairs(jobs, "split")[:2]
    (dense_none, dense_3) = _hint_pairs(jobs, "dense")[0]
    c = KernelCache(tmp_path, _ARCH)
    binaries = {
        same_none: _code_object(b"\x01"),
        same_3: _code_object(b"\x01", entry=64),
        diff_none: _code_object(b"\x02"),
        diff_3: _code_object(b"\x03"),
        spill_none: _code_object(b"\x04", scratch=8),
        spill_3: b"placeholder",
        split_none: _code_object(b"\x05"),
        split_3: _code_object(b"\x05"),
        dense_none: _code_object(b"\x06", scratch=8),
        dense_3: _code_object(b"\x06", scratch=8),
    }
    for ident, blob in binaries.items():
        c.put(ident, blob, {"kernel_name": ident.label()})
    assert dks.prune_halo_entries(c, jobs, log=lambda _: None) == 3
    assert {i for i, _ in c.list_all("direct_fwd")} == {
        same_none,
        diff_none,
        diff_3,
        spill_3,
        split_none,
        dense_none,
        dense_3,
    }


def test_nongrouped_only_serves_one_group(cache):
    plans, rejected = dks.direct_plans(cache, _problem(groups=16), "fwd", _ARCH)
    assert not _nongrouped(plans)
    assert all(i.algorithm != "direct_nongrouped" for i, _ in rejected)
    # At stride 2 the non-grouped kernel serves one group; so do the windowed
    # MFMA forward, whose grouped form takes a 64-channel group, and the
    # flattened-pixel MFMA forward.
    plans, _ = dks.direct_plans(
        cache, _problem(groups=1, cpg=64, kpg=64, stride=2), "fwd", _ARCH
    )
    assert plans and _variants(plans) == {
        "direct_nongrouped",
        "direct_depthwise_win",
        DIRECT_FWD_FLEX_MFMA,
    }


def test_depthwise_forward_offers_col_alongside_preload(cache):
    same = _problem(groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=2, stride=2)
    plans, _ = dks.direct_plans(cache, same, "fwd", _ARCH)
    # groups == wave_size still leaves the spatial kernel one column per wave.
    assert _variants(plans) == {
        "direct_depthwise",
        "direct_depthwise_spatial",
        "direct_depthwise_col",
        "direct_depthwise_tiled",
        "direct_depthwise_win",
    }
    other = _problem(groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=0, stride=2)
    plans, _ = dks.direct_plans(cache, other, "fwd", _ARCH)
    assert _variants(plans) == {"direct_depthwise_col"}
    # The row tile is a capability: the grid follows the runtime height.
    for plan in plans:
        (step,) = plan.steps
        knobs = json.loads(plan.identity.knobs)
        n_h_tiles = -(-other.Ho // knobs["block_h"])
        assert step.grid[2] == other.N * n_h_tiles


def test_capabilities_outside_the_list_are_not_served(cache):
    # The baked-channel grouped kernels cover cpg in {4, 8, 16, 32} at stride
    # 1 (and the windowed MFMA forward multiples of 8 up to 64); anything else
    # grouped is left to the runtime-channel LDS-halo kernel.
    for problem in (_problem(cpg=12, kpg=12), _problem(cpg=12, kpg=12, stride=2)):
        plans = dks.direct_plans(cache, problem, "fwd", _ARCH)[0]
        assert plans
        assert _variants(plans) == {"direct_grouped_halo"}
    # A filter no fwd row carries has no kernel at all.
    assert dks.direct_plans(cache, _problem(KH=5, KW=5, PAD=2), "fwd", _ARCH)[0] == []


def test_dgrad_stride1_offers_mfma_pipeline_and_scalar(cache):
    plans, _ = dks.direct_plans(cache, _problem(), "dgrad", _ARCH, options=_NO_VIA_FWD)
    # cpg = kpg = 16 has the fixed-channel MFMA entries and also the
    # runtime-channel ones (one K-atom, one M-tile), the single-kernel
    # fused-weight generic dgrad, and the grouped windowed MFMA dgrad (WIP,
    # cpg = kpg a multiple of 8).
    assert _variants(plans) == {
        "direct_grouped_dgrad",
        "direct_grouped_dgrad_mfma",
        "direct_dgrad_mfma_rtc",
        _FUSED,
        _WIN,
    }
    for plan in plans:
        if plan.identity.algorithm not in (
            "direct_grouped_dgrad_mfma",
            "direct_dgrad_mfma_rtc",
        ):
            continue
        # transpose, then the forward compute pass reading the transposed weights
        assert [s.buffers for s in plan.steps] == [
            ("w", None, "ws_t"),
            ("dy", "ws_t", "dx"),
        ]
        assert set(plan.workspaces) == {"ws_t"}


def test_dgrad_via_fwd_runs_forward_kernels(cache):
    """WIP: a stride-1 dgrad is also served by the cached forward kernels of
    the transposed problem, over dY; each such plan keeps the forward
    kernel's identity and writes dX."""
    native, _ = dks.direct_plans(cache, _problem(), "dgrad", _ARCH, options=_NO_VIA_FWD)
    plans, _ = dks.direct_plans(cache, _problem(), "dgrad", _ARCH)
    via = plans[len(native) :]
    assert via
    assert all(p.identity.direction == "direct_fwd" for p in via)
    assert all(p.steps[-1].buffers[2] == "dx" for p in via)


@pytest.mark.parametrize("cpg,kpg", _DENSE_MFMA_DGRAD_CHANNELS)
def test_dense_mfma_dgrad_channels_are_routed(cache, cpg, kpg):
    """Each tuned dense (cpg, kpg) row in ``_DENSE_MFMA_DGRAD_CHANNELS`` must
    reach the MFMA dgrad pipeline for a real problem with those channel
    counts, with a groups=1-compatible knob -- otherwise the row is buildable
    but never dispatched to."""
    problem = _problem(groups=1, cpg=cpg, kpg=kpg)
    plans, _ = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    mfma = [p for p in plans if p.identity.algorithm == "direct_grouped_dgrad_mfma"]
    assert mfma
    assert all(json.loads(p.identity.knobs)["block_groups"] == 1 for p in mfma)


def test_mfma_dgrad_grid_skips_spilling_preloads(jobs):
    """With waves_k > 1 the MFMA dgrad's fprop pass preloads its weights into
    registers; specs past the budget spill at the 512-VGPR ceiling, where
    comgr has produced a wrong-dX kernel. None of them is built."""
    built = [j for j in jobs if j.identity.algorithm == "direct_grouped_dgrad_mfma"]
    assert built
    for job in built:
        caps = dks.DirectCaps(**job.caps)
        probe = dks.probe_problem(caps, dks.DIRECT_DTYPE, "direct_grouped_dgrad_mfma")
        assert (
            direct_mfma_knobs_reason(probe, job.spec_kwargs) is None
        ), job.identity.label()

    # The spec that computed the wrong dX on gfx950 is rejected; halving its
    # Q tile brings it under the budget and it stays.
    problem = _problem(groups=1, cpg=48, kpg=192)
    knobs = dict(
        block_q=32,
        block_groups=1,
        block_h=8,
        waves_q=1,
        waves_k=2,
        runtime_k_loop=False,
        persistent_grid=False,
        fold_k32=True,
    )
    assert "spill" in direct_mfma_knobs_reason(problem, knobs)
    assert direct_mfma_knobs_reason(problem, dict(knobs, block_q=16)) is None


def test_dgrad_rtc_grid_skips_wide_q_heavy_preloads(jobs):
    """Runtime-channel preloading binaries with two Q subtiles per wave past
    the register cut computed a wrong dX on gfx950; none is built, and the
    plan check refuses them on an existing cache too."""
    built = [
        json.loads(j.identity.knobs)
        for j in jobs
        if j.identity.algorithm == "direct_dgrad_mfma_rtc"
    ]
    assert any(k["block_q"] == 32 and k["waves_k"] > 1 for k in built)
    for k in built:
        if k["block_q"] == 32 and k["waves_k"] > 1:
            assert dks.dgrad_rtc_vgprs(k, 3, 3) <= 216, k

    # The two binaries that failed verification on a dense 16 -> 512 bf16
    # dgrad are refused for it; their block_q 16 twins serve it.
    problem = _problem(groups=1, cpg=16, kpg=512, dtype="bf16")
    for block_h in (8, 16):
        knobs = dict(
            block_q=32,
            block_groups=1,
            block_h=block_h,
            waves_q=1,
            waves_k=2,
            runtime_k_loop=False,
            persistent_grid=False,
            fold_k32=True,
            k_atoms=16,
            m_tiles=1,
        )
        assert "wrong dX" in direct_mfma_knobs_reason(problem, knobs)
        spec, why = direct_spec_for_problem(
            "direct_dgrad_mfma_rtc", problem, knobs, _ARCH
        )
        assert spec is None and "wrong dX" in why
        assert direct_mfma_knobs_reason(problem, dict(knobs, block_q=16)) is None


@pytest.mark.parametrize(
    "direction,problem",
    [
        ("fwd", _problem()),
        ("fwd", _problem(groups=1, cpg=128, kpg=96)),
        ("fwd", _problem(groups=64, cpg=1, kpg=1, KH=7, KW=7, PAD=3, stride=2)),
        # Only the column-streamed kernel serves non-"same" forward padding.
        ("fwd", _problem(groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=0, stride=2)),
        ("dgrad", _problem(groups=64, cpg=1, kpg=1, KH=5, KW=5, PAD=0, stride=2)),
        # Stride-1 depthwise: the windowed kernel (both forms) as well.
        ("dgrad", _problem(groups=64, cpg=1, kpg=1, KH=7, KW=7, PAD=3)),
        ("dgrad", _problem(cpg=8, kpg=8, stride=2)),
        ("dgrad", _problem()),
        # cpg = kpg = 4: the 4c kernel (forward ABI, transposed problem) too.
        ("dgrad", _problem(groups=64, cpg=4, kpg=4)),
        # The fused generic dgrad: cpg != kpg, 5x5 and 1x1.
        ("dgrad", _problem(groups=6, cpg=20, kpg=8, KH=5, KW=5, PAD=2)),
        ("dgrad", _problem(groups=4, cpg=12, kpg=32, KH=1, KW=1, PAD=0)),
        ("dgrad", _problem(groups=32, cpg=4, kpg=4, KH=1, KW=1, PAD=0)),
        ("wgrad", _problem()),
        ("wgrad", _problem(groups=1, cpg=48, kpg=192, KH=5, KW=5, PAD=0)),
        # Dense MFMA dgrad (runtime channels): transforms take two scalars.
        ("dgrad", _problem(groups=1, cpg=48, kpg=192)),
        ("dgrad", _problem(groups=1, cpg=24, kpg=24)),
    ],
)
def test_plans_pack_against_their_signatures(cache, direction, problem):
    plans, _ = dks.direct_plans(cache, problem, direction, _ARCH)
    assert plans
    # the tensors (dw16: a 16-bit dW written in place), then each plan's own
    # workspaces (ws, ws_wf, ...)
    names = ["x", "w", "y", "dy", "dx", "dw", "dw16", "ws_t", "ws_coa", "ws_split"]
    names += sorted({w for p in plans for w in p.workspaces} - set(names))
    ptrs = {n: 0x1000 * (i + 1) for i, n in enumerate(names)}
    sizes = {n: 1 << 20 for n in names}
    for plan in plans:
        for step in plan.steps:
            compile_packer(step.signature)(dks.launch_values(step, ptrs, sizes))
            assert all(g > 0 for g in step.grid)


def _wgrad(plans):
    return [p for p in plans if p.identity.algorithm == "direct_wgrad"]


@pytest.mark.parametrize(
    "groups,cpg,kpg",
    [(1, 24, 24), (1, 48, 192), (1, 128, 128), (4, 64, 64), (32, 16, 16)],
)
def test_wgrad_channels_are_runtime(cache, groups, cpg, kpg):
    """One wgrad binary per knob serves any channel count its knobs fit, and
    the launch grid follows the real problem, not the probe it was built on."""
    from kernels.common.conv_direct_grouped import direct_launch_geometry

    problem = _problem(groups=groups, cpg=cpg, kpg=kpg)
    plans, rejected = dks.direct_plans(cache, problem, "wgrad", _ARCH)
    plans = _wgrad(plans)
    assert plans
    c_tiles = -(-cpg // 16)
    for plan in plans:
        assert plan.identity.cpg == 0 and plan.identity.kpg == 0
        knobs = json.loads(plan.identity.knobs)
        assert knobs["waves_c"] <= c_tiles
        (step,) = plan.steps
        assert step.buffers == ("dy", "x", "dw")
        spec = dks.make_spec("direct_wgrad", problem, knobs)
        assert spec.runtime_channels
        assert (step.grid, step.block) == direct_launch_geometry(spec)
    # Every knob combination too wide for the channels is turned away, with
    # the reason; nothing else is.
    for ident, why in rejected:
        if ident.algorithm == "direct_wgrad":
            assert json.loads(ident.knobs)["waves_c"] > c_tiles, why
    offered = {json.loads(p.identity.knobs)["waves_c"] for p in plans}
    assert 1 in offered
    if c_tiles in {w[1] for w in dks.wgrad_waves()}:
        assert c_tiles in offered


def test_wgrad_serves_valid_and_same_padding_only_at_stride_1(cache):
    for pad in (0, 1):
        plans, _ = dks.direct_plans(cache, _problem(PAD=pad), "wgrad", _ARCH)
        assert _wgrad(plans) and all(p.identity.pad_h == pad for p in plans)
    # The kernel is stride-1 only; nothing is cached for stride 2 (the other
    # wgrad variants, gather and depthwise, take it).
    assert _wgrad(dks.direct_plans(cache, _problem(stride=2), "wgrad", _ARCH)[0]) == []
    assert not [j for j in dks.DIRECT_CAPABILITIES["direct_wgrad"][1] if j.stride != 1]


def test_wgrad_needs_a_full_wave_tile_of_channels(cache):
    """cpg/kpg below the 16-wide wave tile are a per-problem rejection now."""
    plans, rejected = dks.direct_plans(
        cache, _problem(cpg=8, kpg=8, groups=32), "wgrad", _ARCH
    )
    assert not _wgrad(plans)
    assert any(i.algorithm == "direct_wgrad" for i, _ in rejected)


# ---------------------------------------------------------------------------
# Runtime-channel MFMA dgrad (direct_dgrad_mfma_rtc)
# ---------------------------------------------------------------------------


def _rtc(plans):
    return [p for p in plans if p.identity.algorithm == "direct_dgrad_mfma_rtc"]


def _jit_dgrad_mfma_combos(problem):
    """The (block_q, block_groups, block_h, waves) combos the JIT dgrad sweep
    builds for ``problem`` (benchmark_direct_conv._run_dgrad_sweep), as knobs."""
    out = set()
    for bq, bg, bh, (wq, wk, rk, pg, k32) in itertools.product(
        dks.BLOCK_Q, dks.BLOCK_GROUPS, dks.DGRAD_BLOCK_H, dks.DGRAD_WAVES
    ):
        if problem.groups % bg or bq // wq < 16:
            continue
        if k32:
            if problem.kpg % 32:
                continue
            n_atoms = problem.kpg // 32
        else:
            n_atoms = (problem.kpg + 15) // 16
        if n_atoms == 0 or n_atoms % wk:
            continue
        out.add((bq, bg, bh, wq, wk, rk, pg, k32))
    return out


@pytest.mark.parametrize(
    "groups,cpg,kpg",
    [
        (1, 48, 192),
        (1, 4, 320),
        (1, 24, 24),
        (1, 64, 128),
        (1, 16, 512),
        (4, 40, 20),
        (16, 16, 16),
    ],
)
def test_dgrad_rtc_serves_any_channels_its_tiles_fit(cache, groups, cpg, kpg):
    """One runtime-channel binary per tile count serves every channel count
    that rounds to it; the knobs offered are the JIT sweep's, less the
    duplicated runtime_k_loop splits and the configs that would spill."""
    from kernels.common.conv_direct_grouped import direct_launch_geometry

    problem = _problem(groups=groups, cpg=cpg, kpg=kpg)
    plans = _rtc(dks.direct_plans(cache, problem, "dgrad", _ARCH)[0])
    assert plans
    offered = set()
    for plan in plans:
        ident = plan.identity
        assert (ident.cpg, ident.kpg) == (0, 0)
        knobs = json.loads(ident.knobs)
        atom = 32 if knobs["fold_k32"] else 16
        assert knobs["m_tiles"] == -(-cpg // 16)
        assert knobs["k_atoms"] == (kpg // atom if knobs["fold_k32"] else -(-kpg // 16))
        offered.add(
            (
                knobs["block_q"],
                knobs["block_groups"],
                knobs["block_h"],
                knobs["waves_q"],
                knobs["waves_k"],
                knobs["runtime_k_loop"],
                knobs["persistent_grid"],
                knobs["fold_k32"],
            )
        )
        *helpers, fprop = plan.steps
        assert helpers[0].buffers == ("w", None, "ws_t")
        for step in helpers:
            assert dict(step.scalars) == {"p_cpg": cpg, "p_kpg": kpg}
            assert [a["name"] for a in step.signature][-2:] == ["p_cpg", "p_kpg"]
        # The compute pass launches on the real (transposed) problem.
        spec = dks.make_spec("direct_dgrad_mfma_rtc", problem, knobs)
        assert spec.runtime_channels
        assert (fprop.grid, fprop.block) == direct_launch_geometry(spec)
        coalesced = knobs["waves_k"] > 1 or knobs["runtime_k_loop"]
        assert fprop.buffers[1] == ("ws_coa" if coalesced else "ws_t")
        assert len(helpers) == (2 if coalesced else 1)
    jit = _jit_dgrad_mfma_combos(problem)
    assert offered <= jit
    missing = jit - offered
    for bq, bg, bh, wq, wk, rk, pg, k32 in missing:
        knobs = dict(
            block_q=bq,
            block_groups=bg,
            block_h=bh,
            waves_q=wq,
            waves_k=wk,
            runtime_k_loop=rk,
            persistent_grid=pg,
            fold_k32=k32,
            k_atoms=(kpg // 32 if k32 else -(-kpg // 16)),
            m_tiles=-(-cpg // 16),
        )
        why = (
            (wk > 1 and rk)
            # A K split's LDS reduction is per group: the spec rejects it.
            or (wk > 1 and bg > 1)
            or knobs["k_atoms"] not in dks.dgrad_rtc_k_atoms(wk, k32)
            or knobs["m_tiles"] not in dks.DGRAD_RTC_M_TILES
            or dks.dgrad_rtc_spills(knobs, 3, 3, _ARCH)
            # The preload budget the enumerator also applies: past it comgr's
            # AGPR spilling has miscomputed dX.
            or direct_mfma_knobs_reason(problem, knobs)
        )
        assert why, f"JIT config {knobs} has no cached binary"


def test_dgrad_rtc_cached_scope(jobs):
    """The tile counts built, and only binaries that fit their registers."""
    built = [
        json.loads(j.identity.knobs)
        for j in jobs
        if j.identity.algorithm == "direct_dgrad_mfma_rtc"
    ]
    assert built
    assert {k["m_tiles"] for k in built} == set(dks.DGRAD_RTC_M_TILES)
    for k in built:
        assert k["k_atoms"] in dks.dgrad_rtc_k_atoms(k["waves_k"], k["fold_k32"])
        assert not dks.dgrad_rtc_spills(k, 3, 3, _ARCH)
        assert not (k["waves_k"] > 1 and k["runtime_k_loop"])
    # One transpose binary (and its WIP tiled twin) and one reorganize binary
    # per fold_k32 serve them; the dgrad via forward (WIP) adds the
    # transposes of its other filters.
    helpers = [
        j.identity
        for j in jobs
        if j.identity.algorithm
        in ("direct_dgrad_transpose_rtc", "direct_dgrad_reorganize_rtc")
    ]
    plain, tiled = json.dumps({}), json.dumps({"tiled": True})
    assert sorted(
        (i.algorithm, i.knobs) for i in helpers if (i.filter_h, i.filter_w) == (3, 3)
    ) == sorted(
        [
            ("direct_dgrad_reorganize_rtc", json.dumps({"fold_k32": False})),
            ("direct_dgrad_reorganize_rtc", json.dumps({"fold_k32": True})),
            ("direct_dgrad_transpose_rtc", plain),
            ("direct_dgrad_transpose_rtc", tiled),
        ]
    )
    assert all(
        i.algorithm == "direct_dgrad_transpose_rtc" and i.knobs in (plain, tiled)
        for i in helpers
        if (i.filter_h, i.filter_w) != (3, 3)
    )
    assert all((i.cpg, i.kpg) == (0, 0) for i in helpers)


@pytest.mark.parametrize(
    "groups,cpg,kpg,why",
    [
        # 640 dY channels: more K-atoms than any cached binary holds.
        (1, 48, 640, "K-atoms"),
        # 80 dX channels: five M-tiles, past the cached range.
        (1, 80, 192, "M-tiles"),
        # A ragged dX channel count: the epilogue stores 4 channels per lane.
        (1, 6, 64, "kpg % 4"),
    ],
)
def test_dgrad_rtc_rejects_what_no_binary_fits(cache, groups, cpg, kpg, why):
    problem = _problem(groups=groups, cpg=cpg, kpg=kpg)
    plans, rejected = dks.direct_plans(cache, problem, "dgrad", _ARCH)
    assert not _rtc(plans)
    reasons = [r for i, r in rejected if i.algorithm == "direct_dgrad_mfma_rtc"]
    assert reasons and any(why in r for r in reasons), reasons[:3]


@pytest.mark.parametrize(
    "variant,problem",
    [
        (
            "direct_wgrad_dw",
            _problem(groups=192, cpg=1, kpg=1, stride=2, H=30, W=40),
        ),
        (
            "direct_wgrad_dw_cols",
            _problem(groups=3, cpg=1, kpg=1, KH=7, KW=7, PAD=3, stride=2, H=40, W=64),
        ),
        # A PAD 0 row: built only since the probe picks a width the kernel takes.
        ("direct_wgrad_dw_cols", _problem(groups=4, cpg=1, kpg=1, PAD=0, W=34)),
        (
            "direct_wgrad_gather",
            _problem(groups=1, cpg=3, kpg=24, stride=2, H=32, W=64),
        ),
        (
            "direct_wgrad_gather",
            _problem(groups=1, cpg=24, kpg=96, stride=2, H=30, W=40),
        ),
        (
            "direct_wgrad_dw_mfma",
            _problem(groups=192, cpg=1, kpg=1, KH=7, KW=7, PAD=3, H=56, W=56),
        ),
        # Small images: the packed-image binaries join in.
        (
            "direct_wgrad_dw_mfma",
            _problem(N=128, groups=1024, cpg=1, kpg=1, KH=7, KW=7, PAD=3, H=7, W=7),
        ),
        ("direct_wgrad_grouped_mfma", _problem(groups=32, cpg=4, kpg=4, H=56, W=56)),
        ("direct_wgrad_grouped_mfma", _problem(groups=32, cpg=8, kpg=8, H=56, W=56)),
    ],
)
def test_folded_wgrad_plans_run_the_pass_then_the_fold(cache, variant, problem):
    """A partial-slot wgrad is a two-step plan: the pass writes one slot per
    partition into the scratch ``ws`` and the fold sums them into dW. Both
    steps, and the scratch size, must agree on the partition and channel
    counts of the problem actually launched."""
    plans, _ = dks.direct_plans(cache, problem, "wgrad", _ARCH)
    plans = [p for p in plans if p.identity.algorithm == variant]
    assert plans
    names = ("dy", "x", "dw", "ws")
    ptrs = {n: 0x1000 * (i + 1) for i, n in enumerate(names)}
    sizes = {n: 1 << 20 for n in names}
    for plan in plans:
        main, fold = plan.steps
        assert main.buffers == ("dy", "x", "ws")
        assert fold.buffers == ("ws", None, "dw")
        spec = dks.make_spec(variant, problem, json.loads(plan.identity.knobs))
        assert (main.grid, main.block) == spec.launch_geometry()
        if hasattr(spec, "fold_channels"):
            channels, taps = spec.fold_channels(), spec.fold_taps()
        else:
            channels, taps = problem.groups, problem.KH * problem.KW
        assert dict(fold.scalars) == {
            "parts": spec.n_partitions(),
            "channels": channels,
        }
        assert (
            plan.workspaces
            == {"ws": spec.n_partitions() * taps * channels * 4}
            == {"ws": spec.workspace_bytes()}
        )
        # The fold's 64-output blocks cover every element of dW.
        assert fold.grid[0] * 64 >= channels * taps
        for step in plan.steps:
            compile_packer(step.signature)(dks.launch_values(step, ptrs, sizes))


def test_small_c_depthwise_wgrad_binary_bakes_its_channel_count(cache):
    """The small-C kernel bakes C, so a problem is only offered the binaries
    built for its own channel count."""
    problem = _problem(groups=3, cpg=1, kpg=1, KH=7, KW=7, PAD=3, stride=2, W=64)
    plans, rejected = dks.direct_plans(cache, problem, "wgrad", _ARCH)
    cols = [p for p in plans if p.identity.algorithm == "direct_wgrad_dw_cols"]
    assert cols
    assert all(json.loads(p.identity.knobs)["channels"] == 3 for p in cols)
    assert any(
        i.algorithm == "direct_wgrad_dw_cols" and "bakes C=" in why
        for i, why in rejected
    )


def test_run_from_cache_variants_filter():
    """``--variants`` names cache variants (DIRECT_CAPABILITIES keys)."""
    from types import SimpleNamespace

    from benchmarks.common.benchmark_direct_conv import _cache_variants

    assert _cache_variants(SimpleNamespace(variants=None)) == frozenset()
    picked = _cache_variants(
        SimpleNamespace(variants="direct_grouped_dgrad_4c, direct_grouped_dgrad_fused")
    )
    assert picked == {"direct_grouped_dgrad_4c", "direct_grouped_dgrad_fused"}
    assert picked <= set(dks.DIRECT_CAPABILITIES)
    with pytest.raises(ValueError, match="unknown direct variant"):
        _cache_variants(SimpleNamespace(variants="direct_grouped_dgrad_4c,bogus"))


def test_run_from_cache_variants_filter_can_leave_nothing():
    """A ``--variants`` filter that keeps none of a case's plans or rejections
    leaves both lists empty, and the case reports the filter rather than an
    index error or a missing cache build."""
    from types import SimpleNamespace

    from benchmarks.common.benchmark_direct_conv import (
        _filter_variants,
        _no_plan_reason,
    )

    def plan(variant):
        return SimpleNamespace(identity=SimpleNamespace(algorithm=variant))

    plans = [plan("direct_grouped_dgrad"), plan("direct_dgrad_mfma_rtc")]
    rejected = [(SimpleNamespace(algorithm="direct_grouped_dgrad_mfma"), "why")]
    keep = frozenset({"direct_grouped_dgrad_4c"})
    got_plans, got_rejected = _filter_variants(plans, rejected, keep)
    assert got_plans == [] and got_rejected == []
    why = _no_plan_reason(got_rejected, "bf16", keep)
    assert "--variants direct_grouped_dgrad_4c" in why
    assert "--compile-all" not in why
    # Unfiltered, the same empty case points at the cache build; a kept
    # rejection is reported as is.
    assert "--compile-all --dtype bf16" in _no_plan_reason([], "bf16", frozenset())
    assert _filter_variants(plans, rejected, frozenset()) == (plans, rejected)
    kept = _filter_variants(plans, rejected, frozenset({"direct_grouped_dgrad_mfma"}))
    assert kept == ([], rejected)
    assert _no_plan_reason(kept[1], "bf16", keep) == "why"


def test_run_from_cache_batch_chunks_are_balanced():
    """A problem past the 2 GiB activation limit runs as the fewest balanced
    chunks, which need not divide N; each launch binds its own slice."""
    from benchmarks.common.benchmark_direct_conv import (
        _TENSOR_LIMIT,
        _batch_chunks,
        _chunk_buffers,
    )

    # 64 channels of 1024x1024 fp16 is 128 MiB per image: 15 images fit.
    big = _problem(N=31, H=1024, W=1024, groups=1, cpg=64, kpg=64)
    per_image = 2 * 1024 * 1024 * 64
    assert (_TENSOR_LIMIT - 1) // per_image == 15
    chunks = _batch_chunks(big, "fwd")
    assert chunks == [11, 10, 10]
    # wgrad reduces over N: its chunks accumulate into one dW.
    assert _batch_chunks(big, "wgrad") == [11, 10, 10]
    assert _batch_chunks(replace(big, N=15), "fwd") == [15]
    assert _batch_chunks(replace(big, N=16), "dgrad") == [8, 8]
    # A prime N past the limit no longer degrades to one image per launch.
    assert _batch_chunks(replace(big, N=37), "fwd") == [13, 12, 12]

    inputs = {"x": None, "w": None}
    ptrs = {"x": 0x1000_0000_0000, "w": 0x2000, "y": 0x4000_0000_0000}
    sizes = {"x": 31 * per_image, "w": 4096, "y": 31 * per_image}
    n0 = 0
    for i, n in enumerate(chunks):
        p_i, s_i = _chunk_buffers(ptrs, sizes, inputs, "y", chunks, i)
        for name in ("x", "y"):
            assert p_i[name] == ptrs[name] + n0 * per_image
            assert s_i[name] == n * per_image < _TENSOR_LIMIT
        assert (p_i["w"], s_i["w"]) == (ptrs["w"], sizes["w"])
        n0 += n
    # One launch over the whole batch (a plan that rebases its activations
    # per image / segment): the i32 size kernargs take a clamped value.
    assert _chunk_buffers(ptrs, sizes, inputs, "y", [31], 0, clamp=True) == (
        ptrs,
        {k: min(v, _TENSOR_LIMIT - 1) for k, v in sizes.items()},
    )
    # Any other plan keeps its true sizes, so the kernarg packer still refuses
    # an oversized buffer instead of launching on truncated bounds.
    assert _chunk_buffers(ptrs, sizes, inputs, "y", [31], 0) == (ptrs, sizes)
    small = {k: min(v, 4096) for k, v in sizes.items()}
    assert _chunk_buffers(ptrs, small, inputs, "y", [31], 0) == (ptrs, small)


def test_run_from_cache_wgrad_chunks_accumulate_into_one_dw():
    """A wgrad problem past the 2 GiB limit runs as batch chunks on slices of
    dY and X that all add into the whole dW, zeroed once; only the one-step
    plans that accumulate into dW (no fold, reduce or scratch) are offered."""
    from types import SimpleNamespace

    from benchmarks.common.benchmark_direct_conv import (
        _accumulates_dw,
        _chunk_buffers,
        _wgrad_chunk_plans,
    )

    per_image = 1 << 27
    chunks = [11, 10, 10]
    inputs = {"dy": None, "x": None}
    ptrs = {"dy": 0x1000_0000_0000, "x": 0x2000_0000_0000, "dw": 0x3000}
    sizes = {"dy": 31 * per_image, "x": 31 * per_image, "dw": 4096}
    n0 = 0
    for i, n in enumerate(chunks):
        p_i, s_i = _chunk_buffers(ptrs, sizes, inputs, "dw", chunks, i)
        for name in ("dy", "x"):
            assert p_i[name] == ptrs[name] + n0 * per_image
            assert s_i[name] == n * per_image
        assert (p_i["dw"], s_i["dw"]) == (ptrs["dw"], sizes["dw"])
        n0 += n

    class Identity(str):
        """A label standing in for a KernelIdentity (no knobs)."""

        knobs = None

    def plan(label, steps=1, workspaces=None, zeroed=()):
        return SimpleNamespace(
            label=label,
            identity=Identity(label),
            steps=(None,) * steps,
            workspaces=workspaces or {},
            zeroed=zeroed,
        )

    atomic = plan("atomic")
    two_stage = plan(
        "two_stage", steps=2, workspaces={"ws_wgrad": 64}, zeroed=("ws_wgrad",)
    )
    folded = plan("folded", steps=2, workspaces={"ws": 64})
    assert _accumulates_dw(atomic)
    assert not _accumulates_dw(two_stage) and not _accumulates_dw(folded)
    plans = [atomic, two_stage, folded]
    per_chunk = {pl.label: [pl] * len(chunks) for pl in plans}
    kept, rejected = _wgrad_chunk_plans(plans, [], per_chunk, chunks)
    assert kept == [atomic]
    assert {r[0] for r in rejected} == {"two_stage", "folded"}
    assert all("accumulates into dW" in why for _, why in rejected)
    # One launch: every plan stays.
    assert _wgrad_chunk_plans(plans, [], per_chunk, [31]) == (plans, [])


def test_measure_plans_skips_a_plan_whose_kernargs_do_not_fit(monkeypatch, capsys):
    """A kernarg past its packed width (a byte extent over 2^31 on an i32
    field) skips that plan; the sweep goes on with the next one."""
    import struct
    from types import SimpleNamespace

    from benchmarks.common import benchmark_direct_conv as bdc

    monkeypatch.setattr(dks, "launch_values", lambda st, ptrs, sizes: {"A": 0})

    class Launcher:
        def __init__(self, fits):
            self.fits = fits

        def bind(self, values, config):
            if not self.fits:
                raise struct.error("'i' format requires -2147483648 <= number")
            return lambda: None

    class Modules:
        def launcher(self, *, hsaco_path, kernel_name, signature):
            return Launcher(kernel_name != "too_big")

    measured = []

    class Stop:
        def measure(self, run, **kw):
            measured.append(run)
            return None

        def report(self, label):
            pass

    def plan(label, kernel_name):
        step = SimpleNamespace(
            hsaco_path=None, kernel_name=kernel_name, signature=None, grid=(1, 1, 1)
        )
        step.block = (64, 1, 1)
        return SimpleNamespace(
            label=label,
            steps=(step,),
            zeroed=(),
            identity=SimpleNamespace(algorithm="direct_nongrouped", knobs=None),
        )

    plans = [plan("big", "too_big"), plan("fits", "fits")]
    results, rc = bdc._measure_plans(
        args=SimpleNamespace(fast_rank=False, warmup=1, iters=1),
        plans=plans,
        modules=Modules(),
        rt=None,
        ptrs={},
        sizes={},
        inputs={},
        out_name="dw",
        out_like=None,
        out_dtype="fp32",
        ref_out=None,
        flop=1.0,
        bytes_xfer=1.0,
        stop=Stop(),
        chunks=[1],
        per_chunk={pl.label: [pl] for pl in plans},
        tol=dks.direct_verify_tol("fp16", "gfx942"),
    )
    assert (results, rc) == ([], 0)
    assert len(measured) == 1
    assert "[skip] big: kernarg does not fit" in capsys.readouterr().out


def test_measure_plans_clamps_sizes_for_one_launch_plans_only(monkeypatch, capsys):
    """Past the i32 byte range, a one-launch plan (rr with --one-launch,
    tiled wgrad l64: per-image / per-segment rebased) launches with clamped
    sizes; any other plan keeps its true sizes, so the kernarg packer refuses
    it and the sweep skips it."""
    import struct
    from types import SimpleNamespace

    from benchmarks.common import benchmark_direct_conv as bdc

    seen = {}
    current = []

    def launch_values(st, ptrs, sizes):
        seen[st.kernel_name] = dict(sizes)
        return sizes

    monkeypatch.setattr(dks, "launch_values", launch_values)

    class Launcher:
        def bind(self, values, config):
            if any(v > 2**31 - 1 for v in values.values()):
                raise struct.error("'i' format requires -2147483648 <= number")
            return lambda: None

    class Modules:
        def launcher(self, *, hsaco_path, kernel_name, signature):
            return Launcher()

    class Stop:
        def measure(self, run, **kw):
            current.append(run)
            return None

        def report(self, label):
            pass

    def plan(label, algorithm, knobs=None):
        step = SimpleNamespace(
            hsaco_path=None, kernel_name=label, signature=None, grid=(1, 1, 1)
        )
        step.block = (64, 1, 1)
        return SimpleNamespace(
            label=label,
            steps=(step,),
            zeroed=(),
            identity=SimpleNamespace(algorithm=algorithm, knobs=knobs),
        )

    plans = [
        plan("other", "direct_nongrouped"),
        plan("rr", "direct_fwd_rr_mfma"),
        plan("l64", "direct_wgrad_tiled", '{"l64": true}'),
    ]
    bdc._measure_plans(
        args=SimpleNamespace(fast_rank=False, warmup=1, iters=1, one_launch=True),
        plans=plans,
        modules=Modules(),
        rt=None,
        ptrs={},
        sizes={"x": 2**31 + 4096},
        inputs={},
        out_name="y",
        out_like=None,
        out_dtype="fp32",
        ref_out=None,
        flop=1.0,
        bytes_xfer=1.0,
        stop=Stop(),
        chunks=[1],
        per_chunk={pl.label: [pl] for pl in plans},
        tol=dks.direct_verify_tol("fp16", "gfx942"),
    )
    assert seen["other"] == {"x": 2**31 + 4096}
    assert seen["rr"] == seen["l64"] == {"x": 2**31 - 1}
    assert len(current) == 2
    assert "[skip] other: kernarg does not fit" in capsys.readouterr().out


def test_run_from_cache_plans_each_chunk_size(monkeypatch):
    """Each distinct chunk size is planned on its own batch; only kernels that
    serve every chunk are offered, each launch with its chunk's plan."""
    from types import SimpleNamespace

    from benchmarks.common import benchmark_direct_conv
    from benchmarks.common.benchmark_direct_conv import _chunk_plans

    # none of these plans runs the whole batch as one launch
    monkeypatch.setattr(
        benchmark_direct_conv, "_one_launch", lambda pl, rr=False: False
    )

    seen = []

    def plan_fn(q):
        seen.append(q.N)
        # "both" serves every batch; "big" only batches of 11.
        labels = ["both", "big"] if q.N == 11 else ["both"]
        plans = [
            SimpleNamespace(label=lb, identity=lb, N=q.N, workspaces={})
            for lb in labels
        ]
        return plans, [("other", f"why {q.N}")]

    problem = _problem(N=31)
    plans, rejected, per_chunk = _chunk_plans(plan_fn, problem, [11, 10, 10])
    # the whole batch is planned too, for the one-launch plans
    assert seen == [11, 10, 31]
    assert [pl.label for pl in plans] == ["both"]
    assert [pl.N for pl in per_chunk["both"]] == [11, 10, 10]
    assert ("big", "does not serve a batch chunk of 10 images") in rejected
    assert ("other", "why 11") in rejected and ("other", "why 10") in rejected
    # One chunk: the problem itself is planned.
    plans, _, per_chunk = _chunk_plans(plan_fn, replace(problem, N=11), [11])
    assert [pl.label for pl in plans] == ["both", "big"]
    assert [pl.N for pl in per_chunk["big"]] == [11]


def test_compile_all_refuses_variants_before_checking_them(capsys):
    """``--compile-all --variants`` is refused as a mode error, whether or not
    the names are valid: --variants only filters --run-from-cache."""
    from types import SimpleNamespace

    from benchmarks.common.benchmark_direct_conv import _cache_dispatch

    for names in ("direct_grouped_dgrad_4c", "bogus"):
        args = SimpleNamespace(compile_all=True, variants=names, directions=None)
        assert _cache_dispatch(args, _ARCH, []) == 2
        err = capsys.readouterr().err
        assert "--variants only filters --run-from-cache" in err
        assert "unknown direct variant" not in err


# ---------------------------------------------------------------------------
# A wave32 target (gfx1250): the wave-parametric depthwise forward kernels
# and the wave32-only WMMA ones exist there, built and launched at its wave
# size.
# ---------------------------------------------------------------------------
_WAVE32_ARCH = "gfx1250"


@pytest.fixture(scope="module")
def wave32_jobs():
    return dks.enumerate_direct_jobs(
        arch=_WAVE32_ARCH,
        target=ArchTarget.from_gfx(_WAVE32_ARCH),
        directions=("fwd",),
    )


def test_wave32_forward_builds_the_depthwise_kernels_at_its_wave_size(wave32_jobs):
    """The MFMA variants are wave64 and drop out; the depthwise ones are built
    at wave_size 32, which the identity records and the spec carries. The
    wave32-only WMMA forward kernels are built too."""
    fwd_parametric = {
        v for v in DIRECT_WAVE_PARAMETRIC if dks.DIRECT_CAPABILITIES[v][0] == "fwd"
    }
    assert {j.identity.algorithm for j in wave32_jobs} == (
        fwd_parametric | _WAVE32_ONLY_FWD
    )
    for job in wave32_jobs:
        assert job.identity.wave_size == 32
        variant = job.identity.algorithm
        caps = dks.DirectCaps(**job.caps)
        spec = dks.make_spec(
            variant,
            dks.probe_problem(caps, dks.DIRECT_DTYPE, variant, job.spec_kwargs),
            job.spec_kwargs,
            job.identity.wave_size,
        )
        assert spec.wave_size == 32, job.identity.label()


def _wave32_cache(tmp_path, jobs, spec_wave_size):
    """The wave32 jobs with placeholder binaries, held in memory (thousands
    of jobs: see :class:`_InMemoryEntriesCache`). ``spec_wave_size`` is the
    wave size the build recorded (``None``: an entry that predates the record)."""
    extra = {} if spec_wave_size is None else {"spec_wave_size": spec_wave_size}
    return _InMemoryEntriesCache(
        tmp_path, _WAVE32_ARCH, [j.identity for j in jobs], extra
    )


def test_wave32_build_records_its_wave_size(wave32_jobs):
    """The build records the wave size its binary was built at, which is what
    the run side checks before deriving a launch geometry from the identity."""
    from kernels.conv.direct_aot_jobs import direct_kernel_for_job

    job = wave32_jobs[0]
    _, meta = direct_kernel_for_job(job, _WAVE32_ARCH, dks.DIRECT_DTYPE)
    assert meta == {"spec_wave_size": 32}


def test_legacy_wave32_entries_are_not_launched(tmp_path, wave32_jobs):
    """A gfx1250 entry built before the wave size was recorded holds a binary
    built at the wave64 spec default under a wave32 identity: launching it with
    the identity's geometry would leave half of every channel tile unwritten,
    so it is rejected with a rebuild hint rather than offered."""
    jobs = [j for j in wave32_jobs if j.identity.algorithm in DIRECT_WAVE_PARAMETRIC]
    c = _wave32_cache(tmp_path, jobs, None)
    problem = _problem(H=56, W=56, groups=192, cpg=1, kpg=1)
    plans, rejected = dks.direct_plans(c, problem, "fwd", _WAVE32_ARCH)
    assert plans == []
    assert rejected and all("--compile-all" in why for _, why in rejected)


def test_conflicting_wave_size_knob_is_rejected():
    problem = _problem(groups=64, cpg=1, kpg=1)
    knobs = dict(block_w=8, block_h=2, block_waves=1, unroll_rows=False)
    with pytest.raises(ValueError, match="conflicts"):
        dks.make_spec("direct_depthwise_tiled", problem, dict(knobs, wave_size=0), 32)
    spec = dks.make_spec(
        "direct_depthwise_tiled", problem, dict(knobs, wave_size=32), 32
    )
    assert spec.wave_size == 32


@pytest.mark.parametrize("groups", [9, 192])
def test_wave32_plans_launch_wave32_blocks(tmp_path, wave32_jobs, groups):
    c = _wave32_cache(tmp_path, wave32_jobs, 32)
    problem = _problem(H=56, W=56, groups=groups, cpg=1, kpg=1)
    plans, _ = dks.direct_plans(c, problem, "fwd", _WAVE32_ARCH)
    assert plans
    assert ("direct_depthwise_spatial" in _variants(plans)) == (groups < 32)
    for plan in plans:
        (step,) = plan.steps
        waves = json.loads(plan.identity.knobs)["block_waves"]
        assert step.block == (waves * 32, 1, 1), plan.identity.label()


# ---------------------------------------------------------------------------
# gfx1250 (wave32) wgrad: image-per-block, small-C stems and depthwise, all
# two-stage (replicated fp32 scratch + a cached reduce helper)
# ---------------------------------------------------------------------------

_W32 = "gfx1250"
_W32_WGRAD = (
    "direct_wgrad",
    "direct_wgrad_small_c",
    "direct_depthwise_wgrad",
    "direct_depthwise_wgrad_wmma",
)


@pytest.fixture(scope="module")
def w32_jobs():
    return dks.enumerate_direct_jobs(
        arch=_W32, target=ArchTarget.from_gfx(_W32), directions=("wgrad",)
    )


@pytest.fixture(scope="module")
def w32_cache(tmp_path_factory, w32_jobs):
    """Every gfx1250 wgrad job with a placeholder binary, held in memory (see
    :class:`_InMemoryEntriesCache`). The tests that take it only read it, so
    the module shares one."""
    return _InMemoryEntriesCache(
        tmp_path_factory.mktemp("w32_cache"), _W32, [j.identity for j in w32_jobs]
    )


def test_w32_wgrad_rows_are_built_with_their_reduce_helpers(w32_jobs):
    from kernels.conv.direct_variants import DIRECT_WGRAD_REDUCE

    built = {
        (j.identity.algorithm, j.identity.filter_h, j.identity.pad_h)
        + (j.identity.stride_h, j.identity.cpg, j.identity.kpg)
        for j in w32_jobs
    }
    for variant in _W32_WGRAD:
        for c in dks.DIRECT_CAPABILITIES[variant][1]:
            row = (variant, c.KH, c.PAD, c.stride, c.cpg, c.kpg)
            if variant == "direct_wgrad" and c.KH > 3:
                # The image kernel's accumulators and fragments of a 5x5 tap
                # set already pass its VGPR budget: wave32 serves 3x3 only.
                assert row not in built, row
                continue
            assert row in built, row
    replicas = {
        json.loads(j.identity.knobs).get("ws_replicas", 1)
        for j in w32_jobs
        if j.identity.algorithm in _W32_WGRAD
    }
    helpers = {
        json.loads(j.identity.knobs)["ws_replicas"]
        for j in w32_jobs
        if j.identity.algorithm == DIRECT_WGRAD_REDUCE
    }
    assert helpers == replicas - {1}
    for job in w32_jobs:
        # Every job reads back off its identity (what --compile-all rebuilds).
        assert dks.direct_job_for_identity(job.identity) == job


def test_grid_caches_variant_matches_the_enumerated_jobs(w32_jobs):
    """``grid_caches_variant`` (what the depthwise wgrad numeric test gates
    on) answers exactly what the enumeration builds."""
    from kernels.conv.direct_aot_jobs import grid_caches_variant

    built = {j.identity.algorithm for j in w32_jobs}
    for variant in _W32_WGRAD:
        assert grid_caches_variant(variant, _W32) == (variant in built), variant


@pytest.mark.parametrize(
    "arch, cached",
    [
        ("gfx1151", True),
        ("gfx1201", True),
        ("gfx1250", True),
        ("gfx950", False),
        ("gfx942", False),
        ("gfx_unknown", False),
    ],
)
def test_grid_caches_depthwise_wgrad_on_the_wave32_targets(arch, cached):
    from kernels.conv.direct_aot_jobs import grid_caches_variant

    assert grid_caches_variant("direct_depthwise_wgrad", arch) is cached


def test_w32_wgrad_grid_skips_the_spilling_16_wave_register_staged_tiles(w32_jobs):
    """A block of more than 8 waves caps a wave at 256 VGPRs, which the
    register-staged multi-tile image body needs more than: those direct-epilogue
    fallbacks would spill, so they are not cached. The TDM-staged fallback of
    the same tiling fits and is still cached."""
    from kernels.conv import direct_aot_jobs as A

    image = [
        json.loads(j.identity.knobs)
        for j in w32_jobs
        if j.identity.algorithm == "direct_wgrad"
        and json.loads(j.identity.knobs).get("image_per_block")
    ]
    assert image

    def big_tiled(k):
        return (
            k["waves_k"] * k["waves_c"] > A.WGRAD_W32_UNCAPPED_WAVES
            and k["wave_tiles_k"] * k["wave_tiles_c"] > 1
        )

    assert not [k for k in image if big_tiled(k) and k["tdm_stages"] == 0]
    tdm = [k for k in image if big_tiled(k) and k["tdm_stages"]]
    assert tdm and not any(k["lds_epilogue"] for k in tdm)
    # The filter is narrow: 8-wave register-staged multi-tile bodies and
    # 16-wave single-tile ones are still built.
    assert any(
        k["waves_k"] * k["waves_c"] == A.WGRAD_W32_UNCAPPED_WAVES
        and k["wave_tiles_k"] * k["wave_tiles_c"] > 1
        and k["tdm_stages"] == 0
        for k in image
    )
    assert any(
        k["waves_k"] * k["waves_c"] > A.WGRAD_W32_UNCAPPED_WAVES
        and k["wave_tiles_k"] * k["wave_tiles_c"] == 1
        and k["tdm_stages"] == 0
        for k in image
    )


@pytest.mark.parametrize(
    "problem,variant",
    [
        (_problem(groups=1, cpg=64, kpg=64), "direct_wgrad"),
        (_problem(groups=4, cpg=32, kpg=32, PAD=0), "direct_wgrad"),
        (
            DirectConvProblem(
                N=2, H=64, W=64, groups=1, cpg=3, kpg=64, KH=7, KW=7, PAD=3, stride=2
            ),
            "direct_wgrad_small_c",
        ),
        (
            DirectConvProblem(
                N=2, H=32, W=32, groups=96, cpg=1, kpg=1, KH=3, KW=3, PAD=1, stride=2
            ),
            "direct_depthwise_wgrad",
        ),
        (
            DirectConvProblem(
                N=2, H=64, W=64, groups=1, cpg=64, kpg=3, KH=3, KW=3, PAD=1, stride=1
            ),
            "direct_wgrad_small_k",
        ),
    ],
)
def test_w32_two_stage_wgrad_plans(w32_cache, problem, variant):
    """A two-stage kernel writes the zeroed scratch, the reduce helper folds it
    into dW, and both steps pack against their signatures."""
    from kernels.conv.direct_variants import direct_wgrad_reduce_dims

    plans, _ = dks.direct_plans(w32_cache, problem, "wgrad", _W32)
    plans = [p for p in plans if p.identity.algorithm == variant]
    assert plans
    wg_m, wg_n, groups = direct_wgrad_reduce_dims(variant, problem)
    names = ("dy", "x", "dw", "ws_wgrad")
    ptrs = {n: 0x1000 * (i + 1) for i, n in enumerate(names)}
    sizes = {n: 1 << 20 for n in names}
    for plan in plans:
        replicas = json.loads(plan.identity.knobs).get("ws_replicas", 1)
        if replicas == 1:
            (step,) = plan.steps
            assert step.buffers == ("dy", "x", "dw")
            continue
        conv, fold = plan.steps
        assert conv.buffers == ("dy", "x", "ws_wgrad")
        assert fold.buffers == ("ws_wgrad", None, "dw")
        assert plan.zeroed == ("ws_wgrad",)
        assert plan.workspaces["ws_wgrad"] == 4 * groups * replicas * wg_m * wg_n
        assert dict(fold.scalars) == {"wg_M": wg_m, "wg_N": wg_n, "groups": groups}
        for step in plan.steps:
            compile_packer(step.signature)(dks.launch_values(step, ptrs, sizes))
            assert all(g > 0 for g in step.grid)


def test_w32_depthwise_wgrad_channels_are_runtime(w32_cache):
    """One depthwise binary serves every channel count its lane width divides."""
    seen = []
    for groups in (96, 384, 1536):
        problem = DirectConvProblem(
            N=2, H=16, W=16, groups=groups, cpg=1, kpg=1, KH=7, KW=7, PAD=3, stride=1
        )
        plans, _ = dks.direct_plans(w32_cache, problem, "wgrad", _W32)
        seen.append({p.identity for p in plans if "depthwise" in p.identity.algorithm})
    assert seen[0] and seen[0] == seen[1] == seen[2]


def test_w32_small_c_serves_only_its_stems(w32_cache):
    stem = dict(N=2, H=64, W=64, groups=1, cpg=3, KH=3, KW=3, PAD=1, stride=2)
    plans, _ = dks.direct_plans(
        w32_cache, DirectConvProblem(kpg=32, **stem), "wgrad", _W32
    )
    assert any(p.identity.algorithm == "direct_wgrad_small_c" for p in plans)
    # A K the cache has no stem row for (channels are baked).
    plans, _ = dks.direct_plans(
        w32_cache, DirectConvProblem(kpg=40, **stem), "wgrad", _W32
    )
    assert not any(p.identity.algorithm == "direct_wgrad_small_c" for p in plans)


@pytest.mark.parametrize(
    "cpg, kpg, PAD, stride",
    [(4, 320, 1, 1), (4, 512, 1, 1), (3, 32, 1, 1), (3, 64, 1, 1), (3, 32, 0, 2)],
)
def test_w32_small_c_serves_the_3x3_stems(w32_cache, cpg, kpg, PAD, stride):
    """The 3x3 stems with 3 and 4 input channels have small-C binaries."""
    problem = DirectConvProblem(
        N=2, H=64, W=64, groups=1, cpg=cpg, kpg=kpg, KH=3, KW=3, PAD=PAD, stride=stride
    )
    plans, _ = dks.direct_plans(w32_cache, problem, "wgrad", _W32)
    assert any(p.identity.algorithm == "direct_wgrad_small_c" for p in plans)


def test_w32_small_k_and_narrow_small_c_rows_are_their_tables(w32_jobs):
    """The small-K output layers and the narrow stride-2 small_c layers cache
    exactly the (dtype, cpg, kpg) rows of their config tables, and every
    capability of either has a row in some dtype."""
    from kernels.conv import direct_aot_jobs as A

    for variant, table in (
        ("direct_wgrad_small_k", A.WGRAD_SMALL_K_CONFIGS),
        ("direct_wgrad_small_c", A.WGRAD_SMALL_C_NARROW_CONFIGS),
    ):
        caps = [
            c
            for c in dks.DIRECT_CAPABILITIES[variant][1]
            if variant == "direct_wgrad_small_k" or c in A._SMALL_C_NARROW_CAPS
        ]
        assert caps, variant
        for c in caps:
            per_dtype = {
                dtype: list(A._knob_grid(variant, _W32, dtype, c))
                for dtype in ("fp16", "bf16")
            }
            assert any(per_dtype.values()), (variant, c)
            for dtype, knobs in per_dtype.items():
                want = {
                    (cfg, rb)
                    for cfg, rbs in table.get((dtype, c.cpg, c.kpg), ())
                    for rb in rbs
                }
                got = {
                    (
                        (
                            k["waves_k"],
                            k["waves_c"],
                            k["wave_tiles_k"],
                            k["wave_tiles_c"],
                            k["vec_x"],
                            k["sub_steps"],
                            k["ws_replicas"],
                            k["uniform_wave"],
                        ),
                        k["row_blocks"],
                    )
                    for k in knobs
                }
                assert got == want, (variant, dtype, c)
    # The fp16 enumeration builds the fp16 rows and only those.
    built = {
        (j.identity.algorithm, j.identity.cpg, j.identity.kpg)
        for j in w32_jobs
        if j.identity.algorithm == "direct_wgrad_small_k"
    }
    assert built == {
        ("direct_wgrad_small_k", cpg, kpg)
        for dtype, cpg, kpg in A.WGRAD_SMALL_K_CONFIGS
        if dtype == "fp16"
    }


def test_w32_small_k_serves_only_its_output_layers(w32_cache):
    """The fp16 3-channel output layer has a small-K binary; a K the cache
    has no row for (channels are baked) and stride 2 do not."""
    out = dict(N=2, H=64, W=64, groups=1, cpg=64, KH=3, KW=3, PAD=1)
    plans, _ = dks.direct_plans(
        w32_cache, DirectConvProblem(kpg=3, stride=1, **out), "wgrad", _W32
    )
    assert any(p.identity.algorithm == "direct_wgrad_small_k" for p in plans)
    for kpg, stride in ((5, 1), (3, 2)):
        plans, _ = dks.direct_plans(
            w32_cache, DirectConvProblem(kpg=kpg, stride=stride, **out), "wgrad", _W32
        )
        assert not any(p.identity.algorithm == "direct_wgrad_small_k" for p in plans), (
            kpg,
            stride,
        )


def test_w32_small_c_16_wave_tile_has_no_uniform_wave(w32_jobs):
    """The 16-wave vec_x=4 / sub_steps=4 small-C tile is cached with the
    uniform wave index off (with it on, that binary returns a zero dW)."""
    knobs = [
        json.loads(j.identity.knobs)
        for j in w32_jobs
        if j.identity.algorithm == "direct_wgrad_small_c"
    ]
    tile = [
        k
        for k in knobs
        if (k["waves_k"], k["waves_c"], k["vec_x"], k["sub_steps"]) == (4, 4, 4, 4)
    ]
    assert tile
    assert not any(k["uniform_wave"] for k in tile)


@pytest.mark.parametrize("variant", [DIRECT_FWD_WMMA, DIRECT_FWD_SMALLK_WMMA])
def test_direct_wmma_fwd_rect_and_per_axis_pad_jobs_round_trip(variant):
    """The 1 x R, rectangular and per-axis-padded WMMA forward rows (the 1x7
    small-K one too) come back from their identity, name and all, as
    ``reproduce_kernel`` rebuilds them."""
    from benchmarks.common.reproduce_kernel import job_and_builder
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv.kernel_identity import KernelIdentity

    arch = "gfx1250"
    target = ArchTarget.from_gfx(arch)
    direction, rows = daj.DIRECT_CAPABILITIES[variant]
    rows = [c for c in rows if c.kw or c.pad_w >= 0]
    assert rows, variant
    n = 0
    for caps in rows:
        _, cell = daj._caps_jobs(
            arch, target.wave_size, variant, direction, caps, "fp16"
        )
        for _, job in cell:
            ident = job.identity
            assert (ident.filter_h, ident.pad_h) != (ident.filter_w, ident.pad_w)
            label = ident.label()
            assert KernelIdentity.from_label(label) == ident, label
            assert daj.direct_job_for_identity(ident) == job
            assert job_and_builder(KernelIdentity.from_label(label))[0] == job
            n += 1
    assert n > 0


def test_direct_job_for_identity_still_rejects_per_axis_pad_elsewhere():
    """Per-axis padding stays rejected for a variant without it."""
    from kernels.conv import direct_aot_jobs as daj

    ident = daj._identity(
        _ARCH,
        64,
        "direct_grouped",
        "direct_fwd",
        daj.DirectCaps(KH=3, PAD=1, stride=1, cpg=16, kpg=16),
        dict(block_q=16, block_groups=2, double_buffer=True),
        "fp16",
    )
    daj.direct_job_for_identity(ident)
    with pytest.raises(LookupError):
        daj.direct_job_for_identity(replace(ident, pad_w=0))


def test_per_axis_pad_variants_drive_both_gates():
    """PER_AXIS_PAD_VARIANTS is the one list of variants with a column
    padding of their own: every grid row with a non-square filter or a
    per-axis padding belongs to one of them, the AOT identity lookup reads
    the same tuple, and the cache selection lets exactly those variants past
    its one-padding rule."""
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv import direct_variants as dv

    assert daj.PER_AXIS_PAD_VARIANTS is dv.PER_AXIS_PAD_VARIANTS
    per_axis_rows = {
        variant
        for table in (daj.DIRECT_CAPABILITIES, daj.DIRECT_NCHW_CAPABILITIES)
        for variant, (_, rows) in table.items()
        for c in rows
        if c.kw or c.pad_w >= 0
    }
    assert per_axis_rows == set(dv.PER_AXIS_PAD_VARIANTS)
    problem = _problem(groups=1, cpg=64, kpg=64, pad_w=0)
    checked = 0
    for variant, (_, rows) in daj.DIRECT_CAPABILITIES.items():
        knobs = next(iter(_knob_grid(variant, "gfx1250", "fp16", rows[0])), None)
        if knobs is None:  # no knob grid on this arch
            continue
        _, why = direct_spec_for_problem(variant, problem, knobs, "gfx1250", 32)
        one_padding = why.startswith("one padding for both axes (only ")
        assert one_padding == (variant not in dv.PER_AXIS_PAD_VARIANTS), (variant, why)
        checked += 1
    assert checked > len(dv.PER_AXIS_PAD_VARIANTS)


_NCHW_VARIANTS = ("direct_nchw_fwd", "direct_nchw_dgrad", "direct_nchw_wgrad")


def _nchw_rows():
    from kernels.conv import direct_aot_jobs as daj

    for variant in _NCHW_VARIANTS:
        direction, rows = daj.DIRECT_NCHW_CAPABILITIES[variant]
        for c in rows:
            yield variant, direction, c


def test_native_nchw_extra_rows_take_the_small_lever_grid_only():
    """The searched 3x3 geometries are tuned at "same" padding and spill at pad
    0 and on the rectangular filters: only the square same-padded 3x3 row gets
    them; every other row has the 9 (stride 1) / 17 (stride 2) lever grid
    (fwd) or the 8 of the dgrad."""
    fwd_rows = {
        (c.KH, c.KW, c.PAD, c.PAD_W, c.stride)
        for variant, _, c in _nchw_rows()
        if variant == "direct_nchw_fwd"
    }
    # the brief's list
    assert {
        (1, 1, 0, 0, 2),
        (2, 2, 0, 0, 2),
        (1, 3, 0, 1, 1),
        (1, 4, 0, 1, 2),
        (1, 7, 0, 3, 1),
        (1, 11, 0, 5, 1),
        (3, 1, 1, 0, 1),
        (7, 1, 3, 0, 1),
        (5, 5, 0, 0, 1),
        (3, 3, 0, 0, 1),
        (3, 3, 0, 0, 2),
    } <= fwd_rows
    from kernels.conv import direct_aot_jobs as daj

    for variant, _, c in _nchw_rows():
        if variant == "direct_nchw_wgrad" or c.kpg:
            continue
        if c in daj._NCHW_SMALL_CH_CAPS[variant]:
            continue  # small-channel binaries only (see the P2c tests)
        if (c.dil_h, c.dil_w) != (1, 1):
            continue  # own knobs only (test_conv_direct_nchw_dilated.py)
        grid = _knob_grid(variant, _ARCH, "fp16", c)
        n = sum(
            1
            for k in grid
            if not (
                k.get("w_tail")
                or k.get("c_tail")
                or k.get("c_mask")
                or k.get("grouped")
                or k.get("tap_gemm")
            )
        )
        same_3x3 = c.KH == c.KW == 3 and c.PAD == c.PAD_W == 1
        if variant == "direct_nchw_dgrad":
            assert n == 8, (c, n)
        elif same_3x3:
            assert n >= 40, (c, n)
        else:
            assert n == (17 if c.stride == 2 else 9), (c, n)


def test_native_nchw_wgrad_rows_drop_dead_knobs():
    from kernels.conv import direct_aot_jobs as daj

    rows = daj.DIRECT_NCHW_CAPABILITIES["direct_nchw_wgrad"][1]
    # (The dilated 1 x R rows: test_conv_direct_nchw_dilated.py.)
    # (The per-axis 1 x R rows: test_conv_direct_nchw_wgrad_per_axis.py.)
    small = [
        c
        for c in rows
        if c.KH in (1, 2)
        and (c.dil_h, c.dil_w) == (1, 1)
        and c not in daj._NCHW_WGRAD_PER_AXIS_CAPS
    ]
    assert {(c.KH, c.PAD, c.stride) for c in small} == {(1, 0, 2), (2, 0, 2)}
    for c in small:
        grid = list(_knob_grid("direct_nchw_wgrad", _ARCH, "fp16", c))
        assert not any(k.get("y_groups") == 3 or k.get("waves_t") == 3 for k in grid)
    big = next(c for c in rows if c.KH == 3)
    grid = list(_knob_grid("direct_nchw_wgrad", _ARCH, "fp16", big))
    assert any(k.get("y_groups") == 3 for k in grid)
    assert any(k.get("waves_t") == 3 for k in grid)


def test_native_nchw_probe_width_meets_the_alignment_rules():
    """probe_problem picks a W each direction accepts, so no caps row of the
    three families enumerates to nothing (the dgrad pad-0 rows used to, at
    W = 64)."""
    from kernels.conv import direct_aot_jobs as daj

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    for variant, direction, c in _nchw_rows():
        if variant == "direct_nchw_wgrad" and c in daj._NCHW_WGRAD_TAIL_ONLY_CAPS:
            continue  # no aligned binaries (see the w_tail tests)
        probe = daj.probe_problem(c, "fp16", variant)
        if variant != "direct_nchw_dgrad":
            assert probe.W % 8 == 0
        if variant != "direct_nchw_fwd":
            assert probe.Wo % 8 == 0
        assert probe.PAD_W == c.PAD_W and probe.KW == c.KW
        if c in daj._NCHW_EXTRA_FILTER_CAPS or variant == "direct_nchw_dgrad":
            # (The fwd 5x5 stride-2 "same" row has no valid knob and is the
            # known failure of test_every_capability_row_is_built.)
            assert daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")[1], (
                variant,
                c,
            )


def test_native_nchw_per_axis_rows_round_trip_through_the_identity():
    from kernels.conv import direct_aot_jobs as daj

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    seen = 0
    for variant, direction, c in _nchw_rows():
        if not (c.kw or c.pad_w >= 0) or (c.dil_h, c.dil_w) != (1, 1):
            continue  # (the dilated 1 x 3: test_conv_direct_nchw_dilated.py)
        _, built = daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")
        job = built[0][1]
        daj.direct_job_for_identity(job.identity)
        knobs = json.loads(job.identity.knobs)
        # (The 7 x 1 wgrad row has w_tail binaries only: the knobs' probe.)
        problem = daj.probe_problem(c, "fp16", variant, knobs)
        spec, why = direct_spec_for_problem(variant, problem, knobs, _ARCH, wave)
        assert spec is not None, (variant, c, why)
        seen += 1
    assert seen == 18  # six filters, fwd, dgrad and wgrad


def test_native_nchw_wgrad_per_axis_padding_rows():
    """The dense NCHW wgrad reads PAD_W (PER_AXIS_PAD_VARIANTS); its caps rows
    with a column padding of their own are the dilated 1 x R and the
    undilated 1 x R / R x 1 (_NCHW_WGRAD_PER_AXIS_CAPS)."""
    from kernels.conv import direct_aot_jobs as daj

    rows = daj.DIRECT_NCHW_CAPABILITIES["direct_nchw_wgrad"][1]
    per_axis = [c for c in rows if c.PAD_W != c.PAD]
    dilated = [c for c in per_axis if c.dil_w > 1]
    assert dilated and all(c.KH == 1 for c in dilated)
    assert set(per_axis) - set(dilated) == set(daj._NCHW_WGRAD_PER_AXIS_CAPS)
    c = dilated[0]
    problem = _problem(
        groups=1, cpg=64, kpg=64, H=1, W=64, KH=1, KW=c.KW, PAD=0, pad_w=c.pad_w,
        dil_w=c.dil_w,
    )  # fmt: skip
    knobs = next(iter(_knob_grid("direct_nchw_wgrad", _ARCH, "fp16", c)))
    spec, why = direct_spec_for_problem("direct_nchw_wgrad", problem, knobs, _ARCH, 64)
    assert spec is not None, why


def test_benchmark_parser_takes_per_axis_padding_ungrouped():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    def cmd(forw, **kw):
        a = dict(n=4, c=64, k=64, H=1, W=64, y=1, x=7, p=0, q=3, u=1, v=1, g=1)
        a.update(kw)
        return (
            f"convfp16 -F {forw} "
            + " ".join(f"-{k} {v}" for k, v in a.items())
            + " -l 1 -j 1 -m conv -I NHWC -O NHWC -f NHWC"
        )

    for forw in (1, 2, 4):
        problem, _, _ = parse_miopen_cmd_direct(cmd(forw))
        assert (problem.PAD, problem.PAD_W) == (0, 3)
    # strided too (1 x 4, stride 2) and with H > 1
    problem, _, _ = parse_miopen_cmd_direct(cmd(1, H=8, x=4, q=1, u=2, v=2))
    assert problem.PAD_W == 1
    # wgrad: the R x 1 with a row padding, the 1-D 1 x 4 (-u 1 -v 2: one
    # output row, the column stride is the problem's)
    problem, _, _ = parse_miopen_cmd_direct(cmd(4, H=17, W=17, y=7, x=1, p=3, q=0))
    assert (problem.PAD, problem.PAD_W, problem.KH, problem.KW) == (3, 0, 7, 1)
    problem, _, _ = parse_miopen_cmd_direct(cmd(4, W=256, x=4, q=1, v=2))
    assert (problem.stride, problem.PAD_W, problem.Ho, problem.Wo) == (2, 1, 1, 128)
    with pytest.raises(ValueError, match="one padding for both axes"):
        parse_miopen_cmd_direct(cmd(1, g=2))  # grouped


@pytest.mark.parametrize("variant", ["direct_nchw_fwd", "direct_nchw_dgrad"])
def test_native_nchw_batch_split_for_tensors_past_the_masked_offset(variant):
    """A batch whose tensors reach the masked-access offset runs as balanced
    launches of the same binary; one that fits (or has one image) does not."""
    from kernels.common.conv_direct_nchw_fwd import _OOB_BASE

    knobs = (
        {"lds_pad": 0, "stage_group": 4}
        if variant == "direct_nchw_dgrad"
        else {"lds_pad": 0, "waves_per_eu": 0, "pin_prefetch": False}
    )
    big = _problem(
        N=8, H=768, W=768, groups=1, cpg=256, kpg=256, dtype="bf16"
    )  # 2.4 GB of activations
    ok, _ = direct_spec_for_problem(variant, big, knobs, _ARCH, 64)
    assert ok is None
    chunks = dks.nchw_batch_chunks(variant, big, knobs, _ARCH, 64)
    assert chunks and sum(chunks) == 8 and max(chunks) - min(chunks) <= 1
    per_image = 2 * 256 * 768 * 768
    assert max(chunks) * per_image < _OOB_BASE
    for n in set(chunks):
        sub, why = direct_spec_for_problem(variant, replace(big, N=n), knobs, _ARCH, 64)
        assert sub is not None, why
    fits = replace(big, N=2)
    assert dks.nchw_batch_chunks(variant, fits, knobs, _ARCH, 64) is None
    # a single image that is too big has no split
    huge = _problem(N=1, H=4096, W=4096, groups=1, cpg=256, kpg=256, dtype="bf16")
    assert dks.nchw_batch_chunks(variant, huge, knobs, _ARCH, 64) is None


def test_native_nchw_wgrad_batch_split_is_atomic_only():
    """Wgrad N-chunks add into one caller-zeroed dW: only the atomic kernels
    split; a plain-store one is refused; a row that fits is not split."""
    from kernels.common.conv_direct_nchw_wgrad import _OOB_BASE

    variant, knobs = "direct_nchw_wgrad", {"lds_pad": 0, "stage_group": 4}
    big = _problem(
        N=8, H=768, W=768, KH=3, KW=3, PAD=1, groups=1, cpg=256, kpg=256, dtype="bf16"
    )  # 2.25 GB of X and of dY
    assert direct_spec_for_problem(variant, big, knobs, _ARCH, 64)[0] is None
    chunks = dks.nchw_batch_chunks(variant, big, knobs, _ARCH, 64)
    assert chunks and sum(chunks) == 8 and max(chunks) - min(chunks) <= 1
    assert max(chunks) * 2 * 256 * 768 * 768 < _OOB_BASE
    for n in set(chunks):
        sub, why = direct_spec_for_problem(variant, replace(big, N=n), knobs, _ARCH, 64)
        assert sub is not None and sub.atomic, why
    store = dict(knobs, atomic=False)
    assert dks.nchw_batch_chunk_refusal(variant, store)
    assert dks.nchw_batch_chunk_refusal(variant, knobs) is None
    assert dks.nchw_batch_chunks(variant, big, store, _ARCH, 64) is None
    assert dks.nchw_batch_chunks(variant, replace(big, N=2), knobs, _ARCH, 64) is None
    huge = replace(big, N=1, H=4096, W=4096)
    assert dks.nchw_batch_chunks(variant, huge, knobs, _ARCH, 64) is None


def test_native_nchw_wgrad_batch_chunks_have_launch_values():
    """Each wgrad chunk launches with its own image window of dY and X (the
    pointers advance by whole images, the sizes cover the chunk's images)
    and the one dW; a plain-store kernel or a row that fits has no chunks."""
    variant, knobs = "direct_nchw_wgrad", {"lds_pad": 0, "stage_group": 4}
    big = _problem(
        N=8, H=768, W=768, KH=3, KW=3, PAD=1, groups=1, cpg=256, kpg=256, dtype="bf16"
    )
    chunks = dks.nchw_batch_chunks(variant, big, knobs, _ARCH, 64)
    launches = dks.nchw_wgrad_chunk_launches(
        big, knobs, _ARCH, 64, 0x1000, 0x2000, 0x3000, 1
    )
    assert [spec.problem.N for spec, _ in launches] == chunks
    img = 2 * 256 * 768 * 768  # X and dY images are the same size here
    n0 = 0
    for spec, values in launches:
        n = spec.problem.N
        assert spec.atomic
        assert (values["dY"], values["X"], values["dW"]) == (
            0x1000 + n0 * img,
            0x2000 + n0 * img,
            0x3000,
        )
        assert (values["dY_bytes"], values["X_bytes"], values["N"]) == (
            n * img,
            n * img,
            n,
        )
        n0 += n
    assert n0 == big.N
    store = dict(knobs, atomic=False)
    assert dks.nchw_wgrad_chunk_launches(big, store, _ARCH, 64, 1, 2, 3, 1) is None
    fits = replace(big, N=2)
    assert dks.nchw_wgrad_chunk_launches(fits, knobs, _ARCH, 64, 1, 2, 3, 1) is None


def _off_runs(problem) -> tuple:
    """(W, Wo) not whole 8-element runs: what the native-NCHW w_tail serve."""
    return problem.W % 8 != 0, problem.Wo % 8 != 0


def test_native_nchw_w_tail_grid_probe_and_count():
    """Every w_tail knob is a second build of a small set per caps row, on a
    probe whose width breaks the aligned rule; the aligned grid is unchanged."""
    from kernels.conv import direct_aot_jobs as daj

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    counts = {}
    for variant, direction, c in _nchw_rows():
        if (c.dil_h, c.dil_w) != (1, 1):
            continue  # (the dilated rows: test_conv_direct_nchw_dilated.py)
        if variant == "direct_nchw_wgrad" and c in daj._NCHW_WGRAD_PER_AXIS_CAPS:
            continue  # (test_conv_direct_nchw_wgrad_per_axis.py)
        grid = list(_knob_grid(variant, _ARCH, "fp16", c))
        # (The grouped knobs that also carry w_tail: the P3 test.)
        tails = [k for k in grid if k.get("w_tail") and not k.get("grouped")]
        tail_only = variant == "direct_nchw_wgrad"
        if tail_only and c in daj._NCHW_WGRAD_TAIL_ONLY_CAPS:
            assert tails and len(tails) == len(grid), c
        # (+ the searched w_tail geometries of the 3x3 stride-1 forward rows:
        # daj._FWD_TAIL_S12_P1 / _P0 and the c_tail + w_tail _FWD_CTAIL_S12_P0,
        # their persistent forms daj._FWD_TAIL_PERSIST_GEOMS and the w_tail
        # rows of daj._RG_FWD.)
        key = (c.KH, c.KW, c.PAD, c.PAD_W, c.stride)
        rg = list(daj._RG_FWD.get(key, ())) if variant == "direct_nchw_fwd" else []
        s12 = {
            (3, 3, 1, 1, 1): len(daj._FWD_TAIL_S12_P1)
            + len(daj._FWD_TAIL_PERSIST_GEOMS),
            (3, 3, 0, 0, 1): 5,
        }
        limit = 4 + (
            s12.get(key, 0) + sum(1 for k in rg if k.get("w_tail"))
            if variant == "direct_nchw_fwd"
            else 0
        )
        assert len(tails) <= limit, (variant, c)
        persistent = [k for k in tails if k.get("persist")]
        assert variant == "direct_nchw_fwd" or not persistent
        assert len(persistent) <= len(daj._FWD_TAIL_PERSIST_GEOMS) + len(rg)
        for knobs in tails:
            probe = daj.probe_problem(c, "fp16", variant, knobs)
            w_bad, wo_bad = _off_runs(probe)
            rule = {
                "direct_nchw_fwd": w_bad,
                "direct_nchw_dgrad": wo_bad,
                "direct_nchw_wgrad": w_bad or wo_bad,
            }[variant]
            assert rule, (variant, c, probe.W, probe.Wo)
        _, jobs = daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")
        built = [j for _, j in jobs if j.identity.algorithm == variant]
        assert sum(
            1
            for j in built
            if j.spec_kwargs.get("w_tail") and not j.spec_kwargs.get("grouped")
        ) == len(tails)
        for _, job in jobs:
            if job.spec_kwargs.get("w_tail"):
                rebuilt = daj.direct_job_for_identity(job.identity)
                assert rebuilt.spec_kwargs == job.spec_kwargs
        counts[variant] = counts.get(variant, 0) + len(tails)
    # (+ the c_tail knobs that also carry w_tail: fwd 4, wgrad 3; + the
    # small-channel ones: fwd 2, dgrad 1 + the tap-GEMM "valid" 3x3 stem 1,
    # wgrad 2.) The 5x5 "same" dgrad /
    # wgrad and the "valid" 5x5 wgrad on 5x5 maps: dgrad 2, wgrad 4. The
    # forward "same" 3x3 adds its 30 searched w_tail rows, 7 persistent ones
    # and 3 of _RG_FWD, the "valid" 3x3 3 + 2 (c_tail ones included) and 2 of
    # _RG_FWD.
    assert counts == {
        "direct_nchw_fwd": 74,
        "direct_nchw_dgrad": 22,
        "direct_nchw_wgrad": 21,
    }


@pytest.mark.parametrize(
    "variant,knobs",
    [
        ("direct_nchw_fwd", {"lds_pad": 8, "waves_per_eu": 0, "pin_prefetch": True}),
        ("direct_nchw_dgrad", {"lds_pad": 8, "stage_group": 4}),
        ("direct_nchw_wgrad", {"prefetch": False}),
    ],
)
def test_native_nchw_w_tail_selection(variant, knobs):
    """Aligned rows keep their binaries, tail rows get only the w_tail ones."""
    tail_knobs = dict(knobs, w_tail=True)
    for W, tail in ((64, False), (65, True), (14, True), (7, True), (32, False)):
        problem = _problem(N=2, H=W, W=W, groups=1, cpg=64, kpg=64)
        aligned, why_a = direct_spec_for_problem(variant, problem, knobs, _ARCH, 64)
        tailed, why_t = direct_spec_for_problem(variant, problem, tail_knobs, _ARCH, 64)
        assert (aligned is None) == tail, (W, why_a)
        assert (tailed is None) == (not tail), (W, why_t)
        if tailed is not None:
            assert tailed.w_tail
    # wgrad: W aligned but Wo not (stride 2) is a tail row too.
    if variant == "direct_nchw_wgrad":
        problem = _problem(N=1, H=24, W=24, groups=1, cpg=64, kpg=64, stride=2)
        assert direct_spec_for_problem(variant, problem, knobs, _ARCH, 64)[0] is None
        assert direct_spec_for_problem(variant, problem, tail_knobs, _ARCH, 64)[0]


def _channel_tail(variant, problem, spec_tiles) -> bool:
    """C / K not whole chunks (fwd C % ck, dgrad K % ck) or tiles (wgrad)."""
    if variant == "direct_nchw_fwd":
        return problem.cpg % spec_tiles["ck"] != 0
    if variant == "direct_nchw_dgrad":
        return problem.kpg % spec_tiles["ck"] != 0
    return (
        problem.kpg % spec_tiles["tile_m"] != 0
        or problem.cpg % spec_tiles["tile_c"] != 0
    )


def test_native_nchw_c_tail_grid_probe_and_count():
    """Every c_tail knob is a second build of a small set per caps row (no
    persist / split-C), on a probe whose channel counts break the aligned
    rule; the rows are the ones the corpus channel tails need."""
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv.direct_variants import make_direct_spec

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    counts, rows = {}, set()
    for variant, direction, c in _nchw_rows():
        if variant == "direct_nchw_wgrad" and c in daj._NCHW_WGRAD_PER_AXIS_CAPS:
            continue  # (test_conv_direct_nchw_wgrad_per_axis.py)
        grid = list(_knob_grid(variant, _ARCH, "fp16", c))
        # (The grouped knobs that also carry c_tail: the P3 test.)
        tails = [k for k in grid if k.get("c_tail") and not k.get("grouped")]
        assert len(tails) <= 4, (variant, c)
        assert not any(k.get("persist") or k.get("split_c", 1) > 1 for k in tails)
        _, jobs = daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")
        built = [
            j
            for _, j in jobs
            if j.spec_kwargs.get("c_tail") and not j.spec_kwargs.get("grouped")
        ]
        assert len(built) == len(tails), (variant, c)
        for job in built:
            probe = daj.probe_problem(c, "fp16", variant, job.spec_kwargs)
            spec = make_direct_spec(variant, probe, job.spec_kwargs, wave)
            tiles = dict(
                ck=getattr(spec, "ck", 0),
                tile_m=getattr(spec, "tile_m", 0),
                tile_c=getattr(spec, "tile_c", 0),
            )
            assert _channel_tail(variant, probe, tiles), (variant, c, probe.cpg)
            assert probe.cpg % 8 == 0 and probe.kpg % 8 == 0
            rebuilt = daj.direct_job_for_identity(job.identity)
            assert rebuilt.spec_kwargs == job.spec_kwargs
        if tails:
            rows.add((variant, c.KH, c.KW, c.PAD, c.PAD_W, c.stride))
        counts[variant] = counts.get(variant, 0) + len(tails)
    # (dgrad 3x3 stride 2: the small-C stems' 16-channel c_tail tiles, P2c.)
    # (fwd "valid" 3x3: + 2 searched c_tail + w_tail rows.)
    assert counts == {
        "direct_nchw_fwd": 14,
        "direct_nchw_dgrad": 4,
        "direct_nchw_wgrad": 10,
    }
    assert rows == {
        ("direct_nchw_fwd", 3, 3, 1, 1, 1),
        ("direct_nchw_fwd", 3, 3, 1, 1, 2),
        ("direct_nchw_fwd", 3, 3, 0, 0, 1),
        ("direct_nchw_fwd", 5, 5, 2, 2, 1),
        ("direct_nchw_fwd", 1, 7, 0, 3, 1),
        ("direct_nchw_dgrad", 3, 3, 1, 1, 1),
        ("direct_nchw_dgrad", 3, 3, 1, 1, 2),
        ("direct_nchw_wgrad", 3, 3, 1, 1, 1),
        ("direct_nchw_wgrad", 3, 3, 1, 1, 2),
        ("direct_nchw_wgrad", 3, 3, 0, 0, 1),
        ("direct_nchw_wgrad", 1, 1, 0, 0, 2),
    }


@pytest.mark.parametrize(
    "variant,knobs",
    [
        ("direct_nchw_fwd", {"lds_pad": 8, "waves_per_eu": 0, "pin_prefetch": True}),
        ("direct_nchw_dgrad", {"lds_pad": 8, "stage_group": 4}),
        (
            "direct_nchw_wgrad",
            dict(
                tile_m=32,
                tile_c=32,
                waves_m=1,
                waves_c=1,
                waves_t=3,
                tile_h=8,
                tile_w=16,
            ),
        ),
    ],
)
def test_native_nchw_c_tail_selection(variant, knobs):
    """Aligned channel counts keep their binaries, channel-tail rows get only
    the c_tail ones, small C / K (< 8, not multiples of 8) neither."""
    tail_knobs = dict(knobs, c_tail=True)
    for C, K in (
        (64, 64),
        (256, 128),
        (48, 192),
        (24, 24),
        (16, 512),
        (80, 192),
        (192, 24),
    ):
        # The forward chunks C, the dgrad K (ck 32), the wgrad tiles both (32).
        tail = {
            "direct_nchw_fwd": C % 32 != 0,
            "direct_nchw_dgrad": K % 32 != 0,
            "direct_nchw_wgrad": C % 32 != 0 or K % 32 != 0,
        }[variant]
        problem = _problem(N=2, H=32, W=32, groups=1, cpg=C, kpg=K)
        aligned, why_a = direct_spec_for_problem(variant, problem, knobs, _ARCH, 64)
        tailed, why_t = direct_spec_for_problem(variant, problem, tail_knobs, _ARCH, 64)
        assert (aligned is None) == tail, (C, K, why_a)
        assert (tailed is None) == (not tail), (C, K, why_t)
        if tailed is not None:
            assert tailed.c_tail
    # Channel counts that are not multiples of 8 (P2c) take no c_tail binary.
    for C, K in ((3, 64), (64, 4), (4, 4)):
        problem = _problem(N=1, H=32, W=32, groups=1, cpg=C, kpg=K)
        assert (
            direct_spec_for_problem(variant, problem, tail_knobs, _ARCH, 64)[0] is None
        )


def _small_channels(variant, problem) -> bool:
    """C / K not multiples of 8: what the native-NCHW c_mask binaries serve
    (fwd C, dgrad K, wgrad either)."""
    c_bad, k_bad = problem.cpg % 8 != 0, problem.kpg % 8 != 0
    return {
        "direct_nchw_fwd": c_bad,
        "direct_nchw_dgrad": k_bad,
        "direct_nchw_wgrad": c_bad or k_bad,
    }[variant]


def test_native_nchw_small_channel_grid_probe_and_count():
    """The small-channel (P2c) knobs: a few per caps row the corpus stems and
    heads need, c_mask ones on a probe whose channel counts are not multiples
    of 8; the 7x7 stride-2 stem rows carry nothing else."""
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv.direct_variants import make_direct_spec

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    counts, masked, rows = {}, {}, set()
    for variant, direction, c in _nchw_rows():
        if c.cpg or c.kpg:
            continue  # the smallk rows (K baked)
        if variant == "direct_nchw_wgrad" and c in daj._NCHW_WGRAD_PER_AXIS_CAPS:
            continue  # (test_conv_direct_nchw_wgrad_per_axis.py)
        key = (c.KH, c.KW, c.PAD, c.PAD_W, c.stride)
        small = list(daj._NCHW_SMALL_KNOBS[variant].get(key, ()))
        grid = list(_knob_grid(variant, _ARCH, "fp16", c))
        # (+ the tap-GEMM dgrad stems: C baked, probed on their own channels.)
        assert len([k for k in small if not k.get("tap_gemm")]) <= 4, (variant, c)
        assert all(k in grid for k in small)
        if c in daj._NCHW_SMALL_CH_CAPS[variant]:
            assert grid == small, (variant, c)
        # (The grouped knobs that also carry c_mask: the P3 test; the searched
        # c_mask geometry of the dgrad "same" 3x3: daj._RG_DGRAD.)
        rg = list(daj._RG_DGRAD.get(key, ())) if variant == "direct_nchw_dgrad" else []
        cm = [
            k for k in grid if k.get("c_mask") and not k.get("grouped") and k not in rg
        ]
        assert all(k in small for k in cm)
        _, jobs = daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")
        built = [j for _, j in jobs if j.spec_kwargs in small]
        assert len(built) == len(small), (variant, c)
        for job in built:
            probe = daj.probe_problem(c, "fp16", variant, job.spec_kwargs)
            if job.spec_kwargs.get("c_mask"):
                assert _small_channels(variant, probe), (variant, c)
                assert probe.cpg == probe.kpg == 252
            spec = make_direct_spec(variant, probe, job.spec_kwargs, wave)
            assert not getattr(spec, "persist", 0)
            rebuilt = daj.direct_job_for_identity(job.identity)
            assert rebuilt.spec_kwargs == job.spec_kwargs
        if small:
            rows.add((variant,) + key)
        counts[variant] = counts.get(variant, 0) + len(small)
        masked[variant] = masked.get(variant, 0) + len(cm)
    # (dgrad: + the 6 tap-GEMM stem knobs.)
    assert counts == {
        "direct_nchw_fwd": 10,
        "direct_nchw_dgrad": 16,
        "direct_nchw_wgrad": 11,
    }
    assert masked == {
        "direct_nchw_fwd": 10,
        "direct_nchw_dgrad": 4,
        "direct_nchw_wgrad": 11,
    }
    assert rows == {
        ("direct_nchw_fwd", 7, 7, 3, 3, 2),
        ("direct_nchw_fwd", 3, 3, 1, 1, 2),
        ("direct_nchw_fwd", 3, 3, 1, 1, 1),
        ("direct_nchw_fwd", 3, 3, 0, 0, 2),
        ("direct_nchw_dgrad", 7, 7, 3, 3, 2),
        ("direct_nchw_dgrad", 3, 3, 1, 1, 1),
        ("direct_nchw_dgrad", 3, 3, 1, 1, 2),
        ("direct_nchw_dgrad", 3, 3, 0, 0, 2),
        ("direct_nchw_dgrad", 1, 7, 0, 3, 1),
        ("direct_nchw_wgrad", 7, 7, 3, 3, 2),
        ("direct_nchw_wgrad", 3, 3, 1, 1, 1),
        ("direct_nchw_wgrad", 3, 3, 1, 1, 2),
        ("direct_nchw_wgrad", 3, 3, 0, 0, 2),
    }


@pytest.mark.parametrize(
    "variant,knobs",
    [
        (
            "direct_nchw_fwd",
            {"atom": "32x32x8", "ck": 8, "stage_group": 4, "lds_pad": 0},
        ),
        ("direct_nchw_dgrad", {"atom": "32x32x8", "ck": 8, "lds_pad": 8}),
        ("direct_nchw_wgrad", {"tile_c": 16, "waves_c": 1, "epilogue": "direct"}),
    ],
)
def test_native_nchw_small_channel_selection(variant, knobs):
    """Channel counts that are multiples of 8 never get a c_mask binary; the
    small ones (C or K < 8 and other non-multiples of 8) get only those."""
    cm_knobs = dict(knobs, c_mask=True)
    for C, K in ((64, 64), (24, 24), (16, 512), (3, 64), (4, 320), (128, 3)):
        problem = _problem(N=2, H=32, W=32, groups=1, cpg=C, kpg=K)
        small = _small_channels(variant, problem)
        masked, why = direct_spec_for_problem(variant, problem, cm_knobs, _ARCH, 64)
        assert (masked is None) == (not small), (C, K, why)
        if small:
            assert masked.c_mask
            for kw in (knobs, dict(knobs, c_tail=True)):
                assert (
                    direct_spec_for_problem(variant, problem, kw, _ARCH, 64)[0] is None
                )
    # The forward's c_mask binary takes zero-padded weights; the others do not.
    problem = _problem(N=1, H=32, W=32, groups=1, cpg=3, kpg=64)
    if variant == "direct_nchw_fwd":
        spec, _ = direct_spec_for_problem(variant, problem, cm_knobs, _ARCH, 64)
        assert spec.weight_c_align == 8


def test_native_nchw_grouped_grid_probe_and_count():
    """The grouped (P3) knobs: a few per 3x3 "same" caps row (with the w_tail /
    c_tail / c_mask twins the corpus' grouped rows need), built on a grouped
    probe; no persist, split-C only in the forward's small-grid cells."""
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv.direct_variants import make_direct_spec

    wave = ArchTarget.from_gfx(_ARCH).wave_size
    counts, rows = {}, set()
    for variant, direction, c in _nchw_rows():
        if c.cpg or c.kpg:
            continue  # the smallk rows (K baked)
        key = (c.KH, c.KW, c.PAD, c.PAD_W, c.stride)
        grouped = list(daj._NCHW_GROUPED_KNOBS[variant].get(key, ()))
        grid = list(_knob_grid(variant, _ARCH, "fp16", c))
        assert [k for k in grid if k.get("grouped")] == grouped, (variant, c)
        _, jobs = daj._caps_jobs(_ARCH, wave, variant, direction, c, "fp16")
        built = [j for _, j in jobs if j.spec_kwargs.get("grouped")]
        assert len(built) == len(grouped), (variant, c)
        for job in built:
            probe = daj.probe_problem(c, "fp16", variant, job.spec_kwargs)
            assert probe.groups > 1 and probe.cpg > 1
            spec = make_direct_spec(variant, probe, job.spec_kwargs, wave)
            assert not getattr(spec, "persist", 0)
            if variant != "direct_nchw_fwd":
                assert getattr(spec, "split_c", 1) == 1
            rebuilt = daj.direct_job_for_identity(job.identity)
            assert rebuilt.spec_kwargs == job.spec_kwargs
        if grouped:
            rows.add((variant,) + key)
        counts[variant] = counts.get(variant, 0) + len(grouped)
    # The forward: + 8 split-C cells (sc 4 / 8, tile_k 16 / 32, w_tail forms)
    # for the small-grid batch-1 grouped rows, + 2 wide-K c_tail cells.
    assert counts == {
        "direct_nchw_fwd": 19,
        "direct_nchw_dgrad": 9,
        "direct_nchw_wgrad": 13,
    }
    assert rows == {
        (v, 3, 3, 1, 1, s)
        for v in ("direct_nchw_fwd", "direct_nchw_dgrad", "direct_nchw_wgrad")
        for s in (1, 2)
    }


@pytest.mark.parametrize("variant", list(_NCHW_VARIANTS))
@pytest.mark.parametrize("stride", [1, 2])
def test_native_nchw_grouped_selection(variant, stride):
    """Dense and depthwise problems get no grouped binary; every grouped
    channel count of the corpus (cpg = kpg) gets at least one, and only
    grouped ones (the 4-channel groups at stride 1 and aligned W only)."""
    from kernels.conv import direct_aot_jobs as daj

    knobs = daj._NCHW_GROUPED_KNOBS[variant][(3, 3, 1, 1, stride)]
    plain = [
        k for k in _knob_grid(variant, _ARCH, "fp16", None) if not k.get("grouped")
    ]

    def served(problem, grid):
        return [
            k
            for k in grid
            if direct_spec_for_problem(variant, problem, k, _ARCH, 64)[0] is not None
        ]

    for problem in (
        _problem(N=2, H=32, W=32, groups=1, cpg=64, kpg=64, stride=stride),
        _problem(N=2, H=32, W=32, groups=64, cpg=1, kpg=1, stride=stride),
    ):
        assert not served(problem, knobs), problem
    for cpg in (4, 8, 16, 32, 56, 64, 128, 256, 512):
        for W in (32, 28, 14):
            problem = _problem(N=2, H=W, W=W, groups=4, cpg=cpg, kpg=cpg, stride=stride)
            got = served(problem, knobs)
            # The 4-channel groups: stride 1, no W tail (as in the corpus).
            want = cpg != 4 or (stride == 1 and W % 8 == 0)
            assert bool(got) == want, (cpg, W, got)
            assert not served(problem, plain), (cpg, W)


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1201"])
def test_native_nchw_variants_cache_nothing_off_gfx950_gfx942(arch):
    # The native-NCHW families are gfx950 / gfx942 kernels; some of their
    # binaries would validate elsewhere (the depthwise VALU and patch kernels),
    # but the cache builds none of them for another arch.
    from kernels.conv.direct_aot_jobs import DIRECT_NCHW_CAPABILITIES
    from kernels.conv.direct_variants import variant_layout

    nchw = [v for v in DIRECT_NCHW_CAPABILITIES if variant_layout(v) == "NCHW"]
    assert len(nchw) >= 9
    for variant in nchw:
        _, caps_list = DIRECT_NCHW_CAPABILITIES[variant]
        for caps in (None, *caps_list):
            assert not any(True for _ in _knob_grid(variant, arch, "fp16", caps)), (
                variant,
                caps,
            )


def test_native_nchw_wgrad_pp_rows_that_saturate_vmcnt_are_skipped(monkeypatch):
    # gfx942's pp DMAs are four one-dword loads per 16-byte lane: a deep
    # pp_depth asks for more loads in flight than its 6-bit vmcnt holds, so
    # every row wait drains every load. The cache skips such a row there and
    # keeps it on gfx950 (one 16-byte DMA per lane); the grid's own rows
    # (pp_depth 2) fit both, so both arches cache the same pp rows.
    import kernels.conv.direct_aot_jobs as jobs
    from kernels.common.conv_direct_nchw_wgrad_pp import pp_vmcnt_saturates

    variant = "direct_nchw_wgrad"
    caps = next(
        c
        for c in jobs.DIRECT_NCHW_CAPABILITIES[variant][1]
        if (c.KH, c.PAD, c.stride, c.kw) == (3, 1, 1, 0) and not (c.cpg or c.kpg)
    )

    def pp_rows(arch):
        cell = jobs._caps_jobs(arch, 64, variant, "wgrad", caps, "fp16")[1]
        rows = [json.loads(job.identity.knobs) for _, job in cell]
        return sorted(json.dumps(k, sort_keys=True) for k in rows if k.get("pp"))

    shipped = pp_rows("gfx950")
    assert len(shipped) == 2
    assert pp_rows("gfx942") == shipped

    # 32 x 32 on one wave: (2 + 3) DMAs per row, four one-dword loads each on
    # gfx942, so 4 rows (pp_depth 5) in flight are 80 > 63 loads; its LDS fits
    # both arches, so only the saturation tells the two grids apart.
    row = dict(
        pp=True,
        tile_w=32,
        tile_h=0,
        tile_m=32,
        tile_c=32,
        waves_m=1,
        waves_c=1,
        pp_depth=5,
        pp_pong=False,
    )
    probe = jobs.probe_problem(caps, "fp16", variant, row)
    spec = jobs.make_spec(variant, probe, row, 64)
    assert pp_vmcnt_saturates(spec, "gfx942")
    assert not pp_vmcnt_saturates(spec, "gfx950")
    assert not pp_vmcnt_saturates(replace(spec, pp_depth=4), "gfx942")
    monkeypatch.setitem(jobs._NCHW_WGRAD_PP_KNOBS, (3, 3, 1, 1, 1), (row,))
    deep = json.dumps(row, sort_keys=True)
    assert deep in pp_rows("gfx950")
    assert deep not in pp_rows("gfx942")


def test_native_nchw_gfx942_grid_is_the_gfx950_grid_on_gfx942_atoms():
    # gfx942 caches the forward / dgrad / wgrad native-NCHW families: the
    # gfx950 grid with each 16-bit atom at half its reduction depth (no
    # 16x16x32 / 32x32x16 there) and persistent grids sized for 304 CUs. The
    # wgrad families carry no atom knob: their rows are gfx950's.
    from kernels.common.conv_direct_nchw_common import ARCH_XCD_CUS, nchw_arch_knobs
    from kernels.conv.direct_aot_jobs import DIRECT_NCHW_CAPABILITIES

    gfx950_cus = ARCH_XCD_CUS["gfx950"][1]

    ported = {
        "direct_nchw_fwd",
        "direct_nchw_dgrad",
        "direct_nchw_dgrad_fprop",
        "direct_nchw_dw_fwd",
        "direct_nchw_dw_dgrad",
        "direct_nchw_patch_fwd",
        "direct_nchw_patch_dgrad",
        "direct_nchw_wgrad",
        "direct_nchw_dw_wgrad",
        "direct_nchw_patch_wgrad",
    }
    for variant, (_, caps_list) in DIRECT_NCHW_CAPABILITIES.items():
        for caps in caps_list:
            got = list(_knob_grid(variant, "gfx942", "fp16", caps))
            if variant not in ported:
                assert not got, (variant, caps)
                continue
            for knobs in got:
                assert knobs.get("atom") not in ("16x16x32", "32x32x16"), knobs
                if knobs.get("persist"):
                    # 304 CUs unless the gfx950 row names a smaller grid.
                    assert knobs["num_cus"] != gfx950_cus, knobs
            want = {
                json.dumps(nchw_arch_knobs(variant, k, "gfx942"), sort_keys=True)
                for k in _knob_grid(variant, "gfx950", "fp16", caps)
            }
            assert {json.dumps(k, sort_keys=True) for k in got} == want
    assert nchw_arch_knobs("direct_nchw_fwd", {}, "gfx942") == {"atom": "32x32x8"}
    assert nchw_arch_knobs("direct_nchw_fwd", {"atom": "16x16x32"}, "gfx942") == {
        "atom": "16x16x16"
    }
    assert nchw_arch_knobs("direct_nchw_dw_fwd", {"planes": 4}, "gfx942") == {
        "planes": 4
    }
    xcds, cus = ARCH_XCD_CUS["gfx942"]
    assert nchw_arch_knobs("direct_nchw_fwd", {"persist": 1}, "gfx942") == {
        "atom": "32x32x8",
        "persist": 1,
        "num_cus": cus,
    }
    # A row naming its own grid size keeps it.
    assert (
        nchw_arch_knobs("direct_nchw_fwd", {"persist": 1, "num_cus": 64}, "gfx942")[
            "num_cus"
        ]
        == 64
    )
    # A gfx950-sized persistent grid laid out for another XCD count than the
    # arch's is refused, not kept at gfx950's CU count.
    with pytest.raises(ValueError, match="XCDs"):
        nchw_arch_knobs(
            "direct_nchw_fwd", {"persist": 1, "num_xcds": xcds // 2}, "gfx942"
        )


def test_native_nchw_spec_defaults_are_the_common_constants():
    # nchw_arch_knobs reads these constants for a row that leaves the field
    # out: they must be the specs' own defaults, and gfx950's grid size.
    from dataclasses import fields

    from kernels.common import conv_direct_nchw_common as common
    from kernels.common.conv_direct_nchw_dgrad import DirectNchwDgradSpec
    from kernels.common.conv_direct_nchw_fwd import DirectNchwFwdSpec

    fwd = {f.name: f.default for f in fields(DirectNchwFwdSpec)}
    dgrad = {f.name: f.default for f in fields(DirectNchwDgradSpec)}
    assert fwd["atom"] == dgrad["atom"] == common.NCHW_DEFAULT_ATOM
    assert (fwd["num_xcds"], fwd["num_cus"]) == (
        common.NCHW_DEFAULT_NUM_XCDS,
        common.NCHW_DEFAULT_NUM_CUS,
    )
    assert common.ARCH_XCD_CUS["gfx950"] == (
        common.NCHW_DEFAULT_NUM_XCDS,
        common.NCHW_DEFAULT_NUM_CUS,
    )


_SWEEP_HELPER_CONSTRUCTORS = (
    "_helper_identity",
    "wgrad_reduce_identity",
    "_split_reduce_identity",
    "wgrad_slab_fold_identity",
    "rr_wfmt_identity",
)


def test_sweep_helper_identities_carry_the_launching_flavor():
    """Every helper identity the direct sweep builds outside the default-grid
    enumerators names the LLVM flavor of the pipeline that launches it: a
    helper is built alongside that pipeline, so one looked up at the default
    flavor misses the cache of any other.

    Each constructor call must pass ``llvm_flavor`` as ``<name>.llvm_flavor``
    (read from the launching identity) or as a bare parameter of the
    enclosing function (a caller's flavor). A literal, a call such as
    ``current_llvm_flavor()``, a module-level name or any other expression
    fails here. Blind spot: the guard reads syntax only, so a parameter or an
    identity that itself carries the wrong flavor passes it;
    :func:`test_sweep_helpers_are_built_at_the_launching_identitys_flavor`
    checks the values."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(dks.__file__).read_text())
    # ast.walk is breadth-first, so a nested function's parameters overwrite
    # its enclosing one's: each call is judged in its innermost function.
    calls = {}
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {
            a.arg
            for a in (
                *func.args.posonlyargs,
                *func.args.args,
                *func.args.kwonlyargs,
            )
        }
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) in _SWEEP_HELPER_CONSTRUCTORS
            ):
                calls[id(node)] = (node, params)
    calls = list(calls.values())
    assert {node.func.id for node, _ in calls} == set(_SWEEP_HELPER_CONSTRUCTORS)
    bad = []
    for node, params in calls:
        flavor = next((k.value for k in node.keywords if k.arg == "llvm_flavor"), None)
        from_identity = (
            isinstance(flavor, ast.Attribute)
            and flavor.attr == "llvm_flavor"
            and isinstance(flavor.value, ast.Name)
        )
        from_caller = isinstance(flavor, ast.Name) and flavor.id in params
        if not (from_identity or from_caller):
            bad.append((node.func.id, node.lineno))
    assert not bad, f"helper identities not at the launching flavor: {bad}"


def test_sweep_helpers_are_built_at_the_launching_identitys_flavor(monkeypatch):
    """Behavioural twin of the AST guard above: plan every gfx950 direct
    instance, relabelled to a flavor that is not the process default,
    through the sweep's ``direct_plans``/``plan_for`` against a cache that
    holds every helper, record each helper identity the four constructors
    build, and require all of them at the launching identity's flavor. The fp32-partial ``slab`` tiled kernel and
    the replicated ``direct_wgrad`` kernel (the only callers of the slab fold
    and the wgrad reduce) are planned from crafted identities, so every
    constructor is reached."""
    from types import SimpleNamespace

    from dispatch import grouped_convolution as gc

    from kernels.conv.kernel_identity import current_llvm_flavor

    # Any label but the process default: a helper keyed at the default
    # flavor shows up as a mismatch.
    launching = "launching-flavor"
    assert current_llvm_flavor() != launching
    built = {name: [] for name in _SWEEP_HELPER_CONSTRUCTORS}
    for name in _SWEEP_HELPER_CONSTRUCTORS:

        def record(*args, _build=getattr(dks, name), _name=name, **kwargs):
            identity = _build(*args, **kwargs)
            built[_name].append(identity.llvm_flavor)
            return identity

        monkeypatch.setattr(dks, name, record)

    def cache_of(identities):
        return SimpleNamespace(
            compatible=lambda problem, direction: (
                (i, "kernel.hsaco", {"kernel_name": "kernel"})
                for i in identities
                if i.direction == direction
            ),
            entry_meta=lambda identity: {"kernel_name": "helper"},
            hsaco_path=lambda identity: "helper.hsaco",
        )

    shapes = (
        dict(N=2, C=64, K=64, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1),
        dict(N=8, C=64, K=64, G=64, Hi=56, Wi=56, Y=3, X=3, pad_h=1, pad_w=1),
        dict(N=4, C=256, K=256, Hi=7, Wi=7, Y=3, X=3, pad_h=1, pad_w=1),
        dict(N=2, C=32, K=32, G=4, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1),
    )
    registered = [
        replace(e.identity, llvm_flavor=launching)
        for direction in ("fwd", "dgrad", "wgrad")
        for e in gc.registered_conv_grouped_instances("gfx950", direction=direction)
        if e.identity.is_direct
    ]
    for direction in ("fwd", "dgrad", "wgrad"):
        for kw in shapes:
            req = gc.ConvGroupedRequest(arch="gfx950", direction=direction, **kw)
            problem, _ = gc._direct_problem(req)
            dks.direct_plans(cache_of(registered), problem, direction, "gfx950")

    tiled = next(i for i in registered if i.algorithm == "direct_wgrad_tiled")
    slab = replace(
        tiled,
        knobs=json.dumps(
            {
                **json.loads(tiled.knobs),
                "slab": True,
                "dw16": False,
                "one_split": False,
            },
            sort_keys=True,
        ),
    )
    dense = gc._direct_problem(
        gc.ConvGroupedRequest(arch="gfx950", direction="wgrad", **shapes[0])
    )[0]
    plan, why = dks.plan_for(
        cache_of([slab]), slab, "k.hsaco", {"kernel_name": "k"}, dense, "gfx950"
    )
    assert plan is not None, why
    replicated = replace(
        tiled,
        arch="gfx1250",
        wave_size=32,
        algorithm="direct_wgrad",
        knobs=json.dumps({"image_per_block": True, "ws_replicas": 4, "wave_size": 32}),
    )
    meta = {"kernel_name": "k", "spec_wave_size": 32}
    plan, why = dks.plan_for(
        cache_of([replicated]), replicated, "k.hsaco", meta, dense, "gfx1250"
    )
    assert plan is not None, why

    # The rows-in-registers forward (gfx950; no instance of it is registered) reads
    # its weights through a cached weight-format helper, looked up at its flavor.
    forward = next(i for i in registered if i.direction == "direct_fwd")
    rr = replace(
        forward, algorithm="direct_fwd_rr_mfma", knobs=json.dumps({"odd_c": True})
    )
    wide = gc._direct_problem(
        gc.ConvGroupedRequest(
            arch="gfx950",
            direction="fwd",
            **dict(shapes[0], C=192, K=128),
        )
    )[0]
    plan, why = dks.plan_for(
        cache_of([rr]), rr, "k.hsaco", {"kernel_name": "k"}, wide, "gfx950"
    )
    assert plan is not None, why

    assert all(built.values()), {k: len(v) for k, v in built.items()}
    assert {f for flavors in built.values() for f in flavors} == {launching}


@pytest.mark.parametrize("cached", ("llvm22", "llvm24"))
def test_dgrad_via_fwd_looks_up_the_transpose_at_the_forward_flavor(
    monkeypatch, cached
):
    """dgrad_via_fwd_plans looks the filter transpose up at the LLVM flavor of
    the forward plan it feeds: with the forward kernel at llvm24, a transpose
    cached only at llvm22 is a rejection with the flavor reason, and one
    cached at llvm24 is the plan's first step."""
    from types import SimpleNamespace

    fwd_identity = SimpleNamespace(
        llvm_flavor="llvm24", algorithm="direct_fwd_stub", label="stub"
    )
    fwd_plan = dks.DirectPlan(fwd_identity, (), {}, ())

    def fake_direct_plans(
        cache, problem, direction, arch, dgrad_filter=False, options=None
    ):
        return ([], []) if dgrad_filter else ([fwd_plan], [])

    class _Cache:
        def entry_meta(self, identity):
            if identity.llvm_flavor == cached:
                return {"kernel_name": f"transpose_{cached}"}
            return None

        def hsaco_path(self, identity):
            return f"transpose_{identity.llvm_flavor}.hsaco"

    monkeypatch.setattr(dks, "direct_plans", fake_direct_plans)
    plans, rejected = dks.dgrad_via_fwd_plans(
        _Cache(), _problem(groups=1, cpg=64, kpg=64), _ARCH
    )
    if cached == "llvm24":
        assert rejected == []
        (plan,) = plans
        assert plan.steps[0].kernel_name == "transpose_llvm24"
        assert plan.steps[0].hsaco_path == "transpose_llvm24.hsaco"
    else:
        assert plans == []
        assert rejected == [
            (
                fwd_identity,
                "dgrad via forward: no cached filter transpose at the forward "
                "kernel's LLVM flavor (llvm24)",
            )
        ]


def test_wgrad_wmma_validators_take_a_column_padding_iff_per_axis():
    """Each WMMA wgrad kernel's own validator, not just the cache's outer
    gate, accepts a column padding of its own exactly when its variant is in
    PER_AXIS_PAD_VARIANTS: a variant added to the tuple whose validator still
    calls one_padding_reason (or the reverse) fails here."""
    from kernels.conv import direct_aot_jobs as daj
    from kernels.conv import direct_variants as dv

    shapes = (  # dense, grouped (4 and 8 channels per group), depthwise
        dict(groups=1, cpg=64, kpg=64),
        dict(groups=16, cpg=8, kpg=8),
        dict(groups=16, cpg=4, kpg=4),
        dict(groups=64, cpg=1, kpg=1),
    )
    variants = [
        v
        for v, (d, _) in daj.DIRECT_CAPABILITIES.items()
        if d == "wgrad" and "wmma" in v
    ]
    assert len(variants) >= 3, variants
    for variant in variants:
        rows = daj.DIRECT_CAPABILITIES[variant][1]
        knobs = next(iter(_knob_grid(variant, "gfx1250", "fp16", rows[0])))
        checked = False
        for shape in shapes:
            same = _problem(**shape, dtype="fp16")
            spec = dv.make_direct_spec(variant, same, knobs, 32)
            if not dv.validate_direct_spec(variant, spec, "gfx1250")[0]:
                continue  # not this variant's shape
            own = replace(same, pad_w=0)
            spec = dv.make_direct_spec(variant, own, knobs, 32)
            ok, why = dv.validate_direct_spec(variant, spec, "gfx1250")
            assert ok == (variant in dv.PER_AXIS_PAD_VARIANTS), (variant, why)
            checked = True
        assert checked, variant


def _rr_plans(plans):
    return [p for p in plans if p.identity.algorithm == "direct_fwd_rr_mfma"]


def test_rr_forward_plan_formats_the_weights_then_convolves(cache):
    """The shipped rr route: step one writes the MFMA weight format into
    ``ws_wf``, step two reads it as the conv's weights; the plan's workspace is
    the spec's own ``workspace_bytes``."""
    problem = _problem(N=8, H=56, W=56, groups=1, cpg=64, kpg=64)
    plans, _ = dks.direct_plans(cache, problem, "fwd", _ARCH)
    rr = _rr_plans(plans)
    assert rr
    for plan in rr:
        fmt, conv = plan.steps
        assert fmt.buffers == ("w", None, "ws_wf")
        assert conv.buffers == ("x", "ws_wf", "y")
        assert list(plan.workspaces) == ["ws_wf"]
        assert plan.workspaces["ws_wf"] > 0
        assert plan.identity.algorithm == "direct_fwd_rr_mfma"


def test_one_by_s_forward_folds_to_an_unfolded_rr_plan(cache):
    """A 1x3 pad-0 problem is served by the rr kernel on its Sx1 fold
    ([N*H, W, 1, C]); PlanOptions(fold_1d=False) turns the route off."""
    problem = _problem(
        N=4, H=64, W=128, groups=1, cpg=128, kpg=256, KH=1, KW=3, PAD=0, pad_w=0
    )
    fold = dks.folded_1d_problem(problem)
    assert (fold.N, fold.H, fold.W, fold.KH, fold.KW) == (256, 128, 1, 3, 1)
    plans, _ = dks.direct_plans(cache, problem, "fwd", _ARCH)
    folded = _rr_plans(plans)
    assert folded
    for plan in folded:
        geom = plan.steps[-1].conv_args.geom
        assert (geom.Ho, geom.Wo) == (fold.Ho, 1)
    plans, _ = dks.direct_plans(
        cache, problem, "fwd", _ARCH, options=dks.PlanOptions(fold_1d=False)
    )
    assert _rr_plans(plans) == []


# ---------------------------------------------------------------------------
# The native-NCHW table: its own capability table, walked only on request.
# ---------------------------------------------------------------------------


def test_native_nchw_rows_stay_out_of_the_nhwc_table():
    from kernels.conv.direct_aot_jobs import (
        DIRECT_CAPABILITIES,
        DIRECT_NCHW_CAPABILITIES,
        direct_capabilities,
    )
    from kernels.conv.direct_variants import (
        DIRECT_NCHW_VARIANTS,
        DIRECT_NCHW_WGRAD,
        variant_layout,
    )

    assert not set(DIRECT_CAPABILITIES) & set(DIRECT_NCHW_VARIANTS)
    assert set(DIRECT_NCHW_CAPABILITIES) <= set(DIRECT_NCHW_VARIANTS)
    # The wgrad binary takes N/H/W/C/K as kernargs, so it has rows too.
    assert DIRECT_NCHW_WGRAD in DIRECT_NCHW_CAPABILITIES
    assert direct_capabilities() is DIRECT_CAPABILITIES
    assert direct_capabilities("NHWC") is DIRECT_CAPABILITIES
    assert direct_capabilities("NCHW") is DIRECT_NCHW_CAPABILITIES
    assert {variant_layout(v) for v in DIRECT_CAPABILITIES} == {"NHWC"}
    assert {variant_layout(v) for v in DIRECT_NCHW_VARIANTS} == {"NCHW"}


@pytest.mark.parametrize("bad", ["nchw", "NHCW", "", None, 1])
def test_a_bad_layout_is_refused_not_counted_as_nothing(bad):
    from kernels.conv.direct_aot_jobs import count_direct_jobs, direct_capabilities
    from kernels.conv.direct_variants import check_direct_layout

    with pytest.raises(ValueError, match="layout"):
        check_direct_layout(bad)
    with pytest.raises(ValueError, match="layout"):
        direct_capabilities(bad)
    with pytest.raises(ValueError, match="layout"):
        count_direct_jobs(("fwd", "dgrad", "wgrad"), _ARCH, layout=bad)
    with pytest.raises(ValueError, match="layout"):
        dks.enumerate_direct_jobs(
            arch=_ARCH,
            target=ArchTarget.from_gfx(_ARCH),
            directions=("fwd",),
            layout=bad,
        )


def test_the_default_layout_is_the_nhwc_table():
    from kernels.conv.direct_aot_jobs import count_direct_jobs

    dirs = ("fwd", "dgrad", "wgrad")
    assert count_direct_jobs(dirs, _ARCH) == count_direct_jobs(
        dirs, _ARCH, layout="NHWC"
    )
    assert count_direct_jobs(dirs, _ARCH, layout="NCHW") > 0


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_every_native_nchw_row_is_built_on_gfx950(dtype):
    from kernels.conv.direct_aot_jobs import DIRECT_NCHW_CAPABILITIES
    from kernels.conv.direct_variants import DIRECT_SPLIT_REDUCE, DIRECT_WGRAD_FOLD

    jobs = dks.enumerate_direct_jobs(
        arch=_ARCH,
        target=ArchTarget.from_gfx(_ARCH),
        directions=("fwd", "dgrad", "wgrad"),
        dtype=dtype,
        layout="NCHW",
    )
    built = {
        (j.identity.algorithm, j.identity.filter_h, j.identity.stride_h) for j in jobs
    }
    # The split-C forward rows also build the shared fold helper they launch,
    # the partial-slot wgrads (depthwise, patch) the wgrad fold.
    algorithms = {j.identity.algorithm for j in jobs}
    helpers = {DIRECT_SPLIT_REDUCE, DIRECT_WGRAD_FOLD}
    assert algorithms - helpers == set(DIRECT_NCHW_CAPABILITIES)
    assert DIRECT_SPLIT_REDUCE in algorithms
    for variant, (_, caps_list) in DIRECT_NCHW_CAPABILITIES.items():
        for c in caps_list:
            assert (variant, c.KH, c.stride) in built, (variant, c)


def test_the_nhwc_planner_skips_native_nchw_binaries(monkeypatch):
    """A native-NCHW binary in the cache (an explicit layout="NCHW" sweep put
    it there) has no NHWC launch geometry: direct_plans must not offer it."""
    from types import SimpleNamespace

    from kernels.conv.direct_variants import DIRECT_NCHW_FWD

    identity = SimpleNamespace(algorithm=DIRECT_NCHW_FWD, dtype_a="fp16")
    cache = SimpleNamespace(compatible=lambda *a, **k: [(identity, "x.hsaco", {})])

    def no_plan(*a, **k):
        raise AssertionError("a native-NCHW identity reached plan_for")

    monkeypatch.setattr(dks, "plan_for", no_plan)
    problem = DirectConvProblem(
        N=1, H=16, W=16, groups=1, cpg=64, kpg=64, KH=3, KW=3, PAD=1, stride=1
    )
    assert dks.direct_plans(cache, problem, "fwd", _ARCH) == ([], [])


@pytest.mark.parametrize("kpg", (3, 4))
def test_native_nchw_fwd_small_k_caps_yield_only_small_k_rows(kpg):
    """A baked-K native-NCHW cap takes only its small-K geometries: routing it
    through the general grid would build kernels the small-K binary never
    uses. Both K = 3 and K = 4 produce jobs, and every one is small-K."""
    from kernels.conv.direct_aot_jobs import DIRECT_NCHW_CAPABILITIES
    from kernels.conv.direct_variants import DIRECT_NCHW_FWD

    caps = next(c for c in DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_FWD][1] if c.kpg == kpg)
    jobs = [
        job
        for _, job in dks._caps_jobs(_ARCH, 64, DIRECT_NCHW_FWD, "fwd", caps, "fp16")[1]
    ]
    assert jobs
    assert all(job.spec_kwargs.get("smallk") for job in jobs)
