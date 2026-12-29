# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Validator gates of the direct wgrad kernels (CPU only, no GPU, no torch).

Every gate has a twin in the C++ engine; parity configs 117..128 of
``tests/parity/conv_direct_grouped_emit.py`` pin that both engines build or
reject the same specs.
"""

import pytest

from kernels.common.conv_direct_dw_wgrad import (
    DwWgradColsSpec,
    DwWgradLdsSpec,
    build_dw_wgrad_cols,
    build_dw_wgrad_lds,
    is_valid_dw_wgrad_cols_spec,
    is_valid_dw_wgrad_lds_spec,
)
from kernels.common.conv_direct_dw_wgrad_mfma import (
    DwWgradMfmaSpec,
    is_valid_dw_wgrad_mfma_spec,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_grouped_wgrad_mfma import (
    GroupedWgradMfmaSpec,
    is_valid_grouped_wgrad_mfma_spec,
)
from kernels.common.conv_direct_wgrad_gather import (
    WgradGatherSpec,
    build_wgrad_gather,
    is_valid_wgrad_gather_spec,
)
from kernels.common.conv_direct_wgrad_tiled import (
    DirectWgradTiledSpec,
    build_direct_wgrad_tiled,
    is_valid_wgrad_tiled_spec,
)
from rocke.core.ir import type_bits

_LDS_BUDGET = 160 * 1024


def _p(**over) -> DirectConvProblem:
    kw = dict(N=2, H=16, W=32, groups=1, cpg=64, kpg=64, dtype="bf16")
    kw.update(over)
    return DirectConvProblem(**kw)


def _dw(C: int, **over) -> DirectConvProblem:
    return _p(groups=C, cpg=1, kpg=1, **over)


def _walk(ops):
    for op in ops:
        yield op
        for region in op.regions:
            yield from _walk(region.ops)


def _lds_allocated(kernel) -> int:
    total = 0
    for op in _walk(kernel.body.ops):
        if op.name == "tile.smem_alloc":
            t = op.results[0].type
            n = 1
            for d in t.shape:
                n *= d
            total += n * type_bits(t.elem) // 8
    return total


_BUILT = [
    (build_dw_wgrad_cols, DwWgradColsSpec(problem=_dw(3, KH=7, KW=7, PAD=3, W=64))),
    (
        build_dw_wgrad_cols,
        DwWgradColsSpec(problem=_dw(8, KH=9, KW=9, PAD=4), threads=64),
    ),
    (build_dw_wgrad_lds, DwWgradLdsSpec(problem=_dw(64))),
    (
        build_dw_wgrad_lds,
        DwWgradLdsSpec(problem=_dw(64, stride=2, W=40), lanes_w=8, prefetch=1),
    ),
    (
        build_dw_wgrad_lds,
        DwWgradLdsSpec(problem=_dw(40), lanes_c=4, lanes_w=16, cols_per_lane=2),
    ),
    (build_wgrad_gather, WgradGatherSpec(problem=_p(cpg=3, kpg=24, stride=2))),
    (
        build_wgrad_gather,
        WgradGatherSpec(problem=_p(cpg=24, kpg=96, stride=2), wave_k16=1, waves_k=6),
    ),
    (build_wgrad_gather, WgradGatherSpec(problem=_p(cpg=4, kpg=32), prefetch=1)),
    (build_direct_wgrad_tiled, DirectWgradTiledSpec(problem=_p())),
    (
        build_direct_wgrad_tiled,
        DirectWgradTiledSpec(problem=_p(), q_groups=2, waves_k=2, rows_per_seg=6),
    ),
    # Ping-pong on one wave group: one more row buffer than the prefetch needs.
    (
        build_direct_wgrad_tiled,
        DirectWgradTiledSpec(problem=_p(), pingpong=True, rows_per_seg=12),
    ),
    (
        build_direct_wgrad_tiled,
        DirectWgradTiledSpec(
            problem=_p(N=4, W=8, cpg=32, kpg=32),
            waves_k=1,
            waves_c=1,
            rows_per_seg=15,
            unfold_n=4,
        ),
    ),
    (
        build_direct_wgrad_tiled,
        DirectWgradTiledSpec(
            problem=_p(),
            waves_k=2,
            wave_c16=1,
            prefetch=3,
            row_unroll=4,
            rows_per_seg=0,
            target_blocks=512,
        ),
    ),
]


@pytest.mark.parametrize("build,spec", _BUILT, ids=lambda x: getattr(x, "name", ""))
def test_lds_bytes_is_what_the_builder_allocates(build, spec):
    """The validators gate on lds_bytes(); it has to count the padded DMA
    slots and the reduction buffers the builder actually allocates."""
    assert spec.lds_bytes() == _lds_allocated(build(spec))


@pytest.mark.parametrize(
    "spec,valid,rings",
    [
        # 3x3 stride 2, 8 x 32 lanes, prefetch 5: the logical rows are 145,152 B,
        # the whole-wave DMA slots 200,704 B (plus the 8 KiB reduction).
        (
            DwWgradLdsSpec(problem=_dw(64, stride=2), prefetch=5),
            is_valid_dw_wgrad_lds_spec,
            200_704,
        ),
        # C = 3 stride 2 over sixteen k-waves: 68,736 B logical, 196,864 B allocated.
        (
            WgradGatherSpec(
                problem=_p(cpg=3, kpg=64, stride=2), wave_k16=1, waves_k=16
            ),
            is_valid_wgrad_gather_spec,
            196_864,
        ),
        # Sixteen waves of 256 x 256 channels, six ring buffers of 32 KiB.
        (
            DirectWgradTiledSpec(
                problem=_p(cpg=256, kpg=256),
                waves_k=8,
                waves_c=2,
                prefetch=5,
                row_unroll=6,
            ),
            is_valid_wgrad_tiled_spec,
            196_608,
        ),
    ],
)
def test_padded_lds_footprint_over_budget_is_rejected(spec, valid, rings):
    assert spec.lds_bytes() >= rings > _LDS_BUDGET
    ok, why = valid(spec)
    assert not ok and "LDS" in why


def test_small_c_reduction_buffer_over_budget_is_rejected():
    spec = DwWgradColsSpec(problem=_dw(8, KH=11, KW=11, PAD=5), threads=512)
    assert spec.lds_bytes() == 512 * 88 * 4
    ok, why = is_valid_dw_wgrad_cols_spec(spec)
    assert not ok and "LDS" in why


def test_small_c_epilogue_covers_more_outputs_than_threads():
    """KW * C = 72 accumulators over 64 threads: two epilogue passes."""
    spec = DwWgradColsSpec(problem=_dw(8, KH=9, KW=9, PAD=4), threads=64)
    assert is_valid_dw_wgrad_cols_spec(spec)[0]
    stores = [
        op
        for op in _walk(build_dw_wgrad_cols(spec).body.ops)
        if op.name.startswith("memref.global_store")
    ]
    assert len(stores) == 2


_LDS_DMA_SPECS = [
    (DwWgradLdsSpec(problem=_dw(64)), is_valid_dw_wgrad_lds_spec),
    (WgradGatherSpec(problem=_p(cpg=3, kpg=24, stride=2)), is_valid_wgrad_gather_spec),
    (DirectWgradTiledSpec(problem=_p()), is_valid_wgrad_tiled_spec),
]


@pytest.mark.parametrize("spec,valid", _LDS_DMA_SPECS)
@pytest.mark.parametrize("arch", ["gfx942", "gfx1151", "gfx1201", "gfx1250"])
def test_lds_dma_kernels_need_wave64_and_16_byte_dma(spec, valid, arch):
    """The rings are filled by 16-byte buffer_load ... lds from 64-lane waves:
    gfx942 DMAs one dword per lane, the RDNA targets are wave32."""
    assert valid(spec, "gfx950")[0]
    ok, why = valid(spec, arch)
    assert not ok and (arch in why or "wave64" in why)


@pytest.mark.parametrize("spec,valid", _LDS_DMA_SPECS)
def test_unknown_target_is_rejected(spec, valid):
    ok, why = valid(spec, "gfx000")
    assert not ok and "unknown gfx target" in why


@pytest.mark.parametrize(
    "spec,valid",
    [
        (
            DwWgradColsSpec(problem=_dw(3, W=64), target_blocks=0),
            is_valid_dw_wgrad_cols_spec,
        ),
        (DwWgradLdsSpec(problem=_dw(64), target_blocks=0), is_valid_dw_wgrad_lds_spec),
        (
            WgradGatherSpec(problem=_p(cpg=3, kpg=24, stride=2), target_blocks=0),
            is_valid_wgrad_gather_spec,
        ),
        (
            DirectWgradTiledSpec(problem=_p(), target_blocks=0),
            is_valid_wgrad_tiled_spec,
        ),
        (
            DwWgradMfmaSpec(problem=_dw(64), target_blocks=0),
            is_valid_dw_wgrad_mfma_spec,
        ),
        (
            DwWgradMfmaSpec(problem=_dw(64), target_blocks=-1),
            is_valid_dw_wgrad_mfma_spec,
        ),
        (
            GroupedWgradMfmaSpec(problem=_p(groups=16, cpg=4, kpg=4), target_blocks=0),
            is_valid_grouped_wgrad_mfma_spec,
        ),
        (
            GroupedWgradMfmaSpec(problem=_p(groups=16, cpg=4, kpg=4), target_blocks=-1),
            is_valid_grouped_wgrad_mfma_spec,
        ),
        # -3 % 3 == 0 and 30 % -3 == 0: without the sign check the row loop
        # runs no iterations and dW stays zero.
        (DirectWgradTiledSpec(problem=_p(), row_unroll=-3), is_valid_wgrad_tiled_spec),
        # Ping-pong on one wave group splits the waves into two halves.
        (
            DirectWgradTiledSpec(
                problem=_p(), pingpong=True, waves_k=1, waves_c=1, rows_per_seg=12
            ),
            is_valid_wgrad_tiled_spec,
        ),
        # Its unroll must cover the extra row buffer (prefetch + 2 = 4).
        (
            DirectWgradTiledSpec(
                problem=_p(), pingpong=True, row_unroll=3, rows_per_seg=12
            ),
            is_valid_wgrad_tiled_spec,
        ),
        (
            DirectWgradTiledSpec(problem=_p(), rows_per_seg=-3),
            is_valid_wgrad_tiled_spec,
        ),
        # 31 is not a multiple of the unroll (3): the row loop runs 31 // 3
        # trips and each segment's last row is never read.
        (
            DirectWgradTiledSpec(problem=_p(), rows_per_seg=31),
            is_valid_wgrad_tiled_spec,
        ),
    ],
)
def test_degenerate_knobs_are_rejected(spec, valid):
    assert not valid(spec)[0]


# 8 channel tiles (block 64 x 32 over 128 x 128) and 16 segments: the budget,
# not the segment count, decides the split.
_AUTO_BUDGET = (dict(N=8, H=7, W=40, cpg=128, kpg=128), dict(waves_k=2, wave_c16=1))


@pytest.mark.parametrize(
    "over,kw,want_splits",
    [
        (dict(N=1, H=30), dict(waves_k=2, wave_c16=1, prefetch=3, row_unroll=4), 1),
        (dict(N=4, H=15, W=40), dict(waves_k=2, unfold_n=4, target_blocks=3), 3),
        (dict(N=16, H=64, W=64, cpg=256, kpg=512), dict(waves_k=2, wave_c16=1), 8),
        (
            dict(N=8, H=7, W=7),
            dict(q_groups=2, pingpong=True, waves_k=2, wave_k16=1),
            4,
        ),
        # floor(12 / 8) = 1 split; ceil would give 2 and a second round.
        (_AUTO_BUDGET[0], dict(_AUTO_BUDGET[1], target_blocks=12), 1),
        # floor(1 / 8) = 0: clamped to one split, else the grid is empty and
        # dW stays zero.
        (_AUTO_BUDGET[0], dict(_AUTO_BUDGET[1], target_blocks=1), 1),
    ],
)
def test_auto_launch_covers_each_segment_once_in_one_round(over, kw, want_splits):
    """rows_per_seg 0: one segment per strip, at most target_blocks blocks
    (at least one per channel tile), and the in-kernel walk (block split
    takes segments split, split + n_splits, ...) visits every segment of
    every channel tile exactly once."""
    kw = dict(kw)
    kw.setdefault("target_blocks", 512)
    spec = DirectWgradTiledSpec(problem=_p(**over), rows_per_seg=0, **kw)
    assert is_valid_wgrad_tiled_spec(spec)[0]
    p, tiles = spec.problem, spec.n_channel_tiles()
    segs = -(-p.N // spec.unfold_n) * -(-p.Wo // spec.strip_w)
    assert spec.n_segments() == segs
    splits = spec.n_splits()
    assert splits == want_splits
    assert spec.launch_geometry()[0][0] == tiles * splits
    assert tiles * splits <= max(spec.target_blocks, tiles)
    seen = [0] * segs
    for split in range(splits):
        for vsplit in range(split * spec.q_groups, (split + 1) * spec.q_groups):
            for seg in range(vsplit, segs, splits * spec.q_groups):
                seen[seg] += 1
    assert seen == [1] * segs


@pytest.mark.parametrize(
    "spec",
    [
        DirectWgradTiledSpec(problem=_p(), prefetch=-1),
        # n_buffers is prefetch + 2 here, so -2 makes it 0.
        DirectWgradTiledSpec(problem=_p(), pingpong=True, prefetch=-2, rows_per_seg=12),
    ],
)
def test_prefetch_making_n_buffers_zero_is_refused(spec):
    """Refused by the prefetch gate (the C++ engine's reason), not raised as a
    ZeroDivisionError by the row_unroll % n_buffers check."""
    assert spec.n_buffers == 0
    assert is_valid_wgrad_tiled_spec(spec) == (False, "prefetch must be >= 1")


def test_single_group_pingpong_keeps_an_extra_row_buffer():
    """The lagging half reads row t while the leading half refills a buffer;
    one buffer more than the prefetch keeps that buffer out of row t's reach."""
    base = DirectWgradTiledSpec(problem=_p(), prefetch=3, rows_per_seg=60)
    pp = DirectWgradTiledSpec(problem=_p(), prefetch=3, rows_per_seg=60, pingpong=True)
    qg2 = DirectWgradTiledSpec(
        problem=_p(), prefetch=3, q_groups=2, waves_k=2, pingpong=True, rows_per_seg=60
    )
    assert (base.n_buffers, pp.n_buffers, qg2.n_buffers) == (4, 5, 4)
    assert pp.lds_bytes() == base.lds_bytes() * 5 // 4
    assert pp.unroll == 15  # lcm(n_buffers, KH)
    assert pp.threads_per_block == base.threads_per_block
    assert is_valid_wgrad_tiled_spec(pp)[0]


@pytest.mark.parametrize(
    "spec,valid",
    [
        (
            DwWgradColsSpec(problem=_dw(3, W=64, dtype=None)),
            is_valid_dw_wgrad_cols_spec,
        ),
        (DwWgradLdsSpec(problem=_dw(64, dtype=None)), is_valid_dw_wgrad_lds_spec),
        (
            WgradGatherSpec(problem=_p(cpg=3, kpg=24, stride=2, dtype=None)),
            is_valid_wgrad_gather_spec,
        ),
        (DirectWgradTiledSpec(problem=_p(dtype=None)), is_valid_wgrad_tiled_spec),
    ],
)
def test_missing_dtype_is_rejected(spec, valid):
    assert not valid(spec)[0]


@pytest.mark.parametrize(
    "spec,valid",
    [
        (DwWgradColsSpec(problem=_dw(3, W=64, dil_h=2)), is_valid_dw_wgrad_cols_spec),
        (DwWgradLdsSpec(problem=_dw(64, dil_h=2)), is_valid_dw_wgrad_lds_spec),
        (
            WgradGatherSpec(problem=_p(cpg=3, kpg=24, stride=2, dil_h=2)),
            is_valid_wgrad_gather_spec,
        ),
        (DirectWgradTiledSpec(problem=_p(dil_h=2)), is_valid_wgrad_tiled_spec),
        (DwWgradMfmaSpec(problem=_dw(64, dil_h=2)), is_valid_dw_wgrad_mfma_spec),
        (
            GroupedWgradMfmaSpec(problem=_p(groups=16, cpg=4, kpg=4, dil_h=2)),
            is_valid_grouped_wgrad_mfma_spec,
        ),
    ],
)
def test_dilated_problem_is_refused_with_the_shared_text(spec, valid):
    """Every direct wgrad validator refuses a dilated problem with
    ``dilation_reason``'s text; the host ctest ``conv_direct_dw_dgrad_host``
    pins the C++ validators to the same literal."""
    assert valid(spec) == (False, "this direct conv kernel has no dilation (got 2x1)")


def test_dw_mfma_launch_extents_must_match_the_grid():
    """The depthwise MFMA wgrad rebuilds its grid from the N, C, Hi and Wo
    kernargs (its unit loop and the xcd_pair re-key): a launch whose kernargs
    come from another problem is refused on the host, one extent at a time."""
    from dataclasses import replace

    spec = DwWgradMfmaSpec(problem=_dw(72, N=2, H=17, W=23, stride=2), xcd_pair=True)
    spec.check_launch_extents(spec.problem)
    for over in (dict(N=3), dict(groups=136), dict(H=19), dict(W=27)):
        with pytest.raises(ValueError, match=r"kernargs \(N, C, Hi, Wo\)"):
            spec.check_launch_extents(replace(spec.problem, **over))


def test_slab_fold_launch_must_read_the_slabs_the_wgrad_wrote():
    from kernels.common.conv_direct_wgrad_tiled import check_wgrad_slab_fold_launch

    spec = DirectWgradTiledSpec(problem=_p(N=4, H=40), slab=True, target_blocks=8)
    parts = spec.n_splits()
    assert parts >= 2
    p = spec.problem
    n_el = p.groups * p.kpg * p.KH * p.KW * p.cpg
    check_wgrad_slab_fold_launch(parts, parts, n_el, 4 * parts * n_el)
    # More scratch than the slabs is fine: the fold masks slab indices >= parts.
    check_wgrad_slab_fold_launch(parts, parts, n_el, 4 * parts * n_el + 64)
    for bad in (parts - 1, parts + 1):
        with pytest.raises(ValueError, match="slabs"):
            check_wgrad_slab_fold_launch(parts, bad, n_el, 4 * bad * n_el)
    with pytest.raises(ValueError, match="A_bytes"):
        check_wgrad_slab_fold_launch(parts, parts, n_el, 4 * parts * n_el - 4)


def test_slab_fold_launch_refuses_a_partial_quad_and_a_scratch_past_2gib():
    from kernels.common.conv_direct_wgrad_tiled import check_wgrad_slab_fold_launch

    # a 1x1 conv with K = C = 3 has 9 dW elements: the fold's last quad would
    # store past dW and read past the scratch
    for n_el in (9, 10, 11):
        with pytest.raises(ValueError, match="multiple of 4"):
            check_wgrad_slab_fold_launch(2, 2, n_el, 4 * 2 * n_el)
    check_wgrad_slab_fold_launch(2, 2, 12, 4 * 2 * 12)
    # the scratch size is an i32 kernarg
    n_el = 1 << 20
    with pytest.raises(ValueError, match="2 GiB"):
        check_wgrad_slab_fold_launch(512, 512, n_el, 4 * 512 * n_el)
    check_wgrad_slab_fold_launch(511, 511, n_el, 4 * 511 * n_el)
    # a caller's scratch past the i32 range cannot wrap the A_bytes kernarg
    with pytest.raises(ValueError, match="A_bytes=2147483648"):
        check_wgrad_slab_fold_launch(2, 2, 12, 1 << 31)
    check_wgrad_slab_fold_launch(2, 2, 12, (1 << 31) - 4)


def test_reserved_parity_indices_are_refusals(monkeypatch):
    """Parity configs 467..496 of conv_direct_grouped_emit.py are unassigned:
    the emitter refuses them with ValueError (a builder-style refusal the gates
    accept), not the "unknown config" exit that ends the family, so the
    pp_sched block from 497, the tiled-wgrad knob block from 506, the flex
    helpers from 527 and the second knob block from 535 stay reachable."""
    import importlib.util
    from pathlib import Path

    parity = Path(__file__).resolve().parent / "parity"
    monkeypatch.syspath_prepend(str(parity))
    path = parity / "conv_direct_grouped_emit.py"
    spec = importlib.util.spec_from_file_location("_grouped_emit_reserved", path)
    emit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(emit)

    assert emit._WGRAD_SK_CFG_BASE == 427
    assert emit._RESERVED_END_CFG_BASE == 467
    assert emit._FOLD_KNOB_CFG_BASE == 450
    assert emit._spec(426)[0] == "dw_dgrad_stream"
    assert emit._spec(427)[0] == "wgrad"
    assert emit._spec(432)[0] == "wgrad"
    assert emit._spec(433)[0] == "spatial"
    assert emit._spec(449) is not None
    assert emit._spec(450)[0] == "dw_wgrad_fold"
    assert emit._DW_ADIR_CFG_BASE == 461
    assert emit._spec(461)[0] == "dw_wgrad_mfma"
    assert emit._SPATIAL_DOT2_CFG_BASE == 464
    assert emit._spec(464)[0] == "spatial"
    assert emit._spec(466)[0] == "spatial"
    # 467..496 are unassigned: refused, so the pp_sched block (497..505), the
    # tiled-wgrad knob blocks (506..526, 535..547) and the flex helper block
    # (527..534) stay reachable.
    assert emit._WGRAD_PPS_CFG_BASE == 497
    assert emit._spec(497)[0] == "wgrad_tiled"
    assert emit._spec(505)[0] == "wgrad_tiled"
    for idx in (467, 496):
        with pytest.raises(ValueError, match=f"config index {idx} is reserved"):
            emit._spec(idx)
    assert emit._WGRAD_KNOB_CFG_BASE == 506
    assert emit._spec(506)[0] == "wgrad_tiled"
    assert emit._spec(526)[0] == "wgrad_tiled"
    assert emit._spec(527) is not None
    assert emit._WGRAD_KNOB2_CFG_BASE == 535
    assert emit._spec(535)[0] == "wgrad_tiled"
    assert emit._spec(547)[0] == "wgrad_tiled"
