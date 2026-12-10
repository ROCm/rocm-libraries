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
    assert not ok and arch in why


_RDNA = ("gfx1200", "gfx1201", "gfx12-generic", "gfx1100", "gfx1151", "gfx11-generic")


@pytest.mark.parametrize("arch", _RDNA)
def test_dw_lds_wave32_stages_through_registers(arch):
    """Without the LDS DMA the RDNA targets fill the same rings through
    registers (16-byte buffer loads + 16-byte LDS stores), at wave_size 32."""
    spec = DwWgradLdsSpec(problem=_dw(64), lanes_w=16, wave_size=32)
    assert spec.kernel_name().endswith("_w32")
    assert is_valid_dw_wgrad_lds_spec(spec, arch)[0]
    names = [op.name for op in _walk(build_dw_wgrad_lds(spec, arch).body.ops)]
    assert not any("async" in n for n in names)
    assert any(n.startswith("tile.smem_store") for n in names)


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx1250"])
def test_dw_lds_wave32_is_rdna_only(arch):
    ok, why = is_valid_dw_wgrad_lds_spec(
        DwWgradLdsSpec(problem=_dw(64), wave_size=32), arch
    )
    assert not ok and arch in why


@pytest.mark.parametrize(
    "over,split,groups",
    [
        (dict(KH=7, KW=7, PAD=3), (2, 7), (4, 1)),
        (dict(KH=5, KW=5, PAD=2, stride=2), (3, 5), (2, 1)),
        (dict(KH=1, KW=31, PAD=0, pad_w=15, W=64), (1, 16), (1, 2)),
    ],
)
def test_dw_lds_large_filters_split_into_windows(over, split, groups):
    """Large filters run as tap_rows x tap_cols windows, one per blockIdx.z,
    so the accumulators fit; whole they are rejected."""
    whole = DwWgradLdsSpec(problem=_dw(64, **over), lanes_w=16, wave_size=32)
    assert not is_valid_dw_wgrad_lds_spec(whole, "gfx1201")[0]
    spec = DwWgradLdsSpec(
        problem=_dw(64, **over),
        lanes_w=16,
        wave_size=32,
        tap_rows=split[0],
        tap_cols=split[1],
    )
    assert is_valid_dw_wgrad_lds_spec(spec, "gfx1201")[0]
    assert spec.tap_groups() == groups
    assert spec.launch_geometry()[0][2] == groups[0] * groups[1]
    assert f"tr{split[0]}tc{split[1]}" in spec.kernel_name()
    if "pad_w" in over:
        assert "_pw15_" in spec.kernel_name()
    build_dw_wgrad_lds(spec, "gfx1201")


def test_dw_lds_unsplit_name_and_grid_unchanged():
    spec = DwWgradLdsSpec(problem=_dw(64), wave_size=32)
    assert spec.launch_geometry()[0][2] == 1
    assert "tr" not in spec.kernel_name().split("_tb")[-1]


def test_dw_lds_wave32_fits_the_target_lds():
    # Stride-2, 32 lanes along columns: a 65-column X row in 8 ring slots.
    spec = DwWgradLdsSpec(problem=_dw(64, stride=2), wave_size=32)
    ok, why = is_valid_dw_wgrad_lds_spec(spec, "gfx1201")
    assert not ok and "65536" in why


@pytest.mark.parametrize("arch", _RDNA)
def test_dw_lds_rdna_aot_grid_is_the_table(arch):
    """The register-staged build carries exactly WGRAD_DW_RDNA_KNOBS (gfx11:
    WGRAD_DW_RDNA3_KNOBS), each knob row valid at wave_size 32 for both
    dtypes; capability rows without a table entry (3x3 "valid" padding) build
    nothing."""
    from kernels.conv import direct_aot_jobs as D
    from kernels.conv.direct_variants import make_direct_spec

    table = D.WGRAD_DW_RDNA3_KNOBS if "gfx11" in arch else D.WGRAD_DW_RDNA_KNOBS
    _, caps_list = D.DIRECT_CAPABILITIES["direct_wgrad_dw"]
    keys = set()
    for caps in caps_list:
        key = (caps.KH, caps.KW, caps.PAD, caps.pad_w, caps.stride)
        knobs = list(D._knob_grid("direct_wgrad_dw", arch, "fp16", caps))
        if key not in table:
            assert not knobs, key
            continue
        keys.add(key)
        want = {
            (lw, pf, rps, tb, tr, tc)
            for lws, pfs, rpss, tbs, (tr, tc) in table[key]
            for lw in lws
            for pf in pfs
            for rps in rpss
            for tb in tbs
        }
        got = [
            (
                k["lanes_w"],
                k["prefetch"],
                k["rows_per_seg"],
                k["target_blocks"],
                k.get("tap_rows", 0),
                k.get("tap_cols", 0),
            )
            for k in knobs
        ]
        assert len(got) == len(set(got)) and set(got) == want, key
        assert all(k["lanes_c"] == 8 for k in knobs)
        # Windows exactly where the whole filter is over the accumulator budget.
        assert all(bool(g[4]) == D.dw_wgrad_needs_split(caps) for g in got), key
        for dtype in ("fp16", "bf16"):
            probe = D.probe_problem(caps, dtype, "direct_wgrad_dw")
            for k in knobs:
                spec = make_direct_spec("direct_wgrad_dw", probe, k, wave_size=32)
                assert spec.staged
                ok, why = is_valid_dw_wgrad_lds_spec(spec, arch)
                assert ok, (key, k, why)
    assert keys == set(table)


@pytest.mark.parametrize("arch", ["gfx1201", "gfx11-generic"])
def test_rdna_wgrad_labels_rebuild(arch):
    """Every RDNA direct wgrad job (the passes and their folds, the 1x31 fold
    included) is rebuilt from its label by --compile-all."""
    from benchmarks.common import direct_kernel_sweep as dks
    from benchmarks.common.kernel_cache import KernelIdentity
    from kernels.conv.direct_aot_jobs import direct_job_for_identity
    from rocke.core.arch import ArchTarget

    jobs = [
        j
        for j in dks.enumerate_direct_jobs(
            arch=arch,
            target=ArchTarget.from_gfx(arch),
            directions=("wgrad",),
            dtype="bf16",
        )
        if j.identity.algorithm
        in ("direct_wgrad_dw", "direct_wgrad_smallk", "direct_wgrad_fold")
    ]
    assert {j.identity.algorithm for j in jobs} == {
        "direct_wgrad_dw",
        "direct_wgrad_smallk",
        "direct_wgrad_fold",
    }
    for j in jobs:
        label = j.identity.label()
        rebuilt = direct_job_for_identity(KernelIdentity.from_label(label))
        assert rebuilt.identity.label() == label


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_dw_lds_other_grids_unchanged(arch):
    """Off RDNA the knob grid is the LDS-DMA one and offers no window,
    so the large-filter rows build nothing there."""
    import itertools

    from kernels.conv import direct_aot_jobs as D

    _, caps_list = D.DIRECT_CAPABILITIES["direct_wgrad_dw"]
    base = [
        dict(lanes_c=8, lanes_w=lw, prefetch=pf, rows_per_seg=rps, target_blocks=tb)
        for lw, pf, rps, tb in itertools.product(
            D.WGRAD_DW_LANES_W, D.WGRAD_DW_PREFETCH, D.WGRAD_DW_RPS, D.WGRAD_DW_BLOCKS
        )
    ]
    for caps in caps_list:
        assert list(D._knob_grid("direct_wgrad_dw", arch, "bf16", caps)) == base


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
