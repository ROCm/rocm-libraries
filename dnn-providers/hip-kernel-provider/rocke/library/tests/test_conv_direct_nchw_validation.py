# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only checks of the native-NCHW direct conv validators.

Each family's validator must refuse what its kernel cannot compute -- with a
reason, never an exception: a problem outside the family (groups, dtype, a
dilated filter off stride 1, stride, an unaligned width), a knob below 1
(every tile, wave and chunk knob divides somewhere in the derived geometry)
and an operand that reaches the masked-access offset. The launch guards hold a
launch to the same bounds: the runtime extents and size kernargs of a forward
/ dgrad binary (:func:`check_nchw_launch`) and the byte-size and ``split`` kernargs of a
wgrad one (:func:`check_direct_nchw_wgrad_launch`). The C++ twins refuse
the same configs; ``tests/parity/conv_direct_nchw_*_emit.{c,py}`` pin that
both engines agree (a SIGFPE there reads as a CRASH, not a refusal).

No GPU, no torch.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_common import (
    I32_MAX,
    OOB_BASE,
    check_nchw_launch,
    check_positive,
    nchw_operand_bytes,
)
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    is_valid_direct_nchw_dgrad_spec,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    is_valid_direct_nchw_fwd_spec,
)
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    check_direct_nchw_wgrad_launch,
    direct_nchw_wgrad_launch_values,
    is_valid_direct_nchw_wgrad_spec,
    xcd_remap_host,
)
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_WGRAD,
    validate_direct_spec,
)

_ARCH = "gfx950"
_FAMILIES = {
    "fwd": (DirectNchwFwdSpec, is_valid_direct_nchw_fwd_spec, DIRECT_NCHW_FWD),
    "dgrad": (DirectNchwDgradSpec, is_valid_direct_nchw_dgrad_spec, DIRECT_NCHW_DGRAD),
    "wgrad": (DirectNchwWgradSpec, is_valid_direct_nchw_wgrad_spec, DIRECT_NCHW_WGRAD),
}
# Knobs that divide somewhere in each family's derived geometry.
_DIVISOR_KNOBS = {
    "fwd": ("tile_i", "tile_j", "tile_k", "ck", "waves_m", "waves_n", "wave_size"),
    "dgrad": ("tile_i", "tile_j", "tile_c", "ck", "waves_m", "waves_n", "wave_size"),
    "wgrad": (
        "tile_m",
        "tile_c",
        "tile_h",
        "tile_w",
        "waves_m",
        "waves_c",
        "waves_t",
        "y_groups",
    ),
}


def _problem(**kw):
    base = dict(
        N=2,
        H=32,
        W=32,
        groups=1,
        cpg=64,
        kpg=64,
        KH=3,
        KW=3,
        PAD=1,
        stride=1,
        dtype="fp16",
    )
    base.update(kw)
    return DirectConvProblem(**base)


def _spec(family, problem=None, **knobs):
    cls, _, _ = _FAMILIES[family]
    return cls(problem=problem or _problem(), **knobs)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_the_default_spec_is_valid(family):
    _, is_valid, _ = _FAMILIES[family]
    assert is_valid(_spec(family), _ARCH) == (True, "ok")


@pytest.mark.parametrize("family", sorted(_FAMILIES))
@pytest.mark.parametrize(
    "change, needle",
    [
        (dict(groups=2), "groups"),
        (dict(dtype="fp32"), "dtype"),
        (dict(dil_h=2, dil_w=2, stride=2), "dilated filter takes stride 1"),
        (dict(stride=3), "stride"),
        (dict(W=12), "W"),
    ],
    ids=["groups2", "fp32", "dilation2", "stride3", "W12"],
)
def test_a_problem_outside_the_family_is_refused(family, change, needle):
    _, is_valid, variant = _FAMILIES[family]
    spec = _spec(family, _problem(**change))
    ok, why = is_valid(spec, _ARCH)
    assert not ok and needle in why, why
    # ... and the AOT sweep's entry point says the same, not an exception.
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
@pytest.mark.parametrize("cpg, kpg", [(32, 1), (1, 32)])
def test_a_grouped_binary_refuses_one_channel_on_either_side(family, cpg, kpg):
    # The grouped binaries take more than one input AND output channel per
    # group: each side alone at 1 is refused.
    _, is_valid, variant = _FAMILIES[family]
    spec = _spec(family, _problem(groups=2, cpg=cpg, kpg=kpg), grouped=True)
    ok, why = is_valid(spec, _ARCH)
    assert (ok, why) == (False, "grouped: depthwise (1 channel per group) not served")
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)


@pytest.mark.parametrize(
    "family, knob",
    [(f, k) for f in sorted(_DIVISOR_KNOBS) for k in _DIVISOR_KNOBS[f]],
)
@pytest.mark.parametrize("value", [0, -1])
def test_a_knob_below_one_is_refused_with_a_reason(family, knob, value):
    _, is_valid, variant = _FAMILIES[family]
    spec = replace(_spec(family), **{knob: value})
    ok, why = is_valid(spec, _ARCH)
    assert not ok
    assert why == f"{knob} must be a positive integer (got {value})"
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)


@pytest.mark.parametrize("bad", [0, -3, 1.5, True, "8", None])
def test_check_positive_refuses_anything_but_a_positive_int(bad):
    with pytest.raises(ValueError, match="must be a positive integer"):
        check_positive(tile=bad)
    check_positive(tile=1, ck=32)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_an_operand_past_the_masked_access_offset_is_refused(family):
    # Masked accesses are redirected to a fixed byte offset past every
    # operand, so an operand reaching it would read or write real data:
    # N 16384 makes X 2 GiB. Half that fits, so the size is the reason.
    _, is_valid, variant = _FAMILIES[family]
    spec = _spec(family, _problem(N=16384))
    ok, why = is_valid(spec, _ARCH)
    assert not ok and "must fit below the masked" in why, why
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)
    assert is_valid(_spec(family, _problem(N=8192)), _ARCH) == (True, "ok")


# ---- launch guards ----------------------------------------------------------
_RUNTIME_FAMILIES = ("dgrad", "fwd")  # N, H, W, C, K are kernargs


def _launch(spec, problem):
    """check_nchw_launch with the size kernargs ``problem`` implies."""
    a, d = nchw_operand_bytes(spec, problem)
    check_nchw_launch(spec, problem, a_bytes=a, d_bytes=d)


@pytest.mark.parametrize("family", _RUNTIME_FAMILIES)
def test_the_launch_guard_accepts_other_runtime_extents(family):
    spec = _spec(family)
    _launch(spec, spec.problem)
    _launch(spec, _problem(N=3, H=17, W=64, cpg=128, kpg=96))


@pytest.mark.parametrize("family", _RUNTIME_FAMILIES)
def test_the_launch_guard_refuses_size_kernargs_off_the_problem(family):
    # The w_tail fix re-reads the element at A_bytes - 2 as A's last one, and
    # a larger size defeats the bounds check: both sizes must be exact.
    spec = _spec(family)
    a, d = nchw_operand_bytes(spec, spec.problem)
    p = spec.problem
    x, y = 2 * p.N * p.total_c * p.H * p.W, 2 * p.N * p.total_k * p.Ho * p.Wo
    assert (a, d) == ((y, x) if family == "dgrad" else (x, y))
    for sizes, name in (
        (dict(a_bytes=a + 2, d_bytes=d), "A_bytes"),
        (dict(a_bytes=a - 2, d_bytes=d), "A_bytes"),
        (dict(a_bytes=a, d_bytes=d + 2), "D_bytes"),
        (dict(a_bytes=True, d_bytes=d), "A_bytes"),
    ):
        with pytest.raises(ValueError, match=f"{name} .* implied by the problem"):
            check_nchw_launch(spec, spec.problem, **sizes)


def test_the_masked_access_offset_is_an_i32_offset():
    assert 0 < OOB_BASE <= I32_MAX < 2**31


@pytest.mark.parametrize("family", _RUNTIME_FAMILIES)
def test_the_launch_guard_refuses_an_operand_just_past_the_offset(family):
    # C 64, 32x32, stride 1: X and Y are 131072 B per image and the masked
    # accesses reach ck * H * W elements (65536 B) past an operand, so N 16255
    # ends below OOB_BASE (0x7F000000) and N 16256 does not.
    spec = _spec(family)
    _launch(spec, _problem(N=16255))
    with pytest.raises(ValueError, match="must fit below the masked"):
        _launch(spec, _problem(N=16256))


@pytest.mark.parametrize(
    "family, change, needle",
    [
        ("fwd", dict(W=36), "W 36 must be a multiple of 8"),
        ("dgrad", dict(W=36), "Wo 36 must be a multiple of 8"),
        ("fwd", dict(cpg=48), "not divisible by ck"),
        ("dgrad", dict(kpg=48), "not divisible by ck"),
    ],
    ids=["fwd-W36", "dgrad-Wo36", "fwd-C48", "dgrad-K48"],
)
def test_the_launch_guard_refuses_unaligned_runtime_extents(family, change, needle):
    with pytest.raises(ValueError, match=needle):
        _launch(_spec(family), _problem(**change))


@pytest.mark.parametrize("family", _RUNTIME_FAMILIES)
@pytest.mark.parametrize(
    "change, name",
    [
        (dict(stride=2), "stride"),
        (dict(KH=5, KW=5, PAD=2), "KH"),
        (dict(PAD=0), "PAD"),
        (dict(dtype="bf16"), "dtype"),
    ],
    ids=["stride", "filter", "pad", "dtype"],
)
def test_the_launch_guard_refuses_a_problem_the_binary_did_not_bake(
    family, change, name
):
    with pytest.raises(ValueError, match=f"launch problem {name} .* differs"):
        _launch(_spec(family), _problem(**change))


@pytest.mark.parametrize("family", _RUNTIME_FAMILIES)
@pytest.mark.parametrize("extent", ["N", "H", "W", "cpg", "kpg"])
def test_the_launch_guard_refuses_an_empty_extent(family, extent):
    with pytest.raises(ValueError, match="must be a positive integer"):
        _launch(_spec(family), _problem(**{extent: 0}))


def _wgrad_bytes(spec):
    p = spec.problem
    return 2 * p.N * p.total_k * p.Ho * p.Wo, 2 * p.N * p.total_c * p.H * p.W


def test_the_wgrad_launch_guard_accepts_the_implied_sizes():
    spec = _spec("wgrad")
    dy, x = _wgrad_bytes(spec)
    for split in (1, 2, 7, spec.n_tiles):
        check_direct_nchw_wgrad_launch(spec, dy, x, split)
    vals = direct_nchw_wgrad_launch_values(spec, 1, 2, 3, dy, x, 2)
    # The pointers and sizes, then the runtime extents (and the tile-count
    # magic pairs, test_conv_direct_nchw_wgrad.py).
    assert {k: vals[k] for k in ("dY", "X", "dW", "dY_bytes", "X_bytes", "split")} == (
        dict(dY=1, X=2, dW=3, dY_bytes=dy, X_bytes=x, split=2)
    )
    # The device's XCD count is the last kernarg before groups (8 by default).
    assert list(vals)[-1] == "num_xcds" and vals["num_xcds"] == 8
    assert direct_nchw_wgrad_launch_values(spec, 1, 2, 3, dy, x, 2, 6)["num_xcds"] == 6
    for bad in (0, -1, True, 6.0):
        with pytest.raises(ValueError, match="num_xcds"):
            direct_nchw_wgrad_launch_values(spec, 1, 2, 3, dy, x, 2, bad)
    p = spec.problem
    assert [vals[k] for k in ("N", "C", "K", "H", "W", "Ho", "Wo")] == [
        p.N,
        p.total_c,
        p.total_k,
        p.H,
        p.W,
        p.Ho,
        p.Wo,
    ]


@pytest.mark.parametrize("which, delta", [(0, 2), (0, -2), (1, 2), (1, -2)], ids=str)
def test_the_wgrad_launch_guard_refuses_a_mismatched_byte_size(which, delta):
    spec = _spec("wgrad")
    sizes = list(_wgrad_bytes(spec))
    sizes[which] += delta
    name = ("dY_bytes", "X_bytes")[which]
    with pytest.raises(ValueError, match=f"{name} .* implied by the spec"):
        check_direct_nchw_wgrad_launch(spec, *sizes, 1)
    with pytest.raises(ValueError, match=name):
        direct_nchw_wgrad_launch_values(spec, 1, 2, 3, *sizes, 1)


@pytest.mark.parametrize("split", [0, -1, 1.0, True])
def test_the_wgrad_launch_guard_refuses_a_split_below_one(split):
    spec = _spec("wgrad")
    with pytest.raises(ValueError, match="split must be a positive integer"):
        check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), split)


def test_the_wgrad_launch_guard_refuses_a_split_without_atomics():
    spec = _spec("wgrad", atomic=False)
    assert is_valid_direct_nchw_wgrad_spec(spec, _ARCH) == (True, "ok")
    check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), 1)
    with pytest.raises(ValueError, match="needs atomic=True"):
        check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), 2)


def test_the_wgrad_launch_guard_refuses_a_grid_past_i32_block_ids():
    # C = K = 128 at 64x64 tiles: 4 blocks per split.
    spec = _spec("wgrad", _problem(cpg=128, kpg=128))
    check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), I32_MAX // 4)
    with pytest.raises(ValueError, match="i32 block ids"):
        check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), I32_MAX // 4 + 1)


def test_the_wgrad_launch_guard_bounds_the_i32_tile_partition():
    # One (c, k) tile, so the grid bound alone would admit split up to I32_MAX;
    # the kernel's i32 ``n_tiles + split - 1`` must still fit.
    spec = _spec("wgrad")
    assert spec.grid(1)[:2] == (1, 1)
    limit = I32_MAX - spec.n_tiles + 1
    check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), limit)
    for split in (limit + 1, I32_MAX):
        with pytest.raises(ValueError, match="i32 tile partition"):
            check_direct_nchw_wgrad_launch(spec, *_wgrad_bytes(spec), split)


@pytest.mark.parametrize("xcds", [1, 6, 8])
@pytest.mark.parametrize("n_blocks", range(1, 130))
def test_the_xcd_remap_is_a_bijection_on_any_grid(n_blocks, xcds):
    # Every grid size and XCD count (the num_xcds kernarg: 8 on gfx950 and the
    # 304-CU gfx942 part, 6 on the 228-CU one), the tail included
    # (n_blocks % xcds != 0): each logical tile is visited exactly once.
    ids = sorted(xcd_remap_host(lin, n_blocks, xcds) for lin in range(n_blocks))
    assert ids == list(range(n_blocks))


@pytest.mark.parametrize("split", [1, 3, 5, 7, 9])
def test_the_xcd_remap_is_a_bijection_on_the_launched_grids(split):
    # The launched 1-D grid: (c tiles x y-groups) x k tiles x split, here
    # 3 x 5 x split blocks -- never a multiple of 8.
    spec = _spec(
        "wgrad",
        _problem(cpg=48, kpg=80),
        tile_c=16,
        tile_m=16,
        waves_c=1,
        waves_m=1,
    )
    assert is_valid_direct_nchw_wgrad_spec(spec, _ARCH) == (True, "ok")
    n = spec.launch_grid(split)[0]
    assert n == 3 * 5 * split and n % 8
    assert sorted(xcd_remap_host(lin, n) for lin in range(n)) == list(range(n))


def _tapgemm_spec(**knobs):
    """Parity config 78: the tap-GEMM dgrad, fp16 3x3 s2 p1 C3 K32 W64."""
    base = dict(
        atom="16x16x32", waves_m=1, waves_n=4, ck=32, tap_gemm=3, tile_i=4, tile_j=64
    )
    base.update(knobs)
    return DirectNchwDgradSpec(
        problem=_problem(H=64, W=64, cpg=3, kpg=32, stride=2), **base
    )


@pytest.mark.parametrize(
    "knobs, why",
    [
        (dict(), "ok"),
        (dict(tile_j=0), "tap_gemm: tile_j a positive multiple of 16"),
        (dict(tile_j=-16), "tap_gemm: tile_j a positive multiple of 16"),
        (dict(tile_j=8), "tap_gemm: tile_j a positive multiple of 16"),
        (dict(tile_j=24), "tap_gemm: tile_j a positive multiple of 16"),
        (dict(tile_i=0), "tap_gemm: tile_i >= 1"),
        (dict(ck=0), "tap_gemm: ck 32, K % ck"),
        (dict(ck=-32), "tap_gemm: ck 32, K % ck"),
        (dict(ck=48), "tap_gemm: ck 32, K % ck"),
        # Outside the envelope the parity configs and GPU cases cover: two
        # k-atoms per chunk, two overlap-add passes, 2 waves.
        (dict(ck=64), "tap_gemm: ck 32, K % ck"),
        (dict(tile_i=8), "tap_gemm: tile_i * tile_j <= 64 * waves_n"),
        (dict(tile_i=8, waves_n=8), "ok"),
        (dict(waves_n=2, tile_i=2), "tap_gemm: waves_n 4/8"),
    ],
)
def test_the_tap_gemm_tile_and_chunk_rules(knobs, why):
    # The reasons conv_direct_nchw_host.cpp holds the C++ mirror to; a zero or
    # negative tile / chunk is a reason, not a ZeroDivisionError or a build.
    spec = _tapgemm_spec(**knobs)
    assert is_valid_direct_nchw_dgrad_spec(spec, _ARCH) == (why == "ok", why)
    assert validate_direct_spec(DIRECT_NCHW_DGRAD, spec, _ARCH) == (why == "ok", why)


@pytest.mark.parametrize(
    "KH, KW, PAD, why",
    [
        (3, 3, 1, "ok"),
        (5, 5, 2, "ok"),
        (7, 7, 3, "ok"),
        (1, 1, 0, "tap_gemm: KH, KW odd and >= 3"),
        (2, 2, 0, "tap_gemm: KH, KW odd and >= 3"),
        (4, 4, 1, "tap_gemm: KH, KW odd and >= 3"),
        (3, 4, 1, "tap_gemm: KH, KW odd and >= 3"),
    ],
)
def test_the_tap_gemm_takes_odd_filters(KH, KW, PAD, why):
    # A 1x1 or even filter leaves a stride phase without taps; no parity
    # config or GPU case covers that. conv_direct_nchw_host.cpp holds the C++
    # mirror to the same reason.
    p = _problem(H=64, W=64, cpg=3, kpg=32, stride=2, KH=KH, KW=KW, PAD=PAD)
    spec = replace(_tapgemm_spec(tg_ng=1), problem=p)
    assert is_valid_direct_nchw_dgrad_spec(spec, _ARCH) == (why == "ok", why)


@pytest.mark.parametrize("tap", [False, True])
def test_tg_kchunks_zero_is_one_chunk(tap):
    # The C++ normalized() reads a zero-filled tg_kchunks as 1; Python agrees:
    # the same spec, verdict and kernel name, with and without tap_gemm.
    if tap:
        zero, one = _tapgemm_spec(tg_kchunks=0), _tapgemm_spec()
    else:
        p = _problem(H=16, W=16, cpg=64, kpg=64)
        zero = DirectNchwDgradSpec(problem=p, tg_kchunks=0)
        one = DirectNchwDgradSpec(problem=p)
    assert zero == one and zero.tg_kchunks == 1
    assert zero.kernel_name() == one.kernel_name()
    assert is_valid_direct_nchw_dgrad_spec(zero, _ARCH) == (True, "ok")
