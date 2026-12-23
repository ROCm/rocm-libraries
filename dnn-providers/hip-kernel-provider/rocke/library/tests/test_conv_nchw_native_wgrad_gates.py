# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The refusal and routing gates of the native-NCHW wgrad kernels, one case per
check, each tripping only its own check on an otherwise accepted spec, problem
or label and asserting that check's exact text (so dropping or weakening any
one check fails its case: the spec then validates, or a later check answers):

* ``pp_validate`` (``kernels/common/conv_direct_nchw_wgrad_pp.py``): every
  refusal of the row-pipelined mode, the knobs it ignores included;
* the two-stage refusal of ``DirectNchwWgradSpec.validate`` (no workspace
  without atomics);
* ``stem_reason`` (``kernels/common/conv_direct_nchw_stem_wgrad.py``) and
  ``pw_s2_reason`` / ``pw_s2_dgrad_reason``
  (``kernels/common/conv_direct_nchw_phase.py``), the routing of the stride-2
  stem and 1x1 stride-2 rows;
* the ``pw:`` / ``pwf:`` recipe gates of ``nchw_native_label_reason``
  (``builders/common/convolution_nchw_native.py``).

The C++ validator's twins are pinned by the refusal rows of
``tests/parity/conv_direct_nchw_wgrad_emit.{c,py}``, which only the byte-identity
gate runs; these run on every host. No GPU, no binding, no build.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import pytest

from builders.common import convolution_nchw_native as cn
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_phase import pw_s2_dgrad_reason, pw_s2_reason
from kernels.common.conv_direct_nchw_stem_wgrad import stem_reason
from kernels.common.conv_direct_nchw_wgrad import DirectNchwWgradSpec
from kernels.common.conv_direct_nchw_wgrad_pp import PP_IGNORED_KNOBS

# ---------------------------------------------------------------------------
# pp_validate
# ---------------------------------------------------------------------------


def _pp_problem(**over) -> DirectConvProblem:
    """The parity emitter's pp problem (config 85): fp16 3x3 s1 p1."""
    kw = dict(N=2, H=32, W=32, groups=1, cpg=64, kpg=64, KH=3, KW=3, PAD=1)
    kw.update(over)
    return DirectConvProblem(**kw)


@dataclass(frozen=True)
class _ShrunkOutput(DirectConvProblem):
    """A problem whose output extent is not the input's (a 3x3 s1 p1 problem
    always has Ho == H, so the "same" check needs a stand-in)."""

    @property
    def Ho(self) -> int:  # type: ignore[override]
        return self.H - 2


def _pp_spec(problem=None, **knobs) -> DirectNchwWgradSpec:
    kw = dict(pp=True, tile_h=0)
    kw.update(knobs)
    return DirectNchwWgradSpec(problem=problem or _pp_problem(), **kw)


_PP_REFUSALS = [
    ("dtype", _pp_spec(_pp_problem(dtype="fp32")), "unsupported dtype 'fp32'"),
    ("grouped", _pp_spec(grouped=True), "pp: groups must be 1"),
    (
        "groups",
        _pp_spec(_pp_problem(groups=2, cpg=32, kpg=32)),
        "pp: groups must be 1",
    ),
    (
        "filter_h",
        _pp_spec(_pp_problem(KH=5, PAD=2, pad_w=1)),
        "pp: 3x3 stride-1 pad-1 filters only",
    ),
    (
        "filter_w",
        _pp_spec(_pp_problem(KW=5, pad_w=2)),
        "pp: 3x3 stride-1 pad-1 filters only",
    ),
    (
        "stride",
        _pp_spec(_pp_problem(stride=2)),
        "pp: 3x3 stride-1 pad-1 filters only",
    ),
    (
        "dilation",
        _pp_spec(_pp_problem(dil_h=2, dil_w=2)),
        "pp: 3x3 stride-1 pad-1 filters only",
    ),
    (
        "same",
        _pp_spec(_ShrunkOutput(**vars(_pp_problem()))),
        "pp: needs Ho == H and Wo == W",
    ),
    ("W", _pp_spec(_pp_problem(W=36)), "pp: W 36 must be a multiple of 8"),
    ("w_tail", _pp_spec(w_tail=True), "pp: no tail binaries"),
    ("c_tail", _pp_spec(c_tail=True), "pp: no tail binaries"),
    ("c_mask", _pp_spec(c_mask=True), "pp: no tail binaries"),
    ("atomic", _pp_spec(atomic=False), "pp: needs the atomic epilogue"),
    ("tile_w", _pp_spec(tile_w=16), "pp: tile_w must be 32 or 64"),
    ("waves_t", _pp_spec(waves_t=3), "pp: waves_t and y_groups must be 1"),
    ("y_groups", _pp_spec(y_groups=3), "pp: waves_t and y_groups must be 1"),
    (
        "waves_m<1",
        _pp_spec(waves_m=0),
        "pp: tile_m must be waves * 16 * (1, 2 or 4)",
    ),
    (
        "waves_m pow2",
        _pp_spec(waves_m=3, tile_m=96),
        "pp: tile_m must be waves * 16 * (1, 2 or 4)",
    ),
    (
        "tile_m multiple",
        _pp_spec(tile_m=48),
        "pp: tile_m must be waves * 16 * (1, 2 or 4)",
    ),
    (
        "tile_m atoms",
        _pp_spec(tile_m=96, waves_m=1),
        "pp: tile_m must be waves * 16 * (1, 2 or 4)",
    ),
    (
        "tile_c atoms",
        _pp_spec(tile_c=48, waves_c=1, pp_pong=False),
        "pp: tile_c must be waves * 16 * (1, 2 or 4)",
    ),
    ("pp_depth", _pp_spec(pp_depth=0), "pp_depth must be >= 1"),
    # Bounded before pp_unroll (an lcm of the ring depths) is computed.
    ("pp_depth max", _pp_spec(pp_depth=9, pp_pong=False), "pp_depth must be <= 8"),
    (
        "pong waves",
        _pp_spec(waves_m=1, waves_c=1, tile_m=32, tile_c=32),
        "pp_pong needs an even wave count",
    ),
    (
        "pong waves_c",
        _pp_spec(waves_m=2, waves_c=1, tile_c=32),
        "pp_pong splits the waves_c halves",
    ),
    (
        "accumulators",
        _pp_spec(tile_m=128),
        "pp: 288 accumulator registers (> 192)",
    ),
    ("tile_h unroll", _pp_spec(tile_h=4), "pp: tile_h must be 0 or a multiple of 12"),
    (
        "tile_h negative",
        _pp_spec(tile_h=-12),
        "pp: tile_h must be 0 or a multiple of 12",
    ),
    (
        "odd C",
        _pp_spec(_pp_problem(cpg=66 + 1)),
        "pp: C must be even (packed 16-bit dW atomics)",
    ),
    (
        "masked-load offset",
        _pp_spec(_pp_problem(N=1 << 12, H=64, W=64)),
        "tensors must fit below the masked-load offset",
    ),
] + [
    (
        f"ignored {knob}",
        _pp_spec(**{knob: value}),
        f"pp: ignores {knob} (leave it at the default)",
    )
    for knob, value in (
        ("stage_group", 8),
        ("lds_pad", 0),
        ("waves_per_eu", 2),
        ("mfma_order", "ks"),
        ("prefetch", False),
        ("xcd_remap", False),
        ("epilogue", "direct"),
        ("kmap", "2row"),
        ("lds_wpad", 2),
        ("lds_buffers", 2),
    )
]


def test_the_pp_baselines_validate():
    """The specs the refusal cases edit (parity configs 85..89, the AOT grid's
    pp rows) are accepted, so each case's refusal is its own edit's."""
    for spec in (
        _pp_spec(),
        _pp_spec(two_stage=True, tile_m=32, waves_m=1),
        _pp_spec(_pp_problem(W=64), tile_w=64, pp_pong=False, tile_h=30),
        _pp_spec(tile_m=128, waves_m=4),
        _pp_spec(pp_depth=3, pp_pong=False, tile_h=12),
    ):
        spec.validate()


def test_a_two_stage_pp_takes_an_odd_channel_count():
    """Two-stage pp adds one f32 per tap (no packed pair), the channel edge
    masked: odd C is served there and refused only for the 16-bit atomics."""
    odd = _pp_problem(cpg=67)
    _pp_spec(odd, two_stage=True).validate()
    with pytest.raises(ValueError, match="^pp: C must be even"):
        _pp_spec(odd).validate()
    assert _pp_spec(pp_depth=8, pp_pong=False).validate() is None


def test_every_ignored_knob_has_a_refusal_case():
    cases = {name for name, _, _ in _PP_REFUSALS}
    assert {f"ignored {k}" for k in PP_IGNORED_KNOBS} <= cases


@pytest.mark.parametrize(
    "spec, reason",
    [pytest.param(s, r, id=n) for n, s, r in _PP_REFUSALS],
)
def test_pp_refusal(spec, reason):
    with pytest.raises(ValueError, match=f"^{re.escape(reason)}"):
        spec.validate()


# ---------------------------------------------------------------------------
# two_stage
# ---------------------------------------------------------------------------


def test_two_stage_needs_atomic():
    """Parity config 84: the fp32 workspace is added into, so plain stores
    are refused (the same spec with atomics validates)."""
    p = _pp_problem()
    DirectNchwWgradSpec(problem=p, two_stage=True).validate()
    DirectNchwWgradSpec(problem=p, atomic=False).validate()
    with pytest.raises(
        ValueError, match="^two_stage adds into the fp32 workspace: needs atomic$"
    ):
        DirectNchwWgradSpec(problem=p, atomic=False, two_stage=True).validate()


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize(
    "knobs",
    [
        pytest.param({}, id="dense"),
        pytest.param({"two_stage": True}, id="two_stage"),
        pytest.param(
            # The shipped grouped two-stage tiles (fixtures' wgrad_labels.txt).
            dict(grouped=True, two_stage=True, groups=4, tile_c=16, tile_m=16)
            | dict(tile_w=16, waves_c=1, waves_m=1, waves_t=3),
            id="grouped_two_stage",
        ),
        pytest.param({"pp": True, "tile_h": 0}, id="pp"),
        pytest.param(
            {"pp": True, "tile_h": 0, "two_stage": True, "tile_m": 32, "waves_m": 1},
            id="pp_two_stage",
        ),
    ],
)
def test_the_signature_is_the_built_kernels(dtype, knobs):
    """direct_nchw_wgrad_signature names and types every argument as the builder
    declares it: a two_stage binary's dW is the fp32 workspace, not the 16-bit dW."""
    from kernels.common.conv_direct_nchw_wgrad import (
        build_direct_conv_nchw_wgrad,
        direct_nchw_wgrad_signature,
    )

    knobs = dict(knobs)
    groups = knobs.pop("groups", 1)
    problem = _pp_problem(
        dtype=dtype, groups=groups, cpg=64 // groups, kpg=64 // groups
    )
    spec = DirectNchwWgradSpec(problem=problem, **knobs)
    spec.validate()

    kernel = build_direct_conv_nchw_wgrad(spec)
    want = [(p.name, p.type.name.replace(" ", "")) for p in kernel.params]
    got = direct_nchw_wgrad_signature(spec)
    assert [(a["name"], a["type"].replace(" ", "")) for a in got] == want
    io = "bf16" if dtype == "bf16" else "f16"
    assert dict(want)["dW"] == f"ptr<{'f32' if spec.two_stage else io},global>"


# ---------------------------------------------------------------------------
# stem_reason
# ---------------------------------------------------------------------------


def _stem(**over) -> DirectConvProblem:
    """A 3x3 / pad 1 stride-2 RGB stem (``stem_main_spec``'s first probe)."""
    kw = dict(N=128, H=224, W=224, groups=1, cpg=3, kpg=64, KH=3, KW=3, PAD=1)
    kw.update(stride=2)
    kw.update(over)
    return DirectConvProblem(**kw)


def test_the_stem_baselines_route():
    assert stem_reason(_stem()) is None
    assert stem_reason(_stem(KH=7, KW=7, PAD=3, N=16, H=1024, W=1024)) is None
    assert stem_reason(_stem(dtype="bf16", cpg=4)) is None


@pytest.mark.parametrize(
    "over, reason",
    [
        pytest.param(dict(groups=2, cpg=2), "groups must be 1", id="groups"),
        pytest.param(dict(stride=1), "stride 2 only", id="stride"),
        pytest.param(
            dict(KW=5, pad_w=1), "square odd filter, one padding", id="square"
        ),
        pytest.param(
            dict(KH=4, KW=4, PAD=1), "square odd filter, one padding", id="odd"
        ),
        pytest.param(dict(pad_w=0), "square odd filter, one padding", id="one pad"),
        pytest.param(dict(dil_h=2, dil_w=2, PAD=2), "no dilation", id="dilation"),
        pytest.param(dict(cpg=5), "C <= 4 only", id="channels"),
        pytest.param(dict(dtype="fp32"), "dtype fp32", id="dtype"),
        pytest.param(
            dict(H=226 - 1),
            "even H and W % 16 (16-element phase-split runs, phase Wo % 8)",
            id="odd H",
        ),
        pytest.param(
            dict(W=232),
            "even H and W % 16 (16-element phase-split runs, phase Wo % 8)",
            id="W % 16",
        ),
        pytest.param(
            dict(PAD=0),
            "the output extent must be the phase image's",
            id="extent",
        ),
    ],
)
def test_stem_refusal(over, reason):
    assert stem_reason(_stem(**over)) == reason


# ---------------------------------------------------------------------------
# pw_s2_reason / pw_s2_dgrad_reason
# ---------------------------------------------------------------------------


def _pw(**over) -> DirectConvProblem:
    kw = dict(N=2, H=56, W=56, groups=1, cpg=64, kpg=128, KH=1, KW=1, PAD=0)
    kw.update(stride=2)
    kw.update(over)
    return DirectConvProblem(**kw)


def test_the_pw_s2_baselines_route():
    assert pw_s2_reason(_pw()) is None
    assert pw_s2_reason(_pw(dtype="bf16", H=57, W=57)) is None
    assert pw_s2_dgrad_reason(_pw()) is None


@pytest.mark.parametrize(
    "over, reason",
    [
        pytest.param(dict(groups=2), "groups 1, no dilation", id="groups"),
        pytest.param(dict(dil_h=2, dil_w=2), "groups 1, no dilation", id="dilation"),
        pytest.param(dict(KH=3), "1x1, no padding, stride 2", id="KH"),
        pytest.param(dict(KW=3), "1x1, no padding, stride 2", id="KW"),
        pytest.param(dict(PAD=1, pad_w=0), "1x1, no padding, stride 2", id="PAD"),
        pytest.param(dict(pad_w=1), "1x1, no padding, stride 2", id="PAD_W"),
        pytest.param(dict(stride=1), "1x1, no padding, stride 2", id="stride"),
        pytest.param(dict(dtype="fp32"), "dtype fp32", id="dtype"),
    ],
)
def test_pw_s2_refusal(over, reason):
    p = _pw(**over)
    assert pw_s2_reason(p) == reason
    # The dgrad plan routes through the same gate first.
    assert pw_s2_dgrad_reason(p) == reason


def test_pw_s2_dgrad_needs_an_even_width():
    assert pw_s2_dgrad_reason(_pw(W=57)) == "even W (pair stores)"


# ---------------------------------------------------------------------------
# pw: / pwf: label gate
# ---------------------------------------------------------------------------

#: A shipped pw: main kernel (the IngestorGenerator wgrad label fixture).
_PW_LABEL = (
    "wgrad-direct_nchw_wgrad-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=32-"
    "tile_h=8-tile_m=64-tile_w=16-two_stage=true-waves_c=1-wave64-gfx950-llvm24"
)
_PW_REASON = "recipe {} runs a 1x1 stride-1 unpadded kernel of runtime channels"


@pytest.mark.parametrize("recipe", ["pw", "pwf"])
def test_the_pw_baselines_are_packageable(recipe):
    # The plain label packages too: each refusal below is the recipe's own.
    assert cn.nchw_native_label_reason(_PW_LABEL) is None
    assert cn.nchw_native_label_reason(f"{recipe}:{_PW_LABEL}") is None


@pytest.mark.parametrize("recipe", ["pw", "pwf"])
@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(dict(filter_h=3, filter_w=3, pad_h=1, pad_w=1), id="filter"),
        pytest.param(dict(filter_h=1, filter_w=3, pad_w=1), id="filter_w"),
        pytest.param(dict(filter_h=3, filter_w=1, pad_h=1), id="filter_h"),
        pytest.param(dict(stride_h=2, stride_w=2), id="stride"),
        pytest.param(dict(stride_w=2), id="stride_w"),
        pytest.param(dict(stride_h=2), id="stride_h"),
        pytest.param(dict(pad_h=1), id="pad_h"),
        pytest.param(dict(pad_w=1), id="pad_w"),
        pytest.param(dict(cpg=64), id="cpg"),
        pytest.param(dict(kpg=64), id="kpg"),
    ],
)
def test_pw_label_refusal(recipe, edit):
    identity = replace(cn.KernelIdentity.from_label(_PW_LABEL), **edit)
    reason = cn.nchw_native_label_reason(f"{recipe}:{identity.label()}")
    assert reason == _PW_REASON.format(recipe)


@pytest.mark.parametrize("recipe", ["pw", "pwf", "stem"])
def test_a_recipe_refuses_another_algorithm(recipe):
    label = _PW_LABEL.replace("-direct_nchw_wgrad-", "-direct_nchw_dw_wgrad-")
    why = cn.nchw_native_label_reason(f"{recipe}:{label}")
    assert why == "recipe %s runs direct_nchw_wgrad, not direct_nchw_dw_wgrad" % (
        recipe
    )


# ---------------------------------------------------------------------------
# stem: label gate (_stem_label_reason, stem_main_spec)
# ---------------------------------------------------------------------------

#: A shipped stem: phase kernel (the IngestorGenerator wgrad label fixture): the
#: 2x2 / pad 1 phase filter of the 3x3 stride-2 stem.
_STEM_LABEL = (
    "wgrad-direct_nchw_wgrad-fp16-2d-f2x2-p1x1-s1x1-d1x1-c0k0-c_mask=true-"
    "epilogue=lds-tile_c=16-tile_h=4-tile_m=16-two_stage=true-waves_c=1-waves_m=1-"
    "waves_t=2-wave64-gfx950-llvm24"
)
_STEM_REASON = (
    "recipe stem runs a T x T stride-1 phase kernel padded T // 2 of runtime channels"
)


def test_the_stem_baseline_is_packageable():
    identity = cn.KernelIdentity.from_label(_STEM_LABEL)
    assert cn.nchw_native_label_reason(f"stem:{_STEM_LABEL}") is None
    assert cn.stem_geometry(identity) == (3, 1)
    spec, why = cn.stem_main_spec(identity)
    assert why == "ok" and spec.problem.KH == spec.problem.KW == 2
    assert spec.problem.total_c == 12  # 4 phases x the probe's 3 channels


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(dict(filter_w=3, pad_w=1), id="non_square"),
        pytest.param(dict(pad_h=0, pad_w=0), id="pad_not_half"),
        pytest.param(dict(pad_w=0), id="pad_w"),
        pytest.param(dict(stride_h=2, stride_w=2), id="stride"),
        pytest.param(dict(dilation_h=2, dilation_w=2), id="dilation"),
        pytest.param(dict(filter_h=1, filter_w=1, pad_h=0, pad_w=0), id="t_below_2"),
        pytest.param(dict(cpg=3), id="cpg"),
        pytest.param(dict(kpg=16), id="kpg"),
    ],
)
def test_stem_label_refusal(edit):
    identity = replace(cn.KernelIdentity.from_label(_STEM_LABEL), **edit)
    assert cn.nchw_native_label_reason(f"stem:{identity.label()}") == _STEM_REASON


def test_a_stem_label_no_probe_accepts_is_refused():
    """A phase kernel of the right shape whose knobs no stem probe validates."""
    label = _STEM_LABEL.replace("waves_t=2", "waves_t=3")  # 3 does not divide 4 taps
    why = cn.nchw_native_label_reason(f"stem:{label}")
    assert why is not None and why.startswith("spec does not validate on a stem probe")
    assert cn.stem_main_spec(cn.KernelIdentity.from_label(label))[0] is None


# ---------------------------------------------------------------------------
# recipe-launch predicates (supports_gfx950_conv_nchw_native_aot_*)
# ---------------------------------------------------------------------------

_DW_LABEL = (
    "wgrad-direct_nchw_dw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-planes=1-rows=2-"
    "target_blocks=2048-tile_h=32-tile_w=64-vec=4-wave64-gfx950-llvm24"
)
_FWD_SPLIT_LABEL = (
    "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
    "lds_pad=16-split_c=2-stage_group=8-tile_i=8-tile_j=16-tile_k=32-waves_m=2-"
    "waves_n=2-waves_per_eu=2-whole_halo=true-wave64-gfx950-llvm20"
)
_ONE_STAGE_PW = _PW_LABEL.replace("two_stage=true-", "")
_PRED = "supports_gfx950_conv_nchw_native_aot_"

#: (predicate suffix, accepted instance_id, refused instance_id, refusal reason).
_LAUNCH_CASES = [
    pytest.param(
        "split_reduce",
        _FWD_SPLIT_LABEL,
        f"pw:{_PW_LABEL}",
        "a pw: instance has no split-C reduction",
        id="split_reduce",
    ),
    pytest.param(
        "subsample2",
        f"pw:{_PW_LABEL}",
        _PW_LABEL,
        "only a pw: / pwf: instance subsamples its input",
        id="subsample2",
    ),
    pytest.param(
        "wgrad_fold",
        _DW_LABEL,
        _PW_LABEL,
        "only a depthwise / patch wgrad instance folds partial slots",
        id="wgrad_fold",
    ),
    pytest.param(
        "stem_phase_split",
        f"stem:{_STEM_LABEL}",
        _PW_LABEL,
        "only a stem: instance splits its input into phases",
        id="stem_phase_split",
    ),
    pytest.param(
        "stem_gather",
        f"stem:{_STEM_LABEL}",
        _PW_LABEL,
        "only a stem: instance splits its input into phases",
        id="stem_gather",
    ),
    pytest.param(
        "wgrad_cast",
        _PW_LABEL,
        _ONE_STAGE_PW,
        "only a two_stage direct_nchw_wgrad instance casts a workspace",
        id="wgrad_cast",
    ),
]


@pytest.mark.parametrize("suffix, accept, refuse, reason", _LAUNCH_CASES)
def test_a_launch_predicate_accepts_and_refuses(suffix, accept, refuse, reason):
    supports = getattr(cn, _PRED + suffix)
    assert supports(cn.Gfx950ConvNchwNativeAotSpec(accept)) == (True, "ok")
    assert supports(cn.Gfx950ConvNchwNativeAotSpec(refuse)) == (False, reason)


@pytest.mark.parametrize("suffix", [c.values[0] for c in _LAUNCH_CASES])
def test_a_launch_predicate_passes_the_label_reason_through(suffix):
    supports = getattr(cn, _PRED + suffix)
    ok, why = supports(cn.Gfx950ConvNchwNativeAotSpec("not-a-label"))
    assert not ok and why.startswith("not a KernelIdentity label")
    ok, why = supports(cn.Gfx950ConvNchwNativeAotSpec(_PW_LABEL), arch="gfx90a")
    assert not ok and "gfx90a" in why


def test_the_stem_gate_refuses_a_non_wgrad_algorithm_itself():
    # Reached through nchw_native_label_reason the recipe check fires first;
    # the stem gate's own algorithm test guards a direct caller.
    identity = replace(
        cn.KernelIdentity.from_label(_STEM_LABEL), algorithm="direct_nchw_dw_wgrad"
    )
    assert cn._stem_label_reason(identity, "gfx950") == _STEM_REASON
