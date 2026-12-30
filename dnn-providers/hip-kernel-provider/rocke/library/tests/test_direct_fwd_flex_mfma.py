# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the gfx950 flattened-pixel implicit-GEMM MFMA direct forward
(``conv_direct_fwd_flex_mfma``, variant ``direct_fwd_flex_mfma``).

CPU: the validator, the AOT grid and the cache offer, the C++/Python engine
agreement and the run-side re-validation of the split_c knob. GPU (gfx950):
the output against a float64 numpy reference of the stored operands for each
layer type in FWD_FLEX_LAYERS
at small sizes; split_c 2 and 4 (with the split-reduce fold); K tails where
K % bk != 0 (K=136 with bk=128 and K=264 with bk=256); odd N*Ho*Wo pixel
tails; and C == 64 * split_c exactly.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library <python> -m pytest \\
        rocke/library/tests/test_direct_fwd_flex_mfma.py -v
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from kernels.common.conv_direct_fwd_flex_mfma import (
    FwdFlexMfmaSpec,
    build_fwd_flex_mfma,
    fwd_flex_mfma_reason,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv.direct_aot_jobs import (
    FWD_FLEX_GRP_KNOBS,
    FWD_FLEX_KEPT,
    FWD_FLEX_LAYERS,
    _flex_knobs,
)

from ._direct_conv_numeric import direct_fwd_reference, launch_direct_kernel, poisoned

_VARIANT = "direct_fwd_flex_mfma"


def _problem(
    N=2,
    H=37,
    W=41,
    C=192,
    K=136,
    KH=3,
    KW=3,
    PAD=1,
    pad_w=-1,
    stride=2,
    dil_h=1,
    dil_w=1,
    dtype="bf16",
):
    """A stride-2 3x3 bf16 forward: X is N x H x W x C, Y N x Ho x Wo x K.
    C=192 (multiple of 64), K=136 (multiple of 8), PAD=1 for 3x3 s2."""
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
        dtype=dtype,
    )


# --------------------------------------------------------------------------- CPU


#: Module-level WIP switches of conv_direct_fwd_flex_mfma.py and the value the
#: C++ port (library/cpp/instances/common/conv_direct_fwd_flex_mfma.cpp) hard
#: codes -- it has no switch of its own, so it only ever matches the Python
#: engine when these stay at exactly this value. ``K3_PROBE`` and
#: ``CS4_PROBE`` are timing probes that produce wrong results at any nonzero
#: value; every other one picks between emission paths the C++ port commits
#: to one of.  A flip here breaks byte-identity (``tools/check_byte_identity.py
#: --only direct_fwd_flex_mfma``) without the C++ side ever noticing, since it
#: has nothing to disagree with -- see cgmillette review N8.
_FLEX_WIP_SWITCHES = {
    "ROT": 97,
    "EPI_CONC": True,
    "EPI_COAL": True,
    "CS4_UNROLL": 1,
    "CS4_PF2": 1,
    "CS4_PRO": 1,
    "CS4_PREOPS": 1,
    "CS4_HLOC": 0,
    "CS4_HITEM": 1,
    "CS4_SBASE": 1,
    "CS4_SLIM": 1,
    "CS4_PROBE": 0,
    "CS4_WT_BITS": 1,
    "CS2_WT_HOIST": 1,
    "CS4_WT_HOIST": 1,
    "EPI_IMM": 1,
    "K2_DMIX": 3,
    "K3_PROBE": 0,
    "P1_DIV": 1,
    "P1_VEC": 1,
    "P1_WALK": 4,
    "P3_TAPS": 1,
    "P2_WFIRST": 0,
    "P2_G1PRE": 1,
    "P2_ZF": 0,
    "P2_STEPS": 1,
    "P2_LB": 1,
    "T1_DB": 1,
    "T5_EARLY": 1,
    "T3_ZF": 1,
    "T1_K1": 1,
    "S1_G1DMA": 6,
}


def test_wip_switches_are_pinned_to_the_c_ports_only_value():
    """Every module-level WIP switch stays at the one value the C++ port
    hardcodes (see ``_FLEX_WIP_SWITCHES``); flipping any of them silently
    breaks byte-identity instead of failing a build. Not a substitute for
    removing the dead branches the other values gate (cgmillette N8) -- a
    pin that catches the regression until that cleanup lands."""
    import kernels.common.conv_direct_fwd_flex_mfma as flex

    for name, want in _FLEX_WIP_SWITCHES.items():
        got = getattr(flex, name)
        assert (got, type(got)) == (want, type(want)), name


def test_arch_gate_is_capability_based():
    """The arch gate reads ArchTarget capabilities (wave64, 16-byte LDS DMA,
    mfma_f32_16x16x32), not an arch name; of the known arches only gfx950 has
    them all, so the AOT set stays gfx950-only."""
    from rocke.core.arch.target import known_arches

    ok = FwdFlexMfmaSpec(problem=_problem())
    for dtype in ("fp16", "bf16"):
        spec = replace(ok, problem=replace(ok.problem, dtype=dtype))
        passing = [a for a in known_arches() if fwd_flex_mfma_reason(spec, a) is None]
        assert passing == ["gfx950"], (dtype, passing)


def test_reasons():
    ok = FwdFlexMfmaSpec(problem=_problem())
    assert fwd_flex_mfma_reason(ok) is None
    for bk in (64, 128, 192, 256):
        assert fwd_flex_mfma_reason(replace(ok, bk=bk)) is None
    for sc in (1, 2, 3):
        # C=192, C/64=3: split_c in [1, 3] must pass
        assert fwd_flex_mfma_reason(replace(ok, split_c=sc)) is None, sc

    def why(**kw):
        return fwd_flex_mfma_reason(replace(ok, problem=replace(ok.problem, **kw)))

    # Channel granularity: C must be a multiple of 64
    assert "multiple of 64" in fwd_flex_mfma_reason(
        replace(ok, problem=replace(ok.problem, cpg=12))
    )
    assert "multiple of 8" in why(kpg=10)
    # split_c out of range: C=192, C/64=3, so split_c=4 is too large
    assert "split_c" in fwd_flex_mfma_reason(replace(ok, split_c=4))  # 4 > 3
    assert "split_c" in fwd_flex_mfma_reason(replace(ok, split_c=0))
    # stride and dilation must be >= 1
    assert "stride" in fwd_flex_mfma_reason(
        replace(ok, problem=replace(ok.problem, stride=0))
    )
    assert "dilation" in fwd_flex_mfma_reason(
        replace(ok, problem=replace(ok.problem, dil_h=0))
    )
    assert "dilation" in fwd_flex_mfma_reason(
        replace(ok, problem=replace(ok.problem, dil_w=0))
    )
    # groups must be 1
    assert "groups" in why(groups=2)
    # dtype
    assert "fp16/bf16" in why(dtype="fp32")
    # extent checks from problem_dims_reason
    assert why(cpg=0) == "cpg must be >= 1 (got 0)"
    assert why(kpg=0) == "kpg must be >= 1 (got 0)"
    assert why(N=0) == "N must be >= 1 (got 0)"
    # bk must be 64, 128, 192 or 256
    assert "bk must be 64, 128, 192 or 256" in fwd_flex_mfma_reason(replace(ok, bk=96))
    # zf is a ds epilogue: without ds the builder has no phases to zero
    assert fwd_flex_mfma_reason(replace(ok, zf=True)) == "zf: needs ds"
    # pad_w: flex supports per-axis padding; only pad_w < -1 is refused
    assert (
        fwd_flex_mfma_reason(replace(ok, problem=replace(ok.problem, pad_w=0))) is None
    )
    assert "pad_w must be -1" in fwd_flex_mfma_reason(
        replace(ok, problem=replace(ok.problem, pad_w=-3))
    )
    # Buffer size limits
    limit = "exceeds 2147483647 B, the i32 buffer range"
    assert why(H=1024, W=2048, cpg=768, kpg=768).startswith("input") and limit in why(
        H=1024, W=2048, cpg=768, kpg=768
    )
    assert "output" in why(H=16, W=16, cpg=64, kpg=1 << 27)
    assert "weights" in why(H=1, W=1, cpg=1 << 14, kpg=1 << 14)
    # Arch gates
    for arch in ("gfx942", "gfx90a"):
        assert fwd_flex_mfma_reason(ok, arch=arch) == (
            f"fwd_flex_mfma needs the 16-byte LDS DMA (absent on {arch})"
        )
    wave64 = "fwd_flex_mfma is a wave64 MFMA kernel"
    assert fwd_flex_mfma_reason(ok, arch="gfx1250") == wave64
    assert fwd_flex_mfma_reason(replace(ok, wave_size=32)) == wave64
    # cs 2: the tap count must be a multiple of 3 (a tap's stage is fixed)
    cs2 = replace(ok, cs=2, bx=128, bk=256)
    assert fwd_flex_mfma_reason(cs2) is None
    assert "tap count must be a multiple of 3" in fwd_flex_mfma_reason(
        replace(cs2, problem=replace(cs2.problem, KH=2, KW=2))
    )
    # grp: cs 1 and split_c 1, no ds, flat, k_tail or xt8 (ds itself needs
    # p.groups == 1, so flat is the reachable conflict to pin here)
    grouped = _grouped_problem()
    assert "grp: cs 1 and split_c 1" in fwd_flex_mfma_reason(
        FwdFlexMfmaSpec(problem=grouped, bk=64, grp=True, flat=True)
    )
    # tap count limit: KH * KW > 32 (at bk 128: at bk 256 the stages with
    # the 36-tap offset table pass the LDS first)
    bigfilter = replace(
        ok,
        bk=128,
        problem=replace(
            ok.problem, KH=6, KW=6, PAD=0, pad_w=0, stride=1, dil_h=1, dil_w=1
        ),
    )
    assert "32 taps" in fwd_flex_mfma_reason(bigfilter)
    # workspace slab size limit when split_c > 1: each slab is N*Ho*Wo*K*4 bytes;
    # input/output/weights OK but one slab > I32_MAX.
    # K=128, KH=KW=1, PAD=0, stride=1 -> Ho=H, Wo=W;
    # N=1, H=4096, W=1024: NHW=4194304; slab=4*4194304*128=2^31 > I32_MAX.
    # input=2*4194304*128=2^30 < I32_MAX; output=same; weights=2*128*1*128=32768.
    ws_spec = FwdFlexMfmaSpec(
        problem=_problem(
            N=1, H=4096, W=1024, C=128, K=128, KH=1, KW=1, PAD=0, pad_w=0, stride=1
        ),
        split_c=2,
    )
    reason = fwd_flex_mfma_reason(ws_spec)
    assert reason is not None and "workspace" in reason, reason
    # The whole workspace's size is an i32 kernarg: four 1 GiB slabs (each
    # within the buffer range) are refused.
    big_ws = FwdFlexMfmaSpec(
        problem=_problem(N=32, H=255, W=255, C=256, K=512, stride=2), split_c=4
    )
    assert big_ws.workspace_bytes == 4 << 30
    assert fwd_flex_mfma_reason(big_ws) == (
        "workspace exceeds 2147483647 B, the i32 byte-count kernarg"
    )
    # build raises when spec is invalid
    with pytest.raises(ValueError, match="bk must be 64, 128, 192 or 256"):
        build_fwd_flex_mfma(replace(ok, bk=96))


def test_multi_round_cases_overflow_the_persistent_grid():
    """The two GPU cases above that run more items than the persistent grid
    leave a partial last round."""
    from kernels.common.conv_direct_fwd_flex_mfma import PERSIST

    for kw, bk, items in (
        (
            dict(N=1, H=257, W=257, C=64, K=64, PAD=2, stride=1, dil_h=2, dil_w=2),
            128,
            259,
        ),
        (dict(N=2, H=91, W=91, C=128, K=512, PAD=1, stride=1), 128, 260),
    ):
        spec = FwdFlexMfmaSpec(problem=_problem(**kw), bk=bk)
        assert fwd_flex_mfma_reason(spec) is None
        assert spec.items() == items and spec.grid() == (PERSIST, 1, 1)
        assert items % PERSIST


def test_grouped_items():
    """The grouped WIP (grp) runs each group's K tiles in turn: items count
    groups * ceil(kpg / bk) K tiles, which exceeds ceil(total_k / bk) when
    kpg % bk != 0; the C++ host count is pinned to the same numbers
    (conv_direct_fwd_flex_mfma_host, test_items_count_k_tiles_per_group)."""
    p = replace(_problem(stride=1, H=19, W=21), groups=3, cpg=64, kpg=200)
    spec = FwdFlexMfmaSpec(problem=p, bk=128, split_c=1, grp=True)
    assert fwd_flex_mfma_reason(spec) is None
    # NX = 2 * 19 * 21 = 798: 4 pixel tiles; 3 groups x ceil(200 / 128) = 6
    assert spec.items() == 4 * 3 * 2
    dense = FwdFlexMfmaSpec(problem=replace(p, groups=1, kpg=600), bk=128, split_c=1)
    assert dense.items() == 4 * 5


def test_grid_and_items():
    # N=2, H=37, W=41 at stride 2: Ho=19, Wo=21; NX=2*19*21=798
    # ceil(798 / 256) = 4 pixel tiles; ceil(136 / 256) = 1 K tile; split_c=1
    # items = 4 * 1 * 1 = 4; grid = (min(4, 256), 1, 1) = (4, 1, 1)
    p = _problem()
    spec = FwdFlexMfmaSpec(problem=p, bk=256, split_c=1)
    items = spec.items()
    assert items == 4, items
    assert spec.grid() == (4, 1, 1)
    # split_c=2: items = 4 * 1 * 2 = 8
    spec2 = replace(spec, split_c=2)
    assert spec2.items() == 8
    assert spec2.grid() == (8, 1, 1)
    # workspace: 4 * split_c * N * Ho * Wo * K bytes
    assert spec.workspace_bytes == 0
    assert spec2.workspace_bytes == 4 * 2 * 2 * 19 * 21 * 136


def _grouped_problem(dtype="bf16"):
    """A grouped 3x3 forward whose per-group K (72) ends inside a bk 64 block:
    the K tiles are per group, so the grouped walk has groups *
    ceil(kpg / bk) = 4 of them where ceil(K / bk) counts 3."""
    return DirectConvProblem(
        N=1, H=15, W=15, groups=2, cpg=64, kpg=72, KH=3, KW=3, PAD=1, dtype=dtype
    )  # fmt: skip


def test_grouped_items_count_k_tiles_per_group():
    p = _grouped_problem()
    spec = FwdFlexMfmaSpec(problem=p, bk=64, grp=True)
    assert fwd_flex_mfma_reason(spec) is None
    # one 256-pixel tile (225 pixels) x 2 groups x ceil(72 / 64) K tiles; the
    # ungrouped count ceil(144 / 64) = 3 would leave the last item unlaunched.
    assert spec.items() == 4 and spec.grid() == (4, 1, 1)
    assert -(-p.total_k // spec.bk) == 3


def test_kernel_name_and_attrs():
    spec = FwdFlexMfmaSpec(problem=_problem(), name="rocke_fwd_flex_mfma")
    kernel = build_fwd_flex_mfma(spec)
    # kernel_name_join(name, f3x3, p1x1, s2, d1x1, k256, sc1) + bf16 suffix
    assert kernel.name == "rocke_fwd_flex_mfma_f3x3_p1x1_s2_d1x1_k256_sc1_bf16"
    assert kernel.attrs["lds_alias_scopes"] is True
    assert kernel.attrs["max_workgroup_size"] == 8 * 64

    spec2 = FwdFlexMfmaSpec(problem=_problem(dtype="fp16"), bk=128)
    name2 = build_fwd_flex_mfma(spec2).name
    # No bf16 suffix for fp16
    assert "fp16" not in name2 and "bf16" not in name2
    assert "k128" in name2


def test_ir_is_shape_independent():
    """One binary serves every batch, extent and channel count at runtime."""
    from rocke.core.ir_serialize import serialize

    def ir(**kw):
        spec = FwdFlexMfmaSpec(problem=_problem(**kw))
        return serialize(build_fwd_flex_mfma(spec)).replace(spec.kernel_name(), "k")

    assert ir() == ir(N=5, H=64, W=17, C=256, K=512)


@pytest.mark.parametrize("sw", [False, True])
def test_lds_dma_waits_one_state_after_the_m0_write(sw):
    """GFX9 needs one wait state between an SALU write of M0 and an LDS DMA
    reading it. The hazard recognizer cannot see inside the inline asm, so
    every M0 write of both DMA forms (``s_mov_b32`` per instruction, ``sw``'s
    ``s_add_u32`` off one stage base) is followed by an ``s_nop 0``."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    spec = FwdFlexMfmaSpec(problem=_problem(), sw=sw)
    ir = lower_kernel_to_llvm(build_fwd_flex_mfma(spec, arch="gfx950"), arch="gfx950")
    n_m0 = ir.count("s_mov_b32 m0, ") + ir.count("s_add_u32 m0, ")
    assert n_m0 > 0
    assert ir.count("s_add_u32 m0, " if sw else "s_mov_b32 m0, ") > 0
    assert ir.count("\\0A\\09s_nop 0\\0A\\09buffer_load_dwordx4 ") == n_m0


def test_aot_grid():
    from kernels.conv.direct_aot_jobs import (
        DIRECT_CAPABILITIES,
        _knob_grid,
        probe_problem,
    )
    from kernels.conv.direct_variants import make_direct_spec, validate_direct_spec

    direction, caps_list = DIRECT_CAPABILITIES[_VARIANT]
    assert direction == "fwd"
    # No knobs for non-gfx950
    for caps in caps_list:
        assert not list(_knob_grid(_VARIANT, "gfx942", "bf16", caps))
        assert not list(_knob_grid(_VARIANT, "gfx1250", "bf16", caps))

    # Every kept knob set the grid offers a cell is valid on its probe
    built = set()
    for caps in caps_list:
        for dtype in ("bf16", "fp16"):
            for knobs in _knob_grid(_VARIANT, "gfx950", dtype, caps):
                # as the sweep does: a knob (c_tail, cs 4, grp, ...) picks
                # the channel counts of its probe
                probe = probe_problem(caps, dtype, _VARIANT, knobs)
                spec = make_direct_spec(_VARIANT, probe, knobs)
                ok, why = validate_direct_spec(_VARIANT, spec, "gfx950")
                assert ok, (caps, knobs, why)
                built.add((knobs["bk"], knobs.get("split_c", 1)))

    # Every (bk, split_c) combination of FWD_FLEX_KEPT must appear
    kept = [_flex_knobs(k) for k in FWD_FLEX_KEPT]
    knob_pairs = {(k["bk"], k.get("split_c", 1)) for k in kept}
    assert built == knob_pairs, (built, knob_pairs)

    # Each split_c > 1 kernel brings its split-C fold job into the AOT cell.
    import json

    from kernels.conv.direct_aot_jobs import _caps_jobs
    from kernels.conv.direct_variants import DIRECT_SPLIT_REDUCE

    _, jobs = _caps_jobs("gfx950", 64, _VARIANT, "fwd", caps_list[0], "bf16")
    folds = {
        json.loads(job.identity.knobs)["split_c"]
        for _, job in jobs
        if job.identity.algorithm == DIRECT_SPLIT_REDUCE
    }
    degrees = {
        json.loads(job.identity.knobs).get("split_c", 1)
        for _, job in jobs
        if job.identity.algorithm == _VARIANT
    }
    assert folds == {sc for sc in degrees if sc > 1}


def test_variant_wiring():
    from kernels.conv.direct_variants import (
        DIRECT_FWD_FLEX_MFMA,
        direct_spec_for_problem,
        make_direct_spec,
    )

    p = _problem(H=32, W=48, C=256)
    spec = make_direct_spec(_VARIANT, p, {"bk": 256, "split_c": 1})
    assert spec.problem == p and spec.name == "rocke_fwd_flex_mfma"
    got, why = direct_spec_for_problem(_VARIANT, p, {"bk": 128, "split_c": 1}, "gfx950")
    assert got is not None, why
    # Groups != 1 is refused
    got, why = direct_spec_for_problem(
        _VARIANT, replace(p, groups=2), {"bk": 256, "split_c": 1}, "gfx950"
    )
    assert got is None and "groups" in why, why
    # zero channel count is refused, not divided by
    got, why = direct_spec_for_problem(
        _VARIANT, replace(p, kpg=0), {"bk": 256, "split_c": 1}, "gfx950"
    )
    assert got is None and why == "kpg must be >= 1 (got 0)"


def test_run_side_revalidation_refuses_split_c_too_large():
    """The run side rebuilds a spec on the real problem and runs the kernel's
    own validator, so a binary compiled for C=256 with split_c=4 (C/64=4,
    split_c=4 valid) is refused for C=128 (C/64=2, split_c=4 > 2)."""
    from kernels.conv.direct_variants import direct_spec_for_problem

    # Problem with C=256: split_c=4 is at the limit (C/64=4).
    p_ok = _problem(C=256)
    got, why = direct_spec_for_problem(
        _VARIANT, p_ok, {"bk": 256, "split_c": 4}, "gfx950"
    )
    assert got is not None, f"expected accepted: {why}"

    # Same knobs but C=128: C/64=2, split_c=4 > 2 -> refused.
    p_bad = _problem(C=128)
    got, why = direct_spec_for_problem(
        _VARIANT, p_bad, {"bk": 256, "split_c": 4}, "gfx950"
    )
    assert got is None, "expected refused for C=128 with split_c=4"
    assert "split_c" in why, f"unexpected refusal reason: {why!r}"


# A zf problem with exactly 2^26 dX pixels (N * H * W).
_ZF_EDGE = dict(N=1, H=8192, W=8192, cpg=128, kpg=128, KH=1, KW=1, PAD=0)


# A c_tail forward whose Ho * Wo is exactly 2^24 (inside the i32 byte limits).
_DIV_EDGE = dict(N=1, H=4096, W=4096, C=8, K=8, KH=1, KW=1, PAD=0, stride=1)
# the same, as DirectConvProblem fields
_DIV_EDGE_P = dict(N=1, H=4096, W=4096, cpg=8, kpg=8, KH=1, KW=1, PAD=0, stride=1)


def test_runtime_divisors_stay_below_2_24():
    """Ho * Wo and Wo are _Div divisors (an f32 reciprocal and the exponent of
    float(d - 1)): exact below 2^24 only, so the validator refuses 2^24."""
    edge = FwdFlexMfmaSpec(problem=_problem(**_DIV_EDGE), c_tail=True)
    assert fwd_flex_mfma_reason(edge) == (
        "Ho * Wo must be below 2^24 (a runtime divisor, see _Div)"
    )
    under = replace(edge, problem=replace(edge.problem, W=4095))
    assert fwd_flex_mfma_reason(under) is None


def test_zf_pixel_index_limit():
    """zf packs the dX pixel index into the low 26 bits of a word whose upper
    bits flag the tapless neighbours: 2^26 pixels are refused for zf itself,
    and one fewer passes that gate (the dX i32 buffer range refuses it next)."""
    zf = dict(ds=True, wt=True, zf=True, bk=128)
    edge = FwdFlexMfmaSpec(problem=replace(_problem(), **_ZF_EDGE), **zf)
    assert fwd_flex_mfma_reason(edge) == "zf: dX pixels exceed 2^26"
    under = replace(edge, problem=replace(edge.problem, W=8191))
    assert fwd_flex_mfma_reason(under).startswith("dX exceeds")


def test_engines_agree_on_specs():
    """The C++ engine's validator, kernel name, grid and workspace bytes match
    Python's over the AOT grid and a set of rejected specs."""
    eng = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    from kernels.conv.engine_bridge import conv_direct_fwd_flex_mfma_spec_to_dict

    specs = []
    for dtype in ("bf16", "fp16"):
        for kh, kw, pad, pw, st, dh, dw in FWD_FLEX_LAYERS[:4]:
            for bk, sc in ((256, 1), (256, 2), (128, 4)):
                p = _problem(
                    N=2,
                    H=29,
                    W=37,
                    C=192,
                    K=136,
                    KH=kh,
                    KW=kw,
                    PAD=pad,
                    pad_w=pw if pw != pad else -1,
                    stride=st,
                    dil_h=dh,
                    dil_w=dw,
                    dtype=dtype,
                )
                specs.append(FwdFlexMfmaSpec(problem=p, bk=bk, split_c=sc))
    base = _problem()
    for pkw, skw in (
        (dict(groups=2), {}),
        (dict(cpg=12), {}),
        (dict(kpg=10), {}),
        (dict(stride=0), {}),
        (dict(dil_h=0), {}),
        (dict(dtype="fp32"), {}),
        (dict(cpg=0), {}),
        (dict(kpg=0), {}),
        (dict(N=0), {}),
        (dict(H=1024, W=2048, cpg=768, kpg=768), {}),
        ({}, dict(bk=64)),
        ({}, dict(split_c=4)),  # C=192, C/64=3, split_c=4 > 3
        ({}, dict(wave_size=32)),
    ):
        specs.append(FwdFlexMfmaSpec(problem=replace(base, **pkw), **skw))
    # the WIP knobs, accepted and refused: every one the binding parses
    for pkw, skw in (
        ({}, dict(bk=64)),
        ({}, dict(bk=192)),
        ({}, dict(bk=192, bx=128)),
        ({}, dict(bx=128, bk=128)),
        ({}, dict(xcd=True, kmaj=True)),
        ({}, dict(kmaj=True)),
        (dict(cpg=200), dict(c_tail=True)),
        (dict(kpg=36), dict(k_tail=True)),
        (dict(cpg=48), dict(flat=True)),
        ({}, dict(xt8=True)),
        (dict(groups=2, cpg=64, kpg=72), dict(grp=True, bk=64)),
        (dict(groups=2, cpg=64, kpg=72), dict(grp=True, split_c=2)),
        ({}, dict(sw=True)),
        ({}, dict(wt=True)),
        ({}, dict(wt=True, bk=64)),
        ({}, dict(cs=4, bx=128, bk=128)),
        ({}, dict(cs=4, bx=128, bk=256)),
        ({}, dict(cs=2, bx=128)),
        (dict(KH=2, KW=2), dict(cs=2, bx=128)),
        (dict(cpg=128, kpg=128), dict(ds=True, wt=True, bk=128)),
        (
            dict(cpg=128, kpg=128, KH=1, KW=1, PAD=0),
            dict(ds=True, wt=True, zf=True, bk=128),
        ),
        (dict(cpg=128, kpg=128), dict(ds=True, wt=True, zf=True, bk=128)),
        (dict(cpg=128, kpg=128), dict(ds=True, wt=True, h1=True, bk=128)),
        ({}, dict(zf=True)),
        # zf at the 2^26 pixel-index boundary (see test_zf_pixel_index_limit)
        (_ZF_EDGE, dict(ds=True, wt=True, zf=True, bk=128)),
        (dict(_ZF_EDGE, W=8191), dict(ds=True, wt=True, zf=True, bk=128)),
        # Ho * Wo at the 2^24 _Div bound (see test_runtime_divisors_stay_below_2_24)
        (_DIV_EDGE_P, dict(c_tail=True)),
        (dict(_DIV_EDGE_P, W=4095), dict(c_tail=True)),
    ):
        specs.append(FwdFlexMfmaSpec(problem=replace(base, **pkw), **skw))

    for arch in ("gfx950", "gfx942", "gfx1250"):
        for spec in specs:
            ok, why_c, name, grid, ws = eng.conv_direct_fwd_flex_mfma_describe(
                conv_direct_fwd_flex_mfma_spec_to_dict(spec), arch
            )
            why = fwd_flex_mfma_reason(spec, arch)
            assert ok == (why is None), (arch, spec, why, why_c)
            if why is not None:
                assert why_c == why, (arch, spec, why, why_c)
            else:
                assert tuple(grid) == spec.grid(), (arch, spec)
                assert ws == spec.workspace_bytes, (arch, spec)
            assert name == spec.kernel_name()


def test_binding_rejects_bad_input():
    """A missing, mistyped or partial problem raises in the binding."""
    eng = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    from kernels.conv.engine_bridge import conv_direct_fwd_flex_mfma_spec_to_dict

    good = conv_direct_fwd_flex_mfma_spec_to_dict(FwdFlexMfmaSpec(problem=_problem()))
    partial = dict(good["problem"])
    del partial["kpg"]
    for problem in (None, "N2H13", partial):
        sd = dict(good)
        if problem is None:
            del sd["problem"]
        else:
            sd["problem"] = problem
        with pytest.raises(ValueError):
            eng.conv_direct_fwd_flex_mfma_describe(sd, "gfx950")
        with pytest.raises(ValueError):
            eng.conv_direct_fwd_flex_mfma_lower_llvm(sd, arch="gfx950")
    # An explicit dtype=None is refused
    sd = dict(good, problem=dict(good["problem"], dtype=None))
    for fn in (
        lambda: eng.conv_direct_fwd_flex_mfma_describe(sd, "gfx950"),
        lambda: eng.conv_direct_fwd_flex_mfma_lower_llvm(sd, arch="gfx950"),
    ):
        with pytest.raises(ValueError, match="dtype must be .* not None"):
            fn()
    spec = FwdFlexMfmaSpec(problem=replace(_problem(), dtype=None))
    assert fwd_flex_mfma_reason(spec) == "fp16/bf16 only"


@pytest.mark.parametrize(
    "pkw, skw",
    [
        ({}, dict(bk=128)),
        # the dgrad kernarg block and the ds / zf knobs through the binding
        (
            dict(cpg=128, kpg=128, KH=1, KW=1, PAD=0),
            dict(ds=True, wt=True, zf=True, bk=128),
        ),
    ],
    ids=["bk128", "ds_zf"],
)
def test_backend_lowers_through_both_engines(pkw, skw):
    """``lower_conv_direct_fwd_flex_mfma`` gives the same .ll on both backends."""
    import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    from kernels.conv.engine_bridge import lower_conv_direct_fwd_flex_mfma

    spec = FwdFlexMfmaSpec(problem=replace(_problem(), **pkw), **skw)
    py = lower_conv_direct_fwd_flex_mfma(spec, arch="gfx950", backend="python")
    cpp = lower_conv_direct_fwd_flex_mfma(spec, arch="gfx950", backend="cpp")
    assert py.backend == "python" and cpp.backend == "cpp"
    assert py.llvm_text == cpp.llvm_text


def test_python_backend_needs_no_engine(monkeypatch):
    """``backend="python"`` lowers without the rocke_library_engine extension."""
    import sys

    from kernels.conv.engine_bridge import lower_conv_direct_fwd_flex_mfma
    from rocke.core.backend import BackendError

    monkeypatch.setitem(sys.modules, "rocke_library_engine", None)
    spec = FwdFlexMfmaSpec(problem=_problem())
    got = lower_conv_direct_fwd_flex_mfma(spec, arch="gfx950", backend="python")
    assert got.backend == "python" and got.llvm_text
    with pytest.raises(BackendError, match="rocke_library_engine"):
        lower_conv_direct_fwd_flex_mfma(spec, arch="gfx950", backend="cpp")


# --------------------------------------------------------------------------- GPU


def _launch_flex(spec, x, w, y_or_ws):
    """Launch the flex kernel over device arrays.  For split_c == 1,
    ``y_or_ws`` is the final output (NHWK fp16/bf16); for split_c > 1 it must
    be an fp32 workspace of ``spec.workspace_bytes // 4`` elements, and the
    caller is responsible for running the split_reduce fold afterwards."""
    from rocke import compile_kernel

    art = compile_kernel(build_fwd_flex_mfma(spec, arch="gfx950"), arch="gfx950")
    grid, block = spec.launch_geometry()
    launch_direct_kernel(art, spec.problem, (x, w, y_or_ws), grid=grid, block=block)


def _launch_split_reduce(split_c, dtype, p, ws, y):
    """Run the direct_split_reduce fold kernel over the fp32 workspace ``ws``
    and write the folded output into ``y`` (NHWK fp16/bf16)."""
    from rocke import compile_kernel

    from kernels.common.conv_direct_nongrouped import (
        DirectSplitReduceSpec,
        build_direct_conv_split_reduce,
    )

    rspec = DirectSplitReduceSpec(dtype=dtype, split_c=split_c)
    art = compile_kernel(
        build_direct_conv_split_reduce(rspec, arch="gfx950"), arch="gfx950"
    )
    # The split_reduce kernel takes the same direct-conv kernarg block: A is
    # the workspace (the split slabs, fp32) and D is the final output.  B is
    # unused; pass the workspace for it too so the byte check is happy.
    launch_direct_kernel(
        art, p, (ws, ws, y), grid=rspec.grid(p), block=(rspec.threads, 1, 1)
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize(
    "kh,kw,pad,pad_w,stride,dil_h,dil_w,bk,split_c,N,H,W,C,K",
    [
        # 3x3 s2 at both bk, K ending inside a bk block (K % bk != 0)
        (3, 3, 1, 1, 2, 1, 1, 256, 1, 2, 19, 21, 192, 136),
        (3, 3, 1, 1, 2, 1, 1, 128, 1, 2, 19, 21, 192, 136),
        (3, 3, 1, 1, 2, 1, 1, 256, 1, 2, 19, 21, 192, 264),
        (1, 1, 0, 0, 2, 1, 1, 256, 1, 2, 19, 21, 192, 136),
        (2, 2, 0, 0, 2, 1, 1, 128, 1, 2, 19, 21, 192, 136),
        # dilated 3x3, "same" padding
        (3, 3, 2, 2, 1, 2, 2, 256, 1, 2, 19, 21, 128, 128),
        (3, 3, 12, 12, 1, 12, 12, 128, 1, 1, 30, 31, 64, 72),
        # 1xS with column padding / column dilation, 7x1
        (1, 7, 0, 3, 1, 1, 1, 128, 1, 2, 19, 21, 128, 136),
        (1, 3, 0, 3, 1, 1, 3, 256, 1, 2, 19, 21, 64, 64),
        (7, 1, 3, 0, 1, 1, 1, 128, 1, 2, 19, 21, 128, 128),
        # split_c with the fold; C = 64 * split_c exactly
        (3, 3, 1, 1, 2, 1, 1, 256, 2, 2, 19, 21, 128, 128),
        (3, 3, 1, 1, 2, 1, 1, 128, 4, 2, 19, 21, 256, 136),
        (3, 3, 1, 1, 2, 1, 1, 256, 2, 2, 19, 21, 320, 128),
        # pixel tail: N * Ho * Wo = 9, far below one 256-pixel tile
        (3, 3, 1, 1, 2, 1, 1, 256, 1, 1, 5, 5, 192, 128),
        # More items than the persistent grid, with a partial last round:
        # 259 dilated pixel tiles (tap ranges change between tiles), and
        # 65 pixel tiles x 4 K tiles = 260 items.
        (3, 3, 2, 2, 1, 2, 2, 128, 1, 1, 257, 257, 64, 64),
        (3, 3, 1, 1, 1, 1, 1, 128, 1, 2, 91, 91, 128, 512),
    ],
)
def test_forward_matches_the_reference(
    dtype, kh, kw, pad, pad_w, stride, dil_h, dil_w, bk, split_c, N, H, W, C, K
):
    from rocke.runtime.device_array import DeviceArray

    current_device_arch_in(("gfx950",), subject="the flex MFMA forward")
    p = _problem(
        N=N,
        H=H,
        W=W,
        C=C,
        K=K,
        KH=kh,
        KW=kw,
        PAD=pad,
        pad_w=pad_w if pad_w != pad else -1,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
        dtype=dtype,
    )
    spec = FwdFlexMfmaSpec(problem=p, bk=bk, split_c=split_c)
    assert fwd_flex_mfma_reason(spec) is None
    rng = np.random.default_rng(0)
    x = storage.encode(rng.uniform(-1, 1, (p.N, p.H, p.W, p.cpg)), dtype)
    w = storage.encode(rng.uniform(-1, 1, (p.kpg, kh, kw, p.cpg)), dtype)
    # NaN-filled output (and workspace): an element no kernel writes fails.
    y = DeviceArray(poisoned((p.N, p.Ho, p.Wo, p.kpg), dtype, 0xFF), dtype)
    x_dev, w_dev = DeviceArray(x, dtype), DeviceArray(w, dtype)
    if split_c == 1:
        _launch_flex(spec, x_dev, w_dev, y)
    else:
        ws = DeviceArray(poisoned((spec.workspace_bytes // 4,), "fp32", 0xFF))
        _launch_flex(spec, x_dev, w_dev, ws)
        _launch_split_reduce(split_c, dtype, p, ws, y)
    out = storage.decode(y.read(), dtype)
    ref = direct_fwd_reference(p, storage.decode(x, dtype), storage.decode(w, dtype))
    assert not np.isnan(out).any()
    tol = 2e-2 if dtype == "bf16" else 5e-3
    rel = peak_relative_error(out, ref, floor=1.0)
    assert rel < tol, rel


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_grouped_forward_matches_the_reference(dtype):
    """grp with kpg % bk != 0: every group's K tail is computed (the grid of
    the ungrouped item count misses the last group's tail tile)."""
    from rocke.runtime.device_array import DeviceArray

    current_device_arch_in(("gfx950",), subject="the flex MFMA forward")
    p = _grouped_problem(dtype)
    spec = FwdFlexMfmaSpec(problem=p, bk=64, grp=True)
    assert fwd_flex_mfma_reason(spec) is None
    rng = np.random.default_rng(0)
    x = storage.encode(rng.uniform(-1, 1, (p.N, p.H, p.W, p.total_c)), dtype)
    w = storage.encode(rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)), dtype)
    y = DeviceArray(poisoned((p.N, p.Ho, p.Wo, p.total_k), dtype, 0xFF), dtype)
    _launch_flex(spec, DeviceArray(x, dtype), DeviceArray(w, dtype), y)
    out = storage.decode(y.read(), dtype)
    ref = direct_fwd_reference(p, storage.decode(x, dtype), storage.decode(w, dtype))
    assert not np.isnan(out).any()
    tol = 2e-2 if dtype == "bf16" else 5e-3
    rel = peak_relative_error(out, ref, floor=1.0)
    assert rel < tol, rel


def _grp_knobs(bk, bx, c_tail, wt):
    kn = dict(bk=bk, split_c=1, grp=True)
    if bx != 256:
        kn["bx"] = bx
    if c_tail:
        kn["c_tail"] = True
    if wt:
        kn["wt"] = True
    return kn


#: (groups, cpg, kpg) of the grouped GPU test: kpg % bk != 0 at every bk, so
#: each group's last K tile is partial; c_tail knob sets take the C % 64 != 0
#: shape, the rest the C % 64 == 0 ones.
_GRP_SHAPES = ((2, 64, 72), (3, 128, 200), (2, 96, 72))
_GRP_CASES = [
    (knobs, shape)
    for knobs in FWD_FLEX_GRP_KNOBS
    for shape in _GRP_SHAPES
    if knobs[2] == (shape[1] % 64 != 0)
]


def _wt_layout(w, groups: int, cpg: int, kpg: int):
    """A grouped forward filter ``w`` [groups kpg][R][S][cpg] in the layout a
    ``wt`` spec reads: the dgrad's own KRSC filter [groups cpg][R][S][kpg],
    taps flipped."""
    R, S = w.shape[1], w.shape[2]
    g = w.reshape(groups, kpg, R, S, cpg)[:, :, ::-1, ::-1, :]
    return np.ascontiguousarray(
        g.transpose(0, 4, 2, 3, 1).reshape(groups * cpg, R, S, kpg)
    )


@pytest.mark.gpu
@pytest.mark.parametrize("knobs,shape", _GRP_CASES, ids=str)
def test_grouped_knob_sets_match_the_reference(knobs, shape):
    """The grouped WIP (each shipped grp knob set) against the float64 grouped
    reference with kpg % bk != 0: a group's K tile past kpg must neither
    store into the next group's channels nor leave its own unwritten."""
    from rocke.runtime.device_array import DeviceArray

    current_device_arch_in(("gfx950",), subject="the flex MFMA forward")
    groups, cpg, kpg = shape
    p = replace(
        _problem(stride=1, H=19, W=21, dtype="fp16"), groups=groups, cpg=cpg, kpg=kpg
    )
    spec = FwdFlexMfmaSpec(problem=p, **_grp_knobs(*knobs))
    assert fwd_flex_mfma_reason(spec) is None
    rng = np.random.default_rng(0)
    x = storage.encode(rng.uniform(-1, 1, (p.N, p.H, p.W, p.total_c)), "fp16")
    w = storage.encode(rng.uniform(-1, 1, (p.total_k, p.KH, p.KW, p.cpg)), "fp16")
    # wt reads B as a dgrad's own KRSC filter: W[total_c][R][S][kpg] whose taps
    # this pass reads flipped, i.e. Wt[g cpg + c][r][s][k] = w[g kpg + k][R-1-r][S-1-s][c]
    b_in = _wt_layout(w, groups, cpg, kpg) if spec.wt else w
    y = DeviceArray(poisoned((p.N, p.Ho, p.Wo, p.total_k), "fp16", 0xFF), "fp16")
    _launch_flex(spec, DeviceArray(x, "fp16"), DeviceArray(b_in, "fp16"), y)
    out = storage.decode(y.read(), "fp16")
    ref = direct_fwd_reference(p, storage.decode(x, "fp16"), storage.decode(w, "fp16"))
    assert not np.isnan(out).any()
    rel = peak_relative_error(out, ref, floor=1.0)
    assert rel < 5e-3, rel
