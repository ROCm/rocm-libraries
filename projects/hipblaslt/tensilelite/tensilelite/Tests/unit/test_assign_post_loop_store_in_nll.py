# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The PostLoopStoreInNll eligibility gate.

``assignPostLoopStoreInNll`` decides, for every solution in the library, whether
the fused post-loop store is built. It runs unconditionally -- including for
solutions loaded from pre-tuned logic files, which predate the parameter and do
not carry it -- so a solution that is ineligible in any one respect has to be
turned back off by exactly one of its arms.

The arms are what these tests are for. Driving the gate with eligible configs
exercises every arm in its passing state and proves nothing about the
auto-disable, which is the gate's whole purpose: an arm that stopped firing
would let the store be built for a config it was never measured on, and the
only visible symptom is an SGPR renumbering in the generated kernel.

So each case below starts from one eligible baseline and changes one thing. The
baseline is asserted eligible first, which is what makes a ``False`` result
attributable to the arm under test rather than to a stale baseline.

Pure dict in, bool out: no emit, no GPU, no toolchain.
"""

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


def state(**overrides):
    """An eligible MXF4 subtile solution, with ``overrides`` applied.

    ``ProblemType`` merges rather than replaces, so a case can change one field
    of it without restating the rest.
    """
    s = {
        "ISA": (9, 5, 0),
        "UseSubtileImpl": True,
        "EnableMatrixInstruction": True,
        "PrefetchGlobalRead": 1,
        "BufferStore": True,
        "WavefrontSize": 64,
        "_GlobalAccumulation": None,
        "StoreRemapVectorWidth": 0,
        "StreamK": 0,
        "StreamKAtomic": 0,
        "MIWaveTile": [8, 8],
        "MacroTile0": 256,
        "MacroTile1": 256,
        "ProblemType": {
            "DataTypeA": DataType("float4"),
            "DataTypeB": DataType("float4"),
            "DestDataType": DataType("bfloat16"),
            "HighPrecisionAccumulate": True,
            "MXBlockA": 32,
            "MXBlockB": 32,
        },
    }
    problemType = overrides.pop("ProblemType", {})
    s.update(overrides)
    s["ProblemType"].update(problemType)
    return s


def fp8(**overrides):
    """``overrides`` for an eligible MXFP8 solution rather than an MXF4 one.

    PGR2 is part of the baseline and not incidental: at PGR1 the fp8 PGR hold
    disables on its own, so a case meant to reach some other arm would pass for
    the wrong reason. It is also the only PGR the shipped MXFP8 logic uses at
    DepthU 128, which cannot be PGR1 at all.
    """
    problemType = {"DataTypeA": DataType("float8"), "DataTypeB": DataType("float8")}
    problemType.update(overrides.pop("ProblemType", {}))
    case = {"ProblemType": problemType, "PrefetchGlobalRead": 2}
    case.update(overrides)
    return case


def resolve(**overrides):
    s = state(**overrides)
    Solution.assignPostLoopStoreInNll(s)
    return s["PostLoopStoreInNll"]


def test_baseline_is_eligible():
    """Every disable case below is a one-field change from this.

    If this stops holding, those cases pass for the wrong reason.
    """
    assert resolve() is True


# (id, overrides, the arm each one is meant to reach)
#
# Two arms have no case of their own because nothing can reach them alone.
# ``isFloat4`` asks for fp4 on A *or* B, while ``pairedStoreAvailable`` goes
# through ``plsinDataTypes``, which asks for A *and* B -- so any input that
# fails ``isFloat4`` has already failed the paired-store arm. And the
# ``PrefetchGlobalRead < 1`` term is repeated by the defensive re-check after
# the gate, so removing either one still disables. Both are covered here only
# in the sense that the config is disabled; see test_subsumed_arms.
_DISABLE_CASES = [
    # structuralFail: the fused store cannot be emitted at all.
    ("bf16 in",               dict(ProblemType={"DataTypeA": DataType("bfloat16"),
                                                "DataTypeB": DataType("bfloat16")})),
    ("only A is fp4",         dict(ProblemType={"DataTypeB": DataType("bfloat16")})),
    ("UseSubtileImpl off",    dict(UseSubtileImpl=False)),
    ("not gfx950",            dict(ISA=(9, 4, 2))),
    ("no matrix instruction", dict(EnableMatrixInstruction=False)),
    ("PrefetchGlobalRead 0",  dict(PrefetchGlobalRead=0)),
    ("BufferStore off",       dict(BufferStore=False)),
    # pairedStoreAvailable, which is four conditions in one arm.
    ("dest is not bf16",      dict(ProblemType={"DestDataType": DataType("float")})),
    ("no HPA",                dict(ProblemType={"HighPrecisionAccumulate": False})),
    ("wave32",                dict(WavefrontSize=32)),
    ("MultipleBuffer",        dict(_GlobalAccumulation="MultipleBuffer")),
    ("MultipleBufferSingleKernel",
                              dict(_GlobalAccumulation="MultipleBufferSingleKernel")),
    # The store mechanism itself.
    ("StoreRemapVectorWidth", dict(StoreRemapVectorWidth=1)),
    ("StreamK with atomics",  dict(StreamK=3, StreamKAtomic=1)),
    # registerFail: it would be emitted, but would not fit.
    ("spills, no large tile", dict(MIWaveTile=[10, 8])),
    ("store overflows VGPR",  dict(MIWaveTile=[4, 16])),
    ("MX skew overflows SGPR", dict(MIWaveTile=[2, 16])),
    # PGR1 is where the multi-DU unroll lives (multi-DU is rejected outright at
    # PGR2), and the fused store returns wrong results there: 16 of the 91
    # fused DepthU-256 solutions offered for an MXFP8 problem failed
    # verification with this hold removed. The hold is on PGR, so neither the
    # depth nor the geometry matters to it.
    ("fp8 at PGR1",           fp8(PrefetchGlobalRead=1)),
    ("fp8 at PGR1, DepthU 256", fp8(PrefetchGlobalRead=1, DepthU=256)),
    ("fp8 at PGR1, a geometry that fits",
                              fp8(PrefetchGlobalRead=1, DepthU=256,
                                  MIWaveTile=[6, 10],
                                  MacroTile0=192, MacroTile1=320)),
    # Plain fp8 is a shipped type and takes a different register peak than the
    # scaled one: MT128x384 reaches 276 VGPRs, which judgeRegisterBudget
    # refuses outright. Scales on one side only is equally unmeasured.
    ("fp8 without block scales",
                              fp8(ProblemType={"MXBlockA": 0, "MXBlockB": 0},
                                  MIWaveTile=[4, 12])),
    ("fp8 scaled on A only",  fp8(ProblemType={"MXBlockB": 0})),
    # Eight waves halve the per-thread unified VGPR budget to exactly the 256
    # arch cap, and MIWaveTile [8,4] spends 128 of it on accumulators, so the
    # fused store's arch registers put the kernel over the occupancy limit.
    ("fp8 at eight waves",    fp8(MIWaveTile=[8, 4], NumThreads=512)),
    # Every MX-scaled fp8 solution in the shipped logic is TN, so these three
    # layouts describe no library kernel and have run the fused store nowhere.
    ("fp8 NN",                fp8(ProblemType={"TransposeA": False,
                                               "TransposeB": False})),
    ("fp8 NT",                fp8(ProblemType={"TransposeA": False,
                                               "TransposeB": True})),
    ("fp8 TT",                fp8(ProblemType={"TransposeA": True,
                                               "TransposeB": True})),
]


@pytest.mark.parametrize(
    "overrides",
    [pytest.param(o, id=d) for d, o in _DISABLE_CASES],
)
def test_arm_disables(overrides):
    assert resolve(**overrides) is False


# Cases that look like the disable cases above but must stay eligible. Without
# these, an arm that disabled everything it touched would pass the table above.
_STILL_ELIGIBLE_CASES = [
    # largeTileLend is the reason spillFree tolerates a >64 tile product: the
    # large-MT path lends K=0 A/B registers instead of holding them live.
    ("MT320x256 lends past the spill limit", dict(MIWaveTile=[10, 8], MacroTile0=320)),
    ("MT256x320 lends past the spill limit", dict(MIWaveTile=[8, 10], MacroTile1=320)),
    # The SGPR ceiling this arm protects is only reached when scales are read,
    # so the same skew without MX block scaling is fine. This is what separates
    # mxBlockScaleSgprFits from storeFitsVgpr, which [2,16] does not trip.
    ("MX skew without block scaling", dict(MIWaveTile=[2, 16],
                                           ProblemType={"MXBlockA": 0, "MXBlockB": 0})),
    # Only the atomic StreamK reduction is excluded.
    ("StreamK without atomics", dict(StreamK=3, StreamKAtomic=0)),
    # The PGR hold is fp8-only and one-sided: it must not reach fp4, whose
    # shipped scope is mostly PGR1, and it must not hold fp8 at PGR2 -- at any
    # depth, since depth is not what breaks. A DepthU-256 fp8 kernel at PGR2 is
    # single-DU, and 16 such kernels verify clean on four MXFP8 shapes.
    ("fp4 at PGR1",           dict(PrefetchGlobalRead=1)),
    ("fp4 at PGR1, DepthU 256", dict(PrefetchGlobalRead=1, DepthU=256)),
    ("fp8 at PGR2",           fp8()),
    ("fp8 at PGR2, DepthU 256", fp8(DepthU=256)),
    # Both other fp8 holds are one-sided in the same way: the wave budget binds
    # at eight waves and not at four, and neither reaches fp4, whose shipped
    # scope includes tiles this would otherwise withdraw.
    ("fp8 at four waves",     fp8(MIWaveTile=[8, 4], NumThreads=256)),
    ("fp4 at eight waves",    dict(MIWaveTile=[8, 4], NumThreads=512)),
    # The scale requirement is fp8's alone. fp4 reaches the subtile path
    # block-scaled, so asking it of fp4 would be free -- and wrong: the one
    # unscaled-fp4 case the gate already relies on is MX skew above.
    ("fp4 without block scales",
                              dict(ProblemType={"MXBlockA": 0, "MXBlockB": 0})),
    # The layout hold is fp8-only and one-sided in the same way. fp4 ships at
    # all four layouts and 534 of its non-TN solutions fuse today, so holding
    # any of them would withdraw the store from the shipped library.
    ("fp4 NN",                dict(ProblemType={"TransposeA": False,
                                                "TransposeB": False})),
    ("fp4 NT",                dict(ProblemType={"TransposeA": False,
                                                "TransposeB": True})),
    ("fp4 TT",                dict(ProblemType={"TransposeA": True,
                                                "TransposeB": True})),
    ("fp8 TN",                fp8(ProblemType={"TransposeA": True,
                                               "TransposeB": False})),
]


@pytest.mark.parametrize(
    "overrides",
    [pytest.param(o, id=d) for d, o in _STILL_ELIGIBLE_CASES],
)
def test_near_miss_stays_eligible(overrides):
    assert resolve(**overrides) is True


def test_subsumed_arms():
    """Pin the two arms that cannot fire on their own.

    Neither can be reached by any input, so neither is load-bearing today. They
    are asserted rather than removed because the subsumption is a property of
    their neighbours: if ``plsinStoreDataTypes`` ever stopped requiring an MX
    type on both operands, or the re-check after the gate were dropped, these would
    become the only thing disabling a config -- and that should be a decision,
    not a surprise.
    """
    # isFloat4 is "A or B", the paired-store arm is "A and B" -- so a kernel
    # failing the first has always failed the second too.
    assert resolve(ProblemType={"DataTypeB": DataType("bfloat16")}) is False
    assert resolve(ProblemType={"DestDataType": DataType("float")}) is False

    # PGR is tested inside the gate and again straight after it, so a config
    # with no NLL is disabled whichever one runs.
    assert resolve(PrefetchGlobalRead=0) is False
    assert resolve(PostLoopStoreInNll=True, PrefetchGlobalRead=0) is False


def test_fp8_holds_tolerate_a_state_missing_the_key_they_read():
    """The gate is driven with states that do not carry every key.

    Every arm but these reads only keys the baseline provides, which is why the
    fp8 holds are the ones able to raise rather than answer. One did: reading
    ``state["DepthU"]`` threw ``KeyError`` for any config whose operand types
    had already failed, because that is exactly when the short-circuit in front
    of it stops shielding the read. The same applies to the PGR and layout
    holds, whose keys are present on every real solution but not on a partial
    state.

    A key the state does not carry is not a reason to hold, so these stay
    eligible. PGR has no case here because the defensive re-check after the
    gate reads it unguarded, so the key is required by the gate as a whole
    rather than by this hold; the hold still reads it with a default, for the
    same reason its neighbours do.
    """
    assert resolve() is True
    noDepth = state(**fp8())
    assert "DepthU" not in noDepth
    Solution.assignPostLoopStoreInNll(noDepth)
    assert noDepth["PostLoopStoreInNll"] is True

    halfStatedLayout = state(**fp8(ProblemType={"TransposeB": False}))
    Solution.assignPostLoopStoreInNll(halfStatedLayout)
    assert halfStatedLayout["PostLoopStoreInNll"] is True


def test_gate_answers_on_a_raw_valued_problem_type():
    """A ``ProblemType`` holding raw values must not take the gate down.

    Both datatype predicates treat a state they cannot classify as out of scope
    rather than raising, because the gate is asked about solutions at every
    stage of being built. The fp8 holds have to follow that convention: reading
    the operand types directly would raise ``AttributeError`` here, from an arm
    whose neighbours all answer.
    """
    s = state()
    s["ProblemType"] = {"DataTypeA": 8, "DataTypeB": 8, "DestDataType": 9,
                        "HighPrecisionAccumulate": True,
                        "MXBlockA": 32, "MXBlockB": 32}
    Solution.assignPostLoopStoreInNll(s)
    assert s["PostLoopStoreInNll"] is False


def test_absent_key_is_defaulted_then_gated():
    """Pre-PLSIN solutions carry no key at all.

    The gate defaults it so the arms have something to evaluate, which is only
    safe because they can then turn it back off -- so check both halves.
    """
    eligible = state()
    assert "PostLoopStoreInNll" not in eligible
    Solution.assignPostLoopStoreInNll(eligible)
    assert eligible["PostLoopStoreInNll"] is True

    ineligible = state(ISA=(9, 4, 2))
    assert "PostLoopStoreInNll" not in ineligible
    Solution.assignPostLoopStoreInNll(ineligible)
    assert ineligible["PostLoopStoreInNll"] is False


@pytest.mark.parametrize(
    "overrides",
    [pytest.param(o, id=d) for d, o in [("eligible", {})] + _DISABLE_CASES],
)
def test_never_enables(overrides):
    """An explicit False is a decision taken elsewhere, and the gate only ever
    auto-disables. It must not promote one back to True -- not even for a
    config that would otherwise qualify."""
    assert resolve(PostLoopStoreInNll=False, **overrides) is False


@pytest.mark.parametrize(
    "overrides",
    [pytest.param(o, id=d) for d, o in [("eligible", {})] + _DISABLE_CASES],
)
def test_idempotent(overrides):
    """The gate runs from two call sites and may run twice on one solution."""
    s = state(**overrides)
    Solution.assignPostLoopStoreInNll(s)
    once = s["PostLoopStoreInNll"]
    Solution.assignPostLoopStoreInNll(s)
    assert s["PostLoopStoreInNll"] is once
