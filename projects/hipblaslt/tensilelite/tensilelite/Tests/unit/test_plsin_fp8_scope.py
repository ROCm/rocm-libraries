# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The scope gates that carry the PLSIN fused store to MXFP8.

``isMxf4SubtilePath`` stays fp4-only on purpose: it carries the whole MXF4
subtile bundle -- swizzled global read, deferred LRA, StreamK, the staged store
and the block schedule -- across some thirty call sites, and widening it to
reach fp8 would move all of them at once. The fused store travels on its own
gates instead, so what these tests pin down is mostly a containment: fp8 gets
PLSIN and nothing else, and no fp8 kernel that did not ask for the fused store
changes shape.

These are pure-predicate tests: no emit, no GPU, no toolchain.
"""

import itertools

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Common.Utilities import (
    isMxf4SubtilePath,
    isPlsinSubtilePath,
    plsinBlockSchedTile,
    plsinDataTypes,
    fusedStoreCachelineAlignEnabled,
    mxfp8Gfx950SubtileStore,
    plsinFp8Operand,
    plsinStoreDataTypes,
    plsinStoreScope,
    storeCachelineAlignEnabled,
)

pytestmark = pytest.mark.unit

FP4 = "float4"
FP8 = "float8"
FP8N = "float8_fnuz"
BF16 = "bfloat16"
FP32 = "float"
FP16 = "half"


def kern(dtA=FP8, dtB=FP8, dtD=BF16, subtile=True, mt0=256, mt1=256, plsin=True,
         transA=True, transB=False, mxA=32, mxB=32):
    return {
        "UseSubtileImpl": subtile,
        "MacroTile0": mt0,
        "MacroTile1": mt1,
        "PostLoopStoreInNll": plsin,
        "ProblemType": {
            "DataTypeA": DataType(dtA),
            "DataTypeB": DataType(dtB),
            "DestDataType": DataType(dtD),
            "TransposeA": transA,
            "TransposeB": transB,
            "MXBlockA": mxA,
            "MXBlockB": mxB,
        },
    }


# (description, kernel, store types in scope?)
_TYPE_CASES = [
    ("fp8 in, bf16 out", kern(), True),
    ("fp4 in, bf16 out", kern(dtA=FP4, dtB=FP4), True),
    ("fp4 A, fp8 B", kern(dtA=FP4, dtB=FP8), True),
    ("fp8 A, fp4 B", kern(dtA=FP8, dtB=FP4), True),
    ("bf16 in", kern(dtA=BF16, dtB=BF16), False),
    ("only A is fp8", kern(dtB=BF16), False),
    ("only B is fp8", kern(dtA=BF16), False),
    ("fp32 out", kern(dtD=FP32), False),
    ("fp16 out", kern(dtD=FP16), False),
    ("fp8 in, fp8 out", kern(dtD=FP8), False),
    # The scale requirement rides on the fp8 operand, not on the store: plain
    # fp8 is a shipped type that fp4 has no equivalent of, and it is not what
    # the store was measured on.
    ("unscaled fp8", kern(mxA=0, mxB=0), False),
    ("fp8 scaled on A only", kern(mxB=0), False),
    ("fp8 scaled on B only", kern(mxA=0), False),
    ("unscaled mixed fp4/fp8", kern(dtA=FP4, dtB=FP8, mxA=0, mxB=0), False),
    ("unscaled fp4", kern(dtA=FP4, dtB=FP4, mxA=0, mxB=0), True),
]


@pytest.mark.parametrize(
    "kernel,expected",
    [pytest.param(k, e, id=d) for d, k, e in _TYPE_CASES],
)
def test_store_data_types(kernel, expected):
    assert plsinStoreDataTypes(kernel) is expected


def test_store_types_are_plsin_types_widened_by_exactly_fp8():
    """The one claim the widening rests on, stated as a containment.

    ``plsinStoreDataTypes`` exists to be ``plsinDataTypes`` plus fp8 operands,
    nothing else. Were it to drift wider -- picking up an output type, say --
    the fused store would start being built for kernels whose register budget
    was never measured, and the gates below would carry it there silently.
    """
    for dtA, dtB, dtD in itertools.product(
            (FP4, FP8, BF16), (FP4, FP8, BF16), (BF16, FP32, FP16)):
        kernel = kern(dtA=dtA, dtB=dtB, dtD=dtD)
        widened = plsinStoreDataTypes(kernel)
        if plsinDataTypes(kernel):
            assert widened, f"narrowed against plsinDataTypes: {dtA} {dtB} {dtD}"
        elif widened:
            assert FP8 in (dtA, dtB), \
                f"widened by something other than fp8: {dtA} {dtB} {dtD}"


def test_fp8_operand_is_a_positive_test_rather_than_the_fp4_predicate_inverted():
    """What the gate's two fp8-only holds read.

    They have to key on fp8 being present rather than on fp4 being absent. Read
    as ``not plsinDataTypes``, a hold would answer "fp8" for a bf16 kernel, and
    widening ``plsinDataTypes`` -- which also carries ``isMxf4SubtilePath`` --
    would delete both holds as a side effect. So assert the exact membership,
    including where the two predicates would disagree.
    """
    for dtA, dtB in itertools.product((FP4, FP8, BF16), repeat=2):
        kernel = kern(dtA=dtA, dtB=dtB)
        assert plsinFp8Operand(kernel) is (FP8 in (dtA, dtB)), \
            f"not read off the operands: {dtA} {dtB}"

    # Where the inversion would be wrong: neither type is fp4, and none is fp8.
    assert plsinDataTypes(kern(dtA=BF16, dtB=BF16)) is False
    assert plsinFp8Operand(kern(dtA=BF16, dtB=BF16)) is False

    # Scales are not its business -- the type predicate decides that.
    assert plsinFp8Operand(kern(mxA=0, mxB=0)) is True


def test_fp8_operand_answers_on_partially_built_state():
    """Same tolerance as its neighbours, for the same reason.

    The gate asks it while deriving a solution, so it has to answer on a state
    whose ``ProblemType`` is missing, empty, or still holding raw values rather
    than raise from inside an arm whose neighbours all answer.
    """
    assert plsinFp8Operand({}) is False
    assert plsinFp8Operand({"ProblemType": {}}) is False
    assert plsinFp8Operand({"ProblemType": {"DataTypeA": 8, "DataTypeB": 8}}) is False


def test_fnuz_fp8_is_out_of_scope():
    """Only the OCP fp8 encoding is in scope, which is the gfx950 one.

    ``isFloat8`` is False for fnuz, so the gate excludes it without a test of
    its own. That is the intended answer rather than an oversight: the MX scale
    path these kernels take is defined on the OCP encoding, and nothing fnuz
    was built or measured. Pinned here because the exclusion is implicit, and a
    future ``isFloat8`` that folded the two encodings together would open the
    gate to fnuz with no other test noticing.
    """
    assert plsinStoreDataTypes(kern(dtA=FP8N, dtB=FP8N)) is False


@pytest.mark.parametrize(
    "kernel,expected",
    [pytest.param(k, e, id=d) for d, k, e in _TYPE_CASES],
)
def test_path_gate_follows_the_types_when_subtile_and_tn(kernel, expected):
    assert isPlsinSubtilePath(kernel) is expected


def test_path_gate_requires_use_subtile_impl():
    assert isPlsinSubtilePath(kern(subtile=False)) is False


@pytest.mark.parametrize("transA,transB,expected", [
    (True, False, True),    # TN, the layout permlane16 was measured on
    (False, False, False),  # NN
    (False, True, False),   # NT
    (True, True, False),    # TT
])
def test_path_gate_is_restricted_to_tn(transA, transB, expected):
    """This is not where non-TN fp4 loses the fused store, and fp8 loses it earlier.

    What this gate scopes, through ``plsinStoreScope``, is only the permlane16
    paired store and its two helpers. Non-TN fp4 keeps develop's ds_bpermute
    path for those and still takes the fused store itself, which is built from
    ``PostLoopStoreInNll`` and carries no transpose term for fp4.
    ``isMxf4SubtilePath`` scopes fp4's permlane16 the same way, and non-TN
    permlane16 has been measured on neither type.

    fp8 never reaches this gate off TN: ``assignPostLoopStoreInNll`` holds
    non-TN fp8 off the fused store altogether, because every MX-scaled fp8
    solution in the shipped logic is TN. See
    ``test_assign_post_loop_store_in_nll``.
    """
    assert isPlsinSubtilePath(kern(transA=transA, transB=transB)) is expected


def test_path_gate_does_not_read_post_loop_store_in_nll():
    """It is asked during derivation, before that key is resolved.

    ``Naming`` uses it to decide whether ``PostLoopStoreInNll`` belongs in the
    kernel name at all, so a gate that read the key would be circular.
    """
    assert isPlsinSubtilePath(kern(plsin=False)) is True
    withoutKey = kern()
    del withoutKey["PostLoopStoreInNll"]
    assert isPlsinSubtilePath(withoutKey) is True


def test_fp8_never_enters_the_mxf4_path():
    """The containment the split exists to preserve.

    Every one of the MXF4 bundle's call sites keys on ``isMxf4SubtilePath``. If
    fp8 answered True there it would acquire the swizzled global read, the
    deferred LRA and the StreamK paths along with the fused store, none of
    which it was built for.
    """
    for dtA, dtB in ((FP8, FP8), (FP4, FP8), (FP8, FP4)):
        assert isMxf4SubtilePath(kern(dtA=dtA, dtB=dtB)) is False


@pytest.mark.parametrize("mt0,mt1", [(256, 256), (128, 128)])
def test_block_scheduling_stays_fp4_only(mt0, mt1):
    """Load-bearing, and the reason the gates are split rather than widened.

    The block-scheduled tail does not model dual-period scale reuse. An MXFP8
    MT256x256 DepthU-128 kernel fails to schedule with it on: a scale global
    read at n+2 finds no local read to collide with, because the scale is
    loaded once per two unroll iterations rather than every one.

    ``plsinBlockSchedTile`` is built on ``isMxf4SubtilePath``, so it answers
    False for fp8 without a type test of its own -- which is exactly the
    property that would be lost if the fp4 gate were widened instead.
    """
    assert plsinBlockSchedTile(kern(mt0=mt0, mt1=mt1)) is False
    assert plsinBlockSchedTile(kern(dtA=FP4, dtB=FP4, mt0=mt0, mt1=mt1)) \
        is (mt0 == 256 and mt1 == 256)


class TestStoreScope:
    """Where the store emitters may act. Deliberately asymmetric in the types.

    The emitters are shared with the plain subtile store, so the two inputs
    cannot be scoped the same way.
    """

    def test_mxf4_scope_is_unconditional(self):
        """Not one fp4 kernel changes shape, PLSIN on or off.

        fp4 has always taken these emitters through the plain subtile store.
        """
        assert plsinStoreScope(kern(dtA=FP4, dtB=FP4, plsin=True)) is True
        assert plsinStoreScope(kern(dtA=FP4, dtB=FP4, plsin=False)) is True

    def test_fp8_joins_only_where_plsin_is_built(self):
        """A non-PLSIN fp8 kernel keeps develop's store path untouched.

        Scoping on the type alone would move every 16-bit subtile store that
        happens to be fp8 and never asked for a fused store.
        """
        assert plsinStoreScope(kern(plsin=True)) is True
        assert plsinStoreScope(kern(plsin=False)) is False

    def test_absent_key_reads_as_off_for_fp8(self):
        withoutKey = kern()
        del withoutKey["PostLoopStoreInNll"]
        assert plsinStoreScope(withoutKey) is False

    def test_gfx950_fp8_is_in_scope_without_the_fused_store(self):
        """The plain post-loop store of a gfx950 fp8 kernel takes the permlane16 store.

        The DepthU 256 mxfp8 kernels have no fused store and store non-temporally;
        the plain store cacheline align that removes their write amplification
        lives on the permlane16 layout.
        """
        for plsin in (True, False):
            assert plsinStoreScope(dict(kern(plsin=plsin), ISA=(9, 5, 0))) is True
        withoutKey = dict(kern(), ISA=(9, 5, 0))
        del withoutKey["PostLoopStoreInNll"]
        assert plsinStoreScope(withoutKey) is True

    @pytest.mark.parametrize("isa", [(12, 5, 0), (9, 4, 2), (9, 0, 10)])
    def test_other_targets_keep_the_fused_store_condition(self, isa):
        """Off gfx950 the scope also decides an SGPR borrow and the hoisted lane
        math of the ds_bpermute store, so it stays where PLSIN is built."""
        assert plsinStoreScope(dict(kern(plsin=True), ISA=isa)) is True
        assert plsinStoreScope(dict(kern(plsin=False), ISA=isa)) is False

    @pytest.mark.parametrize("dtA,dtB", [(FP4, FP8), (FP8, FP4)])
    def test_gfx950_with_one_fp8_operand_keeps_the_fused_store_condition(self, dtA, dtB):
        isa = dict(ISA=(9, 5, 0))
        assert plsinStoreScope(dict(kern(plsin=True, dtA=dtA, dtB=dtB), **isa)) is True
        assert plsinStoreScope(dict(kern(plsin=False, dtA=dtA, dtB=dtB), **isa)) is False

    def test_gfx950_scope_still_needs_the_tn_subtile_path_and_the_types(self):
        isa = dict(ISA=(9, 5, 0))
        assert plsinStoreScope(dict(kern(plsin=False, subtile=False), **isa)) is False
        assert plsinStoreScope(dict(kern(plsin=False, transA=False), **isa)) is False
        assert plsinStoreScope(dict(kern(plsin=False, dtA=BF16, dtB=BF16), **isa)) is False
        assert plsinStoreScope(dict(kern(plsin=False, dtD=FP32), **isa)) is False

    def test_out_of_scope_types_are_out_of_scope_however_plsin_is_set(self):
        for plsin in (True, False):
            assert plsinStoreScope(kern(dtA=BF16, dtB=BF16, plsin=plsin)) is False
            assert plsinStoreScope(kern(dtD=FP32, plsin=plsin)) is False

    def test_scope_contains_the_mxf4_path(self):
        """No kernel loses an emitter it had before this change.

        The sweep is the point: the asymmetry between the two disjuncts is easy
        to restate wrongly, and the failure mode is an fp4 kernel quietly
        dropping out of a store path it has always taken.
        """
        tiles = (128, 256)
        for dtA, dtB, dtD, subtile, mt0, mt1, plsin, (tA, tB) in itertools.product(
                (FP4, FP8, BF16), (FP4, FP8, BF16), (BF16, FP32), (True, False),
                tiles, tiles, (True, False),
                ((True, False), (False, False), (False, True), (True, True))):
            kernel = kern(dtA=dtA, dtB=dtB, dtD=dtD, subtile=subtile,
                          mt0=mt0, mt1=mt1, plsin=plsin, transA=tA, transB=tB)
            if isMxf4SubtilePath(kernel):
                assert plsinStoreScope(kernel), \
                    f"fp4 kernel dropped out of the store scope: {kernel}"
            elif plsinStoreScope(kernel):
                assert isPlsinSubtilePath(kernel) and plsin, \
                    f"store scope opened outside PLSIN: {kernel}"


class TestStoreCachelineAlignOnFp8:
    """The store cacheline align reaches fp8 only on gfx950 with both operands MX fp8,
    and there it follows the D store's nt bit.

    mxfp8Gfx950SubtileStore is where it was built and verified. A kernel with one fp8
    operand, an unscaled fp8 kernel and every other target are held off as they were.
    Inside it, a non-temporal paired store sends each half line to memory on its own
    and the align removes that write amplification, as on fp4; a cached store is merged
    by the L2, so there the align has nothing to remove and is held off.
    """

    GFX950 = (9, 5, 0)

    @classmethod
    def _k(cls, ntd=4, isa=GFX950, **kw):
        kernel = kern(**kw)
        kernel["StoreCachelineAlign"] = True
        kernel["MIWaveTile"] = [8, 8]
        if ntd is not None:
            kernel["NonTemporalD"] = ntd
        if isa is not None:
            kernel["ISA"] = isa
        return kernel

    @pytest.mark.parametrize("ntd", [4, 5, 6, 7])
    def test_mxfp8_on_gfx950_takes_it_with_a_non_temporal_store(self, ntd):
        assert mxfp8Gfx950SubtileStore(self._k(ntd=ntd)) is True
        assert storeCachelineAlignEnabled(self._k(ntd=ntd)) is True

    @pytest.mark.parametrize("ntd", [0, 1, 2, 3, None])
    def test_mxfp8_on_gfx950_is_held_off_with_a_cached_store(self, ntd):
        """glc and slc alone (bits 0 and 1) are cached stores; an absent key is 0."""
        assert storeCachelineAlignEnabled(self._k(ntd=ntd)) is False

    @pytest.mark.parametrize("dtA,dtB", [(FP4, FP8), (FP8, FP4)])
    @pytest.mark.parametrize("ntd", [0, 4])
    def test_one_fp8_operand_is_held_off(self, dtA, dtB, ntd):
        """fp4 x fp8 kernels ship; nothing here was verified on them."""
        k = self._k(ntd=ntd, dtA=dtA, dtB=dtB)
        assert mxfp8Gfx950SubtileStore(k) is False
        assert storeCachelineAlignEnabled(k) is False

    @pytest.mark.parametrize("isa", [(12, 5, 0), (9, 4, 2), (9, 0, 10), None])
    def test_fp8_off_gfx950_is_held_off(self, isa):
        k = self._k(isa=isa)
        assert mxfp8Gfx950SubtileStore(k) is False
        assert storeCachelineAlignEnabled(k) is False

    def test_fp8_without_mx_scales_or_the_subtile_path_is_held_off(self):
        for k in (self._k(mxA=0, mxB=0), self._k(mxA=0), self._k(subtile=False)):
            assert mxfp8Gfx950SubtileStore(k) is False
            assert storeCachelineAlignEnabled(k) is False

    def test_grouped_gemm_is_held_off(self):
        """The grouped-GEMM mxfp8 kernel ships (GridBased); no run here executed it."""
        k = self._k()
        k["ProblemType"]["GroupedGemm"] = True
        # without SupportUserArgs a grouped solution shares its regular twin's kernel
        assert mxfp8Gfx950SubtileStore(k) is True
        k["ProblemType"]["SupportUserArgs"] = True
        assert mxfp8Gfx950SubtileStore(k) is False
        assert storeCachelineAlignEnabled(k) is False
        k["PostLoopStoreInNll"] = False
        assert plsinStoreScope(k) is False
        # with a fused store it is in the paired-store scope like any fp8 kernel, and
        # still outside the mxfp8 store work (the interior peel, the align, the batches)
        k["PostLoopStoreInNll"] = True
        assert plsinStoreScope(k) is True
        assert mxfp8Gfx950SubtileStore(k) is False

    @pytest.mark.parametrize("isa", [GFX950, (12, 5, 0), None])
    @pytest.mark.parametrize("ntd", [0, 4, None])
    def test_fp4_takes_it_whatever_its_store_or_target(self, isa, ntd):
        """No fp4 kernel moves: the shipped temporal fp4 kernels keep the align."""
        assert storeCachelineAlignEnabled(self._k(ntd=ntd, isa=isa, dtA=FP4, dtB=FP4)) is True

    @pytest.mark.parametrize("ntd", [0, 4])
    def test_types_outside_the_store_scope_keep_it(self, ntd):
        """A bf16 subtile kernel never reaches the align -- it is behind
        ``plsinStorePermlane16Active``, which ``plsinStoreScope`` closes for it --
        but the predicate is shared, and answering False here would be a claim
        about kernels this change does not move.
        """
        assert storeCachelineAlignEnabled(self._k(ntd=ntd, dtA=BF16, dtB=BF16)) is True
        assert mxfp8Gfx950SubtileStore(self._k(dtA=BF16, dtB=BF16)) is False

    def test_it_does_not_read_plsin_or_the_macrotile(self):
        for plsin in (True, False):
            for mt0, mt1 in ((256, 256), (128, 64), (64, 64)):
                assert storeCachelineAlignEnabled(self._k(plsin=plsin, mt0=mt0, mt1=mt1)) is True
                assert storeCachelineAlignEnabled(self._k(ntd=0, plsin=plsin, mt0=mt0, mt1=mt1)) is False

    @pytest.mark.parametrize("tiles, fused", [(4, True), (8, True), (12, True), (5, True), (9, True),
                                              (6, False), (10, False), (14, False)])
    def test_fused_store_align_is_off_where_every_other_wave_starts_mid_line(self, tiles, fused):
        """MIWaveTile[0] % 4 == 2 on mxfp8: off on the fused store, still on for the kernel."""
        k = dict(self._k(), MIWaveTile=[tiles, 4])
        assert storeCachelineAlignEnabled(k) is True
        assert fusedStoreCachelineAlignEnabled(k) is fused

    @pytest.mark.parametrize("tiles", [4, 6, 10])
    def test_fused_store_align_of_fp4_does_not_depend_on_the_tile_count(self, tiles):
        k = dict(self._k(dtA=FP4, dtB=FP4), MIWaveTile=[tiles, 4])
        assert fusedStoreCachelineAlignEnabled(k) is True

    def test_fused_store_align_is_off_wherever_the_align_is_off(self):
        k = dict(self._k(), StoreCachelineAlign=False)
        assert fusedStoreCachelineAlignEnabled(k) is False
        assert fusedStoreCachelineAlignEnabled(dict(self._k(), MIWaveTile=[2, 8])) is False

    def test_a_wave_two_tiles_tall_has_nothing_to_align(self):
        assert storeCachelineAlignEnabled(dict(self._k(), MIWaveTile=[2, 8])) is False

    def test_the_parameter_still_dominates(self):
        assert storeCachelineAlignEnabled(
            dict(self._k(dtA=FP4, dtB=FP4), StoreCachelineAlign=False)) is False


@pytest.mark.parametrize("kernel", [
    pytest.param({}, id="empty"),
    pytest.param({"UseSubtileImpl": True}, id="no ProblemType"),
    pytest.param({"UseSubtileImpl": True, "ProblemType": {}}, id="empty ProblemType"),
    pytest.param(
        {"UseSubtileImpl": True, "PostLoopStoreInNll": True,
         "ProblemType": {"DataTypeA": 21, "DataTypeB": 21, "DestDataType": 7}},
        id="raw type values",
    ),
])
def test_partially_built_state_is_out_of_scope(kernel):
    """All three gates are asked before the solution dict is finished.

    They are asked during derivation, so the tolerance has to be in the
    predicates themselves, and "out of scope" is the conservative answer for a
    gate that decides whether to emit something.

    It is the wrong answer for a kernel name, which has to come out the same
    whenever it is taken -- so the naming decision does not ask these. See
    test_plsin_name_guard.
    """
    assert plsinStoreDataTypes(kernel) is False
    assert isPlsinSubtilePath(kernel) is False
    assert plsinStoreScope(kernel) is False
