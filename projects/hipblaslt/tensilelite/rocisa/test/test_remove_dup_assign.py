# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

import rocisa
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import (
    KernelBody,
    Label,
    LogicalLeaf,
    Module,
    RegSet,
    SignatureBase,
    TextBlock,
    ValueSet,
)
from rocisa.container import Holder, mgpr, sgpr, vgpr
from rocisa.instruction import (
    SAddU32,
    SBranch,
    SEndpgm,
    SMovB32,
    SMovB64,
    SNop,
    SWaitCnt,
    VMovB32,
    _SWaitCnt,
    _SWaitCntVscnt,
    _SWaitDscnt,
    _SWaitKMcnt,
    _SWaitLoadcnt,
    _SWaitStorecnt,
)

# Only already-lowered instructions here: the pass lowers composites such as
# SWaitCnt for whichever ISA is current in rocIsa's global state (gfx12 turns it
# into s_wait_dscnt, which the pass doesn't treat as a reset), and that state is
# whatever an earlier test in the process left behind.


def _run(*items, totalSgprs=16, totalVgprs=8, deferDupAssign=False):
    body = Module("body")
    for item in items:
        body.add(item)
    kernel = KernelBody("kernel")
    kernel.addBody(body)
    kernel.totalSgprs = totalSgprs
    kernel.totalVgprs = totalVgprs
    options = rocIsaPassOption()
    options.insertDelayAlu = False
    options.removeDupFunc = False
    options.removeDupAssign = True
    if deferDupAssign:
        options.deferDupAssign = True
    options.getCycles = False
    result = rocIsaPass(kernel, options)
    return body, result


def _names(module):
    return [type(item).__name__ for item in module.items()]


def test_repeated_move_is_removed():
    first = SMovB32(sgpr(4), 7)
    body, _ = _run(first, SMovB32(sgpr(4), 7))
    items = body.items()
    assert len(items) == 1 and items[0] is first


def test_move_of_a_different_value_is_kept():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 8))
    assert _names(body) == ["SMovB32", "SMovB32"]


@pytest.mark.parametrize(
    "barrier",
    [
        lambda: Label("L", ""),
        lambda: _SWaitCnt(lgkmcnt=0),
        lambda: _SWaitCntVscnt(vscnt=0),
        lambda: SBranch("L"),
    ],
    ids=["label", "waitcnt", "waitcnt-vscnt", "branch"],
)
def test_resetting_barrier_keeps_the_repeated_move(barrier):
    body, _ = _run(SMovB32(sgpr(4), 7), barrier(), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_non_resetting_barrier_still_removes_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SNop(0), SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SNop"]


def test_one_resetting_barrier_among_several_keeps_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SNop(0), _SWaitCnt(lgkmcnt=0), SNop(0), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 5


def test_several_non_resetting_barriers_still_remove_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SNop(0), SNop(0), SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SNop", "SNop"]


def test_reset_applies_to_every_tracked_sgpr():
    body, _ = _run(
        SMovB32(sgpr(4), 7),
        SMovB32(sgpr(5), 1),
        Label("L", ""),
        SMovB32(sgpr(5), 1),
        SMovB32(sgpr(4), 7),
    )
    assert len(body.items()) == 5


def test_write_to_the_sgpr_keeps_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SAddU32(sgpr(4), sgpr(4), 1), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_write_to_another_sgpr_still_removes_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SAddU32(sgpr(5), sgpr(5), 1), SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SAddU32"]


def test_write_to_a_range_covering_the_sgpr_keeps_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB64(sgpr(4, 2), 0), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_repeated_move_with_a_comment_becomes_a_comment():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 7, "again"))
    items = body.items()
    assert _names(body) == ["SMovB32", "TextBlock"]
    assert isinstance(items[1], TextBlock)
    assert str(items[1]).strip() == "// again (dup assign opt.)"


def test_repeated_move_in_a_nested_module_is_removed():
    inner = Module("inner")
    inner.add(SMovB32(sgpr(4), 7))
    _run(SMovB32(sgpr(4), 7), inner)
    assert inner.items() == []


def test_no_opt_module_is_left_alone():
    noOpt = Module("noOpt")
    noOpt.setNoOpt(True)
    noOpt.add(SMovB32(sgpr(4), 7))
    _run(SMovB32(sgpr(4), 7), noOpt)
    assert _names(noOpt) == ["SMovB32"]


def test_no_opt_module_resets_tracking():
    noOpt = Module("noOpt")
    noOpt.setNoOpt(True)
    noOpt.add(SMovB32(sgpr(4), 8))
    body, _ = _run(SMovB32(sgpr(4), 7), noOpt, SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "Module", "SMovB32"]


@pytest.mark.parametrize(
    "item",
    [
        lambda: SMovB32(sgpr(16), 0),
        lambda: VMovB32(vgpr(8), 0),
        lambda: SMovB64(sgpr(15, 2), 0),
        lambda: VMovB32(vgpr(7, 2), 0),
        lambda: SMovB32(mgpr(1), 0),
        lambda: SMovB32(sgpr(-2), 0),
        lambda: VMovB32(vgpr(-2), 0),
    ],
    ids=["sgpr", "vgpr", "sgpr-range", "vgpr-range", "mgpr", "negative-sgpr", "negative-vgpr"],
)
def test_out_of_range_register_is_rejected(item):
    with pytest.raises(RuntimeError, match="GPR index out of range"):
        _run(item())


def test_max_vgpr_is_one_past_the_highest_vgpr_used():
    _, result = _run(VMovB32(vgpr(5), 0), VMovB32(vgpr(2, 2), 0))
    assert result.maxVgpr == 6


@pytest.mark.parametrize("totalVgprs", [0, 8])
def test_no_vgpr_reference_keeps_the_pool_estimate(totalVgprs):
    _, result = _run(SMovB32(sgpr(4), 7), totalVgprs=totalVgprs)
    assert result.maxVgpr == totalVgprs


# --- F3 regression (logical-IR migration): leaf writes must be visible to dedup ---

_F3_ISA = (12, 5, 0)


@pytest.fixture
def _gfx1250_isa(use_isa):
    if not rocisa.isSupportedByStinkyTofu(_F3_ISA):
        pytest.skip("gfx1250 backend unavailable")
    use_isa(_F3_ISA, wave=32)


def _make_leaf(inst):
    leaf = rocisa.makeLogicalLeaf(inst, _F3_ISA, "")
    assert isinstance(leaf, LogicalLeaf)
    return leaf


def test_sgpr_write_by_a_logical_leaf_keeps_the_repeated_move(_gfx1250_isa):
    # F3: removeDuplicateAssignment's register graph must see a LogicalLeaf's sgpr
    # WRITE. A leaf that clobbers s4 between two identical `s_mov_b32 s4, 7` makes
    # the second move NOT redundant. Before the graph.cpp fix the leaf fell through
    # every _recordGraph branch, its write was invisible, and the second native
    # move was wrongly deleted (len 2). This is the leaf analogue of
    # test_write_to_the_sgpr_keeps_the_repeated_move (native SAddU32 writer).
    leaf = _make_leaf(SAddU32(sgpr(4), sgpr(4), 1))
    body, _ = _run(SMovB32(sgpr(4), 7), leaf, SMovB32(sgpr(4), 7))
    # All three survive, in order: the leaf clobbered s4, so the second mov is
    # load-bearing. (Pre-fix this collapsed to ["SMovB32", "LogicalLeaf"].)
    assert _names(body) == ["SMovB32", "LogicalLeaf", "SMovB32"]


def test_named_sgpr_write_by_a_logical_leaf_only_clobbers_its_register(_gfx1250_isa):
    binding = RegSet("s", "sgprTmp", 8)
    leaf = _make_leaf(SAddU32(sgpr("Tmp"), sgpr("Tmp"), 1))
    first_s8, first_s9 = SMovB32(sgpr(8), 1), SMovB32(sgpr(9), 1)
    restore_s8 = SMovB32(sgpr(8), 1)

    body, _ = _run(binding, first_s8, first_s9, leaf, restore_s8, SMovB32(sgpr(9), 1))

    assert body.items() == [binding, first_s8, first_s9, leaf, restore_s8]
    assert leaf.rocisaInst.dst.regIdx == -1


def test_deferred_sgpr_holder_write_by_a_leaf_clobbers_the_physical_register(_gfx1250_isa):
    # Activation stamps the base before making the leaf. Its rocisa view still
    # holds the relative index 1, but conversion emits a write to s8.
    holder = sgpr(Holder(idx=1))
    holder.setResolveBase(7)
    leaf = _make_leaf(SMovB32(holder, 2))
    first_s8, first_s1 = SMovB32(sgpr(8), 1), SMovB32(sgpr(1), 1)
    restore_s8 = SMovB32(sgpr(8), 1)

    body, _ = _run(first_s8, first_s1, leaf, restore_s8, SMovB32(sgpr(1), 1))

    assert body.items() == [first_s8, first_s1, leaf, restore_s8]
    assert leaf.rocisaInst.dst.regIdx == 1


def test_aliased_sgpr_range_written_by_a_leaf_uses_current_binding(_gfx1250_isa):
    # Keep the alias unchanged and rebind its base. Include offsets on the base,
    # alias and operand: the same leaf writes s[8:9], then s[10:11].
    base = RegSet("s", "sgprBase", 5, 1)
    alias = RegSet("s", "sgprTmp", "sgprBase", 1)
    rebound = RegSet("s", "sgprBase", 7, 1)
    leaf = _make_leaf(SMovB64(sgpr("Tmp+1", 2), 0))
    initial = [SMovB32(sgpr(i), 1) for i in range(8, 12)]
    first_restores = [SMovB32(sgpr(i), 1) for i in range(8, 12)]
    second_restores = [SMovB32(sgpr(i), 1) for i in range(8, 12)]

    body, _ = _run(base, alias, *initial, leaf, *first_restores, rebound, leaf, *second_restores)

    assert body.items() == [
        base,
        alias,
        *initial,
        leaf,
        *first_restores[:2],
        rebound,
        leaf,
        *second_restores[2:],
    ]


@pytest.mark.parametrize("released", [False, True], ids=["missing-alias", "undef"])
def test_unresolved_sgpr_write_by_a_logical_leaf_resets_tracking(_gfx1250_isa, released):
    if released:
        bindings = [RegSet("s", "sgprTmp", 8), ValueSet("sgprTmp", "UNDEF", format=-1)]
    else:
        bindings = [RegSet("s", "sgprTmp", "sgprMissing")]
    leaf = _make_leaf(SAddU32(sgpr("Tmp"), sgpr("Tmp"), 1))
    items = [
        *bindings,
        SMovB32(sgpr(8), 1),
        SMovB32(sgpr(9), 1),
        leaf,
        SMovB32(sgpr(8), 1),
        SMovB32(sgpr(9), 1),
    ]

    body, _ = _run(*items)

    assert body.items() == items


def _emit(body, *, lower_via_logical=True, remove_dup_assign=True):
    body.add(SEndpgm())
    body.setParent()
    signature = SignatureBase(
        kernelName="sgpr_dedup", kernArgsVersion=1, codeObjectVersion="4",
        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
        flatWorkGroupSize=32, numSgprPreload=0,
    )
    module = rocisa.toStinkyTofuModule(
        body, _F3_ISA, "sgpr_dedup", signature=signature,
        options={"OptLevel": 0, "wavefrontSize": 32, "LowerViaLogicalIR": lower_via_logical,
                 "RemoveDupAssign": remove_dup_assign},
    )
    return module.emitAssembly()


def _moves(assembly):
    return [line.split("//", 1)[0].strip() for line in assembly.splitlines()
            if line.lstrip().startswith("s_mov_b32 ")]


@pytest.mark.parametrize(
    "wait, keep_duplicate",
    [
        pytest.param(lambda: _SWaitLoadcnt(loadcnt=0), False, id="split-load"),
        pytest.param(lambda: _SWaitStorecnt(storecnt=0), False, id="split-store"),
        pytest.param(lambda: _SWaitDscnt(dscnt=0), False, id="split-ds"),
        pytest.param(lambda: _SWaitKMcnt(kmcnt=0), False, id="split-km"),
        pytest.param(lambda: SWaitCnt(vlcnt=0), False, id="composite"),
        pytest.param(lambda: _SWaitCnt(vmcnt=0), True, id="legacy-load"),
        pytest.param(lambda: _SWaitCntVscnt(vscnt=0), True, id="legacy-store"),
    ],
)
def test_logical_dedup_matches_native_wait_boundaries(_gfx1250_isa, wait, keep_duplicate):
    # On gfx1250, the legacy and split counter waits can emit the same
    # mnemonic. Test both representations, not just the printed wait.
    def move():
        return SMovB32(sgpr(8), 7)

    native, _ = _run(move(), wait(), move())
    expected = _emit(native, remove_dup_assign=False)

    for eager in (False, True):
        body = Module("body")
        for inst in (move(), wait(), move()):
            body.add(_make_leaf(inst) if eager else inst)
        actual = _emit(body)
        assert _moves(actual) == _moves(expected)
        assert len(_moves(actual)) == (2 if keep_duplicate else 1)


def test_defer_dedup_preserves_native_register_analysis(_gfx1250_isa):
    def kernel_items():
        return [
            RegSet("v", "vgprTmp", 5),
            VMovB32(vgpr("Tmp"), 0),
            SMovB32(sgpr(8), 1),
            SMovB32(sgpr(8), 1),
        ]

    native, native_result = _run(*kernel_items())
    deferred, deferred_result = _run(*kernel_items(), deferDupAssign=True)
    assert _names(native) == ["RegSet", "VMovB32", "SMovB32"]
    assert _names(deferred) == ["RegSet", "VMovB32", "SMovB32", "SMovB32"]
    assert native_result.maxVgpr == deferred_result.maxVgpr == 6
    assert _moves(_emit(native, lower_via_logical=False)) == _moves(_emit(deferred))


@pytest.mark.parametrize("removed", [False, True])
def test_logical_dedup_honors_remove_dup_assign(_gfx1250_isa, removed):
    body, _ = _run(SMovB32(sgpr(8), 7), SMovB32(sgpr(8), 7), deferDupAssign=True)
    assert len(_moves(_emit(body, remove_dup_assign=removed))) == (1 if removed else 2)


@pytest.mark.parametrize("kind", ["numeric", "set", "holder", "unresolved"])
def test_logical_dedup_keeps_restore_after_leaf_clobber(_gfx1250_isa, kind):
    bindings = []
    if kind == "holder":
        dst = sgpr(Holder(idx=1))
        dst.setResolveBase(7)
    elif kind == "set":
        bindings = [RegSet("s", "sgprBase", 7), RegSet("s", "sgprTmp", "sgprBase", 1)]
        dst = sgpr("Tmp")
    elif kind == "unresolved":
        bindings = [ValueSet("sgprTmp", "UNDEF", format=-1)]
        dst = sgpr("Tmp")
    else:
        dst = sgpr(8)
    restore = SMovB32(sgpr(8), 1)
    body, _ = _run(
        *bindings, SMovB32(sgpr(8), 1), SMovB32(sgpr(1), 7),
        _make_leaf(SMovB32(dst, 2)), _SWaitLoadcnt(loadcnt=0), restore,
        SMovB32(sgpr(1), 7), deferDupAssign=True,
    )
    moves = _moves(_emit(body))
    assert moves.count("s_mov_b32 s8, 1") == 2
    assert moves.count("s_mov_b32 s1, 7") == (2 if kind == "unresolved" else 1)


def test_logical_dedup_resolves_reused_leaf_at_each_set_binding(_gfx1250_isa):
    leaf = _make_leaf(SMovB64(sgpr("Tmp+1", 2), 0))

    def moves():
        return [SMovB32(sgpr(i), 1) for i in range(8, 12)]

    body, _ = _run(
        RegSet("s", "sgprBase", 5, 1), RegSet("s", "sgprTmp", "sgprBase", 1), *moves(),
        leaf, *moves(), RegSet("s", "sgprBase", 7, 1), leaf, *moves(), deferDupAssign=True,
    )
    asm = _emit(body)
    assert sum(line.lstrip().startswith("s_mov_b64 ") for line in asm.splitlines()) == 2
    for i in range(8, 12):
        assert _moves(asm).count(f"s_mov_b32 s{i}, 1") == 2


@pytest.mark.parametrize("eager", [False, True])
def test_logical_dedup_honors_no_opt_module(_gfx1250_isa, eager):
    no_opt = Module("no_opt")
    no_opt.setNoOpt(True)
    move = SMovB32(sgpr(8), 7)
    no_opt.add(_make_leaf(move) if eager else move)
    body, _ = _run(SMovB32(sgpr(8), 7), no_opt, SMovB32(sgpr(8), 7), deferDupAssign=True)
    assert _moves(_emit(body)).count("s_mov_b32 s8, 7") == 3


def test_logical_dedup_does_not_reuse_a_stale_sgpr_copy(_gfx1250_isa):
    body, _ = _run(
        SMovB32(sgpr(8), sgpr(9)), _make_leaf(SAddU32(sgpr(9), sgpr(9), 1)),
        _SWaitLoadcnt(loadcnt=0), SMovB32(sgpr(8), sgpr(9)), SMovB32(sgpr(8), sgpr(9)),
        deferDupAssign=True,
    )
    assert _moves(_emit(body)).count("s_mov_b32 s8, s9") == 2
