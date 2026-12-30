# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every shipped conv instance: the compiler reloads from a spill slot only
what it stored there.

One item per record of the grouped-convolution instance catalogs, for every
arch, on the host: each kernel of the instance's launch plan is compiled once
more by the loaded COMGR with its register allocator's machine code printed,
and :mod:`benchmarks.common.conv_health.allocation` checks that no instruction
reads a lane of a scalar register reloaded from a stack slot the lane was not
stored to. A compiler that fails this builds a kernel that is wrong on every
launch, and on an arch no runner has nothing else would say so.

The check parses a compiler's debugging output, so the items run only under a
compiler build listed in ``conv_instance_allocation_validated.json``; under
any other they skip, waiting for the build-variant lane, and say which command
validates a build. Under a build the health budgets know and that list does
not they fail: whoever blessed the budgets for it owes the validation too.
An instance the budgets record as one the loaded compiler cannot build is
compiled all the same: it skips when its compile fails, as in the health
check, and fails when it builds, because the entry is stale.

``ROCKE_CONV_HEALTH_IDS=<file>`` (one instance id per line) selects instances,
as for ``test_conv_instance_health.py``. The rest of the file tests the check
itself, on written dumps and on the committed IR fixture.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from rocke.tests.comgr import require_comgr_target
from rocke.tests.compiler_tools import require_tools_or_skip
from rocke.tests.lanes import BUILD_VARIANT, skip_until

from benchmarks.common.conv_health import allocation, cli, collect, rules

#: A file of instance ids: only those are checked.
IDS_ENV = "ROCKE_CONV_HEALTH_IDS"


def _selected() -> list[collect.InstanceRef]:
    refs = collect.all_instances()
    path = os.environ.get(IDS_ENV)
    if path:
        return collect.select(refs, ids=collect.read_ids(Path(path)))
    return refs


_SELECTED = _selected()


def _loaded_compiler() -> dict:
    compiler = collect.compiler_identity()
    if compiler is None:
        require_tools_or_skip("no COMGR loads, so no kernel can be compiled")
    return compiler


def _require_validated(compiler: dict, budgets_doc: dict, validated_doc: dict) -> None:
    """Return when the check is validated on ``compiler``. Otherwise fail when
    the health budgets hold for it (the health check passes there, so nothing
    else would say this one never ran), and skip when they do not (the health
    check fails there until someone blesses them)."""
    if allocation.validated_for(compiler, validated_doc) is not None:
        return
    message = allocation.not_validated_message(compiler)
    budgets = rules.budgets_for(budgets_doc, compiler)
    if budgets.known:
        pytest.fail(
            f"conv_instance_health_budgets.json has budgets for this compiler "
            f"({budgets.key}), but {message}",
            pytrace=False,
        )
    skip_until(BUILD_VARIANT, reason=message)


@pytest.fixture(scope="module")
def validated_compiler() -> dict:
    """The loaded compiler, when the check is validated on it; see
    :func:`_require_validated` for what happens otherwise."""
    compiler = _loaded_compiler()
    _require_validated(compiler, rules.load_budgets(), allocation.load_validated())
    return compiler


@pytest.fixture(scope="module")
def budgets(validated_compiler) -> rules.CompilerBudgets:
    """The health budgets of the loaded compiler, for the instances they
    record it cannot build."""
    return rules.budgets_for(rules.load_budgets(), validated_compiler)


def _known_cannot_build(
    ref: collect.InstanceRef, record: dict, budgets: rules.CompilerBudgets
) -> str | None:
    """The recorded reason when ``record`` is the compile failure the budgets'
    ``cannot_build`` entry of ``ref`` excuses, by the health check's own rule;
    None when it is anything else. Fails when the instance has an entry and
    its kernels compile."""
    unjudged = [k for k in record["kernels"] if k["status"] == allocation.NOT_CHECKABLE]
    uncompiled = [k for k in unjudged if k["stage"] == "compile"]
    if ref.id in budgets.cannot_build and record["kernels"] and not uncompiled:
        pytest.fail(
            f"{ref.id} ({ref.label}) builds under the loaded compiler, but "
            f"conv_instance_health_budgets.json lists it under cannot_build of "
            f"{budgets.key} ({budgets.cannot_build[ref.id]}): a stale entry. Drop "
            f"it: {rules.BLESS_COMMAND}",
            pytrace=False,
        )
    if (
        not uncompiled
        or len(uncompiled) != len(unjudged)
        or record["status"] == allocation.MISCOMPILED
        or not collect._compiler_cannot_build(ref.llvm_flavor)
    ):
        return None
    failed = {
        "status": collect.COMPILER_CANNOT_BUILD,
        "llvm_flavor": ref.llvm_flavor,
        "error": record.get("why"),
    }
    return rules.check(ref.id, failed, budgets).known_cannot_build


@pytest.mark.parametrize("ref", _SELECTED, ids=[r.id for r in _SELECTED])
def test_instance_reloads_what_it_stored(ref: collect.InstanceRef, budgets):
    require_comgr_target(ref.arch)
    record = allocation.check_instance(ref.id)
    known = _known_cannot_build(ref, record, budgets)
    if known is not None:
        skip_until(
            BUILD_VARIANT,
            reason=f"the loaded compiler ({budgets.key}) cannot build {ref.id}, as "
            f"recorded in conv_instance_health_budgets.json: {known}",
        )
    assert (
        record["status"] == allocation.OK
    ), f"{ref.id} ({ref.label}) is {record['status']}: {record.get('why')}. " + (
        "The loaded compiler reloads lanes of a scalar register from a stack "
        "slot it never stored them to, so this kernel computes with another "
        "value's bits. Reproduce: python -m benchmarks.common.conv_health "
        f"alloc-check --filter {ref.id}"
        if record["status"] == allocation.MISCOMPILED
        else "The check could not judge this kernel on a compiler it is "
        "validated on; that is a defect of the check or of the build."
    )


# ---------------------------------------------------------------------------
# The check itself, on written dumps
# ---------------------------------------------------------------------------

_SAVE = "implicit $exec, implicit $sgpr32 :: (store (s256) into {slot}, align 4, addrspace 5)"
_LOAD = "implicit $exec, implicit $sgpr32 :: (load (s256) from {slot}, align 4, addrspace 5)"


def _save(reg: str, slot: str = "%stack.0", width: int = 256) -> str:
    return f"  SI_SPILL_S{width}_SAVE {reg}, {slot}, " + _SAVE.format(slot=slot)


def _restore(index: int, reg: str, slot: str = "%stack.0", width: int = 256) -> str:
    return f"{index}B\t  {reg} = SI_SPILL_S{width}_RESTORE {slot}, " + _LOAD.format(
        slot=slot
    )


def _dump(*blocks: tuple[str, str, list[str]], name: str = "k") -> str:
    """A dump as the compiler prints one after its greedy allocator: each
    block is ``(number, successors text, instruction lines)``."""
    lines = [
        "# *** IR Dump After Greedy Register Allocator (greedy) ***:",
        f"# Machine code for function {name}: NoPHIs, TracksLiveness, TiedOpsRewritten",
        "Function Live Ins: $sgpr0_sgpr1 in %1",
        "",
    ]
    for number, successors, body in blocks:
        lines.append(f"{int(number) * 1000}B\tbb.{number}.b{number}:")
        if successors:
            lines.append(f"\t  successors: {successors}; anything")
        lines.append("\t  liveins: $sgpr0_sgpr1")
        lines.extend(body)
        lines.append("")
    lines.append(f"# End machine code for function {name}.")
    return "\n".join(lines) + "\n"


_LOAD_TUPLE = [
    "16B\t  %1:sgpr_64(p4) = COPY $sgpr0_sgpr1",
    (
        "32B\t  early-clobber %2:sgpr_256 = S_LOAD_DWORDX8_IMM_ec %1:sgpr_64(p4), 24, 0 :: "
        "(dereferenceable invariant load (s256) from %ir.x, align 8, addrspace 4)"
    ),
]
_END = ["9000B\t  S_ENDPGM 0"]


def _read(index: int, operand: str) -> str:
    return (
        f"{index}B\t  %{index}:vgpr_32 = V_ADD_U32_e32 {operand}, %99:vgpr_32, "
        "implicit $exec"
    )


def test_a_slot_stored_whole_and_reloaded_is_ok():
    text = _dump(
        (
            "0",
            "%bb.1(0x80000000)",
            [*_LOAD_TUPLE, _save("%2:sgpr_256"), "48B\t  S_BRANCH %bb.1"],
        ),
        (
            "1",
            "",
            [_restore(1016, "%3:sgpr_256"), _read(1032, "%3.sub4:sgpr_256"), *_END],
        ),
    )
    verdict = allocation.check_dump(text, "k")
    assert verdict.status == allocation.OK and verdict.lost == ()
    assert verdict.slots == ("%stack.0",)
    assert dict(verdict.read_lanes) == {"%stack.0": (4,)}


def _sibling_split(read_lanes: list[int]) -> str:
    """The defect as the compiler prints it: the tuple is split in two
    siblings, the one with lanes 0, 6 and 7 is stored, the one with lanes 2
    and 4 to 7 is copied after the store and dead, and the reload feeds reads
    of ``read_lanes``."""
    return _dump(
        (
            "0",
            "%bb.1(0x80000000)",
            [
                *_LOAD_TUPLE,
                "40B\t  undef %6.sub6_sub7:sgpr_256 = lr-split COPY %2.sub6_sub7:sgpr_256 {",
                "\t    internal %6.sub0:sgpr_256 = lr-split COPY %2.sub0:sgpr_256",
                "44B\t  }",
                _save("%6:sgpr_256"),
                (
                    "48B\t  dead undef %7.sub4_sub5_sub6_sub7:sgpr_256 = lr-split COPY "
                    "%2.sub4_sub5_sub6_sub7:sgpr_256 {"
                ),
                "\t    internal %7.sub2:sgpr_256 = lr-split COPY %2.sub2:sgpr_256",
                "52B\t  }",
                "56B\t  S_BRANCH %bb.1",
            ],
        ),
        (
            "1",
            "",
            [
                _restore(1016, "%3:sgpr_256"),
                (
                    "1020B\t  undef %8.sub4_sub5_sub6:sgpr_256 = lr-split COPY "
                    "%3.sub4_sub5_sub6:sgpr_256 {"
                ),
                "\t    internal %8.sub2:sgpr_256 = lr-split COPY %3.sub2:sgpr_256",
                "1024B\t  }",
                *[_read(1100 + 16 * n, f"%8.sub{n}:sgpr_256") for n in read_lanes],
                _read(1300, "%3.sub7:sgpr_256"),
                *_END,
            ],
        ),
    )


def test_a_sibling_stored_without_the_lanes_its_reload_reads_is_miscompiled():
    verdict = allocation.check_dump(_sibling_split([2, 4, 5, 6]), "k")
    assert verdict.status == allocation.MISCOMPILED
    assert verdict.lost_lanes() == {"%stack.0": [2, 4, 5]}
    assert dict(verdict.read_lanes) == {"%stack.0": (2, 4, 5, 6, 7)}
    assert "%stack.0 is reloaded and read in lanes [2, 4, 5]" in verdict.why
    first = verdict.lost[0]
    assert (first.slot, first.lane, first.block) == ("%stack.0", 2, 1)
    assert "V_ADD_U32_e32 %8.sub2" in first.text


def test_a_lost_lane_nothing_reads_is_ok():
    """The allocator may reload a tuple of which it needs one lane: a lane it
    never stored is no defect until an instruction reads it."""
    verdict = allocation.check_dump(_sibling_split([6]), "k")
    assert verdict.status == allocation.OK
    assert dict(verdict.read_lanes) == {"%stack.0": (6, 7)}


def _diamond(left_store: str, right_store: str) -> str:
    return _dump(
        (
            "0",
            "%bb.1(0x40000000), %bb.2(0x40000000)",
            [*_LOAD_TUPLE, "48B\t  S_CBRANCH_SCC1 %bb.2, implicit $scc"],
        ),
        ("1", "%bb.3(0x80000000)", [left_store, "1048B\t  S_BRANCH %bb.3"]),
        ("2", "%bb.3(0x80000000)", [right_store]),
        (
            "3",
            "",
            [_restore(3016, "%3:sgpr_256"), _read(3032, "%3.sub4:sgpr_256"), *_END],
        ),
    )


def test_a_lane_must_be_stored_on_every_path_to_the_reload():
    whole = _save("%2:sgpr_256")
    piece = (
        "2040B\t  undef %6.sub0:sgpr_256 = lr-split COPY %2.sub0:sgpr_256\n"
        + _save("%6:sgpr_256")
    )
    assert allocation.check_dump(_diamond(whole, whole), "k").status == allocation.OK
    one_path = allocation.check_dump(_diamond(whole, piece), "k")
    assert one_path.status == allocation.MISCOMPILED
    assert one_path.lost_lanes() == {"%stack.0": [4]}
    no_store = allocation.check_dump(_diamond(whole, "2040B\t  S_NOP 0"), "k")
    assert no_store.lost_lanes() == {"%stack.0": [4]}


def test_a_path_that_leaves_the_value_undefined_needs_no_store():
    """Where the program leaves a value undefined on one way in, the spiller
    prints ``KILL`` in place of the store, and a reload after the join may
    read anything on that way. Without that ``KILL`` the store is missing."""
    whole = _save("%2:sgpr_256")
    undefined = "2040B\t  %6:sgpr_256 = IMPLICIT_DEF\n2044B\t  KILL %6:sgpr_256"
    assert (
        allocation.check_dump(_diamond(whole, undefined), "k").status == allocation.OK
    )
    not_killed = "2040B\t  %6:sgpr_256 = IMPLICIT_DEF"
    verdict = allocation.check_dump(_diamond(whole, not_killed), "k")
    assert verdict.lost_lanes() == {"%stack.0": [4]}
    defined = "2040B\t  %6:sgpr_256 = COPY %2:sgpr_256\n2044B\t  KILL %6:sgpr_256"
    verdict = allocation.check_dump(_diamond(whole, defined), "k")
    assert verdict.lost_lanes() == {"%stack.0": [4]}
    narrower = "2040B\t  %6:sgpr_128 = IMPLICIT_DEF\n2044B\t  KILL %6:sgpr_128"
    verdict = allocation.check_dump(_diamond(whole, narrower), "k")
    assert verdict.lost_lanes() == {"%stack.0": [4]}
    both = allocation.check_dump(
        _diamond(undefined.replace("204", "104"), undefined), "k"
    )
    assert both.status == allocation.OK  # undefined on every way in: nothing to lose


def test_a_dropped_store_is_taken_for_one_slot_only():
    """``KILL`` does not name its slot. With two slots of its width it may be
    the other's, and the reload's store is then missing: no verdict, never
    ``ok``. A slot stored before it is good whichever slot it was."""
    whole = _save("%2:sgpr_256")
    undefined = "2040B\t  %6:sgpr_256 = IMPLICIT_DEF\n2044B\t  KILL %6:sgpr_256"

    def judged(text: str, other_slot_bytes: int) -> allocation.FunctionVerdict:
        frame = "Frame Objects:\n  fi#0: id=1 size=32, align=4, at location [SP]\n"
        frame += f"  fi#1: id=1 size={other_slot_bytes}, align=4, at location [SP]\n"
        return allocation.check_dump(
            text.replace("Function Live Ins", frame + "Function Live Ins"), "k"
        )

    unrelated = judged(_diamond(whole, undefined), 32)
    assert unrelated.status == allocation.NOT_CHECKABLE
    assert "%stack.0 is reloaded and read in lanes [4]" in unrelated.why
    assert "not to another slot of its width" in unrelated.why
    # Of another width, the other slot cannot be the one.
    assert judged(_diamond(whole, undefined), 16).status == allocation.OK
    # Stored on every way in, once before the dropped store.
    stored_first = _diamond(whole, whole + "\n" + undefined)
    assert judged(stored_first, 32).status == allocation.OK
    # A lane the other way in does not store is lost whichever slot it was.
    piece = (
        "1040B\t  undef %7.sub0:sgpr_256 = lr-split COPY %2.sub0:sgpr_256\n"
        + _save("%7:sgpr_256")
    )
    partial = judged(_diamond(piece, undefined), 32)
    assert partial.status == allocation.MISCOMPILED
    assert partial.lost_lanes() == {"%stack.0": [4]}


def test_a_lost_lane_stays_lost_through_copies_and_a_second_spill():
    text = _dump(
        (
            "0",
            "",
            [
                *_LOAD_TUPLE,
                "40B\t  undef %6.sub0:sgpr_256 = lr-split COPY %2.sub0:sgpr_256",
                _save("%6:sgpr_256"),
                _restore(64, "%3:sgpr_256"),
                _save("%3:sgpr_256", "%stack.1"),
                _restore(80, "%9:sgpr_256", "%stack.1"),
                "96B\t  %10:sreg_32 = COPY %9.sub4:sgpr_256",
                "112B\t  %11:sreg_32 = S_ADD_I32 %10:sreg_32, 1, implicit-def dead $scc",
                *_END,
            ],
        )
    )
    verdict = allocation.check_dump(text, "k")
    assert verdict.lost_lanes() == {"%stack.0": [4]}
    assert "S_ADD_I32" in verdict.lost[0].text  # the read, not the copies


def test_a_copy_to_a_vector_register_reads_its_lane():
    text = _dump(
        (
            "0",
            "",
            [
                *_LOAD_TUPLE,
                "40B\t  undef %6.sub0:sgpr_256 = lr-split COPY %2.sub0:sgpr_256",
                _save("%6:sgpr_256"),
                _restore(64, "%3:sgpr_256"),
                "96B\t  %10:vgpr_32 = COPY %3.sub4:sgpr_256, implicit $exec",
                *_END,
            ],
        )
    )
    assert allocation.check_dump(text, "k").lost_lanes() == {"%stack.0": [4]}


def test_a_register_built_in_pieces_after_an_implicit_def_is_ok():
    """Shapes of correct code an older compiler prints: a register defined
    whole by IMPLICIT_DEF and then lane by lane, the first lane with a def
    that does not keep the others; a loop that reloads what its preheader
    stored; a tuple's index spelled in 16-bit halves."""
    text = _dump(
        (
            "0",
            "%bb.1(0x80000000)",
            [
                *_LOAD_TUPLE,
                "40B\t  %250:sreg_64 = IMPLICIT_DEF",
                "44B\t  undef %250.sub1:sreg_64 = S_MOV_B32 0",
                "48B\t  %250.sub0:sreg_64 = COPY %2.sub4:sgpr_256",
                (
                    "  SI_SPILL_S64_SAVE %250:sreg_64, %stack.2, implicit $exec, implicit "
                    "$sgpr32 :: (store (s64) into %stack.2, align 4, addrspace 5)"
                ),
                (
                    "52B\t  undef %300.lo16_hi16_sub1_lo16_sub1_hi16:sgpr_512 = COPY "
                    "%2.sub0_sub1:sgpr_256"
                ),
                (
                    "  SI_SPILL_S512_SAVE %300:sgpr_512, %stack.3, implicit $exec, implicit "
                    "$sgpr32 :: (store (s512) into %stack.3, align 4, addrspace 5)"
                ),
            ],
        ),
        (
            "1",
            "%bb.1(0x7c000000), %bb.2(0x04000000)",
            [
                (
                    "1016B\t  %251:sreg_64 = SI_SPILL_S64_RESTORE %stack.2, implicit $exec, "
                    "implicit $sgpr32 :: (load (s64) from %stack.2, align 4, addrspace 5)"
                ),
                (
                    "1032B\t  %252:vgpr_32 = V_MUL_HI_U32_e64 %251.sub0:sreg_64, %99:vgpr_32, "
                    "implicit $exec"
                ),
                (
                    "1048B\t  %253:vgpr_32 = V_MUL_LO_U32_e64 %251.sub1:sreg_64, %99:vgpr_32, "
                    "implicit $exec"
                ),
                "1064B\t  S_CBRANCH_SCC1 %bb.1, implicit $scc",
            ],
        ),
        (
            "2",
            "",
            [
                (
                    "2016B\t  %301:sgpr_512 = SI_SPILL_S512_RESTORE %stack.3, implicit $exec, "
                    "implicit $sgpr32 :: (load (s512) from %stack.3, align 4, addrspace 5)"
                ),
                _read(2032, "%301.sub1:sgpr_512"),
                *_END,
            ],
        ),
    )
    verdict = allocation.check_dump(text, "k")
    assert verdict.status == allocation.OK, verdict
    assert dict(verdict.read_lanes) == {"%stack.2": (0, 1), "%stack.3": (1,)}


def test_a_live_in_stored_from_its_physical_register_holds_its_lanes():
    stored = (
        "32B\t  SI_SPILL_S64_SAVE $sgpr2_sgpr3, %stack.4, implicit $exec, implicit "
        "$sgpr32 :: (store (s64) into %stack.4, addrspace 5)"
    )
    reload = (
        "64B\t  %5:sreg_64 = SI_SPILL_S64_RESTORE %stack.4, implicit $exec, implicit "
        "$sgpr32 :: (load (s64) from %stack.4, align 4, addrspace 5)"
    )
    to_physical = reload.replace("%5:sreg_64", "$sgpr4_sgpr5")
    body = [stored, reload, _read(80, "%5.sub1:sreg_64"), *_END]
    verdict = allocation.check_dump(_dump(("0", "", body)), "k")
    assert verdict.status == allocation.OK
    assert dict(verdict.read_lanes) == {"%stack.4": (1,)}
    # Reloaded into a physical register: the reload is the read.
    verdict = allocation.check_dump(_dump(("0", "", [stored, to_physical, *_END])), "k")
    assert verdict.status == allocation.OK
    assert dict(verdict.read_lanes) == {"%stack.4": (0, 1)}
    verdict = allocation.check_dump(_dump(("0", "", [to_physical, *_END])), "k")
    assert verdict.lost_lanes() == {"%stack.4": [0, 1]}


def test_a_vector_spill_is_not_judged():
    text = _dump(
        (
            "0",
            "",
            [
                "16B\t  undef %5.sub0:vreg_128 = V_MOV_B32_e32 0, implicit $exec",
                (
                    "  SI_SPILL_V128_SAVE %5:vreg_128, %stack.0, $sgpr32, 0, implicit $exec :: "
                    "(store (s128) into %stack.0, align 4, addrspace 5)"
                ),
                (
                    "32B\t  %6:vreg_128 = SI_SPILL_V128_RESTORE %stack.0, $sgpr32, 0, implicit "
                    "$exec :: (load (s128) from %stack.0, align 4, addrspace 5)"
                ),
                (
                    "48B\t  %7:vgpr_32 = V_ADD_U32_e32 %6.sub3:vreg_128, %6.sub0:vreg_128, "
                    "implicit $exec"
                ),
                *_END,
            ],
        )
    )
    verdict = allocation.check_dump(text, "k")
    assert verdict.status == allocation.OK and verdict.slots == ()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", "printed no machine code"),
        ("LLVM ERROR: something else\n", "printed no machine code"),
        (
            _dump(("0", "", [*_LOAD_TUPLE, _save("%2.sub0_hi32:sgpr_256"), *_END])),
            "a sub-register index it does not know",
        ),
        (
            _dump(
                (
                    "0",
                    "",
                    [
                        *_LOAD_TUPLE,
                        "40B\t  SI_SPILL_S256_TO_ELSEWHERE %2:sgpr_256, %stack.0",
                        *_END,
                    ],
                )
            ),
            "a scalar spill instruction it does not know",
        ),
        (
            # A spill the block structure does not hold: counted, not parsed.
            _dump(("0", "", [*_LOAD_TUPLE, *_END])).replace(
                "Function Live Ins", _save("%2:sgpr_256") + "\nFunction Live Ins"
            ),
            "names 1 scalar spill instructions, of which the parser read 0",
        ),
        (
            _dump(("0", "%bb.7(0x80000000)", [*_LOAD_TUPLE, "48B\t  S_BRANCH %bb.7"])),
            "branches to an unprinted block",
        ),
    ],
)
def test_a_dump_the_parser_does_not_account_for_is_not_checkable(text, expected):
    verdict = allocation.check_dump(text, "k")
    assert verdict.status == allocation.NOT_CHECKABLE
    assert expected in verdict.why


def test_the_dump_judged_is_the_one_with_the_scalar_spills():
    """The compiler prints one dump per allocator run; in the later ones the
    scalar registers are physical and their spills are gone."""
    physical = _dump(("0", "", ["16B\t  renamable $sgpr4 = S_MOV_B32 0", *_END]))
    text = physical + _sibling_split([4]) + physical
    assert allocation.check_dump(text, "k").lost_lanes() == {"%stack.0": [4]}
    assert allocation.check_dump(physical, "k").status == allocation.OK
    other = allocation.check_dump(_sibling_split([4]), "another_kernel")
    assert other.status == allocation.NOT_CHECKABLE
    two = _sibling_split([4]) + _dump(("0", "", _END), name="second")
    assert "2 functions" in allocation.check_dump(two).why
    assert allocation.check_dump(two, "second").status == allocation.OK


def _reloaded(reads: list[str], store: str | None = None) -> str:
    """A tuple stored whole in one block and reloaded in the next, where
    ``reads`` are read."""
    return _dump(
        (
            "0",
            "%bb.1(0x80000000)",
            [*_LOAD_TUPLE, store or _save("%2:sgpr_256"), "48B\t  S_BRANCH %bb.1"],
        ),
        (
            "1",
            "",
            [
                _restore(1016, "%3:sgpr_256"),
                *[_read(1032 + 16 * n, r) for n, r in enumerate(reads)],
                *_END,
            ],
        ),
    )


def test_the_planted_faults_are_what_the_check_reports():
    good = _reloaded(["%3.sub4:sgpr_256", "%3.sub6:sgpr_256"])
    assert allocation.check_dump(good, "k").status == allocation.OK
    removed = allocation.check_dump(
        allocation.plant_removed_stores(good, "%stack.0"), "k"
    )
    assert removed.lost_lanes() == {"%stack.0": [4, 6]}
    narrowed = allocation.check_dump(
        allocation.plant_narrowed_stores(good, "%stack.0", 4), "k"
    )
    assert narrowed.lost_lanes() == {"%stack.0": [6]}
    assert allocation.plant_removed_stores(good, "%stack.9") == good


def test_faults_are_planted_into_the_slot_read_in_the_most_lanes():
    """The narrowed store keeps a lane nothing reads where there is one, so
    every read lane is lost; a register printed with its type is rewritten
    as any other."""
    typed = _save("%2:sgpr_256(p4)")
    text = _reloaded(["%3.sub4:sgpr_256", "%3.sub6:sgpr_256"], typed)
    verdict = allocation.check_dump(text, "k")
    assert allocation.probe_slot(verdict) == "%stack.0"
    probe = allocation.plant_faults(text, verdict, "k")
    assert (probe["slot"], probe["lanes"], probe["read"], probe["keep"]) == (
        "%stack.0",
        8,
        [4, 6],
        0,
    )
    assert [(p["kind"], p["expected"], p["reported"]) for p in probe["plants"]] == [
        ("removed", {"%stack.0": [4, 6]}, True),
        ("narrowed", {"%stack.0": [4, 6]}, True),
    ]
    # Every lane read: the kept one is the first, and the others are lost.
    every = [f"%3.sub{n}:sgpr_256" for n in range(8)]
    text = _reloaded(every)
    probe = allocation.plant_faults(text, allocation.check_dump(text, "k"), "k")
    assert probe["keep"] == 0
    assert probe["plants"][1]["expected"] == {"%stack.0": [1, 2, 3, 4, 5, 6, 7]}
    assert all(p["reported"] for p in probe["plants"])


def test_a_kernel_the_compiler_already_miscompiles_keeps_its_lost_lanes_when_planted():
    text = _sibling_split([2, 4, 5, 6])
    verdict = allocation.check_dump(text, "k")
    probe = allocation.plant_faults(text, verdict, "k")
    assert probe["slot"] == "%stack.0" and probe["read"] == [2, 4, 5, 6, 7]
    removed, narrowed = probe["plants"]
    assert removed["expected"] == {"%stack.0": [2, 4, 5, 6, 7]} and removed["reported"]
    assert probe["keep"] == 0 and narrowed["reported"]
    assert narrowed["expected"] == {"%stack.0": [2, 4, 5, 6, 7]}


def test_what_is_no_slot_to_plant_into():
    """One lane, a slot nothing reads back, and a slot stored from a
    physical register (the planter rewrites virtual registers only)."""
    unread = _reloaded([])
    assert allocation.probe_slot(allocation.check_dump(unread, "k")) is None
    assert allocation.plant_faults(unread, allocation.check_dump(unread, "k")) is None
    one_lane = _dump(
        (
            "0",
            "",
            [
                "16B\t  %5:sreg_32 = S_MOV_B32 7",
                (
                    "  SI_SPILL_S32_SAVE %5:sreg_32, %stack.1, implicit $exec, implicit "
                    "$sgpr32 :: (store (s32) into %stack.1, addrspace 5)"
                ),
                (
                    "32B\t  %6:sreg_32 = SI_SPILL_S32_RESTORE %stack.1, implicit $exec, "
                    "implicit $sgpr32 :: (load (s32) from %stack.1, addrspace 5)"
                ),
                _read(48, "%6:sreg_32"),
                *_END,
            ],
        )
    )
    verdict = allocation.check_dump(one_lane, "k")
    assert verdict.status == allocation.OK and dict(verdict.slot_lanes) == {
        "%stack.1": 1
    }
    assert allocation.probe_slot(verdict) is None
    physical = _dump(
        (
            "0",
            "",
            [
                (
                    "32B\t  SI_SPILL_S64_SAVE $sgpr2_sgpr3, %stack.4, implicit $exec, "
                    "implicit $sgpr32 :: (store (s64) into %stack.4, addrspace 5)"
                ),
                (
                    "64B\t  %5:sreg_64 = SI_SPILL_S64_RESTORE %stack.4, implicit $exec, "
                    "implicit $sgpr32 :: (load (s64) from %stack.4, align 4, addrspace 5)"
                ),
                _read(80, "%5.sub1:sreg_64"),
                *_END,
            ],
        )
    )
    verdict = allocation.check_dump(physical, "k")
    assert dict(verdict.stores) == {"%stack.4": (0, 1)}
    assert allocation.probe_slot(verdict) is None


def test_only_scalar_spills_may_name_a_scalar_spill_slot():
    """The dump lists its frame objects; the ones of stack id 1 are scalar
    spill slots. An instruction on one of them that is not a scalar spill the
    parser reads (a renamed one, say) makes the dump one it does not
    understand, not a clean one; a listed slot nothing names is no concern."""
    frame = "Frame Objects:\n  fi#0: id=1 size=32, align=4, at location [SP]\n"
    good = _reloaded(["%3.sub4:sgpr_256"]).replace(
        "Function Live Ins", frame + "Function Live Ins"
    )
    verdict = allocation.check_dump(good, "k")
    assert verdict.status == allocation.OK
    assert dict(verdict.slot_lanes) == {"%stack.0": 8}
    renamed = good.replace("SI_SPILL_S256_SAVE", "SI_STORE_SCALARS").replace(
        "SI_SPILL_S256_RESTORE", "SI_LOAD_SCALARS"
    )
    verdict = allocation.check_dump(renamed, "k")
    assert verdict.status == allocation.NOT_CHECKABLE
    assert (
        "does not know on the scalar spill slot %stack.0: SI_STORE_SCALARS"
        in verdict.why
    )
    # Without the listing the same text cannot be told from a clean kernel.
    assert (
        allocation.check_dump(renamed.replace(frame, ""), "k").status == allocation.OK
    )
    given_up = good.replace("fi#0: id=1 size=32", "fi#5: id=1 size=32")
    assert allocation.check_dump(given_up, "k").status == allocation.OK


# ---------------------------------------------------------------------------
# Which compilers the check is trusted on
# ---------------------------------------------------------------------------


def test_a_compiler_is_validated_by_its_exact_build_only(tmp_path):
    doc = {
        "schema": allocation.VALIDATED_SCHEMA,
        "compilers": {"llvm24-22f991168c27": {"outcome": "validated"}},
    }
    same = {"llvm_major": 24, "llvm_commit": "22f991168c27" + "0" * 28}
    other = {"llvm_major": 24, "llvm_commit": "ab" * 20}
    assert allocation.validated_for(same, doc) == {"outcome": "validated"}
    assert allocation.validated_for(other, doc) is None
    assert allocation.validated_for(None, doc) is None
    message = allocation.not_validated_message(other)
    assert "llvm24-abababababab" in message and "alloc-check --validate" in message
    bad = tmp_path / "v.json"
    bad.write_text(json.dumps({"schema": "x"}))
    with pytest.raises(ValueError, match="schema"):
        allocation.load_validated(bad)
    assert allocation.load_validated(tmp_path / "none.json")["compilers"] == {}


def test_a_build_with_budgets_and_no_validation_fails_and_an_unknown_one_skips():
    build = {"llvm_major": 24, "llvm_commit": "ab" * 20}
    exact = {"compilers": {"llvm24-abababababab": {}}}
    other = {"compilers": {"llvm24-cdcdcdcdcdcd": {}}}
    _require_validated(build, exact, exact)
    _require_validated(build, other, exact)
    with pytest.raises(pytest.skip.Exception, match="waits for build-variant"):
        _require_validated(build, other, other)
    # Budgets of the exact build, or of every build of its major.
    for budgets in (exact, {"compilers": {"llvm24": {}}}):
        with pytest.raises(pytest.fail.Exception, match="alloc-check --validate"):
            _require_validated(build, budgets, other)


def test_a_cannot_build_entry_excuses_a_compile_failure_only(monkeypatch):
    ref = collect.InstanceRef("i", "label", "gfx950", "fwd", "a", "fp16", "llvm24")
    listed = rules.CompilerBudgets("k", known=True, cannot_build={"i": "too new"})
    unlisted = rules.CompilerBudgets("k", known=True)
    older = {"llvm24": True}
    monkeypatch.setattr(collect, "_compiler_cannot_build", lambda f: older[f])
    uncompiled = _kernel("k", status="not_checkable", stage="compile", why="x")
    failed = _instance(uncompiled)
    assert _known_cannot_build(ref, failed, listed) == "too new"
    assert _known_cannot_build(ref, failed, unlisted) is None
    # It builds: the entry is stale, and says so instead of hiding the instance.
    for built in (
        _instance(_kernel("k")),
        _instance(_kernel("k", status="miscompiled")),
        _instance(_kernel("k", status="not_checkable", stage="dump", why="x")),
    ):
        with pytest.raises(pytest.fail.Exception, match="a stale entry"):
            _known_cannot_build(ref, built, listed)
        assert _known_cannot_build(ref, built, unlisted) is None
    # Not the compiler's failure alone, so not excused: a miscompiled kernel
    # beside it, IR that does not build, a compiler new enough for the IR.
    beside = _instance(uncompiled, _kernel("k2", status="miscompiled"))
    assert _known_cannot_build(ref, beside, listed) is None
    no_ir = {"status": "not_checkable", "stage": "build", "why": "x", "kernels": []}
    assert _known_cannot_build(ref, no_ir, listed) is None
    older["llvm24"] = False
    assert _known_cannot_build(ref, failed, listed) is None


def test_the_validated_file_names_compiler_builds_and_fixtures():
    doc = allocation.load_validated()
    for key, entry in doc["compilers"].items():
        assert key.startswith("llvm") and len(key.split("-")[1]) == 12, key
        assert entry["outcome"] in (allocation.VALIDATED, allocation.NOTHING_TO_CHECK)
        assert (entry["probes"] > 0) == (entry["outcome"] == allocation.VALIDATED)
        assert len(entry["probe_instances"]) <= allocation.RECORDED_PROBES
        assert entry["evidence"].strip()
        for fixture, lost in entry.get("miscompiles", {}).items():
            assert (allocation.FIXTURE_DIR / fixture).is_file(), fixture
            assert lost and all(lanes for lanes in lost.values())


def _kernel(
    name: str, *, tuple_slots: int = 0, plants=None, status="ok", **more
) -> dict:
    kernel = {
        "status": status,
        "kernel_name": name,
        "scalar_slots": tuple_slots,
        "tuple_slots": tuple_slots,
        **more,
    }
    if plants is not None:
        kernel["probe"] = {
            "slot": "%stack.0",
            "plants": [
                {
                    "kind": kind,
                    "expected": {"%stack.0": [1]},
                    "found": found,
                    "reported": ok,
                }
                for kind, found, ok in plants
            ],
        }
    return kernel


_BOTH_REPORTED = [
    ("removed", {"%stack.0": [1]}, True),
    ("narrowed", {"%stack.0": [1]}, True),
]


def _validate_on(monkeypatch, records: dict, **kwargs) -> allocation.Validation:
    """:func:`allocation.validate` over fabricated instance records."""
    monkeypatch.setattr(
        collect,
        "compiler_identity",
        lambda: {"llvm_major": 99, "llvm_commit": "c" * 40},
    )
    monkeypatch.setattr(allocation, "run", lambda ids, **_: records)
    monkeypatch.setattr(collect, "all_instances", list)
    return allocation.validate(None, ids=None, **kwargs)


def _instance(*kernels: dict) -> dict:
    statuses = {k["status"] for k in kernels}
    worst = next(
        s for s in ("miscompiled", "not_checkable", "ok") if s in statuses or s == "ok"
    )
    return {"status": worst, "kernels": list(kernels)}


def test_validation_passes_when_every_planted_fault_is_reported(monkeypatch):
    records = {
        "a": _instance(_kernel("ka", tuple_slots=2, plants=_BOTH_REPORTED)),
        "b": _instance(_kernel("kb"), _kernel("kb2", tuple_slots=1)),
        "c": _instance(_kernel("kc", tuple_slots=1, plants=_BOTH_REPORTED)),
    }
    result = _validate_on(monkeypatch, records)
    assert result.outcome == allocation.VALIDATED and result.passed
    assert (result.kernels, result.tuple_kernels) == (4, 3)
    assert result.probes == [("a", "ka"), ("c", "kc")]
    assert "4 faults planted into the dumps of 2 kernels: 4 reported" in "\n".join(
        result.lines
    )


def test_a_compiler_that_spills_no_scalar_tuple_has_nothing_to_check(monkeypatch):
    records = {"a": _instance(_kernel("ka")), "b": _instance(_kernel("kb"))}
    result = _validate_on(monkeypatch, records)
    assert result.outcome == allocation.NOTHING_TO_CHECK and result.passed
    assert result.probes == []
    assert (
        "nothing to check on this compiler: no scalar tuple is spilled"
        in result.lines[-1]
    )


@pytest.mark.parametrize(
    "bad, expected",
    [
        (
            _kernel(
                "kx",
                tuple_slots=1,
                plants=[*_BOTH_REPORTED[:1], ("narrowed", {}, False)],
            ),
            "1 x a planted fault not reported; first: x (kx): %stack.0 narrowed",
        ),
        (
            _kernel(
                "kx", status="not_checkable", stage="dump", why="a spill it cannot read"
            ),
            "1 x a dump the check does not account for; first: x (kx): a spill",
        ),
        (
            {
                **_kernel("kx", tuple_slots=1),
                "probe": {
                    "slot": "%stack.0",
                    "plants": [],
                    "unplantable": "0 of the 1 stores",
                },
            },
            "1 x a planted fault not reported; first: x (kx): 0 of the 1 stores",
        ),
    ],
)
def test_validation_fails_on_an_unreported_fault_or_an_unread_dump(
    monkeypatch, bad, expected
):
    records = {
        "a": _instance(_kernel("ka", tuple_slots=1, plants=_BOTH_REPORTED)),
        "x": _instance(bad),
    }
    result = _validate_on(monkeypatch, records)
    assert result.outcome == allocation.FAILED and not result.passed
    assert any(expected in line for line in result.lines), result.lines


def test_a_kernel_that_does_not_compile_or_is_miscompiled_does_not_fail_the_validation(
    monkeypatch,
):
    """Neither says the check misreads a dump: one is the compiler's limit,
    the other is the check's finding."""
    lost = [{"slot": "%stack.7", "lanes": [2], "reads": 1, "first_read": "x"}]
    records = {
        "a": _instance(_kernel("ka", tuple_slots=1, plants=_BOTH_REPORTED)),
        "old": _instance(
            _kernel("ko", status="not_checkable", stage="compile", why="x")
        ),
        "wrong": _instance(
            _kernel("kw", status="miscompiled", tuple_slots=1, lost=lost)
        ),
    }
    result = _validate_on(monkeypatch, records)
    assert result.outcome == allocation.VALIDATED
    assert result.miscompiled_instances == ["wrong"]
    text = "\n".join(result.lines)
    assert "1 do not compile here" in text and "FINDING: 1 catalog instance" in text


def test_a_fixture_recorded_as_miscompiled_must_be_reported_with_its_lanes(monkeypatch):
    records = {"a": _instance(_kernel("ka", tuple_slots=1, plants=_BOTH_REPORTED))}
    monkeypatch.setattr(
        allocation,
        "check_fixture",
        lambda name: (allocation.MISCOMPILED, {"%stack.2": [0, 1]}, "why"),
    )
    monkeypatch.setattr(
        collect,
        "compiler_identity",
        lambda: {"llvm_major": 99, "llvm_commit": "c" * 40},
    )
    monkeypatch.setattr(allocation, "run", lambda ids, **_: records)
    monkeypatch.setattr(collect, "all_instances", list)
    same = allocation.validate({"miscompiles": {"f.ll": {"%stack.2": [0, 1]}}})
    assert same.outcome == allocation.VALIDATED
    assert same.miscompiles == {"f.ll": {"%stack.2": [0, 1]}}
    moved = allocation.validate({"miscompiles": {"f.ll": {"%stack.2": [3]}}})
    assert moved.outcome == allocation.FAILED
    new = allocation.validate(None, miscompiled=["somewhere/g.ll"])
    assert new.miscompiles == {"g.ll": {"%stack.2": [0, 1]}}
    monkeypatch.setattr(
        allocation, "check_fixture", lambda name: (allocation.OK, {}, "")
    )
    clean = allocation.validate({"miscompiles": {"f.ll": {"%stack.2": [0, 1]}}})
    assert clean.outcome == allocation.FAILED
    assert "the fixture f.ll should be miscompiled" in "\n".join(clean.lines)


def test_only_a_validation_that_passed_is_recorded(tmp_path):
    path = tmp_path / "v.json"
    failed = allocation.Validation("llvm99-000000000000", allocation.FAILED, ["FAIL"])
    with pytest.raises(ValueError):
        allocation.record_validation(failed, "x", path)
    assert not path.exists()
    probes = [(f"i{n:02d}", f"k{n}") for n in range(30)]
    passed = allocation.Validation(
        "llvm99-000000000000",
        allocation.VALIDATED,
        [],
        kernels=40,
        tuple_kernels=31,
        probes=probes,
        miscompiles={"f.ll": {"%stack.7": [2, 4, 5]}},
    )
    allocation.record_validation(passed, "measured", path)
    entry = allocation.load_validated(path)["compilers"]["llvm99-000000000000"]
    kept = entry.pop("probe_instances")
    assert entry == {
        "outcome": "validated",
        "kernels": 40,
        "tuple_kernels": 31,
        "probes": 30,
        "miscompiles": {"f.ll": {"%stack.7": [2, 4, 5]}},
        "evidence": "measured",
    }
    # Spread over the catalog, in order, not its first family.
    assert len(kept) == allocation.RECORDED_PROBES and kept == sorted(kept)
    assert kept[0] == "i00" and kept[-1] > "i25"
    nothing = allocation.Validation(
        "llvm98-000000000000", allocation.NOTHING_TO_CHECK, []
    )
    allocation.record_validation(nothing, "no tuple spilled", path)
    doc = allocation.load_validated(path)["compilers"]
    assert doc["llvm98-000000000000"]["probe_instances"] == []
    assert list(doc) == ["llvm98-000000000000", "llvm99-000000000000"]


def test_a_recorded_build_is_validated_again_on_its_probe_instances(monkeypatch):
    calls = []

    def fake(recorded, *, ids=None, workers=None, **_):
        calls.append(ids)
        outcome = (
            allocation.VALIDATED if ids is None or "live" in ids else "nothing_to_check"
        )
        return allocation.Validation("k", outcome, [])

    monkeypatch.setattr(allocation, "validate", fake)
    monkeypatch.setattr(allocation, "_catalog_ids", lambda: frozenset({"live", "dull"}))
    recorded = {"outcome": "validated", "probe_instances": ["gone", "live"]}
    assert allocation.revalidate(recorded).outcome == allocation.VALIDATED
    assert calls == [["live"]]
    # The kept instances no longer spill a tuple: every instance is tried.
    calls.clear()
    recorded = {"outcome": "validated", "probe_instances": ["dull", "gone"]}
    assert allocation.revalidate(recorded).outcome == allocation.VALIDATED
    assert calls == [["dull"], None]
    calls.clear()
    nothing = {"outcome": "nothing_to_check", "probe_instances": []}
    allocation.revalidate(nothing)
    assert calls == [[]]


@pytest.mark.parametrize(
    "statuses, validated, expected",
    [
        (["ok", "ok"], True, 0),
        (["ok", "miscompiled"], True, 1),
        (["miscompiled", "not_checkable"], False, 1),
        (["ok", "not_checkable"], True, 2),
        (["ok"], False, 2),  # no verdict from a compiler it is not validated on
        ([], True, 0),
    ],
)
def test_the_command_exits_by_the_worst_status_and_the_validation(
    statuses, validated, expected
):
    assert cli.alloc_exit_code(statuses, validated) == expected


def test_the_command_lists_what_is_not_ok():
    report = {
        "counts": {
            "instances": 2,
            "kernels": 3,
            "ok": 1,
            "miscompiled": 1,
            "not_checkable": 0,
        },
        "instances": {
            "a": {"status": "ok", "kernels": []},
            "b": {
                "status": "miscompiled",
                "why": "k: %stack.7 is reloaded",
                "kernels": [],
            },
        },
    }
    lines = cli._alloc_lines(report)
    assert lines[0].startswith("miscompiled") and "b: k: %stack.7" in lines[0]
    assert lines[-1].endswith(
        "2 instances, 3 kernels: 1 ok, 1 miscompiled, 0 not checkable"
    )
    assert len(lines) == 2
    report["tuple_kernels"] = {"gfx1250": 0, "gfx950": 66}
    spilled = cli._alloc_lines(report)[1]
    assert spilled.endswith(
        "kernels that spill a scalar tuple: gfx1250 none (nothing to check there), "
        "gfx950 66"
    )


def test_the_report_counts_the_kernels_that_spill_a_scalar_tuple_per_arch(monkeypatch):
    monkeypatch.setattr(
        collect,
        "compiler_identity",
        lambda: {"llvm_major": 99, "llvm_commit": "c" * 40},
    )
    refs = [
        collect.InstanceRef(i, i, arch, "fwd", "a", "fp16", "llvm24")
        for i, arch in (("x", "gfx950"), ("y", "gfx950"), ("z", "gfx1250"))
    ]
    records = {
        "x": _instance(_kernel("kx", tuple_slots=2), _kernel("kx2")),
        "y": _instance(_kernel("ky", tuple_slots=1)),
        "z": _instance(_kernel("kz")),
    }
    report = allocation.make_report(refs, records)
    assert report["tuple_kernels"] == {"gfx1250": 0, "gfx950": 2}
    assert report["counts"]["kernels"] == 4 and report["validated"] is False


# ---------------------------------------------------------------------------
# The check itself, on the loaded compiler
# ---------------------------------------------------------------------------


def _fixture_dump() -> allocation.Dump:
    require_comgr_target("gfx950")
    dump = allocation.machine_code_dump(
        allocation.FIXTURE_PATH.read_text(encoding="utf-8"),
        allocation.FIXTURE_ISA,
        ["-O3"],
    )
    if dump.error:
        skip_until(
            BUILD_VARIANT, reason=f"the fixture gives no dump here: {dump.error}"
        )
    return dump


def test_the_dump_compile_builds_the_code_object_the_product_compile_builds():
    """The check judges a second compile; its code object is the product's."""
    from rocke.runtime.comgr import build_hsaco_from_llvm_ir

    _loaded_compiler()
    dump = _fixture_dump()
    hsaco, _ = build_hsaco_from_llvm_ir(
        allocation.FIXTURE_PATH.read_text(encoding="utf-8"),
        isa=allocation.FIXTURE_ISA,
        options=["-O3"],
    )
    assert hashlib.sha256(bytes(hsaco)).hexdigest() == dump.code_sha256
    assert allocation.check_dump(dump.text).status != allocation.NOT_CHECKABLE


def test_a_recorded_compiler_reproduces_its_validation(validated_compiler):
    """Under a compiler the check is recorded as validated on: the faults
    planted into the dumps of its probe instances are reported, and each
    fixture it is recorded to miscompile is reported with its lanes. A change
    to the parser that breaks either fails here."""
    require_comgr_target("gfx950")
    result = allocation.revalidate(allocation.validated_for(validated_compiler))
    assert result.passed, "\n".join(result.lines)
