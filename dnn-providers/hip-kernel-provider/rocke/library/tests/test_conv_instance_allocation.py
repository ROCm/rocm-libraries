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
validates a build. An instance the loaded compiler is recorded as unable to
build skips as it does in the health check.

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


@pytest.fixture(scope="module")
def validated_compiler() -> dict:
    """The loaded compiler, when the check is validated on it; a skip that
    waits for the build-variant lane otherwise."""
    compiler = _loaded_compiler()
    if allocation.validated_for(compiler) is None:
        skip_until(BUILD_VARIANT, reason=allocation.not_validated_message(compiler))
    return compiler


@pytest.fixture(scope="module")
def cannot_build(validated_compiler) -> dict:
    """The instances the health budgets record this compiler cannot build."""
    return dict(
        rules.budgets_for(rules.load_budgets(), validated_compiler).cannot_build
    )


@pytest.mark.parametrize("ref", _SELECTED, ids=[r.id for r in _SELECTED])
def test_instance_reloads_what_it_stored(ref: collect.InstanceRef, cannot_build):
    require_comgr_target(ref.arch)
    if ref.id in cannot_build:
        skip_until(
            BUILD_VARIANT,
            reason=f"the loaded compiler cannot build {ref.id}, as recorded in "
            f"conv_instance_health_budgets.json: {cannot_build[ref.id]}",
        )
    record = allocation.check_instance(ref.id)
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


def test_the_planted_faults_are_what_the_check_reports():
    good = _dump(
        (
            "0",
            "%bb.1(0x80000000)",
            [*_LOAD_TUPLE, _save("%2:sgpr_256"), "48B\t  S_BRANCH %bb.1"],
        ),
        (
            "1",
            "",
            [
                _restore(1016, "%3:sgpr_256"),
                _read(1032, "%3.sub4:sgpr_256"),
                _read(1048, "%3.sub6:sgpr_256"),
                *_END,
            ],
        ),
    )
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


def test_a_compiler_is_validated_by_its_exact_build_only(tmp_path):
    doc = {
        "schema": allocation.VALIDATED_SCHEMA,
        "compilers": {"llvm24-22f991168c27": {"fixture": "miscompiled"}},
    }
    same = {"llvm_major": 24, "llvm_commit": "22f991168c27" + "0" * 28}
    other = {"llvm_major": 24, "llvm_commit": "ab" * 20}
    assert allocation.validated_for(same, doc) == {"fixture": "miscompiled"}
    assert allocation.validated_for(other, doc) is None
    assert allocation.validated_for(None, doc) is None
    message = allocation.not_validated_message(other)
    assert "llvm24-abababababab" in message and "alloc-check --validate" in message
    bad = tmp_path / "v.json"
    bad.write_text(json.dumps({"schema": "x"}))
    with pytest.raises(ValueError, match="schema"):
        allocation.load_validated(bad)
    assert allocation.load_validated(tmp_path / "none.json")["compilers"] == {}


def test_the_validated_file_names_compiler_builds():
    doc = allocation.load_validated()
    for key, entry in doc["compilers"].items():
        assert key.startswith("llvm") and len(key.split("-")[1]) == 12, key
        assert entry["fixture"] in (allocation.OK, allocation.MISCOMPILED)
        assert bool(entry.get("fixture_lost")) == (
            entry["fixture"] == allocation.MISCOMPILED
        )
        assert entry["evidence"].strip()


def test_only_a_validation_that_passed_is_recorded(tmp_path):
    path = tmp_path / "v.json"
    failed = allocation.Validation("llvm99-000000000000", False, ["FAIL"])
    with pytest.raises(ValueError):
        allocation.record_validation(failed, "x", path)
    assert not path.exists()
    passed = allocation.Validation(
        "llvm99-000000000000", True, [], allocation.MISCOMPILED, {"%stack.7": [2, 4, 5]}
    )
    allocation.record_validation(passed, "measured", path)
    entry = allocation.load_validated(path)["compilers"]["llvm99-000000000000"]
    assert entry == {
        "fixture": "miscompiled",
        "fixture_lost": {"%stack.7": [2, 4, 5]},
        "evidence": "measured",
    }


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
    """Under a compiler the check is recorded as validated on, the fixture
    gives the recorded verdict and both planted faults are reported: a change
    to the parser that breaks either fails here."""
    require_comgr_target("gfx950")
    result = allocation.validate(allocation.validated_for(validated_compiler))
    assert result.passed, "\n".join(result.lines)
