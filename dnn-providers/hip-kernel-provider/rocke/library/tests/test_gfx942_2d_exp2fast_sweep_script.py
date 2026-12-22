# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx942 2D ``use_exp2_fast`` sweep script builds its arms on the shipped tree.

``exp2_fast_2d_ab.py`` regenerates ``_GFX942_2D_EXP2_FAST_BODIES``. The factory now
turns the knob on by default for the adopted bodies, so the script has to build both
of its arms explicitly and read a shape's body from the knob-off spec; a script that
took the factory spec as the knob-off arm would stop at its first adopted shape. This
host-only test runs the script's shape lists and arm construction (no GPU, no
compile) so that cannot go unnoticed.
"""

from __future__ import annotations

import dataclasses
import importlib
import json

import kernels.common.attention_unified as au
import pytest

_ARCH = "gfx942"


@pytest.fixture(scope="module")
def sweep():
    # A measurement harness: it lives in ``benchmarks`` and is imported like the other
    # benchmark modules.
    return importlib.import_module(
        "benchmarks.gfx942.attention.prefill.exp2_fast_2d_ab"
    )


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)


@pytest.fixture(scope="module")
def lists(sweep):
    # The script pins the resolved arch itself; the context restores it afterwards.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)
        return {name: sweep.build_shapes(name)[0] for name in sweep.SHAPE_LISTS}


def test_every_shape_gets_a_knob_off_and_a_knob_on_arm(sweep, lists):
    for name, shapes in lists.items():
        assert shapes, name
        for sh in shapes:
            problem = sweep.make_problem(au, sh, sweep.NUM_CUS_EXPECTED)
            arm_a, arm_b = sweep.arm_specs(au, problem)
            assert not arm_a.use_exp2_fast and arm_b.use_exp2_fast, sh["id"]
            # The boundary-tile-mask default is a separate knob and is held equal in
            # both arms, so the arms' names differ by the e2f token alone.
            assert (
                dataclasses.replace(arm_b, use_exp2_fast=False).kernel_name()
                == arm_a.kernel_name()
            ), sh["id"]
            assert arm_b.kernel_name() != arm_a.kernel_name(), sh["id"]
            # The cohort comes from the knob-off arm, so an adopted body and its
            # unadopted group sizes land in one cohort.
            assert "e2f" not in sh["body"].split("_"), sh["id"]
            assert "e2f" not in sh["kernel"].split("_"), sh["id"]
            assert sh["kernel"] == arm_a.kernel_name(), sh["id"]
            assert au._gfx942_2d_spec_body(arm_a) == au._gfx942_2d_body(
                problem, _ARCH
            ), sh["id"]


def test_the_extra2_list_is_the_bf16_head_size_128_refinement(sweep, lists):
    shapes = lists["extra2"]
    assert len(shapes) == len(sweep._EXTRA2)
    assert {(sh["dtype"], sh["d"]) for sh in shapes} == {("bf16", 128)}
    assert {sh["bs"] for sh in shapes} == {16, 64}


def _parse(sweep, *argv):
    return sweep.build_parser().parse_args(list(argv))


def test_the_lists_reach_every_adopted_body(sweep, lists):
    """The union of the lists is what the table was decided over: every adopted body
    has a shape that the documented ``run`` (its default ``--stages``) times, so a
    regeneration re-measures all of them."""
    stages = _parse(
        sweep, "run", "--shapes", "s", "--cache", "c", "--out", "o", "--attempt", "0"
    ).stages
    reached = {
        au._gfx942_2d_body(sweep.make_problem(au, sh, sweep.NUM_CUS_EXPECTED), _ARCH)
        for shapes in lists.values()
        for sh in shapes
        if sh["stage"] in stages
    }
    assert set(au._GFX942_2D_EXP2_FAST_BODIES) <= reached


# ---------------------------------------------------------------------------
# The adoption rule, clause by clause, on small fixtures
# ---------------------------------------------------------------------------
_COMPILER = {
    "llvm_version": [24, 0, 0],
    "source": "test",
    "requested_comgr": None,
    "comgr_path": "/ci/lib/libamd_comgr.so",
    "query_library_path": None,
}


def _row(sid, ratio=1.05, lo=1.02, hi=1.08, ctrl=1.0, gate_ok=True, bit_eq=True):
    return {
        "id": sid,
        "ratio": ratio,
        "lo": lo,
        "hi": hi,
        "ctrl": ctrl,
        "gate_ok": gate_ok,
        "bit_eq": bit_eq,
        "att_ratio": {0: ratio, 1: ratio},
    }


def _rows(n, **kw):
    return [_row(f"s{i}", **kw) for i in range(n)]


def test_a_body_ahead_in_every_clause_flips(sweep):
    verdict = sweep.body_verdict(_rows(4), None)
    assert verdict["verdict"] == "win" and verdict["flips"]
    assert verdict["n_shape_win"] == 4 and verdict["loss_shapes"] == []


def test_a_body_needs_four_shapes(sweep):
    verdict = sweep.body_verdict(_rows(3), None)
    assert verdict["verdict"].startswith("not decided") and not verdict["flips"]


@pytest.mark.parametrize("ctrl", [0.98, 1.02])
def test_the_control_must_agree_within_one_percent(sweep, ctrl):
    verdict = sweep.body_verdict(_rows(4, ctrl=ctrl), None)
    assert verdict["verdict"].startswith("invalid") and not verdict["flips"]
    assert not verdict["control_within_1pct"]


def test_a_failed_numeric_gate_invalidates_the_body(sweep):
    rows = _rows(4)
    rows[2]["gate_ok"] = False
    verdict = sweep.body_verdict(rows, None)
    assert verdict["verdict"].startswith("invalid") and not verdict["flips"]


def test_a_knob_on_output_that_is_not_bitwise_equal_is_rejected(sweep):
    rows = _rows(4)
    rows[0]["bit_eq"] = False
    verdict = sweep.body_verdict(rows, None)
    assert verdict["verdict"].startswith("rejected") and not verdict["flips"]


def test_spill_growth_overrides_a_win(sweep):
    verdict = sweep.body_verdict(_rows(4), "s0: scratch 0 -> 64")
    assert verdict["verdict"].startswith("disqualified") and not verdict["flips"]


def test_a_body_whose_interval_straddles_one_is_neutral(sweep):
    ratios = [0.99, 1.01, 0.99, 1.01]
    rows = [_row(f"s{i}", ratio=r, lo=0.98, hi=1.02) for i, r in enumerate(ratios)]
    verdict = sweep.body_verdict(rows, None)
    assert verdict["verdict"] == "neutral" and not verdict["flips"]


def test_a_body_behind_is_a_loss(sweep):
    verdict = sweep.body_verdict(_rows(4, ratio=0.95, lo=0.93, hi=0.97), None)
    assert verdict["verdict"] == "loss" and not verdict["flips"]


def test_one_shape_wholly_behind_blocks_the_flip_of_a_winning_body(sweep):
    rows = _rows(8)
    rows[3] = _row("s3", ratio=0.9, lo=0.88, hi=0.95)
    verdict = sweep.body_verdict(rows, None)
    assert verdict["verdict"] == "win" and verdict["loss_shapes"] == ["s3"]
    assert not verdict["flips"]


@pytest.mark.parametrize(
    "ratios, expected",
    [
        # three group sizes, every one ahead: every group size
        ({1: [1.1], 4: [1.1], 8: [1.1]}, None),
        # two group sizes, both ahead: those two only
        ({4: [1.1], 8: [1.1]}, [4, 8]),
        # three group sizes, one behind: the two that are ahead
        ({1: [1.1], 4: [0.9], 8: [1.1]}, [1, 8]),
        # a median of exactly 1.0 is not ahead
        ({1: [1.0], 4: [1.1], 8: [1.1]}, [4, 8]),
        # the median of a group's shapes decides, not one shape
        ({1: [1.2, 0.9, 0.95], 4: [1.1], 8: [1.1]}, [4, 8]),
    ],
)
def test_the_group_sizes_a_flipped_body_is_on_at(sweep, ratios, expected):
    assert sweep.adopted_groups(ratios) == expected


def test_paired_ratios_are_base_over_knob_on_and_a_over_a_prime(sweep):
    samples = [
        [0, 0, "A", 2.0],
        [0, 0, "B", 1.0],
        [0, 0, "Ap", 2.0],
        [0, 1, "Ap", 4.0],
        [0, 1, "B", 1.0],
        [0, 1, "A", 1.0],
    ]
    ratio, control = sweep.paired({"samples": samples})
    assert ratio == pytest.approx([2.0, 2.0])
    assert control == pytest.approx([1.0, 0.25])


def _isa_row(scratch_on=0, **raw_on):
    def res(scratch, raw):
        return {"scratch": scratch, "raw": raw}

    return {"A": {"res": res(0, {})}, "B": {"res": res(scratch_on, raw_on)}}


_BODIES = {
    "s1": {"body_fine": "b64|x", "body": "x"},
    "s2": {"body_fine": "b16|x", "body": "x"},
}


@pytest.mark.parametrize(
    "grown",
    [
        {"scratch_on": 64},
        {"vgpr_spill_count": 2},
    ],
)
def test_spill_growth_disqualifies_the_fine_body_of_the_shape(sweep, grown):
    isa = {"s1": _isa_row(**grown), "s2": _isa_row()}
    disq = sweep.spill_growth(isa, _BODIES)
    assert set(disq["body_fine"]) == {"b64|x"}
    assert set(disq["cohort"]) == {"x"}


def test_sgpr_spill_lanes_alone_do_not_disqualify_a_body(sweep):
    """An SGPR spilled to a VGPR lane costs no scratch memory; the lane register is
    counted in the VGPR total the A/B times include. The rule counts memory spills
    only."""
    disq = sweep.spill_growth({"s1": _isa_row(sgpr_spill_count=3)}, _BODIES)
    assert disq == {"body_fine": {}, "cohort": {}}


def test_isa_files_of_every_list_are_merged(sweep, tmp_path):
    paths = []
    for name, row in (("a", _isa_row()), ("b", _isa_row(vgpr_spill_count=1))):
        p = tmp_path / f"isa_{name}.json"
        p.write_text(json.dumps({"s1" if name == "a" else "s2": row}))
        paths.append(str(p))
    isa = sweep.load_isa(paths)
    assert set(isa) == {"s1", "s2"}
    assert set(sweep.spill_growth(isa, _BODIES)["body_fine"]) == {"b16|x"}


def test_two_isa_files_that_disagree_on_a_shape_are_refused(sweep, tmp_path):
    paths = []
    for name, row in (("a", _isa_row()), ("b", _isa_row(scratch_on=64))):
        p = tmp_path / f"isa_{name}.json"
        p.write_text(json.dumps({"s1": row}))
        paths.append(str(p))
    with pytest.raises(ValueError, match="disagree on shape s1"):
        sweep.load_isa(paths)


def test_every_timed_shape_needs_the_resources_of_both_arms(sweep):
    isa = {"s1": _isa_row(), "s2": _isa_row()}
    sweep.check_isa_coverage(isa, ["s1", "s2"])
    with pytest.raises(ValueError, match="no isa record for timed shapes: s3"):
        sweep.check_isa_coverage(isa, ["s1", "s2", "s3"])
    isa["s2"]["B"]["res"] = None
    with pytest.raises(ValueError, match="without scratch bytes for both arms: s2"):
        sweep.check_isa_coverage(isa, ["s1", "s2"])


def test_analyze_needs_isa_input_and_covers_every_timed_shape(sweep):
    with pytest.raises(SystemExit):
        _parse(sweep, "analyze", "--dir", "d", "--out", "o", "--shapes", "s1")
    attempt = {
        "attempt": 0,
        "compiler": _COMPILER,
        "export_compiler": _COMPILER,
        "shapes": {"s1": {}},
    }
    with pytest.raises(ValueError, match="no isa record for timed shapes: s1"):
        sweep.analyze_results([attempt], _BODIES, {})


def test_attempts_from_different_compilers_are_refused(sweep):
    other = {**_COMPILER, "comgr_path": "/host/lib/libamd_comgr.so"}
    same = {"attempt": 0, "compiler": _COMPILER, "export_compiler": _COMPILER}
    sweep.check_compilers([same, {**same, "attempt": 1}])
    for key in ("compiler", "export_compiler"):
        with pytest.raises(ValueError, match="compiled with"):
            sweep.check_compilers([same, {**same, "attempt": 1, key: other}])
    with pytest.raises(ValueError, match="no compiler is recorded"):
        sweep.check_compilers([{**same, "compiler": None}])


def test_records_that_reuse_an_attempt_number_are_each_checked(sweep):
    """Result directories of different lists (or compilers) both start at attempt 0:
    the second record must not overwrite the first before the compilers are
    compared."""
    other = {**_COMPILER, "comgr_path": "/host/lib/libamd_comgr.so"}
    first = {
        "attempt": 0,
        "compiler": _COMPILER,
        "export_compiler": _COMPILER,
        "source": "results_base/attempt_0.json",
        "shapes": {},
    }
    second = {
        **first,
        "compiler": other,
        "export_compiler": other,
        "source": "results_extra/attempt_0.json",
    }
    assert sweep.record_label(0, first) != sweep.record_label(1, second)
    with pytest.raises(ValueError, match="compiled with"):
        sweep.check_compilers([first, second])
    with pytest.raises(ValueError, match="compiled with"):
        sweep.analyze_results([first, second], _BODIES, {})
    # Two same-compiler records with one attempt number are fine.
    sweep.check_compilers([first, {**first, "source": "results_extra/attempt_0.json"}])


def test_an_exported_code_object_is_reused_only_for_its_compiler_and_ir(
    sweep, lists, tmp_path, monkeypatch
):
    built = []

    def fake_compile(kernel):
        built.append(kernel.name)
        return b"\x7fELF" + bytes(len(built)), kernel.name

    monkeypatch.setattr(sweep, "compile_kernel_object", fake_compile)
    sh = lists["base"][0]
    problem = sweep.make_problem(au, sh, sweep.NUM_CUS_EXPECTED)
    spec, _ = sweep.arm_specs(au, problem)
    key = sweep.spec_key(spec, "llvm")

    def export(compiler):
        return sweep._export_one(
            (str(tmp_path), key, sh, sweep.NUM_CUS_EXPECTED, "A", compiler)
        )[2]

    assert export(_COMPILER) == "compiled"
    assert export(_COMPILER) == "cached"
    # Another COMGR library, or another LLVM, rebuilds the object.
    assert (
        export({**_COMPILER, "comgr_path": "/host/lib/libamd_comgr.so"}) == "compiled"
    )
    assert export({**_COMPILER, "llvm_version": [22, 1, 0]}) == "compiled"
    assert export({**_COMPILER, "llvm_version": [22, 1, 0]}) == "cached"
    # Another emitted IR for the same spec (a builder change) rebuilds it too.
    meta = tmp_path / f"{key}.json"
    record = json.loads(meta.read_text())
    meta.write_text(json.dumps({**record, "ir_sha256": "0" * 64}))
    assert export({**_COMPILER, "llvm_version": [22, 1, 0]}) == "compiled"
    assert len(built) == 4
