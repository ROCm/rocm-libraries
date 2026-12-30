# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The support table of a zero-shot job has one cell per data type and transpose. CPU fakes only."""

import copy
import json
import re

import pytest
from kintsugi.advisor.zeroshot import driver, freeze, provenance, support

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
PLAIN = ("NN", "NT", "TN", "TT")
BLOCK = "BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT"
MX_COUNTS = (
    "cases",
    "passed",
    "built",
    "failed",
    "not_requested",
    "not_buildable",
    "undetermined",
    "check_error",
    "kernels",
)


def probed(label, statuses, reason="no kernel"):
    """A coverage row in which ``statuses`` gives each transpose its status."""
    layouts = {
        layout: {"status": status, "reason": "" if status == "served" else f"{reason} {layout}"}
        for layout, status in statuses.items()
    }
    served = "served" in statuses.values()
    return {
        "type": label,
        "served": served,
        "reason": "" if served else reason,
        "layouts": layouts,
    }


def library(label, layout, kernels=2, passed=False, mx=None, **changes):
    return {
        "type": label,
        "layout": layout,
        "mx": mx,
        "outcome": "built",
        "kernels": kernels,
        "selection_check_passed": passed,
        "logic_file": f"/job/{label}/{layout}.yaml",
        "elapsed_s": 1.5,
        **changes,
    }


def job(served, not_served=(), libraries=(), mx_libraries=(), types=None, **more):
    labels = [row["type"] for row in served]
    return {
        "source": "zero-shot",
        "arch": ARCH,
        "out_dir": "/job",
        "scope": {"all_types": types is None, "types": sorted(types or labels)},
        "served_types": list(served),
        "not_served": list(not_served),
        "libraries": list(libraries),
        "mx_libraries": list(mx_libraries),
        **more,
    }


def cells(table, label):
    return next(row for row in table["rows"] if row["data_type"] == label)["cells"]


def mx_cell(**counts):
    return {**dict.fromkeys(MX_COUNTS, 0), **counts}


def test_a_cell_says_what_the_job_has_for_a_data_type_and_transpose():
    """Each state comes from its own evidence, which is a selection check, a file, a failure, the
    scope or a problem-type status."""
    record = job(
        served=[
            probed("a", dict.fromkeys(PLAIN, "served") | {"TT": "excluded"}),
            probed("b", {"NN": "served", "NT": "inconclusive", "TN": "gap", "TT": "error"}),
        ],
        not_served=[probed("c", dict.fromkeys(PLAIN, "excluded"), "the API cannot request it")],
        libraries=[
            library("a", "NN", kernels=5, passed=True),
            library("a", "NT", kernels=3),
            library("a", "TN", outcome="failed", logic_file=None, kernels=4),
        ],
        types=["a"],
    )
    table = support.matrix(record)
    assert cells(table, "a") == {
        "NN": {"state": "passed", "kernels": 5},
        "NT": {"state": "built", "kernels": 3},
        "TN": {"state": "failed"},  # the kernels of a library that was not built are not counted
        "TT": {"state": "not_supported", "reason": "no kernel TT"},
    }
    assert cells(table, "b") == {
        "NN": {"state": "not_requested"},
        "NT": {"state": "undetermined", "reason": "no kernel NT"},
        "TN": {"state": "not_buildable", "reason": "no kernel TN"},
        "TT": {"state": "check_error"},  # a tool's text can name a path, so it is left to the rows
    }
    # A data type without a supported transpose states its reason once, on the row.
    row = table["rows"][-1]
    assert row == {
        "data_type": "c",
        "cells": dict.fromkeys(PLAIN, {"state": "not_supported"}),
        "reason": "the API cannot request it",
    }
    assert [row["data_type"] for row in table["rows"]] == ["a", "b", "c"]
    assert table["arch"] == ARCH and table["columns"] == list(PLAIN) and table["mx_columns"] == []
    assert table["libraries"] == {
        "requested": 3,
        "built": 2,
        "passed": 1,
        "failed": 1,
        "kernels": 8,
    }
    assert table["states"] == support.STATES
    assert {cell["state"] for row in table["rows"] for cell in row["cells"].values()} == set(
        support.STATES
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": "failed"},
        {"outcome": "written_not_loaded"},  # a file TensileLite's loader did not load
        {"outcome": "withdrawn: file-read audit missing or failed", "logic_file": None},
        {"logic_file": None},
    ],
    ids=["failed", "not loaded", "withdrawn", "no file"],
)
def test_only_a_library_the_loader_accepts_with_its_file_is_built(changes):
    record = job([probed("a", {"NN": "served"})], libraries=[library("a", "NN", **changes)])
    table = support.matrix(record)
    assert cells(table, "a") == {"NN": {"state": "failed"}}
    assert table["libraries"]["built"] == 0 and table["libraries"]["failed"] == 1


def test_a_selection_check_counts_only_when_it_is_true():
    for value in (None, False, 1, "true"):
        row = library("a", "NN", passed=value)
        table = support.matrix(job([probed("a", {"NN": "served"})], libraries=[row]))
        assert cells(table, "a")["NN"]["state"] == "built", value


def test_a_record_written_with_earlier_names_gives_the_same_table():
    """A record that says ``accepted`` for ``built`` and ``certificate_passes`` for
    ``selection_check_passed`` is read through ``names.current``, and the status ``supported``
    is read like ``served``."""
    new = job(
        [probed("a", {"NN": "served", "NT": "served", "TN": "served"})],
        libraries=[library("a", "NN", passed=True), library("a", "NT")],
        types=["a"],
    )
    old = copy.deepcopy(new)
    for row in old["libraries"]:
        row["outcome"] = "accepted"
        row["certificate_passes"] = row.pop("selection_check_passed")
    later = copy.deepcopy(new)
    for verdict in later["served_types"][0]["layouts"].values():
        verdict["status"] = "supported"
    table = support.matrix(new)
    assert table == support.matrix(old) == support.matrix(later)
    assert [cell["state"] for cell in cells(table, "a").values()] == ["passed", "built", "failed"]
    assert old["libraries"][0]["outcome"] == "accepted"  # the record given is not rewritten


def test_a_library_the_coverage_check_rejects_is_not_built():
    """The check's problem with a file (not the file of this problem type, shared with another
    library) leaves the pair without a library, and the table says so too."""
    record = job(
        [probed("a", {"NN": "served", "NT": "served"})],
        libraries=[library("a", "NN"), library("a", "NT")],
        coverage={
            "uncovered": [
                {"type": "a", "layout": "NT", "outcome": "built", "problem": "wrong header"},
                {"type": "a", "layout": "NN", "outcome": "failed"},  # states no problem
            ]
        },
    )
    assert cells(support.matrix(record), "a") == {
        "NN": {"state": "built", "kernels": 2},
        "NT": {"state": "failed"},
    }


def test_data_types_with_a_supported_transpose_come_first_in_table_order():
    rows = [
        probed("u1", dict.fromkeys(PLAIN, "excluded")),
        probed("s1", dict.fromkeys(PLAIN, "served")),
        probed("u2", {"NN": "gap", "NT": "excluded"}),
        probed("s2", dict.fromkeys(PLAIN, "excluded") | {"TT": "served"}),
    ]
    record = job([rows[1], rows[3]], not_served=[rows[0], rows[2]])
    for table in (support.matrix(record), support.matrix(record, rows)):
        assert [row["data_type"] for row in table["rows"]] == ["s1", "s2", "u1", "u2"]
    # The rows given replace the record's. A build passes every row of the architecture.
    assert [row["data_type"] for row in support.matrix(record, rows[:2])["rows"]] == ["s1", "u1"]


def test_a_requested_transpose_without_a_library_row_failed():
    record = job([probed("a", {"NN": "served", "NT": "served"})], libraries=[library("a", "NN")])
    assert cells(support.matrix(record), "a")["NT"] == {"state": "failed"}


def test_complex_data_types_add_the_conjugate_transposes_in_their_order():
    conjugate = ("NC", "CN", "TC", "CT", "CC")
    statuses = dict.fromkeys(("CC", "NN", "TC", "NT", "CT", "TN", "CN", "TT", "NC"), "served")
    record = job([probed("z", statuses), probed("a", dict.fromkeys(PLAIN, "served"))], types=["z"])
    table = support.matrix(record)
    assert table["columns"] == [*PLAIN, *conjugate]
    assert list(cells(table, "z")) == [*PLAIN, *conjugate]
    assert list(cells(table, "a")) == list(PLAIN)
    text = table["text"]
    at = text.index("Complex data types, conjugate transposes (C: transposed and conjugated):")
    assert text[at + 1].split() == ["data", "type", *conjugate]
    assert text[at + 2].split()[0] == "z" and not text[at + 3].startswith("a ")


def test_a_variant_library_gets_a_row_of_the_transposes_it_has():
    record = job(
        [probed("a", {"NN": "served", "TN": "served"})],
        libraries=[
            library("a", "NN"),
            library("a", "TN"),
            library("a+UseScaleAB=Scalar", "TN", kernels=7, passed=True),
        ],
    )
    table = support.matrix(record)
    assert table["rows"][-1] == {
        "data_type": "a+UseScaleAB=Scalar",
        "cells": {"TN": {"state": "passed", "kernels": 7}},
    }
    assert table["libraries"]["built"] == 3
    grid = table["text"][2:5]
    assert [line.split()[0] for line in grid] == ["data", "a", "a+UseScaleAB=Scalar"]
    assert grid[2].split()[1:] == ["-", "passed", "7"]
    assert table["text"][-1].startswith("-: a problem-type variant without a library of its own")


def mx_job():
    """A job of type ``m``. TN has two block-scaled cases with a library and one left out of the
    request. TT has one requested case without a library, and three cases the support check
    left open, one of each kind."""
    case = f"m TN {BLOCK}"
    return job(
        [probed("m", {"NN": "served", "TN": "served", "TT": "served"})],
        libraries=[library("m", layout) for layout in ("NN", "TN", "TT")],
        mx_libraries=[
            library("m", "TN", 30, True, mx=f"{case} column/column"),
            library("m", "TN", 12, False, mx=f"{case} column/swizzled"),
        ],
        coverage={
            "mx": {
                "served": [
                    "m NN none+none column/column",  # the base problem type, not an MX case
                    f"{case} column/column",
                    f"{case} column/swizzled",
                    f"{case} swizzled/column",
                    "m TT none+none swizzled/column",
                ],
                "required": [
                    f"{case} column/column",
                    f"{case} column/swizzled",
                    "m TT none+none swizzled/column",
                ],
                "inconclusive": [{"case": f"m TT {BLOCK} swizzled/column", "reason": "r"}],
                "gaps": [
                    {"case": f"m TT {BLOCK} column/column", "reason": "r"},
                    {"case": "m TT none+none column/column", "reason": "the base type's"},
                ],
                "errors": [{"case": f"m TT {BLOCK} column/swizzled", "reason": "r"}],
            }
        },
    )


def test_mx_cells_count_the_libraries_of_a_transposes_mx_cases():
    table = support.matrix(mx_job())
    row = table["rows"][0]
    assert row["mx"] == {
        "TN": mx_cell(cases=3, passed=1, built=2, not_requested=1, kernels=42),
        "TT": mx_cell(cases=1, failed=1, not_buildable=1, undetermined=1, check_error=1),
    }
    assert list(row["mx"]["TN"]) == list(MX_COUNTS)
    assert table["mx_columns"] == ["TN", "TT"]
    # The MX libraries count with the base ones.
    assert table["libraries"] == {
        "requested": 6,
        "built": 5,
        "passed": 1,
        "failed": 1,
        "kernels": 48,
    }
    text = table["text"]
    at = text.index("data type  MX TN           MX TT")
    assert text[at + 1] == (
        "m          built 2/3 (42)  1 failed, 1 not buildable, 1 undetermined, 1 check error"
    )
    assert text[at - 1].endswith("with their kernel count (-: no such case):")
    # Each word the MX cells use is explained, after the grid.
    for state in ("built", "failed", "not_buildable", "undetermined", "check_error"):
        meaning = support._wrapped(f"{state.replace('_', ' ')}: {support.STATES[state]}")
        first = text.index(meaning[0])
        assert first > at + 1 and text[first : first + len(meaning)] == meaning


@pytest.mark.parametrize(
    "cell, text",
    [
        (dict(cases=2, passed=2, built=2, kernels=9), "passed 2/2 (9)"),
        (dict(cases=3, passed=2, built=2, failed=1, kernels=9), "passed 2/3 (9)"),
        (dict(cases=2, passed=1, built=2, kernels=9), "built 2/2 (9)"),
        (dict(cases=2, failed=2), "2 failed"),
        (dict(cases=2, not_requested=2), "2 not requested"),
        (dict(cases=3, failed=1, not_requested=2), "1 failed, 2 not requested"),
        (dict(undetermined=3), "3 undetermined"),
        (dict(not_buildable=1, check_error=2), "1 not buildable, 2 check error"),
        (None, "-"),
    ],
)
def test_an_mx_cell_reads_as_libraries_over_supported_cases(cell, text):
    assert support._mx_text(None if cell is None else mx_cell(**cell)) == text


def test_mx_rows_that_name_no_case_or_repeat_one_are_not_counted_twice():
    """A record is read as it is. An MX row without a case id is no MX library of the table,
    a second row of one case does not count again, and the cases of a data type the record
    does not list get a row of their own."""
    record = mx_job()
    first = record["mx_libraries"][0]
    record["mx_libraries"] += [dict(first, kernels=99), dict(first, mx=None), dict(first, mx="x")]
    assert support.matrix(record)["rows"][0]["mx"] == support.matrix(mx_job())["rows"][0]["mx"]
    # A supported case the check does not require is not requested. Its data type has no row.
    record["coverage"]["mx"]["served"].append(f"other TN {BLOCK} column/column")
    table = support.matrix(record)
    assert table["rows"][-1] == {
        "data_type": "other",
        "cells": {},
        "mx": {"TN": mx_cell(cases=1, not_requested=1)},
    }
    # The row has no cell of a plain transpose, so it is in the MX grid only.
    text = table["text"]
    at = next(index for index, line in enumerate(text) if line.startswith("data type  MX TN"))
    assert not any(line.startswith("other ") for line in text[:at])
    # The line after m's has one supported case in TN that was not requested, and none in TT.
    assert text[at + 2].split() == ["other", "1", "not", "requested", "-"]


def test_mx_cases_of_a_record_without_a_required_list_follow_the_scope():
    """In a record without a required list, such as that of a partial check, a case of a type in
    scope is wanted unless the scope excludes it, in either place a record states that."""
    record = mx_job()
    del record["coverage"]["mx"]["required"]

    def cell(layout):
        return support.matrix(record)["rows"][0]["mx"][layout]

    assert cell("TN")["failed"] == 1 and cell("TT")["failed"] == 1  # in scope, so wanted
    left_out = f"m TN {BLOCK} swizzled/column"
    record["scope"]["mx_cases"] = {"required": [], "excluded": [left_out]}
    assert (cell("TN")["failed"], cell("TN")["not_requested"]) == (0, 1)
    assert support.matrix(record)["libraries"]["requested"] == 6
    del record["scope"]["mx_cases"]
    record["coverage"]["mx"]["excluded_by_scope"] = ["m TT none+none swizzled/column"]
    assert (cell("TT")["failed"], cell("TT")["not_requested"]) == (0, 1)
    assert cell("TN")["failed"] == 1
    record["scope"] = {"all_types": False, "types": ["other"]}
    assert cell("TN")["not_requested"] == 1 and cell("TT")["not_requested"] == 1


def test_the_text_is_a_grid_then_the_unsupported_types_then_the_words_used():
    record = job(
        served=[
            probed("f16->f16/f32", dict.fromkeys(PLAIN, "served") | {"TT": "excluded"}),
            probed("f32->f32/f32", dict.fromkeys(PLAIN, "served")),
        ],
        not_served=[
            probed(f"t{index}->f32/f32", dict.fromkeys(PLAIN, "excluded")) for index in range(12)
        ],
        libraries=[
            library("f16->f16/f32", "NN", kernels=164, passed=True),
            library("f16->f16/f32", "NT", kernels=9),
            library("f16->f16/f32", "TN", outcome="failed", logic_file=None),
        ],
        types=["f16->f16/f32"],
    )
    text = support.matrix(record)["text"]
    assert text == [
        "gfx1201: 2 of 3 libraries built (1 passed the selection check), 1 failed; 173 kernels",
        "Libraries by data type (input->output/compute) and transA transB, with kernel counts:",
        "data type     NN             NT             TN             TT",
        "f16->f16/f32  passed 164     built 9        failed         not supported",
        "f32->f32/f32  not requested  not requested  not requested  not requested",
        "Not supported on gfx1201 in any transpose (12 data types): t0->f32/f32, t1->f32/f32, "
        "t2->f32/f32,",
        "  t3->f32/f32, t4->f32/f32, t5->f32/f32, t6->f32/f32, t7->f32/f32, t8->f32/f32, t9->f32/f32,",
        "  t10->f32/f32, t11->f32/f32",
        *support._wrapped("passed: " + support.STATES["passed"]),
        *support._wrapped("built: " + support.STATES["built"]),
        "failed: " + support.STATES["failed"],
        "not requested: " + support.STATES["not_requested"],
        *support._wrapped("not supported: " + support.STATES["not_supported"]),
        *support._wrapped(support.SELECTION_CHECK),
    ]
    assert all(len(line) <= support.WIDTH for line in text)
    # These words are kept for hipblaslt-bench's numerical check, so the table does not use them.
    for word in ("certif", "verif", "validat", "accura"):
        assert word not in "\n".join(text).lower(), word


def test_the_words_explained_are_the_ones_the_table_uses():
    """Only the states that occur are explained, and the check only where a library names it."""
    record = job([probed("a", {"NN": "served"})], types=["other"])
    assert support.matrix(record)["text"] == [
        "gfx1201: 0 of 0 libraries built (0 passed the selection check), 0 failed; 0 kernels",
        "Libraries by data type (input->output/compute) and transA transB, with kernel counts:",
        "data type  NN",
        "a          not requested",
        "not requested: " + support.STATES["not_requested"],
    ]


def test_the_table_holds_no_path_and_no_time():
    """Two builds of one request have the same table, wherever and however long they ran. A
    check error's reason is a tool's text that can name a path of the host, so no cell holds it."""
    first = mx_job()
    first["served_types"].append(probed("e", {"NN": "served", "NT": "error"}, "cannot open /job/x"))
    first["scope"] = {"all_types": False, "types": ["m"]}
    second = copy.deepcopy(first)
    second["out_dir"] = "/elsewhere"
    for row in second["libraries"] + second["mx_libraries"]:
        row["logic_file"] = row["logic_file"].replace("/job", "/elsewhere")
        row["elapsed_s"] = 99.0
    second["served_types"][-1]["layouts"]["NT"]["reason"] = "cannot open /elsewhere/x NT"
    table = support.matrix(first)
    assert cells(table, "e") == {"NN": {"state": "not_requested"}, "NT": {"state": "check_error"}}
    assert table == support.matrix(second)
    assert "/job" not in json.dumps(table) and "elapsed" not in json.dumps(table)


def test_a_record_written_before_the_table_gets_one():
    """A record with no scope, no coverage section and rows without a selection check. Every
    type counts as requested, as the coverage check reads a record without a scope."""
    old = {
        "source": "zero-shot",
        "arch": ARCH,
        "served_types": [probed("fp16", {"NN": "served", "NT": "served"})],
        "libraries": [
            {"type": "fp16", "layout": "NN", "outcome": "accepted", "logic_file": "x", "kernels": 4}
        ],
    }
    table = support.of(old)
    assert cells(table, "fp16") == {
        "NN": {"state": "built", "kernels": 4},
        "NT": {"state": "failed"},
    }
    assert support.of({**old, support.KEY: table}) is table  # a record with its table gives it
    assert support.of({**old, support.KEY: {"rows": "?"}}) == table  # not a table, so derived
    assert support.matrix({})["rows"] == [] and support.matrix({})["text"] == [
        "job: 0 of 0 libraries built (0 passed the selection check), 0 failed; 0 kernels"
    ]


def test_a_build_records_its_table_and_the_freeze_seals_it(tmp_path, monkeypatch, capsys):
    """The build knows every data type of the architecture, so its table also has the supported
    ones the request left out, which the record's own lists do not hold."""
    no_file = {("b", "TN"): {"logic_file": None, "outcome": "failed"}}
    fakes.install(monkeypatch, labels=("a", "b"), overrides=no_file)
    out = tmp_path / "job"
    result = driver.build_all(ARCH, out, progress=lambda _m: None, types=["b"])
    table = result[support.KEY]
    assert [row["type"] for row in result["served_types"]] == ["b"]
    assert [row["data_type"] for row in table["rows"]] == ["a", "b"]
    assert cells(table, "a") == dict.fromkeys(PLAIN, {"state": "not_requested"})
    assert table["libraries"] == {
        "requested": 4,
        "built": 3,
        "passed": 3,
        "failed": 1,
        "kernels": 6,
    }
    # The record alone gives the same cells for the data types it lists.
    derived = support.matrix({key: value for key, value in result.items() if key != support.KEY})
    assert derived["rows"] == [row for row in table["rows"] if row["data_type"] == "b"]
    assert derived["libraries"] == table["libraries"]
    assert cells(table, "b") == {
        **dict.fromkeys(PLAIN, {"state": "passed", "kernels": 2}),
        "TN": {"state": "failed"},
    }
    saved = fakes.load(out / "zero-shot-job.json")
    assert saved[support.KEY] == table  # in the bytes the freeze seals
    assert result["freeze"]["status"] == "frozen" and freeze.verify(out)["status"] == "verified"
    # The command prints the table the build stored, with the data types the request left out.
    assert support.main([str(out)]) == 0
    assert capsys.readouterr().out == "\n".join(table["text"]) + "\n"
    assert support.main([str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == table


def test_the_cli_prints_the_table_and_ends_with_the_verdict(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    out = tmp_path / "job"
    assert driver.main(["--arch", ARCH, "--out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    text = fakes.load(out / "zero-shot-job.json")[support.KEY]["text"]
    assert text[0] == (
        f"{ARCH}: 4 of 4 libraries built (4 passed the selection check), 0 failed; 8 kernels"
    )
    assert printed[-1 - len(text) : -1] == text
    assert printed[-1].startswith(f"CHECKS PASSED: 4 of 4 libraries built for {ARCH} in {out} (")


@pytest.mark.parametrize(
    "row, line",
    [
        (
            library("f16->f16/f32", "NN", 164, heldout_worst_regret=0.1712, residual_holes=201),
            "f16->f16/f32 NN: built, 164 kernels; selection check not passed "
            "(worst throughput loss on unseen sizes 17.1%, 201 sizes above the limit)",
        ),
        (
            library("f16->f16/f32", "NN", 1, True, heldout_worst_regret=0.0, residual_holes=1),
            "f16->f16/f32 NN: built, 1 kernel; selection check passed "
            "(worst throughput loss on unseen sizes 0.0%, 1 size above the limit)",
        ),
        # The same two numbers under their other names, and an MX library by its case.
        (
            library("m", "TN", 9, mx=f"m TN {BLOCK} column/swizzled", unseen_worst_loss=0.5),
            f"m TN {BLOCK} column/swizzled: built, 9 kernels; selection check not passed "
            "(worst throughput loss on unseen sizes 50.0%)",
        ),
        (
            library("a", "NT", 3, True, sizes_above_limit=0, residual_holes=7),
            "a NT: built, 3 kernels; selection check passed (0 sizes above the limit)",
        ),
        # A library whose search recorded neither number.
        (
            library("a", "NT", 3, heldout_worst_regret=None, residual_holes=float("nan")),
            "a NT: built, 3 kernels; selection check not passed",
        ),
        # A row that records no selection check.
        (
            library("a", "NT", 3, passed=None),
            "a NT: built, 3 kernels; selection check not recorded",
        ),
        (
            library("a", "TT", outcome="failed", logic_file=None, error="KeyError: 'x'\nmore"),
            "a TT: failed: KeyError: 'x'",
        ),
        (
            library("a", "TT", outcome="written_not_loaded"),
            "a TT: failed: written not loaded",
        ),
        # With no error on the row, the line says what TensileLite's loader said of the file.
        (
            library("a", "TT", outcome="failed", logic_file=None, loader_check="rejected"),
            "a TT: failed: TensileLite's loader rejected the logic file",
        ),
        (
            library("a", "TT", outcome="failed", logic_file=None, loader_check="refused"),
            "a TT: failed: TensileLite's loader refused the logic file",
        ),
        (
            library("a", "TT", outcome="failed", logic_file=None, loader_check="unchecked"),
            "a TT: failed: no library file",
        ),
        (library("a", "TT", logic_file=None), "a TT: failed: no library file"),
        (library("a", "TT", outcome="failed", logic_file=None), "a TT: failed: no library file"),
    ],
)
def test_a_finished_library_is_reported_in_one_line(row, line):
    assert support.library_line(row) == line


def test_a_build_says_what_it_builds_and_how_each_library_ended(tmp_path, monkeypatch):
    failed = {("a", "TN"): {"logic_file": None, "outcome": "failed", "error": "no kernel fits"}}
    fakes.install(monkeypatch, overrides=failed)
    said = []
    driver.build_all(ARCH, tmp_path / "job", progress=said.append)
    assert re.fullmatch(
        rf"building 4 libraries \(0 of them for MX cases\) for 1 data type on {ARCH}, "
        r"[1-9]\d* at a time on [1-9]\d* CPU slots?: a",
        said[0],
    )
    ended = [line for line in said if line.startswith("[")]
    assert sorted(line.split("] ")[0] for line in ended) == ["[1/4", "[2/4", "[3/4", "[4/4"]
    assert sorted(line.split("] ", 1)[1] for line in ended) == [
        "a NN: built, 2 kernels; selection check passed",
        "a NT: built, 2 kernels; selection check passed",
        "a TN: failed: no kernel fits",
        "a TT: built, 2 kernels; selection check passed",
    ]
    assert len(ended) == 4 and not any("zero-shot" in line for line in said)


def test_the_command_prints_the_table_of_a_job_on_disk(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch)
    out = tmp_path / "job"
    result = driver.build_all(ARCH, out, progress=lambda _m: None)
    text = "\n".join(result[support.KEY]["text"]) + "\n"
    for path in (out, out / "zero-shot-job.json"):
        assert support.main([str(path)]) == 0
        assert capsys.readouterr().out == text
    assert support.main([str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == result[support.KEY]
    # A record without a stored table prints the same one.
    old = fakes.load(out / "zero-shot-job.json")
    del old[support.KEY]
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert support.main([str(tmp_path / "old.json")]) == 0
    assert capsys.readouterr().out == text
    # A kintsugi_job answer, as the client saves it, holds the record as its result.
    (tmp_path / "build-result.json").write_text(json.dumps({"job_id": "j", "result": old}))
    assert support.main([str(tmp_path / "build-result.json")]) == 0
    assert capsys.readouterr().out == text
    (tmp_path / "other.json").write_text("{}")
    (tmp_path / "broken.json").write_text(json.dumps({**old, "libraries": [None]}))
    textless = {**old, support.KEY: {"rows": [], "text": "one string"}}
    (tmp_path / "textless.json").write_text(json.dumps(textless))
    for name in ("other.json", "broken.json", "textless.json", "absent.json"):
        path = tmp_path / name
        assert support.main([str(path)]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith(f"support: {path}: ")
