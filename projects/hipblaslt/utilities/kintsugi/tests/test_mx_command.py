# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The MX stage report as a command, and the cache of the verdicts it lists.

``python -m kintsugi.advisor.zeroshot.mx`` and ``mx.matrix``, with stand-ins for the per-case
probes (``mx.api``, ``mx.verdict``) and for the toolchain of a made-up architecture. The cases
are TensileLite's catalog, so every test but the first needs the generator. CPU only.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import coverage, mx

from .advisor_cases import HIPBLASLT, needs_generator

ARCH = "gfxX"
F8, FP4 = "f8->bf16/f32", "fp4->f32/f32"
PRE = "BLK32_UE8M0_32_8_EXT"  # the scale mode of both operands of a scaled F8 case
REFUSED = "refused by the stand-in for the API"
# The status of the stage that stops a case of each status.
STOPPED = {
    "gap": "blocked",
    "inconclusive": "unexplained",
    "error": "error",
    "excluded": "excluded",
}


def verdict(wanted, status="served", stage=None, reason="", api="pass", **evidence):
    """What ``mx.verdict`` returns for a case. ``stage`` is the first that did not pass and
    carries ``reason`` and ``evidence``."""
    passed = {"status": "pass", "reason": ""}
    stages = {"api": {"status": api, "reason": "accepted"}, **dict.fromkeys(mx.CPU_STAGES, passed)}
    stages["launch"] = {"status": "not_run", "reason": "a GPU stage"}
    if stage:
        stages[stage] = {"status": STOPPED[status], "reason": reason, **evidence}
    return {
        "case": mx.case_id(wanted),
        "type": wanted.label,
        "layout": wanted.layout,
        "scale": [wanted.scale_a, wanted.scale_b],
        "storage": [wanted.store_a, wanted.store_b],
        "problem": mx.problem(wanted),
        "status": status,
        "stage": stage,
        "reason": f"{stage}: {reason}" if stage else "",
        "stages": stages,
    }


@pytest.fixture
def probes(monkeypatch):
    """The API accepts the cases of ``answers`` and refuses every other one; an accepted case
    is probed by handing out its answer, and ``probed`` lists those probes. The toolchain
    answers for any architecture. No cache directory, and no listing of another test."""
    state = SimpleNamespace(answers={}, probed=[])

    def api(arch, wanted):
        if wanted in state.answers:
            return {"status": "pass", "reason": "accepted", "source": "stand-in"}
        return {"status": "excluded", "reason": REFUSED, "source": "stand-in"}

    def probe(arch, wanted):
        state.probed.append(wanted)
        return state.answers[wanted]

    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "asm_caps", lambda arch: {"HasMFMA": True})
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    monkeypatch.setattr(mx, "api", api)
    monkeypatch.setattr(mx, "verdict", probe)
    monkeypatch.setattr(mx, "_MATRIX", {})
    monkeypatch.setenv(mx.WORKERS_ENV, "1")  # matrix reads it, whatever the caller's value
    # set_cache_dir has no undo, so both of its settings are put back after the test.
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    return state


def test_the_module_prints_the_api_tables_and_says_what_stops_a_listing(monkeypatch, capsys):
    """What the command does without the generator. The API tables are asked of the module
    as it is run."""
    done = subprocess.run(
        [sys.executable, "-m", "kintsugi.advisor.zeroshot.mx", "--api-tables", str(HIPBLASLT)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path)),
    )
    assert done.returncode == 0, done.stderr
    tables = json.loads(done.stdout)
    assert tables == mx.API
    assert tables["modes"]["VEC32_UE8M0"] == [2, "Block_32_UE8M0", "Block_32_UE8M0"]
    # Everything else is about an architecture.
    with pytest.raises(SystemExit) as stopped:
        mx.main(["--type", F8])
    assert stopped.value.code == 2 and "error: --arch is required" in capsys.readouterr().err

    def no_assembler(arch):
        raise coverage.CoverageError(f"the {arch} assembler refused TensileLite's fp32 kernel")

    monkeypatch.setattr(coverage, "preflight", no_assembler)
    assert mx.main(["--arch", ARCH]) == 2
    said = capsys.readouterr()
    assert said.err == "mx: the gfxX assembler refused TensileLite's fp32 kernel\n" and not said.out


@needs_generator
def test_the_command_prints_the_counts_and_failures_of_the_report_it_writes(
    probes, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)  # a file the command wrote unasked would land here
    served, gap, unexplained, failed = (
        mx.Case(F8, op, PRE, PRE, mx.COLUMN, mx.COLUMN) for op in ("TN", "NN", "NT", "TT")
    )
    ruled = [mx.Case(F8, op, PRE, PRE, "swizzled", mx.COLUMN) for op in ("TN", "TT")]
    custom = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, "swizzled")  # listed before the two above
    no_kernel = "the generator has no kernel for a swizzled A"
    by_hand = "only a hand-written kernel reads this layout"
    probes.answers[served] = verdict(served)
    for wanted in ruled:
        probes.answers[wanted] = verdict(
            wanted, "excluded", "generation", no_kernel, kind="rule", source="ProblemType"
        )
    probes.answers[custom] = verdict(custom, "excluded", "assembly", by_hand, kind="custom")
    cases = len(list(mx.cases(only=(F8,))))
    groups = [
        f"  not supported (2 cases, at generation): {no_kernel}",
        f"  not supported (1 case, at assembly): {by_hand}",
    ]
    # Every case the API accepts is served or ruled out with its evidence, so the report is
    # complete. The larger group of excluded cases comes first.
    out = tmp_path / "mx.json"
    assert mx.main(["--arch", ARCH, "--type", F8, "--output", str(out)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"gfxX MX support check: {cases} cases of 1 data type: 1 supported, 0 not buildable, "
        "0 undetermined, 3 not supported (1 of them left to a hand-written kernel), 0 check "
        f"error, {cases - 4} refused by the hipBLASLt API; 0 accepted by the API only under a "
        "condition",
        *groups,
    ]
    report = json.loads(out.read_text())
    assert report["complete"] and report["cases"] == cases and report["labels"] == 1
    assert report["counts"] == {
        "api_refused": cases - 4,
        "served": 1,
        "gap": 0,
        "inconclusive": 0,
        "error": 0,
        "excluded": 3,
        "conditional": 0,
        "custom_kernel": 1,
    }
    assert report["served"] == [mx.case_id(served)] and report["api_refused"] == {
        REFUSED: cases - 4
    }
    assert report["excluded"][0] == {
        "stage": "generation",
        "kind": "rule",
        "reason": no_kernel,
        "cases": 2,
        "examples": [mx.case_id(wanted) for wanted in ruled],
        "source": "ProblemType",
    }
    assert report["axes"]["layouts"] == ["NN", "NT", "TN", "TT"]  # the catalog is in the file
    # A gap, a case nothing explains and a tool failure are each named with its reason, a line
    # is cut at 240 characters, and the status is 1. On another architecture nothing is listed.
    probes.answers[gap] = verdict(
        gap, "gap", "scoring", "the scorer ranks no MX block", api="conditional"
    )
    probes.answers[unexplained] = verdict(
        unexplained, "inconclusive", "generation", "no kernel and no refusal"
    )
    probes.answers[failed] = verdict(failed, "error", "generation", "toolchain: " + "x" * 300)
    assert mx.main(["--arch", "gfxY", "--type", F8]) == 1
    scaled = "BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column"
    lines = capsys.readouterr().out.splitlines()
    assert lines[:5] == [
        f"gfxY MX support check: {cases} cases of 1 data type: 1 supported, 1 not buildable, "
        "1 undetermined, 3 not supported (1 of them left to a hand-written kernel), 1 check "
        f"error, {cases - 7} refused by the hipBLASLt API; 1 accepted by the API only under a "
        "condition",
        *groups,
        f"  not buildable: f8->bf16/f32 NN {scaled}: scoring: the scorer ranks no MX block",
        f"  undetermined: f8->bf16/f32 NT {scaled}: generation: no kernel and no refusal",
    ]
    cut = f"  check error: f8->bf16/f32 TT {scaled}: generation: toolchain: "
    assert lines[5:] == [cut + "x" * (240 - len(cut))] and len(lines[5]) == 240
    assert [path.name for path in tmp_path.iterdir()] == ["mx.json"]  # no --output, no file


@needs_generator
def test_the_command_prints_one_verdict_and_refuses_a_text_that_names_no_case(monkeypatch, capsys):
    """A request hipBLASLt itself refuses needs no probe. Its verdict is the product's own."""
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)  # gfxX has no toolchain
    skipped = {"status": "skipped", "reason": "an earlier stage did not pass"}
    refused = {
        "NN": ("swizzled", "a swizzled A needs op(A) = T (validateMatmulSwizzleArgs)"),
        "TN": ("tiled", "F8 has no tiled order (isValidOrderForDatatype)"),
    }
    for layout, (order, reason) in refused.items():
        text = f"f8->bf16/f32 {layout} {PRE}+{PRE} {order}/column"
        assert mx.main(["--arch", ARCH, "--case", text]) == 0
        found = json.loads(capsys.readouterr().out)
        assert (found["case"], found["status"], found["stage"]) == (text, "excluded", "api")
        assert found["reason"] == reason and found["scale"] == [PRE, PRE]
        assert found["stages"]["api"]["source"] == "rocblaslt_mat_utils.hpp"
        assert [found["stages"][stage] for stage in mx.STAGES[1:]] == [skipped] * 6
    # A layout TensileLite has not, and a text that is no case id at all.
    for text in ("fp4->f32/f32 NX none+none column/column", "fp4"):
        assert mx.main(["--arch", ARCH, "--case", text]) == 2
        said = capsys.readouterr()
        assert said.err == f"mx: not an MX case: {text!r}\n" and not said.out


@needs_generator
def test_verdicts_are_probed_once_and_read_back_equal_from_the_cache(
    probes, tmp_path, monkeypatch, capsys
):
    served, gap = (mx.Case(F8, op, PRE, PRE, mx.COLUMN, mx.COLUMN) for op in ("TN", "NN"))
    plain = mx.plain_case(FP4, "NN")
    probes.answers[served] = verdict(served)
    probes.answers[gap] = verdict(gap, "gap", "scoring", "the scorer ranks no MX block")
    probes.answers[plain] = verdict(plain)
    cache = tmp_path / "cache"
    command = ["--arch", ARCH, "--type", FP4, "--type", F8, "--coverage-cache", str(cache)]
    assert mx.main([*command, "--output", str(tmp_path / "first.json")]) == 1
    first = capsys.readouterr().out
    assert probes.probed == [gap, served, plain]  # in the order of the catalog
    assert len(list(cache.glob("mx-*-gfxX-*.json"))) == 2  # one record for each type
    # A later process has listed nothing yet, so it reads the records and probes no case.
    monkeypatch.setattr(mx, "_MATRIX", {})
    assert mx.main([*command, "--output", str(tmp_path / "second.json")]) == 1
    assert capsys.readouterr().out == first and probes.probed == [gap, served, plain]
    assert (tmp_path / "second.json").read_text() == (tmp_path / "first.json").read_text()
    head = first.splitlines()[0]
    statuses = ": 2 supported, 1 not buildable, 0 undetermined, 0 not supported (0 of them left "
    assert statuses + "to a hand-written kernel), 0 check error, " in head
    assert head.endswith(
        " refused by the hipBLASLt API; 0 accepted by the API only under a condition"
    )
    # The rows that were read back are the rows that were probed, case by case.
    said = []
    found = mx.matrix(ARCH, only=[F8, FP4], progress=said.append)
    assert [rows for rows, _ in found.values()] == [
        [probes.answers[gap], probes.answers[served]],
        [probes.answers[plain]],
    ]
    assert said == [] and list(found) == [F8, FP4]
    # The records are those of the shipped API tables. With other tables the types are probed
    # again, the listing says which, and each gets a record of its own.
    tables = tmp_path / "mx_api.json"
    tables.write_text(mx.API_FILE.read_text() + "\n")
    monkeypatch.setattr(mx, "API_FILE", tables)
    monkeypatch.setattr(mx, "_MATRIX", {})
    assert mx.matrix(ARCH, only=[F8, FP4], progress=said.append, workers=1) == found
    assert said == [
        "checking TensileLite support for the MX cases of f8->bf16/f32 on gfxX",
        "checking TensileLite support for the MX cases of fp4->f32/f32 on gfxX",
    ]
    assert probes.probed == [gap, served, plain] * 2 and len(list(cache.iterdir())) == 4


@needs_generator
@pytest.mark.parametrize(
    "spoiled",
    [
        lambda record: "{not json",
        lambda record: json.dumps(dict(record, schema="kintsugi.mx-coverage/1")),
        lambda record: json.dumps(dict(record, key=dict(record["key"], api="other tables"))),
        lambda record: json.dumps(dict(record, label=FP4)),
        lambda record: json.dumps(dict(record, evidence=[])),
    ],
    ids=["not JSON", "an earlier schema", "another key", "another type", "rows without evidence"],
)
def test_a_record_that_is_not_this_listing_s_is_probed_again_and_replaced(
    probes, tmp_path, monkeypatch, spoiled
):
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    probes.answers[served] = verdict(served)
    coverage.set_cache_dir(tmp_path)
    first = mx.matrix(ARCH, only=[F8])
    (path,) = tmp_path.iterdir()
    record = json.loads(path.read_text())
    assert record["schema"] == "kintsugi.mx-coverage/2" and record["label"] == F8
    path.write_text(spoiled(record))
    monkeypatch.setattr(mx, "_MATRIX", {})
    assert mx.matrix(ARCH, only=[F8]) == first and probes.probed == [served, served]
    assert json.loads(path.read_text()) == record


@needs_generator
def test_a_tool_failure_is_not_cached_and_an_unusable_cache_costs_only_the_probes(
    probes, tmp_path, monkeypatch
):
    served, failed = (mx.Case(F8, op, PRE, PRE, mx.COLUMN, mx.COLUMN) for op in ("TN", "NN"))
    probes.answers[served] = verdict(served)
    probes.answers[failed] = verdict(failed, "error", "generation", "the assembler could not run")
    cache = tmp_path / "cache"
    coverage.set_cache_dir(cache)

    def listed():
        monkeypatch.setattr(mx, "_MATRIX", {})  # as a later process
        return mx.matrix(ARCH, only=[F8])[F8][0]

    # A tool failure is no fact about the architecture. Asked again, the type is probed again.
    assert listed() == [probes.answers[failed], probes.answers[served]]
    assert listed()[0]["status"] == "error" and not cache.exists()
    assert probes.probed == [failed, served] * 2
    probes.answers[failed] = verdict(failed)  # the tool answers
    rows = listed()
    assert listed() == rows and len(probes.probed) == 6
    (record,) = cache.iterdir()
    # A file where the directory would be, then a directory where the record would be.
    (tmp_path / "taken").write_text("not a directory")
    coverage.set_cache_dir(tmp_path / "taken" / "cache")
    assert listed() == rows and listed() == rows and len(probes.probed) == 10
    assert (tmp_path / "taken").read_text() == "not a directory"
    record.unlink()
    record.mkdir()
    coverage.set_cache_dir(cache)
    assert listed() == rows and listed() == rows and len(probes.probed) == 14
    # Nothing is left beside it, and nothing in it.
    assert list(cache.iterdir()) == [record] and not list(record.iterdir())
