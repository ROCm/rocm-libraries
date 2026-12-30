# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The problem-type enumerator and coverage gate of zero-shot libraries.

Synthetic matrices test the gate; real gfx1201/gfx942 matrices need TensileLite's generator, the
ROCm compiler (assembler, HIP headers) and a current origami-score. CPU only.
"""

import copy
import importlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import coverage, driver
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import TOOLS, InvalidArguments

from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

TYPE_MAP = (
    Path(__file__).resolve().parents[2]
    / "../library/src/amd_detail/rocblaslt/src/include/tensile_type_map.hpp"
)
HOST = TYPE_MAP.parent.parent / "tensile_host.cpp"
F16, BF16, I8 = "f16->f16/f32", "bf16->bf16/f32", "i8->i32/i32"


def row(label, status, reason="r", layouts=coverage.LAYOUTS):
    verdict = {"status": status, "reason": reason}
    return {
        "type": label,
        "key": [],
        "status": status,
        "served": status == "served",
        "reason": reason,
        "layouts": {layout: dict(verdict) for layout in layouts},
    }


def library(label, layout, logic=None, outcome="built"):
    return {"type": label, "layout": layout, "outcome": outcome, "logic_file": logic}


def write_logic(directory, arch, label, layout, **override):
    """A logic file header as Kintsugi writes it, for (arch, label, layout)."""
    from kintsugi.advisor.zeroshot import axes, oracle

    ptype = axes.state(oracle.problem_type(label, layout, False))
    ptype.update(override)
    path = Path(directory) / driver.slug(label) / f"{arch}_{layout}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"  {k}: {json.dumps(v)}\n" for k, v in ptype.items())
    path.write_text(f"ArchitectureName: {arch}\nProblemType:\n{body}Solutions: []\n")
    return str(path)


def every(directory, arch, labels, layouts=coverage.LAYOUTS):
    return [
        library(t, layout, write_logic(directory, arch, t, layout))
        for t in labels
        for layout in layouts
    ]


# --- enumeration ---------------------------------------------------------------------------


@needs_generator
def test_candidates_are_tensilelite_typed_gemm_table_and_tf32():
    problem = importlib.import_module("tensilelite.SolutionStructs.Problem")
    table = problem._validGEMMTypes
    candidates = coverage.candidates()
    keys = [tuple(item["key"]) for item in candidates.values()]
    assert {key[:4] for key in keys} == set(table)
    assert len(candidates) == len(table) + 1  # fp32 with TF32 math
    assert ("S", "S", "S", "S", "X") in keys
    assert candidates["f8->bf16/f32"]["fields"] == dict(
        DataType="F8", DestDataType="B", ComputeDataType="S", HighPrecisionAccumulate=True
    )
    assert candidates["f8xb8->f16/f32"]["fields"]["DataTypeB"] == "B8"
    assert coverage.layouts("f32c->f32c/f32c") == coverage.LAYOUTS + coverage.CONJUGATE_LAYOUTS
    assert coverage.layouts(F16) == coverage.LAYOUTS


@needs_generator
def test_mixed_input_labels_keep_each_operand_in_its_position():
    candidates = coverage.candidates()
    mixed = {"fp4xf8->f16/f32": ["F4", "F8", "H", "S"], "bf6xb8->bf16/f32": ["B6", "B8", "B", "S"]}
    for label, key in mixed.items():
        assert candidates[label]["key"] == key
        fields = candidates[label]["fields"]
        assert (fields["DataType"], fields["DataTypeB"]) == (key[0], key[1])
        assert (fields["DestDataType"], fields["ComputeDataType"]) == (key[2], key[3])


@needs_generator
def test_labels_for_a_request_keep_stated_output_and_compute():
    labels = coverage.labels_for("F8")
    assert {"f8->f32/f32", "f8->f16/f32", "f8->bf16/f32", "f8->f8/f32", "f8->b8/f32"} <= set(labels)
    assert coverage.labels_for("F8", d="B", compute="S") == ["f8->bf16/f32"]
    assert coverage.labels_for("I8", d="B", compute="S") == ["i8->bf16/f32"]
    assert coverage.labels_for("H", d="B") == []
    assert coverage.labels_for("X") == ["f32->f32/xf32"]
    assert "f32->f32/xf32" not in coverage.labels_for("S")


@needs_generator
def test_instruction_lookup_includes_bf16_1k_mfma():
    shapes = coverage.mi_shapes(coverage.fields(BF16))
    assert [16, 16, 4, 4] in shapes and [32, 32, 4, 2] in shapes


# Zero-shot modules that name no GPU architecture.
ARCH_NEUTRAL = (
    "always_on",
    "budget",
    "coverage",
    "discovery",
    "driver",
    "genes",
    "guard",
    "helpers",
    "mx",
    "oracle",
    "score_helpers",
    "select",
    "shapes",
    "stages",
)


@pytest.mark.parametrize("name", ARCH_NEUTRAL)
def test_zero_shot_modules_name_no_architecture(name):
    source = Path(coverage.__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
    assert not re.search(r"gfx\d", source)


@needs_generator
def test_api_rules_match_hipblaslt_type_map():
    from tensilelite.Common.DataType import DataType

    text = TYPE_MAP.read_text()

    def returned(function):
        body = text[text.index(function) :]
        body = body[: body.index("\n}\n")]
        return set(re.findall(r"return rocisa::DataType::(\w+);", body))

    storage = returned("hipDataType_to_tensile_type") - {"None"}
    compute = returned("rocComputeType_to_tensile_type") - {"None"}
    # The complex inputs that accumulate in another complex type under the fp32 compute type
    # (isLowpComplex and roc2TensileType of tensile_host.cpp).
    host = HOST.read_text()
    narrow = host[host.index("inline bool isLowpComplex(") :]
    narrow = set(re.findall(r"type == rocisa::DataType::(\w+)", narrow[: narrow.index("}")]))
    start = host.index("rocisa::DataType roc2TensileType(rocblaslt_compute_type type,")
    widened = re.search(
        r"if\(type == rocblaslt_compute_f32 && isLowpComplex\(inputType\)\)\s*"
        r"return rocisa::DataType::(\w+);",
        host[start : host.index("\n    }\n", start)],
    ).group(1)
    assert narrow == {"ComplexHalf", "ComplexBFloat16"} and narrow <= storage
    assert widened == "ComplexFloat"
    for label, item in coverage.candidates().items():
        types = [DataType(t) for t in item["key"][:4]]
        a, b, d, c = (t.toName() for t in types)
        # A complex fp32 or fp64 input gives alpha and beta its own type (tensile_host.cpp).
        complex_alpha = types[3].isComplex() and c == a
        accumulated = a in narrow and c == widened
        reachable = {a, b, d} <= storage and (c in compute or complex_alpha or accumulated)
        assert reachable == (not item["api_unreachable"]), (label, a, b, d, c)
    assert any(item["api_unreachable"] for item in coverage.candidates().values())


# --- the gate ------------------------------------------------------------------------------


@needs_generator
def test_gate_requires_every_served_pair_with_its_logic_file(tmp_path):
    rows = [row(F16, "served"), row(BF16, "served"), row(I8, "excluded", "no instruction")]
    libs = every(tmp_path, "gfxX", [F16, BF16])
    # The headers the gate accepts name the label's types and the layout's transposes by
    # TensileLite's own type ids. The expectation is built here, not by the gate's derivation.
    data_type = importlib.import_module("tensilelite.Common.DataType").DataType
    for lib in libs:
        header = coverage._header(lib["logic_file"])[1]
        a, b, d, c = (data_type(t).value for t in coverage.candidates()[lib["type"]]["key"][:4])
        expected = dict(
            DataType=a,
            MacDataTypeA=a,
            MacDataTypeB=b,
            DataTypeA=a,
            DataTypeB=b,
            DestDataType=d,
            ComputeDataType=c,
            F32XdlMathOp=0,
            TransposeA=lib["layout"][0] != "N",
            TransposeB=lib["layout"][1] != "N",
            UseScaleAB="",
            UseScaleCD=False,
            MXBlockA=0,
            MXBlockB=0,
        )
        assert {key: header[key] for key in expected} == expected, (lib["type"], lib["layout"])
    report = coverage.report("gfxX", rows, libs, out_dir=tmp_path)
    assert report["passes"] and report["counts"]["covered"] == 8 and report["kind"] == "gate"
    assert report["excluded"][0]["reason"] == "no instruction"

    missing = libs[:-1] + [library(BF16, "TT", None, "failed")]
    report = coverage.report("gfxX", rows, missing, out_dir=tmp_path)
    assert not report["passes"]
    assert report["uncovered"] == [{"type": BF16, "layout": "TT", "outcome": "failed"}]
    # a deleted output, a shared file, a foreign file or a wrong header is not a library
    Path(libs[0]["logic_file"]).unlink()
    shared = [dict(lib, logic_file=libs[1]["logic_file"]) for lib in libs[1:4]]
    foreign = library(BF16, "NN", write_logic(tmp_path.parent, "gfxX", BF16, "NN"))
    wrong = library(BF16, "NT", write_logic(tmp_path / "w", "gfxX", BF16, "NT", TransposeB=False))
    report = coverage.report(
        "gfxX", rows, [libs[0], *shared, foreign, wrong, *libs[6:]], out_dir=tmp_path
    )
    problems = {(u["type"], u["layout"]): u.get("problem", "") for u in report["uncovered"]}
    assert "missing" in problems[(F16, "NN")]
    assert "is not gfxX f16->f16/f32 TN" in problems[(F16, "TN")]  # NT's file, reused
    assert "outside" in problems[(BF16, "NN")]
    assert "TransposeB" in problems[(BF16, "NT")]


def test_failing_verdicts_fail_even_with_every_library(tmp_path):
    for status in coverage.FAILING:
        rows = [row("a", "served"), row("z", status)]
        report = coverage.report("gfxX", rows, [], out_dir=tmp_path)
        assert not report["passes"] and report["reasons"][0].startswith(f"{status}: z NN")


def test_a_probe_is_labelled_and_an_empty_scope_fails(tmp_path):
    report = coverage.report("gfxX", [row("a", "excluded")])
    assert report["kind"] == "probe" and report["passes"] and "covered" not in report
    report = coverage.report("gfxX", [row("a", "excluded")], [], out_dir=tmp_path)
    assert not report["passes"] and "requires no library" in report["reasons"][-1]


def test_a_subset_scope_fails_on_its_own_types_only(tmp_path):
    rows = [row("a", "served"), row("g", "gap"), row("x", "excluded", "no instruction")]
    report = coverage.report("gfxX", rows, types={"a"})
    assert report["passes"] and not report["architecture_complete"]
    assert report["scope"] == "subset" and report["requested"] == ["a"]
    report = coverage.report("gfxX", rows, types={"a", "x"})
    assert not report["passes"] and report["reasons"] == [
        "requested but not served: x: no instruction"
    ]


# --- jobs ----------------------------------------------------------------------------------


def _job(**fields):
    base = {
        "schema": driver.SCHEMA,
        "source": "zero-shot",
        "arch": "gfxX",
        "out_dir": "/tmp/job",
        "scope": {"all_types": True, "types": ["a"]},
        "libraries": [],
    }
    return dict(base, **fields)


@pytest.mark.parametrize(
    "fields, words",
    [
        ({"libraries": None}, "list"),
        ({"libraries": [None]}, "list"),
        ({"scope": None}, "scope"),
        ({"scope": {"all_types": False, "types": []}}, "scope"),
        ({"schema": "kintsugi.zero-shot-job/9"}, "schema"),
        ({"source": "logic"}, "zero-shot"),
        ({"out_dir": None}, "output directory"),
        ({"mx_libraries": [{"type": "a", "layout": "NN"}]}, "rows name their MX case"),
        ({"libraries": [{"type": "a", "layout": "NN", "mx": "a case"}]}, "rows name none"),
    ],
)
def test_a_malformed_job_is_refused(fields, words):
    with pytest.raises(coverage.JobError, match=words):
        coverage.load_job(_job(**fields))


def test_a_job_outside_its_record_directory_is_refused(tmp_path):
    with pytest.raises(coverage.JobError, match="outside"):
        coverage.load_job(_job(out_dir=str(tmp_path.parent)), tmp_path)


def test_cli_refuses_a_null_library_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(coverage, "_MATRIX", {"gfxX": [row("a", "served")]})
    monkeypatch.setattr(coverage, "_MX", {"gfxX": {}})
    (tmp_path / "job.json").write_text(json.dumps({"arch": "gfxX", "libraries": None}))
    assert coverage.main(["--arch", "gfxX", "--job", str(tmp_path / "job.json")]) == 2
    assert "zero-shot" in capsys.readouterr().err
    # A well-formed job of another architecture is refused as plainly.
    (tmp_path / "other.json").write_text(json.dumps(_job(arch="gfxY")))
    assert coverage.main(["--arch", "gfxX", "--job", str(tmp_path / "other.json")]) == 2
    assert capsys.readouterr().err == "coverage: --job is for gfxY, not gfxX\n"


def test_the_cli_prints_the_report_it_writes_and_with_v_every_verdict(
    tmp_path, monkeypatch, capsys
):
    """A schema 1 job, which the gate takes with a note. The lines the command prints are the
    counts, notes and reasons of the report it writes; ``-v`` adds a line per type and layout."""
    told = (("a", "served", "r"), ("g", "gap", "Origami does not model it"))
    rows = [row(label, status, reason) for label, status, reason in told]
    monkeypatch.setattr(coverage, "matrix", lambda arch, progress=None, workers=1: rows)
    legacy = {
        "schema": coverage.JOB_SCHEMAS[0],
        "source": "zero-shot",
        "arch": "gfxX",
        "library_free": {"audit_dir": str(tmp_path / "audit")},
        "libraries": [],
    }
    (tmp_path / "job.json").write_text(json.dumps(legacy))
    command = ["--arch", "gfxX", "--job", str(tmp_path / "job.json")]
    assert coverage.main([*command, "--output", str(tmp_path / "gate.json")]) == 1
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert not gate["passes"] and gate["kind"] == "gate" and "schema 1 job" in gate["notes"][0]
    # Each count of the report is in the line, under the word a person reads for it.
    said = {
        "served": "{} supported, ",
        "gap": "{} not buildable, ",
        "inconclusive": "{} undetermined, ",
        "excluded": "{} not supported, ",
        "error": "{} check error); ",
        "required_libraries": "{} libraries required in scope, ",
        "covered": "{} built, ",
        "uncovered": "{} missing: FAIL",
    }
    assert list(gate["counts"]) == list(said)
    counts = "".join(said[name].format(count) for name, count in gate["counts"].items())
    head = [
        f"gfxX problem-type coverage check of the job ({gate['scope']}): "
        f"{gate['candidates']} data types of the architecture ({counts}"
    ]
    # The MX line holds every count of the MX report too, each in its place.
    cases = gate["mx"]["counts"]
    assert list(cases) == [
        "api_refused",
        "served",
        "gap",
        "inconclusive",
        "error",
        "excluded",
        "conditional",
        "custom_kernel",
    ]
    head.append(
        f"  MX cases of the architecture: {cases['served']} supported, {cases['gap']} not "
        f"buildable, {cases['inconclusive']} undetermined, {cases['excluded']} not supported "
        f"({cases['custom_kernel']} of them left to a hand-written kernel), {cases['error']} "
        f"check error, {cases['api_refused']} refused by the hipBLASLt API; "
        f"{cases['conditional']} accepted by the API only under a condition; "
        f"{len(gate['mx']['required'])} MX libraries required in scope, "
        f"{len(gate['mx']['uncovered'])} missing"
    )
    head += [f"  note: {note}" for note in gate["notes"]]
    # A line gives the label a reason of the report starts with in the printed word.
    labels = {"gap": "not buildable", "uncovered": "no built library"}
    labels["forms not probed"] = "variants not checked"

    def printed(text):
        label, _, rest = text.partition(": ")
        return f"{labels[label]}: {rest}" if label in labels else text

    assert {reason.partition(": ")[0] for reason in gate["reasons"]} == {"gap", "uncovered"}
    assert "forms not probed: ask for the variants" in gate["incomplete"]
    tail = [f"  architecture incomplete: {printed(item)}" for item in gate["incomplete"]]
    tail += [f"  {printed(reason)}" for reason in gate["reasons"]]
    assert "  not buildable: g NN: Origami does not model it" in tail
    assert "  no built library: a NN" in tail
    assert "  architecture incomplete: variants not checked: ask for the variants" in tail
    assert gate["reasons"] and capsys.readouterr().out.splitlines() == head + tail
    # Without --output nothing is written, and -v lists each verdict between the two parts.
    assert coverage.main([*command, "-v"]) == 1
    words = {"served": "supported", "gap": "not buildable"}
    listing = [
        f"  {words[status]:14} {label} {layout}: {reason}"
        for label, status, reason in told
        for layout in coverage.LAYOUTS
    ]
    assert capsys.readouterr().out.splitlines() == head + listing + tail
    assert sorted(path.name for path in tmp_path.iterdir()) == ["gate.json", "job.json"]


STATUS_COUNTS = {"served": 47, "gap": 1, "inconclusive": 2, "excluded": 85, "error": 3}
STATUSES = "47 supported, 1 not buildable, 2 undetermined, 85 not supported, 3 check error"


@pytest.mark.parametrize(
    "report, line",
    [
        # Without a job nothing is built or missing.
        (
            {"kind": "probe", "counts": {**STATUS_COUNTS, "required_libraries": 195}},
            f"gfxX support check (no job): 138 data types of the architecture ({STATUSES}); "
            "195 libraries required in scope: PASS",
        ),
        (
            {
                "kind": "gate",
                "scope": "subset",
                "passes": False,
                "counts": {
                    **STATUS_COUNTS,
                    "required_libraries": 195,
                    "covered": 173,
                    "uncovered": 22,
                    "required_forms": 9,
                    "covered_forms": 7,
                    "uncovered_forms": 2,
                },
            },
            "gfxX problem-type coverage check of the job (subset): 138 data types of the "
            f"architecture ({STATUSES}); 195 libraries required in scope, 173 built, 22 missing "
            "(with the libraries of variants); 9 variant and transpose pairs required in scope, "
            "7 covered, 2 missing: FAIL",
        ),
        # A count the line has no words for is printed by its name; one that is absent is left out.
        (
            {"kind": "gate", "scope": "architecture", "counts": {"served": 1, "later": 4}},
            "gfxX problem-type coverage check of the job (architecture): 138 data types of the "
            "architecture (1 supported); later 4: PASS",
        ),
        (
            {"kind": "gate", "scope": "architecture", "counts": {}},
            "gfxX problem-type coverage check of the job (architecture): 138 data types of the "
            "architecture: PASS",
        ),
        # With one of each, the nouns are singular.
        (
            {
                "kind": "gate",
                "scope": "subset",
                "candidates": 1,
                "counts": {
                    "required_libraries": 1,
                    "covered": 1,
                    "uncovered": 0,
                    "required_forms": 1,
                },
            },
            "gfxX problem-type coverage check of the job (subset): 1 data type of the "
            "architecture; 1 library required in scope, 1 built, 0 missing (with the libraries "
            "of variants); 1 variant and transpose pair required in scope: PASS",
        ),
    ],
)
def test_the_first_line_says_every_count_of_a_report_in_words(report, line):
    assert coverage.headline("gfxX", {"candidates": 138, "passes": True, **report}) == line
    assert list(coverage.STATUS_WORDS) == list(STATUS_COUNTS)  # one word per status, in order


@pytest.mark.parametrize(
    "text, line",
    [
        ("gap: g NN: Origami does not model it", "not buildable: g NN: Origami does not model it"),
        ("inconclusive: g NT", "undetermined: g NT"),
        ("error: g TT: toolchain: x", "check error: g TT: toolchain: x"),
        ("uncovered: a NN", "no built library: a NN"),
        ("uncovered form: a+B=1 NN: failed", "no built library for the variant: a+B=1 NN: failed"),
        ("requested but not served: a: r", "requested but not supported: a: r"),
        ("forms not probed: ask for the variants", "variants not checked: ask for the variants"),
        # Any other text is printed as the report holds it.
        ("the job's scope requires no library: nothing was gated",) * 2,
        ("served: a NN",) * 2,
        ("gap",) * 2,
    ],
)
def test_a_printed_reason_starts_with_the_word_a_person_reads(text, line):
    assert coverage.said(text) == line


@needs_generator
def test_a_schema_1_job_is_translated_and_still_checked(tmp_path):
    out = tmp_path / "work"
    legacy = {
        "schema": coverage.JOB_SCHEMAS[0],
        "source": "zero-shot",
        "arch": "gfxX",
        "library_free": {"audit_dir": str(out / "audit")},
        "libraries": [
            library("fp8", "NN", write_logic(out, "gfxX", "f8->b8/f32", "NN")),
            library("int8", "NN", str(out / "gone.yaml")),
        ],
    }
    libraries, scope, out_dir, notes = coverage.load_job({"result": legacy}, tmp_path)
    assert scope is None and "schema 1" in notes[0]
    assert [lib["type"] for lib in libraries] == ["f8->b8/f32", I8]
    rows = [row("f8->b8/f32", "served"), row(I8, "served")]
    report = coverage.report("gfxX", rows, libraries, out_dir=out_dir)
    assert report["covered"] == [["f8->b8/f32", "NN"]] and report["counts"]["uncovered"] == 7
    with pytest.raises(coverage.JobError, match="translation"):
        coverage.load_job(dict(legacy, libraries=[library("fp9", "NN")]))


@needs_generator
def test_build_gate_job_mcp_and_cli_agree(tmp_path, monkeypatch, capsys):
    """Every worker succeeds, but a known gap keeps the job from being accepted."""
    rows = [row(F16, "served"), row(BF16, "gap", "Origami does not model it")]
    monkeypatch.setattr(coverage, "_MATRIX", {"gfxX": rows})
    monkeypatch.setattr(coverage, "_MX", {"gfxX": {}})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfxX": []})

    def worker(arch, label, layout, out_dir, deny, options):
        audit = Path(out_dir) / "audit" / f"{label}{layout}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text("{}")
        return {
            "type": label,
            "layout": layout,
            "outcome": "built",
            "logic_file": write_logic(out_dir, arch, label, layout),
            "file_read_audit": {"file": str(audit), "clean": True, "violations": 0},
        }

    class Pool:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def submit(self, function, *args):
            future = Future()
            future.set_result(worker(*args))
            return future

    monkeypatch.setattr(driver, "ProcessPoolExecutor", Pool)
    out = tmp_path / "job"
    result = driver.build_all("gfxX", out, progress=lambda _m: None)
    assert result["outcome"] == "partial" and not result["coverage"]["passes"]
    assert result["scope"] == {"all_types": True, "types": [F16]}
    assert json.loads((out / "scope.json").read_text()) == result["scope"]
    saved = json.loads((out / "zero-shot-job.json").read_text())

    server = Server(tmp_path, library_free=True)

    class Job:
        def describe(self):
            return {"state": "succeeded", "result": saved}

    monkeypatch.setattr(server.jobs, "get", lambda _id: Job())
    gated = server.handlers.call("kintsugi_problem_type_support", {"job_id": "j"})
    cli_out = tmp_path / "cli.json"
    code = coverage.main(
        ["--arch", "gfxX", "--job", str(out / "zero-shot-job.json"), "--output", str(cli_out)]
    )
    cli = json.loads(cli_out.read_text())
    assert code == 1
    for report in (gated, cli):
        for key in ("passes", "reasons", "counts", "covered", "scope"):
            assert report[key] == result["coverage"][key], key
    assert result["coverage"]["counts"]["covered"] == 4
    assert result["coverage"]["reasons"] == [
        f"gap: {BF16} {layout}: Origami does not model it" for layout in coverage.LAYOUTS
    ]
    # Asked for the forms too, the command probes without a job and -v lists, after the
    # verdict of each type and layout, the verdict of each form.
    form = {
        "type": F16,
        "variant": "OutputAmaxD",
        "class": "amax",
        "label": f"{F16}+OutputAmaxD",
        "status": "scoped",
        "layouts": {"NN": "refused", "TN": "scoped"},
        "reasons": {"NN": "TensileLite refuses it", "TN": "legal on gfxX"},
    }
    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(coverage, "variant_rows", lambda arch, progress=None, workers=1: [form])
        probe_out = tmp_path / "probe.json"
        code = coverage.main(["--arch", "gfxX", "--variants", "-v", "--output", str(probe_out)])
    probe = json.loads(probe_out.read_text())
    assert probe["kind"] == "probe" and probe["variants"]["rows"] == [form]
    assert code == 1 and not probe["passes"]  # one type is a gap
    lines = capsys.readouterr().out.splitlines()
    head = "gfxX support check (no job): 2 data types of the architecture (1 supported, "
    assert lines[0].startswith(head + "1 not buildable, ")
    at = lines.index(f"  variant {'refused':11} {F16}+OutputAmaxD NN: TensileLite refuses it")
    assert lines[at + 1] == f"  variant {'scoped':11} {F16}+OutputAmaxD TN: legal on gfxX"
    last = coverage.LAYOUTS[-1]
    assert lines[at - 1] == f"  {'not buildable':14} {BF16} {last}: Origami does not model it"


# --- MCP -----------------------------------------------------------------------------------


class _Job:
    def __init__(self, state, result):
        self.summary = {"state": state, "result": result}

    def describe(self):
        return self.summary


def test_mcp_type_coverage_reports_and_refuses_unscoped_jobs(tmp_path, monkeypatch):
    assert "kintsugi_problem_type_support" in {tool["name"] for tool in TOOLS}
    rows = [row("a", "served"), row("c", "excluded", "no instruction")]
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx1201": rows})
    monkeypatch.setattr(coverage, "_MX", {"gfx1201": {}})
    server = Server(tmp_path, library_free=True)
    report = server.handlers.call("kintsugi_problem_type_support", {"arch": "gfx1201"})
    assert report["kind"] == "probe"
    assert report["required"] == [["a", layout] for layout in coverage.LAYOUTS]
    unscoped = dict(_job(arch="gfx1201"), scope=None)
    jobs = {"old": _Job("succeeded", unscoped), "busy": _Job("running", None)}
    monkeypatch.setattr(server.jobs, "get", jobs.__getitem__)
    with pytest.raises(InvalidArguments, match="scope"):
        server.handlers.call("kintsugi_problem_type_support", {"job_id": "old"})
    with pytest.raises(InvalidArguments, match="arch, job_id"):
        server.handlers.call("kintsugi_problem_type_support", {})
    with pytest.raises(InvalidArguments, match="running"):
        server.handlers.call("kintsugi_problem_type_support", {"arch": "gfx1201", "job_id": "busy"})
    with pytest.raises(InvalidArguments, match="gfx1201"):
        server.handlers.call("kintsugi_problem_type_support", {"arch": "gfx942", "job_id": "old"})


def _parse(server, **arguments):
    return server.handlers.call(
        "kintsugi_parse_request",
        dict({"description": "library", "mode": "library"}, **arguments),
    )


STATED = ["i8->i32/i32", "i8->i8/i32", "i8->bf16/f32", F16, "f8->bf16/f32", "f8n->bf16/f32"]
SCALED = (
    ({"a_type": "fp8", "scale_ab": True}, "scale_ab=True"),
    ({"a_type": "mxfp8"}, "mx=True"),
)


def _stated_server(tmp_path, monkeypatch, typed):
    """A server over six rows of the typed table. With ``typed`` each row has its table key,
    as listing the forms of a type needs it."""
    rows = [
        row(label, "excluded" if label in ("i8->bf16/f32", "f8n->bf16/f32") else "served", "why")
        for label in STATED
    ]
    for item in rows:
        item["ranked_by_origami"] = True
        if typed:
            item["key"] = list(coverage.candidates()[item["type"]]["key"])
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx1201": rows, "gfx942": rows})
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    monkeypatch.setattr(coverage, "_MX", {"gfx1201": {}, "gfx942": {}})
    # Rows probed from a hand-made matrix stay out of an on-disk cache.
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", True)
    return Server(tmp_path, library_free=True)


def _never_plain(server, reason):
    """A scaled and an MX request get a question with ``reason`` and no library."""
    for arguments, field in SCALED:
        scaled = _parse(server, arch="gfx1201", **arguments)
        assert not scaled["ready"] and scaled["data_types"]["served"] == []
        assert scaled["next_tool"] is None
        (question,) = scaled["questions"]
        assert field in question and reason(field) in question, question
        built = server.handlers.call(
            "kintsugi_build_library", dict(arguments, arch="gfx1201", description="library")
        )
        assert built["needs_input"] == scaled["questions"] and not server.jobs.jobs


@needs_generator
@pytest.mark.parametrize("forms", ["empty", "empty-typed", "unlistable", "probed"])
def test_mcp_never_substitutes_a_type_the_person_stated(tmp_path, monkeypatch, forms):
    """With ``empty`` no form of these types has a kernel (with ``-typed`` the rows have their
    table key). With ``unlistable`` the rows have no table key, so listing their forms fails.
    With ``probed`` the forms of typed rows are probed here."""
    server = _stated_server(tmp_path, monkeypatch, typed=forms in ("empty-typed", "probed"))
    if forms.startswith("empty"):
        monkeypatch.setattr(coverage, "_VARIANTS", {"gfx1201": [], "gfx942": []})
    stated = _parse(server, arch="gfx1201", a_type="int8", d_type="bf16", compute_type="fp32")
    assert not stated["ready"] and stated["data_types"]["served"] == []
    assert stated["data_types"]["not_served"][0]["type"] == "i8->bf16/f32"
    no_row = _parse(server, arch="gfx1201", a_type="fp16", d_type="bf16")
    assert not no_row["ready"] and "typed-GEMM" in no_row["questions"][0]
    for arguments in ({"a_type": "int32"}, {"a_type": "fp16", "b_type": "fp8"}):
        unknown = _parse(server, arch="gfx1201", **arguments)  # no KeyError
        assert not unknown["ready"] and unknown["data_types"]["not_served"][0]["status"]
    if forms.startswith("empty"):
        _never_plain(server, lambda field: f"No library the build generates has {field}")
        assert coverage._VARIANTS["gfx1201"] == []  # read, not probed again
    elif forms == "unlistable":
        _never_plain(
            server, lambda field: "The build cannot list its variants (list index out of range)"
        )
    else:
        # The A/B scaling forms of the fp8 type were probed in every layout, and none has a kernel.
        _never_plain(
            server,
            lambda field: (
                "The support checks refuse UseScaleAB="
                if field.startswith("scale_ab")
                else f"No library the build generates has {field}"
            ),
        )
        fp8 = "f8->bf16/f32"
        listed = {
            item["variant"]: item for item in coverage._VARIANTS["gfx1201"] if item["type"] == fp8
        }
        # These rows name no matrix instruction to seed a search with, so no kernel is tried.
        untried = {"unresolved": {"reason": "no kernel tried", "pairs": len(coverage.LAYOUTS)}}
        assert set(coverage.LAYOUTS) == {"NN", "NT", "TN", "TT"}
        only = coverage.buildable("gfx1201", types=[fp8])
        assert "scale" not in only["classes"]
        for name in ("UseScaleAB=Scalar", "UseScaleAB=Vector"):
            found = listed[name]
            assert found["class"] == "scale" and found["label"] == f"{fp8}+{name}"
            assert found["layouts"] == dict.fromkeys(coverage.LAYOUTS, "unresolved"), found
            assert found["reasons"] == dict.fromkeys(coverage.LAYOUTS, "no kernel tried"), found
            assert only["not_buildable"]["scale"][name] == untried
    open_ = _parse(server, arch="gfx1201", a_type="int8")
    assert open_["ready"] and set(open_["data_types"]["served"]) == {"i8->i32/i32", "i8->i8/i32"}
    fnuz = _parse(server, arch="gfx942", a_type="fp8", d_type="bf16")
    assert fnuz["data_types"]["not_served"][0]["type"] == "f8n->bf16/f32"


STATED_FIELDS = {
    "i8->i32/i32": dict(DataType="I8", DestDataType="I", ComputeDataType="I"),
    "i8->i8/i32": dict(DataType="I8", DestDataType="I8", ComputeDataType="I"),
    "i8->bf16/f32": dict(DataType="I8", DestDataType="B", ComputeDataType="S"),
    F16: dict(DataType="H", DestDataType="H", ComputeDataType="S"),
    "f8->bf16/f32": dict(DataType="F8", DestDataType="B", ComputeDataType="S"),
    "f8n->bf16/f32": dict(DataType="F8N", DestDataType="B", ComputeDataType="S"),
}


@needs_generator
def test_the_stated_rows_have_the_fields_of_the_typed_gemm_table():
    for label, expected in STATED_FIELDS.items():
        found = coverage.fields(label)
        assert {name: found[name] for name in expected} == expected


LOOKUP_ERRORS = [
    IndexError("no key of this row"),
    KeyError("kernel_family"),
    OSError("no cache file"),
    RuntimeError("the probe died"),
    ValueError("no such form"),
    ImportError("no generator"),
]


def _unlistable(tmp_path, monkeypatch, error):
    """A server whose form list raises ``error``, and the architectures it was asked for."""
    server = _stated_server(tmp_path, monkeypatch, typed=False)
    calls = []

    def unlistable(arch, *args, **kwargs):
        calls.append(arch)
        raise error

    monkeypatch.setattr(coverage, "variant_rows", unlistable)
    return server, calls


@pytest.mark.parametrize("error", LOOKUP_ERRORS)
def test_a_form_list_that_cannot_be_read_is_a_question_not_a_plain_library(
    tmp_path, monkeypatch, error
):
    """Runs without the generator. The fields and the fp8 encoding of the rows are given."""
    monkeypatch.setattr(coverage, "fields", lambda label: dict(STATED_FIELDS[label]))
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    server, calls = _unlistable(tmp_path, monkeypatch, error)
    _never_plain(server, lambda field: f"The build cannot list its variants ({error})")
    assert calls == ["gfx1201"] * 2 * len(SCALED)  # each parse and each build


@needs_generator
@pytest.mark.parametrize("error", LOOKUP_ERRORS)
def test_a_form_list_that_cannot_be_read_leaves_a_plain_request_alone(tmp_path, monkeypatch, error):
    server, calls = _unlistable(tmp_path, monkeypatch, error)
    _never_plain(server, lambda field: f"The build cannot list its variants ({error})")
    asked = len(calls)
    # The types themselves are still read, without the form list.
    open_ = _parse(server, arch="gfx1201", a_type="int8")
    assert open_["ready"] and set(open_["data_types"]["served"]) == {"i8->i32/i32", "i8->i8/i32"}
    assert len(calls) == asked == 2 * len(SCALED)


# --- tool failures -------------------------------------------------------------------------


@needs_generator
def test_a_failing_assembler_stops_the_enumeration():
    env = dict(os.environ, Tensile_ASM_COMPILER_LAUNCHER="/bin/false")
    run = subprocess.run(
        [sys.executable, "-B", "-m", "kintsugi.advisor.zeroshot.coverage", "--arch", "gfx1201"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        cwd=Path(coverage.__file__).resolve().parents[3],
    )
    assert run.returncode == 2, run.stdout + run.stderr
    assert "assemble" in run.stderr


@needs_generator
def test_a_tool_failure_after_preflight_is_an_error_not_an_exclusion(monkeypatch):
    from kintsugi.advisor.zeroshot import oracle, synth

    def broken(self, certificate):
        raise oracle.ToolError("launcher died")

    monkeypatch.setattr(oracle.Oracle, "assembles", broken)
    assert coverage.probe("gfx1201", F16)["status"] == "error"
    monkeypatch.undo()

    def refuses(*_a, **_k):
        raise ValueError("scorer init failed")

    monkeypatch.setattr(synth, "Synthesis", refuses)
    verdict = coverage.probe("gfx1201", "f8->bf16/f32")
    assert verdict["status"] == "gap" and "scorer init failed" in verdict["reason"]


def scripted(patch, legal=lambda kernel, index: True, assembles=lambda kernel: None, refuse=None):
    """Put an oracle that answers from a script in the place of TensileLite and the assembler.

    ``legal(kernel, index)`` is True or TensileLite's reason against the ``index``-th kernel of
    a batch, ``assembles(kernel)`` None or the assembler's diagnostic, and ``refuse`` what
    TensileLite says of the problem type itself. The assembler knows every bare mnemonic."""
    from kintsugi.advisor.zeroshot import oracle

    class Scripted:
        def __init__(self, arch, ptype, **_):
            if refuse:
                raise oracle.ProblemRefused(refuse)

        def derive_many(self, kernels):
            answers = [legal(kernel, index) for index, kernel in enumerate(kernels)]
            return [
                SimpleNamespace(
                    legal=answer is True, reasons=[] if answer is True else [answer], kernel=kernel
                )
                for kernel, answer in zip(kernels, answers)
            ]

        def assembles(self, certificate):
            return assembles(certificate.kernel)

        def instruction(self, shape, mx_block=0):
            return "v_mfma_f32_16x16x16_f16", None

    patch.setattr(oracle, "Oracle", Scripted)


@needs_generator
def test_a_probe_says_what_stopped_it(monkeypatch):
    from kintsugi.advisor.zeroshot import oracle, scoring, synth

    fp32 = next(
        label for label, found in coverage.candidates().items() if found["key"] == ["S"] * 4
    )
    shapes = coverage.mi_shapes(coverage.candidates()[F16]["fields"])
    # Every kernel is legal and none assembles, for a reason that is not about the instruction.
    # No capability rule explains it, so the type is neither served nor excluded.
    with monkeypatch.context() as patch:
        scripted(patch, assembles=lambda kernel: "error: operand out of range")
        verdict = coverage.probe("gfx1201", F16)
    assert (verdict["status"], verdict["served"]) == ("inconclusive", False)
    assert verdict["refusals"] == {
        str(shape): ("inconclusive", "error: operand out of range") for shape in shapes
    }
    assert verdict["reason"] == (
        f"no kernel assembled for {len(shapes)} instruction(s) and no capability rule explains "
        f"{len(shapes)} of them; {shapes[0]}: error: operand out of range"
    )
    # A type with vector arithmetic falls back to MAC kernels. TensileLite's tables refuse its
    # matrix instructions, the first MAC seed of each batch is illegal and no other assembles.
    seeds = len(synth.seed_genomes("mac")[:96])

    def legal(kernel, index):
        if kernel["MatrixInstruction"]:
            return "MatrixInstruction not supported for these types"
        return "ThreadTile too wide" if index == 0 else True

    with monkeypatch.context() as patch:
        scripted(patch, legal, assembles=lambda kernel: "error: no such register")
        verdict = coverage.probe("gfx1201", fp32)
    tables = coverage.mi_shapes(coverage.candidates()[fp32]["fields"])
    assert verdict["status"] == "inconclusive" and set(verdict["refusals"]) == {
        *map(str, tables),
        "MAC",
    }
    assert all(verdict["refusals"][str(shape)][0] == "tensilelite" for shape in tables)
    assert verdict["refusals"]["MAC"] == (
        "inconclusive",
        f"none of {seeds} starting MAC kernels is legal and assembles: ['ThreadTile too wide']",
    )
    assert verdict["reason"].endswith(
        f"no capability rule explains 1 of them; MAC: none of {seeds} starting MAC kernels is legal "
        "and assembles: ['ThreadTile too wide']"
    )
    # A kernel that assembles but that the scorer cannot rank is a gap, not a served type.
    with monkeypatch.context() as patch:
        scripted(patch)
        patch.setattr(coverage, "_SCORER", {})  # what preflight records ends with this block
        patch.setattr(
            scoring, "probe_native", lambda arch: {"available": False, "detail": "no scorer"}
        )
        coverage.preflight("gfx1201")  # asks the scorer, as an enumeration does first
        verdict = coverage.probe("gfx1201", F16)
    assert (verdict["status"], verdict["legal_matrix_instruction"]) == ("gap", shapes[0])
    assert verdict["reason"] == (
        "legal on gfx1201 (kernel assembles), but origami-score cannot rank for it: no scorer"
    )

    # A tool that fails once synthesis has started is an error of the run, like one that
    # fails before it.
    def launcher_died(*_arguments, **_options):
        raise oracle.ToolError("the assembler could not run: launcher died")

    with monkeypatch.context() as patch:
        scripted(patch)
        patch.setattr(coverage, "_SCORER", {})  # no recorded answer, so taken as available
        patch.setattr(synth, "Synthesis", launcher_died)
        verdict = coverage.probe("gfx1201", F16)
    assert (verdict["status"], verdict["reason"]) == (
        "error",
        "toolchain: the assembler could not run: launcher died",
    )
    # A problem type TensileLite refuses outright is excluded, in every layout.
    with monkeypatch.context() as patch:
        scripted(patch, refuse="TensileLite refused the problem type: no such layout")
        verdict = coverage.probe("gfx1201", F16, "TT")
    assert (verdict["status"], verdict["layout"]) == ("excluded", "TT")
    assert verdict["reason"] == "TensileLite refused the problem type: no such layout"
    assert verdict["layout_independent"] is True


def test_the_target_rule_is_the_whole_sentence_about_the_type_and_another_target():
    rule = "T1/T2 kernels are supported only on archA"
    assert coverage._other_target(rule, "archB", "T1")
    assert coverage._other_target(rule, "archB", "T2")
    assert not coverage._other_target(rule, "archA", "T1")  # the target the rule names
    assert not coverage._other_target(rule, "archB", "T")  # a type the rule does not name
    assert not coverage._other_target(rule, "archB", "T1/T2")
    for other in (f"reject: {rule}", f"{rule} with WMMA", rule.replace("kernels", "inputs")):
        assert not coverage._other_target(other, "archB", "T1")


def _target_rule():
    """TensileLite's sentence for the data types it writes kernels of for one target only, the
    labels of the candidates with such a type, and that target."""
    source = Path(importlib.import_module("tensilelite.SolutionStructs.Solution").__file__)
    [words] = set(re.findall(r'"([^"\n]* kernels are supported only on \w+)"', source.read_text()))
    rule = coverage._TARGET_REFUSAL.fullmatch(words)
    labels = [
        label
        for label, found in coverage.candidates().items()
        if found["fields"]["DataType"] in rule["types"].split("/")
    ]
    return words, labels, rule["target"]


@needs_generator
def test_a_type_tensilelite_writes_for_another_target_only_is_excluded(monkeypatch):
    words, labels, target = _target_rule()
    assert sorted(coverage.candidates()[label]["key"] for label in labels) == [
        ["CBF", "CBF", "C", "C"],
        ["CBF", "CBF", "CBF", "C"],
        ["CH", "CH", "C", "C"],
        ["CH", "CH", "CH", "C"],
    ]
    assert target != "gfx1201"

    def probe(label, legal, arch="gfx1201"):
        # The capability rules that come before the search ask the compiler. They are not
        # the subject here, and the compiler may not know the rule's own target.
        with monkeypatch.context() as patch:
            scripted(patch, legal)
            patch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
            patch.setattr(coverage, "asm_caps", lambda arch: {})
            return coverage.probe(arch, label)

    def undetermined(verdict, shapes, why):
        assert (verdict["status"], verdict["served"]) == ("inconclusive", False)
        assert verdict["refusals"] == {str(shape): ("inconclusive", why) for shape in shapes}
        assert verdict["reason"] == (
            f"no kernel assembled for {len(shapes)} instruction(s) and no capability rule "
            f"explains {len(shapes)} of them; {shapes[0]}: {why}"
        )

    for label in labels:
        shapes = coverage.mi_shapes(coverage.candidates()[label]["fields"])
        assert len(shapes) > 1
        # The rule refuses every kernel of every instruction.
        verdict = probe(label, lambda kernel, index: words)
        assert (verdict["status"], verdict["layout_independent"]) == ("excluded", True)
        assert verdict["refusals"] == {str(shape): ("target", words) for shape in shapes}
        assert verdict["reason"] == (
            "TensileLite writes no kernel of these types for gfx1201; TensileLite's generator "
            f"refused {shapes[0]}: {words}"
        )

        def last(other, shapes=shapes):
            return lambda kernel, index: (
                words if kernel["MatrixInstruction"][:4] == shapes[-1] else other
            )

        # Its tables refuse the other instructions. The reason given is the generator's rule.
        verdict = probe(label, last("Invalid WMMA configuration"))
        kinds = {shape: kind for shape, (kind, _) in verdict["refusals"].items()}
        assert kinds == {
            **dict.fromkeys(map(str, shapes[:-1]), "tensilelite"),
            str(shapes[-1]): "target",
        }
        assert verdict["status"] == "excluded" and verdict["reason"].endswith(
            f"TensileLite's generator refused {shapes[-1]}: {words}"
        )
        # A refusal of another instruction that nothing explains leaves the type undetermined.
        verdict = probe(label, last("LoopIters too small"))
        assert verdict["status"] == "inconclusive"
        assert verdict["refusals"][str(shapes[-1])] == ("target", words)
        assert verdict["refusals"][str(shapes[0])] == ("inconclusive", "LoopIters too small")
        # So does one kernel of an instruction that the rule did not refuse, wherever it
        # stands among the kernels tried. The reason shown is that kernel's.
        for place in (0, 1):
            verdict = probe(
                label,
                lambda kernel, index, place=place: (
                    "LoopIters too small" if index == place else words
                ),
            )
            undetermined(verdict, shapes, "LoopIters too small")
        # The rule names the target that is probed.
        undetermined(probe(label, lambda kernel, index: words, arch=target), shapes, words)
        # A sentence of the same form about a kernel feature names no data type of the problem.
        feature = f"StreamK kernels are supported only on {target}"
        undetermined(probe(label, lambda kernel, index: feature), shapes, feature)
        # The rule's words inside a longer reason are not the rule.
        longer = f"{words} with WMMA"
        undetermined(probe(label, lambda kernel, index: longer), shapes, longer)
    # A type the rule does not name.
    shapes = coverage.mi_shapes(coverage.candidates()[F16]["fields"])
    undetermined(probe(F16, lambda kernel, index: words), shapes, words)


@needs_generator
def test_a_toolchain_that_cannot_answer_stops_the_enumeration_with_its_reason(monkeypatch):
    real = subprocess.run

    def answering(answer):
        def run(command, *arguments, **options):
            if "--cuda-device-only" not in command:  # not the question about HIP's headers
                return real(command, *arguments, **options)
            if isinstance(answer, Exception):
                raise answer
            return subprocess.CompletedProcess(command, 0, answer, "")

        return run

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", answering(OSError("no such compiler")))
        with pytest.raises(
            coverage.CoverageError,
            match="cannot read HIP's fp8 encoding for gfxF: no such compiler",
        ):
            coverage.fp8_encodings("gfxF")
        patch.setattr(subprocess, "run", answering("#define __HIP__ 1\n"))
        with pytest.raises(
            coverage.CoverageError, match="HIP's headers define no fp8 encoding for gfxF"
        ):
            coverage.fp8_encodings("gfxF")
    # A ROCm installation that TensileLite's lookup cannot use is the same failure of the tool.
    from tensilelite._rocm import TensileLiteRuntimeError
    from tensilelite.Toolchain import Validators

    def unusable(*_components):
        raise TensileLiteRuntimeError("ROCm installation not found.")

    with monkeypatch.context() as patch:
        patch.setattr(Validators, "validateToolchain", unusable)
        with pytest.raises(
            coverage.CoverageError,
            match="cannot read HIP's fp8 encoding for gfxF: ROCm installation not found",
        ):
            coverage.fp8_encodings("gfxF")
    # The compiler answers and the assembler refuses the first fp32 kernel TensileLite writes.
    with monkeypatch.context() as patch:
        scripted(patch, assembles=lambda kernel: "error: unknown token in expression")
        with pytest.raises(
            coverage.CoverageError,
            match="the gfx1201 assembler refused TensileLite's fp32 MAC kernel: "
            "error: unknown token in expression",
        ):
            coverage.preflight("gfx1201")
    # Asked about a bare mnemonic, an assembler that cannot be run or that gives no diagnostic
    # is a failure of the tool, not an answer about the instruction.
    from kintsugi.advisor.zeroshot import oracle, synth

    shape, ptype = [16, 16, 16, 1], oracle.problem_type(BF16, "NN", False)
    assembler, capabilities = oracle.toolchain("gfx942")  # probed first, as the callers do
    plain = oracle.Oracle("gfx942", ptype, toolchain=(assembler, capabilities))

    def asked(answer):
        def run(command, *arguments, **options):
            if "assembler" not in command:  # not the question about the mnemonic
                return real(command, *arguments, **options)
            if isinstance(answer, Exception):
                raise answer
            return subprocess.CompletedProcess(command, 1, "", answer)

        return run

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", asked(OSError("no such assembler")))
        with pytest.raises(
            oracle.ToolError, match="the assembler could not run: no such assembler"
        ):
            plain.instruction(shape)
        patch.setattr(subprocess, "run", asked("warning: nothing to say\n"))
        with pytest.raises(
            oracle.ToolError, match="the assembler gave no diagnostic for a bare v_"
        ):
            plain.instruction(shape)
    with monkeypatch.context() as patch:
        patch.setattr(Validators, "validateToolchain", unusable)
        with pytest.raises(
            oracle.ToolError, match="the assembler could not run: ROCm installation not found"
        ):
            plain.instruction(shape)

    # So is an assembler that cannot be run on a kernel TensileLite wrote.
    class CannotRun(type(assembler)):
        def __call__(self, *_arguments, **_options):
            raise OSError("no such assembler")

    stuck = copy.copy(assembler)
    stuck.__class__ = CannotRun
    broken = oracle.Oracle("gfx942", ptype, toolchain=(stuck, capabilities))
    certificate = broken.derive(synth.mi_probe(shape))
    assert certificate.legal
    with pytest.raises(oracle.ToolError, match="the assembler could not run: no such assembler"):
        broken.assembles(certificate)
    # And an architecture TensileLite does not know has no toolchain to ask, probed or not.
    unknown = "TensileLite does not support ArchitectureName 'gfxNONE'"
    with pytest.raises(oracle.ToolError, match=unknown):
        oracle.toolchain("gfxNONE")
    with pytest.raises(oracle.ToolError, match=unknown):
        oracle.Oracle("gfxNONE", ptype)


# --- real matrices ---------------------------------------------------------------------------


def _verdicts(arch):
    return {item["type"]: item for item in coverage.matrix(arch)}


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_gfx1201_matrix_serves_mixed_outputs_and_complex_and_excludes_by_capability():
    verdicts = _verdicts("gfx1201")
    served = {label for label, item in verdicts.items() if item["status"] == "served"}
    assert {
        "f8->bf16/f32",
        "f8->f16/f32",
        "f8->f32/f32",
        "f8xb8->bf16/f32",
        "b8->bf16/f32",
        "f16->f32/f32",
        "bf16->f32/f32",
        "bf16->f16/f32",
        "f16->f8/f32",
        "i8->i8/i32",
        "f32c->f32c/f32c",
        "f64c->f64c/f64c",
    } <= served
    assert verdicts["f8->bf16/f32"]["kernel_family"]["family"] == "mi"
    for label in ("f8->bf16/f32", "f32c->f32c/f32c"):
        layouts = verdicts[label]["layouts"]
        assert set(layouts) == set(coverage.layouts(label))
        assert all(v["status"] == "served" for v in layouts.values()), layouts
    assert "OCP, not FNUZ" in verdicts["f8n->bf16/f32"]["reason"]
    assert "asmCaps" in verdicts["fp6->f32/f32"]["reason"]
    assert "invalid instruction" in verdicts["i8->bf16/f32"]["reason"]
    assert verdicts["f32->f32/xf32"]["status"] == "excluded"
    assert verdicts["4xi8->i32/i32"]["reason"].startswith("hipBLASLt API")
    report = coverage.report("gfx1201")
    assert report["passes"], report["reasons"]
    assert report["counts"]["served"] + report["counts"]["excluded"] == len(coverage.candidates())
    assert len(report["required"]) == 4 * (report["counts"]["served"] - 2) + 2 * 9


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_gfx1201_scaled_fp8_and_int8_variants_are_legal_and_scoped(monkeypatch):
    from kintsugi.advisor.zeroshot import axes, oracle

    real_search = coverage._search
    rows = {item["type"]: item for item in coverage.matrix("gfx1201")}
    for label, name, scaling in (
        ("f8->bf16/f32", "UseScaleAB=Scalar", {"UseScaleAB": "Scalar"}),
        (
            "f8->bf16/f32",
            "UseScaleAB=Vector+UseScaleCD",
            {"UseScaleAB": "Vector", "UseScaleCD": True},
        ),
        ("i8->i8/i32", "UseScaleAB=Vector", {"UseScaleAB": "Vector"}),
    ):
        seed = list(rows[label]["kernel_family"]["matrix_instruction"])  # a copy, the expectation
        instruction = rows[label]["kernel_family"]["matrix_instruction"]
        form = axes.form_of(f"{label}+{name}", "NN")
        assert form.fields == scaling and form.pins == {}
        searches, problems = [], []

        def search(oracle_, shapes, fma, **options):
            found = real_search(oracle_, shapes, fma, **options)
            problems.append((dict(oracle_.requested_type), fma))
            first, mi = [list(shape) for shape in shapes[:1]], found["mi"] and list(found["mi"])
            searches.append((first, options.get("grid"), options.get("pins"), dict(found, mi=mi)))
            return found

        monkeypatch.setattr(coverage, "_search", search)
        verdict = coverage._variant("gfx1201", rows[label], form, "NN", instruction)
        monkeypatch.setattr(coverage, "_search", real_search)
        assert verdict[0] == "scoped" and form.cls == "scale", verdict
        # The probe's one search starts with the type's own instruction, which assembles, so
        # no other instruction and no grid stood in for it.
        assert [call[:3] for call in searches] == [([seed], False, {})]
        # ... of the scaled problem, with no fused multiply-add kernel beside it.
        assert problems == [(dict(oracle.problem_type(label, "NN", False), **scaling), False)]
        plain = oracle.problem_type(label, "NN", False)
        assert all(plain.get(key) != value for key, value in scaling.items())
        assert seed and searches[0][3]["mi"] == seed, (label, name, searches)
        assert list(rows[label]["kernel_family"]["matrix_instruction"]) == seed
        # With the kernel the type itself is served with, no other instruction, and no
        # other tile or depth of the grid, stands in for it.
        ptype = dict(oracle.problem_type(label, "NN", False), **scaling)
        scaled = oracle.Oracle("gfx1201", ptype)
        found = coverage._search(scaled, [list(seed)], False, grid=False, pins={})
        assert found["mi"] == seed, (label, name, found)


@needs_generator
def test_gfx950_mx_variants_are_legal_and_scoped():
    from kintsugi.advisor.zeroshot import axes

    form = axes.Form(axes.name(coverage.MX_FORM), "mx", dict(coverage.MX_FORM))
    assert form.name == "MXBlockA=32+MXBlockB=32"
    for label in ("f8->bf16/f32", "fp4->bf16/f32"):
        row = {"type": label, "key": coverage.candidates()[label]["key"]}
        verdict = coverage._variant("gfx950", row, form, "TN", None, fixed_kernel=True)
        assert verdict[0] == "scoped", verdict
    # The type's own verdict, where an input has four bits, is the staged one of its plain
    # MX case in the layout asked for (its kernel rules vary by layout).
    from kintsugi.advisor.zeroshot import mx

    verdict = coverage.probe("gfx950", "fp4->bf16/f32", "TN")
    assert verdict == mx.base_probe("gfx950", "fp4->bf16/f32", "TN")
    assert (verdict["type"], verdict["layout"]) == ("fp4->bf16/f32", "TN") and "stage" in verdict


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_gfx942_matrix_takes_fnuz_fp8_and_serves_tf32():
    verdicts = _verdicts("gfx942")
    for label in ("f8n->bf16/f32", "f8nxb8n->f16/f32", "i8->i32/i32", "f32->f32/f32"):
        assert verdicts[label]["status"] == "served", verdicts[label]
    assert verdicts["f32->f32/f32"]["kernel_family"]["family"] == "mi"  # MFMA, not gfx1201's MAC
    assert "FNUZ, not OCP" in verdicts["f8->bf16/f32"]["reason"]
    # TF32 is served by the XF32 MFMA Origami's table lists (32x32x4 or 16x16x8), which the
    # assembler accepts; a shape the table does not list is never taken.
    tf32 = verdicts["f32->f32/xf32"]
    assert tf32["status"] == "served" and tf32["ranked_by_origami"], tf32
    assert tf32["kernel_family"]["matrix_instruction"][:3] in ([32, 32, 4], [16, 16, 8])
    report = coverage.report("gfx942")
    assert report["passes"] and not report["gaps"], report["reasons"]
