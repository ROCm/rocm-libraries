# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of zero-shot jobs that build forms.

They cover the plan, the worker path, the gate and the MCP surface. The job tests use the CPU
fakes (a pool and a worker that writes each library's header). The generator tests derive,
score, write and check a small library of one form per class. CPU only.
"""

import hashlib
import json
from pathlib import Path

import pytest
from kintsugi.advisor import library as advisor_library
from kintsugi.advisor.zeroshot import (
    axes,
    challenge,
    coverage,
    driver,
    evaluation,
    freeze,
    oracle,
    provenance,
    scoring,
    synth,
)
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_axes import every_form, form_row
from .test_coverage import row
from .test_mechanized import methodology
from .test_zeroshot import needs_scorer

ARCH = "gfx1201"
F16, BF16 = "f16->f16/f32", "bf16->bf16/f32"
# One form of every class the classification lists beside the base types.
ONE_PER_CLASS = (
    "UseScaleAB=Scalar+UseScaleCD",
    "UseScaleAlphaVec=5",
    "DataTypeA=f32+DataTypeB=f32",
    "DataTypeA=i4+ScaleBlockSizesA=32.64.128",
    "SwizzleTensorA",
    "OutputAmaxD",
    "GroupedGemm",
    "UseE",
    "Gradient+BiasSrc=A",
    "OutputPeerD",
    "FusedA2A=GemmA2A",
)

pytestmark = needs_generator


def scoped(label, name, **layouts):
    form = axes.form_of(f"{label}+{name}")
    return form_row(label, form.name, form.cls, **(layouts or {"TN": "scoped"}))


def write_header(record, arch, label, layout, epilogue=True):
    """Give the fake's logic file the header of ``label`` and keep its record in step."""
    logic = Path(record["logic_file"])
    header = axes.state(oracle.problem_type(label, layout, epilogue))
    body = "".join(f"  {k}: {json.dumps(v)}\n" for k, v in header.items())
    solutions = logic.read_text().split("Solutions:", 1)[1]
    text = f"ArchitectureName: {arch}\nProblemType:\n{body}Solutions:{solutions}"
    logic.write_text(text)
    record["loader_check"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    stored = logic.parent / f"record_{layout}.json"
    stored.write_text(json.dumps({k: v for k, v in record.items() if k != "written"}))
    fakes.rewrote(record, logic, stored)


def worker(fail=(), epilogue=True):
    """The fake worker, writing the header of each library's own problem type; a base
    library without the default epilogue if ``epilogue`` is false."""
    inner = fakes.worker({pair: {"outcome": "failed", "logic_file": None} for pair in fail})

    def run(arch, label, layout, out_dir, deny, options):
        record = inner(arch, label, layout, out_dir, deny, options)
        if record["logic_file"]:
            write_header(record, arch, label, layout, epilogue or axes.is_variant(label))
        return record

    return run


def install(monkeypatch, forms, labels=(F16,), fail=(), layouts=("NN", "TN"), epilogue=True):
    """A matrix of ``labels`` and a row for every expected form, ``forms`` where given and the
    others refused."""
    given = {(entry["type"], entry["variant"]): entry for entry in forms}
    rows = []
    for label in labels:
        for entry in every_form(label, layouts):
            mine = given.pop((label, entry["variant"]), None)
            if mine:
                entry["layouts"].update(mine["layouts"])
                entry["reasons"].update(mine["reasons"])
                entry["status"] = mine["status"]
            rows.append(entry)
    assert not given, f"not forms of {labels}: {sorted(given)}"
    monkeypatch.setattr(
        coverage, "_MATRIX", {ARCH: [row(label, "served", layouts=layouts) for label in labels]}
    )
    monkeypatch.setattr(coverage, "_VARIANTS", {ARCH: rows})
    # With no owners recorded the rows count as listed for the registered owners. Owners an
    # earlier test recorded would drop them.
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    monkeypatch.setattr(driver, "ProcessPoolExecutor", fakes.Pool)
    fakes.Pool.worker = worker(fail, epilogue)
    monkeypatch.setattr(scoring, "probe_native", fakes.probe(True))
    monkeypatch.setattr(provenance, "collect", lambda arch, **_: fakes.complete_provenance(arch))
    return rows


def build(tmp_path, name="job", **arguments):
    guarded = {"status": "guarded", "violations": 0}
    return driver.build_all(
        ARCH, tmp_path / name, progress=lambda _m: None, attestation=lambda: guarded, **arguments
    )


# --- the job path (fakes) --------------------------------------------------------------------


def test_the_classes_of_the_fixture_are_every_class():
    classes = {axes.form_of(f"{F16}+{name}").cls for name in ONE_PER_CLASS}
    assert classes == set(axes.classes()) - {"mx"}  # the MX forms are the MX stage report's


def test_a_job_builds_one_form_of_every_class(tmp_path, monkeypatch):
    forms = [scoped(F16, name) for name in ONE_PER_CLASS]
    install(monkeypatch, forms)
    result = build(tmp_path, variants="all")
    assert result["verdict"] == {"status": "checks_passed", "reasons": []}, result["verdict"]
    assert result["scope"]["variants"] == {"all": True, "classes": [], "forms": []}
    assert json.loads((tmp_path / "job" / "scope.json").read_text()) == result["scope"]
    built = {(lib["type"], lib["layout"]) for lib in result["libraries"]}
    assert built == {(F16, "NN"), (F16, "TN")} | {(f"{F16}+{n}", "TN") for n in ONE_PER_CLASS}
    gate = result["coverage"]
    assert gate["passes"] and gate["architecture_complete"] and gate["incomplete"] == []
    assert gate["forms"]["required"] == gate["forms"]["covered"] == len(ONE_PER_CLASS)
    assert gate["forms"]["uncovered"] == [] and gate["counts"]["covered_forms"] == 11
    assert gate["variants"]["unserved"]["count"] == 0
    # The probed rows are beside the record, which carries their hash; the job is frozen.
    rows = (tmp_path / "job" / freeze.FORMS).read_bytes()
    assert gate["variants"]["rows_sha256"] == hashlib.sha256(rows).hexdigest()
    assert result["freeze"]["status"] == "frozen"
    # Each library is its own form's, and the gate refuses it under any other label.
    out = (tmp_path / "job").resolve()
    for lib in result["libraries"]:
        label, layout, logic = lib["type"], lib["layout"], lib["logic_file"]
        assert coverage.artifact_problem(ARCH, label, layout, logic, out) is None, label
        other = F16 if label != F16 else f"{F16}+OutputAmaxD"
        assert coverage.artifact_problem(ARCH, other, layout, logic, out), label


def test_a_form_another_library_admits_is_not_built(tmp_path, monkeypatch):
    names = ("UseScaleAB=Scalar", "UseScaleCD", "UseScaleAB=Scalar+UseScaleCD", "UseBias=1")
    names += ("UseScaleAB=Vector",)
    install(monkeypatch, [scoped(F16, name) for name in names])
    result = build(tmp_path, variants=["scale", "epilogue"])
    built = sorted(lib["type"] for lib in result["libraries"] if lib["type"] != F16)
    assert built == [f"{F16}+UseScaleAB=Scalar+UseScaleCD", f"{F16}+UseScaleAB=Vector"]
    served = {(s["type"], s["library"]) for s in result["coverage"]["forms"]["served_by"]}
    assert served == {
        (f"{F16}+UseScaleAB=Scalar", f"{F16}+UseScaleAB=Scalar+UseScaleCD"),
        (f"{F16}+UseScaleCD", f"{F16}+UseScaleAB=Scalar+UseScaleCD"),
        (f"{F16}+UseBias=1", F16),  # the default epilogue of the type's own library
    }
    gate = result["coverage"]
    assert gate["passes"] and gate["forms"]["required"] == gate["forms"]["covered"] == 5
    assert gate["architecture_complete"]


def test_a_missing_form_library_fails_the_gate(tmp_path, monkeypatch):
    amax = f"{F16}+OutputAmaxD"
    install(
        monkeypatch, [scoped(F16, "OutputAmaxD"), scoped(F16, "GroupedGemm")], fail=[(amax, "TN")]
    )
    result = build(tmp_path, variants="all")
    assert result["verdict"]["status"] == "checks_failed" and result["outcome"] == "partial"
    gate = result["coverage"]
    assert gate["forms"]["uncovered"] == [{"type": amax, "layout": "TN", "outcome": "failed"}]
    assert f"uncovered form: {amax} TN: failed; no built library admits it" in gate["reasons"]
    assert gate["counts"]["covered_forms"] == 1 and gate["counts"]["uncovered_forms"] == 1
    assert not gate["architecture_complete"]
    # A library of the wrong problem type under the form's label is no library either.
    install(monkeypatch, [scoped(F16, "OutputAmaxD")])
    plain = worker()

    def mislabelled(arch, label, layout, out_dir, deny, options):
        record = plain(arch, label, layout, out_dir, deny, options)
        if label == amax:
            write_header(record, arch, F16, layout)
        return record

    fakes.Pool.worker = mislabelled
    gate = build(tmp_path, "wrong", variants=["amax"])["coverage"]
    assert not gate["passes"] and "OutputAmaxD" in gate["forms"]["uncovered"][0]["problem"]


def test_a_form_left_to_the_base_library_is_built_when_synthesis_dropped_the_epilogue(
    tmp_path, monkeypatch
):
    names = ("Activation", "UseBias=1", "OutputAmaxD")
    install(monkeypatch, [scoped(F16, name) for name in names], epilogue=False)
    result = build(tmp_path, variants=["epilogue", "amax"])
    # Planned before synthesis, both epilogue forms were the base library's; its header has
    # neither, so each got a library of its own in a second pass.
    built = [lib["type"] for lib in result["libraries"] if lib["layout"] == "TN"]
    assert built[:2] == [F16, f"{F16}+OutputAmaxD"]
    assert sorted(built[2:]) == [f"{F16}+Activation", f"{F16}+UseBias=1"]
    gate = result["coverage"]
    assert gate["passes"] and gate["forms"]["required"] == gate["forms"]["covered"] == 3
    assert gate["forms"]["served_by"] == []
    assert result["verdict"]["status"] == "checks_passed", result["verdict"]
    # With the epilogue kept, the same job leaves both to the base library.
    install(monkeypatch, [scoped(F16, name) for name in names])
    kept = build(tmp_path, "kept", variants=["epilogue", "amax"])
    assert [lib["type"] for lib in kept["libraries"] if lib["layout"] == "TN"] == built[:2]
    assert {item["library"] for item in kept["coverage"]["forms"]["served_by"]} == {F16}


def test_selected_forms_without_evidence_fail_the_gate(tmp_path, monkeypatch):
    rows = install(monkeypatch, [scoped(F16, "OutputAmaxD")])
    result = build(tmp_path, variants="all")
    assert result["coverage"]["passes"]
    libraries, matrix = result["libraries"], coverage.matrix(ARCH)
    out = (tmp_path / "job").resolve()

    def gate(forms, selection="all"):
        return coverage.report(
            ARCH, matrix, libraries, out_dir=out, variant_list=forms, forms=selection
        )

    assert gate(rows)["passes"]
    # No rows at all is not "nothing to build", because every expected form lacks its verdict.
    empty = gate([])
    assert not empty["passes"] and not empty["architecture_complete"]
    assert empty["forms"]["required"] == 0 and empty["forms"]["missing"] == 2 * len(rows)
    assert "selected expected forms without a probe verdict" in empty["reasons"][-1]
    # A verdict without a reason, and an unresolved one.
    silent = [dict(entry, reasons=dict(entry["reasons"])) for entry in rows]
    next(e for e in silent if e["variant"] == "GroupedGemm")["reasons"]["NN"] = ""
    assert "1 selected form verdicts without a reason" in gate(silent)["reasons"][0]
    assert gate(silent, ["amax"])["passes"]  # not this job's form
    unknown = [dict(entry, layouts=dict(entry["layouts"])) for entry in rows]
    next(e for e in unknown if e["variant"] == "GroupedGemm")["layouts"]["NN"] = "unresolved"
    unresolved = gate(unknown)
    assert unresolved["passes"] and unresolved["forms"]["unresolved"] == 1
    assert not unresolved["architecture_complete"]
    # Without the rows nothing says which forms the scope's names are, so the job does not pass.
    unprobed = gate(None)
    assert unprobed["reasons"] == ["the job's scope names forms, and the forms were not probed"]
    assert not unprobed["passes"] and "forms" not in unprobed
    assert "forms not probed: ask for the variants" in unprobed["incomplete"]
    assert gate(None, None)["passes"]  # a scope that names none needs no rows
    # A probe of the same selection, with no job to gate, says what a job would have to cover.
    probe = coverage.report(ARCH, matrix, variant_list=rows, forms="all")
    assert probe["kind"] == "probe" and probe["passes"]
    assert probe["forms"] == {
        "requested": {"all": True, "classes": [], "forms": []},
        "required": 1,
        "missing": 0,
        "unreasoned": 0,
        "unresolved": 0,
    }
    assert probe["counts"]["required_forms"] == 1 and "covered_forms" not in probe["counts"]


def test_the_libraries_that_serve_forms_are_timed_like_the_base_ones(tmp_path, monkeypatch):
    names = ("OutputAmaxD", "UseScaleAB=Scalar", "UseScaleAB=Scalar+UseScaleCD")
    install(monkeypatch, [scoped(F16, name) for name in names])
    result = build(tmp_path, variants=["amax", "scale"])
    gate = result["coverage"]
    amax, scaled = f"{F16}+OutputAmaxD", f"{F16}+UseScaleAB=Scalar+UseScaleCD"
    assert [amax, "TN"] in gate["covered"] and [scaled, "TN"] in gate["covered"]
    assert sorted(
        (item["type"], sorted(item["serves"])) for item in gate["forms"]["libraries"]
    ) == [
        (amax, [amax]),
        (scaled, [f"{F16}+UseScaleAB=Scalar", scaled]),
    ]
    out = tmp_path / "job"
    challenge.draw(out, draws=8, per_stratum=1)
    plan = evaluation.plan(out, methodology())
    timed = {(step["type"], step["layout"]) for step in plan["steps"]["timing"]}
    assert timed == {(F16, "NN"), (F16, "TN"), (amax, "TN"), (scaled, "TN")}
    assert any(f"--type {amax} " in step["options"] for step in plan["steps"]["timing"])


def test_a_worker_is_handed_the_form_and_the_parameters_its_probe_found(monkeypatch):
    monkeypatch.setattr(axes, "ADOPTED", {})
    label = f"{F16}+SwizzleTensorA+SwizzleTensorB"
    rows = [scoped(F16, "SwizzleTensorA+SwizzleTensorB")]
    assert coverage.task_form(rows, label, "TN")["pins"] == axes.form_of(label, "TN").pins
    rows[0]["pins"] = {"TN": {"TDMInst": 3}}
    handed = coverage.task_form(rows, label, "TN")
    assert handed["pins"] == {"TDMInst": 3} and handed["cls"] == "swizzle"
    axes.adopt(label, "TN", axes.Form(**handed))
    assert axes.form_of(label, "TN").pins == {"TDMInst": 3}
    # An owner's form needs no owner in the worker, because the label's fields are the form's.
    monkeypatch.setattr(axes, "OWNERS", {})
    owned = f"{F16}+MXBlockA=32+MXBlockB=32"
    with pytest.raises(ValueError, match="not registered"):
        axes.fields(owned)
    axes.adopt(owned, "TN", axes.Form("MXBlockA=32+MXBlockB=32", "mx", dict(coverage.MX_FORM)))
    assert axes.fields(owned)["MXBlockA"] == 32 and coverage.known(owned)
    assert oracle.problem_type(owned, "TN", False)["MXBlockB"] == 32


def test_a_selection_builds_its_forms_only_and_refuses_unknown_names(tmp_path, monkeypatch, capsys):
    forms = [scoped(F16, "OutputAmaxD"), scoped(F16, "GroupedGemm"), scoped(BF16, "OutputAmaxD")]
    forms.append(scoped(F16, "SwizzleTensorA", NN="unreachable", TN="unresolved"))
    install(monkeypatch, forms, labels=(F16, BF16))
    result = build(tmp_path, variants=["amax"], types=[F16])
    assert result["scope"] == {
        "all_types": False,
        "types": [F16],
        "variants": {"all": False, "classes": ["amax"], "forms": []},
    }
    assert sorted({lib["type"] for lib in result["libraries"]}) == [F16, f"{F16}+OutputAmaxD"]
    gate = result["coverage"]
    assert gate["passes"] and gate["forms"]["required"] == 1
    # Grouped GEMM and bf16's AmaxD are supported and not in this job, so it is not complete.
    assert not gate["architecture_complete"] and gate["variants"]["unserved"]["count"] == 2
    # A form by name; one no type in scope supports fails the job; an unknown name is refused.
    named = build(tmp_path, "named", variants=["GroupedGemm"])
    assert f"{BF16}+GroupedGemm" not in {lib["type"] for lib in named["libraries"]}
    assert f"{F16}+GroupedGemm" in {lib["type"] for lib in named["libraries"]}
    none = build(tmp_path, "none", variants=["swizzle", "peer"])
    assert none["verdict"]["status"] == "checks_failed"
    assert none["coverage"]["reasons"] == [
        "requested form not supported by any type in scope: peer",
        "requested form not supported by any type in scope: swizzle",
    ]
    for bad in (["warp"], ["UseBeta"], ["UseScaleAB=Tensor"], "amax", [1]):
        with pytest.raises(ValueError):
            build(tmp_path, "bad", variants=bad)
    assert not (tmp_path / "bad").exists()  # refused before anything is written
    assert coverage.form_selection(["UseScaleCD+UseScaleAB=Scalar", "amax"]) == {
        "all": False,
        "classes": ["amax"],
        "forms": ["UseScaleAB=Scalar+UseScaleCD"],
    }
    assert coverage.form_selection(None) is None and coverage.form_selection([]) is None
    # The command line refuses the same unknown name as a usage error, before the job directory.
    with pytest.raises(SystemExit) as usage:
        driver.main(["--arch", ARCH, "--out", str(tmp_path / "cli"), "--variant", "warp"])
    assert usage.value.code == 2 and not (tmp_path / "cli").exists()
    assert "error: 'warp' is neither a form class (" in capsys.readouterr().err


def test_without_variants_a_job_is_unchanged_and_says_what_it_left(tmp_path, monkeypatch):
    install(monkeypatch, [scoped(F16, "OutputAmaxD")])
    result = build(tmp_path)
    assert result["scope"] == {"all_types": True, "types": [F16]}
    assert {lib["type"] for lib in result["libraries"]} == {F16}
    gate = result["coverage"]
    assert gate["passes"] and "forms" not in gate and not gate["architecture_complete"]
    assert gate["incomplete"] == ["1 supported forms without a library"]
    assert "a job builds the forms its variants name" in gate["variants"]["unserved"]["reason"]


def test_buildable_says_what_a_request_can_name():
    forms = [
        scoped(F16, "UseScaleAB=Scalar", NN="scoped", TN="scoped"),
        scoped(BF16, "UseScaleAB=Scalar", NN="scoped", TN="refused"),
        scoped(F16, "UseScaleAB=Vector+UseScaleCD", NN="unresolved"),
        scoped(F16, "SwizzleTensorA", NN="unreachable", TN="scoped"),
    ]
    found = coverage.buildable(ARCH, variant_list=forms)
    scale = found["classes"]["scale"]
    assert scale["keys"] == ["UseScaleAB"]
    assert scale["forms"]["UseScaleAB=Scalar"] == {
        "fields": {"UseScaleAB": "Scalar"},
        "types": {
            F16: {"layouts": ["NN", "TN"], "fields": {"UseScaleAB": "Scalar"}},
            BF16: {"layouts": ["NN"], "fields": {"UseScaleAB": "Scalar"}},
        },
    }
    assert "UseScaleAB=Vector+UseScaleCD" not in scale["forms"]
    swizzle = found["classes"]["swizzle"]["forms"]["SwizzleTensorA"]["types"]
    assert list(swizzle) == [F16] and swizzle[F16]["layouts"] == ["TN"]
    # The fields a converted input implies are each type's own, not the first type's.
    stored = [scoped(label, "DataTypeA=f32", NN="scoped") for label in (F16, BF16)]
    converted = coverage.buildable(ARCH, variant_list=stored)["classes"]["conversion"]["forms"]
    per_type = converted["DataTypeA=f32"]["types"]
    assert converted["DataTypeA=f32"]["fields"] == {"DataTypeA": "S"}
    assert per_type[F16]["fields"]["MacDataTypeA"] == "H"
    assert per_type[BF16]["fields"]["MacDataTypeA"] == "B"
    # A row without a label is evidence only, with nothing to name or build.
    evidence = dict(scoped(F16, "OutputAmaxD"), **{"class": "mx"})
    del evidence["label"]
    assert coverage.buildable(ARCH, variant_list=[evidence])["classes"] == {}
    assert coverage.plan_forms([evidence], coverage.form_selection("all")) == ([], {})
    assert found["not_buildable"]["scale"]["UseScaleAB=Vector+UseScaleCD"] == {
        "unresolved": {"reason": "unresolved because", "pairs": 1}
    }
    assert found["not_buildable"]["swizzle"]["SwizzleTensorA"]["unreachable"]["pairs"] == 1
    # Every name it lists is a valid selection; a request narrowed to one type sees only it.
    names = [name for entry in found["classes"].values() for name in entry["forms"]]
    assert coverage.form_selection(names)["forms"] == sorted(names)
    only = coverage.buildable(ARCH, types={BF16}, variant_list=forms)
    assert list(only["classes"]) == ["scale"] and "swizzle" not in only["not_buildable"]
    assert set(coverage.form_selection(list(axes.classes()))["classes"]) == set(axes.classes())
    found = coverage.capabilities()
    assert found["forms_built"] and found["classes"]["scale"] == ["UseScaleAB", "UseScaleCD"]
    assert found["classes"]["swizzle"] == ["SwizzleTensorA", "SwizzleTensorB"]
    assert set(found["classes"]) == set(axes.classes())


def test_mcp_builds_named_forms_and_gates_them_like_the_build(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=(F16,))
    monkeypatch.undo()
    install(monkeypatch, [scoped(F16, "OutputAmaxD"), scoped(F16, "GroupedGemm")])
    server = Server(tmp_path, library_free=True)
    request = {"description": f"an Origami library of every data type for {ARCH}"}
    with pytest.raises(InvalidArguments, match="neither a form class"):
        server.handlers.call("kintsugi_build_library", dict(request, variants=["warp"]))
    job = server.handlers.call(
        "kintsugi_build_library", dict(request, variants=["amax"], wait_seconds=60)
    )
    result = job["result"]
    assert result["effective_request"]["variants"]["classes"] == ["amax"]
    assert f"{F16}+OutputAmaxD" in {lib["type"] for lib in result["libraries"]}
    assert result["coverage"]["passes"] and result["coverage"]["forms"]["covered"] == 1
    gated = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    for key in ("passes", "reasons", "counts", "covered", "architecture_complete"):
        assert gated[key] == result["coverage"][key], key
    assert gated["forms"]["requested"] == result["scope"]["variants"]
    # Outside library-free mode nothing would build the forms, so the option is refused.
    plain = Server(tmp_path / "plain")
    with pytest.raises(InvalidArguments, match="variants applies to a zero-shot build"):
        plain.handlers.call("kintsugi_build_library", dict(request, variants=["amax"]))


# --- generation (generator, assembler, scorer) -----------------------------------------------


def small_library(arch, label, layout, tmp_path, seeds=96, keep=3):
    """Derive, score, write and check a few kernels of a label the way ``synthesize`` does."""
    search = synth.Synthesis(arch, label, layout, progress=lambda _m: None)
    seeding = search.choose_mode()
    search.make_sizes()
    rows = search.add(synth.seed_genomes(search.mode)[:seeds])[:keep]
    assert rows, (label, seeding, search.refusals)
    target, data, logic, _ = search.write(rows, tmp_path)
    target.write_bytes(data)
    return search, rows, target, logic


@pytest.mark.slow
@needs_scorer
@pytest.mark.parametrize(
    "arch,label,layout,name",
    [
        ("gfx1201", F16, "NN", "UseScaleAB=Scalar+UseScaleCD"),
        ("gfx1201", F16, "NT", "UseScaleAB=Vector"),
        ("gfx1201", F16, "TN", "DataTypeA=f32+DataTypeB=f32"),
        ("gfx1201", "f8->bf16/f32", "NN", "DataTypeB=f16"),
        ("gfx1201", F16, "NN", "OutputAmaxD"),
        ("gfx1201", "f32->f32/f32", "NN", "OutputAmaxD"),  # MAC kernels
        ("gfx1201", BF16, "TT", "GroupedGemm"),
        ("gfx1201", F16, "NN", "UseE"),
        ("gfx1201", F16, "NN", "Gradient+BiasSrc=A"),
        ("gfx1201", F16, "TN", "UseE+Gradient"),
        ("gfx942", BF16, "TN", "SwizzleTensorA"),
        ("gfx942", "f8n->f16/f32", "TN", "DataTypeA=f16+DataTypeB=f16"),
        ("gfx950", BF16, "TN", "FusedA2A=GemmA2A"),  # legal at macro tiles of 128 or 256 only
    ],
)
def test_a_form_goes_through_generation_scoring_the_loader_and_the_gate(
    arch, label, layout, name, tmp_path
):
    full = f"{label}+{name}"
    form = axes.form_of(full, layout)
    seeds = None if "FusedA2A" in name else 96
    search, rows, target, logic = small_library(arch, full, layout, tmp_path, seeds)
    # Generation gives the problem type the form's fields and every kernel its pins.
    header = logic["ProblemType"]
    for key, value in form.fields.items():
        assert (
            axes.state(header, header=True)[key]
            == axes.state(dict(header, **{key: value}), header=True)[key]
        )
    assert search.pins == form.pins
    for kernel in (search.kernels[k] for k in rows):
        for pin, value in form.pins.items():
            assert scoring.runtime_fields(kernel.state)[pin] == value, pin
        assert search.oracle.assembles(kernel) is None
    # Scoring gives some kept kernel a positive model score at some training size.
    assert search.util[rows].max() > 0
    # The loader and the build's own check accept the file; the gate reads it as the form.
    assert advisor_library.validate(target, None, None)["status"] == "accepted"
    assert oracle.logic_check(target, arch)["status"] == "accepted"
    out = tmp_path.resolve()
    assert coverage.artifact_problem(arch, full, layout, str(target), out) is None
    assert coverage.artifact_problem(arch, label, layout, str(target), out)
    assert target.name == f"{arch}_{search.oracle.problem_name}.yaml"


def test_a_form_the_api_cannot_request_or_a_pin_contradicts_is_not_synthesized():
    with pytest.raises(ValueError, match="validateMatmulSwizzleArgs"):
        synth.Synthesis("gfx942", f"{BF16}+SwizzleTensorA", "NN", progress=lambda _m: None)
    with pytest.raises(ValueError, match="required kernel parameters set"):
        synth.Synthesis(
            "gfx1201", f"{F16}+OutputAmaxD", "NN", progress=lambda _m: None, pins={"StreamK": 3}
        )
