# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Required settings of a zero-shot build. The tests cover parsing, the required StreamK kernel
parameter, the epilogue features attached after selection with their legality gates, and the
MCP and command-line options."""

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import always_on
from kintsugi.mcp import server as server_module
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

LOGIC = Path(__file__).resolve().parents[3] / "library/src/amd_detail/rocblaslt/src/Tensile/Logic"
SHIPPED = always_on.shipped_table()


def _tensilelite():
    try:
        from tensilelite.Common.DataType import DataType  # noqa: F401
    except ImportError:
        return False
    return True


needs_tensilelite = pytest.mark.skipif(not _tensilelite(), reason="requires TensileLite")


# --- options ---------------------------------------------------------------------------------


def test_omitted_settings_change_nothing():
    for value in (None, {}, {"kernel_parameters": {}, "epilogue": []}):
        settings = always_on.parse(value)
        assert not settings
        assert settings.as_dict() == {"kernel_parameters": {}, "epilogue": []}


def test_parse_expands_shipped_and_orders_patterns():
    settings = always_on.parse({"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"})
    assert settings.in_process == {"StreamK": 3}
    assert settings.post_selection == tuple(always_on.PATTERNS)
    picked = always_on.parse({"epilogue": ["UseScaleCD", "Activation"]})
    assert picked.post_selection == ("Activation", "UseScaleCD")


@pytest.mark.parametrize(
    "value, match",
    [
        ({"kernel_parameters": {"DepthU": 64}}, "takes only"),
        ({"kernel_parameters": {"StreamK": 2}}, "must be one of"),
        ({"kernel_parameters": {"StreamK": True}}, "must be one of"),
        ({"epilogue": ["Relu"]}, "unknown epilogue features"),
        ({"epilogue": "Activation"}, "'shipped' or a list"),
        ({"epilogue": ["BiasDataTypeList"]}, "needs UseBias"),
        ({"pins": {}}, "required_settings takes"),
        ("StreamK=3", "required_settings takes"),
        ({"kernel_parameters": 3}, "mapping of parameter name to value"),
        ({"kernel_parameters": {"StreamK": 3.0}}, "must be one of"),
        ({"epilogue": True}, "'shipped' or a list"),
        # A mapping would otherwise enable its keys, including one set to false.
        ({"epilogue": {"UseBias": False}}, "'shipped' or a list"),
    ],
)
def test_parse_refuses_malformed_settings(value, match):
    with pytest.raises(always_on.AlwaysOnError, match=match):
        always_on.parse(value)


def test_merge_unions_and_refuses_conflicting_pins():
    merged = always_on.merge(
        {"kernel_parameters": {"StreamK": 3}, "epilogue": ["Activation"]},
        {"epilogue": ["UseScaleAlphaVec"]},
        None,
    )
    assert merged.in_process == {"StreamK": 3}
    assert merged.post_selection == ("Activation", "UseScaleAlphaVec")
    with pytest.raises(always_on.AlwaysOnError, match="pinned to both"):
        always_on.merge(
            {"kernel_parameters": {"StreamK": 3}}, {"kernel_parameters": {"StreamK": 4}}
        )


def test_cli_flags_parse_to_the_same_settings():
    settings = always_on.from_cli(["StreamK=3"], ["shipped"])
    assert settings == always_on.parse({"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"})
    assert always_on.from_cli([], ["UseBias"]).post_selection == ("UseBias",)
    with pytest.raises(always_on.AlwaysOnError, match="NAME=VALUE"):
        always_on.from_cli(["StreamK"], [])
    with pytest.raises(always_on.AlwaysOnError, match="pinned to both 3 and 0"):
        always_on.from_cli(["StreamK=3", "StreamK=0"], [])
    with pytest.raises(SystemExit):
        from kintsugi.advisor.zeroshot import driver

        driver.main(["--arch", "gfx1201", "--out", "x", "--pin", "StreamK=1"])
    with pytest.raises(
        always_on.AlwaysOnError, match="--pin 'StreamK=three': the value is not JSON"
    ):
        always_on.from_cli(["StreamK=three"], [])


def test_the_driver_cli_refuses_a_populated_job_directory(tmp_path):
    from kintsugi.advisor.zeroshot import driver

    (tmp_path / "zero-shot-job.json").write_text("earlier")
    with pytest.raises(SystemExit):
        driver.main(["--arch", "gfx1201", "--out", str(tmp_path), "--type", "unknown"])
    assert [p.name for p in tmp_path.iterdir()] == ["zero-shot-job.json"]
    assert (tmp_path / "zero-shot-job.json").read_text() == "earlier"


# --- a required kernel parameter -------------------------------------------------------------


@needs_generator  # genes come from the generator's catalog
def test_streamk_pin_reaches_every_candidate():
    from kintsugi.advisor.zeroshot.synth import Synthesis, seed_genomes

    fake = SimpleNamespace(pins={"StreamK": 3})
    for genome in seed_genomes("mi")[:5]:
        (params,) = Synthesis.params(fake, [genome], [16, 16, 16, 1])
        assert params["StreamK"] == 3 and "GlobalSplitU" not in params
    for genome in seed_genomes("mac")[:5]:
        (params,) = Synthesis.params(fake, [genome], None)
        assert params["StreamK"] == 3 and "GlobalSplitU" not in params
    # StreamK=0 pins data-parallel kernels, which keep the runtime's AutoGSU split.
    off = SimpleNamespace(pins={"StreamK": 0})
    (params,) = Synthesis.params(off, [dict(seed_genomes("mi")[0], sk=1)], [16, 16, 16, 1])
    assert params["StreamK"] == 0 and params["GlobalSplitU"] == -1
    (params,) = Synthesis.params(SimpleNamespace(pins={}), [seed_genomes("mi")[0]], [16, 16, 16, 1])
    assert "StreamK" not in params and params["GlobalSplitU"] == -1


@needs_generator  # genes come from the generator's catalog
def test_a_pinned_gene_is_never_mutated():
    from kintsugi.advisor.zeroshot.synth import mutate, seed_genomes

    rng = random.Random(3)
    parent = dict(seed_genomes("mi")[0], sk=1)
    children = [mutate(parent, "mi", rng, frozen=("sk",)) for _ in range(300)]
    assert {child["sk"] for child in children} == {1}
    assert len({json.dumps(child, sort_keys=True) for child in children}) > 20


def test_check_pins_reads_the_runtime_fields():
    stream = {"TileProcessingStrategy": "StreamK", "SolutionNameMin": "k"}
    always_on.check_pins([stream], {"StreamK": 3})
    with pytest.raises(always_on.AlwaysOnError, match="StreamK=0, not the required 3"):
        always_on.check_pins([{"GlobalSplitU": -1, "SolutionNameMin": "k"}], {"StreamK": 3})


# --- required epilogue features --------------------------------------------------------------


def test_the_gfx1201_pattern_set_is_the_shipped_origami_one():
    gfx1201 = SHIPPED["origami"]["gfx1201"]
    fp16, int8, fp8 = (gfx1201[k]["header"] for k in ("H,H,H,S", "I8,I8,I,I", "F8,F8,B8,S"))
    assert fp16["ActivationType"] == "hipblaslt_all" and fp16["BiasDataTypeList"] == [0, 4]
    assert (fp16["UseScaleAB"], fp16["UseScaleCD"]) == ("", False)
    assert int8["UseBias"] == 0 and int8["UseScaleAlphaVec"] == 1
    assert (fp8["UseScaleAB"], fp8["UseScaleCD"], fp8["BiasDataTypeList"]) == (
        "Scalar",
        True,
        [0, 4, 7],
    )


def test_plan_attaches_only_what_shipped_logic_carries():
    names = list(always_on.PATTERNS)
    fp16 = always_on.plan("gfx1201", "H,H,H,S", names, SHIPPED)
    assert list(fp16["fields"]) == ["Activation", "UseBias", "BiasDataTypeList", "UseScaleAlphaVec"]
    assert set(fp16["refused"]) == {"UseScaleAB", "UseScaleCD"}
    int8 = always_on.plan("gfx1201", "I8,I8,I,I", names, SHIPPED)
    assert list(int8["fields"]) == ["Activation", "UseScaleAlphaVec"]
    assert "UseBias=0" in int8["refused"]["UseBias"]
    assert "gfx1201 Origami" in int8["source"]
    fp64 = always_on.plan("gfx1201", "D,D,D,D", names, SHIPPED)
    assert not fp64["fields"] and fp64["source"].startswith("gfx1201 logic")
    unknown = always_on.plan("gfx1201", "B,B,H,S", names, SHIPPED)
    assert not unknown["fields"]
    assert all("no shipped logic" in why for why in unknown["refused"].values())


@pytest.mark.skipif(not (LOGIC / "asm_full").is_dir(), reason="requires the shipped logic tree")
def test_gfx950_evidence_is_its_own_nested_origami_headers():
    import yaml

    # Independent of the survey, read gfx950's B8SS Origami headers (nested too) directly.
    headers = []
    for path in sorted((LOGIC / "asm_full/gfx950/gfx950/Origami").rglob("*_B8SS_*.yaml")):
        text = path.read_text().split("\nSolutions:")[0].split("\nDefaultSolution:")[0]
        document = yaml.safe_load(text)
        assert document["ArchitectureName"] == "gfx950"
        headers.append(document["ProblemType"])
    assert len(headers) == 12
    header, source = always_on.evidence("gfx950", "B8,B8,S,S", SHIPPED)
    assert source.startswith("gfx950 Origami (12 files")
    assert all(h["BiasDataTypeList"] == header["BiasDataTypeList"] == [0] for h in headers)
    assert all(h.get("UseScaleCD", False) is header["UseScaleCD"] is False for h in headers)
    assert "UseScaleCD" in always_on.plan("gfx950", "B8,B8,S,S", ["UseScaleCD"], SHIPPED)["refused"]
    # Arch tables are keyed by ArchitectureName, not directory aliases such as navi31.
    assert "navi31" not in SHIPPED["origami"] and "gfx1100" in SHIPPED["origami"]


def test_evidence_says_when_it_falls_back():
    _, source = always_on.evidence("gfx1201", "D,D,D,D", SHIPPED)
    assert "no gfx1201 Origami" in source
    _, source = always_on.evidence("gfxNONE", "H,H,H,S", SHIPPED)
    assert (
        source.startswith("all shipped logic") and "no gfxNONE Origami or gfxNONE logic" in source
    )


class _FakeOracle:
    """An oracle whose generator refuses UseScaleCD and keeps every tile."""

    def __init__(self, arch, ptype):
        from kintsugi.advisor.zeroshot.oracle import ProblemRefused

        if ptype.get("UseScaleCD"):
            raise ProblemRefused("TensileLite refused the problem type: no ScaleCD here")
        self.requested_type = dict(ptype)
        self.problem = SimpleNamespace(
            state={"DataType": 15, "DestDataType": 16, "ComputeDataType": 0}
        )
        self.problem_name = "Cijk_F8B8S" + ("_HA" if ptype.get("Activation") else "")

    def derive_many(self, genomes):
        return [
            SimpleNamespace(legal=True, reasons=[], genome=g, state={"MacroTile0": 64, **g})
            for g in genomes
        ]


@needs_tensilelite
def test_attach_keeps_what_tensilelite_accepts_and_reports_the_rest():
    base = _FakeOracle("gfx1201", {"DataType": "F8"})
    selected = [SimpleNamespace(genome={"DepthU": 64}, state={"MacroTile0": 64, "DepthU": 64})]
    oracle, derived, report = always_on.attach(
        "gfx1201", base, selected, list(always_on.PATTERNS), table=SHIPPED
    )
    assert report["type_key"] == "F8,F8,B8,S"
    assert report["attached"] == [
        "Activation",
        "UseBias",
        "BiasDataTypeList",
        "UseScaleAlphaVec",
        "UseScaleAB",
    ]
    assert report["refused"] == {
        "UseScaleCD": "TensileLite: TensileLite refused the problem type: no ScaleCD here"
    }
    assert oracle.requested_type["UseScaleAB"] == "Scalar"
    assert derived[0].state["MacroTile0"] == 64


class _MovesATile(_FakeOracle):
    """The generator of ``_FakeOracle``, with a smaller tile wherever UseScaleAB is attached."""

    def derive_many(self, genomes):
        tile = 32 if self.requested_type.get("UseScaleAB") else 64
        return [
            SimpleNamespace(legal=True, reasons=[], genome=g, state={"MacroTile0": tile, **g})
            for g in genomes
        ]


class _RefusesEveryAttachment(_FakeOracle):
    """A generator that takes the bare type and refuses it with anything attached."""

    def __init__(self, arch, ptype):
        from kintsugi.advisor.zeroshot.oracle import ProblemRefused

        if set(ptype) - {"DataType"}:
            raise ProblemRefused("TensileLite refused the problem type: nothing attaches here")
        super().__init__(arch, ptype)


@needs_tensilelite
def test_attach_says_why_it_leaves_a_pattern_out():
    names = list(always_on.PATTERNS)
    kernel = {"SolutionNameMin": "Cijk_F8B8S_MT64", "MacroTile0": 64, "DepthU": 64}
    selected = [SimpleNamespace(genome={"DepthU": 64}, state=kernel)]
    # An attachment may not move a selected kernel's tile, so the pattern that would is left out.
    base = _MovesATile("gfx1201", {"DataType": "F8"})
    oracle, derived, report = always_on.attach("gfx1201", base, selected, names, table=SHIPPED)
    assert report["attached"] == ["Activation", "UseBias", "BiasDataTypeList", "UseScaleAlphaVec"]
    assert report["refused"] == {
        "UseScaleAB": "TensileLite: Cijk_F8B8S_MT64 would change ['MacroTile0']",
        "UseScaleCD": "TensileLite: TensileLite refused the problem type: no ScaleCD here",
    }
    assert "UseScaleAB" not in oracle.requested_type and derived[0].state["MacroTile0"] == 64
    # When nothing attaches, no oracle and no kernels come back and every pattern has its
    # reason. The bias types are not tried once the bias they need is refused.
    base = _RefusesEveryAttachment("gfx1201", {"DataType": "F8"})
    oracle, derived, report = always_on.attach("gfx1201", base, selected, names, table=SHIPPED)
    assert (oracle, derived, report["attached"], report["fields"]) == (None, None, [], {})
    refusal = "TensileLite: TensileLite refused the problem type: nothing attaches here"
    assert report["refused"] == {
        name: "needs UseBias, which is refused" if name == "BiasDataTypeList" else refusal
        for name in names
    }
    assert report["trials"] == 6 and report["derivations"] == 0


# --- TensileLite on the CPU ------------------------------------------------------------------


@needs_generator
def test_streamk_pin_is_derived_and_visible_to_origami_fields():
    from kintsugi.advisor.zeroshot.oracle import Oracle, problem_type
    from kintsugi.advisor.zeroshot.scoring import runtime_fields
    from kintsugi.advisor.zeroshot.synth import mi_params, seed_genomes

    oracle = Oracle("gfx1201", problem_type("f16->f16/f32", "NT"))
    genome = dict(seed_genomes("mi")[0], wt0=2, wt1=2, wg0=2, wg1=2, du=64, sk=1)
    certificate = oracle.derive(always_on.pin(mi_params(genome, [16, 16, 16, 1]), {"StreamK": 3}))
    assert certificate.legal, certificate.reasons
    assert certificate.state["TileProcessingStrategy"] == "StreamK"
    assert runtime_fields(certificate.state)["StreamK"] == 3
    always_on.check_pins([certificate.state], {"StreamK": 3})


@needs_generator
@pytest.mark.parametrize(
    "label, attached, refused, name",
    [
        (
            "f16->f16/f32",
            ["Activation", "UseBias", "BiasDataTypeList", "UseScaleAlphaVec"],
            ["UseScaleAB", "UseScaleCD"],
            "Cijk_Ailk_Bjlk_HHS_BH_Bias_HA_S_SAV_UserArgs",
        ),
        (
            "i8->i32/i32",
            ["Activation", "UseScaleAlphaVec"],
            ["UseBias", "BiasDataTypeList", "UseScaleAB", "UseScaleCD"],
            "Cijk_Ailk_Bjlk_I8II_BH_HA_I_SAV_UserArgs",
        ),
        (
            "f8xb8->b8/f32",
            list(always_on.PATTERNS),
            [],
            "Cijk_Ailk_Bjlk_F8B8B8S_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs",
        ),
    ],
)
def test_shipped_patterns_attach_to_selected_streamk_kernels(label, attached, refused, name):
    from kintsugi.advisor.zeroshot.oracle import Oracle, logic, problem_type
    from kintsugi.advisor.zeroshot.synth import mi_params, seed_genomes

    base = Oracle("gfx1201", problem_type(label, "NT", False))
    genomes = [
        always_on.pin(
            mi_params(dict(seed_genomes("mi")[0], wt0=w, wt1=w, du=64, sk=1), [16, 16, 16, 1]),
            {"StreamK": 3},
        )
        for w in (1, 2)
    ]
    selected = base.derive_many(genomes)
    assert all(c.legal for c in selected), [c.reasons for c in selected]
    oracle, derived, report = always_on.attach("gfx1201", base, selected, list(always_on.PATTERNS))
    assert report["attached"] == attached
    assert sorted(report["refused"]) == sorted(refused)
    assert report["evidence"].startswith("gfx1201 Origami")
    assert oracle.problem_name == name == report["problem_type"]
    always_on.check_pins([c.state for c in derived], {"StreamK": 3})
    for old, new in zip(selected, derived):
        assert {f: old.state.get(f) for f in always_on.TILE_FIELDS} == {
            f: new.state.get(f) for f in always_on.TILE_FIELDS
        }
        assert new.state["ActivationFuncCall"] and new.state["ActivationFused"]
    header = logic("gfx1201", oracle, derived)[0]["ProblemType"]
    for field, value in report["fields"].items():
        assert header[field] == value, field
    assert header["UseBias"] == (1 if "UseBias" in attached else 0)


# --- end to end ------------------------------------------------------------------------------


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_a_streamk_synthesis_carries_the_pin_and_the_shipped_epilogue(tmp_path):
    import yaml
    from kintsugi.advisor.zeroshot import synth

    record = synth.synthesize(
        "gfx1201",
        "f16->f16/f32",
        "NN",
        tmp_path,
        progress=lambda _m: None,
        generations=1,
        offspring=8,
        limits={"extra_rounds": 0},
        always_on={"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"},
    )
    assert record["outcome"] == "built", record.get("loader_check")
    assert record["build_check"]["status"] == "accepted", record["build_check"]
    required = record["required_settings"]
    assert required["kernel_parameters_verified"] == record["kernel_count"] >= 1
    assert all(kernel["stream_k"] for kernel in record["kernels"])
    post = required["attachment"]
    assert post["attached"] == ["Activation", "UseBias", "BiasDataTypeList", "UseScaleAlphaVec"]
    assert record["problem_type"] == "Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs"
    # Published IDs point at the re-derived certificates; the searched one is kept beside.
    assert record["epilogue"] is True
    for kernel in record["kernels"]:
        assert kernel["searched_parameters"] and kernel["certificate_sha256"]
        assert kernel["search_certificate_sha256"] != kernel["certificate_sha256"]
    path = Path(record["logic_file"])
    assert path.name == f"gfx1201_{record['problem_type']}.yaml"
    assert [p.name for p in tmp_path.glob("*.yaml")] == [path.name]
    document = yaml.safe_load(path.read_text())
    header = document[4] if isinstance(document, list) else document["ProblemType"]
    assert header["ActivationType"] == "hipblaslt_all" and header["BiasDataTypeList"] == [0, 4]


@needs_generator
@needs_scorer
def test_a_type_that_refuses_the_pin_fails_and_says_so(tmp_path, monkeypatch):
    # TensileLite refuses StreamK only for grouped or general-batch GEMM, which no zero-shot type
    # is, so this makes the generator refuse every pinned candidate.
    from kintsugi.advisor.zeroshot import oracle, synth

    derive = oracle.Oracle._derive

    def refuse_streamk(self, genome):
        if "StreamK" in genome:
            return oracle.Certificate(genome, False, ["Stream-K refused for this type"])
        return derive(self, genome)

    monkeypatch.setattr(oracle.Oracle, "_derive", refuse_streamk)
    record = synth.synthesize(
        "gfx1201",
        "f16->f16/f32",
        "NT",
        tmp_path,
        progress=lambda _m: None,
        generations=1,
        offspring=8,
        limits={"extra_rounds": 0},
        always_on={"kernel_parameters": {"StreamK": 3}},
    )
    assert record["outcome"] == "failed"
    assert "required kernel parameters StreamK=3" in record["reason"]
    assert record["refusals"] == {
        "Stream-K refused for this type": record["starting_kernels_refused"]
    }
    assert not list(tmp_path.glob("*.yaml"))


@pytest.mark.skipif(not (LOGIC / "asm_full").is_dir(), reason="requires the shipped logic tree")
@needs_tensilelite
def test_the_shipped_table_matches_the_logic_tree():
    current = always_on.survey(LOGIC / "asm_full")
    assert {k: v for k, v in current.items() if k != "logic_root"} == {
        k: v for k, v in SHIPPED.items() if k != "logic_root"
    }, "regenerate with: python3 -m kintsugi.advisor.zeroshot.always_on <Logic/asm_full>"


@needs_tensilelite
def test_the_table_writer_counts_the_headers_it_can_read_and_writes_a_row_per_line(
    tmp_path, capsys
):
    root, key = tmp_path / "asm_full", always_on.type_key({"DataType": 0})
    (root / "gfxT" / "Origami").mkdir(parents=True)
    (root / "gfxT" / "Origami" / "read.yaml").write_text(
        "ArchitectureName: gfxT\nProblemType:\n  DataType: 0\n  UseBias: 1\nSolutions: []\n"
    )
    # These are no headers. One is torn, one has no ProblemType and one is not logic at all.
    (root / "gfxT" / "torn.yaml").write_text("ArchitectureName: gfxT\nProblemType: [\n")
    (root / "gfxT" / "bare.yaml").write_text("ArchitectureName: gfxT\nSolutions: []\n")
    (root / "gfxT" / "notes.txt").write_text("ProblemType: {DataType: 0}\n")
    table = always_on.survey(root)
    assert table["files"] == 1 and list(table["arch"]) == list(table["origami"]) == ["gfxT"]
    row = table["any"][key]
    assert row == table["arch"]["gfxT"][key] == table["origami"]["gfxT"][key]
    assert row["files"] == 1 and row["header"]["UseBias"] == 1
    assert list(row["header"]) == sorted(always_on.HEADER_FIELDS)
    # The command writes that table, one (architecture, type key) row per line.
    written = tmp_path / "table.json"
    assert always_on.main([str(root), "--output", str(written)]) == 0
    assert capsys.readouterr().out == f"1 headers, 1 type keys -> {written}\n"
    assert json.loads(written.read_text()) == table
    line = f"{json.dumps(key)}: {json.dumps(row, sort_keys=True)}"
    held = [text.strip().rstrip(",") for text in written.read_text().splitlines() if key in text]
    assert held == [line] * 3  # under "any", under the architecture, under its Origami logic
    # And as a module, which is how the shipped table is regenerated.
    again = tmp_path / "again.json"
    done = subprocess.run(  # nosec B603: this interpreter, the module under test
        [sys.executable, "-m", "kintsugi.advisor.zeroshot.always_on", str(root)]
        + ["--output", str(again)],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path)),
    )
    assert (done.returncode, done.stdout) == (0, f"1 headers, 1 type keys -> {again}\n"), done
    assert again.read_text() == written.read_text()


# --- MCP -------------------------------------------------------------------------------------


def test_mcp_schema_checks_always_on(tmp_path):
    server = Server(tmp_path, library_free=True)
    for bad in (
        {"kernel_parameters": {"StreamK": 2}},
        {"kernel_parameters": {"DepthU": 64}},
        {"epilogue": ["Relu"]},
        {"epilogue": "all"},
        {"epilogue": True},
    ):
        with pytest.raises(InvalidArguments):
            server.handlers.call(
                "kintsugi_build_library",
                {"description": "fp16 NN on gfx1201", "required_settings": bad},
            )
    # always_on is no field of the tool, whatever value it holds.
    for former in (
        {"in_process": {"StreamK": 2}},
        {"in_process": {"DepthU": 64}},
        {"post_selection": ["Relu"]},
        {"post_selection": "all"},
        {"epilogue": True},
        {"in_process": {"StreamK": 3}},
        {"in_process": {"StreamK": 4}},
        {"post_selection": ["Activation"]},
        {"kernel_parameters": {"StreamK": 3}},
    ):
        with pytest.raises(InvalidArguments) as refused:
            server.handlers.call(
                "kintsugi_build_library",
                {"description": "fp16 NN on gfx1201", "always_on": former},
            )
        assert str(refused.value) == "arguments.always_on is not a known field"


def test_always_on_needs_a_library_free_server(tmp_path, monkeypatch, capsys):
    for mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(mask, "-1")
    server = Server(tmp_path)
    with pytest.raises(InvalidArguments, match="zero-shot"):
        server.handlers.call(
            "kintsugi_build_library",
            {
                "description": "fp16 NN on gfx1201",
                "required_settings": {"kernel_parameters": {"StreamK": 3}},
            },
        )
    with pytest.raises(InvalidArguments) as unknown:
        server.handlers.call(
            "kintsugi_build_library",
            {"description": "fp16 NN on gfx1201", "always_on": {"in_process": {"StreamK": 3}}},
        )
    assert str(unknown.value) == "arguments.always_on is not a known field"
    with pytest.raises(SystemExit):
        server_module.arguments(["--required-settings", '{"kernel_parameters": {"StreamK": 3}}'])
    with pytest.raises(SystemExit):
        server_module.arguments(
            ["--no-existing-logic", "--required-settings", '{"kernel_parameters": {"X": 1}}']
        )
    options = server_module.arguments(
        ["--no-existing-logic", "--required-settings", '{"kernel_parameters": {"StreamK": 3}}']
    )
    assert options.required_settings.in_process == {"StreamK": 3}
    # --library-free and --always-on are no options, and in_process is no key of the settings,
    # alone or beside kernel_parameters.
    capsys.readouterr()
    settings, former = '{"kernel_parameters": {"StreamK": 3}}', '{"in_process": {"StreamK": 3}}'
    both = '{"kernel_parameters": {"StreamK": 3}, "in_process": {"StreamK": 3}}'
    no_option = "unrecognized arguments: "
    not_settings = (
        "--required-settings: required_settings takes {'kernel_parameters': {...}, "
        "'epilogue': [...]}"
    )
    for given, said in (
        (["--library-free"], no_option + "--library-free"),
        (["--no-existing-logic", "--always-on", settings], f"{no_option}--always-on {settings}"),
        (["--no-existing-logic", "--required-settings", former], not_settings),
        (
            ["--library-free", "--always-on", former],
            f"{no_option}--library-free --always-on {former}",
        ),
        (["--always-on", former], f"{no_option}--always-on {former}"),
        (["--no-existing-logic", "--required-settings", both], not_settings),
    ):
        with pytest.raises(SystemExit):
            server_module.arguments(given)
        assert said in capsys.readouterr().err, given


def test_a_server_default_takes_the_setting_names_of_today_only(tmp_path):
    """A mapping with any key other than ``kernel_parameters`` and ``epilogue`` is refused
    before it is parsed, in the words ``always_on.parse`` has for a mapping it cannot take.
    ``parse`` itself also reads ``in_process`` and ``post_selection``. Parsed settings pass as
    they are."""
    said = "required_settings takes {'kernel_parameters': {...}, 'epilogue': [...]}"
    for given in (
        {"in_process": {"StreamK": 3}},
        {"post_selection": "shipped"},
        {"in_process": {"StreamK": 3}, "post_selection": ["UseBias"]},
        # One of those keys beside kernel_parameters or epilogue.
        {"kernel_parameters": {"StreamK": 3}, "in_process": {"StreamK": 3}},
        {"epilogue": ["UseBias"], "post_selection": ["UseBias"]},
        {"kernel_parameters": {"StreamK": 3}, "post_selection": ["UseBias"]},
        {"in_process": {"StreamK": 3}, "epilogue": ["UseBias"]},
        # Any other key.
        {"epilogue": [], "typo": 1},
        # in_process in a mapping that is no dict. ``parse`` takes no such mapping.
        MappingProxyType({"in_process": {"StreamK": 3}}),
    ):
        for library_free in (True, False):
            with pytest.raises(always_on.AlwaysOnError) as refused:
                Server(tmp_path, library_free=library_free, always_on=given)
            assert str(refused.value) == said, given
    today = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["UseBias"]}
    server = Server(tmp_path / "today", library_free=True, always_on=dict(today))
    assert server.always_on == always_on.parse(today) and server.always_on.as_dict() == today
    for index, part in enumerate(
        ({"kernel_parameters": {"StreamK": 3}}, {"epilogue": ["UseBias"]})
    ):
        server = Server(tmp_path / f"part{index}", library_free=True, always_on=part)
        assert server.always_on == always_on.parse(part) and server.always_on
    for index, nothing in enumerate((None, {})):
        assert not Server(tmp_path / f"none{index}", always_on=nothing).always_on
    # ``parse`` reads in_process and post_selection, and its result passes as it is.
    parsed = always_on.parse({"in_process": {"StreamK": 3}, "post_selection": ["UseBias"]})
    assert parsed == always_on.parse(today)
    assert Server(tmp_path / "parsed", library_free=True, always_on=parsed).always_on is parsed


# The live case skips only without the executable. A scorer that is there and fails is a failure.
has_scorer = pytest.mark.skipif(
    not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")),
    reason="set KINTSUGI_SCORER or put origami-score on PATH",
)


@pytest.mark.parametrize(
    "preflight", ["a scorer that answers", pytest.param("live", marks=has_scorer)]
)
def test_mcp_build_passes_server_and_call_settings_to_the_driver(tmp_path, monkeypatch, preflight):
    from kintsugi.advisor.zeroshot import driver, scoring

    if preflight != "live":  # the build asks the scorer first, so a fake answers for it
        monkeypatch.setattr(scoring, "probe_native", fakes.probe(True))
    seen = {}

    def build_all(arch, out_dir, **kwargs):
        seen.update(kwargs, arch=arch)
        settings = kwargs["always_on"].as_dict()
        return {"arch": arch, "outcome": "built", "required_settings": settings}

    monkeypatch.setattr(driver, "build_all", build_all)
    server = Server(tmp_path, library_free=True, always_on={"kernel_parameters": {"StreamK": 3}})
    monkeypatch.setattr(
        server.handlers,
        "_zero_shot_types",
        lambda *_a, **_k: ([{"type": "f16->f16/f32"}], []),
    )
    job = server.handlers.call(
        "kintsugi_build_library",
        {
            "description": "an Origami library of fp16 for gfx1201",
            "required_settings": {"epilogue": ["Activation"]},
            "wait_seconds": 30,
        },
    )
    assert job["state"] == "succeeded", job
    assert seen["always_on"].in_process == {"StreamK": 3}
    assert seen["always_on"].post_selection == ("Activation",)
    with pytest.raises(InvalidArguments, match="pinned to both"):
        server.handlers.call(
            "kintsugi_build_library",
            {
                "description": "an Origami library of fp16 for gfx1201",
                "required_settings": {"kernel_parameters": {"StreamK": 4}},
            },
        )


@needs_tensilelite
def test_the_coverage_gate_accepts_attached_scaling_only(tmp_path):
    import yaml
    from kintsugi.advisor.zeroshot import axes, coverage, oracle
    from tensilelite.Common.DataType import DataType

    ptype = axes.state(oracle.problem_type("f8->b8/f32", "NT", False))
    assert ptype["UseScaleAB"] == "" and ptype["UseScaleCD"] is False  # the request has none
    ptype.update(UseScaleAB="Scalar", UseScaleCD=True)
    # The header names the label's types and NT's transposes by TensileLite's own type ids.
    a, b, d, c = coverage.candidates()["f8->b8/f32"]["key"][:4]
    expected = {
        "MacDataTypeA": DataType(a).value,
        "MacDataTypeB": DataType(b).value,
        "DataTypeA": DataType(a).value,
        "DataTypeB": DataType(b).value,
        "DestDataType": DataType(d).value,
        "ComputeDataType": DataType(c).value,
        "TransposeA": False,
        "TransposeB": True,
    }
    assert {key: ptype[key] for key in expected} == expected
    path = tmp_path / "gfx1201_lib.yaml"
    path.write_text(yaml.safe_dump({"ArchitectureName": "gfx1201", "ProblemType": ptype}))
    written = coverage._header(path)[1]  # the file says the same, with the scaling
    assert {key: written[key] for key in expected} == expected
    assert (written["UseScaleAB"], written["UseScaleCD"]) == ("Scalar", True)
    args = ("gfx1201", "f8->b8/f32", "NT", str(path), tmp_path)
    both = {"UseScaleAB": "Scalar", "UseScaleCD": True}
    requested = ("UseScaleAB", "UseScaleCD")
    assert "UseScaleAB" in coverage.artifact_problem(*args)
    assert coverage.artifact_problem(*args, both, requested) is None
    assert "UseScaleCD" in coverage.artifact_problem(*args, {"UseScaleAB": "Scalar"}, requested)
    # A claim the job did not request is refused.
    assert "not requested" in coverage.artifact_problem(*args, both)
    # Refused when claim and header agree on a value the target's evidence does not carry.
    vector = dict(ptype, UseScaleAB="Vector")
    path.write_text(yaml.safe_dump({"ArchitectureName": "gfx1201", "ProblemType": vector}))
    why = coverage.artifact_problem(*args, dict(both, UseScaleAB="Vector"), requested)
    assert "against the evidence" in why
    # When the header omits a claimed scaling, the file says TensileLite's default, which is off.
    bare = {k: v for k, v in ptype.items() if not k.startswith("UseScale")}
    path.write_text(yaml.safe_dump({"ArchitectureName": "gfx1201", "ProblemType": bare}))
    assert "UseScale" in coverage.artifact_problem(*args, both, requested)


@needs_generator
def test_a_job_passes_settings_to_workers_and_reports_unmet_patterns(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from kintsugi.advisor.zeroshot import coverage, driver

    from .test_coverage import row, write_logic

    label = "f8->b8/f32"
    monkeypatch.setattr(coverage, "_MATRIX", {"gfxX": [row(label, "served")]})
    monkeypatch.setattr(coverage, "_MX", {"gfxX": {}})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfxX": []})
    fields = {"UseScaleAB": "Scalar", "UseScaleCD": True}
    seen = []

    def worker(arch, label, layout, out_dir, deny, options):
        seen.append(options)
        audit = Path(out_dir) / "audit" / f"{layout}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text("{}")
        record = {
            "type": label,
            "layout": layout,
            "outcome": "built",
            "file_read_audit": {"file": str(audit), "clean": True, "violations": 0},
        }
        if "always_on" not in options:
            return dict(record, logic_file=write_logic(out_dir, arch, label, layout))
        refused = {"UseBias": "shipped ..."} if layout == "TT" else {}
        post = {"attached": ["UseScaleAB", "UseScaleCD"], "refused": refused, "fields": fields}
        return dict(
            record,
            logic_file=write_logic(out_dir, arch, label, layout, **fields),
            required_settings={
                **options["always_on"],
                "kernel_parameters_verified": 3,
                "attachment": post,
            },
        )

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
    settings = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["UseScaleAB", "UseScaleCD"]}
    result = driver.build_all(
        "gfxX", tmp_path / "job", progress=lambda _m: None, always_on=settings
    )
    # ``always_on`` is the keyword a worker's ``synth.synthesize`` takes the settings under.
    assert all(options["always_on"] == settings for options in seen) and len(seen) == 4
    # The job records them under their name, in the options too.
    assert result["options"]["required_settings"] == settings
    assert "always_on" not in result["options"] and "always_on" not in result
    assert result["coverage"]["passes"], result["coverage"]["reasons"]
    assert result["required_settings"]["unmet"] == [
        {"type": label, "layout": "TT", "refused": {"UseBias": "shipped ..."}}
    ]
    verified = {r["required_settings"]["kernel_parameters_verified"] for r in result["libraries"]}
    assert verified == {3}
    plain = driver.build_all("gfxX", tmp_path / "plain", progress=lambda _m: None)
    assert "always_on" not in seen[-1] and plain["coverage"]["passes"]
    assert "required_settings" not in plain["options"]
    assert plain["required_settings"] == {"kernel_parameters": {}, "epilogue": [], "unmet": []}


def test_a_server_default_needs_library_free(tmp_path):
    with pytest.raises(ValueError, match="--no-existing-logic"):
        Server(tmp_path, always_on={"kernel_parameters": {"StreamK": 3}})


def test_mcp_guidance_separates_scaled_variants_from_attached_scaling(tmp_path):
    from kintsugi.mcp import tools

    assert "attach scaling support" in tools.INSTRUCTIONS
    assert "BiasDataTypeList needs UseBias" in tools.INSTRUCTIONS
    plain = Server(tmp_path / "a", library_free=True).handlers._epilogue_note()
    assert "no gradient, aux output or A/B scaling" in plain
    shipped = Server(
        tmp_path / "b", library_free=True, always_on={"epilogue": "shipped"}
    ).handlers._epilogue_note()
    assert "UseScaleAB" in shipped and "required_settings epilogue" in shipped


def test_the_installed_package_carries_the_pattern_table(tmp_path):
    """Stage the package with the benchmarks component's install filter and look a type up."""
    import fnmatch
    import re
    import shutil
    import subprocess
    import sys

    package = Path(always_on.__file__).resolve().parents[2]
    text = (package.parents[1] / "CMakeLists.txt").read_text()
    block = re.search(r'utilities/kintsugi"\s+DESTINATION.*?FILES_MATCHING(.*?)\)', text, re.S)
    keep = re.findall(r'PATTERN "([^"]+)"(?!\s+EXCLUDE)', block[1])
    share = tmp_path / "share"
    for source in package.rglob("*"):
        relative = source.relative_to(package)
        if {"tests", "__pycache__"} & set(relative.parts) or not source.is_file():
            continue
        if any(fnmatch.fnmatch(source.name, pattern) for pattern in keep):
            (share / "kintsugi" / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, share / "kintsugi" / relative)
    check = (
        f"import sys; sys.path.insert(0, {str(share)!r})\n"
        "from kintsugi.advisor.zeroshot import always_on\n"
        "print(sorted(always_on.plan('gfx1201', 'H,H,H,S', ['Activation'])['fields']))\n"
    )
    done = subprocess.run(
        [sys.executable, "-ISB", "-c", check], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "['Activation']"


def test_a_worker_beside_the_package_may_read_only_its_pattern_table(tmp_path):
    from kintsugi.advisor.zeroshot import driver

    # The documented layout, with the job created beside the package (utilities/kintsugi).
    package = Path(always_on.__file__).resolve().parents[2]
    (tmp_path / "kintsugi").symlink_to(package)
    (tmp_path / "earlier-job").mkdir()
    job = tmp_path / "job"
    job.mkdir()
    guard = driver._guard(job, (), job / "audit.json")
    linked = tmp_path / "kintsugi/advisor/zeroshot" / always_on.SHIPPED_FILE.name
    assert guard.reason(str(linked)) is None
    assert guard.reason(str(always_on.SHIPPED_FILE)) is None
    assert guard.reason(str(tmp_path / "earlier-job/x.yaml"))
    assert guard.reason(str(tmp_path / "kintsugi/README.md"))


def test_a_failed_pinned_library_keeps_its_reason(tmp_path, monkeypatch, capsys):
    from concurrent.futures import Future

    from kintsugi.advisor import jobs
    from kintsugi.advisor.zeroshot import coverage, driver

    from .test_coverage import row

    label = "f16->f16/f32"
    monkeypatch.setattr(coverage, "_MATRIX", {"gfxX": [row(label, "served")]})
    monkeypatch.setattr(coverage, "_MX", {"gfxX": {}})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfxX": []})
    reason = "TensileLite refused every seed genome with the required kernel parameters StreamK=3"

    def worker(arch, label, layout, out_dir, deny, options):
        audit = Path(out_dir) / "audit" / f"{layout}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text("{}")
        return {
            "type": label,
            "layout": layout,
            "outcome": "failed",
            "reason": reason,
            "refusals": {"Stream-K refused for this type": 1680, "other": 2},
            "required_settings": options["always_on"],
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
    settings = {"kernel_parameters": {"StreamK": 3}}
    result = driver.build_all(
        "gfxX", tmp_path / "job", progress=lambda _m: None, always_on=settings
    )
    assert result["outcome"] == "failed"
    first = result["libraries"][0]
    assert first["error"] == reason
    assert tuple(first["refusal"]) == ("Stream-K refused for this type", 1680)
    assert {u["failed"] for u in result["required_settings"]["unmet"]} == {reason}
    assert len(result["required_settings"]["unmet"]) == 4
    runner = jobs.Jobs(tmp_path / "jobs")
    job = runner.start("library", lambda _job: result, wait=30)
    assert job.describe()["error"]["message"].startswith(f"{label} NN: {reason}")
    # The command line names each failed library with that reason and its most frequent
    # rejection.
    from kintsugi.advisor.zeroshot import provenance

    with monkeypatch.context() as patch:  # the session's facts, without reading the checkout
        patch.setattr(provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])})
        command = ["--arch", "gfxX", "--out", str(tmp_path / "cli"), "--pin", "StreamK=3"]
        assert driver.main(command) == 1
    said = capsys.readouterr().err
    for layout in coverage.LAYOUTS:
        lines = f"  {label} {layout}: {reason}\n    most frequent TensileLite rejection "
        assert lines + "(1680 starting kernels): Stream-K refused for this type\n" in said


@needs_generator
@needs_scorer
def test_vector_kernels_are_costed_as_stream_k_when_pinned(monkeypatch):
    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import synth

    search = synth.Synthesis(
        "gfx1201", "f32->f32/f32", "NN", progress=lambda _m: None, pins={"StreamK": 3}
    )
    search.choose_mode()
    if search.mode != "mac":
        pytest.skip(f"gfx1201 f32 searched in {search.mode} mode")
    search.make_sizes()
    seen = []
    of = models.Geometry.of

    def spy(solution, problem_type, stream_k=None):
        geometry = of(solution, problem_type, stream_k=stream_k)
        seen.append(geometry.stream_k)
        return geometry

    monkeypatch.setattr(models.Geometry, "of", spy)
    search.add(synth.seed_genomes("mac")[:24])
    assert search.kernels and seen and all(seen)
