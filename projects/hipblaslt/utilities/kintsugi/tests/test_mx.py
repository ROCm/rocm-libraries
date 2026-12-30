# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MX block scaling and 4-/6-bit inputs (catalog, staged verdicts, generation, gate).

The catalog tests pin ``mx`` to its sources (TensileLite's validators and tables, the hipBLASLt
API). The staged verdicts and the generation need TensileLite's generator, the ROCm compiler
for gfx950 and gfx1250, and origami-score. CPU only.
"""

import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import (
    always_on,
    coverage,
    driver,
    freeze,
    guard,
    mx,
    provenance,
    scoring,
)

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_coverage import every
from .test_zeroshot import needs_scorer

HIPBLASLT = Path(__file__).resolve().parents[3]
GENERATOR = HIPBLASLT / "tensilelite/tensilelite"
PRE, PACKED, TILE = "BLK32_UE8M0_32_8_EXT", "VEC32_UE8M0", "BLK32_UE8M0_128_4_EXT"
F8, FP4 = "f8->bf16/f32", "fp4->f32/f32"
F8N = "f8n->bf16/f32"
INSTRUCTION = [16, 16, 128, 1]


def case(label, layout, scale_a=None, scale_b=None, store_a="column", store_b="column"):
    return mx.Case(label, layout, scale_a, scale_b, store_a, store_b)


@pytest.fixture(scope="module")
def ready():
    """Skip the tests of an architecture the local ROCm compiler cannot assemble for."""
    seen = {}

    def check(arch):
        if arch not in seen:
            try:
                coverage.preflight(arch)
                seen[arch] = None
            except coverage.CoverageError as error:
                seen[arch] = str(error)
        if seen[arch]:
            pytest.skip(f"no {arch} toolchain here: {seen[arch]}")

    return check


@pytest.fixture
def unprobed(monkeypatch):
    """No verdict is kept from an earlier test, so the next one is probed."""
    monkeypatch.setattr(mx, "_LIBRARY", {})


# --- the catalog is its sources ---------------------------------------------------------------


def test_api_tables_are_the_hipblaslt_sources():
    assert mx.api_tables(HIPBLASLT) == mx.API
    read = {name: (HIPBLASLT / path).read_text() for name, path in mx.SOURCES.items()}
    for rule, (source, quotes) in mx.API_RULES.items():
        for quote in quotes:
            assert quote in read[source], (rule, quote)


def sources(root, name, pattern, replacement):
    """A copy of the API sources under ``root`` with one edit of the source ``name``."""
    for source, path in mx.SOURCES.items():
        text = (HIPBLASLT / path).read_text()
        if source == name:
            text, count = re.subn(pattern, replacement, text, count=1)
            assert count == 1, pattern
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return root


def test_api_tables_read_every_enumerator_and_both_operands(tmp_path):
    end = rf"(\n\s*){mx.ENUM}END\n"
    grown = sources(tmp_path / "grown", "header", end, rf"\1{mx.ENUM}FUTURE=1020,\1{mx.ENUM}END\n")
    found = mx.api_tables(grown)
    assert found["modes"]["FUTURE"] == [1020, None, None] and found != mx.API
    odd = sources(
        tmp_path / "odd", "header", end, rf"\1{mx.ENUM}FUTURE = (1 << 4),\1{mx.ENUM}END\n"
    )
    with pytest.raises(ValueError, match="cannot read the enumerator"):
        mx.api_tables(odd)
    # B's switch storing another scale format than A's for one MX mode.
    uneven = sources(
        tmp_path / "uneven",
        "modes",
        r"(scaleBType\s*=\s*RocblasltContractionProblem::ScalingFormat::)Block_32_UE8M0;",
        r"\1Block_16_UE8M0;",
    )
    with pytest.raises(ValueError, match="A and B map differently"):
        mx.api_tables(uneven)


def test_the_handles_rocroller_rule_is_read_whole_or_reported(tmp_path):
    clause = r'arch\.find\("\w+"\) != std::string::npos'
    listed = mx.api_tables(HIPBLASLT)["rocroller"]["never"]
    assert listed
    # One more clause of the condition, and a condition of its own.
    more = sources(
        tmp_path / "more",
        "handle",
        rf"({clause})\)(\s*\{{\s*useRocRoller = 0;)",
        r'\1 || arch.find("gfxNEW") != std::string::npos)\2',
    )
    assert mx.api_tables(more)["rocroller"]["never"] == [*listed, "gfxNEW"]
    apart = sources(
        tmp_path / "apart",
        "handle",
        r"(useRocRoller = 0;\s*\}\s*)else if\(rocRollerEnvVal\)",
        r'\1else if(arch.find("gfxNEW") != std::string::npos)\n    {\n        useRocRoller = 0;'
        r"\n    }\n    else if(rocRollerEnvVal)",
    )
    assert mx.api_tables(apart)["rocroller"]["never"] == [*listed, "gfxNEW"]
    # A condition the reader does not know is an error, not an empty list.
    odd = sources(
        tmp_path / "odd",
        "handle",
        rf"if\({clause}( \|\| {clause}\)\s*\{{\s*useRocRoller = 0;)",
        r'if(arch.rfind("gfxNEW", 0) == 0\1',
    )
    with pytest.raises(ValueError, match="cannot read the rule that turns rocRoller off"):
        mx.api_tables(odd)
    # A handle without the rule turns rocRoller off for no architecture.
    none = sources(
        tmp_path / "none",
        "handle",
        rf"if\({clause}(?:\s*\|\|\s*{clause})*\)\s*\{{\s*useRocRoller = 0;\s*\}}\s*"
        r"else if\(rocRollerEnvVal\)",
        "if(rocRollerEnvVal)",
    )
    assert mx.api_tables(none)["rocroller"]["never"] == []


def test_the_hosts_fp8_encoding_check_is_about_fnuz_inputs_alone():
    """``mx.api`` applies the rule of ``validateFp8InputEncoding`` for a block scale from the
    API tables. The probe excludes any other FNUZ input on a target that computes the other
    encoding at the generation stage."""
    host = (HIPBLASLT / mx.SOURCES["host"]).read_text()
    check = host[host.index("rocblaslt_status validateFp8InputEncoding(") :]
    check = check[: check.index("\n}\n")]
    fnuz = {hip for hip, name in mx.API["types"].items() if name.endswith("_fnuz")}
    assert fnuz and set(re.findall(r"type == (HIP_R_8F_\w+)", check)) == fnuz
    assert re.search(
        r"if\(!isFnuz\(prob\.a_type\) && !isFnuz\(prob\.b_type\)\)\s*"
        r"return rocblaslt_status_success;",
        check,
    )
    table = mx.API["fp8_encoding"]
    assert set(table["inputs"]) == fnuz and len(table["inputs"]) == len(fnuz)
    (prefix,) = table["block_scaled"]
    assert f'.substr(0, {len(prefix)}) == "{prefix}";' in check
    assert check.count(f"return rocblaslt_status_{table['status']};") == 2
    assert table["status"] == "not_supported"


def test_the_hosts_fp8_encoding_rule_is_read_whole_or_reported(tmp_path):
    compared = r'\.substr\(0, \d+\) == "\w+";'
    renamed = sources(tmp_path / "renamed", "host", compared, '.substr(0, 6) == "gfxNEW";')
    found = mx.api_tables(renamed)["fp8_encoding"]
    assert found == dict(mx.API["fp8_encoding"], block_scaled=["gfxNEW"])
    # A prefix shorter than the name it is compared with never matches.
    short = sources(tmp_path / "short", "host", compared, '.substr(0, 3) == "gfxNEW";')
    with pytest.raises(ValueError, match="cannot read the rule of validateFp8InputEncoding"):
        mx.api_tables(short)
    # A condition the reader does not know is an error, not an empty list.
    odd = sources(
        tmp_path / "odd",
        "host",
        r"(const bool \w+ = std::string_view\(handle->properties\.gcnArchName\))"
        r'\.substr\(0, \d+\) == ("\w+");',
        r"\1.find(\2) != std::string_view::npos;",
    )
    with pytest.raises(ValueError, match="cannot read the rule of validateFp8InputEncoding"):
        mx.api_tables(odd)
    # So is a check that refuses the block scale under one more condition.
    more = sources(
        tmp_path / "more",
        "host",
        r"(isBlockScaling\(prob\.scaleBType\)\))\)(\s*return rocblaslt_status_not_supported;)",
        r"\1 && prob.k > 0)\2",
    )
    with pytest.raises(ValueError, match="cannot read the rule of validateFp8InputEncoding"):
        mx.api_tables(more)


def test_no_api_validator_ties_a_narrow_input_to_a_block_scale():
    """The evidence of ``api`` for plain 4- and 6-bit requests. The library's only use of the
    narrow-type predicate checks batch offsets, and the scale-mode switch names no data type."""
    uses = []
    for path in (HIPBLASLT / "library/src").rglob("*"):
        if path.suffix in (".cpp", ".hpp", ".h") and "rocroller" not in path.parts:
            for line in path.read_text(errors="replace").splitlines():
                if "hip_datatype_is_mxtype(" in line and "constexpr" not in line:
                    uses.append(line.strip())
    assert uses and all("batch_offset_" in line for line in uses), uses
    host = (HIPBLASLT / mx.SOURCES["host"]).read_text()
    start = host.index("switch(prob.scaleAType)")
    switch = host[start : host.index("switch(prob.scaleBType)", start)]
    assert "a_type" not in switch and "HIP_R_" not in switch


@needs_generator
def test_every_public_scale_mode_is_an_mx_mode_or_says_why_not():
    classes = {name: mx.mode_class(name) for name in mx.API["modes"]}
    assert {name for name, kind in classes.items() if kind == "mx"} == set(mx.modes())
    assert len(set(classes.values())) == 4 and len(mx.modes()) == 9
    assert {row["scale"] for row in mx.modes().values()} == set(mx.scale_types())
    assert set(mx.API["mx"]) == set(mx.API["needs"])
    assert set(mx.API["mx"]) <= set(mx.API["bench"])  # the bench has a value for each MX mode


@needs_generator
def test_catalog_is_complete_against_the_generator():
    from tensilelite.Common.DataType import DataType
    from tensilelite.Common.ValidParameters import validParameters
    from tensilelite.SolutionStructs.Validators import MXScaleFormat as validator

    assert set(mx.matrix_types()) == {DataType(v).toChar() for v in validator._MX_ALL}
    inputs = {t for row in coverage.candidates().values() for t in row["key"][:2]}
    axes = mx.axes()
    # Every input type of the typed-GEMM table is an MX matrix class or excluded with a reason.
    assert inputs == (set(mx.matrix_types()) & inputs) | set(axes["operand_types"]["excluded"])
    assert set(coverage.FAMILY_CAPS) <= set(mx.matrix_types())
    assert set(mx.matrix_types()) <= set(mx.hip_types())  # the API can name each of them
    formats = mx.scale_formats()
    assert list(formats) == validParameters["MXScaleFormat"][1:]
    # Every layout a kernel can declare answers some scale mode, so an added one must be classified.
    assert {f for need in mx.API["layouts"].values() for f in need} == set(formats)
    assert set(axes["scale_modes"]["excluded"]) | set(mx.modes()) == set(mx.API["modes"])
    assert axes["free_block"]["values"] == [1] and axes["block_sizes"] == [16, 32, 128]


@needs_generator
def test_every_typed_tuple_has_a_disposition_and_a_new_mx_input_is_a_label(monkeypatch):
    found = mx.dispositions()
    classes = set(mx.matrix_types())
    assert list(found) == list(coverage.candidates())
    for label, why in found.items():
        inputs = set(coverage.candidates()[label]["key"][:2])
        assert (why == "mx") == bool(classes & inputs) and why, label
    assert mx.labels() == tuple(label for label, why in found.items() if why == "mx")
    valid, hpa = coverage._tables()
    monkeypatch.setattr(coverage, "_tables", lambda: ([*valid, ("F4", "H", "S", "S")], hpa))
    coverage.candidates.cache_clear()
    try:
        (new,) = set(mx.dispositions()) - set(found)
        assert mx.dispositions()[new] == "mx" and len(mx.labels()) == len(found_mx(found)) + 1
        assert next(mx.cases(only=(new,))).label == new
    finally:
        monkeypatch.undo()
        coverage.candidates.cache_clear()


def found_mx(dispositions):
    return [label for label, why in dispositions.items() if why == "mx"]


@needs_generator
def test_rules_and_refusals_quote_the_generator():
    for rule in mx.RULES:
        text = (GENERATOR / rule.source).read_text()
        assert rule.quotes and all(quote in text for quote in rule.quotes), rule.name
    for pattern, kind, source, quote in mx.REFUSALS:
        assert kind in mx.KINDS and quote in (GENERATOR / source).read_text(), pattern
        assert mx._generator_line(source, quote).startswith(f"{source}:"), pattern


@needs_generator
def test_cases_are_the_whole_product_and_round_trip(monkeypatch, capsys):
    scales = len(mx.modes()) + 1
    wide = list(mx.cases(only=(F8,)))
    narrow = list(mx.cases(only=(FP4,)))
    # 4 layouts x scale pairs x 2 storages per operand; unscaled is a case for narrow types only.
    assert len(wide) == 4 * (scales**2 - 1) * 4 and len(narrow) == 4 * scales**2 * 4
    assert all(mx.parse_id(mx.case_id(c)) == c for c in wide + narrow)
    assert mx.storages("F6")[1] == "tiled" and mx.storages("F4")[1] == "swizzled"
    with pytest.raises(ValueError, match="not an MX case"):
        mx.parse_id("f8->bf16/f32 TN nonsense+none column/column")
    # A name that is no MX label is refused everywhere, never silently ignored.
    with pytest.raises(ValueError, match="not MX labels"):
        list(mx.cases(only=("F8Typo",)))
    with pytest.raises(ValueError, match="not MX labels"):
        mx.matrix("gfx950", only=["f32->f32/f32"])
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    assert mx.main(["--arch", "gfx950", "--type", "F8Typo"]) == 2
    assert "not MX labels: ['F8Typo']" in capsys.readouterr().err


# --- stage 1: API and backend routing ---------------------------------------------------------


@needs_generator
@pytest.mark.parametrize(
    "arch, wanted, status, words",
    [
        ("gfx950", case(F8, "TN", PRE, PRE), "pass", "TensileLite library lookup"),
        ("gfx950", case("b8->f32/f32", "TN", PRE, PRE), "conditional", "rocRoller"),
        ("gfx950", case(F8, "TN", PACKED, PACKED), "conditional", "HIPBLASLT_USE_ROCROLLER=0"),
        ("gfx1250", case(F8, "TN", PACKED, PACKED), "pass", "TensileLite library lookup"),
        ("gfx1201", case(F8, "TN", PACKED, PACKED), "conditional", "no block-scaled kernel"),
        # Two scales of different modes, whatever layout each needs; one scale alone is a request.
        ("gfx950", case(F8, "TN", PACKED, PRE), "excluded", "rocblaslt_epilogue_valid_args"),
        ("gfx950", case(F8, "TN", PACKED, "VEC16_UE8M0_EXT"), "excluded", "one format"),
        ("gfx1250", case(F8, "TN", "VEC16_UE4M3", "VEC16_UE5M3_EXT"), "excluded", "one format"),
        ("gfx950", case(F8, "TN", PRE, None), "conditional", "rocRoller"),
        ("gfx1250", case(F8, "TN", None, PACKED), "pass", "TensileLite library lookup"),
        ("gfx950", case(F8, "NN", PRE, PRE, "swizzled"), "excluded", "op(A) = T"),
        ("gfx950", case(F8, "TT", PRE, PRE, "column", "swizzled"), "excluded", "op(B) = N"),
        ("gfx950", case("fp6->f32/f32", "TN", PRE, PRE, "tiled"), "excluded", "128x4"),
        ("gfx950", case("fp6->f32/f32", "TN", TILE, TILE), "excluded", "128x4"),
        ("gfx950", case("fp6->f32/f32", "TN", TILE, TILE, "tiled"), "pass", "TensileLite"),
        ("gfx950", case(FP4, "NN"), "pass", "no rule ties a 4- or 6-bit input"),
        # The host's fp8 encoding check refuses a FNUZ input with a block scale on either operand.
        ("gfx950", case(F8N, "TN", PACKED, PACKED), "excluded", "validateFp8InputEncoding"),
        ("gfx950", case(F8N, "TN", PRE, PRE), "excluded", "rocblaslt_status_not_supported"),
        ("gfx950", case(F8N, "TN", PRE, None), "excluded", "validateFp8InputEncoding"),
        ("gfx950", case(F8N, "TN", None, PACKED), "excluded", "validateFp8InputEncoding"),
        # It accepts the same input without one, and on a target it does not name.
        ("gfx950", case(F8N, "TN"), "pass", "TensileLite library lookup"),
        (
            "gfx950",
            case(F8N, "TN", "VEC16_UE8M0_EXT", "VEC16_UE8M0_EXT"),
            "pass",
            "TensileLite library lookup",
        ),
        ("gfx1250", case(F8N, "TN", PACKED, PACKED), "pass", "TensileLite library lookup"),
        ("gfx942", case(F8N, "TN", PACKED, PACKED), "conditional", "no block-scaled kernel"),
    ],
)
def test_api_stage_follows_the_hipblaslt_rules(arch, wanted, status, words):
    found = mx.api(arch, wanted)
    assert found["status"] == status and words in found["reason"], found
    assert found["source"].endswith((".hpp", ".cpp"))


@needs_generator
def test_api_accepts_no_two_different_scale_modes():
    mixed = [c for c in mx.cases(only=(F8, FP4)) if c.scale_a and c.scale_b]
    assert all(
        (mx.api(arch, c)["status"] == "excluded") or c.scale_a == c.scale_b
        for arch in ("gfx950", "gfx1250")
        for c in mixed
    )


@needs_generator
def test_backend_routing_comes_from_the_api_tables(monkeypatch):
    wanted = case(F8, "TN", PACKED, PACKED)
    assert mx.api("gfx1250", wanted)["backend"] == "tensilelite"
    monkeypatch.setitem(mx.API, "rocroller", dict(mx.API["rocroller"], never=[]))
    assert mx.api("gfx1250", wanted)["backend"] == "rocroller"


@needs_generator
def test_the_fnuz_refusal_comes_from_the_api_tables(monkeypatch):
    wanted = case(F8N, "TN", PACKED, PACKED)
    refused = mx.api("gfx950", wanted)
    assert refused["status"] == "excluded" and "backend" not in refused
    assert refused["source"] == "tensile_host.cpp"
    found = mx.verdict("gfx950", wanted)
    assert found["status"] == "excluded" and found["stage"] == "api"
    assert found["reason"] == refused["reason"]
    assert all(found["stages"][name]["status"] == "skipped" for name in mx.STAGES[1:])
    # The OCP input of the same request is not the check's business.
    assert mx.api("gfx950", case(F8, "TN", PACKED, PACKED))["status"] == "conditional"
    table = mx.API["fp8_encoding"]
    monkeypatch.setitem(mx.API, "fp8_encoding", dict(table, block_scaled=[]))
    assert mx.api("gfx950", wanted)["status"] == "conditional"
    monkeypatch.setitem(mx.API, "fp8_encoding", dict(table, block_scaled=["gfxNEW"]))
    assert mx.api("gfx950", wanted)["status"] == "conditional"
    assert mx.api("gfxNEW1", wanted)["status"] == "excluded"
    # The host compares the start of the name.
    assert mx.api("a-gfxNEW", wanted)["status"] == "conditional"
    monkeypatch.setitem(mx.API, "fp8_encoding", dict(table, inputs=[]))
    assert mx.api("gfx950", wanted)["status"] == "conditional"


# --- the search for a kernel ------------------------------------------------------------------


class Scripted:
    """An oracle whose generator answers ``refusals(parameters)`` and whose assembler accepts
    every kernel."""

    def __init__(self, refusals):
        self.refusals = refusals

    def derive(self, parameters):
        reasons = self.refusals(parameters)
        return SimpleNamespace(legal=not reasons, reasons=reasons, state=dict(parameters))

    def assembles(self, certificate):
        return None


def search(refusals):
    return mx._search(Scripted(refusals), [INSTRUCTION], [None])


def swizzle(side):
    return f"Tensor {side} swizzling requires DirectToVgpr{side}"


@needs_generator
def test_search_meets_a_requirement_on_each_operand_with_its_own_parameter():
    found = search(lambda p: [swizzle(s) for s in "AB" if not p.get(f"DirectToVgpr{s}")])["found"]
    assert found["pins"] == {"DirectToVgprA": True, "DirectToVgprB": True}
    # B's requirement is not met by A's parameter, so it does not persist.
    assert mx._met([swizzle("B")], {"DirectToVgprA": True}) is None
    every_way = {"DirectToVgprB": True, "UseSubtileImpl": True, "TDMInst": 3}
    assert mx._met([swizzle("B")], every_way)[0] == "persisting"


@needs_generator
def test_search_takes_the_generators_other_ways_to_meet_a_requirement():
    def subtile_only(parameters):
        if parameters.get("UseSubtileImpl"):
            met = parameters.get("GlobalSplitU") == 1
            return [] if met else ["UseSubtileImpl=1 without persistence requires GlobalSplitU=1"]
        if parameters.get("DirectToVgprA"):
            return ["no DirectToVgpr support for this input data type"]
        return [swizzle("A")]

    result = search(subtile_only)
    assert result["found"]["pins"] == {"UseSubtileImpl": True, "GlobalSplitU": 1}
    assert result["found"]["rules"] == ["swizzle", "no-split"]
    # The way that failed is kept with the generator's words.
    assert any(
        a["pins"] == {"DirectToVgprA": True} and "no DirectToVgpr support" in a["refusals"][0]
        for a in result["attempts"]
    )
    tdm_only = search(lambda p: [] if p.get("TDMInst") == 3 else [swizzle("A")])
    assert tdm_only["found"]["pins"] == {
        "DirectToVgprA": True,
        "UseSubtileImpl": True,
        "TDMInst": 3,
    }


@needs_generator
def test_search_without_a_kernel_is_explained_or_stays_open():
    # A requirement repeated with every parameter that meets it set is the generator's own limit.
    status, kind, reason, source = mx._root_cause(search(lambda p: [swizzle("A")])["closed"])
    assert (status, kind) == ("excluded", "persisting") and "still refused with" in reason
    assert source.startswith("SolutionStructs/Solution.py:")
    # Words nothing explains, and a line of repairs that does not end, explain nothing.
    status, kind, reason, _ = mx._root_cause(search(lambda p: ["an unknown refusal"])["closed"])
    assert (status, kind) == ("unexplained", None) and "an unknown refusal" in reason

    def wider(parameters):
        asked = parameters.get("LocalReadVectorWidth", 0) + 1
        return [f"LocalReadVectorWidth < MIInputPerThread {asked}"]

    status, kind, reason, _ = mx._root_cause(search(wider)["closed"])
    assert (status, kind) == ("unexplained", None) and "repair limit" in reason
    assert mx._root_cause([])[0] == "unexplained"
    # Writers closed by rules come first in the reason, four of them; a requirement that
    # persists once met is named however many rules come before it.
    rules = [
        dict(at="generator", kind="rule", source="s", format="NoSwizzle", refusal=f"rule {n}")
        for n in range(6)
    ]
    stuck = dict(rules[0], kind="persisting", refusal="width (still refused with VectorWidthA=8)")
    status, kind, reason, _ = mx._root_cause(rules + [stuck])
    assert (status, kind) == ("excluded", "rule")
    shown = "rule 3; NoSwizzle: width (still refused with VectorWidthA=8) (and 2 more)"
    assert reason.endswith(shown)
    assert mx._root_cause(rules)[2].endswith("NoSwizzle: rule 3 (and 2 more)")
    assert mx._root_cause(rules[:4])[2].endswith("NoSwizzle: rule 3")


@needs_generator
def test_an_instruction_tensilelite_cannot_name_is_no_assembler_refusal(monkeypatch):
    row = coverage.candidates()[F8]
    monkeypatch.setattr(mx, "_SCALED", {})
    unnamed = SimpleNamespace(instruction=lambda shape, mx_block=0: (None, "no mnemonic"))
    refused, attempts = mx._unscaled("gfx950", row, (32,), lambda: unnamed)
    assert refused == {} and attempts and all(a["at"] == "generator" for a in attempts)
    monkeypatch.setattr(mx, "_SCALED", {})
    missing = SimpleNamespace(instruction=lambda shape, mx_block=0: ("v_x", "invalid instruction"))
    refused, attempts = mx._unscaled("gfx950", row, (32,), lambda: missing)
    assert len(refused) == len(attempts) and all(a["at"] == "assembler" for a in attempts)


# --- scoring ----------------------------------------------------------------------------------


def capability(status="scoreable", blocks=(32, 32)):
    """A scorer's own report (``scoring.capability``) with these MX blocks among its inputs."""

    def report(arch, problem_type, **_):
        return {
            "status": status,
            "reason": "" if status == "scoreable" else "no Origami type for it",
            "types": {"a": "Float8", "b": "Float8"},
            "mx": {
                "blocks": {"MXBlockA": 32, "MXBlockB": 32},
                "ranking_inputs": {"a_mx_block_size": blocks[0], "b_mx_block_size": blocks[1]},
                "read_by_the_score": {"MXBlockA": False, "MXBlockB": False},
                "not_modelled": {"MXBlockA": "given to the ranking, but not costed"},
            },
        }

    return report


def test_mx_scoring_needs_the_scorer_to_show_that_it_takes_the_blocks(monkeypatch):
    scaled, unscaled = {"MXBlockA": 32, "MXBlockB": 32}, {"MXBlockA": 0, "MXBlockB": 0}
    monkeypatch.delattr(scoring, "capability", raising=False)
    ok, evidence = mx.represented("gfx950", scaled)
    assert not ok and "no scoring.capability" in evidence["reason"]
    assert mx.represented("gfx950", unscaled) == (True, None)
    monkeypatch.setattr(scoring, "capability", capability(), raising=False)
    ok, evidence = mx.represented("gfx950", scaled)
    assert ok and evidence["mx"]["ranking_inputs"]["a_mx_block_size"] == 32
    # What the model does with a block it is given stays in the evidence.
    assert evidence["mx"]["read_by_the_score"] == {"MXBlockA": False, "MXBlockB": False}
    assert "MXBlockA" in evidence["mx"]["not_modelled"]
    older = {"status": "scoreable", "mx": {"scorer_inputs": {"a_mx_block_size": 32}}}
    monkeypatch.setattr(scoring, "capability", lambda arch, problem_type: older, raising=False)
    ok, evidence = mx.represented("gfx950", {"MXBlockA": 32, "MXBlockB": 0})
    assert ok and evidence["mx"]["scorer_inputs"] == {"a_mx_block_size": 32}
    monkeypatch.setattr(scoring, "capability", capability(), raising=False)
    # A build that takes the problem type and drops its blocks on the way to the model.
    monkeypatch.setattr(scoring, "capability", capability(blocks=(0, 0)), raising=False)
    ok, evidence = mx.represented("gfx950", scaled)
    assert not ok and "carry MX blocks" in evidence["reason"]
    monkeypatch.setattr(scoring, "capability", capability("unscoreable"), raising=False)
    ok, evidence = mx.represented("gfx950", scaled)
    assert not ok and "no Origami type for it" in evidence["reason"]


def test_the_scorer_must_carry_each_block_times_the_free_extent_of_its_scale_tile(monkeypatch):
    def carries(blocks, problem_type):
        monkeypatch.setattr(scoring, "capability", capability(blocks=blocks), raising=False)
        return mx.represented("gfx950", problem_type)

    # One scale of A covers 32 elements along k and 4 along the free dimension of its tile,
    # so the runtime gives the ranking 128 for A. B has a free extent of 1 and keeps 32.
    tiled = {"MXBlockA": 32, "MXBlockB": 32, "MXBlockFreeA": 4, "MXBlockFreeB": 1}
    ok, evidence = carries((128, 32), tiled)
    assert ok
    assert evidence["mx"]["ranking_inputs"] == {"a_mx_block_size": 128, "b_mx_block_size": 32}
    # The blocks alone are not what the runtime gives.
    ok, evidence = carries((32, 32), tiled)
    assert not ok and evidence["reason"] == (
        "the scorer's inputs carry MX blocks {'MXBlockA': 32, 'MXBlockB': 32}, "
        "not {'MXBlockA': 128, 'MXBlockB': 32}"
    )
    # Each operand has its own extent.
    other = dict(tiled, MXBlockFreeA=1, MXBlockFreeB=8)
    assert carries((32, 256), other)[0] is True
    assert carries((256, 32), other)[0] is False
    assert carries((128, 32), other)[0] is False
    # An operand without a block has none to carry, whatever its extent.
    one = {"MXBlockA": 32, "MXBlockB": 0, "MXBlockFreeA": 4, "MXBlockFreeB": 4}
    assert carries((128, 0), one)[0] is True
    assert carries((128, 128), one)[0] is False
    unscaled = {"MXBlockA": 0, "MXBlockB": 0, "MXBlockFreeA": 4, "MXBlockFreeB": 4}
    assert carries((0, 0), unscaled)[0] is True


# --- staged verdicts on gfx950 and gfx1250 ----------------------------------------------------


def stages(arch, wanted):
    found = mx.verdict(arch, wanted)
    assert list(found["stages"]) == list(mx.STAGES)
    return found, found["stages"]


def searched(attempts):
    """The attempts of the kernel search among those of a generation stage. Each records its
    scale format, its pinned parameters and the repairs that led to it. Any other attempt is
    an instruction probe made before the search, either the assembler asked for a scaled
    instruction or the instruction tables refusing a shape."""
    from kintsugi.advisor.zeroshot import synth

    fields = {"format", "pins", "rules"}
    probes = next((at for at, a in enumerate(attempts) if fields & set(a)), len(attempts))
    for attempt in attempts[:probes]:
        scaled = attempt["kernel"].startswith("the scaled instruction of an MX block of")
        listed = (
            attempt["at"] == "generator"
            and attempt["kernel"] == mx._describe(synth.mi_probe_genome(attempt["instruction"]))
            and len(attempt["refusals"]) == 1
            and coverage._TABLE_REFUSAL.search(attempt["refusals"][0])
        )
        assert scaled or listed, attempt
    # From the first attempt of the search on, every attempt is one of the search.
    assert all(fields <= set(a) for a in attempts[probes:]), attempts[probes:]
    return attempts[probes:]


@needs_generator
@needs_scorer
def test_gfx950_preswizzled_e8_32_fp8_is_served_only_with_scoring_evidence(
    ready, unprobed, monkeypatch
):
    ready("gfx950")
    wanted = case(F8, "TN", PRE, PRE)
    monkeypatch.delattr(scoring, "capability", raising=False)
    found, stage = stages("gfx950", wanted)
    # The binding ranks the kernel, and nothing shows that the rank read the blocks.
    assert found["status"] == "gap" and found["stage"] == "scoring", found["reason"]
    assert stage["scoring"]["probe"]["status"] == "ok"
    assert stage["scoring"]["probe_without_blocks"]["status"] == "ok"
    kernel = stage["generation"]["kernel"]
    assert kernel["scale_format"] == "HostPreSwizzle" and kernel["instruction"][2] == 128
    assert [r["rule"] for r in kernel["rules"]] == ["subtile", "no-split"]
    assert kernel["pins"] == {
        "MXScaleFormat": "HostPreSwizzle",
        "UseSubtileImpl": True,
        "GlobalSplitU": 1,
    }
    assert kernel["lattice"]["k"] == 32
    for name in ("generation", "assembly", "loader", "publication"):
        assert stage[name]["status"] == "pass", (name, stage[name])
    assert mx.plan("gfx950", wanted) is None
    assert mx.plan("gfx950", wanted, scored=False)["pins"] == kernel["pins"]
    # A scorer build that reports the blocks among its inputs serves the same case.
    monkeypatch.setattr(mx, "_LIBRARY", {})
    monkeypatch.setattr(scoring, "capability", capability(), raising=False)
    found, stage = stages("gfx950", wanted)
    assert found["status"] == "served" and found["stage"] is None, found["reason"]
    assert all(stage[name]["status"] == "pass" for name in mx.STAGES[:-1])
    assert stage["generation"]["kernel"] == kernel  # probed anew, the same kernel
    assert stage["scoring"]["capability"]["mx"]["ranking_inputs"]["b_mx_block_size"] == 32
    assert mx.plan("gfx950", wanted)["case"] == mx.case_id(wanted)
    # The served verdict itself holds the launch stage of its case, not run on the CPU.
    assert stage["launch"]["status"] == "not_run"
    assert "--scaleA 1001 --scaleB 1001" in stage["launch"]["command"]
    assert "--a_type f8_r" in stage["launch"]["command"]


@needs_generator
@needs_scorer  # a served case passed the scoring stage
def test_gfx950_preswizzled_e8_32_fp6_is_served(ready):
    ready("gfx950")
    found, _ = stages("gfx950", case("fp6->f32/f32", "TN", PRE, PRE))
    assert found["status"] == "served", found["reason"]


@needs_generator
def test_gfx950_generation_refusals_name_the_generators_limit(ready):
    ready("gfx950")
    # The subtile writer takes a pair of 6-bit operands, so its search ends at the assembler.
    found, stage = stages("gfx950", case("fp6->f32/f32", "TN", PRE, PRE))
    assert stage["generation"]["status"] == "pass"
    kernel = searched(stage["generation"]["attempts"])[-1]
    assert kernel["at"] == "assembler" and kernel["rules"] == ["subtile", "no-split"]
    assert not kernel["refusals"]
    # It takes no pair with only one 6-bit operand, and its rule is the reason.
    found, stage = stages("gfx950", case("f8xfp6->f32/f32", "TN", PRE, PRE))
    generation = stage["generation"]
    assert found["status"] == "excluded" and found["stage"] == "generation"
    assert generation["kind"] == "rule"
    assert "UseSubtileImpl=1 fp6 requires both operands 6-bit" in generation["reason"]
    assert generation["source"].startswith("SolutionStructs/Solution.py:")
    tried = [a for a in searched(generation["attempts"]) if a["instruction"][2] == 128]
    assert all(a["format"] == "HostPreSwizzle" for a in tried)
    assert "gfx950 MX requires UseSubtileImpl" in tried[0]["refusals"][0]
    assert ["subtile"] in [a["rules"] for a in tried]  # each repair is an attempt
    # A probe kernel starts from its writer's parameters with no repair, the main writer's
    # from none. Every attempt of its line of repairs is kept, and the last one, repaired,
    # states the real limit.
    starts = [at for at, a in enumerate(tried) if not a["rules"]]
    lines = [tried[at:end] for at, end in zip(starts, starts[1:] + [len(tried)])]
    main = [line for line in lines if line[0]["pins"] == {"MXScaleFormat": "HostPreSwizzle"}]
    assert main and main[0][0] is tried[0], [(a["pins"], a["rules"]) for a in tried]
    for line in main:
        assert line[-1]["rules"] == ["subtile"], [a["rules"] for a in line]
        assert any("fp6 requires both operands 6-bit" in r for r in line[-1]["refusals"]), line
    # 'requires UseSubtileImpl' and 'Invalid MFMA configuration' are first fallback refusals.
    # The reason leads with the limit that remains once the subtile rule is met.
    assert "MX requires UseSubtileImpl" not in generation["reason"]
    assert "Invalid MFMA" not in generation["reason"]
    # For fp8 outside TN the subtile path has no geometry for a free-dimension-contiguous operand.
    found, stage = stages("gfx950", case(F8, "NN", PRE, PRE))
    assert found["status"] == "excluded" and stage["generation"]["kind"] == "rule"
    assert "No TLU=1 subtile geometry for dtype F8" in found["reason"]
    # The tables list no instruction for the pair. The probes that showed it are kept.
    found, stage = stages("gfx950", case("b8xbf6->f32/f32", "TN", PRE, PRE))
    assert stage["generation"]["kind"] == "table" and stage["generation"]["attempts"]
    assert "Invalid MFMA configuration" in found["reason"]


@needs_generator
def test_gfx950_packed_scales_and_handwritten_formats_are_excluded_with_evidence(ready):
    ready("gfx950")
    found, stage = stages("gfx950", case(F8, "TN", PACKED, PACKED))
    reason = stage["generation"]["reason"]
    # Packed scales need a NoSwizzle or InMemorySwizzle kernel, and both were tried.
    assert found["status"] == "excluded" and found["stage"] == "generation"
    assert "NoSwizzle is not implemented for UseSubtileImpl=1" in reason
    assert "InMemorySwizzle: This arch does not support TDM" in reason
    # Every attempt of the search names its format; the instruction probes before it have none.
    attempts = stage["generation"]["attempts"]
    tried = searched(attempts)
    assert {a["format"] for a in tried} == {"NoSwizzle", "InMemorySwizzle"}
    assert all(a["kernel"] and a["instruction"] for a in attempts if a not in tried)
    found, stage = stages("gfx950", case("fp6->f32/f32", "TN", TILE, TILE, "tiled"))
    assert found["status"] == "excluded" and stage["generation"]["kind"] == "custom"
    assert "only implemented by handwritten" in found["reason"]
    assert re.fullmatch(
        r"SolutionStructs/Validators/MXScaleFormat\.py:\d+", stage["generation"]["source"]
    )
    found, _ = stages("gfx950", case(F8, "TN", "VEC128_UE8M0_EXT", "VEC128_UE8M0_EXT"))
    assert found["status"] == "excluded"
    # One scale alone reaches the generator, which has its rule for it.
    found, _ = stages("gfx950", case(F8, "TN", PRE, None))
    assert found["status"] == "excluded" and "MX scales on one tensor only" in found["reason"]


@needs_scorer  # its gap is the scorer's own answer; without the scorer the reason differs
@needs_generator
def test_gfx950_plain_narrow_inputs_have_verdicts_not_guesses(ready):
    """A plain f8xfp4 kernel assembles; a plain fp4 one needs the subtile path's scaled
    instruction; a plain 6-bit one has no local read in the kernel writer."""
    ready("gfx950")
    found, stage = stages("gfx950", case("f8xfp4->f32/f32", "TN"))
    assert "no rule ties a 4- or 6-bit input" in stage["api"]["reason"]
    assert stage["generation"]["status"] == stage["assembly"]["status"] == "pass"
    assert found["status"] in ("gap", "served")
    if found["status"] == "gap":  # the scorer build cannot rank 4-bit operands
        assert found["stage"] == "scoring" and "rank_latency returned" in found["reason"]
        assert stage["loader"]["status"] == stage["publication"]["status"] == "pass"
    found, stage = stages("gfx950", case(FP4, "NN"))
    assert stage["assembly"]["status"] == "pass"
    assert "subtile-instruction" in [r["rule"] for r in stage["generation"]["kernel"]["rules"]]
    found, stage = stages("gfx950", case("fp6->f32/f32", "NN"))
    assert found["status"] == "excluded" and stage["generation"]["kind"] == "writer"
    base = mx.base_probe("gfx950", "fp6->f32/f32", "NN")
    assert base["status"] == "excluded" and not base["served"] and base["stage"] == "generation"


@needs_generator
@pytest.mark.parametrize(
    "arch, pins",
    [("gfx950", {"UseSubtileImpl": True, "GlobalSplitU": 1}), ("gfx1250", {"TDMInst": 3})],
)
def test_swizzled_unscaled_fp4_is_generated_by_the_writer_that_reads_it(arch, pins, ready):
    ready(arch)
    found, stage = stages(arch, case(FP4, "TN", None, None, "swizzled", "swizzled"))
    assert stage["generation"]["kernel"]["pins"] == pins, found["reason"]
    for name in ("generation", "assembly", "loader", "publication"):
        assert stage[name]["status"] == "pass", (name, stage[name])
    assert found["status"] in ("gap", "served")
    assert found["status"] == "served" or found["stage"] == "scoring"


@needs_generator
def test_gfx1250_generates_packed_forms_and_refuses_preswizzled(ready):
    ready("gfx1250")
    found, stage = stages("gfx1250", case(F8, "TN", PACKED, PACKED))
    kernel = stage["generation"]["kernel"]
    assert stage["api"]["status"] == "pass" and stage["api"]["backend"] == "tensilelite"
    assert kernel["scale_format"] == "InMemorySwizzle" and kernel["pins"]["TDMInst"] == 3
    assert stage["assembly"]["status"] == stage["loader"]["status"] == "pass"
    assert stage["publication"]["status"] == "pass"
    assert found["status"] in ("gap", "served")
    if found["status"] == "gap":  # the scorer build has no profile of the architecture
        assert found["stage"] == "scoring"
    found, stage = stages("gfx1250", case(F8, "TN", PRE, PRE))
    assert found["status"] == "excluded" and "HostPreSwizzle" in found["reason"]
    found, stage = stages("gfx1250", case(F8, "TN", "VEC16_UE5M3_EXT", "VEC16_UE5M3_EXT"))
    assert found["status"] == "excluded"
    assert "matrix A class FP8 does not accept scale format E5M3" in found["reason"]
    # One scale alone is a TDM kernel there.
    found, stage = stages("gfx1250", case(F8, "TN", PACKED, None))
    assert stage["generation"]["kernel"]["pins"]["TDMInst"] == 3
    assert stage["loader"]["status"] == stage["publication"]["status"] == "pass"
    # For a tile-major operand with scales the generator clamps the width its own rule asks for.
    found, stage = stages("gfx1250", case(F8, "NN", PACKED, PACKED))
    assert found["status"] == "excluded" and found["stage"] == "generation", found
    assert "still refused with" in found["reason"], found["reason"]


FORMS = [
    ("gfx950", case(F8, "TN", PRE, PRE)),
    ("gfx950", case("b8->f32/f32", "TN", PRE, PRE)),
    ("gfx950", case("f8xb8->f32/f32", "TN", PRE, PRE)),
    ("gfx950", case(F8, "TN", PRE, PRE, "swizzled", "swizzled")),
    ("gfx950", case(FP4, "TN", PRE, PRE)),
    ("gfx950", case(FP4, "NT", PRE, PRE)),
    ("gfx950", case("f8xfp4->f32/f32", "TN", PRE, PRE)),
    ("gfx1250", case(F8, "TN", PACKED, PACKED)),
    ("gfx1250", case(F8, "TN", "VEC16_UE8M0_EXT", "VEC16_UE8M0_EXT")),
    ("gfx1250", case(F8, "TN", "VEC128_UE8M0_EXT", "VEC128_UE8M0_EXT")),
    ("gfx1250", case("fp6->f32/f32", "TN", PACKED, PACKED)),
    ("gfx1250", case(FP4, "TN", "VEC16_UE5M3_EXT", "VEC16_UE5M3_EXT")),
    ("gfx1250", case(FP4, "TN", "VEC32_UE5M3_EXT", "VEC32_UE5M3_EXT")),
    ("gfx1250", case(FP4, "TN", "VEC16_UE4M3", "VEC16_UE4M3")),
    ("gfx1250", case(FP4, "TN", "VEC32_UE4M3_EXT", "VEC32_UE4M3_EXT")),
    ("gfx1250", case(F8, "TN", PACKED, None)),
]


@pytest.fixture(scope="session")
def form_libraries(request, tmp_path_factory):
    """``build(arch, wanted, ready)`` returns the verdict of a form, its plan, and the
    directory and pending synthesis of its library (None without a plan).

    One reduced synthesis takes minutes, so the forms of an architecture that this run
    selected are probed and their libraries built side by side on first use, each library
    in a process of its own. The verdict is the form's first one of the session. A probe
    that failed is not probed again behind the test's back, and what was built for a test
    that never asked for it is judged when the session ends.
    """
    from kintsugi.advisor.zeroshot import synth

    selected = dict.fromkeys(
        (item.callspec.params["arch"], item.callspec.params["wanted"])
        for item in request.session.items
        if getattr(item, "function", None)
        is test_every_form_the_generator_supports_loads_and_passes_the_gate
    )
    if hasattr(request.config, "workerinput"):
        selected = {}  # a pytest-xdist worker runs some of the items it collected, so no prefetch
    pools, built, asked = [], {}, set()

    def build(arch, wanted, ready):
        if (arch, wanted) in built:
            asked.add((arch, wanted))
            return built[arch, wanted]
        ready(arch)
        cases = [c for a, c in selected if a == arch and (a, c) not in built]
        cases += [] if wanted in cases else [wanted]
        verdicts = {c: mx.verdict(arch, c) for c in cases}
        # A served verdict is kept by ``mx``, so the plan is the one of that verdict.
        plans = {
            c: mx.plan(arch, c) for c, found in verdicts.items() if found["status"] == "served"
        }
        workers = int(os.environ.get(mx.WORKERS_ENV) or (os.cpu_count() or 2) // 3) or 1
        pools.append(
            ProcessPoolExecutor(
                max_workers=min(workers, max(1, len(plans))),
                mp_context=multiprocessing.get_context("spawn"),
            )
        )
        for c, found in verdicts.items():
            built[arch, c] = (found, None, None, None)
            if c not in plans:
                continue
            directory = tmp_path_factory.mktemp(mx.tag(c.layout, mx.case_id(c))).resolve()
            job = pools[-1].submit(
                synth.synthesize,
                arch,
                c.label,
                c.layout,
                directory,
                limits={"extra_rounds": 0},
                generations=1,
                offspring=8,
                mx=plans[c],
            )
            built[arch, c] = (found, plans[c], directory, job)
        asked.add((arch, wanted))
        return built[arch, wanted]

    yield build
    unseen = {}
    for (arch, c), (found, plan, directory, job) in built.items():
        if (arch, c) in asked or (job and job.cancel()):
            continue
        try:
            judge_form(arch, c, found, plan, directory, job)
        except Exception as error:  # noqa: BLE001 - whatever the form's own test would show
            unseen[f"{arch} {mx.case_id(c)}"] = error
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)
    assert not unseen, unseen


@pytest.mark.slow
@needs_generator
@needs_scorer
@pytest.mark.parametrize("arch, wanted", FORMS, ids=[f"{a} {mx.case_id(c)}" for a, c in FORMS])
def test_every_form_the_generator_supports_loads_and_passes_the_gate(
    arch, wanted, ready, form_libraries
):
    """Each form's kernel loads through TensileLite's loader and passes the artifact gate. Where
    the scorer can rank it, the synthesis path builds its library (a small search); where it
    cannot, the case is a gap at the scoring stage and nothing else."""
    judge_form(arch, wanted, *form_libraries(arch, wanted, ready))


def no_size_without_a_kernel(record, name):
    """What a library holds beside the coverage of its unseen sizes. No training, worst-case
    or final test size is left without a kernel or to one the model cannot rank (the final
    test sample is judged after the selected kernels are settled). Its own kernels serve
    what its shortlist serves and the loader took each of them. The search derived no kernel
    below the floor its size domain rests on, which would mean the domain leaves out a size
    a kernel serves."""
    certificate, last, sizes = record["selection_check"], record["rounds"][-1], record["sizes"]
    # Every sample was drawn and judged, so none of the counts below is of an empty sample.
    for split in ("train", "unseen", "routing", "final_test"):
        assert len(sizes["splits"][split]) == sizes[split] > 0, (name, split)
    assert len(last["worst_case_sizes"]) == last["worst_case_searched"] > 0, name
    assert certificate["final_test"]["sizes"] == sizes["final_test"], name
    assert last["unseen_unserved_by_set"] == 0, name
    assert last["worst_case_unserved_by_set"] == 0, name
    assert "withdrawn_by_loader" not in record, name
    # A training size the shortlist serves and the library's own kernels do not has loss 1.
    assert certificate["train_worst_loss"] < 1, (name, certificate["train_worst_loss"])
    uncovered = certificate["uncovered"]
    assert (uncovered["train"], uncovered["worst_case"]) == (0, 0), (name, uncovered)
    final = certificate["final_test"]
    assert (final["uncovered"], final["unserved"], final["missing_scores"]) == (0, 0, 0), (
        name,
        final,
    )
    assert certificate["missing_scores"] == 0, (name, certificate["missing_scores_by_split"])
    assert certificate["floor_breaches"] == [], (name, certificate["floor_breaches"])


def judge_form(arch, wanted, found, plan, directory, job):
    """What a form's verdict, plan and library must hold (``form_libraries``)."""
    stage = found["stages"]
    assert found["case"] == mx.case_id(wanted) and list(stage) == list(mx.STAGES)
    for name in ("generation", "assembly", "loader", "publication"):
        assert stage[name]["status"] == "pass", (name, stage[name])
    if plan is None:
        assert found["status"] == "gap" and found["stage"] == "scoring", found["reason"]
        # The scorer build's limit, not the synthesis path's. That one starts from every form.
        assert "synthesis" not in stage["scoring"]["reason"], found["reason"]
        assert mx.plan(arch, wanted) is None
        return
    assert found["status"] == "served" and plan["case"] == mx.case_id(wanted)
    assert plan == mx.plan(arch, wanted)
    record = job.result()
    assert record["outcome"] == "built", record.get("reason") or record["loader_check"]
    assert record["build_check"]["status"] == "accepted" and record["mx"]["case"] == plan["case"]
    # Every size the library is trained and judged on is on the case's lattice.
    steps = [plan["lattice"][axis] for axis in "mnk"]
    for split, sizes in record["sizes"]["splits"].items():
        on_lattice = all(size[i] % step == 0 for size in sizes for i, step in enumerate(steps))
        assert on_lattice, split
    # No unseen size is left without a kernel, nor a size of any other sample.
    assert record["selection_check"]["uncovered"]["unseen"] == 0, (
        plan["case"],
        record["rounds"][-1]["unseen_uncovered_examples"],
    )
    no_size_without_a_kernel(record, plan["case"])
    assert mx.artifact_problem(arch, wanted, record["logic_file"], directory) is None
    # The same file is no base library, and no library of another scale mode.
    base = coverage.artifact_problem(
        arch, wanted.label, wanted.layout, record["logic_file"], directory
    )
    assert "MXBlock" in base or "Swizzle" in base
    other = wanted._replace(scale_a=PACKED, scale_b=PACKED)
    if other != wanted and wanted.scale_b:
        assert mx.artifact_problem(arch, other, record["logic_file"], directory)


@needs_generator
def test_a_failed_stage_probe_is_an_error_and_is_probed_again(ready, unprobed, monkeypatch):
    ready("gfx950")
    wanted = case(FP4, "TN", None, None, "swizzled", "swizzled")

    def full_disk(*_):
        raise OSError("No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(mx, "_written", full_disk)
        found, stage = stages("gfx950", wanted)
    assert found["status"] == "error" and found["stage"] == "loader"
    assert stage["loader"]["status"] == stage["publication"]["status"] == "error"
    assert mx.plan("gfx950", wanted, scored=False) is not None  # probed again, not remembered
    found, stage = stages("gfx950", wanted)
    assert found["status"] != "error" and stage["loader"]["status"] == "pass"


@needs_generator
def test_a_stage_that_was_skipped_is_never_a_pass(monkeypatch):
    passed = {"status": "pass", "reason": ""}
    half = dict(dict.fromkeys(mx.CPU_STAGES, passed), loader=mx._SKIPPED, launch=mx._SKIPPED)
    monkeypatch.setattr(mx, "_stages", lambda *_: half)
    found = mx.verdict("gfx950", case(F8, "TN", PRE, PRE))
    assert found["status"] == "error" and "skipped" in found["reason"]


@pytest.mark.slow
@needs_generator
@needs_scorer
@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_every_case_of_the_catalog_has_a_verdict_with_its_evidence(arch, ready, tmp_path):
    """The whole catalog, not a sample. Every label is in table order, every case the API
    accepts ends in a verdict that names its stage and evidence, and every kernel that
    assembled went through TensileLite's loader and the artifact gate. The synthesis path is
    then asked for a library of every kernel form (pinned parameters and scale layout) of
    the served cases, and, from an unscored plan, of the gap cases whose kernel the scorer
    answers for and the loader takes, each in a process of its own.
    """
    from kintsugi.advisor.zeroshot import synth

    ready(arch)
    found = mx.matrix(arch)
    assert tuple(found) == mx.labels()
    served, unscored = {}, {}
    for label, (rows, refused) in found.items():
        accepted = [c for c in mx.cases(only=(label,)) if mx.api(arch, c)["status"] != "excluded"]
        assert [row["case"] for row in rows] == [mx.case_id(c) for c in accepted], label
        assert sum(refused.values()) == len(list(mx.cases(only=(label,)))) - len(accepted)
        for row in rows:
            stage = row["stages"]
            assert row["status"] in ("served", "gap", "inconclusive", "excluded"), row["case"]
            kernel = stage["generation"].get("kernel")
            form = kernel and json.dumps([kernel["pins"], kernel["scale_format"]], sort_keys=True)
            if row["status"] == "served":
                assert all(stage[name]["status"] == "pass" for name in mx.CPU_STAGES)
                assert kernel, row["case"]
                served.setdefault(form, mx.parse_id(row["case"]))
                continue
            failed = stage[row["stage"]]
            assert row["stage"] in mx.CPU_STAGES and failed["reason"], row["case"]
            if row["status"] == "excluded":
                assert failed["kind"] in mx.KINDS, row["case"]
            if row["status"] != "gap":
                assert row["stage"] in ("generation", "assembly"), row["case"]
                continue
            # A kernel assembled, so each later stage has its own verdict, and the gate takes
            # the file as this case.
            assert kernel, row["case"]
            assert stage["scoring"]["status"] in ("pass", "blocked"), row["case"]
            assert stage["loader"]["status"] in ("pass", "fail"), row["case"]
            assert stage["publication"]["status"] == "pass", (row["case"], stage["publication"])
            assert stage["launch"]["status"] == "not_run" and stage["launch"]["request"]
            # The scorer answered and the loader took the kernel, so synthesis is asked for it.
            # A latency of an instruction Origami does not know is no rank (the scoring stage
            # says so itself); such a form is kept apart from the ranked one.
            probe = stage["scoring"].get("probe") or {}
            ranked = bool(probe.get("mi_known"))
            if probe.get("status") == "ok" and not ranked:
                assert stage["scoring"]["status"] == "blocked", row["case"]
                assert "cannot score the kernel" in stage["scoring"]["reason"], row["case"]
            if probe.get("status") == "ok" and stage["loader"]["status"] == "pass":
                unscored.setdefault((form, ranked), mx.parse_id(row["case"]))
    jobs = [(wanted, mx.plan(arch, wanted), True) for wanted in served.values()]
    jobs += [
        (wanted, mx.plan(arch, wanted, scored=False), ranked)
        for (_, ranked), wanted in unscored.items()
    ]
    assert all(plan for _, plan, _ in jobs)
    # One reduced synthesis takes minutes, so they run side by side, as the matrix probes do.
    workers = int(os.environ.get(mx.WORKERS_ENV) or (os.cpu_count() or 2) // 3) or 1
    directories = []
    with ProcessPoolExecutor(
        max_workers=min(workers, max(1, len(jobs))),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        pending = []
        for index, (wanted, plan, _) in enumerate(jobs):
            directories.append(tmp_path / f"{index}-{mx.tag(wanted.layout, mx.case_id(wanted))}")
            directories[-1].mkdir()
            pending.append(
                pool.submit(
                    synth.synthesize,
                    arch,
                    wanted.label,
                    wanted.layout,
                    directories[-1],
                    limits={"extra_rounds": 0},
                    generations=1,
                    offspring=8,
                    mx=plan,
                )
            )
        records = [job.result() for job in pending]
    for (wanted, plan, ranked), directory, record in zip(jobs, directories, records):
        name = plan["case"]
        assert record["mx"]["case"] == name
        if not ranked:
            # Origami knows no such instruction. Synthesis says so of the plan's own, and
            # builds no library on a placeholder latency.
            seeding = record["kernel_family"]
            assert seeding["family"] == "mac", (name, seeding)
            unranked = [why for why in seeding["refused"] if "has no such instruction" in why]
            assert unranked and unranked[0].startswith(f"{plan['instruction']}:"), seeding
            assert record["outcome"] == "failed" and not record.get("logic_file"), name
            continue
        assert record["outcome"] == "built", (name, record.get("reason") or record["loader_check"])
        assert record["build_check"]["status"] == "accepted", name
        # Every size the library is trained and judged on is on the case's lattice.
        steps = [plan["lattice"][axis] for axis in "mnk"]
        for split, sizes in record["sizes"]["splits"].items():
            assert all(size[i] % step == 0 for size in sizes for i, step in enumerate(steps)), split
        # No unseen size is left without a kernel, nor a size of any other sample.
        assert record["selection_check"]["uncovered"]["unseen"] == 0, (
            name,
            record["rounds"][-1]["unseen_uncovered_examples"],
        )
        no_size_without_a_kernel(record, name)
        logic = record["logic_file"]
        assert mx.artifact_problem(arch, wanted, logic, directory.resolve()) is None
        if mx.plain(wanted):
            continue
        # The same file is no base library, and no library of another scale mode.
        base = coverage.artifact_problem(
            arch, wanted.label, wanted.layout, logic, directory.resolve()
        )
        assert "MXBlock" in base or "Swizzle" in base
        other = wanted._replace(scale_a=PACKED, scale_b=PACKED)
        if other != wanted and wanted.scale_b:
            assert mx.artifact_problem(arch, other, logic, directory.resolve())


# --- narrow reads -----------------------------------------------------------------------------


def bare(types, layout="NN", pins=None, instruction=(16, 16, 128, 1)):
    """A synthesis holding only what its narrow-read methods read."""
    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import synth

    search = object.__new__(synth.Synthesis)
    search.types = models.Types(*types, "S", "S")
    search.logic_type = {"TransposeA": layout[0] == "T", "TransposeB": layout[1] == "T"}
    search.mode, search.instruction, search.pins = "mi", list(instruction), dict(pins or {})
    return search


def test_a_narrow_read_is_whole_bytes_of_each_operand():
    """One 4-bit element is half a byte and one 6-bit element three quarters. TensileLite
    refuses such a read, so the narrow read of an operand is the fewest elements that fill
    whole bytes."""
    a, b = "GlobalReadVectorWidthA", "GlobalReadVectorWidthB"
    for types, one, two in (
        (("F8", "F8"), (1, 1), (2, 2)),
        (("H", "H"), (1, 1), (2, 2)),
        (("F8", "F4"), (1, 2), (2, 2)),
        (("F4", "F8"), (2, 1), (2, 2)),
        (("F6", "F4"), (4, 2), (4, 2)),
    ):
        search = bare(types)
        assert search.narrow_reads(1) == dict(zip((a, b), one)), types
        assert search.narrow_reads(2) == dict(zip((a, b), two)), types
        assert all(type(width) is int for width in search.narrow_reads(1).values())


def test_narrow_read_seeds_sit_at_depths_the_instruction_takes():
    """The seed grid holds its narrow reads at depths 16, 32 and 64. An instruction that sums
    128 of K per call derives nothing there, so its narrow-read seeds move to the smallest
    depths that hold a call."""
    wide = [dict(wt0=1, du=du, grvw=0) for du in (16, 32, 64, 128, 256)]
    narrow = [dict(wt0=1, du=du, grvw=grvw) for du in (16, 32, 64) for grvw in (1, 2)]
    seeds = wide + narrow

    def depths(instruction):
        placed = bare(("F8", "F4"), instruction=instruction).placed(seeds)
        assert [genome for genome in placed if not genome["grvw"]] == wide
        return [(genome["du"], genome["grvw"]) for genome in placed if genome["grvw"]]

    assert depths((16, 16, 16, 1)) == [(g["du"], g["grvw"]) for g in narrow]
    assert bare(("H", "H"), instruction=(16, 16, 16, 1)).placed(seeds) == seeds
    assert depths((16, 16, 32, 1)) == [(du, w) for du in (32, 64, 128) for w in (1, 2)]
    # Two depths of the grid hold a call of 128, so the third narrow depth has no place.
    assert depths((16, 16, 128, 1)) == [(du, w) for du in (128, 256) for w in (1, 2)]
    search = bare(("S", "S"))
    search.mode = "mac"
    assert search.placed(seeds) is seeds


@needs_generator
def test_a_narrow_read_narrows_a_pinned_read_width():
    """A rule of an MX kernel can pin a read width (the wide read). A narrow-read genome asks
    for a narrower one on that operand too, and is not refused for the pin it narrows."""
    from kintsugi.advisor.zeroshot import synth

    a, b = "GlobalReadVectorWidthA", "GlobalReadVectorWidthB"
    search = bare(("F8", "F4"), "NT", pins={b: 16, "LDSTrInst": True})
    seed = synth.mi_probe_genome(search.instruction)
    wide, narrow = search.params([seed, dict(seed, grvw=1)], search.instruction)
    assert a not in wide and wide[b] == 16 and wide["LDSTrInst"] is True
    assert (narrow[a], narrow[b]) == (1, 2) and narrow["LDSTrInst"] is True
    state = {a: 1, b: 2, "LDSTrInst": True}
    assert search.dropped_pins(dict(seed, grvw=1), state) == []
    assert search.dropped_pins(seed, state) == [b]
    assert search.dropped_pins(dict(seed, grvw=1), dict(state, LDSTrInst=False)) == ["LDSTrInst"]
    # Before the problem type is resolved a probe has no narrow read to place.
    search.types = None
    assert search.params([dict(seed, grvw=1)], search.instruction)[0][b] == 16


@needs_generator
def test_a_persistent_kernel_is_not_held_to_a_pinned_split():
    """An MX rule pins GlobalSplitU to 1 for a subtile kernel "without persistence". A
    persistent kernel has no split, and the generator derives 0 for it, so the pin does not
    refuse it. Without its persistent kernels a library serves no size above the work-item
    limit of a launch grid."""
    from kintsugi.advisor.zeroshot import synth

    search = bare(("F8", "F4"), "TN", pins={"UseSubtileImpl": True, "GlobalSplitU": 1})
    seed = synth.mi_probe_genome(search.instruction)
    stream = {"UseSubtileImpl": True, "GlobalSplitU": 0, "TileProcessingStrategy": "StreamK"}
    assert search.dropped_pins(dict(seed, sk=3), stream) == []
    assert search.dropped_pins(dict(seed, sk=3), dict(stream, UseSubtileImpl=False)) == [
        "UseSubtileImpl"
    ]
    # A kernel that does split keeps the pin.
    split = {"UseSubtileImpl": True, "GlobalSplitU": 0, "TileProcessingStrategy": "None"}
    assert search.dropped_pins(seed, split) == ["GlobalSplitU"]
    assert search.dropped_pins(seed, dict(split, GlobalSplitU=1)) == []


def test_a_narrow_read_limit_is_a_whole_number_of_elements():
    """A 4- or 6-bit element is a fraction of a byte; TensileLite takes a size limit as an
    integer only."""
    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import synth

    search = object.__new__(synth.Synthesis)
    search.logic_type = {"TransposeA": False, "TransposeB": False}
    for types, width in ((("F6", "F6"), 21), (("F4", "F4"), 32), (("F8", "F4"), 16)):
        search.types = models.Types(*types, "S", "S")
        assert search.narrow_limits() == {0: width}
        assert all(type(value) is int for value in search.narrow_limits().values())


# --- sizes --------------------------------------------------------------------------------------


def test_snap_moves_sizes_onto_the_lattice_without_repeating_one():
    shapes = [{"m": m, "n": 7, "k": k, "batch": 1} for m, k in ((5, 1), (5, 40), (5, 33), (64, 96))]
    seen = set()
    out = mx.snap(shapes, {"k": 32, "m": 32}, seen)
    assert [(s["m"], s["k"]) for s in out] == [(32, 32), (64, 96)]
    # A size already on the lattice is kept even when seen (a failing size fed back to training).
    assert mx.snap([{"m": 64, "n": 7, "k": 96, "batch": 1}], {"k": 32, "m": 32}, seen)
    assert mx.snap([{"m": 60, "n": 7, "k": 96, "batch": 1}], {"k": 32, "m": 32}, seen) == []


# --- the launch stage -------------------------------------------------------------------------


@needs_generator
def test_launch_gives_a_bench_command_only_where_the_bench_can_make_the_request():
    wanted = case(F8, "TN", PRE, PRE)
    assert mx.bench_blockers(wanted) == []
    launch = mx._launch(wanted, {"backend": "tensilelite"}, {"k": 32})
    assert launch["status"] == "not_run" and launch["backend"] is None and not launch["blocked"]
    assert "--scaleA 1001 --scaleB 1001" in launch["command"]
    assert "--a_type f8_r" in launch["command"] and "--d_type bf16_r" in launch["command"]
    assert launch["request"]["a_scale_mode"] == mx.ENUM + PRE
    # For a block scale with an 8-bit output the bench's argument check refuses the output type.
    (why,) = mx.bench_blockers(case("f8->f8/f32", "TN", PRE, PRE))
    assert "block scale with a f8_r output" in why
    # A swizzled bf8 operand is refused; a swizzled OCP fp8 one is accepted and then dropped.
    refused = mx.bench_blockers(case("b8->f32/f32", "TN", PRE, PRE, "swizzled"))
    assert refused == ["the bench refuses --swizzleA for this layout and these types"]
    swizzled = case(F8, "TN", PRE, PRE, "swizzled", "swizzled")
    dropped = mx.bench_blockers(swizzled)
    assert len(dropped) == 2 and all("isSwizzleSupported" in why for why in dropped)
    launch = mx._launch(swizzled, {"backend": "rocroller"}, {"k": 32})
    assert launch["command"] is None and launch["blocked"] == dropped
    assert launch["backend"] == "HIPBLASLT_USE_ROCROLLER=0"
    assert launch["request"]["a_order"] == "HIPBLASLT_ORDER_COL16_4R16"
    assert launch["request"]["op_a"] == "HIPBLAS_OP_T"
    assert mx.bench_blockers(case(FP4, "TN", PRE, PRE, "swizzled", "swizzled")) == []


# --- the artifact gate --------------------------------------------------------------------------


def known_header(wanted):
    """The header fields of a case written out from the typed-GEMM table and the scale modes,
    apart from the problem type TensileLite derives for it."""
    from tensilelite.Common.DataType import DataType

    a, b, d, c = coverage.candidates()[wanted.label]["key"][:4]
    fields = dict(
        MacDataTypeA=DataType(a).value,
        MacDataTypeB=DataType(b).value,
        DataTypeA=DataType(a).value,
        DataTypeB=DataType(b).value,
        DestDataType=DataType(d).value,
        ComputeDataType=DataType(c).value,
        F32XdlMathOp=0,
        TransposeA=wanted.layout[0] != "N",
        TransposeB=wanted.layout[1] != "N",
        UseScaleAB="",
        UseScaleCD=False,
    )
    for side, scale, store in zip("AB", wanted[2:4], wanted[4:6]):
        row = mx.modes().get(scale) or {"block": 0}
        fields[f"MXBlock{side}"] = row["block"]
        fields[f"MXBlockFree{side}"] = 1
        if scale:
            fields[f"DataTypeMXS{side}"] = DataType(row["scale"]).value
        fields[f"SwizzleTensor{side}"] = store != "column"
    return fields


def logic_text(
    arch, wanted, uids=("0u0",), solutions=("HostPreSwizzle",), default="Auto", **override
):
    """A logic file as Kintsugi writes it for a case, with the header TensileLite derives for
    the case's problem type and one solution per UID that declares the scale layout of
    ``solutions`` (None for the file's default)."""
    from kintsugi.advisor.zeroshot import axes, oracle

    ptype = axes.state(oracle.problem_type(mx.form_label(wanted), wanted.layout, False))
    # The derived header says what the case's types, layout and scale modes say on their own.
    known = known_header(wanted)
    assert {key: ptype.get(key) for key in known} == known
    ptype.update(override)
    body = "".join(f"  {k}: {json.dumps(v)}\n" for k, v in ptype.items() if v is not None)
    layouts = [solutions[min(i, len(solutions) - 1)] for i in range(len(uids))] if solutions else []
    rows = "".join(
        "- {SolutionUID: %s%s}\n"
        % (json.dumps(uid), f", MXScaleFormat: {layout}" if layout else "")
        for uid, layout in zip(uids, layouts)
    )
    return (
        f"ArchitectureName: {arch}\nProblemType:\n{body}"
        f"DefaultSolution: {{MXScaleFormat: {default}}}\nSolutions:\n{rows}"
    )


def write_mx(directory, arch, wanted, solutions=("HostPreSwizzle",), **fields):
    name = mx.tag(wanted.layout, mx.case_id(wanted))
    path = Path(directory) / driver.slug(wanted.label) / f"{arch}_{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    uids = [f"0u{index}" for index in range(len(solutions))]
    path.write_text(logic_text(arch, wanted, uids, solutions, **fields))
    return str(path)


@needs_generator
def test_gate_checks_mx_header_fields_and_every_solution_layout(tmp_path):
    from tensilelite.Common.DataType import DataType

    wanted = case(F8, "TN", PRE, PRE)
    root = tmp_path.resolve()

    def gate(**fields):
        return mx.artifact_problem(
            "gfx950", wanted, write_mx(root, "gfx950", wanted, **fields), root
        )

    assert gate() is None
    # What the accepted header must hold, spelled out for this case.
    e8, f8 = DataType("E8").value, DataType("F8").value
    assert known_header(wanted) == dict(
        MacDataTypeA=f8,
        MacDataTypeB=f8,
        DataTypeA=f8,
        DataTypeB=f8,
        DestDataType=DataType("B").value,
        ComputeDataType=DataType("S").value,
        F32XdlMathOp=0,
        TransposeA=True,
        TransposeB=False,
        UseScaleAB="",
        UseScaleCD=False,
        MXBlockA=32,
        MXBlockB=32,
        MXBlockFreeA=1,
        MXBlockFreeB=1,
        DataTypeMXSA=e8,
        DataTypeMXSB=e8,
        SwizzleTensorA=False,
        SwizzleTensorB=False,
    )
    # A header whose types or layout are another case's is not this case's library.
    assert gate(TransposeA=False) and gate(TransposeB=True)
    assert gate(DataTypeB=DataType("B8").value, MacDataTypeB=DataType("B8").value)
    assert "MXBlockA" in gate(MXBlockA=16)
    assert "MXBlockB" in gate(MXBlockB=0)
    assert "DataTypeMXSA" in gate(DataTypeMXSA=DataType("E5M3").value)
    assert gate(DataTypeMXSB=None) is None  # omitted, so TensileLite's default scale type, E8
    assert "MXBlockFreeA" in gate(MXBlockFreeA=128)
    assert "SwizzleTensorA" in gate(SwizzleTensorA=True)
    assert gate(MXBlockFreeA=None, SwizzleTensorA=None) is None  # omitted, TensileLite's defaults
    # The solutions are checked too. The header alone cannot tell a packed-scale kernel from a
    # pre-swizzled one.
    assert "MXScaleFormat ['NoSwizzle']" in gate(solutions=("HostPreSwizzle", "NoSwizzle"))
    assert "MXScaleFormat ['Auto']" in gate(solutions=("HostPreSwizzle", None))
    assert gate(solutions=(None, None), default="HostPreSwizzle") is None
    assert "MXScaleFormat nothing" in gate(solutions=())
    packed = case(F8, "TN", PACKED, PACKED)
    assert mx.artifact_problem("gfx1250", packed, write_mx(root, "gfx1250", packed), root)
    logic = write_mx(root, "gfx1250", packed, solutions=("InMemorySwizzle",))
    assert mx.artifact_problem("gfx1250", packed, logic, root) is None
    swizzled = case(F8, "TN", PRE, PRE, "swizzled")
    assert "SwizzleTensorA" in mx.artifact_problem(
        "gfx950", swizzled, write_mx(root, "gfx950", wanted), root
    )
    # A base library carries no MX block and no swizzled operand.
    base = coverage.artifact_problem("gfx950", F8, "TN", write_mx(root, "gfx950", wanted), root)
    assert "MXBlockA" in base and "MXBlockB" in base
    unscaled = case(FP4, "TN", None, None, "swizzled", "swizzled")
    logic = write_mx(root, "gfx950", unscaled, solutions=(None,))
    assert mx.artifact_problem("gfx950", unscaled, logic, root) is None
    base = coverage.artifact_problem("gfx950", FP4, "TN", logic, root)
    assert "SwizzleTensorA" in base and "SwizzleTensorB" in base


def mx_row(wanted, status="served", stage=None, reason=""):
    kernel = {
        "instruction": INSTRUCTION,
        "pins": {"UseSubtileImpl": True},
        "probe": {"wt0": 4},
        "lattice": {"m": 1, "n": 1, "k": 32},
    }
    passed = {"status": "pass", "reason": ""}
    return {
        "case": mx.case_id(wanted),
        "type": wanted.label,
        "layout": wanted.layout,
        "scale": [wanted.scale_a, wanted.scale_b],
        "storage": [wanted.store_a, wanted.store_b],
        "status": status,
        "stage": stage,
        "reason": reason,
        "stages": {
            "api": dict(passed, backend="tensilelite"),
            "generation": dict(passed, kernel=kernel),
            "scoring": {"status": "blocked", "reason": reason},
        },
    }


@needs_generator
def test_gate_accepts_requested_scaling_attached_to_an_mx_library(tmp_path, monkeypatch):
    wanted = case(F8, "TN", PRE, PRE)
    root = tmp_path.resolve()
    logic = write_mx(root, "gfx950", wanted, UseScaleAB="Scalar")
    attached, requested = {"UseScaleAB": "Scalar"}, ("UseScaleAB",)
    shipped = {"fields": {"UseScaleAB": attached}, "refused": {}}
    monkeypatch.setattr(always_on, "plan", lambda arch, key, names: shipped)
    assert "UseScaleAB" in mx.artifact_problem("gfx950", wanted, logic, root)
    assert "not requested" in mx.artifact_problem("gfx950", wanted, logic, root, attached)
    assert mx.artifact_problem("gfx950", wanted, logic, root, attached, requested) is None
    # The job gate hands the library's attached fields and the job's settings to the check.
    found = {F8: ([mx_row(wanted)], {})}
    rows = [dict(fakes.row(F8), key=coverage.candidates()[F8]["key"])]
    built = dict(type=F8, layout="TN", mx=mx.case_id(wanted), outcome="built", logic_file=logic)
    row = dict(built, required_settings={"fields": attached})
    libraries = every(root, "gfx950", [F8]) + [row]
    settings = {"kernel_parameters": {}, "epilogue": list(requested)}
    gate = coverage.report(
        "gfx950", rows, libraries, types=[F8], out_dir=root, always_on=settings, mx_rows=found
    )
    assert gate["passes"] and gate["mx"]["covered"] == [mx.case_id(wanted)], gate["reasons"]
    gate = coverage.report("gfx950", rows, libraries, types=[F8], out_dir=root, mx_rows=found)
    assert not gate["passes"] and "not requested" in gate["mx"]["uncovered"][0]["problem"]


@needs_generator
def test_report_and_gate_include_the_mx_cases(tmp_path, monkeypatch):
    served, blocked = case(F8, "TN", PRE, PRE), case(FP4, "TN", PRE, PRE)
    found = {
        F8: ([mx_row(served)], {"a swizzled A needs op(A) = T": 3}),
        FP4: ([mx_row(blocked, "gap", "scoring", "scoring: no 4-bit type")], {}),
    }
    root = tmp_path.resolve()
    rows = [dict(fakes.row(F8), key=coverage.candidates()[F8]["key"])]
    libraries = every(root, "gfx950", [F8])
    probe = coverage.report("gfx950", rows, mx_rows=found)
    assert probe["mx"]["counts"]["served"] == 1 and probe["mx"]["counts"]["gap"] == 1
    assert probe["mx"]["counts"]["api_refused"] == 3 and probe["mx"]["cases"] == 5
    # An architecture with an MX gap is not complete, whatever the base matrix says.
    assert not probe["architecture_complete"] and not probe["mx"]["complete"]
    assert any("MX fp4->f32/f32 TN" in why and "scoring" in why for why in probe["reasons"])
    # Scoped to fp8, the gap is out of scope, and the served MX case needs its library, whether
    # the caller hands the gate its rows or the gate resolves them.
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx950": rows})
    monkeypatch.setattr(coverage, "_MX", {"gfx950": found})
    scope = dict(types=[F8], out_dir=root)
    for gate in (
        coverage.report("gfx950", rows, libraries, mx_rows=found, **scope),
        coverage.report("gfx950", rows, libraries, **scope),
        coverage.report("gfx950", libraries=libraries, **scope),
    ):
        assert not gate["passes"] and gate["mx"]["required"] == [mx.case_id(served)]
        assert gate["reasons"] == [f"uncovered: MX {mx.case_id(served)}"]
    built = dict(
        type=F8,
        layout="TN",
        mx=mx.case_id(served),
        outcome="built",
        logic_file=write_mx(root, "gfx950", served),
    )
    gate = coverage.report("gfx950", rows, libraries + [built], **scope)
    assert gate["passes"] and gate["mx"]["covered"] == [mx.case_id(served)]
    assert gate["covered"] == [[F8, layout] for layout in coverage.LAYOUTS]  # base pairs only
    wrong = dict(built, logic_file=write_mx(root, "gfx950", served, solutions=("NoSwizzle",)))
    gate = coverage.report("gfx950", rows, libraries + [wrong], **scope)
    assert not gate["passes"] and "MXScaleFormat" in gate["mx"]["uncovered"][0]["problem"]


@needs_generator
def test_a_job_builds_lists_gates_and_freezes_its_mx_libraries(tmp_path, monkeypatch):
    served = case(F8, "TN", PRE, PRE)
    found = {F8: ([mx_row(served)], {})}
    rows = [dict(fakes.row(F8), key=coverage.candidates()[F8]["key"])]
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx950": rows})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfx950": []})
    monkeypatch.setattr(coverage, "_MX", {"gfx950": found})
    monkeypatch.setattr(scoring, "probe_native", fakes.probe(True))
    monkeypatch.setattr(
        provenance,
        "collect",
        lambda arch, search=None, **_: fakes.complete_provenance(arch, search),
    )
    seen = []

    def text(arch, label, layout, plan, uids):
        seen.append((layout, plan))
        wanted = mx.parse_id(plan["case"]) if plan else mx.plain_case(label, layout)
        return logic_text(arch, wanted, uids)

    monkeypatch.setattr(driver, "ProcessPoolExecutor", fakes.Pool)
    monkeypatch.setattr(fakes.Pool, "worker", fakes.worker(text=text))
    with fakes.session(tmp_path) as active:
        result = driver.build_all(
            "gfx950",
            tmp_path / "job",
            types=[F8],
            progress=lambda _m: None,
            attestation=lambda: {"status": "guarded", "violations": len(active.violations)},
        )
    plans = [plan for _, plan in seen if plan]
    assert len(seen) == 5 and len(plans) == 1 and plans[0]["pins"] == {"UseSubtileImpl": True}
    assert [row["mx"] for row in result["mx_libraries"]] == [mx.case_id(served)]
    assert all(row["mx"] is None for row in result["libraries"]) and len(result["libraries"]) == 4
    assert result["coverage"]["mx"]["covered"] == [mx.case_id(served)]
    assert result["verdict"] == {"status": "checks_passed", "reasons": []}, result["verdict"]
    assert result["freeze"]["status"] == "frozen" and result["freeze"]["libraries"] == 5
    out_dir = Path(result["out_dir"])
    listed = (out_dir / freeze.LIST).read_text()
    assert Path(result["mx_libraries"][0]["logic_file"]).name in listed
    sealed = freeze.verify(out_dir)
    assert sealed["status"] == "verified", sealed
    # The record gates again from disk, MX libraries included.
    record = json.loads((out_dir / "zero-shot-job.json").read_text())
    libraries, scope, where, _ = coverage.load_job(record, out_dir)
    assert len(libraries) == 5 and scope == {F8}
    again = coverage.report("gfx950", libraries=libraries, types=scope, out_dir=where)
    assert again["passes"] and again["mx"]["covered"] == [mx.case_id(served)]
    # The same job without its MX library does not pass the gate.
    gate = coverage.report("gfx950", libraries=libraries[:4], types=scope, out_dir=where)
    assert not gate["passes"] and gate["reasons"] == [f"uncovered: MX {mx.case_id(served)}"]
    # A job whose architecture has no MX case to serve builds no MX library and is complete.
    seen.clear()
    monkeypatch.setattr(coverage, "_MX", {"gfx950": {F8: ([], {})}})
    with fakes.session(tmp_path) as active:
        plain = driver.build_all(
            "gfx950",
            tmp_path / "plain",
            types=[F8],
            progress=lambda _m: None,
            attestation=lambda: {"status": "guarded", "violations": len(active.violations)},
        )
    assert len(seen) == 4 and not any(plan for _, plan in seen)
    assert plain["mx_libraries"] == [] and len(plain["libraries"]) == 4
    assert plain["verdict"] == {"status": "checks_passed", "reasons": []}, plain["verdict"]
    assert plain["coverage"]["mx"]["required"] == [] and plain["freeze"]["libraries"] == 4
    # The rows the gate is handed count, not the ones it would resolve. With the served case
    # among them, the job without an MX library is incomplete.
    there = Path(plain["out_dir"]).resolve()
    gate = coverage.report(
        "gfx950", rows, plain["libraries"], types=[F8], out_dir=there, mx_rows=found
    )
    assert not gate["passes"] and gate["reasons"] == [f"uncovered: MX {mx.case_id(served)}"]
    gate = coverage.report("gfx950", rows, plain["libraries"], types=[F8], out_dir=there)
    assert gate["passes"] and gate["mx"]["required"] == [], gate["reasons"]


# --- the library-free guard -------------------------------------------------------------------


@needs_generator
def test_probe_workers_run_under_the_guard_of_the_process_that_asked(tmp_path, monkeypatch):
    """Pooled label probes take the caller's denied and allowed roots, and their accesses and
    violations are added to the caller's guard."""
    denied = tmp_path / "denied"
    denied.mkdir()
    (denied / "library.yaml").write_text("Solutions: []\n")
    labels = mx.labels()[:3]
    monkeypatch.setattr(mx, "_MATRIX", {})
    monkeypatch.setattr(mx, "_load", lambda arch, label: None)
    monkeypatch.setattr(mx, "ProcessPoolExecutor", fakes.Pool)

    def reads(arch, label):
        if label == labels[1]:
            open(denied / "library.yaml").close()
        return [], {}

    monkeypatch.setattr(mx, "_compute", reads)

    def pooled(*args):
        # The pool's process has no guard of its own; here it is this one, set aside.
        active = guard._STATE["guard"]
        guard._STATE["guard"] = None
        try:
            return mx._pooled(*args)
        finally:
            guard._STATE["guard"] = active

    monkeypatch.setattr(fakes.Pool, "worker", pooled)
    with fakes.session(tmp_path) as active:
        with pytest.raises(coverage.CoverageError, match="file-read guard denies"):
            mx.matrix("gfx950", only=labels, workers=2)
    assert [v["path"] for v in active.violations] == [str(denied / "library.yaml")]
    # Unguarded callers probe unguarded; a guarded one's clean probes leave no violation.
    monkeypatch.setattr(mx, "_compute", lambda arch, label: ([], {}))
    monkeypatch.setattr(mx, "_MATRIX", {})
    with fakes.session(tmp_path) as active:
        assert list(mx.matrix("gfx950", only=labels, workers=2)) == list(labels)
    assert active.violations == []
