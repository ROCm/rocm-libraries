#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the SDPA backward bundle generator and its plan module.

They check that the checked-in SdpaBackward sweeps and the generated blocks of
hipkernel_flydsl_sdpa_bwd.toml and hipkernel_AttentionGeneralBwd.toml are what
the generator writes, that ASM_SDPA_ENGINE.toml uses dynamic tolerance tables
instead of generated [[tolerance_overrides]] rows, that the generator is
deterministic, that every written case is legal and traceable to the plan, that
the cases up to nightly cover every required pair of axis values, and that every
generated case id resolves to exactly one tolerance row in the generated TOML
block (and in hipkernel_flydsl_sdpa_bwd.toml). They also check the engine TOML
files of every provider: each entry has only the keys the harness reads, and
each filter that names SdpaFwdPlan matches a checked-in case."""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import generate_sdpa_bwd_bundles as G  # noqa: E402
import sdpa_bwd_plan as P  # noqa: E402

BUNDLES = SCRIPTS.parent / "integration-test-bundles"
ENGINE_TOML = (
    SCRIPTS.parents[1] / "hip-kernel-provider" / "config" / "ASM_SDPA_ENGINE.toml"
)
FLYDSL_TOML = (
    SCRIPTS.parents[1]
    / "hip-kernel-provider"
    / "config"
    / "hipkernel_flydsl_sdpa_bwd.toml"
)
LAYERNORM_FWD_TOML = (
    SCRIPTS.parents[1]
    / "hip-kernel-provider"
    / "config"
    / "hipkernel_LayernormFwd.toml"
)
GENERAL_BWD_TOML = (
    SCRIPTS.parents[1]
    / "hip-kernel-provider"
    / "config"
    / "hipkernel_AttentionGeneralBwd.toml"
)
# Every engine TOML that carries the generated block (ASM_SDPA_ENGINE.toml uses
# dynamic tolerance tables instead).
GENERATED_TOMLS = (FLYDSL_TOML, GENERAL_BWD_TOML)
ENGINE_TIER_YAML = (
    SCRIPTS.parents[1]
    / "hip-kernel-provider"
    / "ASM_SDPA_ENGINE_test_categories_integration.yaml"
)
DNN_PROVIDERS = SCRIPTS.parents[1]
ENGINE_TOMLS = sorted(
    [
        *DNN_PROVIDERS.glob("*/config/*.toml"),
        *DNN_PROVIDERS.glob("*/src/engines/*/config/*.toml"),
    ]
)
NUMPY_MISSING = importlib.util.find_spec("numpy") is None


@pytest.fixture(scope="module")
def cases():
    return G.build(G.Calibration(P.CALIBRATION_FILE))


@pytest.fixture(scope="module")
def written(cases):
    return [c for c in cases if c["runnable_now"]]


@pytest.fixture(scope="module")
def files(cases):
    return G.write_tree(cases, BUNDLES, dry_run=True)


def _sweep_cases(files):
    for rel, text in files.items():
        if rel.name == "sweep.json":
            level, _, topo = rel.parts[:3]
            for e in json.loads(text)["cases"]:
                yield level, topo, e


# --------------------------------------------------------------------------
# Determinism and the checked-in tree
# --------------------------------------------------------------------------


def test_generation_is_deterministic(files):
    again = G.write_tree(
        G.build(G.Calibration(P.CALIBRATION_FILE)), BUNDLES, dry_run=True
    )
    assert again == files


# Hand-authored expected-rejection bundles kept outside generate_sdpa_bwd_bundles.py
# until sdpa_bwd_plan.py / generate_sdpa_bwd_bundles.py supports ragged-tensor and
# ragged_offset_multiplier sweeps. Planned to migrate into the generator in a follow-up.
_HAND_AUTHORED_BUNDLES = {
    Path("standard/SdpaBackward/RaggedOneRowStride"),
}


def test_checked_in_sweeps_are_generated(files):
    """The tree holds exactly what the generator writes: no hand edits, no
    stale topology directory."""
    for rel, text in files.items():
        path = BUNDLES / rel
        assert path.is_file(), f"{rel} is not checked in; rerun the generator"
        assert (
            path.read_text(encoding="utf-8") == text
        ), f"{rel} differs from the generator output; rerun the generator"
    owned = {"graph.template.json", "sweep.json", "support.json"}
    for bundle_dir in _HAND_AUTHORED_BUNDLES:
        for name in owned:
            assert (BUNDLES / bundle_dir / name).is_file(), (
                f"allow-listed hand-authored bundle missing {bundle_dir / name}; "
                "remove it from _HAND_AUTHORED_BUNDLES if retired"
            )
    allow_listed = {
        bundle_dir / name for bundle_dir in _HAND_AUTHORED_BUNDLES for name in owned
    }
    on_disk = {
        p.relative_to(BUNDLES)
        for p in BUNDLES.glob("*/SdpaBackward/*/*")
        if p.name in owned
    }
    assert on_disk - allow_listed == set(
        files
    ), f"stale generator files: {sorted(on_disk - allow_listed - set(files))}"


@pytest.mark.parametrize("toml", GENERATED_TOMLS, ids=lambda p: p.name)
def test_engine_toml_block_is_generated(toml):
    text = toml.read_text(encoding="utf-8")
    assert text.count(G.TOML_BEGIN) == 1
    i, j = text.index(G.TOML_BEGIN), text.index(G.TOML_END)
    assert text[i : j + len(G.TOML_END) + 1] == G.toml_block()


def test_asm_sdpa_toml_uses_dynamic_tolerance_tables():
    text = ENGINE_TOML.read_text(encoding="utf-8")
    assert G.TOML_BEGIN not in text
    assert G.TOML_END not in text
    assert _toml_rows(text) == []
    sections = {section for section, _, _ in _toml_entries(ENGINE_TOML)}
    assert {
        "sdpa_fwd_tolerance.bfloat16",
        "sdpa_bwd_tolerance.half",
        "sdpa_bwd_tolerance.bfloat16",
    } <= sections


def test_hipkernel_layernorm_fwd_toml_configures_single_precision_allowance():
    entries = _toml_entries(LAYERNORM_FWD_TOML)
    sections = [section for section, _, _ in entries]
    assert "layernorm_fwd_tolerance.float" in sections
    assert "layernorm_fwd_tolerance.half" not in sections
    assert "layernorm_fwd_tolerance.bfloat16" not in sections
    text = LAYERNORM_FWD_TOML.read_text(encoding="utf-8")
    match = re.search(
        r"^\[layernorm_fwd_tolerance\.float\]\s*\n\s*lambda\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        text,
        re.MULTILINE,
    )
    assert match is not None
    assert float(match.group(1)) == pytest.approx(4.5)


def test_calibration_has_no_stale_entries():
    calib = G.Calibration(P.CALIBRATION_FILE)
    G.build(calib)
    assert set(calib.entries) == calib.used


# --------------------------------------------------------------------------
# Written cases
# --------------------------------------------------------------------------


def test_notrun_cases_are_not_written(cases, files):
    ids = {e["id"] for _, _, e in _sweep_cases(files)}
    assert ids == {c["case_id"] for c in cases if c["runnable_now"]}
    for c in cases:
        if not c["runnable_now"]:
            assert c["level"] == P.NOTRUN and c["oracle_status"] in P.GATES, c["id"]
            assert c.get("target_level"), c["id"]


def test_every_written_case_is_legal(written):
    for c in written:
        rec = c["record"]
        assert P.legality_violations(rec) == [], (
            c["case_id"],
            P.legality_violations(rec),
        )
        layer = P.layer(rec, P.BASELINE_SEMANTICS)[0]
        assert layer == "U" if c.get("rejection") else layer in ("WF", "EXT"), (
            c["case_id"],
            layer,
        )


def test_sweep_values_match_the_case(written, files):
    by_id = {c["case_id"]: c for c in written}
    for level, topo, e in _sweep_cases(files):
        c = by_id[e["id"]]
        assert (topo, level) == (c["topology"], P.LEVEL_DIR[c["level"]])
        rec = c["record"]
        tensors = {t["uid"]: t for t in e["values"]["tensors"]}
        assert set(tensors) == {t["uid"] for t in rec["strides"].values()}
        for t in rec["strides"].values():
            got = tensors[t["uid"]]
            assert (got["dims"], got["strides"], got["data_type"]) == (
                t["dims"],
                t["strides"],
                t["data_type"],
            )
        attrs = e["values"]["attributes"]
        lb, rb = P.bounds_written(c)
        assert (
            attrs["parameters__left_bound"] == lb
            and attrs["parameters__right_bound"] == rb
        )
        assert attrs["parameters__diagonal_alignment"] in ("TOP_LEFT", "BOTTOM_RIGHT")
        meta = e["metadata"]
        assert (
            meta["format_version"] == 1
            and meta["generator"]
            and meta["reference_source"]
        )
        assert meta["purpose"] in ("claim", "probe", "regression")
        assert meta["size_class"] in ("S", "L", "M", "H", "X")
        assert e["id"].endswith("_" + P.TOKEN[meta["tol_class"]])
        assert {int(k) for k in meta["inputs"]} <= set(tensors) - {
            P.UID["O"],
            P.UID["Stats"],
        }
        assert len(e["id"]) <= G.ID_CAP and re.fullmatch(r"[a-z0-9_]+", e["id"])


def test_templates_cover_every_topology():
    for topo in P.TOPOLOGIES:
        tpl = G.template(topo)
        uids = [t["uid"] for t in tpl["tensors"]]
        assert len(uids) == len(set(uids)) == len(G.template_tensors(topo))
        attrs = {p for p in G.placeholders(tpl) if p.startswith("attributes.")}
        expected = {"attributes.compute_data_type"} | {
            "attributes.parameters__" + k for k in G.BAND_PARAMETERS
        }
        assert attrs == expected | (
            {"attributes.parameters__padding_mask"} if topo == "Padding" else set()
        )
    scale = [
        t for t in G.template("ScaleTensor")["tensors"] if t["uid"] == P.UID["Scale"]
    ][0]
    assert scale["value"] == G.SCALE_CONST and not scale["is_runtime_pass_by_value"]


def test_window_semantics_switch_keeps_ids(written, monkeypatch):
    window = [
        c
        for c in written
        if c.get("W") is not None
        and not (c.get("attrs") or {}).get("explicit_unbounded")
    ]
    assert window
    for c in window:
        monkeypatch.setattr(P, "WINDOW_SEMANTICS", "develop")
        lb = P.bounds_written(c)[0]
        assert G.case_id(c, c["dtype"], c["tol_class"]) == c["case_id"]
        monkeypatch.setattr(P, "WINDOW_SEMANTICS", "after_sem001")
        assert P.bounds_written(c)[0] == lb + 1 == c["W"]
        assert G.case_id(c, c["dtype"], c["tol_class"]) == c["case_id"]


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([], "HF census g355T_x: 1 models"),
        (["a/b", "c/d"], "HF census g355T_x: 1 models, e.g. a/b, c/d"),
    ],
)
def test_hf_census_note_lists_examples_only_when_present(models, expected):
    case = {
        "purpose_final": "claim",
        "hf": {"census_id": "g355T_x", "n_models": 1, "models": models},
    }
    assert G.notes(case) == expected


# --------------------------------------------------------------------------
# Coverage, tolerance rows and traceability
# --------------------------------------------------------------------------


def test_all_pairs_up_to_nightly(written):
    cs = [
        (c["axis_values"], c["purpose_final"])
        for c in written
        if c["level"] != "full" and c["axis_values"]
    ]
    r = P.pairwise_check(cs)
    assert r["required"] > 0 and r["uncovered"] == [], r["uncovered"][:5]
    assert r["claim_uncovered"] == [], r["claim_uncovered"][:5]
    assert r["forbidden"] == []


def _toml_rows(text):
    rows = []
    for block in text.split("[[")[1:]:
        if not block.startswith("tolerance_overrides]]"):
            continue
        filters = re.findall(
            r'"([^"]+)"', re.search(r"filters\s*=\s*\[([^\]]*)\]", block).group(1)
        )
        atol = float(re.search(r"^atol\s*=\s*(\S+)", block, re.M).group(1))
        rtol = float(re.search(r"^rtol\s*=\s*(\S+)", block, re.M).group(1))
        rows.append((filters, atol, rtol))
    return rows


def test_every_case_id_matches_exactly_one_toml_row(cases):
    rows = _toml_rows(G.toml_block())
    assert rows
    for c in cases:
        name = G.gtest_name(c)
        hits = [r for r in rows if any(fnmatch.fnmatchcase(name, f) for f in r[0])]
        assert len(hits) == 1, (name, hits)
        assert (hits[0][1], hits[0][2]) == P.tolerance(c["tol_class"], c["dtype"]), name
    others = [
        "quick_SdpaFwd_Default.c01_bfp16_none_told",
        "standard_SdpaBackward_Default_fwd_pair_gl01_bfp16_none_told_Small.Small",
        "quick_SdpaBackward_bhsd_bf16_hd128_causal_Small.Small",
    ]
    assert not [
        n for n in others for r in rows if any(fnmatch.fnmatchcase(n, f) for f in r[0])
    ]


def _flydsl_rows():
    """The FlyDSL engine TOML's rows split at the generated block: (before, block, after)."""
    text = FLYDSL_TOML.read_text(encoding="utf-8")
    i, j = text.index(G.TOML_BEGIN), text.index(G.TOML_END)
    return (
        _toml_rows(text[:i]),
        _toml_rows(text[i:j]),
        _toml_rows(text[j:]),
    )


def _row_hits(rows, name):
    return [r for r in rows if any(fnmatch.fnmatchcase(name, f) for f in r[0])]


def test_every_case_id_matches_one_flydsl_toml_class_row(cases):
    """Each id takes exactly one generated row; the two flat single-graph rows
    before the block name no case id, and only the class-U bf16 id is
    overridden by the hand row after the block."""
    before, block, after = _flydsl_rows()
    assert before and block and after
    for c in cases:
        name = G.gtest_name(c)
        assert not _row_hits(before, name), name
        hits = _row_hits(block, name)
        assert len(hits) == 1, (name, hits)
        assert (hits[0][1], hits[0][2]) == P.tolerance(c["tol_class"], c["dtype"]), name
        late = _row_hits(after, name)
        if (c["tol_class"], c["dtype"]) == ("U", "bf16"):
            assert len(late) == 1, name
        else:
            assert not late, (name, late)


def test_flydsl_toml_fp16_golden_cases_take_the_flat_fp16_row():
    """Golden ids have no class token and no "." after the dtype token: only the
    flat fp16 row names them, and their bf16 ids take the engine default."""
    before, _, _ = _flydsl_rows()
    golden = [
        f"{tier}_SdpaBackward_Golden_{suite.parent.parent.name}.{case.name}"
        for tier in ("quick", "standard")
        for suite in sorted(BUNDLES.glob(f"{tier}/SdpaBackward/Golden/*/golden"))
        for case in sorted(suite.iterdir())
    ]
    assert golden
    for name in golden:
        hits = _row_hits(before, name)
        if "_fp16_" in name:
            assert [h[1] for h in hits] == [5e-3], name
        else:
            assert not hits, name


def test_test_skips_match_written_cases(written):
    """Every SdpaBackward [[test_skips]] filter of the engine TOML still
    selects a written case (no stale skip)."""
    text = ENGINE_TOML.read_text(encoding="utf-8")
    names = [G.gtest_name(c) for c in written]
    for block in text.split("[[test_skips]]")[1:]:
        for f in re.findall(r'"([^"]*SdpaBackward[^"]*)"', block.split("[[")[0]):
            assert any(fnmatch.fnmatchcase(n, f) for n in names), f


# The keys TestSettings.hpp reads from each section of an engine TOML file.
TOML_SECTION_KEYS = {
    "meta": {"version"},
    "test_skips": {"filters", "reason", "archs", "platforms"},
    "tolerance_overrides": {"filters", "atol", "rtol"},
    "validator_overrides": {"filters", "tensors", "validator", "rms_threshold"},
}
# [<op>_tolerance.<type>] and its optional per-arch table
# [<op>_tolerance.<type>.<arch>]; 'summation_order' is valid for float, half,
# and bfloat16 tables of accumulating operations (batchnorm_inf and pointwise
# do not use it).
_NO_SUMMATION_ORDER_OPS = {"batchnorm_inf_tolerance", "pointwise_tolerance"}
_OP_TOLERANCE_SECTION = re.compile(
    r"((?:conv_fwd|conv_dgrad|conv_wrw|matmul|reduction|resample_fwd|resample_bwd"
    r"|pointwise|batchnorm_inf|batchnorm_train|batchnorm_bwd|layernorm_fwd"
    r"|layernorm_bwd|rmsnorm_fwd|rmsnorm_bwd|sdpa_fwd|sdpa_bwd)_tolerance)"
    r"\.(float|half|bfloat16)(?:\.[A-Za-z0-9_]+)?"
)
_OP_TOLERANCE_KEYS = {"lambda", "lambda_per_quartic_root_k", "lambda_max"}
_SDPA_FWD_EXTRA_KEYS = {"ref_lambda"}
_SDPA_BWD_EXTRA_KEYS = {
    "ref_lambda",
    "dq_lambda",
    "dk_lambda",
    "dv_lambda",
    "dbias_lambda",
    "dsink_lambda",
    "ref_dq_lambda",
    "ref_dk_lambda",
    "ref_dv_lambda",
    "ref_dbias_lambda",
    "ref_dsink_lambda",
}
_TOML_HEADER = re.compile(r"^\[\[?([A-Za-z_]+(?:\.[A-Za-z0-9_]+)*)\]\]?$")
_TOML_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*=")


def _section_keys(section):
    """The keys TestSettings.hpp accepts in `section`, or None for an unknown section."""
    if section in TOML_SECTION_KEYS:
        return TOML_SECTION_KEYS[section]
    op = _OP_TOLERANCE_SECTION.fullmatch(section)
    if op is None:
        return None
    op_name = op.group(1)
    allow_summation = op_name not in _NO_SUMMATION_ORDER_OPS
    keys = set(_OP_TOLERANCE_KEYS)
    if allow_summation:
        keys.add("summation_order")
    if op_name == "sdpa_fwd_tolerance":
        keys |= _SDPA_FWD_EXTRA_KEYS
    elif op_name == "sdpa_bwd_tolerance":
        keys |= _SDPA_BWD_EXTRA_KEYS
    return keys


def _toml_entries(path):
    """(section, keys, filters) for each table of an engine TOML file.

    The files hold only tables of `key = value` lines whose arrays list quoted
    strings, so a line-based reading suffices; any other line fails the test."""
    entries, current = [], None
    in_array = False
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{path.name}:{number}"
        if in_array:
            assert re.fullmatch(r'("[^"]*",?\s*)*(#.*)?|\]', line), where
            current[2].extend(re.findall(r'"([^"]*)"', line))
            in_array = line != "]"
            continue
        header = _TOML_HEADER.match(line)
        if header:
            current = (header.group(1), [], [])
            entries.append(current)
            continue
        key = _TOML_KEY.match(line)
        assert key and current is not None, where
        current[1].append(key.group(1))
        value = line[key.end() :].strip()
        if key.group(1) == "filters":
            current[2].extend(re.findall(r'"([^"]*)"', value))
        in_array = value.startswith("[") and not value.rstrip(",").endswith("]")
    return entries


def _sdpa_fwd_plan_names():
    return [
        f"{sweep.parts[-4]}_SdpaFwdPlan_{sweep.parts[-2]}.{case['id']}"
        for sweep in sorted(BUNDLES.glob("*/SdpaFwdPlan/*/sweep.json"))
        for case in json.loads(sweep.read_text(encoding="utf-8"))["cases"]
    ]


def _check_known_keys(path):
    for section, keys, _ in _toml_entries(path):
        allowed = _section_keys(section)
        assert allowed is not None, (path.name, section)
        unknown = set(keys) - allowed
        assert not unknown, (path.name, section, sorted(unknown))


def _check_sdpa_fwd_plan_filters(path, names):
    exact = set(names)
    for section, _, filters in _toml_entries(path):
        for f in filters:
            if "SdpaFwdPlan" not in f:
                continue
            where = (path.name, section, f)
            if not any(c in f for c in "*?["):
                assert f in exact, where
                continue
            assert any(fnmatch.fnmatchcase(n, f) for n in names), where


def test_engine_toml_entries_have_known_keys():
    """A misspelled key is not an error for the harness: a misspelled `archs`
    makes a skip apply on every GPU.

    Blind spots: only section and key names are checked, not values, so a
    typo in an `archs` or `platforms` value, a wrong value type and a missing
    key all pass. Only the files that ENGINE_TOMLS finds are checked. The
    check is a line-based reading of the headers, not the loader's rule, and
    differs from TestSettings.hpp in two ways: it accepts two headers the
    loader rejects, a `[[conv_..._tolerance.<type>]]` array of tables and an
    arch table named like a coefficient (`[conv_wrw_tolerance.half.lambda]`);
    and it rejects an arch name the loader accepts, one with a hyphen or a
    quoted one, because its arch segment is `[A-Za-z0-9_]+`. The loader's
    rule that `lambda_per_quartic_root_k` and `lambda_max` need a `lambda`,
    and that `lambda_max` is not below it, is not checked."""
    assert ENGINE_TOML in ENGINE_TOMLS
    for path in ENGINE_TOMLS:
        _check_known_keys(path)


def test_engine_toml_sdpa_fwd_plan_filters_match_cases():
    """Every filter of every engine TOML that names SdpaFwdPlan selects at
    least one checked-in SdpaFwdPlan case (no stale entry).

    Blind spots: only filters that contain the word SdpaFwdPlan are checked,
    so a typo in that word (for example SdpaFwdPln) hides the filter from
    this test. A glob passes when it matches at least one case, so a glob that
    matches more cases than intended is not caught. The `archs` and
    `platforms` of the entry are not compared with where the case runs."""
    names = _sdpa_fwd_plan_names()
    assert names
    for path in ENGINE_TOMLS:
        _check_sdpa_fwd_plan_filters(path, names)


_SYNTHETIC_SKIP = """\
[[test_skips]]
filters = ["{name}"]
reason = "synthetic"
{archs_key} = ["gfx942"]
"""


def test_known_keys_check_fails_on_a_misspelled_key(tmp_path):
    path = tmp_path / "engine.toml"
    path.write_text(_SYNTHETIC_SKIP.format(name="x", archs_key="archs"))
    _check_known_keys(path)
    path.write_text(_SYNTHETIC_SKIP.format(name="x", archs_key="arch"))
    with pytest.raises(AssertionError, match="'arch'"):
        _check_known_keys(path)


_SYNTHETIC_OP_TOLERANCE = """\
[{section}]
{key} = 9.0
"""


@pytest.mark.parametrize(
    ("section", "key", "rejected"),
    [
        ("conv_fwd_tolerance.float", "summation_ordr", "'summation_ordr'"),
        ("conv_fwd_tolerance.half", "summation_ordr", "'summation_ordr'"),
        (
            "conv_dgrad_tolerance.bfloat16.gfx11",
            "summation_ordr",
            "'summation_ordr'",
        ),
        (
            "conv_wrw_tolerance.bfloat16",
            "lambda_per_quartic_root",
            "'lambda_per_quartic_root'",
        ),
        ("conv_wrw_tolerance.half", "lambda_maxx", "'lambda_maxx'"),
        ("conv_dgrad_tolerance.half.gfx90a", "lambda_cap", "'lambda_cap'"),
        ("conv_bwd_tolerance.float", "lambda", "'conv_bwd_tolerance.float'"),
        ("conv_fwd_tolerance.double", "lambda", "'conv_fwd_tolerance.double'"),
        ("conv_fwd_tolerance", "summation_order", "'conv_fwd_tolerance'"),
        ("matmul_fwd_tolerance.float", "lambda", "'matmul_fwd_tolerance.float'"),
        ("matmul_tolerance.half", "summation_ordr", "'summation_ordr'"),
        ("sdpa_bwd_tolerance.bfloat16.gfx90a", "summation_ordr", "'summation_ordr'"),
        ("batchnorm_inf_tolerance.float", "unknown_coeff", "'unknown_coeff'"),
        ("batchnorm_inf_tolerance.float", "summation_order", "'summation_order'"),
        ("batchnorm_inf_tolerance.half", "summation_order", "'summation_order'"),
        ("batchnorm_inf_tolerance.bfloat16", "summation_order", "'summation_order'"),
        (
            "batchnorm_inf_tolerance.float.gfx942",
            "summation_order",
            "'summation_order'",
        ),
        (
            "batchnorm_inf_tolerance.half.gfx942",
            "summation_order",
            "'summation_order'",
        ),
        (
            "batchnorm_inf_tolerance.bfloat16.gfx942",
            "summation_order",
            "'summation_order'",
        ),
        ("pointwise_tolerance.float", "summation_order", "'summation_order'"),
        ("pointwise_tolerance.half", "summation_order", "'summation_order'"),
        ("pointwise_tolerance.bfloat16", "summation_order", "'summation_order'"),
        ("pointwise_tolerance.float.gfx90a", "summation_order", "'summation_order'"),
        ("pointwise_tolerance.half.gfx90a", "summation_order", "'summation_order'"),
        ("pointwise_tolerance.bfloat16.gfx90a", "summation_order", "'summation_order'"),
        ("matmul_tolerance.bfloat16", "ref_lambda", "'ref_lambda'"),
        ("sdpa_fwd_tolerance.bfloat16", "ref_dq_lambda", "'ref_dq_lambda'"),
    ],
)
def test_known_keys_check_fails_on_a_wrong_dotted_section_entry(
    tmp_path, section, key, rejected
):
    path = tmp_path / "engine.toml"
    path.write_text(
        _SYNTHETIC_OP_TOLERANCE.format(
            section="conv_fwd_tolerance.float", key="summation_order"
        )
    )
    _check_known_keys(path)
    path.write_text(_SYNTHETIC_OP_TOLERANCE.format(section=section, key=key))
    with pytest.raises(AssertionError, match=re.escape(rejected)):
        _check_known_keys(path)


def test_known_keys_check_accepts_every_conv_coefficient(tmp_path):
    path = tmp_path / "engine.toml"
    path.write_text(
        "[conv_fwd_tolerance.bfloat16.gfx11]\n"
        "summation_order = 9.0\n"
        "\n"
        "[conv_wrw_tolerance.half]\n"
        "summation_order = 2.0\n"
        "lambda = 13.0\n"
        "lambda_per_quartic_root_k = 2.5\n"
        "lambda_max = 54.0\n"
        "\n"
        "[conv_wrw_tolerance.half.gfx90a]\n"
        "lambda = 37.0\n"
        "lambda_max = 62.0\n"
    )
    _check_known_keys(path)


def test_known_keys_check_accepts_sdpa_hybrid_coefficients(tmp_path):
    path = tmp_path / "engine.toml"
    path.write_text(
        "[sdpa_fwd_tolerance.bfloat16]\n"
        "lambda = 0.0\n"
        "ref_lambda = 3.0\n"
        "\n"
        "[sdpa_bwd_tolerance.bfloat16]\n"
        "lambda = 7.5\n"
        "ref_lambda = 2.0\n"
        "dq_lambda = 7.5\n"
        "dk_lambda = 2.5\n"
        "dv_lambda = 1.75\n"
        "dbias_lambda = 1.5\n"
        "dsink_lambda = 1.5\n"
        "ref_dq_lambda = 2.0\n"
        "ref_dk_lambda = 2.0\n"
        "ref_dv_lambda = 1.5\n"
        "ref_dbias_lambda = 1.5\n"
        "ref_dsink_lambda = 1.5\n"
    )
    _check_known_keys(path)


@pytest.mark.parametrize(
    "op_name",
    [
        "conv_fwd_tolerance",
        "conv_dgrad_tolerance",
        "conv_wrw_tolerance",
        "matmul_tolerance",
        "reduction_tolerance",
        "resample_fwd_tolerance",
        "resample_bwd_tolerance",
        "pointwise_tolerance",
        "batchnorm_inf_tolerance",
        "batchnorm_train_tolerance",
        "batchnorm_bwd_tolerance",
        "layernorm_fwd_tolerance",
        "layernorm_bwd_tolerance",
        "rmsnorm_fwd_tolerance",
        "rmsnorm_bwd_tolerance",
        "sdpa_fwd_tolerance",
        "sdpa_bwd_tolerance",
    ],
)
def test_known_keys_check_accepts_every_op_tolerance_table(tmp_path, op_name):
    path = tmp_path / "engine.toml"
    summation_line = (
        "" if op_name in _NO_SUMMATION_ORDER_OPS else "summation_order = 4.0\n"
    )
    path.write_text(
        f"[{op_name}.float]\n"
        f"{summation_line}"
        "lambda = 1.0\n"
        "lambda_per_quartic_root_k = 0.5\n"
        "lambda_max = 10.0\n"
        "\n"
        f"[{op_name}.half.gfx90a]\n"
        f"{summation_line}"
        "lambda = 2.0\n"
        "lambda_max = 5.0\n"
        "\n"
        f"[{op_name}.bfloat16]\n"
        f"{summation_line}"
        "lambda = 3.0\n"
    )
    _check_known_keys(path)


@pytest.mark.parametrize(
    "unmatched",
    [
        "PR_SdpaFwdPlan_Folder.no_such_case",
        "PR_SdpaFwdPlan_NoSuchFolder.*",
    ],
)
def test_sdpa_fwd_plan_filter_check_fails_on_an_unmatched_filter(tmp_path, unmatched):
    names = ["PR_SdpaFwdPlan_Folder.case_a", "PR_SdpaFwdPlan_Folder.case_b"]
    path = tmp_path / "engine.toml"
    for matched in (names[0], "PR_SdpaFwdPlan_Folder.*"):
        path.write_text(_SYNTHETIC_SKIP.format(name=matched, archs_key="archs"))
        _check_sdpa_fwd_plan_filters(path, names)
    path.write_text(_SYNTHETIC_SKIP.format(name=unmatched, archs_key="archs"))
    with pytest.raises(AssertionError, match="no_such_case|NoSuchFolder"):
        _check_sdpa_fwd_plan_filters(path, names)


def test_quarantined_cases_are_rejection_probes(written):
    """Every SdpaBackward exclude of the engine's tier YAML selects a written
    rejection probe (RFC 0022 §6 quarantines only those), and never a claim."""
    text = ENGINE_TIER_YAML.read_text(encoding="utf-8")
    excludes = re.findall(r'^\s*-\s*"([^"]*SdpaBackward[^"]*)"', text, flags=re.M)
    assert excludes
    for f in excludes:
        hit = [c for c in written if fnmatch.fnmatchcase(G.gtest_name(c), f)]
        assert hit, f
        assert all(c.get("rejection") for c in hit), (f, [c["case_id"] for c in hit])


def test_plan_items_are_traceable(cases):
    items = G.plan_items()
    item_ids = {c["id"] for c in cases}
    shapes = (
        set(P.S_SHAPES)
        | set(P.H_SHAPES)
        | set(P.X_SHAPES)
        | set(P.L_SHAPES)
        | set(P.M_MODELS)
    )
    shapes |= {s for v in G.MERGED.values() for s in v.split()}
    tags = {
        "AP",
        "TP-A",
        "TP-B",
        "TP-C",
        "TP-D",
        "TP-E",
        "G-A",
        "G-B",
        "G-C",
        "G-D",
        "G-E",
        "G-F",
        "HF",
    }
    known = set(P.FEATURES) | item_ids | shapes | tags
    covered = set()
    for c in cases:
        own = c["record"]["plan_items"]
        assert c["id"] in own
        unknown = [
            i
            for i in own
            if i not in known and not re.fullmatch(r"(PRB|REG)-[A-Z]*\d+[a-z]?", i)
        ]
        assert unknown == [], (c["id"], unknown)
        covered |= set(own)
    missing = [
        f for f in P.FEATURES if f not in covered and f not in P.FEATURE_DISPOSITION
    ]
    assert missing == []
    for carrier, shapes_ in G.MERGED.items():
        it = next(i for i in items if i["id"] == carrier)
        assert set(shapes_.split()) <= set(it["items"]), carrier


def test_ceilings_hold(written):
    for c in written:
        assert c["est_s_gpu"] <= P.CEIL_S[c["level"]], c["case_id"]
        cap = P.CEIL_BYTES[c["level"]]
        assert cap is None or c["record"]["bytes"] <= cap, c["case_id"]


def test_cumulative_budgets_hold(cases):
    """Every level with a budget holds its cases inside the 5 % reserve, less
    the reserved gates: the not-run cases whose gate is a harness item, at
    their target level and every level above it (§4.4)."""
    total = gates = 0.0
    for lv in P.LEVELS:
        total += sum(
            c["est_s_gpu"] for c in cases if c["runnable_now"] and c["level"] == lv
        )
        gates += sum(
            c["est_s_gpu"]
            for c in cases
            if c["level"] == P.NOTRUN
            and c.get("target_level") == lv
            and "14358" not in c["oracle_status"]
        )
        if P.CUM_S[lv] is not None:
            limit = P.CUM_S[lv] * (1 - P.RESERVE) - gates
            assert total <= limit, (lv, total, limit)


def test_hf_cases_fill_pr_and_nightly_in_priority_order(cases):
    """An HF case in full fits no lower level next to the cases placed before it:
    PR and nightly are filled in priority order, and every runnable HF case
    lands in PR, nightly or full."""
    hf = [c for c in cases if c.get("hf") and c["runnable_now"]]
    assert hf and {c["level"] for c in hf} <= {"pr", "nightly", "full"}
    lim = G.budget_limits(cases)
    cum = G.cumulative_seconds(cases)
    for c in hf:
        if c["level"] != "full":
            continue
        for lv in P.HF_LEVELS:
            cap = P.CEIL_BYTES[lv]
            fits_case = c["est_s_gpu"] <= P.CEIL_S[lv] and (
                cap is None or c["record"]["bytes"] <= cap
            )
            span = P.LEVELS[P.LEVELS.index(lv) : P.LEVELS.index(P.HF_LEVELS[-1]) + 1]
            room = all(cum[L] + c["est_s_gpu"] <= lim[L] for L in span)
            assert not (fits_case and room), (c["case_id"], lv)


# --------------------------------------------------------------------------
# Plan module
# --------------------------------------------------------------------------


def test_kept_pairs_matches_brute_force():
    rng = random.Random(7)
    for _ in range(2000):
        Sq, Skv = rng.randint(1, 40), rng.randint(1, 40)
        W, R = rng.choice([None] + list(range(1, 45))), rng.choice(
            [None] + list(range(0, 45))
        )
        al = rng.choice(["TL", "BR"])
        off = 0 if al == "TL" else Skv - Sq
        brute = sum(
            1
            for i in range(Sq)
            for j in range(Skv)
            if (R is None or j <= i + off + R) and (W is None or j >= i + off - W + 1)
        )
        assert P.kept_pairs(Sq, Skv, W, R, al) == brute, (Sq, Skv, W, R, al)


def test_model_reduction_fits_its_target():
    for r in P.model_variants():
        if (
            r["id"].endswith((".pr", ".n"))
            and r["oracle"] == "ready"
            and r["id"].split(".")[0] not in P.M_VARIANTS
        ):
            target = (
                P.M_PR_TARGET_S if r["id"].endswith(".pr") else P.M_NIGHTLY_TARGET_S
            )
            assert P._m_cost(r)["s"] <= target, r["id"]


@pytest.mark.skipif(NUMPY_MISSING, reason="the magnitude estimator needs numpy")
def test_estimator_reproduces_the_calibration(cases):
    calib = P.load_calibration()
    items = {it["id"]: it for it in G.plan_items()}
    sample = [
        c for c in cases if f"{c['id']}/{c['dtype']}" in calib and c["n_pairs"] < 50000
    ][:6]
    assert sample
    for c in sample:
        stored = calib[f"{c['id']}/{c['dtype']}"]
        km = P.kernel_model(c, c["dtype"], c["runnable_now"])
        unscaled = (
            items[c["id"]]["inputs"] if c["id"] in items else c["inputs"]
        )  # before the dO scaling
        params = P.estimate_params(dict(c, inputs=unscaled), c["dtype"], km)
        assert P.fingerprint(params) == stored["fp"], c["id"]
        got = P.estimate(params)
        assert got["lambda"] == pytest.approx(stored["lambda"], rel=1e-9)
        for g in ("dQ", "dK", "dV"):
            assert got["max_ref"][g] == pytest.approx(
                stored["max_ref"][g], rel=1e-6, abs=1e-12
            )
        if stored["atol_needed"] is None:
            assert got["atol_needed"] is None
        else:  # the kernel model's FP32 sums may round differently across BLAS builds
            assert got["atol_needed"] == pytest.approx(stored["atol_needed"], rel=1e-2)


@pytest.mark.skipif(NUMPY_MISSING, reason="the magnitude estimator needs numpy")
def test_row_blocked_estimate_matches_one_block(cases, monkeypatch):
    """The estimate walked in blocks of three query rows gives what one block
    gives: dQ's maximum over every block, dK and dV (and the kernel model's
    FP32 dK and dV) summed over the blocks. The cases cover a full bias, GQA
    with one and two KV heads, a window, BR alignment and fp16."""
    picks = {
        ("H75", "bf16"),  # full bias [1, 2, Sq, Skv], causal BR, Sq < Skv
        ("TP-Cm07", "bf16"),  # GQA 4/1, causal
        ("TP-Cg13", "bf16"),  # GQA 4/2, window 16, BR, Sq > Skv
        ("C05", "fp16"),  # window 16, BR, Sq < Skv
    }
    reqs = [G.estimate_request(c) for c in cases if (c["id"], c["dtype"]) in picks]
    assert len(reqs) == len(picks)
    for key, _, p in reqs:
        assert p["kernel_model"], key
        assert p["B"] * p["Hq"] * p["Sq"] * p["Skv"] <= P.ESTIMATE_BLOCK, key
        one = P.estimate(p)
        monkeypatch.setattr(P, "ESTIMATE_BLOCK", p["B"] * p["Hq"] * p["Skv"] * 3)
        blocked = P.estimate(p)
        monkeypatch.undo()
        assert blocked["lambda"] == one["lambda"], key
        # max|ref|: FP64 sums in another order, rounded to the IO dtype
        for g in ("dQ", "dK", "dV"):
            assert blocked["max_ref"][g] == pytest.approx(
                one["max_ref"][g], rel=1e-6
            ), (key, g)
        # atol_needed: the kernel model's FP32 sums round differently in another order
        assert blocked["atol_needed"] == pytest.approx(
            one["atol_needed"], rel=1e-2
        ), key


def _legality_record(**overrides):
    c = P.new(
        B=1,
        Hq=2,
        Hk=2,
        Hv=2,
        Sq=16,
        Skv=24,
        Dqk=64,
        Dv=64,
        bias=P.bias_spec("11", "bf16"),
        dbias=True,
        **overrides,
    )
    return {
        "strides": P.tensor_table(c, "bf16"),
        "diagonal_alignment": "TOP_LEFT",
        "scale": {"mode": "attn_scale_value"},
    }


@pytest.mark.parametrize("tensor_name", [*P.IO, "Bias", "Stats"])
def test_last_stride_rule_rejects_non_unit_io_bias_and_rank4_stats(tensor_name):
    rec = _legality_record()
    assert P.frontend_legal(rec, P.BASELINE_SEMANTICS) == (True, "")
    assert P.well_formed(rec) == (True, "")

    rec["strides"][tensor_name]["strides"][-1] = 2
    ok, reason = P.frontend_legal(rec, P.BASELINE_SEMANTICS)
    assert not ok and tensor_name in reason
    assert P.layer(rec, P.BASELINE_SEMANTICS)[0] == "illegal"
    assert P.well_formed(rec) == (False, "innermost stride != 1")
    assert not P.extension(rec, "innermost stride != 1")


def test_last_stride_rule_allows_dbias_rank3_stats_and_broadcast_input_strides():
    # dBias is exempt from cuDNN's last-stride-1 check (SdpaBwdNode.hpp).
    rec_dbias = _legality_record(dbias_stride="transposed")
    assert rec_dbias["strides"]["dBias"]["strides"][-1] != 1
    assert P.frontend_legal(rec_dbias, P.BASELINE_SEMANTICS) == (True, "")
    assert P.well_formed(rec_dbias) == (True, "")

    # Rank-3 Stats is left unchecked by the last-stride-1 rule.
    rec_r3 = _legality_record(stats="rank3")
    rec_r3["strides"]["Stats"]["strides"][-1] = 2
    assert P.frontend_legal(rec_r3, P.BASELINE_SEMANTICS) == (True, "")

    # Zero broadcast stride on a non-last dimension of an input stays legal.
    rec_bcast = _legality_record(tensor_layout={"K": "bstride0"})
    assert P.frontend_legal(rec_bcast, P.BASELINE_SEMANTICS) == (True, "")
    assert P.well_formed(rec_bcast) == (True, "")
