#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the batchnorm inference bundle generator and its plan module.

They check that the checked-in BatchnormInference and BatchnormInferencePointwise
sweeps are what the generator writes, that the generator is deterministic, that
every written case is legal (or a probe of a rule a bundle can reach), has a
reference signature unless it is a probe, fits its level and has a sound fill, that
plan items and cases map both ways, that case ids are unique and well formed, that
the tables of the plan document match the module, that the engine TOML overrides
name exactly the cases they are for, and that no sidecar claims a probe or a case
id the sweep does not hold."""

from __future__ import annotations

import fnmatch
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import batchnorm_inference_plan as P  # noqa: E402
import generate_batchnorm_inference_bundles as G  # noqa: E402

BUNDLES = SCRIPTS.parent / "integration-test-bundles"
PROVIDERS = SCRIPTS.parent.parent
ENGINE_TOMLS = (
    PROVIDERS / "miopen-provider" / "config" / "MIOPEN_ENGINE.toml",
    PROVIDERS / "hip-kernel-provider" / "config" / "hipkernel_BatchnormInference.toml",
)
OWNED = {G.SWEEP_TEMPLATE_NAME, G.SWEEP_MANIFEST_NAME, G.SWEEP_SUPPORT_NAME}
CASE_ID = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")


@pytest.fixture(scope="module")
def built():
    return G.build()


@pytest.fixture(scope="module")
def result(built):
    return built[0]


@pytest.fixture(scope="module")
def files(result):
    return G.render(result, BUNDLES)


def _items(result):
    for level, items in result.items():
        for item in items:
            yield level, item


def _sweeps(files):
    for rel, text in files.items():
        if rel.name == G.SWEEP_MANIFEST_NAME:
            yield rel, json.loads(text)["cases"]


# --------------------------------------------------------------------------
# Determinism and the checked-in tree
# --------------------------------------------------------------------------


def test_generation_is_deterministic(files):
    again, _ = G.build()
    assert G.render(again, BUNDLES) == files


def test_checked_in_bundles_are_generated(files):
    """The tree holds exactly what the generator writes: no hand edits, no stale
    file in a directory the generator owns."""
    for rel, text in files.items():
        path = BUNDLES / rel
        assert path.is_file(), f"{rel} is not checked in; rerun the generator"
        assert (
            path.read_text(encoding="utf-8") == text
        ), f"{rel} differs from the generator output; rerun the generator"
    on_disk = {
        p.relative_to(BUNDLES)
        for op, name in P.BUNDLE_DIR.values()
        for p in BUNDLES.glob(f"*/{op}/{name}/*")
        if p.name in OWNED
    }
    assert on_disk == set(files), f"stale files: {sorted(on_disk - set(files))}"


def test_dry_run_reports_a_stale_owned_file(files, tmp_path):
    """A topology that leaves a level leaves its files behind; --dry-run reports them
    and a normal run removes them."""
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8", newline="\n")
    op, name = P.BUNDLE_DIR["residual"]
    stale = Path("full") / op / name / G.SWEEP_MANIFEST_NAME
    assert stale not in files
    (tmp_path / stale).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / stale).write_text("{}\n", encoding="utf-8")
    assert G.stale_files(files, tmp_path) == [stale]
    assert G.main(["--bundle-dir", str(tmp_path), "--dry-run"]) == 1
    assert (tmp_path / stale).exists()
    assert G.main(["--bundle-dir", str(tmp_path)]) == 0
    assert not (tmp_path / stale).exists()
    assert G.main(["--bundle-dir", str(tmp_path), "--dry-run"]) == 0


def test_every_topology_with_cases_is_written(result, files):
    dirs = {rel.parent for rel in files}
    expected = {
        Path(level) / Path(*P.BUNDLE_DIR[item.case["topo"]])
        for level, item in _items(result)
    }
    assert dirs == expected
    for level in P.LEVELS:
        for topo in ("plain", "fused"):
            assert Path(level) / Path(*P.BUNDLE_DIR[topo]) in dirs, f"{level}/{topo}"
    for topo in P.TOPOLOGIES:
        assert any(i.case["topo"] == topo for _, i in _items(result)), topo


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


def test_every_case_is_legal(result):
    """Only a probe may break a rule, and only one that the frontend does not check
    when the harness deserialises the bundle (section 3)."""
    for level, item in _items(result):
        reason = P.legal(item.case)
        if reason:
            assert reason in P.BUNDLE_REACHABLE_RULES, f"{level}/{item.id}: {reason}"
            assert P.purpose(item.case) == "probe", f"{level}/{item.id}"


def test_every_claimed_case_has_a_reference_signature(result):
    for level, item in _items(result):
        if P.purpose(item.case) != "probe":
            assert P.signature(item.case) in P.SIGNATURES, f"{level}/{item.id}"


def test_every_fill_is_sound(result):
    """Every upper clip is reached and every default-fill fp16 output stays below
    the magnitude where one fp16 step exceeds the tolerance (section 5)."""
    for level, item in _items(result):
        assert P.fill_problem(item.case) is None, f"{level}/{item.id}"


def test_no_gpu_reference_marks_exactly_the_grids_it_cannot_launch(files):
    """A case whose GPU reference grid exceeds the grid-Y limit sets no_gpu_reference,
    and no other case does (section 6). X3 and X6 do; X5 stays on the GPU reference."""
    by_id = {
        item.id: item.case for _, items in G.build()[0].items() for item in items
    }
    flagged = set()
    for rel, cases in _sweeps(files):
        for case in cases:
            over = P.gpu_ref_grid_y(by_id[case["id"]]) > P.GPU_REF_GRID_Y_MAX
            assert case["metadata"].get("no_gpu_reference", False) == over, (
                f"{rel}#{case['id']}"
            )
            if over:
                flagged.add(case["id"].split("_")[0])
    assert flagged == {"x3", "x6"}


@pytest.mark.parametrize("toml_path", ENGINE_TOMLS, ids=lambda p: p.name)
def test_fp16_override_names_exactly_the_large_output_cases(result, toml_path):
    """The fp16 override of each engine TOML matches every case with an fp16 output in
    the large or tiny-variance regime and nothing else (section 6), so renaming a case
    cannot drop it from the override silently."""
    tests = {
        f"{level}_{'_'.join(P.BUNDLE_DIR[item.case['topo']])}.{item.id}": item.case
        for level, item in _items(result)
    }
    expected = {
        name
        for name, case in tests.items()
        if case["yt"] == "half" and case["vals"] in ("large", "tinyvar")
    }
    assert expected
    with open(toml_path, "rb") as fh:
        overrides = tomllib.load(fh).get("tolerance_overrides", [])
    ours = [
        o for o in overrides if any("BatchnormInference" in f for f in o["filters"])
    ]
    assert len(ours) == 1, f"{toml_path.name}: {len(ours)} BatchnormInference overrides"
    matched = {
        name
        for name in tests
        if any(fnmatch.fnmatchcase(name, f) for f in ours[0]["filters"])
    }
    assert (
        matched == expected
    ), f"missing {sorted(expected - matched)}, extra {sorted(matched - expected)}"


def test_probe_reasons_name_plan_items_of_the_case(result):
    for level, item in _items(result):
        items = set(item.plan_items())
        for reason in P.probe_reasons(item.case):
            feature = reason.split()[0]
            assert feature in items, f"{level}/{item.id}: {reason}"


def test_quick_is_within_the_reviewed_size(result):
    assert len(result["quick"]) <= 27


def test_standard_holds_every_core_cell(result):
    """The PR gate (quick + standard) holds every rank x layout x data type cell,
    plain and fused (the quick-tier deviation, section 4.1)."""
    have = {
        (i.case["topo"], i.case["rank"], i.case["xl"], i.case["xt"])
        for level in ("quick", "standard")
        for i in result[level]
        if i.case["ids"][0] == "S1"
        and i.case["yt"] == i.case["xt"]
        and i.case["pt"] == "float"
        and i.case["np"] is None
        and i.case["vals"] == "default"
        and i.case["act"] in (None, "relu")
        and i.case["align"] is None
        and i.case["stats_rank"] == "full"
    }
    for topo in ("plain", "fused"):
        for r in P.RANKS:
            for lay, dt in P.PAIRS:
                assert (topo, r, lay, dt) in have, (topo, r, lay, dt)


def test_regression_pair_runs_in_order(files):
    """#16803 needs the clamp case immediately before the lower-clip-only case."""
    rel = Path("standard") / Path(*P.BUNDLE_DIR["fused"]) / G.SWEEP_MANIFEST_NAME
    ids = [e["id"] for e in json.loads(files[rel])["cases"]]
    i = ids.index("s5_2d_i16x16_n2c13_fp32_cf_clamp")
    assert ids[i + 1] == "s5_2d_i16x16_n2c13_fp32_cf_relu_lo0p1"


def test_aligned_cases_offset_by_their_declared_alignment(files):
    for rel, cases in _sweeps(files):
        if rel.parent.name != P.BUNDLE_DIR["aligned"][1]:
            continue
        for e in cases:
            meta, align = e["metadata"], e["values"]["alignment"]
            assert meta["format_version"] == 2, e["id"]
            for entry in meta["start_offsets"]:
                assert 1 <= entry["start_offset"] <= 255, e["id"]
                assert entry["start_offset"] % align[str(entry["uid"])] == 0, e["id"]


def test_every_case_has_a_known_value_regime(result):
    for level, item in _items(result):
        assert item.case["vals"] in P.VALUE_REGIMES, f"{level}/{item.id}"


def test_every_case_fits_its_level(result):
    for level, item in _items(result):
        if item.case["size"] != "X":
            assert P.fits(item.case, level), f"{level}/{item.id}"


def test_each_graph_is_written_once(result):
    keys = [P.canon(item.case) for _, item in _items(result)]
    assert len(keys) == len(set(keys))


def test_case_ids_are_unique_and_well_formed(files):
    for rel, cases in _sweeps(files):
        ids = [e["id"] for e in cases]
        assert len(ids) == len(set(ids)), f"{rel}: duplicate case ids"
        for cid in ids:
            assert CASE_ID.match(cid), f"{rel}: malformed case id {cid}"


def test_metadata_purpose_follows_the_plan_rule(result, files):
    by_id = {
        (rel.parts[0], rel.parts[1], e["id"]): e["metadata"]["purpose"]
        for rel, cases in _sweeps(files)
        for e in cases
    }
    for level, item in _items(result):
        op, _ = P.BUNDLE_DIR[item.case["topo"]]
        written = by_id[(level, op, item.id)]
        assert written == P.purpose(item.case), f"{level}/{item.id}"
        assert (written == "probe") == bool(
            P.probe_reasons(item.case)
        ), f"{level}/{item.id}"


# --------------------------------------------------------------------------
# Traceability
# --------------------------------------------------------------------------


def test_plan_items_and_cases_map_both_ways(result):
    orphans, undeclared = G.traceability(result)
    assert orphans == [], f"plan items with no case: {orphans}"
    assert undeclared == [], f"undeclared plan items: {undeclared}"


def test_traceability_reports_an_undeclared_item(result):
    level, item = next(_items(result))
    item.merged.add("F99")
    try:
        _, undeclared = G.traceability(result)
    finally:
        item.merged.discard("F99")
    assert undeclared == ["F99"]


def test_every_golden_item_names_one_case(result):
    golden = {}
    for level, item in _items(result):
        for p in item.plan_items():
            if p.startswith("G"):
                assert p not in golden, f"{p} names {golden[p]} and {item.id}"
                golden[p] = item.id
    assert set(golden) == {p for p in P.PLAN_ITEMS if p.startswith("G")}


# --------------------------------------------------------------------------
# The plan document
# --------------------------------------------------------------------------

PLAN_DOC = SCRIPTS.parent / "docs" / "test-plans" / "batchnorm-inference.md"
DOC_LEVEL = {
    "quick": "quick",
    "PR": "standard",
    "nightly": "comprehensive",
    "full": "full",
}


def _doc_rows(first_cell):
    """Cells of the plan's table rows whose first cell matches ``first_cell``."""
    rows = []
    for line in PLAN_DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if re.fullmatch(first_cell, cells[0]):
                rows.append(cells)
    return rows


def _num(cell):
    return int(cell.strip("*").replace(",", ""))


def test_doc_case_counts_match_the_generator(result):
    rows = {r[0]: r for r in _doc_rows("|".join(DOC_LEVEL)) if len(r) == 10}
    assert set(rows) == set(DOC_LEVEL)
    total = 0
    for name, level in DOC_LEVEL.items():
        items = result[level]
        total += len(items)
        topo = [sum(i.case["topo"] == t for i in items) for t in P.TOPOLOGIES]
        purpose = [
            sum(P.purpose(i.case) == p for i in items)
            for p in ("claim", "probe", "regression")
        ]
        want = topo + [len(items), total] + purpose
        assert [_num(c) for c in rows[name][1:]] == want, name


def test_doc_model_shapes_match_the_module():
    rows = {r[0]: r for r in _doc_rows(r"M\d+")}
    assert set(rows) == set(P.M_SHAPES)
    for mid, (n, c, sp, source) in P.M_SHAPES.items():
        assert rows[mid][1] == source, mid
        assert rows[mid][2].startswith(f"{n}, {c}, "), mid


def test_doc_golden_levels_match_the_module():
    rows = {r[0]: r for r in _doc_rows(r"G\d+")}
    for gid, (level, c) in P.golden_cases().items():
        assert DOC_LEVEL[rows[gid][-1]] == level, gid


def test_doc_register_matches_the_module():
    rows = {r[0]: r[1] for r in _doc_rows(r"T\d+")}
    assert rows == P.TRADEOFFS


# --------------------------------------------------------------------------
# Support sidecars
# --------------------------------------------------------------------------


def test_sidecars_claim_only_claim_cases_of_their_sweep(files):
    for rel, cases in _sweeps(files):
        purpose = {e["id"]: e["metadata"]["purpose"] for e in cases}
        sidecar = BUNDLES / rel.with_name(G.SWEEP_SUPPORT_NAME)
        for claim in G.support_sidecar.load(sidecar):
            assert claim.case in purpose, f"{rel}: claim for unknown case {claim.case}"
            assert (
                purpose[claim.case] != "probe"
            ), f"{rel}: claim for probe {claim.case}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
