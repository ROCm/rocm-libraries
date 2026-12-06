#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the batchnorm inference bundle generator and its plan module.

They check that the checked-in BatchnormInference and BatchnormInferencePointwise
sweeps are what the generator writes, that the generator is deterministic, that
every written case is legal, has a reference signature and fits its level, that
plan items and cases map both ways, that case ids are unique and well formed,
and that no sidecar claims a probe or a case id the sweep does not hold."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import batchnorm_inference_plan as P  # noqa: E402
import generate_batchnorm_inference_bundles as G  # noqa: E402

BUNDLES = SCRIPTS.parent / "integration-test-bundles"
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


def test_every_level_and_topology_is_written(files):
    dirs = {rel.parent for rel in files}
    expected = {
        Path(level) / op / name
        for level in P.LEVELS
        for op, name in P.BUNDLE_DIR.values()
    }
    assert dirs == expected


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


def test_every_case_is_legal(result):
    for level, item in _items(result):
        assert P.legal(item.case) is None, f"{level}/{item.id}"


def test_every_case_has_a_reference_signature(result):
    for level, item in _items(result):
        assert P.signature(item.case) in P.SIGNATURES, f"{level}/{item.id}"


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
