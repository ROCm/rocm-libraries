#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the convolution backward-data (dgrad) bundle generator and plan."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "scripts"))

import conv_bwd_plan as P  # noqa: E402
import generate_conv_bwd_bundles as G  # noqa: E402
import support_sidecar  # noqa: E402

BUNDLES = SCRIPTS.parent / "integration-test-bundles"


@pytest.fixture(scope="module")
def built():
    return G.build()


@pytest.fixture(scope="module")
def result(built):
    return built[0]


@pytest.fixture(scope="module")
def dropped(built):
    return built[1]


@pytest.fixture(scope="module")
def files(result):
    return G.write_tree(result, BUNDLES, dry_run=True)


# --------------------------------------------------------------------------
# Determinism and the checked-in tree
# --------------------------------------------------------------------------


def test_generation_is_deterministic(files):
    again = G.write_tree(G.build()[0], BUNDLES, dry_run=True)
    assert again == files


def test_checked_in_sweeps_are_generated(files):
    """The checked-in ConvolutionBwd* tree matches the generator output with no
    stale files or leftover topologies (e.g. quick/ConvolutionBwdPointwise)."""
    assert not (BUNDLES / "quick" / "ConvolutionBwdPointwise").exists()
    for rel, text in files.items():
        path = BUNDLES / rel
        assert path.is_file(), f"{rel} is not checked in; rerun the generator"
        assert (
            path.read_text(encoding="utf-8") == text
        ), f"{rel} differs from the generator output; rerun the generator"
    owned = {"graph.template.json", "sweep.json", "support.json"}
    on_disk = {
        p.relative_to(BUNDLES)
        for p in BUNDLES.glob("*/ConvolutionBwd*/*/*")
        if p.name in owned
    }
    assert on_disk == set(files), (
        f"stale or missing generator files: extra={sorted(on_disk - set(files))}, "
        f"missing={sorted(set(files) - on_disk)}"
    )


# --------------------------------------------------------------------------
# Legality, ceilings, signatures, and metadata invariants
# --------------------------------------------------------------------------


def test_every_case_is_legal_obeys_ceilings_and_has_valid_signature(result):
    valid_group_classes = {"dense", "dw", "grouped"}
    valid_channel_classes = {
        "1",
        "2",
        "3",
        "4",
        "odd<16",
        "non8<=64",
        "non8>64",
        "8-32",
        "40-256",
        ">256",
    }
    valid_tpad_classes = {"asym", "tp<0", "tp0", "tp>0"}

    for level, items in result.items():
        for item in items:
            c = item.case
            assert P.legal(c) is None, (level, item.id)

            exempt = c["size"] == "X" or (
                any(i in P.M_PR for i in c["ids"]) and level == "standard"
            )
            if not exempt and c["size"] != "L":
                assert P.fits(c, level), (level, item.id)

            sig = P.signature(c)
            assert len(sig) == 7
            rank, g_cls, c_cls, k_cls, s_cls, tp_cls, rem = sig
            assert rank in (1, 2, 3, 4)
            assert g_cls in valid_group_classes
            assert c_cls in valid_channel_classes
            assert k_cls in valid_channel_classes
            assert s_cls
            assert tp_cls in valid_tpad_classes
            assert isinstance(rem, bool)

            assert P.accum_len(c) >= 1, (level, item.id)

            entry = G.sweep_case(item)
            total_bytes = sum(
                P.numel(d) * P.BYTES.get(t, 1) for d, _, t in G.tensor_specs(c).values()
            )
            if total_bytes > (1 << 30):
                assert "minimum_vram_mb" in entry["metadata"], (level, item.id)
                assert "X3" in item.plan_items(), (level, item.id)
            else:
                assert "minimum_vram_mb" not in entry["metadata"], (level, item.id)


# --------------------------------------------------------------------------
# Regression tests for specific plan/generator fixes
# --------------------------------------------------------------------------


def test_s22_l22_and_s_classes_medium_resolution():
    """CORR-1: medium L forms preserve non-ins small kwargs unless overridden."""
    kw = P.shape_L("S22", 2, "comprehensive")
    assert kw is not None
    assert kw["n"] == 4
    assert kw["c"] == 3
    assert kw["k"] == 128
    assert kw["g"] == 1
    assert kw["ins"] == (224, 224)
    assert kw["f"] == (16, 16)
    assert kw["s"] == (16, 16)
    assert kw["d"] == (1, 1)
    assert kw["pre"] == (0, 0)
    assert kw["post"] == (0, 0)
    c = P.new(**kw)
    assert P.legal(c) is None

    for sid, (ranks, s_kw, l_kw) in P.S_CLASSES.items():
        if l_kw is None:
            continue
        for r in ranks:
            if r not in P._L_BASE:
                continue
            resolved = P._resolve(sid, r, small=False)
            assert resolved is not None, (sid, r)
            for k, v in s_kw.items():
                if k == "ins" and not isinstance(v, str):
                    continue
                if k in l_kw:
                    continue
                expected = (
                    P._per_dim(v, r) if k in ("f", "s", "d", "pre", "post") else v
                )
                assert resolved[k] == expected, (sid, r, k)


def test_duplicate_graphs_merge_plan_items(result, dropped):
    """CORR-5: duplicate canonical graphs drop the duplicate and merge plan_items."""
    merge_keys = [k for k in dropped if "duplicate graph (plan items merged)" in k]
    assert merge_keys and sum(dropped[k] for k in merge_keys) > 0

    by_id = {item.id: item for items in result.values() for item in items}

    assert {"M8", "R032"} <= set(
        by_id["r032_2d_i64x64_n2c4k320_f3x3_bf16_cl"].plan_items()
    )
    assert {"L3", "M10"} <= set(
        by_id["l3_3d_i32x32x32_n2c32k32_f3x3x3_bf16_cf"].plan_items()
    )
    assert {"F11", "S10", "S19"} <= set(
        by_id["s10_2d_i16x16_n2c16k32_f2x2_fp32_cf"].plan_items()
    )


def test_support_json_preserves_claims_across_levels(tmp_path):
    """CORR-6: moving a case across levels keeps its harvested support claims."""
    sub = Path("ConvolutionBwd/Default")
    old_path = tmp_path / "quick" / sub / "support.json"
    old_path.parent.mkdir(parents=True, exist_ok=True)
    claim = support_sidecar.Claim(
        case="s3_2d_i16x16_n2c16k32_f3x3_fp32_cf",
        engine="MIOPEN_ENGINE",
        arch="gfx942",
        platform="linux",
    )
    old_path.write_bytes(support_sidecar.render(old_path, {claim}).encode("utf-8"))

    rendered = G.support_json(
        tmp_path, "standard", sub, {"s3_2d_i16x16_n2c16k32_f3x3_fp32_cf"}
    )
    dst_path = tmp_path / "standard" / sub / "support.json"
    assert support_sidecar.parse(dst_path, rendered) == {claim}


def test_quick_tier_holds_only_plain_claim_cases(result, files):
    """TIER-1: quick holds only plain ConvolutionBwd/Default claim cases."""
    quick_items = result["quick"]
    assert len(quick_items) == 4
    for item in quick_items:
        assert item.case["topo"] == "dgrad"
        assert P.purpose(item.case) == "claim"
    quick_fused_paths = [
        rel
        for rel in files
        if rel.parts[0] == "quick" and rel.parts[1] == "ConvolutionBwdPointwise"
    ]
    assert quick_fused_paths == []


def test_golden_table_g1_to_g15_cases_exist_at_documented_levels(result):
    """CORR-2: all 15 golden cases G1-G15 exist in build() at their documented level."""
    items_by_level = result

    def matches(level, **pred):
        hits = []
        for item in items_by_level[level]:
            c = item.case
            ok = True
            for key, val in pred.items():
                if key == "plan_item":
                    if val not in item.plan_items():
                        ok = False
                elif c.get(key) != val:
                    ok = False
            if ok:
                hits.append(item)
        return hits

    specs = [
        (
            "G1",
            "quick",
            dict(
                plan_item="S3",
                topo="dgrad",
                rank=2,
                dyl="cf",
                dyt="float",
                conv_mode="CROSS_CORRELATION",
                vals="uniform",
                override=False,
                dye=(),
                inter_t="float",
            ),
        ),
        (
            "G2",
            "comprehensive",
            dict(
                plan_item="S17",
                topo="dgrad",
                rank=1,
                dyl="cl",
                dyt="half",
                vals="uniform",
                conv_mode="CROSS_CORRELATION",
            ),
        ),
        (
            "G3",
            "comprehensive",
            dict(
                plan_item="S3",
                topo="dgrad",
                rank=3,
                dyl="cf",
                dyt="bfloat16",
                vals="uniform",
                conv_mode="CROSS_CORRELATION",
                override=False,
                dye=(),
                inter_t="float",
            ),
        ),
        (
            "G4",
            "comprehensive",
            dict(
                plan_item="S1",
                topo="dgrad",
                rank=2,
                dyl="cl",
                dyt="half",
                vals="uniform",
                conv_mode="CROSS_CORRELATION",
            ),
        ),
        (
            "G5",
            "comprehensive",
            dict(
                plan_item="S17",
                topo="dgrad",
                rank=3,
                dyl="cl",
                dyt="float",
                vals="uniform",
                conv_mode="CROSS_CORRELATION",
                dye=(),
            ),
        ),
        (
            "G6",
            "comprehensive",
            dict(
                plan_item="S49",
                topo="dgrad",
                rank=1,
                dyl="cf",
                dyt="bfloat16",
                vals="uniform",
            ),
        ),
        (
            "G7",
            "standard",
            dict(
                plan_item="S3",
                topo="dact",
                rank=2,
                dyl="cl",
                dyt="half",
                act="relu",
                inter_virtual=True,
                inter_t="float",
            ),
        ),
        (
            "G8",
            "standard",
            dict(
                plan_item="S3",
                topo="pre_dact",
                rank=2,
                dyl="cf",
                dyt="float",
                act="relu",
                inter_virtual=True,
                inter_t="float",
            ),
        ),
        (
            "G9",
            "standard",
            dict(
                plan_item="S3",
                topo="add",
                rank=2,
                dyl="cf",
                dyt="bfloat16",
                inter_virtual=True,
                inter_t="float",
            ),
        ),
        (
            "G10",
            "standard",
            dict(plan_item="S3", topo="add_drelu", rank=2, dyl="cl", dyt="bfloat16"),
        ),
        (
            "G11",
            "standard",
            dict(
                plan_item="S3",
                topo="dgrad",
                rank=2,
                dyl="cf",
                dyt="float",
                conv_mode="CONVOLUTION",
            ),
        ),
        (
            "G12",
            "standard",
            dict(
                plan_item="S10",
                topo="dgrad",
                rank=2,
                dyl="cf",
                dyt="float",
                pre=(0, 0),
                post=(1, 1),
            ),
        ),
        (
            "G13",
            "comprehensive",
            dict(
                plan_item="S26",
                topo="dgrad",
                rank=2,
                dyl="cf",
                dyt="float",
                vals="uniform",
            ),
        ),
        (
            "G14",
            "standard",
            dict(
                plan_item="S3", topo="dact", rank=2, dyl="cf", dyt="float", act="gelu"
            ),
        ),
        (
            "G15",
            "comprehensive",
            dict(
                plan_item="S13",
                topo="dgrad",
                rank=2,
                dyl="cf",
                dyt="float",
                vals="uniform",
            ),
        ),
    ]
    for gid, level, pred in specs:
        hits = matches(level, **pred)
        assert (
            len(hits) == 1
        ), f"{gid} expected 1 hit at {level}, got {[h.id for h in hits]}"
