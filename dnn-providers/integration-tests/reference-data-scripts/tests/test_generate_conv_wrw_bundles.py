#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the convolution backward-weights bundle generator.

They check that the checked-in ConvolutionWrw sweeps are what the generator
writes (nobody edits them by hand), that every case is legal and traceable to
the plan, and that the fill recipes of a case are keyed by the uids of the
operands the plan states them for: dy is uid 1 and x is uid 2 in the wrw graph,
and the dgrad graph numbers its operands differently (there uid 2 is w), so a
recipe table copied from there would fill x with the recipe of a weight tensor.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "scripts"))

import conv_wrw_plan as P  # noqa: E402
import generate_conv_wrw_bundles as G  # noqa: E402
import support_sidecar  # noqa: E402

BUNDLES = SCRIPTS.parent / "integration-test-bundles"
MIOPEN_TOML = SCRIPTS.parents[1] / "miopen-provider" / "config" / "MIOPEN_ENGINE.toml"


@pytest.fixture(scope="module")
def built():
    result, _ = G.build()
    return result


def test_checked_in_bundles_are_what_the_generator_writes(built, tmp_path):
    files = G.write_tree(built, tmp_path, dry_run=True)
    for rel, text in files.items():
        if rel.name == "support.json":
            continue  # claims are harvested from runs, never generated
        on_disk = (BUNDLES / rel).read_text(encoding="utf-8")
        assert (
            on_disk == text
        ), f"{rel} differs from the generator output; regenerate it"
    actual_files = {
        p.relative_to(BUNDLES)
        for p in BUNDLES.glob("*/ConvolutionWrw/**/*")
        if p.is_file()
    }
    assert actual_files == set(files), (
        f"unexpected or missing files under ConvolutionWrw: "
        f"extra={sorted(actual_files - set(files))}, "
        f"missing={sorted(set(files) - actual_files)}"
    )


def test_generator_is_deterministic():
    first, _ = G.build()
    second, _ = G.build()
    ids = lambda r: {  # noqa: E731
        lv: [(item.id, item.plan_items()) for item in items] for lv, items in r.items()
    }
    assert ids(first) == ids(second)


def test_every_case_is_legal_and_ids_are_unique(built):
    seen = set()
    for level, items in built.items():
        for item in items:
            cid = item.id
            assert P.legal(item.case) is None, f"{level}/{cid}"
            assert cid == cid.lower() and " " not in cid
            assert (level, cid) not in seen
            seen.add((level, cid))
            assert item.plan_items(), f"{level}/{cid} has empty plan_items"
    assert {lv: len(i) for lv, i in built.items()}["quick"] > 0


def test_recipes_follow_the_operand_not_the_position(built):
    """The recipe of dy lands on the dy uid and the recipe of x on the x uid, for
    every value class. ``zero`` sets dy alone, so a table keyed by the wrong uid
    shows as a zero-filled x (dw would then be all zero for every dy)."""
    template = G.template()
    node = template["nodes"][0]
    dy_uid = node["inputs"]["dy_tensor_uid"]
    x_uid = node["inputs"]["x_tensor_uid"]
    checked = set()
    for items in built.values():
        for item in items:
            case = G.sweep_case(item)
            vals = next(
                (i[3:] for i in case["metadata"]["plan_items"] if i.startswith("F21")),
                "uniform",
            )
            inputs = case["metadata"]["inputs"]
            assert set(inputs) == {str(dy_uid), str(x_uid)}, case["id"]
            dy, x = inputs[str(dy_uid)], inputs[str(x_uid)]
            if vals == "zero":
                assert dy["kind"] == "fixed" and dy["value"] == 0.0, case["id"]
                assert x["kind"] == "free", case["id"]
            elif vals == "const":
                assert dy == {**dy, "kind": "fixed", "value": 1.0}, case["id"]
                assert x["kind"] == "fixed" and x["value"] == 1.0, case["id"]
            checked.add(vals)
    assert {"zero", "const", "positive", "large", "tiny", "uniform"} <= checked


def test_value_classes_do_not_overflow(built):
    """Non-cancelling classes must keep the largest possible dw element (every
    product at the recipe's maximum) inside the data type."""
    for items in built.values():
        for item in items:
            c, cid = item.case, item.id
            rec = P.value_recipes(c)
            if rec is None or c["vals"] not in ("const", "positive", "large"):
                continue
            hi = lambda spec: spec[1] if spec[0] == "fixed" else spec[2]  # noqa: E731
            peak = hi(rec["dy"]) * hi(rec["x"]) * P.accum_len(c)
            assert peak <= P.DTYPE_MAX[c["xt"]], cid


def test_quick_stays_a_smoke_set(built):
    assert len(built["quick"]) <= 10
    for item in built["quick"]:
        assert P.purpose(item.case) == "claim", item.id
        assert P.fits(item.case, "quick"), item.id


def test_structural_size_classes_and_x3_64bit_indexing(built):
    sizes = {item.case["size"] for items in built.values() for item in items}
    assert {"LA", "R", "B"} <= sizes
    x3_cases = [
        item.case
        for items in built.values()
        for item in items
        if "X3" in item.plan_items()
    ]
    assert any(
        P.accum_len(c) > (1 << 31) and P.numel(P.x_dims(c)) > (1 << 31)
        for c in x3_cases
    ), "expected an X3 case with >2^31 accumulation length and >2^31 x elements"
    all_plan_items = {
        pid for items in built.values() for item in items for pid in item.plan_items()
    }
    assert "L89" in all_plan_items


def _strip_toml_line_comment(line):
    in_double = False
    in_single = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#":
            return line[:idx]
    return line


def _read_toml_string(text, pos):
    quote = text[pos]
    pos += 1
    chars = []
    while pos < len(text):
        ch = text[pos]
        if quote == '"' and ch == "\\":
            pos += 1
            if pos < len(text):
                esc = text[pos]
                chars.append(
                    {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(
                        esc, esc
                    )
                )
                pos += 1
            continue
        if ch == quote:
            return "".join(chars), pos + 1
        chars.append(ch)
        pos += 1
    raise ValueError("unterminated TOML string")


def _read_toml_str_array(text, pos):
    assert text[pos] == "["
    pos += 1
    items = []
    while pos < len(text):
        ch = text[pos]
        if ch in " \t\r\n,":
            pos += 1
        elif ch in ('"', "'"):
            val, pos = _read_toml_string(text, pos)
            items.append(val)
        elif ch == "]":
            return items, pos + 1
        else:
            pos += 1
    raise ValueError("unterminated TOML array")


def _parse_toml_kv_fallback(body):
    kv = {}
    pos = 0
    while pos < len(body):
        while pos < len(body) and body[pos] in " \t\r\n":
            pos += 1
        if pos >= len(body):
            break
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*", body[pos:])
        if not m:
            nl = body.find("\n", pos)
            pos = len(body) if nl == -1 else nl + 1
            continue
        key = m.group(1)
        pos += m.end()
        if pos < len(body) and body[pos] == "[":
            kv[key], pos = _read_toml_str_array(body, pos)
        elif pos < len(body) and body[pos] in ('"', "'"):
            kv[key], pos = _read_toml_string(body, pos)
        else:
            nl = body.find("\n", pos)
            pos = len(body) if nl == -1 else nl + 1
    return kv


def _parse_wrw_toml_entries_fallback(text):
    """Quote-aware fallback TOML parser for Python < 3.11."""
    cleaned = "\n".join(_strip_toml_line_comment(line) for line in text.splitlines())
    by_section = {"test_skips": [], "tolerance_overrides": []}
    blocks = re.split(r"(?m)^(?=\[(?:\[|[A-Za-z_]))", cleaned)
    for block in blocks:
        lines = block.splitlines()
        if not lines:
            continue
        header_m = re.match(r"^\[\[([A-Za-z_]+)\]\]\s*$", lines[0].strip())
        if not header_m:
            continue
        section = header_m.group(1)
        if section not in by_section:
            continue
        kv = _parse_toml_kv_fallback("\n".join(lines[1:]))
        filters = [str(f) for f in kv.get("filters", ())]
        if not any("ConvolutionWrw_Default" in f for f in filters):
            continue
        by_section[section].append(
            {
                "section": section,
                "filters": filters,
                "archs": [str(a) for a in kv.get("archs", ())],
                "reason": str(kv.get("reason", "")),
            }
        )
    return by_section["test_skips"] + by_section["tolerance_overrides"]


def _parse_wrw_toml_entries(text):
    """Parse [[test_skips]] and [[tolerance_overrides]] blocks referencing ConvolutionWrw_Default."""
    if tomllib is not None:
        data = tomllib.loads(text)
        entries = []
        for section in ("test_skips", "tolerance_overrides"):
            for item in data.get(section, ()):
                filters = [str(f) for f in item.get("filters", ())]
                if not any("ConvolutionWrw_Default" in f for f in filters):
                    continue
                entries.append(
                    {
                        "section": section,
                        "filters": filters,
                        "archs": [str(a) for a in item.get("archs", ())],
                        "reason": str(item.get("reason", "")),
                    }
                )
        return entries
    return _parse_wrw_toml_entries_fallback(text)


def _find_almiopen_3564_bf16_skip(entries):
    matches = [
        e
        for e in entries
        if e["section"] == "test_skips"
        and "ALMIOPEN-3564" in e["reason"]
        and any("_bf16_" in f for f in e["filters"])
    ]
    assert (
        len(matches) == 1
    ), f"expected exactly 1 ALMIOPEN-3564 bf16 skip entry, got {len(matches)}"
    return matches[0]


def _validate_wrw_toml_text(text, gtest_names):
    entries = _parse_wrw_toml_entries(text)
    assert entries, "expected at least one ConvolutionWrw_Default entry"
    for entry in entries:
        for arch in entry["archs"]:
            assert re.fullmatch(
                r"gfx[0-9a-f]{3,}", arch
            ), f"invalid arch '{arch}' in {entry['section']}"
        for flt in entry["filters"]:
            if "ConvolutionWrw_Default" not in flt:
                continue
            matches = [n for n in gtest_names if fnmatch.fnmatchcase(n, flt)]
            assert matches, f"dead {entry['section']} filter: {flt}"
    return entries


def test_miopen_toml_wrw_filters_and_archs_are_valid(built):
    gtest_names = [
        f"{level}_ConvolutionWrw_Default.{item.id}"
        for level, items in built.items()
        for item in items
    ]
    text = MIOPEN_TOML.read_text(encoding="utf-8")
    entries = _validate_wrw_toml_text(text, gtest_names)
    assert _parse_wrw_toml_entries_fallback(text) == entries
    sections = {e["section"] for e in entries}
    assert {"test_skips", "tolerance_overrides"} <= sections
    # ALMIOPEN-3564 bf16 skips must target S3 value variants without matching unrelated S3 probes.
    bf16_skip = _find_almiopen_3564_bf16_skip(entries)
    bf16_matched = [
        n
        for n in gtest_names
        if any(fnmatch.fnmatchcase(n, flt) for flt in bf16_skip["filters"])
    ]
    assert len(bf16_matched) == 24
    for excluded in ("s3_f13", "s3_f16fast", "s3_f16plane", "s3_f35"):
        assert not any(excluded in n for n in bf16_matched), excluded
    # Claimed cases on an architecture must never match an active [[test_skips]] entry.
    skip_entries = [e for e in entries if e["section"] == "test_skips"]
    for level in built:
        support_path = BUNDLES / level / G.BUNDLE_OP / G.BUNDLE_NAME / "support.json"
        for claim in support_sidecar.load(support_path):
            if claim.engine != "MIOPEN_ENGINE":
                continue
            gtest_name = f"{level}_ConvolutionWrw_Default.{claim.case}"
            for entry in skip_entries:
                if entry["archs"] and claim.arch not in entry["archs"]:
                    continue
                for flt in entry["filters"]:
                    assert not fnmatch.fnmatchcase(gtest_name, flt), (
                        f"claimed case {gtest_name} on {claim.arch} matches "
                        f"[[test_skips]] filter {flt}"
                    )


@pytest.mark.parametrize(
    "parser", [_parse_wrw_toml_entries, _parse_wrw_toml_entries_fallback]
)
def test_wrw_toml_parser_ignores_comments_inside_filters_and_before_blocks(parser):
    toml_text = (
        "[[test_skips]]\n"
        'archs = ["gfx90a"]\n'
        "filters = [\n"
        '    "*_ConvolutionWrw_Default.s2_2d_i16x16_n2c16k32_f3x3_bf16_cf",  # [1/2] keep\n'
        "    # [2/2] commented out bracket\n"
        '    # "*_ConvolutionWrw_Default.commented_out_case",\n'
        '    "*_ConvolutionWrw_Default.s3_2d_i16x16_n2c16k32_f3x3_bf16_cf",\n'
        "]\n"
        'reason = "ALMIOPEN-3564 bf16 entry with [brackets] and # hash in reason"\n'
    )
    entries = parser(toml_text)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["section"] == "test_skips"
    assert entry["archs"] == ["gfx90a"]
    assert entry["filters"] == [
        "*_ConvolutionWrw_Default.s2_2d_i16x16_n2c16k32_f3x3_bf16_cf",
        "*_ConvolutionWrw_Default.s3_2d_i16x16_n2c16k32_f3x3_bf16_cf",
    ]
    assert (
        entry["reason"]
        == "ALMIOPEN-3564 bf16 entry with [brackets] and # hash in reason"
    )


@pytest.mark.parametrize(
    "parser", [_parse_wrw_toml_entries, _parse_wrw_toml_entries_fallback]
)
def test_find_almiopen_3564_bf16_skip_handles_reordered_blocks(parser):
    toml_text = (
        "# fp32, 2D 3x3 and 5x5 (ALMIOPEN-3564).\n"
        "[[test_skips]]\n"
        'archs = ["gfx90a"]\n'
        "filters = [\n"
        '    "*_ConvolutionWrw_Default.l36_2d_i56x56_n4c128k3_f3x3_fp32_cf",\n'
        "]\n"
        'reason = "gfx90a: fp32 solver accuracy; tracked in ALMIOPEN-3564"\n'
        "\n"
        "# bf16, channels-first 2D 3x3 (ALMIOPEN-3564).\n"
        "[[test_skips]]\n"
        'archs = ["gfx90a"]\n'
        "filters = [\n"
        '    "*_ConvolutionWrw_Default.s2_2d_i16x16_n2c16k32_f3x3_bf16_cf",\n'
        "]\n"
        'reason = "gfx90a: bf16 solver accuracy; tracked in ALMIOPEN-3564"\n'
    )
    entries = parser(toml_text)
    selected = _find_almiopen_3564_bf16_skip(entries)
    assert selected["filters"] == [
        "*_ConvolutionWrw_Default.s2_2d_i16x16_n2c16k32_f3x3_bf16_cf"
    ]
    assert "fp32" not in selected["reason"]


@pytest.mark.parametrize(
    "bad_toml,msg",
    [
        (
            '[[test_skips]]\narchs = ["gfx90z"]\nfilters = ["*_ConvolutionWrw_Default.s3_2d_*"]\nreason = "x"\n',
            "invalid arch 'gfx90z'",
        ),
        (
            '[[test_skips]]\narchs = ["gfx90"]\nfilters = ["*_ConvolutionWrw_Default.s3_2d_*"]\nreason = "x"\n',
            "invalid arch 'gfx90'",
        ),
        (
            '[[test_skips]]\nfilters = ["*_ConvolutionWrw_Default.nonexistent_case_xyz"]\nreason = "x"\n',
            "dead test_skips filter",
        ),
        (
            '[[tolerance_overrides]]\nfilters = ["*_ConvolutionWrw_Default.nonexistent_tol_xyz"]\natol = 0.0\nrtol = 0.05\n',
            "dead tolerance_overrides filter",
        ),
    ],
)
def test_miopen_toml_validator_rejects_dead_globs_and_bad_archs(built, bad_toml, msg):
    gtest_names = [
        f"{level}_ConvolutionWrw_Default.{item.id}"
        for level, items in built.items()
        for item in items
    ]
    with pytest.raises(AssertionError, match=re.escape(msg)):
        _validate_wrw_toml_text(bad_toml, gtest_names)


def test_support_claims_preserved_across_level_moves(tmp_path):
    """Moving a claimed case to another level preserves its support claims."""
    c = P.new(2, 2, 16, 32, 1, 16, f=3, pre=1, post=1, ids=("S3",))
    cid = G.case_id(c)
    old_support = tmp_path / "standard" / G.BUNDLE_OP / G.BUNDLE_NAME / "support.json"
    old_support.parent.mkdir(parents=True, exist_ok=True)
    claim = support_sidecar.Claim(
        case=cid, engine="MIOPEN_ENGINE", arch="gfx942", platform="linux"
    )
    old_support.write_text(
        support_sidecar.render(old_support, {claim}), encoding="utf-8", newline="\n"
    )
    moved = {
        "quick": [G.Item(c, cid)],
        "standard": [],
        "comprehensive": [],
        "full": [],
    }
    G.write_tree(moved, tmp_path, dry_run=False)
    new_support = tmp_path / "quick" / G.BUNDLE_OP / G.BUNDLE_NAME / "support.json"
    assert claim in support_sidecar.load(new_support)


def test_duplicate_canonical_graphs_merge_plan_items(built):
    """Duplicate canonical graphs merge plan_items while keeping the surviving id and seed."""
    l1_item = next(
        item
        for items in built.values()
        for item in items
        if item.id == "l1_3d_i32x32x32_n2c32k32_f1x1x1_fp32_cf"
    )
    assert l1_item.plan_items() == ["L1", "L89"]
    entry = G.sweep_case(l1_item)
    assert entry["id"] == "l1_3d_i32x32x32_n2c32k32_f1x1x1_fp32_cf"
    assert entry["metadata"]["plan_items"] == ["L1", "L89"]
    assert entry["metadata"]["seed"] == G._seed(entry["id"], "case")


def test_empty_taps_detects_all_strided_window_positions():
    """empty_taps must inspect all output window positions, not just first and last."""
    # Strided 1x1 window skips over x=[0,1,2]: o=0 reads -1 (pad), o=1 reads 4 (pad).
    assert P.empty_taps(P.new(1, 1, 1, 1, 1, 3, f=1, s=5, d=1, pre=1, post=3)) is True
    # Window lands on x[1] at o=1 (offset=-1, s=2 -> idx=-1, 1, 3), so non-empty.
    assert P.empty_taps(P.new(1, 1, 1, 1, 1, 3, f=1, s=2, d=1, pre=1, post=3)) is False
    # Brute-force agreement across small strided/dilated/padded geometries.
    for ins in (1, 2, 3, 5):
        for f in (1, 2, 3, 4):
            for s in (1, 2, 3, 5):
                for d in (1, 2):
                    for pre in (0, 1, 3, 4):
                        for post in (0, 1, 3, 4):
                            c = P.new(
                                1, 1, 1, 1, 1, ins, f=f, s=s, d=d, pre=pre, post=post
                            )
                            if P.legal(c) is not None:
                                continue
                            n_out = P.outs(c)[0]
                            brute = any(
                                all(
                                    not (0 <= -pre + o * s + r * d < ins)
                                    for o in range(n_out)
                                )
                                for r in range(f)
                            )
                            assert P.empty_taps(c) is brute, (ins, f, s, d, pre, post)


def test_missing_corpus_fails_loudly(tmp_path, monkeypatch):
    """Missing conv_wrw_corpus.json must fail loudly with FileNotFoundError."""
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(P, "CORPUS_FILE", missing)
    with pytest.raises(FileNotFoundError):
        P.corpus()
    plan_copy = tmp_path / "conv_wrw_plan.py"
    shutil.copy2(SCRIPTS / "conv_wrw_plan.py", plan_copy)
    spec = importlib.util.spec_from_file_location(
        "conv_wrw_plan_missing_corpus", plan_copy
    )
    mod = importlib.util.module_from_spec(spec)
    with pytest.raises(FileNotFoundError):
        spec.loader.exec_module(mod)
