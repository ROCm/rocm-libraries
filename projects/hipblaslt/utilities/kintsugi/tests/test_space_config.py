# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regions and witnesses of a tuning config, on the command line and in the offline page.

The browser tests run when KINTSUGI_CHROMIUM names a Chromium executable, or is ``1`` to
use the browser Playwright installed.
"""

import json
import os
import sys
from pathlib import Path

import pytest
from tensilelite.Kintsugi.space.schema import value_key

from ..cli import main
from ..schema import decode
from ..space import reader
from ..space_html import json_data, page_payload, render_space
from . import conftest
from .advisor_cases import needs_generator
from .space_cases import (
    CONFIG,
    FIXTURE,
    FIXTURES,
    GENERATOR,
    activated,
    configured,
    requires_generator,
    run,
)
from .test_space import embedded
from .test_space_html import API, opened

chromium = pytest.mark.skipif(not os.getenv("KINTSUGI_CHROMIUM"), reason="optional browser test")
GFX1201 = FIXTURES / "config_gfx1201.yaml"
GEMM = GENERATOR / "tensilelite/Tests/common/gemm"


@pytest.fixture(scope="module")
def configs(tmp_path_factory):
    """Each size group of the fixture config, every permutation derived, in fresh processes."""
    requires_generator()
    directory = tmp_path_factory.mktemp("configs")
    return {
        "region": configured(CONFIG, directory, arch="gfx942"),
        "9-element MI": configured(CONFIG, directory, arch="gfx942", permutations=range(16)),
        "MI": configured(CONFIG, directory, arch="gfx942", group=1, permutations=(0, 1)),
        "non-MI": configured(CONFIG, directory, arch="gfx942", group=2, permutations=range(8)),
        "joint groups": configured(
            CONFIG, directory, arch="gfx942", group=3, permutations=range(12)
        ),
        "logic": activated(FIXTURE, directory),
    }


def cli(capsys, *args):
    code = main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def call(page, expression):
    return page.evaluate(f"{API}.{expression}")


def section(document):
    return document["witnesses"][0]


# Command line --------------------------------------------------------------------------


def test_region_command(capsys, configs):
    code, out, _ = cli(capsys, "space", "region", "--config", CONFIG, "--arch", "gfx942", "--json")
    assert code == 0
    record = decode(out.encode())
    assert record == json.loads(json.dumps(reader.region(configs["region"])))
    assert record["kind"] == "region" and record["permutations"] == 16
    assert record["witnesses"] == [] and "ids" not in record
    code, out, _ = cli(
        capsys, "space", "region", "--config", CONFIG, "--arch", "gfx942", "--group", 3
    )
    assert code == 0 and out.startswith("config_gfx942.yaml: region of 12 permutations over ")
    assert "2 groups kept joint; a region has counts and no line" in out
    # A wide-open region is counted, never expanded.
    wide = ("space", "region", "--config", GEMM / "dtv.yaml", "--arch", "gfx942", "--problem", 4)
    code, out, _ = cli(capsys, *wide, "--json")
    record = decode(out.encode())
    region = {cell["field"]: cell for cell in record["fields"]}
    values = region["solution/MatrixInstruction"]["values"]
    assert code == 0 and len(values) == 11 and record["permutations"] == 171072
    code, out, _ = cli(capsys, *wide)
    assert code == 0 and out.startswith("dtv.yaml: region of 171072 permutations over ")
    assert out.endswith("0 groups kept joint; a region has counts and no line\n")


def test_light_command_lights_one_permutation(capsys, configs):
    code, out, _ = cli(
        capsys,
        "space",
        "light",
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--permutation",
        13,
        "--json",
    )
    assert code == 0
    record = decode(out.encode())
    full = configs["9-element MI"]
    assert record["witness"]["id"] == section(full)["ids"][13]
    assert record["fields"] == json.loads(json.dumps(reader.light(full, 13)["fields"]))
    code, out, _ = cli(
        capsys, "space", "light", "--config", CONFIG, "--arch", "gfx942", "--permutation", 13
    )
    assert code == 0 and out.startswith("permutation 13: refused, ") and "bytes of LDS" in out
    code, out, _ = cli(
        capsys,
        "space",
        "light",
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--group",
        1,
        "--permutation",
        0,
    )
    assert code == 0 and out.startswith("permutation 0: indeterminate, ")
    assert "TensileLite raised AssertionError" in out


def test_export_joins_logic_files_and_a_config(capsys, tmp_path, configs):
    page, saved = tmp_path / "space.html", tmp_path / "space.json"
    code, out, _ = cli(
        capsys,
        "space",
        "export",
        "--logic",
        FIXTURE,
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--permutation",
        0,
        "--permutation",
        13,
        "--output",
        page,
        "--space-json",
        saved,
    )
    assert code == 0, out
    assert (
        "config_gfx942.yaml problem 0 group 0: region of 16 permutations, 2 permutations derived, "
        "1 accepted witness " in out
    )
    assert "(1 accepted, 1 refused)" in out
    documents = decode(saved.read_bytes())
    assert [section(document)["profile"] for document in documents] == [
        "logic-load",
        "benchmark-config",
    ]
    text = page.read_text(encoding="utf-8")
    assert text == render_space(documents)  # the same input gives the same bytes
    payload = embedded(text)
    spaces = payload["spaces"]
    assert spaces[1]["region"] == section(configs["region"])["region"]
    assert [record["permutation"] for record in spaces[1]["permutations"]] == [0, 13]
    assert "<title>2 files - " in text
    code, out, _ = cli(
        capsys,
        "space",
        "export",
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--output",
        page,
        "--json",
    )
    summary = decode(out.encode())
    assert "<title>config_gfx942.yaml [0][0] - " in page.read_text(encoding="utf-8")
    assert code == 0 and summary["files"] == [
        {
            "config_file": "config_gfx942.yaml",
            "config_sha256": section(configs["region"])["source"]["config_sha256"],
            "problem": 0,
            "group": 0,
            "permutations": 16,
            "attempted": 0,
            "accepted": 0,
            "states": {},
        }
    ]


@pytest.mark.parametrize(
    "arguments, message",
    [
        (("export", "--output", "page.html"), "export needs --logic, --config or both"),
        (("export", "--config", CONFIG, "--output", "page.html"), "--config needs --arch"),
        (
            ("export", "--logic", FIXTURE, "--permutation", 0, "--output", "page.html"),
            "--permutation selects in a --config, and none is given",
        ),
        (
            ("light", "--config", CONFIG, "--arch", "gfx942"),
            "light --config needs exactly one --permutation",
        ),
        (
            (
                "light",
                "--config",
                CONFIG,
                "--arch",
                "gfx942",
                "--permutation",
                -1,
                "--permutation",
                0,
            ),
            "light --config needs exactly one --permutation",
        ),
        (
            ("light", "--logic", FIXTURE, "--slot", 0, "--permutation", 0),
            "--permutation selects in a --config",
        ),
        (("light", "--logic", FIXTURE, "--slot", 0, "--problem", 0), "--problem selects in a"),
        (
            ("export", "--logic", FIXTURE, "--group", 42, "--output", "page.html"),
            "--group selects in a --config",
        ),
        (
            ("export", "--logic", FIXTURE, "--arch", "gfx942", "--output", "page.html"),
            "--arch selects in a --config",
        ),
        (("light", "--logic", FIXTURE), "light --logic needs --slot"),
        (
            ("light", "--logic", FIXTURE, "--config", CONFIG, "--arch", "gfx942", "--slot", 0),
            "give either --logic or --config",
        ),
        (
            ("light", "--config", CONFIG, "--arch", "gfx942", "--permutation", 0, "--slot", 0),
            "a config selects --permutation",
        ),
        (
            ("light", "--config", CONFIG, "--arch", "gfx942", "--permutation", 0, "--row", 0),
            "a config permutation has no exact rows",
        ),
        pytest.param(
            ("region", "--config", CONFIG, "--arch", "gfx942", "--group", 9),
            "no 9",
            marks=needs_generator,  # only the generator can say that there is no group 9
        ),
        (
            ("region", "--config", CONFIG, "--output", CONFIG, "--arch", "gfx942"),
            "cannot overwrite",
        ),
    ],
)
def test_unclear_requests_are_usage_errors(capsys, tmp_path, monkeypatch, arguments, message):
    monkeypatch.chdir(tmp_path)
    code, _, err = cli(capsys, "space", *arguments)
    assert code == 2 and message in err, err


@needs_generator  # the question is asked once the generator's loader is found
def test_evidence_for_a_config_alone_is_a_usage_error(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    export = ("space", "export", "--config", CONFIG, "--arch", "gfx942", "--output", "page.html")
    code, _, err = cli(capsys, *export, "--report", "report.json")
    refusal = "evidence attaches to the kernels of logic files: give --logic"
    assert code == 2 and refusal in err, err


def test_the_page_keeps_the_two_profiles_apart(configs):
    payload = page_payload([configs["logic"], configs["9-element MI"]])
    logic, config = payload["spaces"]
    assert (logic["profile"], config["profile"]) == ("logic-load", "benchmark-config")
    assert logic["context"]["id"] != config["context"]["id"]
    assert not set(logic["ids"]) & set(config["ids"])
    assert "region" not in logic and config["region"]["permutations"] == 16


# The page ------------------------------------------------------------------------------


@chromium
def test_chromium_an_unexpanded_config_lights_a_region_with_counts_and_no_line(configs):
    document = configs["region"]
    with opened(render_space([document])) as (page, _):
        assert call(page, "files()") == ["config_gfx942.yaml [0][0]"]
        state = call(page, "state()")
        assert state["profile"] == "benchmark-config" and state["region"] == 16
        assert state["slot"] == -1 and state["permutation"] is None
        # A region has counts in the band, nothing lit, no stroke and no ink on the stroke layer.
        assert call(page, "lit()") == [] and call(page, "strokes()") == []
        assert call(page, "drawn()")["segments"] == 0 and call(page, "ink()") == 0
        band = {}
        for cell in call(page, "band()"):
            band.setdefault(cell["field"], {})[cell["text"]] = cell["count"]
        assert band["solution/DepthU"] == {"16": 8, "32": 8}
        assert band["solution/PrefetchGlobalRead"] == {"1": 8, "2": 8}
        assert band["solution/LdsPadA"] == {"0": 8, "4": 8}
        assert band["solution/MatrixInstruction"] == {
            "[16, 16, 4, 1, 1, 4, 4, 2, 2]": 8,
            "[32, 32, 2, 1, 1, 2, 2, 2, 2]": 8,
        }
        expected = reader.region(document)
        for cell in expected["fields"]:
            if cell["field"] in band:
                assert sum(band[cell["field"]].values()) == 16, cell["field"]
        text = page.locator("#witness").inner_text()
        assert "Unexpanded config" in text and "region" in text
        assert "no line joins its values" in text
        assert "2 joint entries" in text
        assert "LdsPadA=0, LdsPadB=0 · 8 permutations" in text
        assert "LdsPadA=4, LdsPadB=4 · 8 permutations" in text
        assert "region: 16 permutations, no line" in page.locator("#status").inner_text()
        # Pinning narrows witnesses, and this export has none, so nothing lights.
        call(page, "pin('solution/DepthU', '16')")
        assert call(page, "state()")["support"] == 0 and call(page, "ink()") == 0


@chromium
@pytest.mark.parametrize("case", ["9-element MI", "non-MI", "joint groups"])
def test_chromium_a_selected_permutation_lights_its_one_witness(configs, case):
    document = configs[case]
    held = section(document)
    states = reader.rows(document)
    with opened(render_space([document])) as (page, _):
        call(page, "fold('context', false)")
        for slot in range(held["slots"]):
            call(page, f"select({slot})")
            state = call(page, "state()")
            assert state["permutation"] == held["permutations"][slot]["permutation"]
            if states[slot]["state"] == "refused":
                assert call(page, "lit()") == [] and call(page, "ink()") == 0
                assert "refused" in page.locator("#witness").inner_text()
                continue
            expected = {
                cell["field"]: cell
                for cell in reader.light(document, slot)["fields"]
                if "effective" in cell
            }
            lit = call(page, "lit()")
            assert {cell["field"] for cell in lit} == set(expected)
            for cell in lit:
                assert cell["value"] == expected[cell["field"]]["effective"], cell["field"]
            strokes = call(page, "strokes()")
            assert {stroke["witness"] for stroke in strokes} == {held["ids"][slot]}
            assert len(strokes) == len(lit) - 1 and call(page, "ink()") > 0
            text = page.locator("#witness").inner_text()
            assert f"Permutation {state['permutation']}" in text
            assert "derives · benchmark-config · scope isolated" in text
            # One joint entry per group, the one the permutation took.
            for place, group in enumerate(held["region"]["groups"]):
                entry = group["entries"][held["permutations"][slot]["groups"][place]]
                for field, value in entry["values"].items():
                    assert expected[field]["requested"] == value
                    assert f"group {place}" in text
        call(page, "select(-1)")
        assert call(page, "lit()") == [] and call(page, "ink()") == 0


@chromium
def test_chromium_an_exception_is_indeterminate_and_a_refusal_is_refused(configs):
    with opened(render_space([configs["MI"], configs["9-element MI"]])) as (page, _):
        call(page, "select(0)")
        text = page.locator("#witness").inner_text()
        assert "indeterminate" in text and "not refused" in text
        assert "TensileLite raised AssertionError" in text
        badges = page.locator("#kernel-items .badge").all_inner_texts()
        assert badges == ["indeterminate", "indeterminate"]
        call(page, "open(1)")
        call(page, "select(13)")
        text = page.locator("#witness").inner_text()
        assert "Permutation 13" in text and "bytes of LDS" in text
        assert "indeterminate" not in text


@chromium
def test_chromium_equal_values_in_two_profiles_never_share_support(configs):
    logic, config = configs["logic"], configs["9-element MI"]
    with opened(render_space([logic, config])) as (page, _):
        assert call(page, "files()")[1] == "config_gfx942.yaml [0][0]"
        call(page, "open(1)")
        call(page, "pin('solution/DepthU', '16')")
        accepted = [
            row
            for row in reader.rows(config)
            if row["state"] == "accepted" and row["effective"]["solution/DepthU"] == "16"
        ]
        assert call(page, "state()")["support"] == len(accepted) > 0
        listed = page.locator("#kernel-items .item").evaluate_all(
            "items => items.map(item => Number(item.dataset.slot))"
        )
        assert sorted(listed) == sorted(row["slot"] for row in accepted)
        call(page, "open(0)")  # the pins do not follow to another profile
        state = call(page, "state()")
        assert state["profile"] == "logic-load" and state["pins"] == []
        assert state["region"] is None


# Which slots a page draws, pins and lists ----------------------------------------------


def config_document(directory, config, arch, *, problem=0, group=0, permutations=()):
    """A tuning config's document from a fresh generator process, for any problem index."""
    output = directory / f"{config.stem}.{problem}.{group}.space.json"
    chosen = [part for ordinal in permutations for part in ("--permutation", ordinal)]
    result = run(
        "tensilelite.Kintsugi",
        "space",
        "witnesses",
        "--config",
        config,
        "--arch",
        arch,
        "--problem",
        problem,
        "--group",
        group,
        *chosen,
        "-o",
        output,
        cwd=GENERATOR,
    )
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(output.read_bytes())


def inspected(page):
    """The inspector rows shown, as field and value text."""
    return dict(
        page.locator("#field-list .field:not([hidden])").evaluate_all(
            "rows => rows.map(row => [row.dataset.field, row.querySelector('.value').textContent])"
        )
    )


@chromium
def test_chromium_a_raised_permutation_draws_nothing_even_with_the_context_open(configs):
    document = configs["MI"]
    held = section(document)
    assert set(held["indeterminate"]) == {"0", "1"} and not held["unchecked"]
    with opened(render_space([document])) as (page, _):
        call(page, "fold('context', false)")
        assert any(field.startswith("target/") for field in call(page, "order()"))
        for slot in (0, 1):
            call(page, f"select({slot})")
            # Without a witness there is no lit cell, no capability fact, no segment and no ink.
            assert call(page, "lit()") == [] and call(page, "strokes()") == []
            assert call(page, "drawn()") == {"lit": 0, "segments": 0, "cells": 0}
            assert call(page, "ink()") == 0
            # Its state, its cause and its request can still be inspected.
            text = page.locator("#witness").inner_text()
            assert "indeterminate, not refused" in text and "TensileLite raised" in text
            assert "nothing: a raised request has no witness and no line" in text
            rows = inspected(page)
            assert rows["solution/MatrixInstruction"] == "(no derived state)"
            assert not any(field.startswith("target/") for field in rows)
            requested = [
                cell for cell in reader.light(document, slot)["fields"] if "requested" in cell
            ]
            assert len(requested) > 0 and f"{len(requested)} fields requested" in text
        state = call(page, "state()")
        assert (state["accepted"], state["indeterminate"], state["unchecked"]) == (0, 2, 0)
        badges = page.locator("#kernel-items .badge").all_inner_texts()
        assert badges == ["indeterminate", "indeterminate"]


@chromium
def test_chromium_a_refused_permutation_is_inspectable(configs):
    document = configs["9-element MI"]
    refused = section(document)["refused"]
    slot = int(sorted(refused, key=int)[0])
    with opened(render_space([document])) as (page, _):
        call(page, f"select({slot})")
        assert call(page, "lit()") == [] and call(page, "ink()") == 0
        text = page.locator("#witness").inner_text()
        assert refused[str(slot)] in text
        assert "nothing: a refused request has no witness and no line" in text
        rows = inspected(page)
        expected = reader.light(document, slot)["fields"]
        asked = {cell["field"] for cell in expected if "requested" in cell}
        assert asked and asked <= set(rows)
        depth = next(cell for cell in expected if cell["field"] == "solution/DepthU")
        assert rows["solution/DepthU"] == str(depth.get("effective", depth["requested"]))


@chromium
def test_chromium_a_region_pin_compares_the_requested_value(configs, tmp_path):
    document = configs["9-element MI"]
    accepted = [row for row in reader.rows(document) if row["state"] == "accepted"]
    with opened(render_space([document])) as (page, _):
        region = {cell["field"]: cell for cell in reader.region(document)["fields"]}
        written = region["solution/MatrixInstruction"]["values"][0]["value"]
        text = "[" + ", ".join(map(str, written)) + "]"
        call(page, f"pin('solution/MatrixInstruction', {json.dumps(text)})")
        key = value_key(written)
        wanted = [
            row for row in accepted if row["requested"].get("solution/MatrixInstruction") == key
        ]
        state = call(page, "state()")
        assert state["pins"][0]["facet"] == "requested"
        assert state["support"] == len(wanted) == 6
    wave32 = configured(GFX1201, tmp_path, arch="gfx1201", permutations=range(4))
    with opened(render_space([wave32])) as (page, _):
        call(page, "pin('solution/WavefrontSize', '-1')")
        state = call(page, "state()")
        assert state["pins"][0]["facet"] == "requested" and state["support"] == 3


@chromium
def test_chromium_an_unselected_config_bands_only_what_its_region_requests(configs):
    document = configs["9-element MI"]
    region = reader.region(document)
    requested = {cell["field"] for cell in region["fields"]}
    with opened(render_space([document])) as (page, _):
        call(page, "fold('context', false)")
        band = call(page, "band()")
        assert band and {cell["field"] for cell in band} - requested <= {
            cell["field"] for cell in band if cell["field"].startswith("target/")
        }
        counts = {
            (cell["field"], cell["text"]): cell["count"]
            for cell in band
            if not cell["field"].startswith("target/")
        }
        assert (
            sum(count for (field, _), count in counts.items() if field == "solution/DepthU") == 16
        )
        # A value only derived witnesses bind is listed, and no part of the band.
        assert ("derived/MacroTile0", "128") not in counts
        assert "derived/MacroTile0" not in {field for field, _ in counts}


@chromium
def test_chromium_every_value_of_a_wide_open_region_is_reachable(tmp_path):
    requires_generator()
    document = config_document(tmp_path, GEMM / "dtv.yaml", "gfx942", problem=4)
    region = {cell["field"]: cell for cell in reader.region(document)["fields"]}
    values = region["solution/MatrixInstruction"]["values"]
    assert len(values) == 11 and reader.region(document)["permutations"] == 171072
    expected = {value["count"] for value in values}
    with opened(render_space([document])) as (page, _):
        entries = call(page, "entries('solution/MatrixInstruction')")
        assert len(entries) == 11 and sum(entry["count"] for entry in entries) == sum(
            value["count"] for value in values
        )
        assert {entry["count"] for entry in entries} == expected
        assert any(entry["folded"] for entry in entries)
        call(page, "expand('solution/MatrixInstruction', true)")
        entries = call(page, "entries('solution/MatrixInstruction')")
        assert not any(entry["folded"] for entry in entries)
        band = [
            cell for cell in call(page, "band()") if cell["field"] == "solution/MatrixInstruction"
        ]
        assert len(band) == 11
        assert "all 11 shown" in call(page, "foot('solution/MatrixInstruction')")
        # Every value can be pinned, the one with the lowest count too.
        last = min(entries, key=lambda entry: entry["count"])
        call(page, f"pin('solution/MatrixInstruction', {json.dumps(last['text'])})")
        assert call(page, "state()")["pins"] == [
            {"field": "solution/MatrixInstruction", "text": last["text"], "facet": "requested"}
        ]
        call(page, "expand('solution/MatrixInstruction', false)")
        assert any(entry["folded"] for entry in call(page, "entries('solution/MatrixInstruction')"))


@chromium
def test_chromium_a_malformed_typed_value_does_not_stop_the_page(configs):
    payload = page_payload([configs["9-element MI"]])
    page_text = render_space([configs["9-element MI"]], deflate=False)
    original = json_data(payload)
    assert original in page_text
    space = payload["spaces"][0]
    space["region"]["fields"]["solution/DepthU"]["values"][0] = {"v": 7}
    column = space["columns"]["solution/DepthU"]
    column["values"][0] = {"m": 5}
    with opened(page_text.replace(original, json_data(payload))) as (page, _):
        texts = {cell["text"] for cell in call(page, "entries('solution/DepthU')")}
        assert '{"m":5}' in texts and '{"v":7}' in texts


@chromium
def test_chromium_a_permutation_names_the_group_values_a_later_group_replaced(tmp_path):
    requires_generator()
    document = config_document(
        tmp_path, GEMM / "gfx12/bf16_gfx1250.yaml", "gfx1250", permutations=(0,)
    )
    with opened(render_space([document])) as (page, _):
        call(page, "select(0)")
        text = page.locator("#witness").inner_text()
        assert "SourceSwap replaced by a later group" in text


@chromium
def test_chromium_disabled_forks_show_no_permutation(tmp_path):
    requires_generator()
    document = config_document(tmp_path, GEMM / "gemm_ck_gfx942.yaml", "gfx942")
    with opened(render_space([document])) as (page, _):
        text = page.locator("#witness").inner_text()
        assert "ForkParameters is empty" in text and "custom kernels" in text
        assert call(page, "band()") == [] or all(
            cell["field"].startswith("target/") for cell in call(page, "band()")
        )


# The browser the page tests launch ------------------------------------------------------


def test_an_unset_browser_skips():
    with pytest.raises(pytest.skip.Exception):
        conftest.resolve(None)
    with pytest.raises(pytest.skip.Exception):
        conftest.resolve("")


def test_the_sentinel_asks_for_the_installed_browser(tmp_path):
    browser = tmp_path / "chrome"
    browser.write_text("")
    assert conftest.resolve("1", find=lambda: str(browser)) == str(browser)
    with pytest.raises(pytest.skip.Exception, match="installed no Chromium"):
        conftest.resolve("1", find=lambda: None)


def test_a_named_browser_is_used_or_fails_and_is_never_replaced(tmp_path):
    browser = tmp_path / "chrome"
    browser.write_text("")
    found = []
    assert conftest.resolve(str(browser), find=lambda: found.append(1)) == str(browser)
    with pytest.raises(pytest.fail.Exception, match="names no executable file"):
        conftest.resolve(str(tmp_path / "missing"), find=lambda: found.append(1) or "x")
    # Any value but the sentinel is a path, never a request for another browser.
    with pytest.raises(pytest.fail.Exception):
        conftest.resolve("yes", find=lambda: found.append(1) or "x")
    assert found == []


def test_without_playwright_the_browser_tests_skip(monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    monkeypatch.setenv(conftest.VARIABLE, "1")
    with pytest.raises(pytest.skip.Exception):
        conftest.chromium_executable()
    with pytest.raises(pytest.skip.Exception):
        conftest.installed()


def test_configuring_pytest_changes_no_environment(pytestconfig, monkeypatch):
    before = dict(os.environ)
    conftest.pytest_configure(pytestconfig)
    assert os.environ == before
    # The sentinel asks for a browser to be found. Configuring must not resolve it into a path.
    monkeypatch.setenv(conftest.VARIABLE, conftest.AUTOMATIC)
    before = dict(os.environ)
    conftest.pytest_configure(pytestconfig)
    assert os.environ == before
    assert Path(conftest.__file__).name == "conftest.py"


# Summaries keep attempts, witnesses, requests and bindings apart -----------------------


def test_summaries_count_attempts_witnesses_requests_and_bindings_apart(capsys, configs):
    code, out, _ = cli(
        capsys,
        "space",
        "light",
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--group",
        1,
        "--permutation",
        0,
    )
    assert code == 0 and out.startswith("permutation 0: indeterminate, ")
    asked = sum(1 for cell in reader.light(configs["MI"], 0)["fields"] if "requested" in cell)
    assert f"{asked} fields requested, 0 effective bindings" in out


def test_without_a_compiler_light_is_indeterminate_not_an_error(capsys, monkeypatch):
    requires_generator()
    from tensilelite.Kintsugi import logic_loader

    def missing(*args, **kwargs):
        raise FileNotFoundError("amdclang++ is not installed")

    monkeypatch.setattr(logic_loader, "validateToolchain", missing)
    code, out, err = cli(
        capsys,
        "space",
        "light",
        "--config",
        CONFIG,
        "--arch",
        "gfx942",
        "--permutation",
        0,
        "--json",
    )
    assert code == 0, err
    record = decode(out.encode())
    assert record["witness"]["state"] == "indeterminate" and record["witness"]["refused"] is None
    assert "amdclang++ is not installed" in record["witness"]["indeterminate"]
