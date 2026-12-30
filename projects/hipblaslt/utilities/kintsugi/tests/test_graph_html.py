# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests that the offline graph page is self-contained, escaped and repeatable.

Set KINTSUGI_CHROMIUM to a Chromium executable to also drive the page in a browser.
"""

import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from .. import structure
from ..cli import arguments, main
from ..graph import build_graph, build_graphs, read_logic
from ..graph_html import json_data, render_html
from ..logic_patch import unified_diff
from ..schema import SchemaError, decode, encode
from . import cases
from .cases import DIRECTIONAL, NON_DIRECTIONAL, edit
from .conftest import chromium_executable
from .test_graph import LOGIC_YAML, report_for, split, timed, untimed
from .test_structure import Scorer

FIXTURES = Path(__file__).parent / "fixtures"
HOSTILE = '</script><script>window.pwned=1</script><img src=x onerror="window.pwned=1">\u2028&'
SPLIT, MAPPING = DIRECTIONAL.name, NON_DIRECTIONAL.name


def embedded(page):
    data = re.search(r'<script type="application/json" id="graph-data">(.*?)</script>', page, re.S)
    return json.loads(data.group(1))


def mixed():
    """One run with a win, a loss, a runtime refusal, a predicted refusal and an illegal edit."""
    win = split(0, before=2, after=1, rows=128)
    loss = edit(
        0,
        parameter=NON_DIRECTIONAL,
        before=8,
        after=1,
        rows=128,
        solution_name=win["solution_name"],
    )
    refused = split(1, rows=1048576)
    refused["problem"].update(n=256)
    capped = split(2, rows=1048576)
    capped["problem"].update(n=512)
    illegal = edit(
        3,
        parameter=NON_DIRECTIONAL,
        before=8,
        after=1,
        legal=False,
        reject_reasons=["LDS size exceeds 64 KiB"],
    )
    waiting = split(4, rows=512)
    report = report_for(
        win,
        loss,
        refused,
        capped,
        illegal,
        waiting,
        selection=[f"0:{SPLIT}", f"0:{MAPPING}", f"1:{SPLIT}"],
    )
    timed(report, win, 90.0)
    timed(report, loss, 130.0)
    untimed(
        report,
        refused,
        "skipped",
        "HIPBLAS_STATUS_INVALID_VALUE: isAlgoSupported rejected the tuning",
    )
    return report


@pytest.mark.parametrize(
    "build, tiers",
    [
        (lambda monkeypatch, directory: build_graph(mixed()), {"runtime"}),
        (
            lambda monkeypatch, directory: both_tiers(monkeypatch, directory)[0],
            {"runtime", "compile_time"},
        ),
    ],
    ids=["a run", "both tiers"],
)
def test_page_is_self_contained_and_repeatable(monkeypatch, tmp_path, build, tiers):
    graph = build(monkeypatch, tmp_path)
    page = render_html(graph)
    assert page == render_html(build(monkeypatch, tmp_path)) == render_html([graph])
    assert page.lower().startswith("<!doctype html>")
    assert embedded(page) == [json.loads(encode(graph))]
    # Every edit reaches the page with its tier, which the tier control filters by.
    assert {item["tier"] for item in embedded(page)[0]["edits"]} == tiers
    assert set(re.findall(r"https?://[^\"' ]+", page)) == {"http://www.w3.org/2000/svg"}
    for pattern in (
        r"\bsrc\s*=",
        r"\bhref\s*=",
        r"url\(",
        r"@import",
        r"<link",
        r"<iframe",
        r"\bfetch\(",
        r"XMLHttpRequest",
        r"\bimport\(",
    ):
        assert not re.search(pattern, page), pattern
    assert page.count("<script") == 2 and page.count("<style") == 1
    policy = re.search(r'Content-Security-Policy" content="([^"]+)"', page).group(1)
    assert policy.startswith("default-src 'none'")
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        body = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S).group(1)
        digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        assert f"{directive} 'sha256-{digest}'" in policy
    assert '<svg id="canvas"' in page
    for control in ('id="tier"', 'id="evidence"', 'id="legend"', 'id="status"', 'id="inspect"'):
        assert control in page


def test_hostile_text_cannot_leave_the_data_block():
    report = report_for(
        edit(0, solution_name=HOSTILE, kernel_name=HOSTILE, reject_reasons=[HOSTILE], legal=False)
    )
    report["source"]["logic_file"] = HOSTILE
    graph = build_graph(report, title=HOSTILE)
    page = render_html(graph)
    assert page.count("<script") == 2 and page.count("</script>") == 2
    assert "<img" not in page and "window.pwned=1<" not in page
    data = re.search(r'id="graph-data">(.*?)</script>', page, re.S).group(1)
    assert not set("<>&\u2028\u2029") & set(data)
    assert "&lt;/script&gt;" in re.search(r"<title>(.*?)</title>", page, re.S).group(1)
    assert embedded(page)[0]["title"] == HOSTILE
    assert embedded(page)[0]["nodes"][1]["solution_name"] == HOSTILE
    risky = "<>&\u2028\u2029"
    assert json.loads(json_data([risky])) == [risky]
    assert not set(risky) & set(json_data([risky]))
    # A number JSON cannot spell is refused, never written as NaN.
    with pytest.raises(ValueError, match="not JSON compliant"):
        json_data([float("nan")])


def test_reject_what_is_not_a_graph():
    for value, message in (
        ([], "expected at least one optimization graph"),
        ({}, "expected a kintsugi.graph/2 graph"),
        ([dict(schema="kintsugi.report/1")], "expected a kintsugi.graph/2 graph"),
        (mixed(), "expected a kintsugi.graph/2 graph"),
    ):
        with pytest.raises(SchemaError, match=message):
            render_html(value)


def test_several_graphs_share_one_page():
    graphs = build_graphs([mixed(), report_for(edit(0))])
    page = render_html(graphs)
    assert len(embedded(page)) == 2 and "2 optimization graphs" in page


def save(path, report):
    from ..schema import report_digest

    report["report_sha256"] = report_digest(report)
    path.write_bytes(encode(report))
    return path


def test_visualize_writes_the_page_and_the_same_graph_as_json(tmp_path, capsys):
    source = save(tmp_path / "report.json", report_for(edit(0), edit(1, legal=False)))
    html, data, only = tmp_path / "graph.html", tmp_path / "graph.json", tmp_path / "only.json"
    options = ["visualize", "--report", str(source), "--output", str(html)]
    assert main([*options, "--graph-json", str(data), "--title", "Chosen title"]) == 0
    assert capsys.readouterr().out == ""
    assert (
        main(["graph", "--report", str(source), "--title", "Chosen title", "--output", str(only)])
        == 0
    )
    assert data.read_bytes() == only.read_bytes()
    assert embedded(html.read_text(encoding="utf-8")) == [decode(data.read_bytes())]
    assert decode(data.read_bytes())["title"] == "Chosen title"
    first = html.read_bytes()
    assert main([*options, "--graph-json", str(data), "--title", "Chosen title"]) == 0
    assert html.read_bytes() == first
    assert main([*options, "--graph-json", str(html)]) == 2
    assert main([*options, "--graph-json", str(source)]) == 2
    logic = tmp_path / "logic.yaml"
    logic.write_text(LOGIC_YAML)
    assert main([*options, "--logic", str(logic)]) == 2
    assert main([*options, "--logic", str(tmp_path / "missing.yaml")]) == 2


def test_page_bytes_do_not_depend_on_the_hash_seed(tmp_path):
    plan = report_for(split(0), edit(1), edit(2, legal=False, reject_reasons=["no room"]))
    source = save(tmp_path / "report.json", plan)
    pages = []
    for seed in ("13", "37"):
        html = tmp_path / f"{seed}.html"
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "kintsugi",
                "visualize",
                "--report",
                source,
                "--output",
                html,
            ],
            cwd=Path(__file__).parents[2],
            env=dict(os.environ, PYTHONHASHSEED=seed),
            capture_output=True,
            timeout=120,
        )
        assert process.returncode == 0, process.stderr
        pages.append(html.read_bytes())
    assert pages[0] == pages[1]


def test_quick_start_example_renders(tmp_path):
    html = tmp_path / "example.html"
    example = FIXTURES / "viz" / "example.json"
    assert main(["visualize", "--report", str(example), "--output", str(html)]) == 0
    graph = embedded(html.read_text(encoding="utf-8"))[0]
    assert graph["source"]["verifier"] == "fixture" and len(graph["edits"]) == 4


def _commands(text):
    """Parse each Kintsugi command line in copied text; the CLI parser fails on any it rejects."""
    found = []
    for line in text.splitlines():
        if line.startswith("PYTHONPATH="):
            tokens = shlex.split(line)
            assert tokens[1:4] == ["python3", "-m", "kintsugi"]
            found.append(arguments(tokens[4:]))
    return found


def both_tiers(monkeypatch, directory):
    """A measured run on the synthetic logic file, with its scored structure plan."""
    text = cases.logic_text()
    monkeypatch.setattr(cases, "LOGIC", text)
    path = directory / "logic.yaml"
    path.write_bytes(text)
    win = edit(0)
    report = report_for(win, edit(1, rows=32), edit(2, rows=4096, solution_index=0))
    timed(report, win, 90.0)
    report["environment"]["compute_units"] = 16  # the scorer models the logic file's 32, a mismatch
    plan = structure.score(cases.structure(text), Scorer())
    logic = read_logic(path)
    return build_graph(report, logic=logic, structure=plan, title="Both tiers"), logic["text"]


@pytest.mark.skipif(not os.getenv("KINTSUGI_CHROMIUM"), reason="optional browser test")
def test_chromium_offline(monkeypatch, tmp_path):
    executable = chromium_executable()
    from playwright.sync_api import sync_playwright

    report = mixed()
    report["candidates"][0]["edit"]["kernel_name"] = HOSTILE
    graph = build_graph(report, title="Mixed run " + HOSTILE)
    by_selector = {item["selector"]: item for item in graph["edits"]}
    shells = {command["id"]: command["shell"] for command in graph["runnable_commands"]}
    tiers, text = both_tiers(monkeypatch, tmp_path)
    tall = build_graph(report_for(*(edit(row, rows=16 * (row + 1)) for row in range(150))))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-gpu"])
        page = browser.new_page(offline=True, viewport=dict(width=1700, height=950))
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: (
                errors.append(message.text) if message.type in ("error", "warning") else None
            ),
        )
        page.on("request", lambda request: errors.append(request.url))
        page.on("dialog", lambda dialog: errors.append(dialog.message))
        page.set_content(render_html([graph, tiers, tall]))

        nodes, wires = page.locator("#nodes .node"), page.locator("#edges .edge")
        panel = page.locator("#inspect")
        box, head = page.locator("#editbox"), page.locator("#editbox > header")

        def node(identifier):
            return page.locator(f'#nodes .node[data-id="{identifier}"]')

        def press(group, name):
            page.locator(f"#{group}").get_by_role("button", name=name, exact=True).click()

        # The first report is a run, so every edit is a launch override.
        assert nodes.count() == len(graph["nodes"]) and wires.count() > 0
        for kind in (
            "problem",
            "solution",
            "parameter",
            "constraint",
            "derived",
            "edit",
            "outcome",
        ):
            assert page.locator(f"#nodes .t-{kind}").count() > 0, kind
        assert page.locator("#nodes .tier-compile_time.t-edit").count() == 0
        assert page.locator("#edges .e-blocked_by").count() == 4
        assert (
            page.locator("#counts").inner_text()
            == "6 of 6 edits: 2 measured, 1 analytical, 3 blocked"
        )
        legend = page.locator("#legend").inner_text()
        for word in (
            "RUNTIME",
            "no recompile",
            "COMPILE-TIME",
            "rebuild kernel",
            "ORACLE",
            "PREDICTED",
            "MEASURED",
            "UNMEASURED",
            "BLOCKED",
            "negative is faster",
            "Click a parameter or an edit",
        ):
            assert word in legend, word
        assert (
            page.locator("#structure").get_by_text("Split workspace cap stops 2 edits").count() == 1
        )
        assert page.evaluate("window.pwned") is None and page.locator("img").count() == 0

        # An edit names its evidence on the canvas as measured, predicted or blocked.
        win = by_selector[f"0:{SPLIT}"]
        row = node(win["node"])
        assert {"tier-runtime", "ev-measured", "s-win"} <= set(row.get_attribute("class").split())
        assert row.locator(".pill.measured").text_content().strip().endswith("MEASURED -10%")
        assert row.locator(".pill.analytical").text_content().strip() == "PREDICTED ≈+10%"
        assert row.locator(".badge").text_content().strip() == "RUNTIME"
        stopped = node(by_selector[f"2:{SPLIT}"]["node"])
        assert "ev-blocked" in stopped.get_attribute("class")
        assert stopped.locator(".pill.blocked").text_content().strip().endswith("BLOCKED")
        waiting = node(by_selector[f"4:{SPLIT}"]["node"])
        assert "ev-analytical" in waiting.get_attribute("class")
        assert waiting.locator(".pill.unmeasured").text_content().strip() == "UNMEASURED"
        # Left out of the queue is not blocked. The edit is legal and only waits.
        waiting.click()
        left = box.locator(".evidence .oracle").inner_text()
        assert "Passes every static guard, but is not queued. Queue policy:" in left
        assert "BLOCKED" not in left and "Not queued: " in waiting.locator("title").text_content()
        page.keyboard.press("Escape")
        assert "MEASURED" in row.get_attribute("aria-label")
        assert page.locator("#edges .e-outcome.p-measured").count() == 2
        assert page.locator("#edges .e-outcome.p-analytical").count() == 1

        # Selection lights a row-consistent neighborhood and opens the edit box.
        row.click()
        assert f"{SPLIT} 2 → 1" in panel.inner_text() and "Win" in panel.inner_text()
        assert "Signal above dispersion" in panel.inner_text()
        assert "selected" in row.get_attribute("class")
        for lit in (
            "problem:0",
            "solution:0",
            f"parameter:0:{SPLIT}",
            "outcome:win",
            "constraint:noise-floor",
        ):
            assert "dim" not in node(lit).get_attribute("class"), lit
        for dim in ("problem:1", "solution:1", f"parameter:0:{MAPPING}", "outcome:loss"):
            assert "dim" in node(dim).get_attribute("class"), dim
        assert page.locator("#edges .e-satisfies.lit").count() > 0
        assert head.inner_text().split() == ["Edit", "and", "test", "RUNTIME", "no", "recompile"]
        analytical, measured = box.locator(".evidence .analytical"), box.locator(
            ".evidence .measured"
        )
        assert "PREDICTED" in analytical.inner_text() and "≈ +10.0%" in analytical.inner_text()
        assert "not a measurement" in analytical.inner_text()
        assert "MEASURED" in measured.inner_text() and "-10.0% ± 0.00%" in measured.inner_text()
        assert "Passes every static guard" in box.locator(".evidence .oracle").inner_text()
        command = box.locator(".copy.command pre")
        assert command.inner_text() == shells[win["commands"]["preview"]]
        assert (
            box.get_by_role("button", name="Dry run (CPU)").get_attribute("aria-pressed") == "true"
        )
        box.get_by_role("button", name="Bench (GPU)").click()
        assert command.inner_text() == shells[win["commands"]["measure"]]
        assert _commands(command.inner_text())[0].bench == "hipblaslt-bench"
        box.get_by_role("button", name="Dry run (CPU)").click()
        spec = json.loads(box.locator(".copy pre").nth(1).inner_text())
        assert (
            spec["edits"][0] | dict(selector=f"0:{SPLIT}", to=1, planned_edit_id=win["id"])
            == spec["edits"][0]
        )
        assert spec["tier"] == "runtime" and spec["edits"][0]["tuning_overlay"] == {"gsu": 1}
        assert spec["edits"][0]["bench_override"] == ["--splitk", "1"]
        assert spec["edits"][0]["evidence"]["class"] == "measured"
        subgraph = json.loads(
            panel.locator(".copy", has_text="Agent context").locator("pre").inner_text()
        )
        assert subgraph["kind"] == "subgraph" and subgraph["focus"] == [win["node"]]
        assert {item["id"] for item in subgraph["nodes"]} >= {
            "problem:0",
            "solution:0",
            win["node"],
        }
        assert "problem:1" not in {item["id"] for item in subgraph["nodes"]}
        assert [item["id"] for item in subgraph["edits"]] == [win["id"]]
        assert "recorded benchmark launches" in panel.inner_text().lower()

        # Another value has no verdict yet, and the page says so instead of reusing one.
        box.get_by_label("Target value").fill("4")
        retargeted = _commands(command.inner_text())[0]
        assert (
            retargeted.target == [f"{SPLIT}=4"]
            and retargeted.edit == [f"0:{SPLIT}"]
            and retargeted.dry_run
        )
        assert "not planned" in box.inner_text().lower()
        assert "— not measured on GPU yet" in measured.inner_text()
        assert "— no forecast" in analytical.inner_text()
        assert (
            json.loads(box.locator(".copy pre").nth(1).inner_text())["edits"][0]["planned_edit_id"]
            is None
        )
        box.get_by_role("button", name="Add to batch").click()
        batch = page.locator("#batch")
        assert batch.is_visible() and page.locator("#batch-count").inner_text() == "1"

        # A batch of edits that need different targets becomes one command per target.
        page.get_by_role("button", name="Structure").click()
        page.locator("#structure").get_by_role("button", name="Add").first.click()
        node(by_selector[f"0:{MAPPING}"]["node"]).click()
        box.get_by_role("button", name="Add to batch").click()
        assert page.locator("#batch-count").inner_text() == "3"
        commands = _commands("\n".join(batch.locator(".copy pre").all_inner_texts()))
        assert len(commands) == 4
        previews = [item for item in commands if item.dry_run]
        assert sorted(sum((item.edit for item in previews), [])) == sorted(
            [f"0:{SPLIT}", f"0:{MAPPING}", f"4:{SPLIT}"]
        )
        assert sorted(item.target for item in previews) == [[], [f"{SPLIT}=4"]]
        assert all(item.bench == "hipblaslt-bench" for item in commands if not item.dry_run)
        assert page.locator("#nodes .node.picked").count() == 3
        batch.get_by_role("button", name="Clear batch").click()
        assert page.locator("#batch-count").inner_text() == "0"

        # A launch parameter opens the same box for any row of its kernel.
        node(f"parameter:0:{MAPPING}").click()
        assert "LAUNCH PARAMETER" in panel.inner_text() and "RUNTIME" in panel.inner_text()
        assert box.get_by_label("Exact row").input_value() == "0"
        assert _commands(command.inner_text())[0].edit == [f"0:{MAPPING}"]

        # Filters, search and focus change what is laid out.
        press("evidence", "Blocked")
        assert page.locator("#nodes .t-edit").count() == 3
        assert page.locator("#counts").inner_text() == "3 of 6 edits: 3 blocked"
        capped = by_selector[f"2:{SPLIT}"]
        node(capped["node"]).click()
        assert "4096 MiB" in panel.inner_text() and "computed from the plan" in panel.inner_text()
        assert "BLOCKED" in box.locator(".evidence .oracle").inner_text()
        panel.locator(".trace").get_by_role("button", name="Split workspace cap").click()
        assert "blocked here (2)" in panel.inner_text().lower()
        press("evidence", "Measured")
        assert page.locator("#nodes .t-edit").count() == 2
        assert page.locator("#nodes .t-edit.ev-measured").count() == 2
        press("evidence", "Analytical")
        assert page.locator("#nodes .t-edit").count() == 1
        press("evidence", "Unmeasured")
        assert page.locator("#nodes .t-edit").count() == 0
        press("evidence", "All")
        page.locator("#status").select_option("loss")
        assert page.locator("#nodes .t-edit").count() == 1
        page.locator("#status").select_option("all")
        page.locator("#family").select_option(MAPPING)
        assert page.locator("#nodes .t-edit").count() == 2
        page.locator("#family").select_option("all")
        press("tier", "Compile-time")
        assert page.locator("#nodes .t-edit").count() == 0
        press("tier", "Runtime")
        assert page.locator("#nodes .t-edit").count() == 6
        press("tier", "Both")
        page.locator("#search").fill("1048576x256")
        assert (
            page.locator("#nodes .t-edit").count() == 1
            and page.locator("#nodes .t-problem").count() == 1
        )
        page.locator("#search").fill("")
        node("problem:0").dblclick()
        assert page.locator("#focus").get_attribute("aria-pressed") == "true"
        assert (
            page.locator("#nodes .t-edit").count() == 2
            and page.locator("#nodes .t-problem").count() == 1
        )
        page.keyboard.press("Escape")
        assert page.locator("#nodes .node").count() == len(graph["nodes"])
        node("solution:0").click()
        assert "window.pwned=1" in panel.inner_text() and page.evaluate("window.pwned") is None

        # Hidden edge kinds appear on request; the camera moves without errors.
        before = wires.count()
        page.locator("#edge-menu summary").click()
        page.get_by_label("Satisfies guard").check()
        assert wires.count() > before
        page.locator("#edge-menu summary").click()
        for control in ("#fit", "#width", "#zoom-in", "#zoom-out"):
            page.locator(control).click()
        page.mouse.move(400, 400)
        page.mouse.wheel(0, 300)
        assert "translate" in page.locator("#scene").get_attribute("transform")

        # The second report has both tiers.
        page.locator("#run").select_option("1")
        both = {item["selector"]: item for item in tiers["edits"]}
        assert page.locator("#counts").inner_text() == (
            "9 of 9 edits: 1 measured, 4 analytical, 2 unmeasured, 2 blocked"
        )
        assert page.locator("#nodes .t-parameter.tier-runtime").count() == 4
        assert page.locator("#nodes .t-parameter.tier-compile_time").count() == 5
        assert page.locator("#nodes .t-edit.tier-runtime").count() == 3
        chips = page.locator("#nodes .t-edit.tier-compile_time")
        assert chips.count() == 6
        for kind, count in (("analytical", 2), ("unmeasured", 2), ("blocked", 2), ("measured", 0)):
            assert page.locator(f"#nodes .tier-compile_time.ev-{kind}").count() == count, kind
        assert page.locator("#nodes .tier-runtime.ev-measured").count() == 1
        narrow, wide = both["0/MIWaveTile=[1,2]"], both["0/MIWaveTile=[4,2]"]
        assert node(narrow["node"]).text_content().strip().startswith("[1,2] ≈-7.5%")
        assert node(wide["node"]).text_content().strip().startswith("⊘ [4,2]")
        assert "PREDICTED" in node(narrow["node"]).get_attribute("aria-label")
        assert "COMPILE-TIME" in node(narrow["node"]).get_attribute("aria-label")
        tile = node("parameter:0:MIWaveTile")
        assert tile.locator(".badge").text_content().strip() == "COMPILE"
        assert page.locator("#nodes .grouplabel").all_text_contents() == [
            "Launch parameters",
            "Tile and workgroup geometry",
            "Memory path",
            "Scheduling",
            "Launch arguments stored in the logic",
            "Launch parameters",
        ]
        # A node is exactly its box, so a click in its middle selects it.
        spot = node(f"parameter:0:{SPLIT}").bounding_box()
        assert 18 <= spot["height"] <= 28
        assert node(f"parameter:0:{SPLIT}").locator(".badge").text_content().strip() == "RUNTIME"
        table = page.locator("#structure table", has_text="Unmeasured").inner_text()
        assert "RUNTIME" in table and "COMPILE-TIME" in table
        assert "scorer 32 CUs, device 16 CUs" in page.locator("#structure").inner_text()

        # A structural parameter shows its value, legal domain and evidence, then how to test it.
        tile.click()
        assert "STRUCTURAL PARAMETER" in panel.inner_text()
        assert head.inner_text().split() == [
            "Edit",
            "and",
            "test",
            "COMPILE-TIME",
            "rebuild",
            "kernel",
        ]
        assert "1 legal value and 1 refused" in box.inner_text()
        values = box.locator(".domain button")
        assert values.all_inner_texts() == ["[2,2]", "[1,2]", "⊘ [4,2]"]
        assert values.nth(0).is_disabled() and "ev-analytical" in values.nth(1).get_attribute(
            "class"
        )
        assert "ev-blocked" in values.nth(2).get_attribute("class")
        assert box.get_by_label("Target value").input_value() == "[1,2]"
        oracle = box.locator(".evidence .oracle").inner_text()
        assert (
            "ORACLE" in oracle and "LDS 12,288 B of 65,536 B" in oracle and "new kernel" in oracle
        )
        assert "≈ -7.50%" in analytical.inner_text() and "formocast" in analytical.inner_text()
        assert "median of 2 of 2 rows: -20.0% to +5.00%" in analytical.inner_text()
        assert "assumed 32 compute units; the measured device has 16" in analytical.inner_text()
        assert "— not measured on GPU yet" in measured.inner_text()
        assert "needs the rebuilt library" in measured.inner_text()
        assert "VectorWidthA 2 → 1" in box.inner_text()
        steps = box.locator(".steps .copy pre").all_inner_texts()
        patch = _commands(steps[0])[0]
        assert (
            patch.command == "patch" and patch.solution == 0 and patch.set == ["MIWaveTile=[1,2]"]
        )
        assert (
            str(patch.diff) == "edit-0-MIWaveTile.patch"
            and str(patch.logic) == "fixtures/logic.yaml"
        )
        assert steps[1] == "git apply edit-0-MIWaveTile.patch"
        bench = steps[2].splitlines()
        assert len(bench) == 2 and all(
            line.endswith("--adaptive --use_gpu_timer") for line in bench
        )
        assert "-m 16 -n 64 -k 1024" in bench[0] and "-m 4096 -n 64 -k 1024" in bench[1]
        after = {key: pair[1] for key, pair in narrow["changes"].items()}
        expected = unified_diff("fixtures/logic.yaml", text.lines, text.patched(0, after)[1])
        assert box.locator(".copy.diff pre").inner_text() == expected
        assert page.evaluate("id => window.kintsugiGraph.diff(id)", narrow["node"]) == expected
        spec = json.loads(
            box.locator(".copy", has_text="Structural edit spec").locator("pre").inner_text()
        )
        assert (
            spec
            | dict(
                kind="structural_edit_spec",
                tier="compile_time",
                solution_index=0,
                parameter="MIWaveTile",
                to=[1, 2],
                status="legal",
                planned_edit_id=narrow["id"],
                kernel_changed=True,
                rebuild="kernel",
                patch_arguments=["--solution", "0", "--set", "MIWaveTile=[1,2]"],
            )
            == spec
        )
        assert spec["from"] == [2, 2] and spec["closure"] == {"VectorWidthA": [2, 1]}
        assert [row["exact_index"] for row in spec["rows"]] == [0, 2]
        assert spec["evidence"]["measured"]["status"] == "not_measured"
        assert "never" in spec["overlay"]

        # A refused value shows the generator's reason and offers no patch.
        values.nth(2).click()
        assert "BLOCKED" in box.locator(".evidence .oracle").inner_text()
        assert (
            "Kernel Uses 81920 > 65536 bytes of LDS"
            in box.locator(".evidence .oracle").inner_text()
        )
        assert "— no forecast" in analytical.inner_text()
        assert box.locator(".copy.diff").count() == 0
        assert "refuses this value" in box.inner_text()
        assert box.locator(".steps .copy").count() == 1
        assert (
            json.loads(
                box.locator(".copy", has_text="Structural edit spec").locator("pre").inner_text()
            )["status"]
            == "refused"
        )
        # A typed value that was not replayed gets the command that asks the generator.
        box.get_by_label("Target value").fill("[3,2]")
        assert "not replayed" in box.inner_text().lower()
        typed = _commands(box.locator(".steps .copy pre").first.inner_text())[0]
        assert typed.set == ["MIWaveTile=[3,2]"] and box.locator(".copy.diff").count() == 0
        assert box.locator(".steps .copy").count() == 3

        # A value on the canvas opens the same box, already on that value.
        flat = both["0/StaggerU=16"]
        node(flat["node"]).click()
        assert "CANDIDATE EDIT" in panel.inner_text() and "COMPILE-TIME" in panel.inner_text()
        assert box.get_by_label("Target value").input_value() == "16"
        assert "the kernel binary stays the same" in box.locator(".evidence .oracle").inner_text()
        assert "predicts no change at all" in analytical.inner_text()
        for lit in (
            "problem:0",
            "problem:2",
            "solution:0",
            "parameter:0:StaggerU",
            "outcome:untested",
        ):
            assert "dim" not in node(lit).get_attribute("class"), lit
        assert "dim" in node("problem:1").get_attribute("class")
        added = box.locator(".copy.diff pre").inner_text()
        assert "+  StaggerU: 16" in added and "-" + "  StaggerU" not in added

        # Tier and evidence filters apply to both kinds of edit.
        press("tier", "Runtime")
        assert (
            chips.count() == 0
            and page.locator("#nodes .t-parameter.tier-compile_time").count() == 0
        )
        assert page.locator("#nodes .t-edit.tier-runtime").count() == 3
        press("tier", "Compile-time")
        assert chips.count() == 6 and page.locator("#nodes .t-edit.tier-runtime").count() == 0
        assert page.locator("#nodes .t-parameter.tier-runtime").count() == 0
        press("evidence", "Blocked")
        assert (
            chips.count() == 2 and page.locator("#counts").inner_text() == "2 of 9 edits: 2 blocked"
        )
        press("evidence", "Analytical")
        assert chips.count() == 2
        press("evidence", "Measured")
        assert page.locator("#nodes .t-edit").count() == 0
        press("tier", "Both")
        assert page.locator("#nodes .t-edit").count() == 1
        press("evidence", "All")
        page.locator("#family").select_option("PrefetchGlobalRead")
        assert chips.count() == 2 and page.locator("#nodes .t-edit.tier-runtime").count() == 0
        page.locator("#family").select_option("all")
        page.get_by_role("button", name="Structure").click()
        page.locator("#structure table", has_text="Unmeasured").get_by_role("button", name="2").nth(
            1
        ).click()
        assert page.locator("#tier button[aria-pressed=true]").inner_text() == "Compile-time"
        assert chips.count() == 2

        steps = page.evaluate("id => window.kintsugiGraph.steps(id)", narrow["node"])
        assert [step["title"].split(" (")[0] for step in steps] == [
            "Check with TensileLite and write the patch",
            "Apply the patch to the checkout",
            "Time the kernel before and after the rebuild",
        ]
        api = page.evaluate("window.kintsugiGraph.compose(['0:%s'])[0].measure" % SPLIT)
        assert _commands(api)[0].edit == [f"0:{SPLIT}"]

        # A tall graph holds only the nodes near the view; guards and outcomes follow it.
        page.locator("#run").select_option("2")
        frame = page.locator("#canvas").bounding_box()

        def in_view(identifier):
            spot = node(identifier).bounding_box()
            return (
                spot is not None
                and frame["y"] <= spot["y"]
                and spot["y"] + spot["height"] <= frame["y"] + frame["height"]
            )

        side = [
            next(item["id"] for item in tall["nodes"] if item["type"] == kind)
            for kind in ("constraint", "outcome")
        ]
        held = page.evaluate("window.kintsugiGraph.drawn().length")
        assert page.evaluate("window.kintsugiGraph.visible().length") == len(tall["nodes"])
        assert 0 < held < len(tall["nodes"]) / 2 and nodes.count() == held
        assert in_view("problem:0") and node("problem:149").count() == 0
        assert all(map(in_view, side))
        page.mouse.move(400, 400)
        page.mouse.wheel(0, 4000)
        assert node("problem:0").count() == 0 and nodes.count() < len(tall["nodes"]) / 2
        assert all(map(in_view, side))
        page.evaluate("window.kintsugiGraph.select('problem:149')")
        assert in_view("problem:149") and all(map(in_view, side))
        assert "Exact row 149" in panel.inner_text()
        page.keyboard.press("Escape")
        page.locator("#fit").click()
        assert in_view("problem:0") and all(map(in_view, side))
        assert not errors, errors
        browser.close()
