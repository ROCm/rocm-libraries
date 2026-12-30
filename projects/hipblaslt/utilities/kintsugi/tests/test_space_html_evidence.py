# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The evidence, recipe, unbound and rule views of the offline page, in a real browser."""

import ast
import base64
import json
import os
from copy import deepcopy

import pytest
import yaml
from tensilelite.Kintsugi.space import evidence as records
from tensilelite.Kintsugi.space.schema import (
    pack_integers,
    row_index,
    row_key,
    slot_states,
    witness_ids,
)

from ..space import imports, origami
from ..space_html import render_space
from .space_cases import FIXTURE, GENERATOR, HOSTILE, activated, kintsugi, requires_generator
from .test_space_evidence import EXAMPLE, matching
from .test_space_html import call, opened
from .test_space_origami import Fake

pytestmark = pytest.mark.skipif(not os.getenv("KINTSUGI_CHROMIUM"), reason="optional browser test")

# The items the page lists for slot 0 from the oracle's queries, by style. Ten of the refused
# requests also have a released answer, which is an item of its own.
QUERY_STYLES = {"accepted": 1, "refused": 13, "normalized": 3, "indeterminate": 1, "released": 10}
SOLUTION = GENERATOR / "tensilelite" / "SolutionStructs" / "Solution.py"


def stored_witness(directory, **values):
    """The witness of the fixture's first kernel with ``values`` stored in its entry.

    A fresh generator process loads the edited file whole, and the identifier is computed
    here from the columns of that load. Neither the oracle nor the page takes part."""
    logic = yaml.safe_load(FIXTURE.read_bytes())
    logic["Solutions"][0].update(values)
    edited = directory / FIXTURE.name
    edited.write_text(yaml.safe_dump(logic), encoding="utf-8")
    section = activated(edited, directory)["witnesses"][0]
    assert slot_states(section)[0] == "accepted"
    return witness_ids(section)[0]


def rejection_line(function, message):
    """The line of the one ``reject`` call in ``function`` of Solution.py whose message holds
    ``message``. It is read from the generator's source, without the rule inventory."""
    tree = ast.parse(SOLUTION.read_text(encoding="utf-8"))
    lines = [
        site.lineno
        for definition in ast.walk(tree)
        if isinstance(definition, ast.FunctionDef) and definition.name == function
        for site in ast.walk(definition)
        if isinstance(site, ast.Call)
        and getattr(site.func, "id", getattr(site.func, "attr", None)) == "reject"
        and any(
            isinstance(part, ast.Constant) and isinstance(part.value, str) and message in part.value
            for part in ast.walk(site)
        )
    ]
    (line,) = lines
    return line


def widened(document, report):
    """The report's twin with a third exact row of slot 0, and a launch move on that row."""
    space = matching(document, report)
    section = space["witnesses"][0]
    index = row_index(section)
    keys = [row_key(index, row) for row in range(len(index["slot"]))] + [[1024, 1024, 1, 1024]]
    packed = lambda numbers: base64.b64encode(pack_integers(numbers)).decode()  # noqa: E731
    section["rows"].update(
        count=3,
        sizes=[packed(column) for column in zip(*keys)],
        slot=packed([*index["slot"], 0]),
    )
    witness = section["ids"][0]
    move = records.move(witness, 0, {"launch/GlobalSplitU": 4}, "launch", result=witness, row=2)
    third = records.record(
        move,
        "move",
        {"state": "accepted", "realization": ["launch_override"]},
        producer={"name": "test"},
        source_digest=None,
    )
    return records.attach(imports.import_all(space, reports=[(report, None)]), [third])


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """Pages of evidence that binds, of the oracle's own queries and of a three-row file, then the
    document behind the second page."""
    requires_generator()
    from tensilelite.Kintsugi.space.copies import consumed_records
    from tensilelite.Kintsugi.tests.space_cases import oracle_queries

    directory = tmp_path_factory.mktemp("evidence-page")
    document = activated(FIXTURE, directory)
    report = json.loads(EXAMPLE.read_bytes())
    plan = directory / "structure.json"
    result = kintsugi("structure", "--logic", FIXTURE, "--no-forecast", "--output", plan)
    assert result.returncode == 0, result.stderr.decode()
    structure = json.loads(plan.read_bytes())
    bound = imports.import_all(document, structures=[(structure, None)])
    # The report names a synthetic file, so it is bound to a twin of the fixture's section.
    twin = imports.import_all(matching(document, report), reports=[(report, None)])
    pairs = [origami.Pair(0, 1, 0), origami.Pair(1, 0, 1)]
    every = {
        name.partition("/")[2]
        for name in origami.changed_fields(origami.Effective(bound), origami.Pair(0, 1))
    }
    forecasts, _ = origami.score(bound, pairs[:1], native=Fake(every, times=(80.0, 80.0)))
    blind, _ = origami.score(bound, pairs[1:], native=Fake())
    table = origami.Effective(bound)
    _, keys = records.slot_row_keys(bound["witnesses"][0])
    reads = origami.model_reads(table.values(0), origami._shape(table, 0, keys), "gfx942")
    model = origami.reads_record(bound, reads, producer="mirror")
    consumed = consumed_records(bound, FIXTURE)
    bound = records.attach(bound, [*forecasts, *blind, model, *consumed])
    hostile = records.record(
        {"kind": "unbound"},
        "unbound",
        {"reason": HOSTILE, "fact": {"param": HOSTILE, "to": 1}},
        producer={"name": "test"},
        source_digest=None,
    )
    loose = records.attach(imports.import_all(document, reports=[(report, None)]), [hostile])
    asked = dict(records.strip_evidence(bound), queries=oracle_queries())
    # The tests read their expected values from this copy, which no renderer is given.
    kept = deepcopy(asked)
    return (
        render_space([bound, loose, twin]),
        render_space(asked),
        render_space(widened(document, report)),
        kept,
    )


def test_chromium_shows_moves_forecasts_and_recipes_of_the_selected_kernel(pages):
    with opened(pages[0]) as (page, errors):
        assert page.locator("#rules").is_hidden()  # the rule overlay is off by default
        call(page, "select(0, 0)")
        found = call(page, "evidence()")
        assert found["unbound"] == 0 and found["model"]["producer"] == "mirror"
        styles = {move["style"] for move in found["moves"]}
        assert styles == {"accepted", "refused", "released"}
        # Only a certified move has a recipe; a refusal has none.
        for move in found["moves"]:
            assert move["recipe"] == (move["style"] in ("accepted", "released")), move
        # The first forecasts compare stored kernels. The plan ran with --no-forecast, so the
        # comparison of each planned move was not asked of a scorer.
        stored = [item for item in found["forecasts"] if item["subject"]["trial"]["witness"]]
        texts = sorted(forecast["text"] for forecast in stored)
        assert texts == ["model cannot see this change", "tie"]
        planned = [item for item in found["forecasts"] if not item["subject"]["trial"]["witness"]]
        assert planned and {item["text"] for item in planned} == {"not asked"}
        assert all(item["subject"]["trial"]["move"] for item in planned)
        text = page.locator("#evidence").inner_text()
        assert "Evidence & prediction" in text and "tie" in text and "80.0 µs" in text
        # A row shows the comparisons on that row; the kernel alone shows all of them.
        assert "model cannot see this change" not in text
        call(page, "select(0)")
        assert "model cannot see this change" in page.locator("#evidence").inner_text()
        assert "legal" in page.locator("#witness").inner_text()
        index = next(i for i, move in enumerate(found["moves"]) if move["style"] == "accepted")
        recipe = call(page, f"chooseMove({index})")
        assert "--solution 0" in recipe and "--set " in recipe
        assert "python3 -m kintsugi patch" in recipe and "git apply --check" in recipe
        assert "rebuild" in recipe
        refused = next(i for i, move in enumerate(found["moves"]) if move["style"] == "refused")
        text = call(page, f"chooseMove({refused})")
        assert "No recipe: a refused request applies nothing." in text and "--set" not in text
        marks = dict(call(page, "marks()"))
        assert "M" in marks["derived/MacroTile0"]
        # A consumed read is a fill of the field's label, not a glyph added to its text.
        assert "C" in marks["solution/DepthU"]
        label = page.locator(".field[data-field='solution/DepthU'] .label")
        assert "consumed" in label.get_attribute("class")
        assert label.evaluate("(node) => getComputedStyle(node, '::after').content") == "none"
        fill = label.evaluate("(node) => getComputedStyle(node).backgroundColor")
        assert fill not in ("rgba(0, 0, 0, 0)", "transparent")
        assert errors == []


def test_chromium_copy_reports_whether_the_clipboard_took_it(pages):
    with opened(pages[0]) as (page, errors):
        call(page, "select(0)")
        found = call(page, "evidence()")
        index = next(i for i, move in enumerate(found["moves"]) if move["style"] == "accepted")
        call(page, f"chooseMove({index})")
        # An offline page may have no clipboard at all, and then the copy says it failed.
        cases = [(None, "failed", "Copy failed"), (True, "copied", "Copied.")]
        cases.append((False, "failed", "Copy failed"))
        for works, state, note in cases:
            page.evaluate(
                """(works) => {
                  window.taken = null;
                  const clipboard = works === null ? undefined : {
                    writeText: (text) => works
                      ? ((window.taken = text), Promise.resolve())
                      : Promise.reject(new Error("denied")),
                  };
                  Object.defineProperty(navigator, "clipboard", { value: clipboard, configurable: true });
                }""",
                works,
            )
            page.locator("#recipe button.copy").first.click()
            page.wait_for_function(f"window.kintsugiSpace.copyState() === '{state}'")
            assert note in page.locator("#copy-state").inner_text()
            assert call(page, "copied()").startswith("--solution 0")
            if works:
                assert page.evaluate("window.taken").startswith("--solution 0")
        assert errors == []


def test_chromium_choosing_a_move_bends_the_lit_path(pages, tmp_path):
    # The one fixed move stores its request and nothing else, so it leads to the witness of
    # the file with that value stored. The oracle's record and the page must both name it.
    reached = stored_witness(tmp_path, NumLoadsCoalescedA=2)
    assert reached != pages[3]["witnesses"][0]["ids"][0]
    (fixed,) = [
        move
        for query in pages[3]["queries"]
        for move in query.get("moves", ())
        if move["mode"] == "fixed"
    ]
    assert fixed["patch"] == [{"op": "set", "key": "NumLoadsCoalescedA", "value": 2}]
    assert fixed["result"] == reached
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        accepted = next(i for i, move in enumerate(moves) if move["style"] == "accepted")
        call(page, f"chooseMove({accepted})")
        bend = call(page, "bend()")
        assert bend["mode"] == "fixed" and bend["result"] == reached
        # No kernel of the file binds NumLoadsCoalescedA = 2, so the lit cell is marked instead.
        assert bend["cells"] == [
            {
                "field": "solution/NumLoadsCoalescedA",
                "before": "1",
                "after": "2",
                "drawn": False,
                "marked": True,
            }
        ]
        witness = page.locator("#witness").inner_text()
        assert "NumLoadsCoalescedA 1 → 2" in witness and reached in witness
        # A released move draws its companions too, from the oracle's own closure.
        released = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        call(page, f"chooseMove({released})")
        bend = call(page, "bend()")
        fields = {cell["field"]: cell for cell in bend["cells"]}
        assert bend["mode"] == "released"
        assert {"solution/VectorWidthA", "solution/StoreVectorWidth"} <= set(fields)
        assert fields["solution/VectorWidthA"]["after"] == "2"
        # Slot 1 binds VectorWidthA = 2, so that value has its own cell to bend to.
        assert fields["solution/VectorWidthA"]["drawn"] is True
        # A refused request bends nothing.
        refused = next(i for i, move in enumerate(moves) if move["style"] == "refused")
        call(page, f"chooseMove({refused})")
        assert call(page, "bend()") is None
        call(page, f"chooseMove({refused})")  # choosing it again lets it go
        assert call(page, "bend()") is None and page.locator("#recipe").count() == 0
        assert errors == []


def test_chromium_move_rows_answer_the_keyboard(pages):
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        rows = page.locator("#evidence .move")
        assert rows.first.get_attribute("role") == "button"
        assert rows.first.get_attribute("tabindex") == "0"
        rows.nth(1).focus()
        page.keyboard.press("Enter")
        assert page.locator("#evidence .move.chosen").count() == 1
        chosen = page.locator("#evidence .move.chosen")
        assert chosen.get_attribute("aria-pressed") == "true"
        assert chosen.get_attribute("data-index") == "1"
        page.keyboard.press(" ")
        assert page.locator("#evidence .move.chosen").count() == 0
        assert errors == []


def test_chromium_measurements_sit_on_their_comparison(pages):
    with opened(pages[0]) as (page, errors):
        call(page, "open(2)")
        call(page, "select(0, 0)")
        found = call(page, "evidence()")
        assert sorted(item["text"] for item in found["measurements"]) == [
            "+8.00% (loss) · preview, not a measurement",
            "-8.00% (win) · preview, not a measurement",
        ]
        # Fixture timings are previews. No run happened, so nothing is said about runtime.
        assert found["runtime"] == []
        assert {move["style"] for move in found["moves"]} == {"accepted"}
        assert all(move["row"] == 0 for move in found["moves"])
        text = page.locator("#evidence").inner_text()
        assert "preview" in text and "100.0 µs → 92.0 µs" in text
        call(page, "select(1, 1)")
        found = call(page, "evidence()")
        assert {move["style"] for move in found["moves"]} == {"accepted", "refused"}
        assert errors == []


def test_chromium_a_selected_row_keeps_only_its_own_launch_moves(pages):
    with opened(pages[2]) as (page, errors):
        call(page, "select(0)")
        rows = sorted(move["row"] for move in call(page, "evidence()")["moves"])
        assert rows == [0, 0, 2]
        call(page, "select(0, 0)")
        assert sorted(move["row"] for move in call(page, "evidence()")["moves"]) == [0, 0]
        call(page, "select(0, 2)")
        (only,) = call(page, "evidence()")["moves"]
        assert only["row"] == 2 and only["pins"] == {"launch/GlobalSplitU": 4}
        assert "row 2" in page.locator("#evidence .move").inner_text()
        assert errors == []


def test_chromium_lists_unbound_facts_as_text(pages):
    with opened(pages[0]) as (page, errors):
        assert page.locator("#unbound").is_hidden()
        call(page, "open(1)")
        assert page.locator("#unbound").is_visible()
        assert "8 unbound facts" in page.locator("#unbound-head").inner_text()
        page.locator("#unbound summary").click()
        text = page.locator("#unbound-list").inner_text()
        assert "no witness section holds this logic file" in text and "GlobalSplitU 2 → 1" in text
        assert "window.pwned=1" in text  # shown as text, never run
        assert page.evaluate("window.pwned") is None
        call(page, "select(0)")
        assert call(page, "evidence()")["moves"] == []
        assert "none asked in this page" in page.locator("#witness").inner_text()
        assert errors == []


def test_chromium_rule_overlay_explains_a_field_and_a_refusal(pages):
    with opened(pages[0]) as (page, errors):
        call(page, "select(0, 0)")
        assert call(page, "overlay(false)") is None
        call(page, "overlay(true)")
        text = call(page, "focusField('solution/DepthU')")
        assert "Rules naming DepthU" in text and "SolutionStructs/Solution.py" in text
        assert call(page, "related()")
        found = call(page, "evidence()")
        lds = next(
            move["id"]
            for move in found["moves"]
            if move["style"] == "refused" and "bytes of LDS" in " ".join(move["reasons"])
        )
        why = call(page, f"focusRecord('{lds}')")
        # A saved plan keeps only the text, so its rules are a labelled message match.
        assert why.startswith("Why refused") and "Matched by message text: a hint" in why
        text = call(page, "focusField('mi/MIWaveTile')")
        assert "changing MIWaveTile changed:" in text and "MacroTile0" in text
        page.locator("#overlay").uncheck()
        assert page.locator("#rules").is_hidden() and call(page, "related()") == []
        assert errors == []


def test_chromium_draws_the_oracle_queries_without_any_evidence(pages):
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        found = call(page, "evidence()")
        assert found["records"] == 0
        styles = {}
        for move in found["moves"]:
            styles[move["style"]] = styles.get(move["style"], 0) + 1
        assert styles == QUERY_STYLES
        assert all(move["query"] for move in found["moves"])
        for style, count in QUERY_STYLES.items():
            assert page.locator(f"#evidence .move.{style}").count() == count
        witness = page.locator("#witness").inner_text()
        assert "1 legal, 13 refused, 3 normalized, 1 indeterminate, 10 released" in witness
        # Only the accepted request and the released companions are certified moves.
        for move in found["moves"]:
            assert move["recipe"] == (move["style"] in ("accepted", "released")), move
        index = next(i for i, move in enumerate(found["moves"]) if move["style"] == "accepted")
        recipe = call(page, f"chooseMove({index})")
        assert "--solution 0" in recipe and "--set NumLoadsCoalescedA=2" in recipe
        released = next(
            i
            for i, move in enumerate(found["moves"])
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        recipe = call(page, f"chooseMove({released})")
        assert "--set MIWaveTile=[2,8]" in recipe and "--set VectorWidthA=2" in recipe
        for style, note in (
            ("normalized", "normalized this request to another value"),
            ("indeterminate", "reached no decision"),
            ("refused", "a refused request applies nothing"),
        ):
            index = next(i for i, move in enumerate(found["moves"]) if move["style"] == style)
            assert note in call(page, f"chooseMove({index})")
        assert errors == []


def test_chromium_explains_a_refusal_by_its_recorded_call_site(pages):
    # The generator refuses a kernel for its LDS use at one call. Its line is read from the
    # source, and the oracle's record, the catalog and the page must all name it.
    line = rejection_line("depthUIteration", "bytes of LDS")
    (recorded,) = [
        rule
        for query in pages[3]["queries"]
        if query.get("request") == {"solution/PrefetchGlobalRead": 3}
        for reason in query["rules"]
        for rule in reason["rules"]
    ]
    (listed,) = [rule for rule in pages[3]["catalog"]["rules"] if rule["id"] == recorded["id"]]
    for rule in (recorded, listed):
        assert (rule["module"], rule["function"], rule["line"]) == (
            "SolutionStructs/Solution.py",
            "depthUIteration",
            line,
        )
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        call(page, "overlay(true)")
        lds = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "refused" and move["pins"] == {"solution/PrefetchGlobalRead": 3}
        )
        call(page, f"chooseMove({lds})")
        why = page.locator("#rules").inner_text()
        assert why.startswith("Why refused: PrefetchGlobalRead = 3")
        assert "recorded reject() call site" in why and "a hint" not in why
        assert f"SolutionStructs/Solution.py:{line} depthUIteration" in why
        # No rule recorded and none invented.
        empty = next(i for i, move in enumerate(moves) if move["style"] == "indeterminate")
        call(page, f"chooseMove({empty})")
        assert page.locator("#rules").inner_text().startswith("Why indeterminate")
        assert "recorded no rule" in page.locator("#rules").inner_text()
        assert errors == []


# Visual checks of what a reader must be able to read and click, measured in the rendered
# page, not in the payload.

# The relative luminance and contrast ratio of WCAG 2, where normal text needs 4.5:1.
CONTRAST = """
(colors) => {
  const lum = ([r, g, b]) => {
    const linear = (c) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  };
  const [a, b] = colors.map(lum).sort((x, y) => y - x);
  return (a + 0.05) / (b + 0.05);
}
"""

# The best text contrast inside a box of the stroke layer. The ground is the commonest color
# and the glyph is the pixel farthest from it. The edge of the shard is kept out of the sample.
INK = """
(box) => {
  const path = document.getElementById("path");
  const scale = path.width / path.clientWidth;
  const copy = document.createElement("canvas");
  copy.width = path.width;
  copy.height = path.height;
  const reading = copy.getContext("2d", { willReadFrequently: true });
  reading.drawImage(path, 0, 0);
  const x = Math.round((box.left + 5) * scale);
  const y = Math.round((box.top + 4) * scale);
  const w = Math.round(box.width * 0.6 * scale);
  const h = Math.round((box.height - 8) * scale);
  const data = reading.getImageData(x, y, w, h).data;
  const lum = (r, g, b) => {
    const linear = (c) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  };
  const seen = new Map();
  let opaque = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] === 255) opaque++;
    const key = data[i] + "," + data[i + 1] + "," + data[i + 2];
    seen.set(key, (seen.get(key) || 0) + 1);
  }
  const ground = [...seen.entries()].sort((p, q) => q[1] - p[1])[0][0].split(",").map(Number);
  const back = lum(...ground);
  let best = 1;
  for (let i = 0; i < data.length; i += 4) {
    const own = lum(data[i], data[i + 1], data[i + 2]);
    best = Math.max(best, (Math.max(own, back) + 0.05) / (Math.min(own, back) + 0.05));
  }
  return { best, opaque: opaque / (data.length / 4) };
}
"""


# The best text contrast in a box (stage CSS pixels) of one canvas, against its commonest color.
SAMPLE = """
([id, box]) => {
  const canvas = document.getElementById(id);
  const scale = canvas.width / canvas.clientWidth;
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  const reading = copy.getContext("2d", { willReadFrequently: true });
  reading.drawImage(canvas, 0, 0);
  const data = reading.getImageData(
    Math.round(box.left * scale), Math.round(box.top * scale),
    Math.round(box.width * scale), Math.round(box.height * scale)).data;
  const lum = (r, g, b) => {
    const linear = (c) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  };
  const seen = new Map();
  for (let i = 0; i < data.length; i += 4) {
    const key = data[i] + "," + data[i + 1] + "," + data[i + 2];
    seen.set(key, (seen.get(key) || 0) + 1);
  }
  const back = lum(...[...seen.entries()].sort((p, q) => q[1] - p[1])[0][0].split(",").map(Number));
  let best = 1;
  for (let i = 0; i < data.length; i += 4) {
    const own = lum(data[i], data[i + 1], data[i + 2]);
    best = Math.max(best, (Math.max(own, back) + 0.05) / (Math.min(own, back) + 0.05));
  }
  return best;
}
"""


# The runs of lit and dark pixels along one row of the base canvas, across a cell's width
# (inset 8 px at each end). A dashed edge has several of each, a solid one a single lit run.
EDGE = """
(box) => {
  const canvas = document.getElementById("base");
  const scale = canvas.width / canvas.clientWidth;
  const reading = canvas.getContext("2d", { willReadFrequently: true });
  const left = Math.round((box.left + 8) * scale);
  const width = Math.round((box.width - 16) * scale);
  const data = reading.getImageData(left, Math.floor(box.top * scale), width, 1).data;
  let on = 0, off = 0, last = null;
  for (let i = 0; i < data.length; i += 4) {
    const lit = Math.max(data[i], data[i + 1], data[i + 2]) > 40;
    if (lit !== last) {
      if (lit) on++;
      else off++;
      last = lit;
    }
  }
  return { on, off };
}
"""


def rgb(text):
    return [int(float(part)) for part in text[text.index("(") + 1 : text.index(")")].split(",")[:3]]


@pytest.mark.parametrize("width, height", [(1536, 960), (1680, 1050)])
def test_chromium_a_filtered_field_row_stays_clickable_with_rules_open(pages, width, height):
    with opened(pages[1], width=width, height=height) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        assert call(page, "overlay(true)")
        refused = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "refused" and move["mode"] != "slice cell"
        )
        call(page, f"chooseMove({refused})")
        assert page.locator("#rules").is_visible()
        page.locator("#field-search").fill("InterleaveAlpha")
        rows = page.locator("#field-list .field:not([hidden])")
        assert rows.count() >= 1
        # The list keeps room for its sticky heading and at least three rows.
        room = page.evaluate(
            """() => {
              const list = document.getElementById("field-list");
              // The heading on screen. A lane whose fields the search hides hides its heading.
              const head = [...list.querySelectorAll(".lane-head")].find((node) => node.offsetHeight);
              const row = list.querySelector(".field:not([hidden])");
              return { list: list.clientHeight, head: head ? head.offsetHeight : 0, row: row.offsetHeight };
            }"""
        )
        assert room["list"] >= room["head"] + 3 * room["row"], room
        row = rows.first
        # Playwright refuses a real click while the sticky heading or a panel covers the row.
        row.click(timeout=5000)
        assert "focus" in row.get_attribute("class")
        assert errors == []


@pytest.mark.parametrize("width, height, least", [(1408, 900, 0.55), (1240, 800, 0.42)])
def test_chromium_fit_keeps_labels_at_widths_the_old_viewer_labelled(pages, width, height, least):
    """Fit keeps labels at both widths, as DOM labels from scale 0.55 and on the canvas at 0.42."""
    with opened(pages[1], width=width, height=height) as (page, errors):
        call(page, "select(0)")
        page.locator("#fit").click()
        page.wait_for_timeout(100)
        scale = call(page, "state()")["scale"]
        assert scale >= least, scale
        if least == 0.55:
            # Above 0.55 the selected kernel's values are DOM labels, and they are drawn.
            assert page.locator("#lit .cell.lit:not([hidden])").count() > 20
        assert errors == []


@pytest.mark.parametrize("width, height", [(1408, 900), (1240, 800)])
def test_chromium_fit_exposes_a_chosen_move_as_text_at_either_width(pages, width, height):
    """At Fit, every change of a chosen move is text. The inspector names it at any zoom, and so
    does the aria-label of each lit DOM cell it changes, wherever the proposed value is drawn.
    Below the DOM zoom there are no DOM cells, and the inspector still names every change."""
    with opened(pages[1], width=width, height=height) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        released = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        call(page, f"chooseMove({released})")
        page.locator("#fit").click()
        page.wait_for_timeout(100)
        scale = call(page, "state()")["scale"]
        changes = call(page, "bend()")["cells"]
        witness = page.locator("#witness").inner_text()
        for moved in changes:
            name = moved["field"].split("/")[1]
            assert f"{name} {moved['before']} → {moved['after']}" in witness, moved
        cells = page.locator("#lit .cell.lit:not([hidden])")
        if scale < 0.55:
            assert cells.count() == 0, scale
        else:
            proposed = {moved["field"]: moved["after"] for moved in changes}
            labelled = 0
            for index in range(cells.count()):
                cell = cells.nth(index)
                field = cell.get_attribute("data-field")
                label = cell.get_attribute("aria-label")
                assert label.startswith(field + " = "), label
                if field in proposed:
                    assert label.endswith(", the move proposes " + proposed[field]), label
                    labelled += 1
            # Some of them have their own destination cell, so the lit cell shows no arrow.
            assert labelled >= 1
            drawn = {box["field"] for box in call(page, "destinations()")}
            assert any(
                cells.nth(i).get_attribute("data-field") in drawn for i in range(cells.count())
            )
        assert errors == []


def test_chromium_the_exact_row_list_steps_with_the_arrow_keys(pages):
    with opened(pages[2]) as (page, errors):
        call(page, "select(0)")
        rows = [
            int(row)
            for row in page.locator("#row-items .item").evaluate_all(
                "(items) => items.map((item) => item.dataset.row)"
            )
        ]
        assert len(rows) >= 2 and call(page, "state()")["row"] == -1
        page.locator("#row-list").focus()
        page.keyboard.press("ArrowDown")  # the first press selects the first row
        assert call(page, "state()")["row"] == rows[0]
        page.keyboard.press("ArrowDown")
        assert call(page, "state()")["row"] == rows[1]
        page.keyboard.press("ArrowUp")
        assert call(page, "state()")["row"] == rows[0]
        page.keyboard.press("ArrowUp")  # held at the first row, on the same kernel
        assert call(page, "state()")["row"] == rows[0] and call(page, "state()")["slot"] == 0
        assert page.locator("#row-items .item[aria-selected='true']").count() == 1
        assert errors == []


def test_chromium_the_proposed_value_of_a_move_is_readable(pages):
    """A move's destination is drawn above its fill in ink of at least 4.5:1, as a shard."""
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        released = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        call(page, f"chooseMove({released})")
        call(page, "zoomTo(1)")
        call(page, "reveal('solution/VectorWidthA')")
        page.wait_for_timeout(100)
        (box,) = [d for d in call(page, "destinations()") if d["field"] == "solution/VectorWidthA"]
        found = page.evaluate(INK, box)
        # The value is set above an opaque fill, so nothing beneath tints it.
        assert found["opaque"] == 1, found
        assert found["best"] >= 4.5, found
        # The digits alone, right of the arrow, so the arrow cannot stand in for a missing value.
        digits = dict(
            box, left=box["left"] + 19, top=box["top"] + 4, width=8, height=box["height"] - 8
        )
        assert page.evaluate(SAMPLE, ["path", digits]) >= 4.5
        # A destination no cell shows is written on the lit cell, above everything, readable.
        accepted = next(i for i, move in enumerate(moves) if move["style"] == "accepted")
        call(page, f"chooseMove({accepted})")
        call(page, "reveal('solution/NumLoadsCoalescedA')")
        page.wait_for_timeout(100)
        cell = page.locator("#lit .cell.lit.moving:not([hidden])")
        assert cell.count() == 1 and cell.locator(".to").inner_text() == "→ 2"
        ink = cell.locator(".to").evaluate("(node) => getComputedStyle(node).color")
        ground = cell.evaluate("(node) => getComputedStyle(node).backgroundColor")
        assert page.evaluate(CONTRAST, [rgb(ink), rgb(ground)]) >= 4.5
        # The DOM layer lies above the stroke layer. The proposed value is on screen, not clipped.
        shown = cell.locator(".to").bounding_box()
        stage = page.locator("#stage").bounding_box()
        assert cell.locator(".to").is_visible() and shown["width"] > 10
        assert (
            stage["x"] <= shown["x"] and shown["x"] + shown["width"] <= stage["x"] + stage["width"]
        )
        assert errors == []


GROUND = """
() => {
  const canvas = document.getElementById("base");
  const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
  let black = 0, near = 0;
  for (let i = 0; i < data.length; i += 4) {
    const most = Math.max(data[i], data[i + 1], data[i + 2]);
    if (most === 0) black++;
    else if (most <= 12) near++;
  }
  const total = data.length / 4;
  // Every rule of every sheet, so a media query for another look cannot hide in one.
  const media = [];
  const walk = (rules) => {
    for (const rule of rules) {
      if (rule.media) media.push(rule.media.mediaText);
      if (rule.cssRules) walk(rule.cssRules);
    }
  };
  for (const sheet of document.styleSheets) walk(sheet.cssRules);
  return { black: black / total, near: near / total, media };
}
"""


@pytest.mark.parametrize("scheme", ["dark", "light", "no-preference"])
def test_chromium_the_page_has_one_look_on_a_plain_black_ground(pages, scheme):
    """Whatever the browser prefers, the page has a black ground, no grain and no theme."""
    with opened(pages[1]) as (page, errors):
        page.emulate_media(color_scheme=scheme)
        call(page, "select(0)")
        page.locator("#fit").click()
        page.wait_for_timeout(100)
        for name in ("body", "#bar", "#strip", "#kernels", "#stage", "#inspector", "#legend"):
            ground = page.locator(name).evaluate("(node) => getComputedStyle(node).backgroundColor")
            assert rgb(ground) == [0, 0, 0], (name, ground)
        found = page.evaluate(GROUND)
        # The canvas ground is exactly black, with no grain, no warm light and no vignette at the
        # edges. What is near black but not black is only the anti-aliased edge of type and seams.
        assert found["black"] > 0.7, found
        assert found["near"] < 0.05, found
        assert not any("color-scheme" in text for text in found["media"]), found
        assert errors == []


# A chosen move is drawn against the cells on screen. Every change of view rebuilds those
# cells, so the proposals must follow them, or a label lands on (and a click pins) another
# field's value.

# The stage box of the cell that shows ``text`` in ``field``'s column, or null.
CELL = "([field, text]) => window.kintsugiSpace.cellBox(field, text)"


def proposals_on_their_cells(page):
    """Each destination box equals its own cell's box; each inline proposal sits on its lit cell."""
    destinations = call(page, "destinations()")
    for box in destinations:
        cell = page.evaluate(CELL, [box["field"], box["after"]])
        assert cell is not None, box
        for key in ("left", "top", "width", "height"):
            assert abs(cell[key] - box[key]) < 0.01, (box, cell)
    inline = page.locator("#lit .cell.lit.moving:not([hidden])")
    for index in range(inline.count()):
        node = inline.nth(index)
        field = node.get_attribute("data-field")
        lit = {cell["field"]: cell["text"] for cell in call(page, "lit()")}
        cell = page.evaluate(CELL, [field, lit[field]])
        shown = node.evaluate(
            """(node) => {
              const stage = document.getElementById("stage").getBoundingClientRect();
              const own = node.getBoundingClientRect();
              return { left: own.left - stage.left, top: own.top - stage.top };
            }"""
        )
        assert abs(shown["left"] - cell["left"]) < 1 and abs(shown["top"] - cell["top"]) < 3
    return destinations


def test_chromium_a_chosen_move_follows_its_cells_through_a_change_of_view(pages):
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        released = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        call(page, f"chooseMove({released})")
        call(page, "zoomTo(1)")
        before = proposals_on_their_cells(page)
        assert before
        call(page, "show('varying')")
        call(page, "zoomTo(1)")
        after = proposals_on_their_cells(page)
        call(page, "show('all')")
        # Folding the first open lane moves every lane below it.
        lane = next(lane["id"] for lane in call(page, "state()")["lanes"] if not lane["folded"])
        call(page, f"fold('{lane}', true)")
        proposals_on_their_cells(page)
        call(page, f"fold('{lane}', false)")
        call(page, "zoomTo(1)")
        assert proposals_on_their_cells(page) == before
        # A real click on a drawn destination pins the value it shows, on its own field.
        call(page, "show('varying')")
        (target,) = [box for box in after if box["field"] == "solution/VectorWidthA"] or after[:1]
        call(page, f"reveal('{target['field']}')")
        page.wait_for_timeout(100)
        (target,) = [box for box in call(page, "destinations()") if box["field"] == target["field"]]
        stage = page.locator("#stage").bounding_box()
        page.mouse.click(
            stage["x"] + target["left"] + target["width"] / 2,
            stage["y"] + target["top"] + target["height"] / 2,
        )
        pins = call(page, "state()")["pins"]
        assert [(pin["field"], pin["text"]) for pin in pins] == [(target["field"], target["after"])]
        assert errors == []


def test_chromium_a_chosen_move_keeps_its_original_values_when_fields_are_hidden(pages):
    """A derived quantity the move changes keeps its original value in the inspector and the
    API whatever Show hides or a fold collapses. The value is the slot's, not the layout's."""
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        released = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "released" and move["pins"] == {"mi/MIWaveTile": [2, 8]}
        )
        call(page, f"chooseMove({released})")

        def changes():
            cells = {cell["field"].split("/")[1]: cell for cell in call(page, "bend()")["cells"]}
            return {name: (cells[name]["before"], cells[name]["after"]) for name in cells}

        whole = changes()
        assert whole["LdsNumBytes"] == ("49664", "33792"), whole
        assert whole["MacroTile0"] == ("256", "128"), whole
        assert all(before is not None for before, _ in whole.values()), whole
        witness = lambda: page.locator("#witness").inner_text()  # noqa: E731
        assert "LdsNumBytes 49664 → 33792" in witness() and "MacroTile0 256 → 128" in witness()
        for show in ("input", "varying", "derived"):
            call(page, f"show('{show}')")
            assert changes() == whole, show
            assert "? →" not in witness(), show
            assert "LdsNumBytes 49664 → 33792" in witness(), show
            assert "MacroTile0 256 → 128" in witness(), show
        call(page, "show('all')")
        for lane in [lane["id"] for lane in call(page, "state()")["lanes"]]:
            call(page, f"fold('{lane}', true)")
        assert changes() == whole
        assert "? →" not in witness() and "LdsNumBytes 49664 → 33792" in witness()
        assert errors == []
        assert errors == []


def test_chromium_a_pin_keeps_the_chosen_move_or_clears_it_with_its_kernel(pages):
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        accepted = next(i for i, move in enumerate(moves) if move["style"] == "accepted")
        call(page, f"chooseMove({accepted})")
        call(page, "reveal('solution/NumLoadsCoalescedA')")
        inline = page.locator("#lit .cell.lit.moving:not([hidden]) .to")
        page.wait_for_timeout(100)
        assert inline.inner_text() == "→ 2"
        # A pin the kernel binds keeps it selected, and the proposal stays, on the rebuilt cells.
        call(page, "pin('solution/StaggerU', '0')")
        call(page, "reveal('solution/NumLoadsCoalescedA')")
        page.wait_for_timeout(100)
        assert inline.count() == 1 and inline.inner_text() == "→ 2"
        proposals_on_their_cells(page)
        call(page, "unpin()")
        page.wait_for_timeout(100)
        assert inline.count() == 1 and inline.inner_text() == "→ 2"
        # A pin the kernel does not bind drops it, and its move with it.
        call(page, "pin('solution/StaggerU', '2')")
        page.wait_for_timeout(100)
        assert call(page, "state()")["slot"] == -1
        assert call(page, "bend()") is None and call(page, "destinations()") == []
        assert page.locator("#lit .cell.moving:not([hidden])").count() == 0
        assert page.locator("#evidence .move.chosen").count() == 0
        assert errors == []


@pytest.mark.parametrize("own", [None, "solution/DepthU"])
def test_chromium_a_pin_that_drops_the_kernel_drops_the_rules_of_its_move(pages, own):
    """With Rules open, a pin that drops the kernel drops its chosen refusal's rules and the
    field the move focused; a field focused from the list comes back."""
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        call(page, "overlay(true)")
        expected = []
        if own:
            call(page, f"focusField('{own}')")
            expected = sorted(call(page, "related()"))
        moves = call(page, "evidence()")["moves"]
        refusal = next(
            i
            for i, move in enumerate(moves)
            if move["style"] == "refused" and move["pins"] == {"solution/PrefetchGlobalRead": 3}
        )
        call(page, f"chooseMove({refusal})")
        rules = page.locator("#rules")
        assert rules.inner_text().startswith("Why refused: PrefetchGlobalRead = 3")
        assert call(page, "related()")
        call(page, "pin('solution/StaggerU', '2')")
        page.wait_for_timeout(100)
        assert call(page, "state()")["slot"] == -1
        assert rules.is_visible()
        text = rules.inner_text()
        assert "PrefetchGlobalRead" not in text and not text.startswith("Why")
        assert sorted(call(page, "related()")) == expected
        if own:
            assert text.startswith("Rules naming DepthU")
        else:
            assert text.startswith("Focus a field in the list, or a move")
        assert errors == []


def test_chromium_an_unwitnessed_value_is_readable_inside_its_dashed_outline(pages):
    """A hollow cell's value reaches 4.5:1 as rendered at 1x; its outline stays dashed."""
    with opened(pages[1]) as (page, errors):
        call(page, "select(0)")
        call(page, "zoomTo(1)")
        call(page, "reveal('solution/StaggerU')")
        page.wait_for_timeout(100)
        hollow = [
            entry
            for entry in call(page, "cells('solution/StaggerU')")
            if entry["count"] == 0 and not entry["folded"]
        ]
        assert hollow
        box = page.evaluate(CELL, ["solution/StaggerU", hollow[0]["text"]])
        # The value alone, inside the outline, from the text's left edge and clear of the dashes.
        inside = dict(
            box, left=box["left"] + 3, top=box["top"] + 4, width=24, height=box["height"] - 8
        )
        assert page.evaluate(SAMPLE, ["base", inside]) >= 4.5
        edge = page.evaluate(
            "() => getComputedStyle(document.documentElement).getPropertyValue('--hollow').trim()"
        )
        ink = page.evaluate(
            "() => getComputedStyle(document.documentElement).getPropertyValue('--hollow-ink').trim()"
        )
        assert edge and ink and edge != ink
        # On the canvas, the top edge of the outline alternates between dash and ground.
        runs = page.evaluate(EDGE, dict(box, top=box["top"] + 1.5))
        assert runs["on"] >= 3 and runs["off"] >= 3, runs
        assert "dashed" in page.locator(".swatch.hollow").evaluate(
            "(node) => getComputedStyle(node).borderStyle"
        )
        assert errors == []


@pytest.fixture(scope="module")
def sliced(tmp_path_factory, pages):
    """The oracle page with one accepted slice cell of slot 0 (DepthU 32, PrefetchGlobalRead 1),
    and the slice document it was made from."""
    directory = tmp_path_factory.mktemp("slice-page")
    output = directory / "slice.json"
    result = kintsugi(
        "space",
        "slice",
        "--logic",
        FIXTURE,
        "--slot",
        "0",
        "--fields",
        "DepthU,PrefetchGlobalRead",
        "--values",
        "DepthU=32",
        "--values",
        "PrefetchGlobalRead=1",
        "--output",
        output,
    )
    assert result.returncode == 0, result.stderr.decode()
    document = json.loads(output.read_bytes())
    asked = deepcopy(dict(pages[3], queries=[*pages[3]["queries"], document]))
    return render_space(asked), document


def test_chromium_an_accepted_slice_cell_shows_its_verdict_only(sliced):
    """The slice JSON holds the cell's patch and the page keeps the verdict only. The cell is
    legal, draws nothing and has no recipe, and its text points to the JSON and to ``space why``
    without claiming that no decision was reached."""
    html, document = sliced
    (source,) = [cell for cell in document["cells"] if cell["state"] == "accepted"]
    patch = {(op["op"], op["key"]) for op in source["move"]["patch"]}
    assert {("set", "DepthU"), ("set", "PrefetchGlobalRead")} <= patch
    with opened(html) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        (cell,) = [
            i
            for i, move in enumerate(moves)
            if move["mode"] == "slice cell" and move["style"] == "accepted"
        ]
        assert moves[cell]["recipe"] is False
        text = call(page, f"chooseMove({cell})")
        assert "this view shows slice verdicts only" in text
        assert "See the slice JSON for the patch, or run space why" in text
        assert "reached no decision" not in text and "--set" not in text
        assert call(page, "bend()") is None and call(page, "destinations()") == []
        assert page.locator("#lit .cell.moving:not([hidden])").count() == 0
        legend = page.locator("#legend").inner_text()
        assert "proposed kernel changes of a legal move" in legend
        assert errors == []


def test_chromium_an_unprobed_request_has_its_own_state(pages, tmp_path):
    """A value outside the domain is never asked, so its state is unprobed, not indeterminate."""
    output = tmp_path / "why.json"
    result = kintsugi(
        "space",
        "why",
        "--logic",
        FIXTURE,
        "--slot",
        "0",
        "--set",
        "PrefetchGlobalRead=999",
        "--output",
        output,
    )
    assert result.returncode == 0, result.stderr.decode()
    document = json.loads(output.read_bytes())
    assert document["state"] == "unprobed"
    asked = deepcopy(dict(pages[3], queries=[*pages[3]["queries"], document]))
    with opened(render_space(asked)) as (page, errors):
        call(page, "select(0)")
        moves = call(page, "evidence()")["moves"]
        (index,) = [
            i
            for i, move in enumerate(moves)
            if move["pins"] == {"solution/PrefetchGlobalRead": 999}
        ]
        assert moves[index]["style"] == "unprobed" and moves[index]["recipe"] is False
        assert page.locator("#evidence .move.unprobed").count() == 1
        assert page.locator("#evidence .move.unprobed .pill").inner_text() == "unprobed"
        text = call(page, f"chooseMove({index})")
        assert "outside its field's registered domain" in text
        assert "reached no decision" not in text
        assert "1 unprobed" in page.locator("#witness").inner_text()
        assert call(page, "bend()") is None
        assert errors == []
