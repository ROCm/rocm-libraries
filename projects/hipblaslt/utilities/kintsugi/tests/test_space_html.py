# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Browser tests of what the offline parameter-space page lights, counts, pins and costs.

Set KINTSUGI_CHROMIUM to a Chromium executable, or to 1, to run them.
"""

import base64
import os
from contextlib import contextmanager
from copy import deepcopy

import pytest
from tensilelite.Kintsugi.space.schema import pack_integers, witness_ids

from ..space import reader
from ..space_html import TARGET_BYTES, render_space
from .conftest import chromium_executable
from .space_cases import (
    BYPASS,
    BYPASS_SLOT,
    FIXTURE,
    GRID,
    HOSTILE,
    RANGE,
    activated,
    exported,
    requires_generator,
    shipped,
)

pytestmark = pytest.mark.skipif(not os.getenv("KINTSUGI_CHROMIUM"), reason="optional browser test")
API = "window.kintsugiSpace"
ROWLESS = (8163, 8189, 8191)


@contextmanager
def opened(html, *, width=1700, height=1000):
    """Load a page offline. Any request, dialog, console error or page error fails the test."""
    executable = chromium_executable()
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-gpu"])
        page = browser.new_page(offline=True, viewport=dict(width=width, height=height))
        page.set_default_timeout(30000)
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
        page.set_content(html)  # some packaged browsers cannot read files under /tmp
        page.wait_for_function("document.documentElement.dataset.ready === '1'")
        yield page, errors
        assert errors == []
        browser.close()


def call(page, expression):
    return page.evaluate(f"{API}.{expression}")


def bound(record):
    return {cell["field"]: cell for cell in record["fields"] if "effective" in cell}


@pytest.fixture(scope="module")
def documents(tmp_path_factory):
    requires_generator()
    directory = tmp_path_factory.mktemp("spaces")
    return [activated(shipped(path), directory) for path in (FIXTURE, BYPASS, RANGE)]


def test_chromium_lights_every_bound_field_of_the_selected_kernel(documents):
    document = documents[0]
    section = document["witnesses"][0]
    with opened(render_space(documents)) as (page, _):
        assert call(page, "files()") == [
            d["witnesses"][0]["source"]["logic_file"] for d in documents
        ]
        assert page.locator("canvas").count() == 2 and page.locator("svg").count() == 0
        # With no kernel selected the page shows the band, with no stroke and nothing lit.
        assert call(page, "state()")["slot"] == -1
        assert call(page, "lit()") == [] and call(page, "strokes()") == []
        assert page.locator("#lit .cell:not([hidden])").count() == 0
        assert "No kernel selected" in page.locator("#witness").inner_text()

        call(page, "fold('context', false)")
        for slot in (0, 1):
            call(page, f"select({slot})")
            expected = bound(reader.light(document, slot))
            lit = call(page, "lit()")
            fields = [cell["field"] for cell in lit]
            # One cell per field, exactly the fields the witness binds, none dimmed.
            assert len(set(fields)) == len(fields)
            assert set(fields) == set(expected)
            for cell in lit:
                assert cell["value"] == expected[cell["field"]]["effective"], cell["field"]
                assert cell["origin"] == expected[cell["field"]]["origin"]
                assert cell["dimmed"] is False
            # The inspector lists the same fields for keyboard users and agents.
            listed = page.locator("#field-list .field:not([hidden])").evaluate_all(
                "rows => rows.map(row => row.dataset.field)"
            )
            assert set(listed) == set(expected) and len(listed) == len(expected)
            # Every stroke belongs to the one selected witness, in field order.
            strokes = call(page, "strokes()")
            assert len(strokes) == len(fields) - 1
            witness = section["ids"][slot]
            for stroke, start, end in zip(strokes, fields, fields[1:]):
                assert (
                    stroke["witness"]
                    == stroke["from"]["witness"]
                    == stroke["to"]["witness"]
                    == witness
                )
                assert (stroke["from"]["field"], stroke["to"]["field"]) == (start, end)
            reference = reader.strokes(reader.rows(document), [witness], call(page, "order()"))
            assert [(s["from"]["field"], s["to"]["field"]) for s in reference] == [
                (s["from"]["field"], s["to"]["field"]) for s in strokes
            ]

        # The lit cells on screen are DOM nodes; none is styled apart from the others.
        call(page, "zoomTo(1)")
        shown = page.locator("#lit .cell.lit:not([hidden])")
        assert 20 < shown.count() <= 600
        styles = shown.evaluate_all(
            "cells => cells.map(cell => { const s = getComputedStyle(cell);"
            " return [s.backgroundColor, s.opacity, s.color, s.filter].join('|'); })"
        )
        assert len(set(styles)) == 1 and "|1|" in styles[0]
        on_screen = shown.evaluate_all("cells => cells.map(cell => cell.dataset.field)")
        assert len(set(on_screen)) == len(on_screen) and set(on_screen) <= set(fields)
        text = page.locator("#witness").inner_text()
        assert "Slot 1" in text and "accepted" in text and section["ids"][1] in text
        assert "derives · logic-load · scope full" in text and "none asked in this page" in text
        assert call(page, "calls()") == {"planner": 0, "scorer": 0, "bench": 0, "network": 0}


def test_chromium_capability_facts_light_when_the_context_is_open(documents):
    """The context lane is a folded strip by default; opened, every capability fact is lit."""
    document = documents[0]
    expected = bound(reader.light(document, 0))
    facts = {name: cell for name, cell in expected.items() if name.startswith("target/")}
    assert len(facts) > 100 and all(cell["origin"] == "context" for cell in facts.values())
    with opened(render_space(documents)) as (page, _):
        call(page, "select(0)")
        folded = {cell["field"] for cell in call(page, "lit()")}
        assert not any(name.startswith(("target/", "problem/")) for name in folded)
        call(page, "fold('context', false)")
        lit = {cell["field"]: cell for cell in call(page, "lit()")}
        assert {name for name in lit if name.startswith("target/")} == set(facts)
        for name, cell in facts.items():
            assert lit[name]["value"] == cell["effective"] and lit[name]["origin"] == "context"
        # A fact the generator reads with a default and the probe did not report is lit too.
        assert lit["target/archCaps.HasTDMMulticast"]["value"] is True
        row = page.locator('#field-list .field[data-field="target/asmCaps.HasMFMA"]')
        assert "context" in row.inner_text()
        # A fact is bound by every witness of the context, so pinning it keeps the support.
        support = call(page, "state()")["support"]
        call(page, "pin('target/asmCaps.HasMFMA', '%s')" % lit["target/asmCaps.HasMFMA"]["text"])
        state = call(page, "state()")
        assert state["support"] == support == 2 and state["slot"] == 0
        assert len(call(page, "lit()")) == len(lit)


def test_chromium_row_selection_adds_launch_sizes_and_keeps_the_kernel(documents):
    with opened(render_space(documents)) as (page, _):
        call(page, "select(0)")
        before = call(page, "lit()")
        assert call(page, "launch()") == []
        call(page, "selectRow(0)")
        assert call(page, "state()")["row"] == 0 and call(page, "lit()") == before
        assert call(page, "launch()") == [
            {"field": "launch/M", "text": "4096"},
            {"field": "launch/N", "text": "1024"},
            {"field": "launch/Batch", "text": "1"},
            {"field": "launch/K", "text": "16384"},
        ]
        assert "4096 x 1024 x 1 x 16384" in page.locator("#witness").inner_text()
        page.locator("#row-items .item").first.click()
        assert call(page, "state()")["row"] == 0
        # Requested and effective values are told apart where they differ.
        row = page.locator('#field-list .field[data-field="solution/InitCIterWmma"]')
        assert (
            "requested -1 (automatic)" in row.inner_text()
            and "generator-default" in row.inner_text()
        )
        page.locator("#field-filter").select_option("differs")
        listed = page.locator("#field-list .field:not([hidden])").evaluate_all(
            "rows => rows.map(row => row.dataset.field)"
        )
        assert "solution/InitCIterWmma" in listed and "solution/DepthU" not in listed
        page.locator("#field-filter").select_option("all")
        page.locator("#field-search").fill("DepthU")
        assert page.locator("#field-list .field:not([hidden])").count() < 12
        # The kernel list is searchable by slot, tile and row, and follows the keyboard.
        assert call(page, "search('256x128')") == [0] and call(page, "search('192x128')") == [1]
        assert call(page, "search('row:4096x1024')") == [0] and call(page, "search('slot:1')") == [
            1
        ]
        assert call(page, "search('first_solution')") == [0] and call(page, "search('')") == [0, 1]
        page.locator("#kernel-list").focus()
        page.keyboard.press("ArrowDown")
        assert call(page, "state()")["slot"] == 1
        page.locator("#kernel-items .item").first.click()
        assert call(page, "state()")["slot"] == 0


def test_chromium_unchecked_kernels_and_unreadable_rows(documents):
    bypass, ranged = documents[1], documents[2]
    with opened(render_space(documents)) as (page, _):
        call(page, "open(1)")
        call(page, "fold('context', false)")
        call(page, f"select({BYPASS_SLOT})")
        text = page.locator("#witness").inner_text()
        assert "unchecked" in text and "NoReject" in text and "has no moves" in text
        assert len(call(page, "lit()")) == len(bound(reader.light(bypass, BYPASS_SLOT)))
        call(page, "zoomTo(1)")
        assert page.locator("#lit .cell.lit.unchecked:not([hidden])").count() > 10
        assert page.locator("#lit .cell.lit:not(.unchecked):not([hidden])").count() == 0
        page.locator("#filter").select_option("unchecked")
        assert call(page, "state()")["kernels"] == len(bypass["witnesses"][0]["unchecked"]) == 2
        # An unchecked declaration is a witness of nothing, so 55 of the 57 slots are accepted.
        state = call(page, "state()")
        accepted = len(
            reader.support(
                reader.rows(bypass),
                [],
                profile="logic-load",
                context=bypass["witnesses"][0]["context"]["id"],
            )
        )
        assert (state["accepted"], state["unchecked"], state["support"]) == (accepted, 2, accepted)
        assert accepted == 55 and bypass["witnesses"][0]["slots"] == 57
        page.locator("#filter").select_option("all")
        assert call(page, "state()")["kernels"] == 57  # still listed, and lit when selected
        # Only the two unchecked kernels declare NoReject, so the value true has no witness.
        assert call(page, "values('solution/NoReject')") == {"listed": 2, "witnessed": 1}
        # An unchecked declaration supports no pin, and its lit cells go with the pin.
        call(page, "pin('solution/NoReject', 'true')")
        state = call(page, "state()")
        assert state["support"] == 0 and state["slot"] == -1 and state["dropped"] == BYPASS_SLOT
        assert call(page, "lit()") == [] and call(page, "strokes()") == []
        call(page, "unpin()")
        call(page, "select(-1)")
        text = page.locator("#witness").inner_text()
        assert "55 accepted witnesses form the band" in text and "2 declarations" in text

        call(page, "open(2)")
        assert "indeterminate" in page.locator("#strip").inner_text()
        slot = reader.rows(ranged)[0]["slot"]
        call(page, "selectRow(0)")
        state = call(page, "state()")
        assert state["row"] == 0 and state["slot"] >= slot
        assert call(page, "launch()") == []  # sizes in an unsupported order light nothing
        assert "IndexOrder" in page.locator("#row-head").inner_text()
        assert "indeterminate" in page.locator("#witness").inner_text()
        assert len(call(page, "lit()")) > 200


def test_chromium_pins_narrow_the_support_and_never_splice(documents):
    document = documents[1]
    section = document["witnesses"][0]
    rows = reader.rows(document)
    context = section["context"]["id"]

    def supported(pins):
        typed = [(field, "effective", value) for field, value in pins]
        return len(reader.support(rows, typed, profile="logic-load", context=context))

    with opened(render_space(documents)) as (page, _):
        call(page, "open(1)")
        call(page, "pin('solution/DepthU', '64')")
        assert call(page, "state()")["support"] == supported([("solution/DepthU", 64)]) > 0
        call(page, "pin('solution/1LDSBuffer', '0')")
        both = supported([("solution/DepthU", 64), ("solution/1LDSBuffer", 0)])
        state = call(page, "state()")
        assert state["support"] == both and state["kernels"] == both
        assert [pin["field"] for pin in state["pins"]] == ["solution/DepthU", "solution/1LDSBuffer"]
        assert page.locator("#pins .pin").count() == 2
        # A pin no witness binds leaves no support; nothing is inferred from the parts.
        call(page, "pin('solution/DepthU', '4096')")
        assert call(page, "state()")["support"] == 0 and call(page, "strokes()") == []
        page.locator("#pins .pin").first.click()
        assert len(call(page, "state()")["pins"]) == 1
        call(page, "unpin()")
        # Without a pin the support is the accepted witnesses, not every stored slot.
        assert call(page, "state()")["support"] == supported([]) == section["slots"] - 2


def test_chromium_an_unsupported_pin_leaves_nothing_lit(documents):
    """After a pin the selected kernel does not bind, no lit cell and no stroke may remain."""
    with opened(render_space(documents)) as (page, _):
        call(page, "zoomTo(1)")
        call(page, "select(0)")
        before = call(page, "state()")
        lit, strokes = call(page, "lit()"), call(page, "strokes()")
        assert before["support"] == 2 and len(lit) > 300 and len(strokes) == len(lit) - 1
        assert call(page, "drawn()") == {
            "lit": len(lit),
            "segments": len(lit) - 1,
            "cells": page.locator("#lit .cell:not([hidden])").count(),
        }
        assert page.locator("#lit .cell.lit:not([hidden])").count() > 20
        assert page.locator("#field-list .field:not(.unbound):not([hidden])").count() > 300

        call(page, "pin('solution/DepthU', '4096')")  # registered, and no kernel binds it
        state = call(page, "state()")
        assert state["support"] == 0 and state["slot"] == -1 and state["dropped"] == 0
        assert call(page, "lit()") == [] and call(page, "strokes()") == []
        assert call(page, "launch()") == []
        assert call(page, "drawn()") == {"lit": 0, "segments": 0, "cells": 0}
        assert page.locator("#lit .cell:not([hidden])").count() == 0
        assert "No kernel selected" in page.locator("#witness").inner_text()
        assert "does not satisfy every pin" in page.locator("#status").inner_text()
        assert page.locator('#kernel-items .item[aria-selected="true"]').count() == 0
        # Every pixel of the stroke canvas is transparent.
        painted = page.evaluate(
            "(() => { const c = document.getElementById('path');"
            " const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;"
            " for (let i = 3; i < d.length; i += 4) if (d[i]) return true; return false; })()"
        )
        assert painted is False
        # No kernel can be lit while the pin has no support, by slot or by row.
        call(page, "select(1)")
        assert call(page, "state()")["slot"] == -1 and call(page, "lit()") == []
        call(page, "selectRow(0)")
        assert call(page, "state()")["slot"] == -1 and call(page, "strokes()") == []

        # A pin that one kernel binds keeps that kernel lit and drops the other.
        call(page, "unpin()")
        call(page, "select(1)")
        tile = next(c for c in call(page, "lit()") if c["field"] == "derived/MacroTile0")
        call(page, "pin('derived/MacroTile0', '%s')" % tile["text"])
        state = call(page, "state()")
        assert state["support"] == 1 and state["slot"] == 1 and len(call(page, "lit()")) > 300
        call(page, "unpin()")
        call(page, "select(0)")
        call(page, "pin('derived/MacroTile0', '%s')" % tile["text"])
        state = call(page, "state()")
        assert state["support"] == 1 and state["slot"] == -1 and call(page, "lit()") == []
        # With the pin gone the same kernel lights the same cells and strokes.
        call(page, "unpin()")
        call(page, "select(0)")
        assert call(page, "lit()") == lit and call(page, "strokes()") == strokes


def test_chromium_omitted_rows_are_unknown_not_zero(documents):
    """--no-rows leaves the index out, so the page must not say a kernel has no rows."""
    with opened(render_space(documents, rows=False)) as (page, _):
        state = call(page, "state()")
        assert state["rowsKnown"] is False and state["kernels"] == 2
        assert "not in this page" in page.locator("#strip").inner_text()
        items = page.locator("#kernel-items .item").all_inner_texts()
        assert len(items) == 2 and not any("row" in text for text in items)
        options = page.locator("#filter option").evaluate_all(
            "options => options.map(option => [option.value, option.disabled])"
        )
        assert dict(options) == {
            "all": False,
            "rows": True,
            "norows": True,
            "accepted": False,
            "unchecked": False,
        }
        # Even when asked through the control, unknown rows are neither "with" nor "without".
        for name in ("rows", "norows"):
            page.evaluate(
                "name => { const f = document.getElementById('filter'); f.value = name;"
                " f.dispatchEvent(new Event('change')); }",
                name,
            )
            assert call(page, "state()")["kernels"] == 0
            assert "not in this page" in page.locator("#kernel-count").inner_text()
        page.locator("#filter").select_option("all")
        call(page, "select(0)")
        assert call(page, "state()")["rows"] is None and len(call(page, "lit()")) > 300
        assert "unknown" in page.locator("#witness").inner_text()
        assert "--no-rows" in page.locator("#row-head").inner_text()
        assert "has no exact row" not in page.locator("#row-head").inner_text()
        call(page, "selectRow(0)")
        assert call(page, "state()")["row"] == -1 and call(page, "launch()") == []
    with opened(render_space(documents)) as (page, _):  # with the index, zero means zero
        state = call(page, "state()")
        assert state["rowsKnown"] is True
        call(page, "select(0)")
        assert call(page, "state()")["rows"] == 1
        assert "1 row" in page.locator("#kernel-items .item").first.inner_text()
        assert page.locator("#filter option:disabled").count() == 0


def test_chromium_footers_count_witnessed_values_only(documents):
    """A value a kernel only requested is drawn, and is not counted as witnessed."""
    document = documents[0]
    name = "solution/LdsBlockSizePerPadA"
    column = document["witnesses"][0]["columns"][name]
    rows = reader.rows(document)
    effective = {row["effective"][name] for row in rows if row["state"] == "accepted"}
    assert len(column["values"]) == 3 and len(effective) == 2  # one value is requested only
    with opened(render_space(documents)) as (page, _):
        assert call(page, f"values('{name}')") == {"listed": 3, "witnessed": 2}
        foot = call(page, f"foot('{name}')")
        assert foot.startswith("2 of ") and "witnessed" in foot and "1 not" in foot
        assert not foot.startswith("3 of ")
        # Every footer on the page counts effective values of accepted kernels and no more.
        for field in call(page, "order()"):
            counted = call(page, f"values('{field}')")
            held = {r["effective"][field] for r in rows if field in r["effective"]}
            assert counted["witnessed"] == len(held) <= counted["listed"], field


def packed(numbers):
    return base64.b64encode(pack_integers(numbers)).decode("ascii")


def test_chromium_row_keys_keep_every_component_and_every_bit(documents):
    """Rows of different widths, and sizes beyond 32 bits, reach the page whole."""
    keys = [[4096, 1024, 1, 16384], [3, 5, 7, 11, 13, 2**40], [2**53 - 1, 2**31, 1, 1]]
    wide = deepcopy(documents[0])
    section = wide["witnesses"][0]
    section["rows"].update(
        count=3,
        sizes=[packed(key[place] if place < len(key) else 0 for key in keys) for place in range(6)],
        width=packed(map(len, keys)),
        slot=packed([0, 1, 1]),
    )
    section["ids"] = witness_ids(section)
    reader.validate(wide)
    index = reader.row_index(section)
    assert [reader.row_key(index, row) for row in range(3)] == keys
    with opened(render_space(wide)) as (page, _):
        for row, key in enumerate(keys):
            assert call(page, f"rowKey({row})") == key
        call(page, "selectRow(1)")
        assert call(page, "state()")["slot"] == 1
        assert "3 x 5 x 7 x 11 x 13 x 1099511627776" in page.locator("#witness").inner_text()
        assert [cell["text"] for cell in call(page, "launch()")] == ["3", "5", "7", "11"]
        call(page, "selectRow(2)")
        assert "9007199254740991 x 2147483648 x 1 x 1" in page.locator("#witness").inner_text()
        assert call(page, "launch()")[0] == {"field": "launch/M", "text": "9007199254740991"}
        assert call(page, "search('row:3x5x7x11x13')") == [1]
        assert call(page, "search('row:4096x1024x1x16384x0')") == []  # a short row is not padded
        # The decoder is exact up to 2**53 - 1 and refuses anything it cannot represent.
        numbers = [2**53 - 1, -(2**53 - 1), 2**40, -5, 0, 2**31, 2**32 + 1]
        assert call(page, f"unpack('{packed(numbers)}', {len(numbers)})") == numbers
        for unsafe in ([2**53], [2**62, 1], [-(2**60)]):
            with pytest.raises(Exception, match="cannot represent"):
                call(page, f"unpack('{packed(unsafe)}', {len(unsafe)})")
        with pytest.raises(Exception, match="fewer values"):
            call(page, f"unpack('{packed([1, 2])}', 3)")
        with pytest.raises(Exception, match="more values"):
            call(page, f"unpack('{packed([1, 2])}', 1)")


def test_chromium_strokes_name_the_selected_occurrence(documents):
    """When two slots hold one witness, the stroke of each is drawn for its own slot."""
    twin = deepcopy(documents[0])
    section = twin["witnesses"][0]
    for name, column in section["columns"].items():
        if not name.startswith("record/"):
            for part in ("e", "r", "o"):
                if isinstance(column.get(part), str):
                    column[part] = column[part][0] * 2
                elif isinstance(column.get(part), list):
                    column[part] = [column[part][0]] * 2
    section["ids"] = witness_ids(section)
    assert section["ids"][0] == section["ids"][1]
    rows = reader.rows(twin)
    with opened(render_space(twin)) as (page, _):
        call(page, "fold('identity', false)")
        for slot in (0, 1):
            call(page, f"select({slot})")
            strokes = call(page, "strokes()")
            assert {stroke["slot"] for stroke in strokes} == {slot}
            assert {stroke["witness"] for stroke in strokes} == {section["ids"][slot]}
            reference = reader.strokes(rows, [(section["ids"][slot], slot)], call(page, "order()"))
            assert [(s["from"]["field"], s["to"]["field"]) for s in reference] == [
                (s["from"]["field"], s["to"]["field"]) for s in strokes
            ]
            index = next(c for c in call(page, "lit()") if c["field"] == "record/SolutionIndex")
            assert index["value"] == slot


def test_chromium_hostile_text_stays_text(documents):
    hostile = deepcopy(documents[0])
    section = hostile["witnesses"][0]
    section["source"]["logic_file"] = HOSTILE
    names = section["columns"]["record/SolutionNameMin"]["values"]
    names[:] = [HOSTILE + str(index) for index in range(len(names))]
    section["unchecked"] = {}
    hostile["catalog"]["lanes"][1]["label"] = HOSTILE
    for field in hostile["catalog"]["fields"]:
        if field["id"] == "solution/DepthU":
            field["description"] = HOSTILE
    for deflate in (False, True):
        with opened(render_space(hostile, deflate=deflate)) as (page, _):
            call(page, "select(0)")
            assert page.evaluate("window.pwned") is None
            assert page.locator("img").count() == 0 and page.locator("script").count() == 2
            assert "window.pwned=1" in page.locator("#witness").inner_text()
            assert "window.pwned=1" in page.locator("#strip").inner_text()
            assert call(page, "search('window.pwned')") == [0, 1]
            assert call(page, "files()") == [HOSTILE]


def test_chromium_views_fold_and_zoom(documents):
    with opened(render_space(documents), width=1400, height=800) as (page, _):
        lanes = {lane["id"]: lane for lane in call(page, "state()")["lanes"]}
        assert lanes["context"]["folded"] and not lanes["geometry"]["folded"]
        everything = sum(lane["fields"] for lane in lanes.values())
        call(page, "show('varying')")
        varying = sum(lane["fields"] for lane in call(page, "state()")["lanes"])
        assert 0 < varying < everything
        call(page, "show('all')")
        call(page, "select(0)")
        lit = call(page, "lit()")
        call(page, "fold('geometry', true)")
        assert len(call(page, "lit()")) < len(lit)
        call(page, "fold('geometry', false)")
        assert call(page, "lit()") == lit
        scale = call(page, "state()")["scale"]
        page.locator("#zoom-in").click()
        page.wait_for_function(f"{API}.state().scale > {scale}")
        page.locator("#fit").click()
        page.wait_for_function(f"Math.abs({API}.state().scale - {scale}) < 1e-9")
        # Far out, the lit path is drawn on the canvas and no DOM node is spent on it.
        call(page, "zoomTo(0.3)")
        assert page.locator("#lit .cell:not([hidden])").count() == 0 and call(page, "lit()") == lit
        box = page.locator("#stage").bounding_box()
        page.mouse.move(box["x"] + 200, box["y"] + 200)
        page.mouse.wheel(0, 300)
        page.mouse.down()
        page.mouse.move(box["x"] + 260, box["y"] + 120, steps=3)
        page.mouse.up()
        assert call(page, "lit()") == lit and call(page, "state()")["slot"] == 0


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    requires_generator()
    directory = tmp_path_factory.mktemp("grid")
    page, _ = exported(directory, shipped(GRID))
    return page.decode("utf-8")


@pytest.mark.resource
@pytest.mark.slow
def test_chromium_grid_switches_kernels_within_budget(grid):
    """A page of 8,192 kernels and 374,016 rows loads in two seconds and switches in under 50 ms."""
    assert len(grid.encode()) < TARGET_BYTES
    with opened(grid, width=1900, height=1100) as (page, _):
        assert call(page, "loaded") < 2000
        assert call(page, "slots()") == 8192 and call(page, "state()")["support"] == 8192
        page.evaluate(f"for (let i = 0; i < 120; i++) {API}.select((i * 67 + 13) % 8192)")
        timings = sorted(call(page, "timings()")[-120:])
        assert timings[int(len(timings) * 0.95)] < 50, timings[-5:]
        for slot in ROWLESS:  # a kernel with no exact row lights like any other
            call(page, f"select({slot})")
            assert len(call(page, "lit()")) > 300
            assert "has no exact row" in page.locator("#row-head").inner_text()
        assert page.locator("#lit .cell:not([hidden])").count() <= 600
        assert page.locator("#kernel-items .item").count() < 80  # a windowed list
        # Slots 10, 56 and 0 hold each pair of (8, 16, 64); no kernel holds all three.
        call(page, "pin('derived/ThreadTile0', '8')")
        call(page, "pin('derived/SubGroup0', '16')")
        pair = call(page, "search('')")
        assert 10 in pair and call(page, "state()")["support"] == len(pair) > 0
        call(page, "pin('derived/MacroTile0', '64')")
        assert call(page, "state()")["support"] == 0 and call(page, "search('')") == []
        call(page, "unpin()")
        tiles = call(page, "search('256x128')")
        assert tiles and len(tiles) < 8192
        call(page, "select(10)")
        started = page.evaluate("performance.now()")
        call(page, "selectRow(12507)")
        assert page.evaluate("performance.now()") - started < 500
        assert call(page, "state()")["slot"] == 10 and len(call(page, "launch()")) == 4
        assert call(page, "calls()") == {"planner": 0, "scorer": 0, "bench": 0, "network": 0}
