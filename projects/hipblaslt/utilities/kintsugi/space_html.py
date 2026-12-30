# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Render parameter spaces as one offline page that holds the viewer and its documents.

The page loads nothing. Its Content-Security-Policy allows only the inline script and
style, pinned by SHA-256 hash. The viewer assets are inlined with surrounding whitespace
stripped, and the hashes cover that stripped text. The payload sits in
``<script id="space-data">`` as plain JSON when small, else deflated and base64-encoded,
which the browser inflates itself. The same input always gives the same bytes.
"""

from __future__ import annotations

import base64
import zlib
from html import escape

from tensilelite.Kintsugi.space.evidence import query_requests, rules_for_message, validate_evidence
from tensilelite.Kintsugi.space.schema import SCHEMA, SpaceError, validate

from .graph_html import _asset, _hash, json_data
from .schema import SchemaError, require

# Page size the export summary reports as the goal; only CAP_BYTES is enforced.
TARGET_BYTES = 8 * 1000 * 1000
CAP_BYTES = 20 * 1000 * 1000
# Above this many bytes of JSON the payload is deflated.
PLAIN_BYTES = 1000 * 1000
PAYLOAD = "kintsugi.space-page/1"
# Longest field description embedded, in characters; longer ones are cut with an ellipsis.
DESCRIPTION = 600
# What the focused rule overlay needs of each inventory entry. The order matters, because
# space.js reads the entries positionally.
RULE_KEYS = ("id", "kind", "module", "function", "line", "message", "fields")

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src '{script_hash}'; style-src '{style_hash}'">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
<header id="bar">
  <strong id="title"><span id="mark" aria-hidden="true"></span>Kintsugi <em>parameter space</em></strong>
  <label>File <select id="file" aria-label="Logic file"></select></label>
  <label>Show <select id="view" aria-label="Fields shown"></select></label>
  <span class="group">
    <button type="button" id="fit" title="Fit every lane to the width">Fit</button>
    <button type="button" id="zoom-out" aria-label="Zoom out">&minus;</button>
    <button type="button" id="zoom-in" aria-label="Zoom in">+</button>
  </span>
  <label class="toggle" title="Show the rules and influence edges of the focused field or refusal"><input type="checkbox" id="overlay"> Rules</label>
  <span id="pins" aria-label="Pinned values"></span>
  <span id="status" role="status"></span>
</header>
<div id="strip" aria-label="Context of the selected file"></div>
<main>
  <aside id="kernels" aria-label="Kernels">
    <input id="search" type="search" placeholder="Slot, tile (256x128), row (4096x1024) or name" aria-label="Search kernels">
    <select id="filter" aria-label="Kernel filter"></select>
    <div id="kernel-count" role="status"></div>
    <div id="kernel-list" role="listbox" tabindex="0" aria-label="Kernel list"><div id="kernel-items"></div></div>
    <div id="row-head"></div>
    <div id="row-list" role="listbox" tabindex="0" aria-label="Exact rows of the selected kernel"><div id="row-items"></div></div>
    <details id="unbound" hidden><summary id="unbound-head"></summary><div id="unbound-list"></div></details>
  </aside>
  <section id="stage" aria-label="Parameter space">
    <canvas id="base"></canvas>
    <canvas id="path"></canvas>
    <div id="lit"></div>
    <div id="tip" role="tooltip" hidden></div>
  </section>
  <aside id="inspector" aria-label="Selected kernel">
    <div id="witness"></div>
    <div id="evidence" aria-label="Evidence and predictions of the selected kernel" hidden></div>
    <div id="rules" aria-label="Focused rule overlay" hidden></div>
    <div id="inspect-tools">
      <input id="field-search" type="search" placeholder="Filter fields" aria-label="Filter fields">
      <select id="field-filter" aria-label="Field filter"></select>
    </div>
    <div id="field-list" role="list" tabindex="0" aria-label="Bound fields of the selected kernel"></div>
  </aside>
</main>
<footer id="legend" aria-label="Legend"></footer>
<script type="{data_type}" id="space-data" data-encoding="{encoding}">{data}</script>
<script>{script}</script>
</body>
</html>
"""


def _page_field(field):
    """Return a copy of a catalog field with its description cut to DESCRIPTION characters."""
    record = dict(field)
    text = record.get("description")
    if text and len(text) > DESCRIPTION:
        record["description"] = text[: DESCRIPTION - 1].rstrip() + "…"
    return record


def source_name(source):
    """Name what a section was read from, a logic file or ``config [problem][group]``."""
    if "config_file" in source:
        return f"{source['config_file']} [{source['problem']}][{source['group']}]"
    return source["logic_file"]


def page_payload(documents, *, rows=True, select=None):
    """Join documents into the page's payload, with each catalog once and every witness section.

    ``documents`` is one ``kintsugi.space/1`` document or a list; each is validated and
    a failure raises ``SchemaError``. Returns ``{"schema", "catalogs", "spaces"}`` and,
    if ``select`` is given, ``"select"``, the slot of the first section to open on.

    Catalogs are keyed by id and kept once. ``rules`` holds the inventory's size and
    ``inventory`` each entry as a ``RULE_KEYS`` list. Each space is a witness section
    plus its catalog id and the output of ``_evidence``.

    ``rows=False`` is a scoped export. The row index is replaced by an ``indeterminate``
    stub with ``omitted`` set. How many rows a kernel has is then unknown to the page,
    which is not the same as none.
    """
    documents = documents if isinstance(documents, list) else [documents]
    require(documents, "expected at least one parameter space")
    catalogs, spaces = {}, []
    for document in documents:
        try:
            validate(document)
            validate_evidence(document)
        except SpaceError as error:
            raise SchemaError(f"expected a {SCHEMA} document: {error}") from error
        catalog = document["catalog"]
        if catalog["id"] not in catalogs:
            page = {key: value for key, value in catalog.items() if key not in ("fields", "rules")}
            page["fields"] = [_page_field(field) for field in catalog["fields"]]
            page["rules"] = len(catalog["rules"])
            page["inventory"] = [[rule[key] for key in RULE_KEYS] for rule in catalog["rules"]]
            catalogs[catalog["id"]] = page
        for place, section in enumerate(document["witnesses"]):
            space = dict(section, catalog=catalog["id"])
            space.update(_evidence(document, place))
            if not rows:
                index = section["rows"]
                space["rows"] = {
                    "count": index["count"],
                    "index_order": index["index_order"],
                    "state": "indeterminate",
                    "cause": "This export leaves the row index out (--no-rows).",
                    "encoding": index["encoding"],
                    "sizes": [],
                    "width": 0,
                    "slot": "",
                    "omitted": True,
                }
            spaces.append(space)
    payload = {"schema": PAYLOAD, "catalogs": catalogs, "spaces": spaces}
    if select is not None:
        require(
            type(select) is int and spaces and 0 <= select < spaces[0]["slots"],
            f"the first section has no slot {select}",
        )
        payload["select"] = select
    return payload


def _section_of(record):
    """Return the section an evidence record is about, or None if it names none."""
    subject = record["subject"]
    if subject["kind"] == "comparison":
        return subject["base"]["section"]
    return subject.get("section")


def _evidence(document, place):
    """Return the evidence, query requests and refusal explanations of section ``place``.

    Returns ``{"evidence", "requests", "explain"}``. Evidence bound to no section goes
    to section 0. ``requests`` is ``query_requests`` for the section, kept whole.
    ``explain`` maps each refusal id to ``{"rules", "how"}``. The rules are those the oracle
    recorded at the call site (``how="call-site"``) or, when a saved report kept only
    the text, the inventory rules whose message templates match it (``how="message"``,
    a hint, not a proof).
    """
    found = [
        record
        for record in document["evidence"]
        if _section_of(record) == place or (_section_of(record) is None and place == 0)
    ]
    inventory = document["catalog"]["rules"]
    explain = {}
    for record in found:
        if record["kind"] != "refusal":
            continue
        recorded = record["payload"].get("rules") or []
        if recorded:
            explain[record["id"]] = {"rules": list(recorded), "how": "call-site"}
            continue
        rules = []
        for reason in record["payload"]["reasons"]:
            rules += [
                rule for rule in rules_for_message(str(reason), inventory) if rule not in rules
            ]
        explain[record["id"]] = {"rules": rules, "how": "message"}
    return {"evidence": found, "requests": query_requests(document, place), "explain": explain}


def render_space(documents, *, rows=True, select=None, deflate=None):
    """Return one self-contained page for one or several ``kintsugi.space/1`` documents.

    ``rows`` and ``select`` pass to ``page_payload``. ``deflate`` forces the encoding;
    None deflates when the JSON exceeds PLAIN_BYTES. The CSP hashes are taken over the
    inlined text of space.css and space.js, each stripped of surrounding whitespace.
    A page above CAP_BYTES raises ``SchemaError`` naming the smaller scope to export;
    content is never dropped silently.
    """
    payload = page_payload(documents, rows=rows, select=select)
    text = json_data(payload)
    if deflate is None:
        deflate = len(text.encode("utf-8")) > PLAIN_BYTES
    if deflate:
        packed = zlib.compress(text.encode("utf-8"), 9)
        data, data_type, encoding = (
            base64.b64encode(packed).decode("ascii"),
            "application/octet-stream",
            "deflate-base64",
        )
    else:
        data, data_type, encoding = text, "application/json", "json"
    style, script = _asset("space.css"), _asset("space.js")
    require("</style" not in style and "</script" not in script, "viewer asset closes its element")
    files = [source_name(space["source"]) for space in payload["spaces"]]
    title = files[0] if len(files) == 1 else f"{len(files)} files"
    page = _PAGE.format(
        title=escape(f"{title} - Kintsugi parameter space"),
        style=style,
        script=script,
        style_hash=_hash(style),
        script_hash=_hash(script),
        data_type=data_type,
        encoding=encoding,
        data=data,
    )
    size = len(page.encode("utf-8"))
    if size > CAP_BYTES:
        scope = "fewer --logic files" if rows is False else "--no-rows, or fewer --logic files"
        raise SchemaError(
            f"the page would be {size / 1e6:.1f} MB, above the {CAP_BYTES // 1000000} MB cap. "
            f"Export a smaller scope: {scope}."
        )
    return page
