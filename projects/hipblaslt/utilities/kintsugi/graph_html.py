# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Render optimization graphs as one offline page that holds the viewer and its graphs."""

from __future__ import annotations

import base64
import hashlib
import json
from html import escape
from pathlib import Path

from .graph import SCHEMA
from .schema import require

_VIEWER = Path(__file__).with_name("viewer")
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
<header id="toolbar">
  <strong id="title"></strong>
  <select id="run" aria-label="Report" hidden></select>
  <input id="search" type="search" placeholder="Search size, kernel, parameter or edit" aria-label="Search nodes">
  <span class="seg" id="tier" role="group" aria-label="Tier"></span>
  <span class="seg" id="evidence" role="group" aria-label="Evidence"></span>
  <label>Outcome <select id="status"></select></label>
  <label>Parameter <select id="family"></select></label>
  <label>Order <select id="order"></select></label>
  <details id="edge-menu"><summary>Edges</summary><div id="edge-types"></div></details>
  <button type="button" id="focus" aria-pressed="false" title="Show only the selected node's dependencies and effects">Focus</button>
  <span class="group">
    <button type="button" id="fit" title="Fit every column to the width">Fit</button>
    <button type="button" id="width" title="Fit problems to candidate edits to the width">Width</button>
    <button type="button" id="zoom-out" aria-label="Zoom out">&minus;</button>
    <button type="button" id="zoom-in" aria-label="Zoom in">+</button>
  </span>
  <span id="counts" role="status"></span>
  <button type="button" id="drawer-toggle" aria-expanded="true" aria-controls="drawer">Panel</button>
</header>
<div id="legend" aria-label="Legend: tier and evidence"></div>
<main>
  <svg id="canvas" role="application" aria-label="Optimization graph" tabindex="0">
    <g id="scene"><g id="headers"></g><g id="edges"></g><g id="nodes"></g></g>
  </svg>
  <aside id="drawer">
    <nav id="tabs">
      <button type="button" data-tab="structure" aria-pressed="true">Structure</button>
      <button type="button" data-tab="inspect" aria-pressed="false">Edit and inspect</button>
      <button type="button" data-tab="batch" aria-pressed="false">Run batch <span id="batch-count">0</span></button>
    </nav>
    <section id="structure"></section>
    <section id="inspect" hidden></section>
    <section id="batch" hidden></section>
  </aside>
</main>
<script type="application/json" id="graph-data">{data}</script>
<script>{script}</script>
</body>
</html>
"""


def _asset(name):
    """Return viewer asset `name` without surrounding whitespace, as it is inlined and hashed."""
    return (_VIEWER / name).read_text(encoding="utf-8").strip()


def _hash(text):
    """Return the CSP hash source (sha256-<base64>) of an inline element holding exactly `text`."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def json_data(graphs):
    """Serialize `graphs` as compact, key-sorted JSON that is safe inside a script element.

    `<`, `>`, `&`, U+2028 and U+2029 become `\\uXXXX` escapes, so the text cannot close its
    element or start markup, and `json.loads` still returns the same value. Sorted keys make the
    bytes repeatable. Raises ValueError on NaN or infinity.
    """
    text = json.dumps(
        graphs, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    for character in ("<", ">", "&", "\u2028", "\u2029"):
        text = text.replace(character, f"\\u{ord(character):04x}")
    return text


def render_html(graphs):
    """Return the HTML text of one offline page for a kintsugi.graph/2 graph or a list of them.

    The page embeds the viewer's CSS and JS and every graph as JSON; its Content-Security-Policy
    admits only those two inline elements, by hash, so it loads nothing. The viewer shows the first
    graph and offers a picker when there are several. Raises SchemaError for an empty list, an
    item that is not a kintsugi.graph/2 dict, or a viewer asset that would close its own element.
    """
    graphs = graphs if isinstance(graphs, list) else [graphs]
    require(graphs, "expected at least one optimization graph")
    for graph in graphs:
        require(
            isinstance(graph, dict) and graph.get("schema") == SCHEMA, f"expected a {SCHEMA} graph"
        )
    style, script = _asset("graph.css"), _asset("graph.js")
    require("</style" not in style and "</script" not in script, "viewer asset closes its element")
    title = graphs[0]["title"] if len(graphs) == 1 else f"{len(graphs)} optimization graphs"
    return _PAGE.format(
        title=escape(f"{title} - Kintsugi optimization graph"),
        style=style,
        script=script,
        style_hash=_hash(style),
        script_hash=_hash(script),
        data=json_data(graphs),
    )
