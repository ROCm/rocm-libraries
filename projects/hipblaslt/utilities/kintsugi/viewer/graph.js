// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Viewer for kintsugi.graph/2 documents; it reads only the JSON embedded in the page.
// State: `state` holds filters, selection, focus, tab, run mode and batch; `camera` the pan
//   (x, y) and zoom (k); `G` the index of the graph shown (index(), load()).
// Rendering: render() runs computeVisible() -> layout() -> draw(). Only nodes near the
//   viewport are in the DOM (drawView()); guards, quantities and outcomes follow the view
//   (drift()). A selection restyles in place (restyle()) unless focus changes the layout.
// Interaction: toolbar filters re-render; a click selects a node and fills the inspector,
//   which turns a chosen value into the command, patch and edit spec that test it; runtime
//   edits collect in the batch. window.kintsugiGraph offers the same actions to scripts.
"use strict";

(() => {
  const graphs = [].concat(JSON.parse(document.getElementById("graph-data").textContent));
  const $ = id => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const RUNTIME = "runtime",
    COMPILE = "compile_time";
  // Column titles and widths in px, left to right; COLUMN maps a node type to its column.
  const COLUMNS = [
    ["Problem", 176],
    ["Incumbent kernel", 172],
    ["Parameter", 230],
    ["Candidate edit", 500],
    ["Guards and quantities", 216],
    ["Outcome", 200],
  ];
  const COLUMN = {
    problem: 0,
    solution: 1,
    parameter: 2,
    edit: 3,
    constraint: 4,
    derived: 4,
    outcome: 5,
  };
  // Layout metrics in px: column gap, row pitch, node height, gap between kernel blocks,
  // height of a group label, estimated glyph width, tier badge width. DETAIL is the node count
  // in the drawn band above which nodes are drawn as bare boxes.
  const GAP = 44,
    ROW = 26,
    HEIGHT = 20,
    BLOCK = 16,
    GROUP = 14,
    CHAR = 6.7,
    BADGE = 58,
    DETAIL = 5000;
  // Outcome status: [label, CSS class, glyph].
  const STATUS = {
    win: ["Win", "s-win", "✓"],
    loss: ["Loss", "s-loss", "✗"],
    unresolved: ["Unresolved", "s-unresolved", "?"],
    skipped: ["Skipped by runtime", "s-stopped", "⊘"],
    error: ["Error", "s-stopped", "!"],
    illegal: ["Illegal", "s-stopped", "⊘"],
    blocked: ["Blocked", "s-stopped", "⊘"],
    queued: ["Queued, not measured", "s-idle", "·"],
    not_queued: ["Not queued", "s-idle", "·"],
    preview: ["Preview only", "s-idle", "~"],
    untested: ["Legal, needs a rebuild to test", "s-idle", "·"],
  };
  const TIERS = [
    ["both", "Both"],
    [RUNTIME, "Runtime"],
    [COMPILE, "Compile-time"],
  ];
  const EVIDENCE = [
    ["all", "All"],
    ["measured", "Measured"],
    ["analytical", "Analytical"],
    ["unmeasured", "Unmeasured"],
    ["blocked", "Blocked"],
  ];
  const ORDERS = [
    ["logic", "Logic file order"],
    ["occupancy", "Grid occupancy"],
    ["delta", "Best measured change"],
    ["forecast", "Best predicted change"],
    ["size", "Output size M x N"],
  ];
  // Edge type: [menu label, shown by default]. "unqueued" is a queue-stage blocked_by edge.
  const EDGES = {
    selects: ["Problem selects kernel", true],
    configures: ["Kernel configures parameter", true],
    proposes: ["Parameter proposes edit", true],
    blocked_by: ["Blocked by guard", true],
    unqueued: ["Left out of the queue", false],
    outcome: ["Edit outcome", true],
    satisfies: ["Satisfies guard", false],
    couples_to: ["Parameter couples to quantity", false],
    constrains: ["Guard constrains parameter", false],
    perturbs: ["Edit changes quantity", false],
    compile: ["Edges of compile-time edits", false],
  };
  const state = {
    selected: null,
    focus: false,
    tier: "both",
    evidence: "all",
    status: "all",
    family: "all",
    order: "logic",
    query: "",
    types: new Set(Object.keys(EDGES).filter(type => EDGES[type][1])),
    tab: "structure",
    mode: "preview",
    batch: new Map(),
  };
  const camera = { x: 0, y: 0, k: 1 };
  // Set by load() and render(): G (index of the graph shown), visible (ids laid out), positions
  // (id -> {x, y, w, column, ...}), scene (extent and floating groups), hood (the selection's
  // neighborhood), flow (non-floating ids by y), floating (ids that follow the view),
  // drawn (id -> element in the DOM), simple (bare-box mode), view (the drawn band),
  // floatingEdges ([path, edge] pairs moved with the floating nodes).
  let G,
    visible,
    positions,
    scene,
    hood,
    flow = [],
    floating = new Set(),
    drawn = new Map(),
    simple = false,
    view = null,
    floatingEdges = [];

  // DOM helpers ---------------------------------------------------------------

  // Create an HTML element. props: "class", "text" (set as textContent, never parsed as
  // markup), "on<event>" listeners, anything else an attribute (true as an empty one);
  // null and false skip a prop or a child. Children are flattened one level.
  function h(tag, props, ...children) {
    const element = document.createElement(tag);
    for (const [name, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (name === "class") element.className = value;
      else if (name === "text") element.textContent = value;
      else if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
      else element.setAttribute(name, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child != null && child !== false) element.append(child);
    }
    return element;
  }

  // Create an SVG element with these attributes and optional text content.
  function svg(tag, attributes, text) {
    const element = document.createElementNS(NS, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text != null) element.textContent = text;
    return element;
  }

  // Display formatters. All but brief print "none" for null.
  const percent = value =>
    value == null
      ? "none"
      : (value > 0 ? "+" : "") + value.toFixed(Math.abs(value) < 10 ? 2 : 1) + "%";
  const brief = value => (value > 0 ? "+" : "") + value.toFixed(Math.abs(value) < 10 ? 1 : 0) + "%";
  const number = value =>
    value == null
      ? "none"
      : Number.isInteger(value)
        ? value.toLocaleString("en-US")
        : Math.abs(value) >= 100
          ? value.toFixed(1)
          : value.toPrecision(3);
  const micro = value => (value == null ? "none" : number(value) + " µs");
  const bytes = value =>
    value == null
      ? "none"
      : value >= 2 ** 20
        ? number(value / 2 ** 20) + " MiB"
        : number(value) + " B";
  const show = value =>
    value == null
      ? "none"
      : typeof value === "object"
        ? JSON.stringify(value)
        : typeof value === "number"
          ? number(value)
          : String(value);
  // A stored value as compact JSON, which the patch command reads back.
  const valueText = value => JSON.stringify(value);
  // Quote a word for a POSIX shell, bare when every character is safe, else single-quoted.
  const quote = text =>
    /^[A-Za-z0-9_@%+=:,.\/-]+$/.test(text) ? text : "'" + text.replaceAll("'", "'\"'\"'") + "'";
  // [label, CSS class, glyph] of a status, with a neutral fallback for unknown ones.
  const statusOf = status => STATUS[status] || [status, "s-idle", "·"];
  const tierWord = tier => (tier === RUNTIME ? "RUNTIME" : "COMPILE-TIME");
  const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;

  function badge(status) {
    const [label, style, glyph] = statusOf(status);
    return h("span", { class: "status " + style }, h("b", { text: glyph }), label);
  }

  // Text badges whose titles carry the graph's description; `long` adds the tier's cost.
  function tierTag(tier, long) {
    const info = G.tiers.get(tier);
    return h(
      "span",
      { class: "tag tier-" + tier, title: info.description },
      h("i"),
      tierWord(tier),
      long && h("small", { text: info.cost }),
    );
  }

  function evidenceTag(kind) {
    const info = G.classes.get(kind);
    return h("span", { class: "tag ev-" + kind, title: info.description, text: info.badge });
  }

  function provenanceTag(name) {
    const info = G.provenances.get(name);
    return h("span", { class: "tag p-" + name, title: info.description, text: info.badge });
  }

  // A button that selects node `id`, labelled `text`, else the node's label, else the id.
  function link(id, text) {
    const node = G.nodes.get(id);
    return h("button", {
      type: "button",
      class: "link",
      text: text || (node ? node.label : id),
      onclick: () => select(id),
    });
  }

  // A table. Without `head`, each row's first cell is a row header. Falsy rows are dropped;
  // numbers are formatted and right-aligned, short strings do not wrap.
  function table(head, rows) {
    return h(
      "table",
      null,
      head &&
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            head.map(cell => h("th", { text: cell })),
          ),
        ),
      h(
        "tbody",
        null,
        rows.filter(Boolean).map(row =>
          h(
            "tr",
            null,
            row.map((cell, index) =>
              h(
                index || head ? "td" : "th",
                typeof cell === "number"
                  ? { class: "num" }
                  : typeof cell === "string" && cell.length < 14
                    ? { class: "short" }
                    : null,
                typeof cell === "number" ? number(cell) : cell,
              ),
            ),
          ),
        ),
      ),
    );
  }

  // A titled block of preformatted text with a Copy button that copies all of `text` (through
  // the Clipboard API, or a temporary textarea where it is missing or refused). The block
  // shows at most 60000 characters. `kind` is an extra CSS class ("command", "diff").
  function copyBlock(title, text, kind) {
    const button = h("button", {
      type: "button",
      text: "Copy",
      onclick: () => {
        const done = () => {
          button.textContent = "Copied";
          setTimeout(() => {
            button.textContent = "Copy";
          }, 1200);
        };
        if (navigator.clipboard && navigator.clipboard.writeText)
          navigator.clipboard.writeText(text).then(done, fallback);
        else fallback();
        function fallback() {
          const area = h("textarea", { text });
          document.body.append(area);
          area.select();
          document.execCommand("copy");
          area.remove();
          done();
        }
      },
    });
    const preview =
      text.length > 60000 ? text.slice(0, 60000) + "\n... copy for the complete text" : text;
    return h(
      "div",
      { class: "copy" + (kind ? " " + kind : "") },
      h("header", null, h("span", { text: title }), button),
      h("pre", { text: preview }),
    );
  }

  // Graph index -----------------------------------------------------------------

  // Build the lookup model for one graph. It holds nodes by id, outgoing and incoming edges,
  // edits by node and by owner (kernel, parameter and "problem:<row>"), commands, domains,
  // constraints, the problems a blocked_by edge names (rowBlocked) and the domain order.
  // Side effect: sets node.text, the lowercase string that search matches.
  function index(graph) {
    const model = {
      graph,
      nodes: new Map(),
      out: new Map(),
      incoming: new Map(),
      edits: new Map(),
      editsOf: new Map(),
      commands: new Map(),
      domains: new Map(),
      constraints: new Map(),
      rowBlocked: new Set(),
      tiers: new Map(graph.tiers.map(tier => [tier.name, tier])),
      provenances: new Map(graph.provenances.map(entry => [entry.name, entry])),
      classes: new Map(graph.evidence_classes.map(entry => [entry.name, entry])),
      order: new Map(),
    };
    for (const node of graph.nodes) {
      model.nodes.set(node.id, node);
      model.out.set(node.id, []);
      model.incoming.set(node.id, []);
    }
    for (const edge of graph.edges) {
      model.out.get(edge.source).push(edge);
      model.incoming.get(edge.target).push(edge);
      if (edge.type === "blocked_by" && edge.rows)
        edge.rows.forEach(row => model.rowBlocked.add("problem:" + row));
    }
    for (const edit of graph.edits) {
      model.edits.set(edit.node, edit);
      const owners = [edit.solution, edit.parameter, ...edit.rows.map(row => "problem:" + row)];
      for (const owner of owners) {
        if (!model.editsOf.has(owner)) model.editsOf.set(owner, []);
        model.editsOf.get(owner).push(edit);
      }
    }
    for (const command of graph.runnable_commands) model.commands.set(command.id, command);
    graph.parameter_domains.forEach((domain, place) => {
      model.domains.set(domain.name, domain);
      model.order.set(domain.name, place);
    });
    for (const constraint of graph.constraints) model.constraints.set(constraint.id, constraint);
    for (const node of graph.nodes) {
      const edit = model.edits.get(node.id);
      const words = [
        node.id,
        node.label,
        node.type,
        node.status,
        node.name,
        node.group,
        node.solution_id,
        node.solution_name,
        node.kernel_name,
        node.description,
        node.tier === RUNTIME ? "runtime" : "compile-time compile_time",
        node.provenance,
      ];
      if (node.type === "problem")
        words.push(`${node.m}x${node.n}x${node.k}`, `m${node.m} n${node.n} k${node.k}`);
      if (edit) words.push(edit.id, edit.selector, edit.param, edit.direction, edit.evidence.class);
      node.text = words.filter(Boolean).join(" ").toLowerCase();
    }
    return model;
  }

  // Exact rows a node belongs to; null when it is not tied to rows.
  const rowsOf = node => (node.rows ? new Set(node.rows) : null);

  // Intersect two row sets where null means any row; false when nothing is left.
  function restrict(rows, other) {
    if (!rows) return other;
    if (!other) return rows;
    const both = new Set([...rows].filter(row => other.has(row)));
    return both.size ? both : false;
  }

  // Ancestors and descendants of a node as {nodes, edges} sets, never crossing to another
  // exact row. A kernel shared by several rows connects them in the graph, but an edit of
  // one row is not upstream of its siblings.
  function neighborhood(start) {
    const nodes = new Set([start]),
      edges = new Set();
    // A guard or quantity is tied to every parameter it applies to; its own neighborhood
    // is the narrower set of edits it stopped or that change it, when there are any.
    const narrow = { constraint: "blocked_by", derived: "perturbs" }[G.nodes.get(start).type];
    const first =
      narrow && G.incoming.get(start).some(edge => edge.type === narrow) ? narrow : null;
    for (const forward of [false, true]) {
      const seen = new Set();
      const queue = [[start, rowsOf(G.nodes.get(start))]];
      while (queue.length) {
        const [id, rows] = queue.pop();
        for (const edge of (forward ? G.out : G.incoming).get(id)) {
          if (id === start && first && edge.type !== first) continue;
          const next = forward ? edge.target : edge.source;
          let allowed = restrict(rows, rowsOf(G.nodes.get(next)));
          if (allowed !== false && edge.rows) allowed = restrict(allowed, new Set(edge.rows));
          if (allowed === false) continue;
          edges.add(edge);
          const key = next + "|" + (allowed ? [...allowed].sort().join(",") : "*");
          if (seen.has(key)) continue;
          seen.add(key);
          nodes.add(next);
          queue.push([next, allowed]);
        }
      }
    }
    return { nodes, edges };
  }

  // Visibility and layout ---------------------------------------------------------

  function matches(id) {
    return !state.query || G.nodes.get(id).text.includes(state.query);
  }

  // Whether an edit passes the tier, evidence, outcome, parameter and search filters; the
  // search matches the edit, its parameter, its kernel or one of its problems.
  function passes(edit) {
    if (state.tier !== "both" && edit.tier !== state.tier) return false;
    if (state.evidence !== "all" && edit.evidence.class !== state.evidence) return false;
    if (state.status !== "all" && edit.status !== state.status) return false;
    if (state.family !== "all" && edit.param !== state.family) return false;
    if (!state.query) return true;
    return (
      [edit.node, edit.parameter, edit.solution].some(matches) ||
      edit.rows.some(row => matches("problem:" + row))
    );
  }

  // The set of node ids to lay out: edits that pass the filters with their kernel, parameter,
  // problems and outcome; unedited problems and parameters when no evidence or outcome filter
  // narrows the view (or, under "Blocked", those a guard stopped); then the guards and
  // quantities they touch. Focus keeps only the selection's neighborhood. Sets `hood`.
  function computeVisible() {
    const shown = new Set();
    const narrowed = state.evidence !== "all" || state.status !== "all";
    const refused = state.evidence === "blocked" && state.status === "all";
    for (const edit of G.graph.edits) {
      if (!passes(edit)) continue;
      [edit.node, edit.parameter, edit.solution, "outcome:" + edit.status].forEach(id =>
        shown.add(id),
      );
      edit.rows.forEach(row => shown.add("problem:" + row));
    }
    for (const node of G.graph.nodes) {
      if (node.type === "problem" && !shown.has(node.id)) {
        const wanted =
          (!narrowed && state.family === "all") || (refused && G.rowBlocked.has(node.id));
        if (wanted && (matches(node.id) || matches(node.solution))) {
          shown.add(node.id);
          shown.add(node.solution);
        }
      }
    }
    for (const node of G.graph.nodes) {
      if (node.type !== "parameter" || !shown.has(node.solution)) continue;
      const used = (G.editsOf.get(node.id) || []).some(edit => shown.has(edit.node));
      const stopped = G.out.get(node.id).some(edge => edge.type === "blocked_by");
      const tier = state.tier === "both" || node.tier === state.tier;
      const family = state.family === "all" || node.name === state.family;
      const found =
        !state.query ||
        matches(node.id) ||
        matches(node.solution) ||
        node.rows.some(row => matches("problem:" + row));
      if (used || (tier && family && found && (!narrowed || (refused && stopped))))
        shown.add(node.id);
    }
    // A guard or quantity is shown with what it touches, so a tier brings only its own.
    for (const edge of G.graph.edges) {
      const kind = G.nodes.get(edge.target).type;
      if ((kind === "constraint" || kind === "derived") && shown.has(edge.source))
        shown.add(edge.target);
    }
    // A guard that no edit reached touches nothing; an unfiltered view still names it.
    if (!narrowed && state.family === "all" && !state.query)
      for (const node of G.graph.nodes)
        if (COLUMN[node.type] === 4 && (state.tier === "both" || node.tier === state.tier))
          shown.add(node.id);
    hood = state.selected ? neighborhood(state.selected) : null;
    if (state.focus && hood) {
      for (const id of [...shown]) if (!hood.nodes.has(id)) shown.delete(id);
      shown.add(state.selected);
    }
    return shown;
  }

  // Sort key of a kernel block under state.order: the least grid occupancy, M x N, measured
  // or predicted change over its rows and edits, else its logic slot. Missing values sort last.
  function orderKey(solution) {
    const rows = solution.rows.map(row => G.nodes.get("problem:" + row)).filter(Boolean);
    const edits = G.editsOf.get(solution.id) || [];
    const least = values => (values.length ? Math.min(...values) : Infinity);
    if (state.order === "occupancy")
      return least(
        rows.map(row => row.launch && row.launch.grid_occupancy).filter(value => value != null),
      );
    if (state.order === "size") return Math.min(...rows.map(row => row.m * row.n));
    if (state.order === "delta")
      return least(
        edits
          .map(edit => edit.measurement && edit.measurement.delta_pct)
          .filter(value => value != null),
      );
    if (state.order === "forecast")
      return least(
        edits.map(edit => edit.prediction.expected_delta_pct).filter(value => value != null),
      );
    return solution.solution_index;
  }

  // Label of a compile-time edit chip, marked when blocked and with its forecast when analytical.
  function chipText(edit) {
    const value = valueText(edit.to);
    if (edit.evidence.class === "blocked") return "⊘ " + value;
    if (edit.evidence.class === "analytical")
      return value + " ≈" + brief(edit.prediction.expected_delta_pct);
    return value;
  }

  // Place every visible node; sets positions, floating, flow and scene. Kernel blocks stack
  // in orderKey order. A runtime parameter spans one row per edit; a structural parameter's
  // value chips wrap across the edit column. A kernel and its problems centre on a short
  // block and start at its first parameter on a tall one. Guards, quantities and outcomes
  // float (drift() sets their y). Visible ids that got no place are dropped from `visible`.
  function layout() {
    positions = new Map();
    const left = [];
    let cursor = 0;
    for (const [, width] of COLUMNS) {
      left.push(cursor);
      cursor += width + GAP;
    }
    const place = (id, y, more) => {
      const column = COLUMN[G.nodes.get(id).type];
      positions.set(id, { x: left[column], y, w: COLUMNS[column][1], column, ...more });
    };
    const solutions = G.graph.nodes.filter(
      node => node.type === "solution" && visible.has(node.id),
    );
    solutions.sort(
      (first, second) =>
        orderKey(first) - orderKey(second) || first.solution_index - second.solution_index,
    );
    const start = left[3],
      end = left[3] + COLUMNS[3][1];
    let y = 0;
    for (const solution of solutions) {
      const problems = solution.rows.map(row => "problem:" + row).filter(id => visible.has(id));
      const parameters = G.out
        .get(solution.id)
        .filter(edge => edge.type === "configures" && visible.has(edge.target))
        .map(edge => G.nodes.get(edge.target));
      const top = y;
      let group = null,
        first = null;
      for (const parameter of parameters) {
        const edits = (G.editsOf.get(parameter.id) || []).filter(edit => visible.has(edit.node));
        if (parameter.tier === RUNTIME) {
          // Named only beside structural parameters, which have group names of their own.
          const label = G.groups.size && group == null ? "Launch parameters" : null;
          if (label) y += GROUP;
          group = RUNTIME;
          edits.sort((one, other) => one.exact_index - other.exact_index);
          edits.forEach((edit, offset) => place(edit.node, y + offset * ROW));
          const count = Math.max(1, edits.length);
          place(parameter.id, y + ((count - 1) / 2) * ROW, {
            group: label,
            lift: ((count - 1) / 2) * ROW,
          });
          if (first == null) first = y;
          y += count * ROW;
          continue;
        }
        // Values of a structural parameter sit beside it, wrapping within the column.
        const label = parameter.group !== group ? G.groups.get(parameter.group) : null;
        if (label) y += GROUP;
        group = parameter.group;
        if (first == null) first = y;
        place(parameter.id, y, { group: label });
        let x = start,
          line = 0;
        for (const edit of edits) {
          const width = Math.min(170, Math.max(30, chipText(edit).length * 6.3 + 16));
          if (x + width > end && x > start) {
            x = start;
            line += 1;
          }
          positions.set(edit.node, { x, y: y + line * ROW, w: width, column: 3, chip: true });
          x += width + 4;
        }
        y += (line + 1) * ROW;
      }
      const used = Math.max(y - top, ROW);
      const height = Math.max(used, problems.length * ROW);
      // A short block centres its kernel; a tall one keeps it at the first row in view.
      const anchor = used <= 8 * ROW ? top + (height - ROW) / 2 : first == null ? top : first;
      const span = problems.length * ROW;
      const origin = used <= 8 * ROW ? top + (height - span) / 2 : anchor;
      problems.forEach((id, offset) => place(id, origin + offset * ROW));
      place(solution.id, anchor);
      y = top + Math.max(height, span) + BLOCK;
    }
    floating = new Set();
    const groups = [
      G.graph.nodes.filter(node => COLUMN[node.type] === 4 && visible.has(node.id)),
      G.graph.nodes.filter(node => node.type === "outcome" && visible.has(node.id)),
    ];
    const height = Math.max(y - BLOCK, ...groups.map(group => group.length * ROW), ROW);
    groups.forEach(group =>
      group.forEach(node => {
        place(node.id, 0);
        floating.add(node.id);
      }),
    );
    for (const id of [...visible]) if (!positions.has(id)) visible.delete(id);
    flow = [...visible]
      .filter(id => !floating.has(id))
      .map(id => ({ id, y: positions.get(id).y }))
      .sort((one, other) => one.y - other.y);
    scene = { width: cursor - GAP, height, left, groups, reading: left[4] - GAP / 2 };
  }

  // The few guards, quantities and outcomes connect to edits all over a tall graph, so
  // they ride along with the viewport instead of sitting where nobody is looking.
  // Rewrites the y of each floating node in `positions`.
  function drift() {
    const top = -camera.y / camera.k,
      height = $("canvas").clientHeight / camera.k;
    for (const group of scene.groups) {
      const span = group.length * ROW;
      // Centred in the view, or, when taller than the view, sliding through it as the
      // reader pans from the top of the graph to its end, so that every row can be reached.
      const slide = Math.max(0, Math.min(1, top / Math.max(1, scene.height - height)));
      const wanted = span <= height ? top + (height - span) / 2 : top - (span - height) * slide;
      const start = Math.max(0, Math.min(wanted, scene.height - span));
      group.forEach((node, offset) => {
        positions.get(node.id).y = start + offset * ROW;
      });
    }
  }

  // Move the drawn floating nodes and their edges to the view, without a redraw.
  function placeFloating() {
    drift();
    for (const id of floating) {
      const element = drawn.get(id);
      if (element) element.setAttribute("transform", transformOf(id));
    }
    for (const [element, edge] of floatingEdges) element.setAttribute("d", wire(edge));
  }

  // Transform of a node's group, in which local y 0 is the vertical centre of its box.
  const transformOf = id => {
    const spot = positions.get(id);
    return `translate(${spot.x} ${spot.y + HEIGHT / 2})`;
  };

  // SVG path of an edge: a cubic from the right side of the source to the left side of the
  // target, mirrored when the target's column is to the left.
  function wire(edge) {
    const from = positions.get(edge.source),
      to = positions.get(edge.target);
    const forward = from.column <= to.column;
    const x1 = forward ? from.x + from.w : from.x,
      x2 = forward ? to.x : to.x + to.w;
    const y1 = from.y + HEIGHT / 2,
      y2 = to.y + HEIGHT / 2;
    const bend = Math.max(24, Math.abs(x2 - x1) * 0.45) * (forward ? 1 : -1);
    return `M${x1} ${y1}C${x1 + bend} ${y1} ${x2 - bend} ${y2} ${x2} ${y2}`;
  }

  // Drawing -----------------------------------------------------------------------

  // Truncate text with an ellipsis to fit `width` px at CHAR px per character.
  function clip(text, width) {
    const limit = Math.max(4, Math.floor(width / CHAR));
    return text.length > limit ? text.slice(0, limit - 1) + "…" : text;
  }

  // [label, aside] of a node drawn as a labelled box. The aside is a short right-aligned
  // note (size and occupancy, row count, failed checks, or edits shown for an outcome).
  function annotate(node) {
    if (node.type === "problem") {
      const occupancy = node.launch && node.launch.grid_occupancy;
      const batch = node.batch === 1 ? "" : ` b${node.batch}`;
      return [
        `${node.m}x${node.n}x${node.k}${batch}`,
        occupancy == null ? "" : number(occupancy) + "/CU",
      ];
    }
    if (node.type === "solution") return [node.label, plural(node.rows.length, "row")];
    if (node.type === "parameter") {
      if (node.tier === RUNTIME) return [node.label, node.supported === false ? "fixed" : ""];
      return [node.label, node.reason ? "n/a" : ""];
    }
    if (node.type === "constraint") {
      const record = G.constraints.get(node.id);
      const reached = record.passed + record.failed > 0;
      return [node.label, record.failed ? "✗ " + record.failed : reached ? "" : "not run"];
    }
    if (node.type === "outcome") {
      let count = 0;
      for (const edit of G.graph.edits)
        if (edit.status === node.status && visible.has(edit.node)) count += 1;
      return [node.label, String(count)];
    }
    return [node.label, ""];
  }

  // The pills of a runtime edit, right to left: what a GPU run says, then what a model says.
  // Each is [evidence kind, text, status class, icon or null].
  function pills(edit) {
    const proof = edit.evidence,
      status = statusOf(edit.status);
    const found = [];
    if (proof.class === "measured")
      found.push(["measured", "MEASURED " + brief(proof.measured.delta_pct), status[1], status[2]]);
    else if (proof.class === "blocked") found.push(["blocked", "BLOCKED", "s-stopped", "⊘"]);
    else if (proof.measured.status === "preview")
      found.push(["unmeasured", "PREVIEW ONLY", "s-idle", null]);
    else found.push(["unmeasured", "UNMEASURED", "s-idle", null]);
    if (proof.analytical.status === "predicted")
      found.push(["analytical", "PREDICTED ≈" + brief(proof.analytical.delta_pct), "", null]);
    return found;
  }

  // Lines of a node's hover title: id, tier and cost, then the provenance of a node, or the
  // change and its static, CPU-model and GPU evidence for an edit.
  function describe(node, edit) {
    const lines = [node.id, `${tierWord(node.tier)}: ${G.tiers.get(node.tier).cost}`];
    if (!edit) {
      lines.push(G.provenances.get(node.provenance).label);
      if (node.reason) lines.push(node.reason);
      return lines;
    }
    const proof = edit.evidence;
    lines.push(`${edit.param} ${valueText(edit.from)} -> ${valueText(edit.to)}`);
    if (proof.static)
      lines.push(
        (proof.static.stage === "queue" ? "Not queued: " : "BLOCKED: ") + proof.static.reason,
      );
    if (proof.analytical.status === "predicted")
      lines.push(
        `PREDICTED by ${proof.analytical.model}: ${percent(proof.analytical.delta_pct)} (CPU model, not a measurement)`,
      );
    else lines.push("No forecast: " + proof.analytical.detail);
    if (proof.measured.status === "measured")
      lines.push(
        `MEASURED on a GPU: ${percent(proof.measured.delta_pct)}, ${proof.measured.decision}`,
      );
    else lines.push(proof.measured.detail || "Not measured on a GPU yet.");
    return lines;
  }

  // CSS classes of a node's group, including selected, dim (outside the selection's
  // neighborhood) and picked (a runtime edit in the batch).
  function nodeClass(node) {
    const classes = ["node", "t-" + node.type, "tier-" + node.tier, "p-" + node.provenance];
    if (node.evidence) classes.push("ev-" + node.evidence);
    if (node.status) classes.push(statusOf(node.status)[1]);
    if (node.id === state.selected) classes.push("selected");
    if (hood && !hood.nodes.has(node.id)) classes.push("dim");
    const edit = G.edits.get(node.id);
    if (edit && edit.tier === RUNTIME && state.batch.has(edit.selector)) classes.push("picked");
    return classes.join(" ");
  }

  // The tier badge inside a node: a box holding the tier mark and word.
  function tierBadge(tier) {
    const group = svg("g", { class: "badge", transform: "translate(8 0)" });
    group.append(svg("rect", { y: -7.5, width: BADGE - 6, height: 15, rx: 2 }));
    group.append(
      svg("rect", { class: "mark tier-" + tier, x: 3, y: -3, width: 6, height: 6, rx: 1 }),
    );
    group.append(svg("text", { x: 12, y: 3.2 }, tier === RUNTIME ? "RUNTIME" : "COMPILE"));
    return group;
  }

  // Build the SVG group of a node at its position, with ring (hover and selection), body and tier
  // stripe, then by kind a chip, a runtime edit row (badge, glyph, label, evidence pills and
  // a batch dot) or a label and aside. In bare-box mode (`simple`) only the boxes. The
  // aria-label and title say in words what the marks show.
  function drawNode(node) {
    const spot = positions.get(node.id);
    const edit = G.edits.get(node.id);
    const group = svg("g", {
      class: nodeClass(node),
      transform: transformOf(node.id),
      "data-id": node.id,
      "data-tier": node.tier,
      role: "button",
      tabindex: -1,
    });
    group.append(
      svg("rect", {
        class: "ring",
        x: -3,
        y: -HEIGHT / 2 - 3,
        width: spot.w + 6,
        height: HEIGHT + 6,
        rx: 5,
      }),
      svg("rect", { class: "body", y: -HEIGHT / 2, width: spot.w, height: HEIGHT, rx: 3 }),
      svg("rect", { class: "stripe", y: -HEIGHT / 2, width: 4, height: HEIGHT, rx: 1 }),
    );
    if (simple) return group;
    let spoken;
    if (spot.chip) {
      const text = chipText(edit);
      group.append(svg("text", { x: 9, y: 4 }, text));
      spoken = `${G.classes.get(edit.evidence.class).badge}, ${edit.label} ${valueText(edit.from)} to ${text}`;
    } else if (edit) {
      const shape = G.nodes.get(edit.problem);
      const label = `${edit.label} ${edit.from}→${edit.to}  ${shape.m}x${shape.n}x${shape.k}`;
      const [, style, glyph] = statusOf(edit.status);
      group.append(tierBadge(RUNTIME));
      group.append(svg("text", { class: "glyph", x: BADGE + 14, y: 4 }, glyph));
      let right = spot.w - 5;
      const words = [];
      for (const [kind, text, tone, icon] of pills(edit)) {
        const width = Math.max(36, text.length * 5.8 + (icon ? 22 : 12));
        const pill = svg("g", {
          class: `pill ${kind} ${tone}`,
          transform: `translate(${right - width} 0)`,
        });
        pill.append(svg("rect", { y: -7.5, width, height: 15, rx: 7.5 }));
        if (icon) pill.append(svg("text", { class: "icon", x: 6, y: 3.5 }, icon));
        pill.append(svg("text", { x: icon ? 17 : 6, y: 3 }, text));
        group.append(pill);
        right -= width + 4;
        words.push(text);
      }
      group.append(svg("circle", { class: "pick", cx: right - 2, cy: 0, r: 3 }));
      group.append(svg("text", { x: BADGE + 24, y: 4 }, clip(label, right - (BADGE + 24) - 10)));
      spoken = `${label}, ${words.reverse().join(", ")}, ${style.slice(2)}`;
    } else {
      const [label, aside] = annotate(node);
      let indent = 10;
      if (node.type === "parameter") {
        group.append(tierBadge(node.tier));
        indent = BADGE + 12;
      } else if (node.status) {
        group.append(svg("text", { class: "glyph", x: 13, y: 4 }, statusOf(node.status)[2]));
        indent = 22;
      }
      const room = spot.w - indent - 8 - aside.length * CHAR - (aside ? 8 : 0);
      group.append(svg("text", { x: indent, y: 4 }, clip(label, room)));
      if (aside) group.append(svg("text", { class: "aside", x: spot.w - 6, y: 4 }, aside));
      spoken = label + (aside ? ", " + aside : "");
    }
    group.setAttribute("aria-label", `${node.type}, ${tierWord(node.tier)}: ${spoken}`);
    group.append(svg("title", {}, describe(node, edit).join("\n")));
    return group;
  }

  // Whether the edge menu shows this edge. Edges of compile-time edits are thousands of
  // short hops, so they are drawn only when asked for, or lit.
  function wanted(edge) {
    const kind = edge.type === "blocked_by" && edge.stage === "queue" ? "unqueued" : edge.type;
    if (!state.types.has(kind)) return false;
    return edge.tier === RUNTIME || edge.type === "configures" || state.types.has("compile");
  }

  // Redraw the edges of the drawn, non-floating nodes. Those in the selection's neighborhood
  // are lit and drawn last (on top); others only when wanted or in focus mode.
  // Rebuilds floatingEdges.
  function drawEdges() {
    const plain = [],
      bright = [],
      seen = new Set();
    floatingEdges = [];
    const consider = edge => {
      if (seen.has(edge) || !positions.has(edge.source) || !positions.has(edge.target)) return;
      seen.add(edge);
      const lit = hood && hood.edges.has(edge);
      if (!lit && !state.focus && !wanted(edge)) return;
      const classes = ["edge", "e-" + edge.type, "p-" + edge.provenance, "tier-" + edge.tier];
      if (edge.type === "outcome") classes.push(statusOf(edge.status)[1]);
      if (lit) classes.push("lit");
      else if (hood) classes.push("dim");
      const path = svg("path", { class: classes.join(" "), d: wire(edge) });
      const words = [
        edge.type.replace("_", " "),
        G.provenances.get(edge.provenance).label.toLowerCase(),
        edge.reason,
      ];
      path.append(svg("title", {}, words.filter(Boolean).join(": ")));
      (lit ? bright : plain).push(path);
      if (floating.has(edge.source) || floating.has(edge.target)) floatingEdges.push([path, edge]);
    };
    for (const id of drawn.keys()) {
      if (floating.has(id)) continue;
      G.out.get(id).forEach(consider);
      G.incoming.get(id).forEach(consider);
    }
    $("edges").replaceChildren(...plain, ...bright);
  }

  // Draw the nodes in and around the viewport. A tall graph has thousands of them; the
  // page holds only those a reader can see, and redraws as the view leaves that band.
  // `force` redraws every node; otherwise elements are reused while the detail level holds.
  // Returns false, drawing nothing, when the current band still covers the view.
  function drawView(force) {
    const canvas = $("canvas");
    const top = -camera.y / camera.k,
      bottom = (canvas.clientHeight - camera.y) / camera.k;
    if (!force && view && top >= view.top + view.slack && bottom <= view.bottom - view.slack)
      return false;
    const margin = Math.max(600, bottom - top);
    view = { top: top - margin, bottom: bottom + margin, slack: margin / 2 };
    let low = 0,
      high = flow.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (flow[middle].y < view.top) low = middle + 1;
      else high = middle;
    }
    const ids = [];
    for (let place = low; place < flow.length && flow[place].y <= view.bottom; place++)
      ids.push(flow[place].id);
    // With too many nodes to read, draw each as a bare box until the reader zooms in.
    const plain = ids.length > DETAIL;
    const reuse = !force && plain === simple;
    drift();
    const next = new Map();
    for (const id of [...ids, ...floating]) {
      let element = reuse ? drawn.get(id) : null;
      if (!element) {
        simple = plain && !floating.has(id);
        element = drawNode(G.nodes.get(id));
      } else if (floating.has(id)) element.setAttribute("transform", transformOf(id));
      next.set(id, element);
    }
    simple = plain;
    drawn = next;
    // A group's name sits above its first parameter, as an element of its own. A node
    // is exactly its box, so a click on its middle always lands on it.
    const labels = [];
    for (const id of plain ? [] : ids) {
      const spot = positions.get(id);
      if (spot.group)
        labels.push(
          svg(
            "text",
            { class: "grouplabel", x: spot.x, y: spot.y - (spot.lift || 0) - 4 },
            spot.group,
          ),
        );
    }
    $("nodes").replaceChildren(...next.values(), ...labels);
    drawEdges();
    return true;
  }

  // A selection changes emphasis, not layout. Restyle the nodes in place so that a
  // second click lands on the same element.
  function restyle() {
    hood = state.selected ? neighborhood(state.selected) : null;
    for (const [id, element] of drawn) element.setAttribute("class", nodeClass(G.nodes.get(id)));
    drawEdges();
  }

  // Redraw the column headers with their counts, the nodes in view and the edit counts.
  function draw() {
    $("headers").replaceChildren(
      ...COLUMNS.map(([title], column) => {
        let count = 0;
        for (const id of visible) if (positions.get(id).column === column) count += 1;
        return svg(
          "text",
          { class: "header", x: scene.left[column], y: -22 },
          `${title} (${count})`,
        );
      }),
    );
    drawView(true);
    const classes = {};
    let shown = 0;
    for (const edit of G.graph.edits) {
      if (!visible.has(edit.node)) continue;
      shown += 1;
      classes[edit.evidence.class] = (classes[edit.evidence.class] || 0) + 1;
    }
    const parts = EVIDENCE.slice(1)
      .filter(([key]) => classes[key])
      .map(([key, label]) => `${classes[key]} ${label.toLowerCase()}`);
    $("counts").textContent =
      `${shown} of ${G.graph.edits.length} edits` + (parts.length ? ": " + parts.join(", ") : "");
  }

  // Clamp the camera, apply it to the scene and redraw the band or move the floating nodes.
  function applyCamera() {
    // Panning stops while a strip of the graph is still in view, so it cannot be lost.
    const canvas = $("canvas"),
      keep = 96;
    const hold = (value, size, span) =>
      Math.min(Math.max(size - keep, keep), Math.max(keep - span * camera.k, value));
    camera.x = hold(camera.x, canvas.clientWidth, scene.width);
    camera.y = hold(camera.y, canvas.clientHeight, scene.height);
    $("scene").setAttribute("transform", `translate(${camera.x} ${camera.y}) scale(${camera.k})`);
    if (!drawView(false)) placeFloating();
  }

  // Fit every column to the width, or only the columns a reader starts with, problem to
  // candidate edit. A graph taller than the view keeps that scale and starts at its top.
  function fit(whole) {
    const canvas = $("canvas");
    const width = canvas.clientWidth - 32,
      height = canvas.clientHeight - 64;
    const across = width / (whole ? scene.width : scene.reading);
    camera.k = Math.max(0.2, Math.min(1.5, whole ? across : Math.max(across, 0.55)));
    const tall = scene.height * camera.k > height;
    camera.x = whole ? Math.max(16, (canvas.clientWidth - scene.width * camera.k) / 2) : 16;
    camera.y = tall ? 48 : Math.max(48, (canvas.clientHeight - scene.height * camera.k) / 2 + 12);
    applyCamera();
  }

  // Scale by `factor` about canvas point (x, y), the centre by default, within 0.03 to 4.
  function zoom(factor, x, y) {
    const canvas = $("canvas");
    const px = x == null ? canvas.clientWidth / 2 : x,
      py = y == null ? canvas.clientHeight / 2 : y;
    const k = Math.max(0.03, Math.min(4, camera.k * factor));
    camera.x = px + ((camera.x - px) * k) / camera.k;
    camera.y = py + ((camera.y - py) * k) / camera.k;
    camera.k = k;
    applyCamera();
  }

  // Pan so that node `id` is in view, if it is off screen or near the top or bottom edge.
  function reveal(id) {
    const spot = positions.get(id);
    if (!spot) return;
    const canvas = $("canvas");
    const x = spot.x * camera.k + camera.x,
      y = spot.y * camera.k + camera.y;
    if (x < 0 || x + spot.w * camera.k > canvas.clientWidth)
      camera.x = Math.min(16, canvas.clientWidth / 2 - (spot.x + spot.w / 2) * camera.k);
    if (y < 40 || y > canvas.clientHeight - 40)
      camera.y = canvas.clientHeight / 2 - spot.y * camera.k;
    applyCamera();
  }

  // Recompute visibility and layout and redraw. `refit` fits every column when the graph is
  // at most 1/0.62 times the canvas width, else the problem to edit columns.
  function render(refit) {
    visible = computeVisible();
    layout();
    draw();
    if (refit) fit(scene.width * 0.62 <= $("canvas").clientWidth);
    else applyCamera();
  }

  // Make the toolbar controls show `state`.
  function sync() {
    for (const [id, key] of [
      ["tier", "tier"],
      ["evidence", "evidence"],
    ])
      for (const button of $(id).querySelectorAll("button"))
        button.setAttribute("aria-pressed", String(button.dataset.value === state[key]));
    $("status").value = state.status;
    $("family").value = state.family;
    $("order").value = state.order;
    $("search").value = state.query;
  }

  // Select node `id` (null clears) and show it in the inspector. `focus` true or false sets
  // focus mode; undefined keeps it. A selection the filters hide clears them and lays out
  // again. Otherwise it lays out again when focus is or was on, else restyles in place.
  function select(id, focus) {
    const focused = state.focus;
    state.selected = id && G.nodes.has(id) ? id : null;
    if (focus != null) state.focus = focus && Boolean(state.selected);
    if (!state.selected) state.focus = false;
    $("focus").setAttribute("aria-pressed", String(state.focus));
    $("focus").disabled = !state.selected;
    if (state.selected) showTab("inspect");
    if (state.selected && !state.focus && !visible.has(state.selected)) {
      // A link can point at a node the current filters hide, so show everything again.
      Object.assign(state, {
        tier: "both",
        evidence: "all",
        status: "all",
        family: "all",
        query: "",
      });
      sync();
      render(false);
    } else if (state.focus || focused) render(true);
    else restyle();
    if (state.selected) reveal(state.selected);
    renderInspector();
  }

  // Runtime commands ----------------------------------------------------------------

  // The target when none is chosen: neutral, or the alternative when already neutral.
  const defaultTarget = (domain, from) =>
    from === domain.neutral ? domain.alternative : domain.neutral;

  // The edit spec's direction: removal or addition of a directional setting, else change.
  function direction(domain, from, to) {
    if (domain.directional && to === domain.neutral) return "removal";
    if (domain.directional && from === domain.neutral) return "addition";
    return "change";
  }

  // One shell line: the template's prefix, then the program and `parts`, each quoted.
  const shell = parts => {
    const template = G.graph.command_template;
    return template.shell_prefix + [...template.program, ...parts].map(quote).join(" ");
  };

  // Commands for items ({row, param, from, to, edit}) as [{edits, preview, measure}].
  // One command can retarget a parameter to a single value, so edits that need
  // different targets for the same parameter go to separate commands; a default
  // target needs no --target.
  function compose(items) {
    const template = G.graph.command_template;
    const choices = new Map();
    for (const item of items) {
      const domain = G.domains.get(item.param);
      const choice = item.to === defaultTarget(domain, item.from) ? "" : String(item.to);
      if (!choices.has(item.param)) choices.set(item.param, new Map());
      const groups = choices.get(item.param);
      if (!groups.has(choice)) groups.set(choice, []);
      groups.get(choice).push(item);
    }
    const names = [...choices.keys()].sort();
    const count = Math.max(0, ...names.map(name => choices.get(name).size));
    const commands = [];
    for (let position = 0; position < count; position++) {
      const targets = [],
        chosen = [];
      for (const name of names) {
        const entry = [...choices.get(name)][position];
        if (!entry) continue;
        if (entry[0]) targets.push("--target", `${name}=${entry[0]}`);
        chosen.push(...entry[1]);
      }
      chosen.sort(
        (first, second) => first.row - second.row || first.param.localeCompare(second.param),
      );
      const stem =
        chosen.length === 1 ? `edit-${chosen[0].row}-${chosen[0].param}` : `batch-${position + 1}`;
      const base = [
        "run",
        ...template.plan,
        ...targets,
        ...chosen.flatMap(item => [template.edit_option, `${item.row}:${item.param}`]),
      ];
      const outputs = name => ["--output", name + ".json", "--html", stem + ".html"];
      commands.push({
        edits: chosen.map(item => `${item.row}:${item.param}`),
        preview: shell([...base, ...template.preview, ...outputs(stem + ".preview")]),
        measure: shell([...base, ...template.measure, ...outputs(stem)]),
      });
    }
    return commands;
  }

  // A batch item for a runtime edit, with target `to` or the planned one.
  function itemOf(edit, to) {
    return {
      row: edit.exact_index,
      param: edit.param,
      from: edit.from,
      to: to == null ? edit.to : to,
      edit,
    };
  }

  // The runtime edit spec of items: per edit its problem, kernel, change, the planned edit
  // and its evidence when the target is the planned one, and the bench and overlay forms.
  function editSpec(items) {
    const source = G.graph.source;
    return {
      graph_schema: G.graph.schema,
      kind: "edit_spec",
      tier: RUNTIME,
      arch: source.arch,
      logic_file: source.logic_file,
      logic_sha256: source.logic_sha256,
      edits: items.map(item => {
        const domain = G.domains.get(item.param);
        const shape = G.nodes.get("problem:" + item.row);
        const planned = item.edit && item.edit.to === item.to;
        return {
          selector: `${item.row}:${item.param}`,
          exact_index: item.row,
          problem: { m: shape.m, n: shape.n, k: shape.k, batch: shape.batch },
          solution_index: G.nodes.get(shape.solution).solution_index,
          solution_id: G.nodes.get(shape.solution).solution_id,
          parameter: item.param,
          from: item.from,
          to: item.to,
          direction: direction(domain, item.from, item.to),
          planned_edit_id: planned ? item.edit.id : null,
          status: planned ? item.edit.status : "unplanned",
          evidence: planned ? item.edit.evidence : null,
          bench_override: [domain.bench_option, String(item.to)],
          tuning_overlay: { [domain.cache_column]: item.to },
        };
      }),
    };
  }

  // The agent subgraph of `ids`: the union of their neighborhoods, nodes without the
  // viewer-only text and logic_text, and the commands composed from `items`.
  function context(ids, items) {
    const nodes = new Set(),
      edges = new Set();
    for (const id of ids) {
      const part = neighborhood(id);
      part.nodes.forEach(node => nodes.add(node));
      part.edges.forEach(edge => edges.add(edge));
    }
    const strip = ({ text, logic_text, ...node }) => node;
    return {
      graph_schema: G.graph.schema,
      kind: "subgraph",
      focus: ids,
      source: G.graph.source,
      nodes: G.graph.nodes.filter(node => nodes.has(node.id)).map(strip),
      edges: G.graph.edges.filter(edge => edges.has(edge)),
      edits: G.graph.edits.filter(edit => nodes.has(edit.node)),
      parameter_domains: G.graph.parameter_domains,
      commands: items && items.length ? compose(items) : [],
    };
  }

  // Structural recipes ----------------------------------------------------------------

  // The same unified diff the patch command writes: line operations on the solution's
  // lines, with three lines of context and neighbouring operations sharing a hunk.
  // block: {line (1-based number of text[0]), before, text, after}, the context lines
  // around the solution; operations: [index in text, lines removed, lines added].
  function unifiedDiff(path, block, operations) {
    const context = 3;
    const lines = [...block.before, ...block.text, ...block.after];
    const origin = block.line - 1 - block.before.length;
    const moved = operations.map(([at, removed, added]) => [
      at + block.before.length,
      removed,
      added,
    ]);
    const groups = [];
    for (const operation of moved) {
      const last = groups.length ? groups[groups.length - 1] : null;
      const previous = last && last[last.length - 1];
      if (previous && operation[0] - (previous[0] + previous[1]) <= 2 * context)
        last.push(operation);
      else groups.push([operation]);
    }
    const output = [`--- a/${path}`, `+++ b/${path}`];
    let shift = 0;
    for (const group of groups) {
      const first = Math.max(0, group[0][0] - context);
      const tail = group[group.length - 1];
      const last = Math.min(lines.length, tail[0] + tail[1] + context);
      const body = [];
      let cursor = first,
        added = 0,
        removed = 0;
      for (const [at, count, fresh] of group) {
        for (const line of lines.slice(cursor, at)) body.push(" " + line);
        for (const line of lines.slice(at, at + count)) body.push("-" + line);
        for (const line of fresh) body.push("+" + line);
        cursor = at + count;
        added += fresh.length;
        removed += count;
      }
      for (const line of lines.slice(cursor, last)) body.push(" " + line);
      const old = last - first;
      output.push(
        `@@ -${origin + first + 1},${old} +${origin + first + 1 + shift},${old - removed + added} @@`,
        ...body,
      );
      shift += added - removed;
    }
    return output.join("\n") + "\n";
  }

  // The logic diff of a compile-time edit; null without a recipe or the solution's text.
  function diffOf(edit) {
    const block = G.nodes.get(edit.solution).logic_text;
    if (!edit.recipe || !edit.recipe.patch || !block) return null;
    return unifiedDiff(G.graph.source.logic_file, block, edit.recipe.patch);
  }

  // The steps that test a value of a structural parameter: check and write the patch on
  // the CPU, apply it, rebuild, then time each problem of the kernel on a GPU.
  // Returns [{title, text}]; the rebuild and bench steps appear only when available.
  function structuralSteps(parameter, value) {
    const template = G.graph.command_template.structural;
    const slot = G.nodes.get(parameter.solution).solution_index;
    const name = `edit-${slot}-${parameter.name}`;
    const set = ["--solution", String(slot), "--set", `${parameter.name}=${valueText(value)}`];
    const steps = [
      {
        title: "Check with TensileLite and write the patch (CPU)",
        text: shell([...template.patch, ...set, "--diff", name + ".patch"]),
      },
      { title: "Apply the patch to the checkout", text: `git apply ${quote(name + ".patch")}` },
    ];
    if (template.rebuild)
      steps.push({
        title: "Rebuild the library that holds this logic file (CPU, slow)",
        text: template.rebuild.shell,
      });
    const bench = parameter.rows
      .map(row => G.nodes.get("problem:" + row))
      .filter(problem => problem && problem.bench_arguments)
      .map(problem =>
        [template.bench.program, ...problem.bench_arguments, ...template.bench.options]
          .map(quote)
          .join(" "),
      );
    if (bench.length)
      steps.push({
        title: "Time the kernel before and after the rebuild (GPU)",
        text: bench.join("\n"),
      });
    return steps;
  }

  // The structural edit spec for setting `parameter` to `value`; `edit` is the replayed
  // candidate for that value, or null when it was not replayed.
  function structuralSpec(parameter, value, edit) {
    const source = G.graph.source;
    const solution = G.nodes.get(parameter.solution);
    return {
      graph_schema: G.graph.schema,
      kind: "structural_edit_spec",
      tier: COMPILE,
      arch: source.arch,
      logic_file: source.logic_file,
      logic_sha256: source.logic_sha256,
      solution_index: solution.solution_index,
      solution_id: solution.solution_id,
      rows: parameter.rows.map(row => {
        const shape = G.nodes.get("problem:" + row);
        return {
          exact_index: row,
          problem: { m: shape.m, n: shape.n, k: shape.k, batch: shape.batch },
        };
      }),
      parameter: parameter.name,
      from: parameter.stored,
      to: value,
      status: edit ? (edit.legality.legal ? "legal" : "refused") : "not_replayed",
      planned_edit_id: edit ? edit.id : null,
      reject_reasons: edit ? edit.legality.reject_reasons : [],
      closure: (edit && edit.legality.closure) || {},
      kernel_changed: edit ? edit.kernel_changed : null,
      changes: edit ? edit.changes : null,
      unset: edit && edit.recipe ? edit.recipe.unset : [],
      rebuild: edit && edit.recipe ? edit.recipe.rebuild : null,
      patch_arguments: [
        "--solution",
        String(solution.solution_index),
        "--set",
        `${parameter.name}=${valueText(value)}`,
      ],
      evidence: edit ? edit.evidence : null,
      overlay: "never: a compile-time edit is not a tuning-cache overlay row",
    };
  }

  // Evidence ------------------------------------------------------------------------

  // The note for a forecast whose scorer modeled another device than the measured one.
  function modelNote(tier) {
    const run =
      tier === RUNTIME
        ? G.graph.summary_index.prediction
        : (G.graph.source.structure || {}).prediction;
    return run && run.hardware_mismatch
      ? `The model assumed ${run.modeled_compute_units} compute units; the measured device has ${run.device_compute_units}.`
      : null;
  }

  // What is known about one edit, in three places that never share a cell. The static
  // oracle is on top, the CPU forecast on the left and the GPU measurement on the right.
  // Without an edit, the oracle place says `missing`.
  function evidenceBox(edit, missing) {
    const figure = (text, none) => h("span", { class: "figure" + (none ? " none" : ""), text });
    const oracle = h("div", { class: "oracle" }, provenanceTag("static_oracle"), " ");
    const left = h("div", { class: "analytical" }, h("b", { text: "Analytical (CPU) " }));
    const right = h("div", { class: "measured" }, h("b", { text: "Measured (GPU) " }));
    const box = h("div", { class: "evidence" }, oracle, left, right);
    if (!edit) {
      oracle.append(missing);
      left.append(
        figure("— no forecast", true),
        h("small", { text: "This value was not scored." }),
      );
      right.append(figure("— not measured on GPU yet", true));
      return box;
    }
    const proof = edit.evidence;
    if (proof.static) {
      // A guard of the queue leaves a legal edit out of this run; any other guard blocks it.
      const stop = `${G.nodes.get(proof.static.guard).label}: ${proof.static.reason}`;
      if (proof.static.stage === "queue")
        oracle.append(`Passes every static guard, but is not queued. ${stop}`);
      else oracle.append(evidenceTag("blocked"), " " + stop);
    } else if (edit.tier === COMPILE) {
      const usage = edit.lds ? `; LDS ${bytes(edit.lds.used)} of ${bytes(edit.lds.limit)}` : "";
      const kernel = edit.kernel_changed
        ? "the rebuild makes a new kernel"
        : "the kernel binary stays the same";
      oracle.append(`Legal: TensileLite accepts it${usage}; ${kernel}.`);
    } else oracle.append("Passes every static guard it met.");
    const model = proof.analytical;
    if (model.status === "predicted") {
      left.append(
        evidenceTag("analytical"),
        figure("≈ " + percent(model.delta_pct)),
        h("small", { text: `${model.model} (${model.kind || "model"}), not a measurement` }),
      );
      if (model.range_pct && model.rows > 1)
        left.append(
          h("small", {
            text: `median of ${model.rows_scored} of ${model.rows} rows: ${percent(model.range_pct[0])} to ${percent(model.range_pct[1])}`,
          }),
        );
      const note = modelNote(edit.tier);
      if (note) left.append(h("small", { text: note }));
    } else left.append(figure("— no forecast", true), h("small", { text: model.detail }));
    const run = proof.measured;
    if (run.status === "measured") {
      right.append(
        evidenceTag("measured"),
        figure(
          percent(run.delta_pct) +
            (run.spread_pct == null ? "" : ` ± ${run.spread_pct.toFixed(2)}%`),
        ),
        h(
          "small",
          null,
          badge(edit.status),
          ` · ${micro(run.baseline_us)} → ${micro(run.edited_us)}`,
        ),
      );
      if (run.detail) right.append(h("small", { text: run.detail }));
    } else if (run.status === "preview")
      right.append(
        figure("— not measured on GPU yet", true),
        h("small", { text: `${run.detail} Fixture: ${percent(run.delta_pct)}.` }),
      );
    else if (run.status === "not_measured")
      right.append(figure("— not measured on GPU yet", true), h("small", { text: run.detail }));
    else
      right.append(
        evidenceTag("blocked"),
        figure(run.status === "refused" ? "refused by the runtime" : "error", true),
        h("small", { text: run.detail }),
      );
    return box;
  }

  // Inspector -------------------------------------------------------------------------

  // A table of edits, each linked, with tier, evidence and changes; at most 400 rows.
  function editList(edits) {
    if (!edits.length) return h("p", { class: "muted", text: "No edits." });
    const rows = edits
      .slice(0, 400)
      .map(edit => [
        link(
          edit.node,
          edit.tier === RUNTIME
            ? `${edit.label} ${edit.from}→${edit.to} @ ${G.nodes.get(edit.problem).label}`
            : `${edit.label} ${valueText(edit.from)}→${valueText(edit.to)} @ kernel #${edit.solution_index}`,
        ),
        tierTag(edit.tier),
        evidenceTag(edit.evidence.class),
        percent(edit.prediction.expected_delta_pct),
        percent(edit.measurement && edit.measurement.delta_pct),
      ]);
    return [
      table(["Edit", "Tier", "Evidence", "Predicted", "Measured"], rows),
      edits.length > 400 &&
        h("p", { class: "muted", text: `Showing 400 of ${edits.length}; narrow the filters.` }),
    ];
  }

  // An edit's guard trace: per guard a pass, fail or not-evaluated mark, a link, its stage,
  // provenance, reason and observed and limit values.
  function traceList(trace) {
    const marks = { pass: "✓", fail: "✗", not_evaluated: "–" };
    return h(
      "ol",
      { class: "trace" },
      trace.map(entry => {
        const guard = G.nodes.get(entry.constraint);
        const facts = [];
        const format = value =>
          entry.unit === "bytes" ? bytes(value) : show(value) + (entry.unit || "");
        if (entry.observed != null) facts.push(`observed ${format(entry.observed)}`);
        if (entry.limit != null) facts.push(`limit ${format(entry.limit)}`);
        if (entry.predicted) facts.push("computed from the plan, not observed");
        return h(
          "li",
          { class: entry.status },
          h("span", {
            class: "mark",
            text: marks[entry.status],
            title: entry.status.replace("_", " "),
          }),
          h(
            "span",
            null,
            link(entry.constraint, guard.label),
            h("span", { class: "muted", text: ` · ${entry.stage} · ` }),
            provenanceTag(guard.provenance),
            entry.reason && h("small", { text: entry.reason }),
            facts.length ? h("small", { text: facts.join(", ") }) : null,
          ),
        );
      }),
    );
  }

  // Runtime: pick a row and a value, see what is known about it, copy the command.
  // `node` is a runtime parameter; `row` and `target` preselect a row and a value.
  // Only an integer in the domain that differs from the row's value gets a command.
  function runtimeBox(node, row, target) {
    const domain = G.domains.get(node.name);
    const edits = G.editsOf.get(node.id) || [];
    const launches = node.launch_values.flatMap(entry =>
      entry.rows.map(exact => ({ row: exact, from: entry.value })),
    );
    launches.sort((one, other) => one.row - other.row);
    const box = h(
      "div",
      { class: "box", id: "editbox" },
      h("header", null, "Edit and test", tierTag(RUNTIME, true)),
    );
    if (!launches.length) {
      box.append(
        h(
          "div",
          null,
          h("p", {
            class: "muted",
            text: "No row of this kernel has a value a launch can override. See the blocked rows below.",
          }),
        ),
      );
      return box;
    }
    let current = launches.find(launch => launch.row === row) || launches[0];
    const body = h("div");
    const result = h("div");
    const rows = h(
      "select",
      { "aria-label": "Exact row" },
      launches.map(launch =>
        h("option", {
          value: launch.row,
          selected: launch === current,
          text: `row ${launch.row}: ${G.nodes.get("problem:" + launch.row).label}`,
        }),
      ),
    );
    const input = h("input", {
      type: "number",
      min: domain.minimum,
      max: domain.maximum,
      step: 1,
      "aria-label": "Target value",
    });
    const values = h("div", { class: "domain" });
    const read = () => {
      const value = Number(input.value);
      const legal =
        input.value !== "" &&
        Number.isInteger(value) &&
        value >= domain.minimum &&
        value <= domain.maximum;
      return legal ? value : null;
    };
    const planned = to =>
      edits.find(edit => edit.exact_index === current.row && edit.to === to) || null;
    const refresh = () => {
      const to = read();
      stored.textContent = String(current.from);
      values.replaceChildren(
        ...domain.values.slice(0, 10).map(value => {
          const edit = planned(value);
          const here = value === current.from;
          return h("button", {
            type: "button",
            class: here ? "current" : edit ? "ev-" + edit.evidence.class : "",
            "aria-pressed": String(value === to),
            disabled: here,
            title: here
              ? "the value this row launches with"
              : edit
                ? G.classes.get(edit.evidence.class).badge
                : "not planned",
            text: String(value),
            onclick: () => {
              input.value = value;
              refresh();
            },
          });
        }),
      );
      if (to == null || to === current.from) {
        result.replaceChildren(
          h("p", {
            class: "muted",
            text:
              to == null
                ? `Type an integer from ${domain.minimum} to ${domain.maximum}.`
                : `Row ${current.row} already launches with ${to}.`,
          }),
        );
        return;
      }
      const edit = planned(to);
      const item = { row: current.row, param: node.name, from: current.from, to, edit };
      const [command] = compose([item]);
      const preview = state.mode === "preview";
      const refused =
        edit && !edit.measurable
          ? h("p", {
              class: "muted",
              text: "The planner marks this edit illegal or not expressible at launch; a run will refuse it.",
            })
          : "";
      result.replaceChildren(
        h(
          "p",
          null,
          h("b", { text: `${node.name} ${current.from} → ${to}` }),
          ` on row ${current.row} `,
          edit ? badge(edit.status) : h("span", { class: "muted", text: "not planned" }),
        ),
        evidenceBox(
          edit,
          "Not planned for this value: the dry run replans the row and checks every guard.",
        ),
        refused,
        h(
          "div",
          { class: "row", role: "group", "aria-label": "Run mode" },
          h("span", { class: "muted", text: "Test this edit:" }),
          h("button", {
            type: "button",
            "aria-pressed": String(preview),
            text: "Dry run (CPU)",
            onclick: () => setMode("preview", refresh),
          }),
          h("button", {
            type: "button",
            "aria-pressed": String(!preview),
            text: "Bench (GPU)",
            onclick: () => setMode("measure", refresh),
          }),
          h("button", { type: "button", text: "Add to batch", onclick: () => addToBatch(item) }),
        ),
        copyBlock(
          preview
            ? "Plan, predict and preview on the CPU: --dry-run, no GPU"
            : "Measure on an idle GPU against the unchanged kernel: --bench",
          preview ? command.preview : command.measure,
          "command",
        ),
        copyBlock("Edit spec (JSON)", JSON.stringify(editSpec([item]), null, 2)),
      );
    };
    rows.onchange = () => {
      current = launches.find(launch => launch.row === Number(rows.value));
      input.value = defaultTarget(domain, current.from);
      refresh();
    };
    input.oninput = refresh;
    input.value = target == null ? defaultTarget(domain, current.from) : target;
    const stored = h("code");
    body.append(
      table(null, [
        ["Exact row", rows],
        [
          "Current value",
          h("span", null, stored, node.automatic ? " (resolved from an automatic setting)" : ""),
        ],
        [
          "Legal domain",
          `integers ${domain.minimum} to ${domain.maximum}; the generator and the runtime check each value`,
        ],
      ]),
      h("div", { class: "row" }, h("span", { class: "muted", text: "Target" }), input, values),
      result,
    );
    box.append(body);
    refresh();
    return box;
  }

  function setMode(mode, refresh) {
    state.mode = mode;
    refresh();
  }

  // Compile-time: pick a replayed value, or type another, and get the patch that makes it.
  // `target` preselects a value, else the first legal replayed one. Typed text is read as
  // JSON, else as a string.
  function structuralBox(node, target) {
    const edits = G.editsOf.get(node.id) || [];
    const box = h(
      "div",
      { class: "box", id: "editbox" },
      h("header", null, "Edit and test", tierTag(COMPILE, true)),
    );
    const input = h("input", { type: "text", "aria-label": "Target value", spellcheck: "false" });
    const values = h("div", { class: "domain" });
    const result = h("div");
    const read = () => {
      const text = input.value.trim();
      if (!text) return undefined;
      try {
        return JSON.parse(text);
      } catch (error) {
        return text;
      }
    };
    const refresh = () => {
      const to = read();
      const key = to === undefined ? null : valueText(to);
      values.replaceChildren(
        h("button", {
          type: "button",
          class: "current",
          disabled: true,
          title: "the stored value",
          text: valueText(node.stored),
        }),
        ...edits.map(edit =>
          h("button", {
            type: "button",
            class: "ev-" + edit.evidence.class,
            "aria-pressed": String(valueText(edit.to) === key),
            title: edit.legality.legal
              ? "legal"
              : "refused: " + edit.legality.reject_reasons.join("; "),
            text: (edit.legality.legal ? "" : "⊘ ") + valueText(edit.to),
            onclick: () => {
              input.value = valueText(edit.to);
              refresh();
            },
          }),
        ),
      );
      if (key == null || key === valueText(node.stored)) {
        result.replaceChildren(
          h("p", {
            class: "muted",
            text:
              key == null
                ? "Pick a value above or type one, as JSON."
                : "That is the stored value.",
          }),
        );
        return;
      }
      const edit = edits.find(candidate => valueText(candidate.to) === key) || null;
      const refused = edit && !edit.legality.legal;
      // A refused value has nothing to apply or rebuild, only the command that says why.
      const steps = structuralSteps(node, to).slice(0, refused ? 1 : undefined);
      const diff = edit && diffOf(edit);
      const out = [
        h(
          "p",
          null,
          h("b", { text: `${node.name} ${valueText(node.stored)} → ${key}` }),
          ` on kernel #${G.nodes.get(node.solution).solution_index} `,
          edit ? badge(edit.status) : h("span", { class: "muted", text: "not replayed" }),
        ),
        evidenceBox(
          edit,
          "Not replayed: the patch command asks TensileLite about this value and refuses it if the generator does.",
        ),
      ];
      if (edit && edit.legality.closure)
        out.push(
          h(
            "p",
            null,
            "TensileLite derives these again so that the edit is legal: ",
            h("code", {
              text: Object.entries(edit.legality.closure)
                .map(([name, pair]) => `${name} ${valueText(pair[0])} → ${valueText(pair[1])}`)
                .join(", "),
            }),
          ),
        );
      out.push(
        h(
          "div",
          { class: "row" },
          h("span", {
            class: "muted",
            text: refused
              ? "Nothing to test: the patch command refuses this value with the same reason. Pick a legal neighbour."
              : `Test this edit: patch the logic file, rebuild, then time it. Run each step from the ${G.graph.command_template.cwd}.`,
          }),
        ),
        h(
          "ol",
          { class: "steps" },
          steps.map(step => h("li", null, copyBlock(step.title, step.text, "command"))),
        ),
      );
      if (diff)
        out.push(
          copyBlock(
            "Logic YAML diff: exactly what the patch command writes, before the new SolutionUID",
            diff,
            "diff",
          ),
        );
      out.push(
        copyBlock(
          "Structural edit spec (JSON)",
          JSON.stringify(structuralSpec(node, to, edit), null, 2),
        ),
      );
      result.replaceChildren(...out);
    };
    input.oninput = refresh;
    const first = edits.find(edit => edit.legality.legal) || edits[0];
    input.value = target !== undefined ? valueText(target) : first ? valueText(first.to) : "";
    const domain = G.domains.get(node.name);
    box.append(
      h(
        "div",
        null,
        table(null, [
          ["Current value", h("code", { text: valueText(node.stored) })],
          [
            "Legal domain",
            node.reason
              ? `not editable here: ${node.reason}`
              : edits.length
                ? `${plural(node.candidates.legal, "legal value")} and ${node.candidates.blocked} refused next to it, replayed by TensileLite`
                : "no neighbouring value is proposed; type one and the patch command checks it",
          ],
          domain.values && [
            "Registered values",
            h("code", { text: clip(domain.values.join(" "), 420) }),
          ],
        ]),
        h("div", { class: "row" }, h("span", { class: "muted", text: "Target" }), input, values),
        result,
      ),
    );
    refresh();
    return box;
  }

  // The line above a panel's title: kind, tier tag, then `extra` or the provenance tag.
  function headline(kind, node, extra) {
    return h(
      "p",
      { class: "kind" },
      kind,
      tierTag(node.tier, true),
      extra || provenanceTag(node.provenance),
    );
  }

  // Inspector content for a runtime edit: edit box, what the change moves, guard trace,
  // every model's answer, measurement, agent context and recorded bench launches.
  function inspectEdit(edit) {
    const node = G.nodes.get(edit.node);
    const domain = G.domains.get(edit.param);
    const shape = G.nodes.get(edit.problem);
    const out = [
      headline("Candidate edit", node, evidenceTag(edit.evidence.class)),
      h("h2", { text: `${edit.param} ${edit.from} → ${edit.to}` }),
      h(
        "p",
        null,
        badge(edit.status),
        h("span", { class: "muted", text: ` · ${edit.direction} · --edit ${edit.selector}` }),
      ),
      runtimeBox(G.nodes.get(edit.parameter), edit.exact_index, edit.to),
    ];
    out.push(h("h3", { text: "Parameter change and what it moves" }));
    out.push(
      table(
        ["Quantity", "Before", "After"],
        [
          [link(edit.parameter, edit.param), edit.from, edit.to],
          ...edit.derived_changes.map(change => {
            const format = change.quantity.endsWith("workspace") ? bytes : show;
            return [link(change.quantity), format(change.before), format(change.after)];
          }),
        ],
      ),
    );
    out.push(
      table(null, [
        ["Problem", link(edit.problem, `row ${edit.exact_index}: ${shape.label}`)],
        ["Kernel", link(edit.solution)],
        ["Launch range", `${domain.minimum} to ${domain.maximum}, neutral ${domain.neutral}`],
        [
          "Bench override",
          h("code", { text: `${edit.override.bench_option} ${edit.override.value}` }),
        ],
      ]),
    );
    out.push(h("h3", { text: "Legality and guard trace" }), traceList(edit.legality.trace));
    if (!edit.measurement)
      out.push(h("p", { class: "muted", text: "Not measured: no benchmark guard has run." }));
    out.push(h("h3", { text: "Every model's answer" }));
    out.push(
      table(
        ["Backend", "Status", "Baseline", "Edited", "Change"],
        edit.prediction.backends.map(row => [
          row.backend,
          row.status,
          micro(row.base_us),
          micro(row.edit_us),
          percent(row.predicted_delta_pct),
        ]),
      ),
    );
    for (const row of edit.prediction.backends) {
      if (row.status !== "ok" && row.detail)
        out.push(h("p", { class: "muted", text: `${row.backend}: ${row.detail}` }));
    }
    const measured = edit.measurement;
    if (measured) {
      const preview = measured.verifier !== "bench";
      out.push(h("h3", { text: preview ? "Fixture timings" : "Measurement" }));
      out.push(
        table(null, [
          ["Evidence", preview ? "fixture timings (preview, never exported)" : "hipblaslt-bench"],
          ["Decision", `${measured.decision}${measured.detail ? ": " + measured.detail : ""}`],
          measured.baseline_median_us != null && [
            "Baseline median",
            micro(measured.baseline_median_us),
          ],
          measured.edited_median_us != null && ["Edited median", micro(measured.edited_median_us)],
          measured.delta_pct != null && [
            "Measured change",
            `${percent(measured.delta_pct)} (speedup ${measured.speedup.toFixed(3)}x)`,
          ],
          edit.agreement && [
            "Forecast",
            `${edit.prediction.forecast}, measured ${edit.agreement === "agree" ? "agrees" : "disagrees"}`,
          ],
          measured.sd_log && [
            "Spread",
            `baseline ${(100 * measured.sd_log.baseline).toFixed(2)}%, edited ${(100 * measured.sd_log.edited).toFixed(2)}%, limit ${show(measured.max_spread_pct)}%`,
          ],
          measured.pairs_us && [
            "Timing pairs",
            measured.pairs_us
              .map(pair => `${number(pair.baseline)}/${number(pair.edited)}`)
              .join("  "),
          ],
          measured.device && [
            "Device",
            `${measured.device.id}: ${measured.device.name || "unnamed"}`,
          ],
          measured.installed_solution_index != null && [
            "Installed index",
            measured.installed_solution_index,
          ],
          ["Relaunches", measured.relaunches || 0],
          ["Overlay row", measured.exported ? "exported" : "not exported"],
          ["Measurement digest", h("code", { text: measured.measurement_sha256.slice(0, 16) })],
        ]),
      );
    }
    out.push(
      copyBlock(
        "Agent context: this edit's subgraph (JSON)",
        JSON.stringify(context([edit.node], [itemOf(edit)]), null, 2),
      ),
    );
    if (measured && measured.commands && measured.commands.baseline) {
      const prefix = measured.device ? `HIP_VISIBLE_DEVICES=${measured.device.id} ` : "";
      out.push(h("h3", { text: "Recorded benchmark launches" }));
      for (const stage of ["baseline", "edited"]) {
        out.push(
          copyBlock(
            `${stage} launch (GPU)`,
            prefix + ["hipblaslt-bench", ...measured.commands[stage]].map(quote).join(" "),
          ),
        );
      }
    }
    return out;
  }

  // Inspector content for a compile-time edit: edit box, guard trace, what TensileLite
  // derives and the fields the patch rewrites (legal edits only), per-row forecast.
  function inspectStructuralEdit(edit) {
    const node = G.nodes.get(edit.node);
    const parameter = G.nodes.get(edit.parameter);
    const out = [
      headline("Candidate edit", node, evidenceTag(edit.evidence.class)),
      h("h2", { text: `${edit.param} ${valueText(edit.from)} → ${valueText(edit.to)}` }),
      h(
        "p",
        null,
        badge(edit.status),
        h("span", {
          class: "muted",
          text: ` · kernel #${edit.solution_index} · never an overlay row`,
        }),
      ),
      structuralBox(parameter, edit.to),
    ];
    out.push(h("h3", { text: "Legality and guard trace" }), traceList(edit.legality.trace));
    if (edit.legality.legal) {
      out.push(h("h3", { text: "What TensileLite derives again" }));
      const named = new Map(edit.derived_changes.map(change => [change.quantity, change]));
      out.push(
        table(
          ["Quantity", "Before", "After"],
          [...named.values()].map(change => [
            link(change.quantity),
            show(change.before),
            show(change.after),
          ]),
        ),
      );
      out.push(
        h("h3", { text: `Stored fields the patch rewrites (${Object.keys(edit.changes).length})` }),
      );
      out.push(
        table(
          ["Field", "Stored", "Patched"],
          Object.entries(edit.changes).map(([name, pair]) => [
            h("code", { text: name }),
            clip(valueText(pair[0]), 200),
            clip(valueText(pair[1]), 200),
          ]),
        ),
      );
    }
    if (edit.prediction.rows.length) {
      out.push(h("h3", { text: "Forecast for each exact row" }));
      out.push(
        table(
          ["Row", "Model", "Incumbent", "Edited", "Change"],
          edit.prediction.rows.map(row => [
            link("problem:" + row.exact_index, `row ${row.exact_index}`),
            row.backend || h("span", { class: "muted", text: row.detail || "none" }),
            micro(row.base_us),
            micro(row.edit_us),
            percent(row.delta_pct),
          ]),
        ),
      );
    }
    out.push(
      copyBlock(
        "Agent context: this edit's subgraph (JSON)",
        JSON.stringify(context([edit.node]), null, 2),
      ),
    );
    return out;
  }

  // A table of a parameter's couples_to and constrains edges.
  function couplings(node) {
    return table(
      ["Target", "Relation"],
      G.out
        .get(node.id)
        .filter(edge => ["couples_to", "constrains"].includes(edge.type))
        .map(edge => [
          link(edge.target),
          edge.type === "couples_to"
            ? edge.relation
            : `guard${edge.limit == null ? "" : ", limit " + (/workspace|lds/.test(edge.target) ? bytes(edge.limit) : edge.limit)}`,
        ]),
    );
  }

  // Inspector content for a launch parameter: edit box, stored and launch values, domain,
  // couplings, blocked rows and edits.
  function inspectParameter(node) {
    const domain = G.domains.get(node.name);
    const edits = G.editsOf.get(node.id) || [];
    const stops = G.out.get(node.id).filter(edge => edge.type === "blocked_by");
    const out = [
      headline("Launch parameter", node),
      h("h2", { text: `${node.name} on kernel #${G.nodes.get(node.solution).solution_index}` }),
      h("p", { text: domain.description }),
      runtimeBox(node),
    ];
    out.push(
      table(null, [
        ["Kernel", link(node.solution)],
        [
          "Stored value",
          node.stored == null
            ? "unknown without the logic file"
            : node.automatic
              ? `${node.stored} (automatic, resolved per launch)`
              : node.stored,
        ],
        [
          "Launch value",
          node.launch_values.length
            ? node.launch_values
                .map(
                  entry =>
                    `${entry.value} on row${entry.rows.length === 1 ? "" : "s"} ${entry.rows.join(", ")}`,
                )
                .join("; ")
            : "not resolved",
        ],
        [
          "Launch override",
          node.supported == null
            ? "unknown"
            : node.supported
              ? `supported (${domain.support_flag})`
              : `not supported: the kernel does not set ${domain.support_flag}`,
        ],
        [
          "Domain",
          `${domain.minimum} to ${domain.maximum}; neutral ${domain.neutral}; alternative ${domain.alternative}` +
            (domain.automatic == null ? "" : `; automatic ${domain.automatic}`),
        ],
        ["Bench option", h("code", { text: domain.bench_option })],
        ["Overlay column", h("code", { text: domain.cache_column })],
      ]),
    );
    out.push(h("h3", { text: "Couples to" }), couplings(node));
    if (stops.length) {
      out.push(h("h3", { text: "Blocked rows" }));
      out.push(
        table(
          ["Guard", "Rows", "Reason"],
          stops.map(edge => [link(edge.target), edge.rows.join(", "), edge.reason]),
        ),
      );
    }
    out.push(h("h3", { text: "Edits of this parameter" }), editList(edits));
    return out;
  }

  // Inspector content for a structural parameter: edit box, stored value, rows, couplings
  // and replayed values.
  function inspectStructuralParameter(node) {
    const domain = G.domains.get(node.name);
    const edits = G.editsOf.get(node.id) || [];
    const solution = G.nodes.get(node.solution);
    const out = [
      headline("Structural parameter", node),
      h("h2", { text: `${node.name} on kernel #${solution.solution_index}` }),
      h("p", { text: domain.description }),
      structuralBox(node),
    ];
    out.push(
      table(null, [
        ["Kernel", link(node.solution)],
        ["Group", domain.group_label],
        ["Stored value", h("code", { text: valueText(node.stored) })],
        [
          "Problems of this kernel",
          node.rows.map(row => link("problem:" + row, `row ${row}`)).flatMap(item => [item, " "]),
        ],
        [
          "Launch override",
          "none: the runtime and hipblaslt-bench have no option for it, so it is tested by a rebuild",
        ],
      ]),
    );
    out.push(h("h3", { text: "Couples to" }), couplings(node));
    out.push(h("h3", { text: "Values next to the stored one" }), editList(edits));
    return out;
  }

  // Inspector content for a kernel: identity, rows, parameters by tier, derived structure,
  // configuration, names and edits.
  function inspectSolution(node) {
    const edits = G.editsOf.get(node.id) || [];
    const parameters = G.out.get(node.id).filter(edge => edge.type === "configures");
    const out = [
      headline("Incumbent kernel", node),
      h("h2", { text: `Logic slot #${node.solution_index}` }),
    ];
    const list = tier =>
      parameters
        .filter(edge => G.nodes.get(edge.target).tier === tier)
        .map(edge => link(edge.target))
        .flatMap(item => [item, " "]);
    out.push(
      table(null, [
        ["Solution UID", h("code", { text: node.solution_id || "none" })],
        node.installed_index != null && ["Installed index", node.installed_index],
        [
          "Rows",
          node.rows.map(row => link("problem:" + row, `row ${row}`)).flatMap(item => [item, " "]),
        ],
        node.equivalent.length && ["Same signature as", node.equivalent.join(", ")],
        [h("span", null, tierTag(RUNTIME), " parameters"), list(RUNTIME)],
        list(COMPILE).length && [h("span", null, tierTag(COMPILE), " parameters"), list(COMPILE)],
      ]),
    );
    const structure = node.structure;
    if (structure) {
      out.push(h("h3", { text: "Kernel structure, as TensileLite derives it" }));
      if (!structure.analyzed)
        out.push(h("p", { class: "muted", text: `Not replayed: ${structure.reason}` }));
      else
        out.push(
          table(null, [
            ...Object.entries(structure.quantities).map(([key, value]) => [
              G.nodes.has("derived:state:" + key) ? link("derived:state:" + key) : key,
              show(value),
            ]),
            structure.lds && [
              link("constraint:lds-capacity", "LDS against the device limit"),
              `${bytes(structure.lds.used)} of ${bytes(structure.lds.limit)} (${((100 * structure.lds.used) / structure.lds.limit).toFixed(0)}%)`,
            ],
            structure.companions.length && [
              "Values TensileLite also picks itself",
              h("span", { class: "mono", text: structure.companions.join(" ") }),
            ],
          ]),
        );
    }
    out.push(
      h("h3", {
        text: `Kernel configuration${node.config_source ? " (from the " + node.config_source + ")" : ""}`,
      }),
    );
    const entries = Object.entries(node.config);
    out.push(
      entries.length
        ? table(
            null,
            entries.map(([name, value]) => [name, show(value)]),
          )
        : h("p", {
            class: "muted",
            text: "The solution name does not spell out its tile geometry. Pass --logic to read it from the logic file.",
          }),
    );
    out.push(
      h("h3", { text: "Names" }),
      h("div", { class: "names mono", text: node.solution_name || "none" }),
      h("div", { class: "names mono", text: node.kernel_name || "none" }),
    );
    out.push(h("h3", { text: "Edits on this kernel" }), editList(edits));
    return out;
  }

  // Inspector content for a problem: shape and types, baseline, launch geometry, planner
  // refusals and edits.
  function inspectProblem(node) {
    const type = G.graph.problem_type,
      bench = type.bench || {};
    const edits = G.editsOf.get(node.id) || [];
    const launch = node.launch;
    const out = [
      headline("Problem", node),
      h("h2", { text: `Exact row ${node.exact_index}: ${node.label}` }),
    ];
    out.push(
      table(null, [
        ["M, N, K, batch", `${node.m}, ${node.n}, ${node.k}, ${node.batch}`],
        ["Transpose A, B", `${bench.transA || "?"}, ${bench.transB || "?"}`],
        [
          "Types A, B, C, compute",
          [bench.a_type, bench.b_type, bench.c_type, bench.compute_type]
            .map(name => name || "?")
            .join(", "),
        ],
        ["Architecture", node.arch],
        ["Incumbent kernel", link(node.solution)],
        node.baseline_us != null && [
          h("span", null, "Baseline median ", provenanceTag("measured")),
          `${micro(node.baseline_us)} (${number(node.gflops)} GFLOPS as the bench counts)`,
        ],
        node.logic_efficiency != null && ["Logic file metric", node.logic_efficiency],
        !node.planned && ["Plan", "no edit and no refusal recorded for this row"],
      ]),
    );
    out.push(h("h3", { text: "Launch geometry" }));
    out.push(
      launch
        ? table(
            null,
            [
              [
                link("derived:tile_grid"),
                `${launch.tiles[0]} x ${launch.tiles[1]} tiles x batch = ${number(launch.tile_grid)}`,
              ],
              [
                "Partial tiles",
                `${launch.partial_tiles[0] ? "M" : ""}${launch.partial_tiles[1] ? " N" : ""}`.trim() ||
                  "none",
              ],
              ["Split", launch.split == null ? "unknown" : launch.split],
              [link("derived:workgroups"), launch.workgroups],
              [
                link("derived:grid_occupancy"),
                launch.grid_occupancy == null
                  ? "unknown"
                  : `${number(launch.grid_occupancy)} per CU of ${G.graph.source.compute_units.value} (${G.graph.source.compute_units.source})`,
              ],
              [link("derived:summation_loops"), launch.summation_loops],
            ].map(row => row.map(cell => (typeof cell === "number" ? number(cell) : cell))),
          )
        : h("p", { class: "muted", text: "Unknown: the kernel's tile geometry is not available." }),
    );
    const stops = [...G.out.get(node.id), ...G.out.get(node.solution)].filter(
      edge => edge.type === "blocked_by" && edge.rows && edge.rows.includes(node.exact_index),
    );
    for (const edge of G.out.get(node.solution).filter(item => item.type === "configures")) {
      stops.push(
        ...G.out
          .get(edge.target)
          .filter(
            item => item.type === "blocked_by" && item.rows && item.rows.includes(node.exact_index),
          ),
      );
    }
    if (stops.length) {
      out.push(h("h3", { text: "Refused by the planner" }));
      out.push(
        table(
          ["Where", "Guard", "Reason"],
          stops.map(edge => [link(edge.source), link(edge.target), edge.reason]),
        ),
      );
    }
    out.push(h("h3", { text: "Edits for this problem" }), editList(edits));
    return out;
  }

  // Inspector content for a guard (pass and fail counts, what it blocked) or a derived
  // quantity (the edits that change it); lists stop at 300.
  function inspectRule(node) {
    const record = G.constraints.get(node.id);
    const out = [
      headline(
        node.type === "constraint"
          ? `Guard · ${node.stage} stage`
          : `Derived quantity · ${node.source}`,
        node,
      ),
      h("h2", { text: node.label }),
      h("p", { text: node.description }),
    ];
    if (node.formula) out.push(h("p", null, h("code", { text: node.formula })));
    const incoming = G.incoming.get(node.id);
    const title = edit =>
      edit.tier === RUNTIME
        ? `${edit.label} ${edit.from}→${edit.to} @ ${G.nodes.get(edit.problem).label}`
        : `${edit.label} ${valueText(edit.from)}→${valueText(edit.to)} @ kernel #${edit.solution_index}`;
    if (node.type === "constraint") {
      out.push(
        table(null, [
          ["Passed", record.passed],
          ["Failed", record.failed],
          ["Not evaluated", record.not_evaluated],
        ]),
      );
      const stops = incoming.filter(edge => edge.type === "blocked_by");
      if (stops.length) {
        out.push(h("h3", { text: `Blocked here (${stops.length})` }));
        out.push(
          table(
            ["Source", "Tier", "Reason"],
            stops.slice(0, 300).map(edge => {
              const edit = G.edits.get(edge.source);
              return [
                edit ? link(edit.node, title(edit)) : link(edge.source),
                tierTag(edge.tier),
                edge.reason + (edge.rows ? ` (rows ${edge.rows.join(", ")})` : ""),
              ];
            }),
          ),
        );
        if (stops.length > 300)
          out.push(h("p", { class: "muted", text: `Showing 300 of ${stops.length}.` }));
      }
    } else {
      const moves = incoming.filter(edge => edge.type === "perturbs");
      const format = node.id.endsWith("workspace") || node.unit === "bytes" ? bytes : show;
      out.push(h("h3", { text: `Edits that change it (${moves.length})` }));
      out.push(
        table(
          ["Edit", "Before", "After", "Evidence"],
          moves.slice(0, 300).map(edge => {
            const edit = G.edits.get(edge.source);
            return [
              link(edit.node, title(edit)),
              format(edge.before),
              format(edge.after),
              evidenceTag(edit.evidence.class),
            ];
          }),
        ),
      );
      if (moves.length > 300)
        out.push(h("p", { class: "muted", text: `Showing 300 of ${moves.length}.` }));
    }
    return out;
  }

  // Inspector content for an outcome: its edits, largest measured speedup first.
  function inspectOutcome(node) {
    const edits = G.graph.edits.filter(edit => edit.status === node.status);
    edits.sort(
      (first, second) =>
        ((first.measurement && first.measurement.delta_pct) || 0) -
        ((second.measurement && second.measurement.delta_pct) || 0),
    );
    return [
      headline("Outcome", node),
      h("h2", { text: `${node.label} (${edits.length})` }),
      editList(edits),
    ];
  }

  // Fill the inspect tab for the selection. The inspect* builders return arrays that may
  // nest one level and hold falsy entries; they are flattened and filtered here.
  function renderInspector() {
    const panel = $("inspect");
    const node = state.selected && G.nodes.get(state.selected);
    if (!node) {
      panel.replaceChildren(
        h("p", {
          class: "muted",
          text: "Select a parameter or an edit to pick a value and get the command, patch and edit spec that test it. Any other node shows what it depends on. Double-click a node to show only its dependencies and effects.",
        }),
      );
      return;
    }
    const edit = G.edits.get(node.id);
    const body = edit
      ? edit.tier === RUNTIME
        ? inspectEdit(edit)
        : inspectStructuralEdit(edit)
      : node.type === "parameter"
        ? node.tier === RUNTIME
          ? inspectParameter(node)
          : inspectStructuralParameter(node)
        : node.type === "solution"
          ? inspectSolution(node)
          : node.type === "problem"
            ? inspectProblem(node)
            : node.type === "outcome"
              ? inspectOutcome(node)
              : inspectRule(node);
    if (!edit && node.type !== "outcome" && node.type !== "constraint" && node.type !== "derived") {
      body.push(
        copyBlock(
          "Agent context: this node's subgraph (JSON)",
          JSON.stringify(context([node.id]), null, 2),
        ),
      );
    }
    panel.replaceChildren(...body.flat().filter(Boolean));
    panel.scrollTop = 0;
  }

  // Batch ---------------------------------------------------------------------------

  // Add a runtime item to the batch, replacing one for the same row and parameter; an item
  // that changes nothing is ignored. Unless `quiet`, opens the batch tab and marks the canvas.
  function addToBatch(item, quiet) {
    if (item.to === item.from) return;
    state.batch.set(`${item.row}:${item.param}`, item);
    $("batch-count").textContent = state.batch.size;
    renderBatch();
    if (!quiet) {
      showTab("batch");
      restyle();
    }
  }

  // Fill the batch tab with editable targets, a preview and a measure command per composed
  // command, the edit spec and the agent subgraph.
  function renderBatch() {
    const panel = $("batch");
    const items = [...state.batch.values()].sort(
      (first, second) => first.row - second.row || first.param.localeCompare(second.param),
    );
    $("batch-count").textContent = items.length;
    if (!items.length) {
      panel.replaceChildren(
        h("p", {
          class: "muted",
          text: "No edits selected. Open a runtime edit or a launch parameter and add it here to compose one run. A compile-time edit is applied by its own patch, not by a run.",
        }),
      );
      return;
    }
    const rows = items.map(item => {
      const domain = G.domains.get(item.param);
      const planned = item.edit && item.edit.to === item.to;
      const input = h("input", {
        type: "number",
        min: domain.minimum,
        max: domain.maximum,
        step: 1,
        value: item.to,
        "aria-label": `Target for ${item.row}:${item.param}`,
        onchange: event => {
          const to = Number(event.target.value);
          if (
            Number.isInteger(to) &&
            to >= domain.minimum &&
            to <= domain.maximum &&
            to !== item.from
          )
            item.to = to;
          renderBatch();
        },
      });
      return [
        item.edit ? link(item.edit.node, `${item.row}:${item.param}`) : `${item.row}:${item.param}`,
        String(item.from),
        input,
        planned
          ? evidenceTag(item.edit.evidence.class)
          : h("span", { class: "muted", text: "unplanned" }),
        h("button", {
          type: "button",
          text: "×",
          title: "Remove from the batch",
          "aria-label": `Remove ${item.row}:${item.param}`,
          onclick: () => {
            state.batch.delete(`${item.row}:${item.param}`);
            renderBatch();
            restyle();
          },
        }),
      ];
    });
    const unplanned = items.some(item => !(item.edit && item.edit.to === item.to));
    const commands = compose(items);
    const blocks = [];
    commands.forEach((command, position) => {
      const suffix = commands.length > 1 ? ` (${position + 1} of ${commands.length})` : "";
      blocks.push(
        copyBlock(
          "Plan, predict and preview on the CPU: --dry-run, no GPU" + suffix,
          command.preview,
          "command",
        ),
        copyBlock(
          "Measure on an idle GPU against the unchanged kernel: --bench" + suffix,
          command.measure,
          "command",
        ),
      );
    });
    panel.replaceChildren(
      h("p", { class: "kind" }, "Run batch", tierTag(RUNTIME, true)),
      h("h3", { text: `Edits in this batch (${items.length})` }),
      table(["--edit", "From", "To", "Evidence", ""], rows),
      h(
        "div",
        { class: "row" },
        h("button", {
          type: "button",
          text: "Clear batch",
          onclick: () => {
            state.batch.clear();
            renderBatch();
            restyle();
          },
        }),
      ),
      unplanned &&
        h("p", {
          class: "muted",
          text: "Unplanned targets have no legality verdict or forecast yet. The preview command replans those rows on the CPU.",
        }),
      h("h3", { text: "Commands" }),
      h("p", {
        class: "muted",
        text: `Run from the ${G.graph.command_template.cwd}. Each command queues exactly the listed edits.`,
      }),
      ...blocks,
      h("h3", { text: "For an agent" }),
      copyBlock("Edit spec (JSON)", JSON.stringify(editSpec(items), null, 2)),
      copyBlock(
        "Agent context: the batch's subgraph (JSON)",
        JSON.stringify(
          context(
            items.filter(item => item.edit).map(item => item.edit.node),
            items,
          ),
          null,
          2,
        ),
      ),
    );
  }

  // Structure -------------------------------------------------------------------------

  // Fill the structure tab with the source, evidence counts per tier (each a filter), findings,
  // occupancy regimes, forecast accuracy, best next edits and the run commands that come
  // before the first one naming edits.
  function renderStructure() {
    const graph = G.graph,
      source = graph.source,
      summary = graph.summary_index;
    const environment = source.environment;
    const out = [h("p", { class: "kind" }, "Optimization graph"), h("h2", { text: graph.title })];
    const structure = source.structure;
    out.push(
      table(null, [
        ["Logic file", h("span", { class: "mono", text: source.logic_file })],
        ["Architecture", source.arch],
        [
          "Compute units",
          source.compute_units.value == null
            ? "unknown"
            : `${source.compute_units.value} (${source.compute_units.source})`,
        ],
        environment && [
          "Device",
          [...new Set(environment.devices.map(device => device.name || "unnamed"))].join(", ") +
            ` x ${environment.devices.length}`,
        ],
        environment && ["hipBLASLt build", environment.hipblaslt_build || "unknown"],
        [
          "Measurements",
          source.verifier === "bench"
            ? "hipblaslt-bench on a GPU"
            : source.verifier === "fixture"
              ? "fixture timings: a preview, not a measurement"
              : "none: plan and forecasts only",
        ],
        [
          "Queue",
          `${source.queued} runtime edits` +
            (source.limit == null ? "" : `, limit ${source.limit}`) +
            (source.selection ? `, selected ${source.selection.join(" ")}` : ""),
        ],
        [
          "Kernel state",
          source.logic
            ? `logic file (${source.logic.exact_rows} exact rows, ${source.logic.solutions} solutions)`
            : "decoded from solution names; pass --logic for stored state",
        ],
        [
          "Structural parameters",
          structure
            ? `${structure.parameters} on ${plural(structure.kernels, "kernel")}, replayed by TensileLite ${structure.tensilelite_git.slice(0, 12)}`
            : "not replayed; pass --logic to add the compile-time tier",
        ],
        ["Graph", `${graph.nodes.length} nodes, ${graph.edges.length} edges`],
      ]),
    );
    out.push(h("h3", { text: "What each edit rests on" }));
    const counts = summary.counts.evidence;
    out.push(
      table(
        ["Tier", ...EVIDENCE.slice(1).map(([, label]) => label), "Edits"],
        [...G.tiers.values()].map(tier => {
          const row = counts[tier.name] || {};
          const total = Object.values(row).reduce((sum, value) => sum + value, 0);
          return [
            tierTag(tier.name),
            ...EVIDENCE.slice(1).map(([key]) => (row[key] ? pick(tier.name, key, row[key]) : "0")),
            total,
          ];
        }),
      ),
    );
    out.push(
      h("p", {
        class: "muted",
        text: "Measured: timed on a GPU. Analytical: forecast by a CPU model, not measured. Unmeasured: legal, no verdict. Blocked: a guard stopped it, with its reason.",
      }),
    );
    if (structure && structure.prediction.status !== "scored")
      out.push(h("p", { class: "muted", text: structure.prediction.detail }));
    const go = item => {
      if (item.constraint) select(item.constraint);
      else if (item.regime) {
        Object.assign(state, { family: item.regime.parameter, tier: "both" });
        sync();
        select(item.regime.quantity);
      }
    };
    const findings = (items, empty) =>
      items.length
        ? items.map(item =>
            h("button", {
              type: "button",
              class: "finding",
              text: item.summary,
              disabled: !(item.constraint || item.regime),
              onclick: () => go(item),
            }),
          )
        : [h("p", { class: "muted", text: empty })];
    out.push(
      h("h3", { text: "Where edits stop or lose" }),
      ...findings(summary.bottlenecks, "Nothing blocked and no losing regime."),
    );
    out.push(
      h("h3", { text: "Where edits win" }),
      ...findings(summary.opportunities, "No measured win."),
    );
    if (summary.regimes.length) {
      out.push(
        h("h3", { text: "Measured outcomes by grid occupancy (workgroups per compute unit)" }),
      );
      out.push(
        table(
          ["Edit", "Occupancy", "Edits", "Win", "Loss", "Flat", "Stopped", "Median"],
          summary.regimes.map(regime => {
            const tally = regime.statuses;
            const stopped =
              (tally.blocked || 0) +
              (tally.skipped || 0) +
              (tally.illegal || 0) +
              (tally.error || 0);
            return [
              `${G.domains.get(regime.parameter).label} ${regime.direction}`,
              regime.bucket,
              regime.edits,
              tally.win || 0,
              tally.loss || 0,
              tally.unresolved || 0,
              stopped,
              percent(regime.median_delta_pct),
            ];
          }),
        ),
      );
    }
    const prediction = summary.prediction;
    out.push(h("h3", { text: "Forecasts against measurements" }));
    out.push(
      table(null, [
        [
          "Runtime edits with a forecast",
          `${prediction.forecasts} of ${summary.counts.tiers.edits[RUNTIME] || 0}`,
        ],
        structure && [
          "Compile-time edits with a forecast",
          `${prediction.structural_forecasts} of ${structure.legal} legal`,
        ],
        [
          "Direction agrees with measurement",
          prediction.compared
            ? `${prediction.agree} of ${prediction.compared}`
            : "nothing to compare",
        ],
        prediction.median_abs_error_pct != null && [
          "Median absolute error",
          number(prediction.median_abs_error_pct) + " points",
        ],
        prediction.hardware_mismatch && [
          "Hardware model",
          `scorer ${prediction.modeled_compute_units} CUs, device ${prediction.device_compute_units} CUs`,
        ],
        structure &&
          structure.prediction.hardware_mismatch && [
            "Hardware model, compile-time",
            `scorer ${structure.prediction.modeled_compute_units} CUs, device ${structure.prediction.device_compute_units} CUs`,
          ],
      ]),
    );
    if (summary.next_edits.length) {
      out.push(h("h3", null, "Untested runtime edits, best forecast first ", tierTag(RUNTIME)));
      out.push(
        table(
          ["Edit", "Predicted", ""],
          summary.next_edits.slice(0, 12).map(item => {
            const edit = G.edits.get(item.edit);
            return [
              link(
                item.edit,
                `${edit.label} ${edit.from}→${edit.to} @ ${G.nodes.get(edit.problem).label}`,
              ),
              percent(item.predicted_delta_pct),
              h("button", { type: "button", text: "Add", onclick: () => addToBatch(itemOf(edit)) }),
            ];
          }),
        ),
      );
    }
    if (summary.next_structural_edits.length) {
      out.push(h("h3", null, "Structural edits, best forecast first ", tierTag(COMPILE)));
      out.push(
        table(
          ["Edit", "Predicted", "Rebuild"],
          summary.next_structural_edits.slice(0, 12).map(item => {
            const edit = G.edits.get(item.edit);
            return [
              link(
                item.edit,
                `${edit.label} ${valueText(edit.from)}→${valueText(edit.to)} @ kernel #${edit.solution_index}`,
              ),
              percent(item.predicted_delta_pct),
              item.rebuild,
            ];
          }),
        ),
      );
    }
    out.push(h("h3", { text: "Run commands" }));
    out.push(h("p", { class: "muted", text: `Run from the ${graph.command_template.cwd}.` }));
    for (const command of graph.runnable_commands) {
      if (command.edits.length) break;
      out.push(
        copyBlock(
          `${command.title}${command.requires_gpu ? " (GPU)" : " (CPU)"}`,
          command.shell,
          "command",
        ),
      );
    }
    $("structure").replaceChildren(...out.filter(Boolean));
  }

  // A count in the summary table that filters the graph to exactly those edits.
  function pick(tier, kind, count) {
    return h("button", {
      type: "button",
      class: "link",
      text: String(count),
      title: `Show these ${count} edits`,
      onclick: () => {
        Object.assign(state, { tier, evidence: kind, status: "all", family: "all", query: "" });
        sync();
        select(null, false);
        render(true);
      },
    });
  }

  // Legend: the same marks the canvas draws, with the words that name them.
  function renderLegend() {
    const swatch = (classes, shape) => {
      const picture = svg("svg", { class: "swatch", viewBox: "0 0 30 14", "aria-hidden": "true" });
      if (shape === "line") picture.append(svg("path", { class: "edge " + classes, d: "M1 7H29" }));
      else {
        const group = svg("g", { class: "node " + classes });
        group.append(svg("rect", { class: "body", x: 1, y: 2, width: 28, height: 10, rx: 2 }));
        if (shape === "stripe")
          group.append(svg("rect", { class: "stripe", x: 1, y: 2, width: 5, height: 10, rx: 1 }));
        picture.append(group);
      }
      return picture;
    };
    const key = (picture, word, note) =>
      h("span", { class: "key" }, picture, h("b", { text: word }), h("small", { text: note }));
    const provenance = name => G.provenances.get(name);
    $("legend").replaceChildren(
      h("span", { class: "caption", text: "Tier" }),
      ...[...G.tiers.values()].map(tier =>
        key(swatch("tier-" + tier.name, "stripe"), tierWord(tier.name), tier.cost),
      ),
      h("span", { class: "caption", text: "Evidence" }),
      key(
        swatch("p-static_oracle", "line"),
        provenance("static_oracle").badge,
        "logic file and TensileLite, exact",
      ),
      key(swatch("ev-analytical"), provenance("analytical").badge, "CPU model, ≈, not measured"),
      key(swatch("ev-measured"), provenance("measured").badge, "GPU, against the unchanged kernel"),
      key(swatch("ev-unmeasured"), provenance("unmeasured").badge, "legal, no verdict yet"),
      key(swatch("ev-blocked"), "BLOCKED", "⊘ a guard stopped it"),
      h("span", { class: "caption", text: "%" }),
      h(
        "span",
        { class: "key" },
        h("small", { text: "change in kernel time: negative is faster" }),
      ),
      h("span", { id: "cue", text: "Click a parameter or an edit to pick a value and test it" }),
    );
  }

  // Controls ------------------------------------------------------------------------

  // Show drawer tab `name`, opening the drawer if it is hidden.
  function showTab(name) {
    state.tab = name;
    for (const button of $("tabs").querySelectorAll("button"))
      button.setAttribute("aria-pressed", String(button.dataset.tab === name));
    for (const section of ["structure", "inspect", "batch"]) $(section).hidden = section !== name;
    if ($("drawer").hidden) toggleDrawer();
  }

  // Show or hide the drawer, then reapply the camera to the new canvas size.
  function toggleDrawer() {
    const drawer = $("drawer");
    drawer.hidden = !drawer.hidden;
    $("drawer-toggle").setAttribute("aria-expanded", String(!drawer.hidden));
    applyCamera();
  }

  // Show graphs[position]. Index it, reset selection, filters (not order or search) and
  // batch, refill the controls and panels that depend on the graph, then render and fit.
  function load(position) {
    G = index(graphs[position]);
    G.groups = new Map();
    for (const domain of G.graph.parameter_domains)
      if (domain.group) G.groups.set(domain.group, domain.group_label);
    Object.assign(state, {
      selected: null,
      focus: false,
      tier: "both",
      evidence: "all",
      status: "all",
      family: "all",
      batch: new Map(),
    });
    $("title").textContent = G.graph.title;
    $("title").title = G.graph.title;
    const families = tier =>
      G.graph.parameter_domains
        .filter(domain => domain.tier === tier)
        .map(domain =>
          h("option", { value: domain.name, text: `${domain.label} (${domain.name})` }),
        );
    $("family").replaceChildren(
      h("option", { value: "all", text: "All" }),
      h("optgroup", { label: "Runtime" }, families(RUNTIME)),
      families(COMPILE).length ? h("optgroup", { label: "Compile-time" }, families(COMPILE)) : null,
    );
    const statuses = Object.keys(STATUS).filter(status => G.nodes.has("outcome:" + status));
    $("status").replaceChildren(
      h("option", { value: "all", text: "All outcomes" }),
      ...statuses.map(status => h("option", { value: status, text: STATUS[status][0] })),
    );
    $("focus").disabled = true;
    $("focus").setAttribute("aria-pressed", "false");
    sync();
    renderLegend();
    renderStructure();
    renderInspector();
    renderBatch();
    render(true);
  }

  // Fill a segmented filter with a button per [value, text] that sets state[key] and re-renders.
  function segmented(id, caption, options, key) {
    $(id).replaceChildren(
      h("span", { text: caption }),
      ...options.map(([value, text]) =>
        h("button", {
          type: "button",
          "data-value": value,
          text,
          onclick: () => {
            state[key] = value;
            sync();
            render(true);
          },
        }),
      ),
    );
  }

  // Build the static controls, bind the events and load the first graph. A press that moves
  // less than 4 px is a click (select); a longer one pans. Wheel pans, with Ctrl or Cmd it
  // zooms. Keys: Escape clears, / searches, f and w fit, + and - zoom.
  function start() {
    const canvas = $("canvas");
    segmented("tier", "Tier", TIERS, "tier");
    segmented("evidence", "Evidence", EVIDENCE, "evidence");
    $("order").replaceChildren(...ORDERS.map(([value, text]) => h("option", { value, text })));
    $("edge-types").replaceChildren(
      ...Object.entries(EDGES).map(([type, [text, on]]) =>
        h(
          "label",
          null,
          h("input", {
            type: "checkbox",
            value: type,
            checked: on,
            onchange: event => {
              if (event.target.checked) state.types.add(type);
              else state.types.delete(type);
              drawEdges();
            },
          }),
          text,
        ),
      ),
      h("p", {
        text: "A selected node always shows every edge of its own dependencies and effects.",
      }),
    );
    if (graphs.length > 1) {
      $("run").hidden = false;
      $("run").replaceChildren(
        ...graphs.map((graph, position) =>
          h("option", { value: position, text: `${position + 1}. ${graph.title}` }),
        ),
      );
      $("run").onchange = event => load(Number(event.target.value));
    }
    $("status").onchange = event => {
      state.status = event.target.value;
      render(true);
    };
    $("family").onchange = event => {
      state.family = event.target.value;
      render(true);
    };
    $("order").onchange = event => {
      state.order = event.target.value;
      render(true);
    };
    $("search").oninput = event => {
      state.query = event.target.value.trim().toLowerCase();
      render(true);
    };
    $("focus").onclick = () => select(state.selected, !state.focus);
    $("fit").onclick = () => fit(true);
    $("width").onclick = () => fit(false);
    $("zoom-in").onclick = () => zoom(1.25);
    $("zoom-out").onclick = () => zoom(0.8);
    $("drawer-toggle").onclick = toggleDrawer;
    $("tabs").onclick = event => {
      const button = event.target.closest("button");
      if (button && button.dataset.tab) showTab(button.dataset.tab);
    };

    let drag = null;
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      drag = { x: event.clientX, y: event.clientY, left: camera.x, top: camera.y, moved: false };
    });
    canvas.addEventListener("pointermove", event => {
      if (!drag) return;
      const dx = event.clientX - drag.x,
        dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      if (!drag.moved) {
        drag.moved = true;
        canvas.setPointerCapture(event.pointerId);
        canvas.classList.add("dragging");
      }
      camera.x = drag.left + dx;
      camera.y = drag.top + dy;
      applyCamera();
    });
    const release = event => {
      if (drag && !drag.moved && event.type === "pointerup") {
        const target = event.target.closest(".node");
        select(target ? target.dataset.id : null, target ? undefined : false);
      }
      drag = null;
      canvas.classList.remove("dragging");
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("dblclick", event => {
      const target = event.target.closest(".node");
      if (target) select(target.dataset.id, true);
    });
    canvas.addEventListener(
      "wheel",
      event => {
        event.preventDefault();
        const box = canvas.getBoundingClientRect();
        if (event.ctrlKey || event.metaKey)
          zoom(Math.exp(-event.deltaY * 0.01), event.clientX - box.left, event.clientY - box.top);
        else {
          camera.x -= event.shiftKey ? event.deltaY : event.deltaX;
          camera.y -= event.shiftKey ? 0 : event.deltaY;
          applyCamera();
        }
      },
      { passive: false },
    );
    document.addEventListener("keydown", event => {
      if (event.target.matches("input, select, textarea")) return;
      if (event.key === "Escape") select(null, false);
      else if (event.key === "/") {
        event.preventDefault();
        $("search").focus();
      } else if (event.key === "f") fit(true);
      else if (event.key === "w") fit(false);
      else if (event.key === "+" || event.key === "=") zoom(1.25);
      else if (event.key === "-") zoom(0.8);
    });
    new ResizeObserver(() => {
      if (scene) applyCamera();
    }).observe(canvas);
    load(0);
  }

  // For scripts and agents that drive the page instead of clicking through it.
  window.kintsugiGraph = {
    graph: () => G.graph,
    select,
    neighborhood: id => {
      const part = neighborhood(id);
      return { nodes: [...part.nodes], edges: [...part.edges] };
    },
    compose: selectors =>
      compose(selectors.map(name => itemOf(G.graph.edits.find(edit => edit.selector === name)))),
    filter: changes => {
      Object.assign(state, changes);
      sync();
      render(true);
    },
    visible: () => [...visible],
    drawn: () => [...drawn.keys()],
    reveal,
    diff: id => diffOf(G.edits.get(id)),
    steps: (id, value) => {
      const node = G.nodes.get(id);
      const parameter = node.type === "parameter" ? node : G.nodes.get(G.edits.get(id).parameter);
      return structuralSteps(parameter, value === undefined ? G.edits.get(id).to : value);
    },
  };
  start();
})();
