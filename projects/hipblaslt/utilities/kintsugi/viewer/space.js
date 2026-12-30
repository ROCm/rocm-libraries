// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The parameter space of one logic file (or one size group of a tuning config) at a time.
// Lanes hold field columns, a column holds value cells, and a kernel is one polyline through
// the one cell it binds in each field. What is lit comes from the selected witness alone. No
// stroke is drawn because two cells happen to be lit. A tuning config without a selected
// permutation is a region, with counts per value and no line.
//
// State: ``view`` holds the open file (a prepare() model), the selection, pins, the layout
// plan, the lit cells, the chosen move and the camera. Layout is in world pixels; the camera
// {x, y, k} maps them to stage CSS pixels (stage = world * k + offset).
// Pipeline: payload() -> prepare() per section -> open(): recount() (pin support and band
// counts) -> layout() (view.plan) -> light() (view.lit) -> draw(): drawBase (base canvas:
// lanes, headers, bands), drawPath (path canvas: seam, lit cells, chosen move) and drawLit
// (pooled DOM cells over the lit values, near zoom only).
// Interaction: select() relights and repaints the panels; togglePin() and repin() recount
// and may deselect; relayout() (fold, expand, Show) rebuilds plan and lit; chooseMove() sets
// view.bend, and rebend() recomputes it whenever plan or lit change; pan and zoom only move
// the camera and schedule() a redraw.
(() => {
  "use strict";

  const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  const STATES = ["accepted", "refused", "normalized", "indeterminate", "unprobed"];
  // The last origin is not a request's. A capability fact comes from the context.
  const ORIGINS = ["stored", "file-default", "generator-default", "derived", "context"];
  const ORIGIN_MARK = ["S", "F", "G", "D", "C"];
  const ORIGIN_TEXT = ["stored in the file", "file default", "generator default", "derived", "fact of the context"];
  const CONTEXT = 4; // index of "context" in ORIGINS
  const SIZES = ["launch/M", "launch/N", "launch/Batch", "launch/K"];
  // Layout, in world pixels: column pitch, cell size, header and footer heights, gaps.
  const COLUMN = 124;
  const CELL_W = 112;
  const CELL_H = 19;
  const HEAD = 34;
  const FOOT = 13;
  const ROW_GAP = 30;
  const LANE_GAP = 16;
  const LANE_HEAD = 24;
  const LEFT = 26;
  const GUTTER = 22;
  const FULL = 12; // a listed domain this small shows every value
  const MOST = 8; // cells of a column before the rest fold into one
  const DOM_CAP = 600; // most pooled DOM cells drawLit places
  const DOM_SCALE = 0.55; // below this zoom the lit cells are drawn on the canvas only
  const ITEM = 26; // height of one virtual-list item, in CSS pixels
  const VIEWS = [
    ["all", "Every field"],
    ["varying", "Fields that vary in this file"],
    ["input", "Inputs only"],
    ["derived", "Derived only"],
  ];
  const KERNEL_FILTERS = [
    ["all", "All kernels"],
    ["rows", "With exact rows"],
    ["norows", "Without a row"],
    ["accepted", "Accepted"],
    ["unchecked", "Unchecked declarations"],
  ];
  const FIELD_FILTERS = [
    ["all", "All bound fields"],
    ["differs", "Requested differs from effective"],
    ["stored", "Stored in the file"],
    ["nondefault", "Not the generator default"],
    ["derived", "Derived"],
  ];

  const $ = (id) => document.getElementById(id);
  const node = (tag, className, text) => {
    const made = document.createElement(tag);
    if (className) made.className = className;
    if (text !== undefined) made.textContent = text;
    return made;
  };
  const clear = (parent) => {
    while (parent.firstChild) parent.removeChild(parent.firstChild);
  };
  const options = (select, pairs) => {
    for (const [value, label] of pairs) {
      const option = node("option", "", label);
      option.value = value;
      select.appendChild(option);
    }
  };

  // Typed values ----------------------------------------------------------------------

  // Display text of a typed value: ``f``/``i`` text, ``v`` dotted version, ``s`` set, ``m``
  // map, arrays, scalars. An unknown encoding is shown as its JSON, so the page never throws.
  function show(value) {
    if (value === null || value === undefined) return String(value);
    if (typeof value === "string") return value === "" ? '""' : value;
    if (typeof value !== "object") return String(value);
    if (Array.isArray(value)) return "[" + value.map(show).join(", ") + "]";
    if (typeof value.f === "string" || typeof value.i === "string") return value.f || value.i;
    if (Array.isArray(value.v)) return value.v.map(show).join(".");
    if (Array.isArray(value.s)) return "{" + value.s.map(show).join(", ") + "}";
    if (Array.isArray(value.m) && value.m.every((pair) => Array.isArray(pair) && pair.length === 2)) {
      return "{" + value.m.map((pair) => show(pair[0]) + ": " + show(pair[1])).join(", ") + "}";
    }
    return JSON.stringify(value);
  }

  const number = (value) => (typeof value === "number" ? value : null);
  const CONFIG = "benchmark-config";

  // What a section was read from: a logic file, or one size group of a tuning config.
  function sourceName(source) {
    if (source.config_file !== undefined) return source.config_file + " [" + source.problem + "][" + source.group + "]";
    return source.logic_file;
  }

  // Columns -----------------------------------------------------------------------------

  const CODE = new Int8Array(128).fill(-1);
  for (let index = 0; index < ALPHABET.length; index++) CODE[ALPHABET.charCodeAt(index)] = index - 1;

  // Decode one encoded column to {k, a}, read with at(). A number is the constant value
  // index ``k`` of every slot. A string holds one ALPHABET character per slot, decoding to
  // its alphabet index - 1 (so -1 is unbound). An array holds the per-slot indices.
  function decodeColumn(column, slots) {
    if (typeof column === "number") return { k: column, a: null };
    if (typeof column === "string") {
      const cells = new Int16Array(slots);
      for (let slot = 0; slot < slots; slot++) cells[slot] = CODE[column.charCodeAt(slot)];
      return { k: 0, a: cells };
    }
    return { k: 0, a: Int32Array.from(column) };
  }

  const at = (column, slot) => (column.a ? column.a[slot] : column.k);

  // Decode ``count`` integers from base64 ``text``, stored as zigzag deltas in 7-bit varints
  // (high bit = more). Throws when the stream is truncated, holds more or fewer values than
  // ``count``, or holds a value beyond Number.MAX_SAFE_INTEGER, which is never rounded into
  // another row's key.
  function unpack(text, count) {
    const binary = atob(text);
    const numbers = new Float64Array(count);
    let before = 0;
    let filled = 0;
    let index = 0;
    while (index < binary.length) {
      let code = 0;
      let scale = 1;
      let bits = 0;
      let wide = null; // a BigInt once the code has more bits than a double keeps
      for (;;) {
        if (index >= binary.length) throw new Error("the row index is truncated");
        const byte = binary.charCodeAt(index++);
        if (bits >= 49) {
          if (wide === null) wide = BigInt(code);
          wide += BigInt(byte & 127) << BigInt(bits);
        } else {
          code += (byte & 127) * scale;
          scale *= 128;
        }
        bits += 7;
        if (byte < 128) break;
      }
      if (wide === null) before += code % 2 === 0 ? code / 2 : -(code + 1) / 2;
      else before = Number(BigInt(before) + (wide % 2n === 0n ? wide / 2n : -(wide + 1n) / 2n));
      if (!Number.isSafeInteger(before)) throw new Error("the row index holds an integer this page cannot represent");
      if (filled >= count) throw new Error("the row index holds more values than rows");
      numbers[filled++] = before;
    }
    if (filled !== count) throw new Error("the row index holds fewer values than rows");
    return numbers;
  }

  // Read the embedded #space-data payload, which is plain JSON or deflate-base64 that the browser
  // inflates with DecompressionStream. Resolves to the page payload object.
  async function payload() {
    const holder = $("space-data");
    if (holder.dataset.encoding === "json") return JSON.parse(holder.textContent);
    const binary = atob(holder.textContent.trim());
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
    const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
    const decoder = new TextDecoder();
    let text = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
    }
    return JSON.parse(text + decoder.decode());
  }

  // One logic file ----------------------------------------------------------------------

  // Build the file model the view reads from one payload section. Columns are decoded to
  // {e effective, r requested, o origin} (see decodeColumn), plus ``d`` (column value index ->
  // domain place) and ``same`` ("requested>effective" pairs that are one value written two
  // ways). Context facts become constant columns. The model also holds per-slot masks (live
  // for drawable, and accepted), the census, the decoded row index with lazy rowsOf(slot), the
  // evidence index and, for a tuning config, the merged region. Throws on a malformed row index.
  function prepare(space, catalog) {
    const slots = space.slots;
    const fields = new Map();
    for (const field of catalog.fields) fields.set(field.id, field);
    for (const field of space.fields || []) fields.set(field.id, field);
    const columns = new Map();
    for (const [id, column] of Object.entries(space.columns)) {
      const effective = decodeColumn(column.e, slots);
      columns.set(id, {
        id,
        values: column.values,
        text: column.values.map(show),
        e: effective,
        r: column.r === undefined ? effective : decodeColumn(column.r, slots),
        o: decodeColumn(column.o, slots),
        d: column.d || null,
        same: new Set((column.same || []).map((pair) => pair[0] + ">" + pair[1])),
        total: null,
      });
    }
    // The capability facts of the context: one value per field, the same for every kernel.
    const facts = (space.context && space.context.target) || {};
    for (const field of catalog.fields) {
      if (field.namespace !== "target") continue;
      let value;
      if (Object.prototype.hasOwnProperty.call(facts, field.name)) value = facts[field.name];
      else if (field.assumed !== undefined) value = field.assumed; // read with a default, not probed
      else continue;
      const fixed = { k: 0, a: null };
      columns.set(field.id, { id: field.id, values: [value], text: [show(value)], e: fixed, r: fixed, o: { k: CONTEXT, a: null }, d: null, same: new Set(), total: null });
    }
    const region = space.profile === CONFIG ? mergeRegion(space.region, fields, columns) : null;
    const states = decodeColumn(space.states, slots);
    // Drawable means an accepted witness or an unchecked declaration. A refusal, and a request
    // the generator raised on, has no witness, so it is inspectable and draws nothing.
    const raised = space.indeterminate || {};
    const live = new Uint8Array(slots);
    const accepted = new Uint8Array(slots);
    const loose = new Uint8Array(slots); // lit yet unchecked, so a declaration and not a witness
    const census = { accepted: 0, unchecked: 0, indeterminate: 0, refused: 0 };
    for (let slot = 0; slot < slots; slot++) {
      const state = STATES[at(states, slot)];
      const exception = state === "indeterminate" && Object.prototype.hasOwnProperty.call(raised, String(slot));
      live[slot] = state === "refused" || exception ? 0 : 1;
      accepted[slot] = state === "accepted" ? 1 : 0;
      loose[slot] = live[slot] && !accepted[slot] ? 1 : 0;
      census[accepted[slot] ? "accepted" : live[slot] ? "unchecked" : exception ? "indeterminate" : "refused"]++;
    }
    // A band counts witnesses. What only an unchecked kernel declares is counted apart.
    for (const column of columns.values()) {
      column.total = tally(column, accepted, slots);
      column.declared = census.unchecked ? tally(column, loose, slots) : null;
    }
    const rows = space.rows;
    // ``known`` is false when the export left the row index out. How many rows a kernel
    // has is then unknown, which is not zero.
    const index = { count: rows.count, state: rows.state, cause: rows.cause || "", sizes: [], slot: null, known: !rows.omitted, width: 0, widths: null };
    if (index.known) {
      index.sizes = rows.sizes.map((text) => unpack(text, rows.count));
      index.slot = unpack(rows.slot, rows.count);
      if (typeof rows.width === "string") index.widths = unpack(rows.width, rows.count);
      else index.width = rows.width === undefined ? index.sizes.length : rows.width;
      for (let row = 0; row < rows.count; row++) {
        if (index.slot[row] < 0 || index.slot[row] >= slots) throw new Error("an exact row selects a slot the file lacks");
      }
    }
    // How many components the raw key of a row has. Rows of one file may differ.
    index.widthOf = (row) => (index.widths ? index.widths[row] : index.width);
    index.key = (row) => index.sizes.slice(0, index.widthOf(row)).map((column) => column[row]);
    const perSlot = new Int32Array(slots);
    let bySlot = null;
    if (index.slot) {
      for (let row = 0; row < rows.count; row++) perSlot[index.slot[row]]++;
    }
    const rowsOf = (slot) => {
      if (!index.slot) return [];
      if (!bySlot) {
        bySlot = Array.from({ length: slots }, () => []);
        for (let row = 0; row < rows.count; row++) bySlot[index.slot[row]].push(row);
      }
      return bySlot[slot];
    };
    const evidence = prepareEvidence(space, catalog);
    const config = space.profile === CONFIG;
    const permutation = (slot) => (config ? space.permutations[slot].permutation : slot);
    return { space, catalog, fields, columns, slots, states, live, accepted, census, index, perSlot, rowsOf, evidence, config, region, permutation };
  }

  // Join the region of a tuning config into ``columns``. Adds the values only the region
  // holds and sets each column's region counts, regionOrigin and regionAbsent. A value only
  // the region holds is bound by no witness, so its effective count stays zero. Returns the
  // region summary (permutations, forks, free, groups, customKernels).
  function mergeRegion(held, fields, columns) {
    for (const [id, entry] of Object.entries(held.fields || {})) {
      if (!entry || !Array.isArray(entry.values) || !Array.isArray(entry.counts)) continue;
      const field = fields.get(id);
      const listed = field && field.domain.kind === "enum" ? field.domain.values.map((value) => JSON.stringify(value)) : null;
      let column = columns.get(id);
      if (!column) {
        const none = { k: -1, a: null };
        column = { id, values: [], text: [], e: none, r: none, o: none, d: listed ? [] : null, same: new Set(), total: null };
        columns.set(id, column);
      }
      const keys = new Map(column.values.map((value, index) => [JSON.stringify(value), index]));
      const counts = new Float64Array(column.values.length + entry.values.length);
      entry.values.forEach((value, place) => {
        const key = JSON.stringify(value);
        let index = keys.get(key);
        if (index === undefined) {
          index = column.values.length;
          keys.set(key, index);
          column.values.push(value);
          column.text.push(show(value));
          if (column.d) column.d.push(listed ? listed.indexOf(key) : -1);
        }
        counts[index] += entry.counts[place];
      });
      column.region = counts.slice(0, column.values.length);
      column.regionOrigin = entry.origin;
      column.regionAbsent = entry.absent || 0;
    }
    return {
      permutations: held.permutations,
      forks: held.forks !== false,
      free: held.free || [],
      groups: held.groups || [],
      customKernels: held.custom_kernels,
    };
  }

  // How many values of a column the region requests.
  function requestedValues(column) {
    let requested = 0;
    if (column.region) for (const count of column.region) if (count > 0) requested++;
    return requested;
  }

  // How many member slots hold each value, in the effective facet or the requested one.
  // ``members`` is a 0/1 mask per slot; returns an Int32Array indexed by column value.
  function tally(column, members, slots, facet) {
    const held = facet === "requested" ? column.r : column.e;
    const counts = new Int32Array(column.values.length);
    if (!held.a) {
      if (held.k >= 0) {
        let all = 0;
        for (let slot = 0; slot < slots; slot++) all += members[slot];
        counts[held.k] = all;
      }
      return counts;
    }
    const cells = held.a;
    for (let slot = 0; slot < slots; slot++) {
      if (members[slot] && cells[slot] >= 0) counts[cells[slot]]++;
    }
    return counts;
  }

  // State -------------------------------------------------------------------------------

  const view = {
    data: null,
    files: [],
    file: null,
    slot: -1,
    row: -1,
    // {field, value, text, facet, key}. ``value`` indexes the column's values; a negative
    // one (-2 - domain place) pins a value no witness binds, so the support is empty.
    // The facet says which half of a witness the pin compares, requested or effective.
    pins: [],
    members: null,
    counts: new Map(),
    collapsed: new Set(["context"]),
    expanded: new Set(),
    show: "all",
    plan: null,
    lit: [],
    camera: { x: 0, y: 0, k: 1 },
    kernels: [],
    focus: null,
    focusField: null, // the field the rule overlay explains
    ownField: null, // the field focused from the list or API, restored when a chosen move is dropped
    focusRecord: null, // the move or refusal the rule overlay explains
    move: -1, // the move of the selected kernel whose recipe is shown
    copied: null,
    copyState: null, // "pending", "copied" or "failed": whether the last copy reached the clipboard
    focusItem: null, // the move item the rule overlay explains
    bend: null, // the chosen certified move (bendOf), recomputed by rebend() on every relayout
    dropped: -1, // a kernel that was not lit because it does not satisfy every pin
    timings: [],
  };

  // Layout: grid places come from the catalog; pixels follow from them -------------------

  // The cells of one field's column, top to bottom, and its footer text. A listed domain of
  // at most FULL values (or an expanded one) shows every registered value, then any bound
  // value outside it. Otherwise the bound values show, all but the MOST - 1 most counted
  // folded into one "+N more" cell unless expanded. Returns {cells, where, foot}: ``where``
  // maps each column value index to its cell (folded ones to the fold cell). A cell's
  // ``value`` is a column value index, or -1 for an unbound domain value or the fold.
  function cellsOf(field, column) {
    const domain = field.domain.values || null;
    let foot = "";
    const cells = [];
    const where = column ? new Int32Array(column.values.length).fill(-1) : null;
    const listed = domain && field.domain.kind === "enum" && column && column.d;
    const whole = domain && field.domain.kind === "enum" && (domain.length <= FULL || view.expanded.has(field.id));
    if (whole) {
      const held = new Map();
      if (listed) column.d.forEach((place, value) => place >= 0 && held.set(place, value));
      domain.forEach((value, place) => {
        const bound = held.has(place) ? held.get(place) : -1;
        if (bound >= 0) where[bound] = cells.length;
        cells.push({ value: bound, domain: place, text: show(value), members: null });
      });
      if (column) {
        column.values.forEach((value, bound) => {
          if (where[bound] < 0) {
            where[bound] = cells.length;
            cells.push({ value: bound, domain: -1, text: column.text[bound], members: null, outside: true });
          }
        });
      }
    } else if (column) {
      let kept = column.values.map((_, bound) => bound);
      let rest = [];
      if (kept.length > MOST && !view.expanded.has(field.id)) {
        const weight = column.region || column.total;
        const ranked = kept.slice().sort((a, b) => weight[b] - weight[a] || a - b);
        const chosen = new Set(ranked.slice(0, MOST - 1));
        rest = kept.filter((bound) => !chosen.has(bound));
        kept = kept.filter((bound) => chosen.has(bound));
      }
      for (const bound of kept) {
        where[bound] = cells.length;
        cells.push({ value: bound, domain: -1, text: column.text[bound], members: null });
      }
      if (rest.length) {
        for (const bound of rest) where[bound] = cells.length;
        cells.push({ value: -1, domain: -1, text: "+" + rest.length + " more", members: rest });
      }
    }
    if (domain && !whole && column) {
      // Witnessed means bound as the effective value of an accepted kernel. A value that
      // was only requested, or only declared by an unchecked kernel, is not.
      const witnessed = witnessedValues(column);
      const others = column.values.length - witnessed;
      foot = witnessed + " of " + domain.length + " witnessed" + (others ? " · " + others + " not" : "");
      if (column.region) foot = requestedValues(column) + " of " + domain.length + " requested · " + witnessed + " witnessed";
    }
    else if (domain && !column) foot = domain.length + " registered";
    else if (field.domain.descriptor && !domain) {
      const [low, high] = field.domain.descriptor.range;
      foot = low + " to " + high;
    }
    if (!whole && column && column.values.length > MOST && view.expanded.has(field.id)) {
      foot = (foot ? foot + " · " : "") + "all " + column.values.length + " shown";
    }
    return { cells, where, foot };
  }

  // Whether a click on the field's header shows more values, or fewer again.
  function foldable(field, column) {
    if (field.domain.kind === "enum" && field.domain.values.length > FULL) return true;
    return Boolean(column && column.values.length > MOST);
  }

  // Show every value of field ``id``, or fold them again, then relayout.
  function toggleExpanded(id) {
    if (view.expanded.has(id)) view.expanded.delete(id);
    else view.expanded.add(id);
    relayout();
  }

  // How many values of a column at least one accepted witness binds.
  function witnessedValues(column) {
    let witnessed = 0;
    for (const count of column.total) if (count > 0) witnessed++;
    return witnessed;
  }

  // Whether the current Show choice (view.show) draws a field. Launch sizes have no column
  // and show under "all" or their own block. Another field without a column shows only when
  // it has a listed solution or mi domain to draw.
  function shown(field, column) {
    if (field.namespace === "launch") return view.show === "all" || view.show === field.block;
    if (!column && !(field.domain.values && (field.namespace === "solution" || field.namespace === "mi"))) {
      return false;
    }
    if (view.show === "varying") return Boolean(column && (((column.e.a || column.r.a) && column.values.length > 1) || requestedValues(column) > 1));
    if (view.show === "input") return field.block === "input";
    if (view.show === "derived") return field.block === "derived";
    return true;
  }

  // Place every shown field in world pixels and store the plan in view.plan. It holds ``lanes``
  // (y, height, folded), ``places`` (one per field: x, y, height, cells, where, foot and its
  // grid row's rowTop, rowBottom and rowEnd), ``byField`` and the ``world`` size. Fields sort
  // by catalog grid place, inputs before derived; a lane wraps at catalog.width columns. All
  // place objects are created afresh, so light() and rebend() must follow before the next draw.
  function layout() {
    const file = view.file;
    const catalog = file.catalog;
    const width = catalog.width;
    const byLane = new Map(catalog.lanes.map((lane) => [lane.id, []]));
    const all = Array.from(file.fields.values()).sort(
      (a, b) => a.at[0] - b.at[0] || (a.block === b.block ? 0 : a.block === "input" ? -1 : 1) || a.at[1] - b.at[1] || a.at[2] - b.at[2],
    );
    for (const field of all) {
      const column = file.columns.get(field.id) || null;
      if (shown(field, column)) byLane.get(field.lane).push({ field, column });
    }
    const lanes = [];
    const places = [];
    let y = 10;
    for (const lane of catalog.lanes) {
      const members = byLane.get(lane.id);
      if (!members.length) continue;
      const folded = view.collapsed.has(lane.id);
      const record = { id: lane.id, label: lane.label, y, count: members.length, folded, height: LANE_HEAD };
      y += LANE_HEAD;
      if (!folded) {
        for (let start = 0; start < members.length; start += width) {
          const part = members.slice(start, start + width);
          let tallest = 0;
          const row = [];
          part.forEach((member, index) => {
            const made = cellsOf(member.field, member.column);
            const height = HEAD + made.cells.length * CELL_H + (made.foot ? FOOT : 0);
            tallest = Math.max(tallest, height);
            row.push({
              field: member.field,
              column: member.column,
              cells: made.cells,
              where: made.where,
              foot: made.foot,
              x: LEFT + GUTTER + index * COLUMN,
              y,
              height,
              order: places.length + row.length,
            });
          });
          for (const place of row) {
            place.rowTop = y;
            place.rowBottom = y + tallest;
            place.rowEnd = row[row.length - 1].x;
            places.push(place);
          }
          y += tallest + ROW_GAP;
        }
      }
      record.height = y - record.y;
      lanes.push(record);
      y += LANE_GAP;
    }
    const world = { width: LEFT + 2 * GUTTER + width * COLUMN, height: y };
    const byField = new Map(places.map((place) => [place.field.id, place]));
    view.plan = { lanes, places, byField, world };
  }

  // Support: the witnesses that bind every pin --------------------------------------------

  // The facet a column's cells show. A field the region of a tuning config requests shows
  // requested values; every other column shows what witnesses bind. The two are never mixed.
  const facetOf = (column) => (view.file.region && column && column.region ? "requested" : "effective");

  // Compute the support of the pins into view.members (0/1 per slot: accepted witnesses
  // that bind every pin) and each column's band counts into view.counts.
  function recount() {
    const file = view.file;
    if (!view.pins.length) {
      // Without a pin the band is every accepted witness. An unchecked declaration is
      // lit when selected and counted in no band.
      // The band of a tuning config is its region, the number of permutations that request a
      // value. A value only derived witnesses bind is no part of the region and has no band.
      view.members = file.accepted;
      view.counts = new Map();
      for (const column of file.columns.values()) {
        let counts = column.total;
        if (file.region) counts = column.region || (column.o.k === CONTEXT && !column.o.a ? column.total : new Int32Array(column.values.length));
        view.counts.set(column.id, counts);
      }
      return;
    }
    const members = Uint8Array.from(file.accepted);
    for (const pin of view.pins) {
      const column = file.columns.get(pin.field);
      const held = column && pin.facet === "requested" ? column.r : column && column.e;
      for (let slot = 0; slot < file.slots; slot++) {
        if (members[slot] && (!column || pin.value < 0 || at(held, slot) !== pin.value)) members[slot] = 0;
      }
    }
    view.members = members;
    view.counts = new Map();
    for (const column of file.columns.values()) view.counts.set(column.id, tally(column, members, file.slots, facetOf(column)));
  }

  function supportSize() {
    let size = 0;
    for (let slot = 0; slot < view.file.slots; slot++) size += view.members[slot];
    return size;
  }

  const pinned = (field, value) => view.pins.some((pin) => pin.field === field && pin.value === value);

  // Whether a kernel may be lit: with pins set, only a witness that binds every pin.
  const satisfies = (slot) => !view.pins.length || view.members[slot] === 1;

  // What one witness lights ---------------------------------------------------------------

  // Recompute view.lit for view.slot against the current view.plan. It holds, in plan order, one
  // {place, cell, value, text, origin, asked} per shown field the witness binds. ``asked``
  // is the requested value index when it differs in substance from the effective one, else
  // -1. Launch sizes light from the selected row's key with value -1. Lights nothing when
  // no slot is selected, or it is not drawable, or it fails a pin. Run after every layout().
  function light() {
    const file = view.file;
    const cells = [];
    view.lit = cells;
    if (view.slot < 0 || !file.live[view.slot] || !satisfies(view.slot)) return;
    const slot = view.slot;
    for (const place of view.plan.places) {
      const column = place.column;
      if (!column) {
        const size = SIZES.indexOf(place.field.id);
        if (size >= 0 && view.row >= 0 && file.index.state === "accepted" && file.index.widthOf(view.row) >= SIZES.length) {
          cells.push({ place, cell: 0, value: -1, text: String(file.index.sizes[size][view.row]), origin: -1, asked: -1 });
        }
        continue;
      }
      const effective = at(column.e, slot);
      if (effective < 0) continue;
      const asked = at(column.r, slot);
      const origin = at(column.o, slot);
      cells.push({
        place,
        cell: place.where[effective],
        value: effective,
        text: column.text[effective],
        origin,
        asked: asked >= 0 && asked !== effective && ORIGINS[origin] !== "derived" && !column.same.has(asked + ">" + effective) ? asked : -1,
      });
    }
  }

  // The strokes of the selected witness, for the API: one segment per pair of consecutive
  // bound cells (launch sizes excluded) of that one witness. Field and value ids, not pixels.
  function strokes() {
    if (view.slot < 0) return [];
    const witness = view.file.space.ids[view.slot];
    const bound = view.lit.filter((cell) => cell.value >= 0);
    const segments = [];
    for (let index = 1; index < bound.length; index++) {
      const from = bound[index - 1];
      const to = bound[index];
      segments.push({
        witness,
        slot: view.slot,
        from: { field: from.place.field.id, value: from.value, witness },
        to: { field: to.place.field.id, value: to.value, witness },
      });
    }
    return segments;
  }

  // Drawing -------------------------------------------------------------------------------

  const stage = $("stage");
  const base = $("base");
  const path = $("path");
  const litLayer = $("lit");
  let colors = {};
  let pixel = 1;
  let pool = [];
  let queued = false;

  // Read the CSS custom properties the canvases paint with into ``colors``.
  function palette() {
    const style = getComputedStyle(document.documentElement);
    const names = ["bg", "panel", "ink", "muted", "line", "rule", "lane", "band", "band-ink", "hollow", "hollow-ink", "lit", "lit-ink", "lit-bg", "gold-deep", "gold-pale", "title", "secondary", "requested", "unchecked", "pin", "legal", "seam-bed", "lit-edge", "dest-bg", "dest-ink", "dest-pin-ink"];
    colors = Object.fromEntries(names.map((name) => [name, style.getPropertyValue("--" + name).trim()]));
  }

  const SANS = '"Helvetica Neue", Helvetica, Arial, Arimo, "Liberation Sans", system-ui, sans-serif';
  const MONO = 'ui-monospace, Menlo, Consolas, "DejaVu Sans Mono", monospace';

  // A seam of lacquer, not a ruled line. The path wanders by a fraction of a pixel and its
  // width swells and thins along its length. The noise is a pure function of position, so a
  // redraw gives the same seam. wobble is hash noise in [-1, 1].
  const wobble = (value) => {
    const x = Math.sin(value * 12.9898 + 78.233) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
  };
  // Smooth value noise, so the seam meanders slowly and never jitters.
  const meander = (value) => {
    const cell = Math.floor(value);
    const t = value - cell;
    const ease = t * t * (3 - 2 * t);
    return wobble(cell) * (1 - ease) + wobble(cell + 1) * ease;
  };

  // Resample a polyline about every 6 world pixels, offsetting each sample along the
  // segment normal by meander noise times ``wander`` (default 1); segment ends stay on the
  // path. Returns [x, y, distance travelled] triples.
  function seamPoints(points, wander) {
    const out = [];
    const STEP = 6;
    let travelled = 0;
    for (let index = 0; index < points.length; index++) {
      const [x, y] = points[index];
      if (!index) {
        out.push([x, y, 0]);
        continue;
      }
      const [px, py] = points[index - 1];
      const length = Math.hypot(x - px, y - py);
      if (!length) continue;
      const nx = -(y - py) / length;
      const ny = (x - px) / length;
      const steps = Math.max(1, Math.round(length / STEP));
      for (let step = 1; step <= steps; step++) {
        const t = step / steps;
        travelled += length / steps;
        // Corners and segment ends stay on the path; the middle wanders.
        const fade = Math.min(1, Math.min(step, steps - step) / 3);
        const amount = (wander === undefined ? 1 : wander) * fade * (1.15 * meander((px * 0.7 + py * 1.3 + travelled) / 46) + 0.3 * meander(travelled / 11 + 17));
        out.push([px + (x - px) * t + nx * amount, py + (y - py) * t + ny * amount, travelled]);
      }
    }
    return out;
  }

  // Stroke a seam on ``context`` along ``points``, first a dark bed and then the gold in short
  // runs of slightly varying width. ``dash`` is a line dash; ``alpha`` dims, and ``wander``
  // calms, a seam that only travels between the values it binds. Resets dash and alpha
  // afterwards.
  function strokeSeam(context, points, color, width, dash, alpha, wander) {
    const wandering = seamPoints(points, wander);
    if (wandering.length < 2) return;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.setLineDash(dash || []);
    context.globalAlpha = alpha || 1;
    context.strokeStyle = colors["seam-bed"] || "rgba(0, 0, 0, 0.55)";
    context.lineWidth = width + Math.min(2.2, width * 1.4);
    context.beginPath();
    wandering.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.stroke();
    context.strokeStyle = color;
    const RUN = 7;
    for (let start = 0; start < wandering.length - 1; start += RUN) {
      const end = Math.min(wandering.length - 1, start + RUN);
      context.lineWidth = width * (0.8 + 0.4 * (0.5 + 0.5 * meander(wandering[start][2] / 70 + 3)));
      context.beginPath();
      context.moveTo(wandering[start][0], wandering[start][1]);
      for (let index = start + 1; index <= end; index++) context.lineTo(wandering[index][0], wandering[index][1]);
      context.stroke();
    }
    context.setLineDash([]);
    context.globalAlpha = 1;
  }

  // Size both canvases' backing stores to the stage in device pixels, which clears them;
  // the caller redraws.
  function resize() {
    pixel = window.devicePixelRatio || 1;
    for (const canvas of [base, path]) {
      canvas.width = Math.max(1, Math.round(stage.clientWidth * pixel));
      canvas.height = Math.max(1, Math.round(stage.clientHeight * pixel));
    }
  }

  // Set ``context`` to draw in world pixels, with the device pixel ratio times the camera.
  function camera(context) {
    const { x, y, k } = view.camera;
    context.setTransform(pixel * k, 0, 0, pixel * k, pixel * x, pixel * y);
  }

  // The world rectangle the stage shows, for culling.
  function window_() {
    const { x, y, k } = view.camera;
    return { left: -x / k, top: -y / k, right: (stage.clientWidth - x) / k, bottom: (stage.clientHeight - y) / k };
  }

  const fit = (text, most) => (text.length > most ? text.slice(0, most - 1) + "…" : text);

  // ``text`` cut with an ellipsis to at most ``width`` world pixels in the context's current
  // font, so neighbouring headers never touch whatever the glyph widths. Memoized per font.
  const clipped = new Map();
  function clip(context, text, width) {
    const key = context.font + "\u0000" + width + "\u0000" + text;
    let out = clipped.get(key);
    if (out !== undefined) return out;
    out = text;
    if (context.measureText(out).width > width) {
      let low = 0;
      let high = text.length;
      while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (context.measureText(text.slice(0, middle) + "…").width <= width) low = middle;
        else high = middle - 1;
      }
      out = text.slice(0, low) + "…";
    }
    if (clipped.size > 20000) clipped.clear();
    clipped.set(key, out);
    return out;
  }

  // How many kernels in the band bind ``cell`` of ``place`` (a folded cell sums its members).
  // It is 0 for a cell nobody in the band binds, and for a field without a column.
  function countOf(place, cell) {
    const counts = place.column ? view.counts.get(place.column.id) : null;
    if (!counts) return 0;
    if (cell.members) return cell.members.reduce((sum, bound) => sum + counts[bound], 0);
    return cell.value >= 0 ? counts[cell.value] : 0;
  }

  // The count written at the right of a banded cell, or "" where a count says nothing, as in
  // a single-kernel file without pins or region.
  const tailOf = (count) => (count > 0 && (view.pins.length > 0 || view.file.slots > 1 || view.file.region) ? String(count) : "");

  // Paint the base canvas with lane headers (recording each lane's labelRight for drawPath's
  // clip), field headers, and every value cell as band (count > 0), hollow or pinned, culled
  // to the visible window. Lane headings are drawn at every zoom; field and value text only
  // at zoom >= 0.42.
  function drawBase() {
    const context = base.getContext("2d");
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = colors.bg;
    context.fillRect(0, 0, base.width, base.height);
    camera(context);
    const seen = window_();
    const detail = view.camera.k >= 0.42;
    const plan = view.plan;
    context.textBaseline = "middle";
    for (const lane of plan.lanes) {
      if (lane.y > seen.bottom || lane.y + lane.height < seen.top) continue;
      // A section label in brackets over one hairline rule.
      const middle = lane.y + (LANE_HEAD - 4) / 2;
      context.fillStyle = colors.rule;
      context.fillRect(0, lane.y + LANE_HEAD - 4, plan.world.width, 1);
      let at = 8;
      const say = (text, color, font) => {
        context.fillStyle = color;
        context.font = font;
        context.fillText(text, at, middle);
        at += context.measureText(text).width;
      };
      say(lane.folded ? "▸  " : "▾  ", colors.muted, "12px " + SANS);
      say("[ ", colors["gold-deep"], "500 12px " + MONO);
      say(lane.label, colors.title, "600 13px " + SANS);
      say(" ]", colors["gold-deep"], "500 12px " + MONO);
      say("   " + lane.count + (lane.count === 1 ? " field" : " fields"), colors.muted, "11px " + MONO);
      lane.labelRight = at; // the thread that travels between rows passes behind the label
    }
    for (const place of plan.places) {
      if (place.x > seen.right || place.x + COLUMN < seen.left || place.y > seen.bottom || place.rowBottom < seen.top) continue;
      const field = place.field;
      if (detail) {
        context.fillStyle = field.block === "derived" ? colors.secondary : colors.title;
        context.font = "600 11px " + SANS;
        context.fillText(clip(context, field.name, COLUMN - 10), place.x, place.y + 10);
        context.fillStyle = colors.muted;
        context.font = "10px " + SANS;
        const kind = field.namespace + (field.facets.includes("automatic") ? " · auto" : "");
        context.fillText(clip(context, kind + (field.label && field.label !== field.name ? " · " + field.label : ""), COLUMN - 10), place.x, place.y + 23);
      } else {
        context.fillStyle = colors.line;
        context.fillRect(place.x, place.y + 8, CELL_W, 14);
      }
      place.cells.forEach((cell, index) => {
        const top = place.y + HEAD + index * CELL_H;
        const count = countOf(place, cell);
        if (count > 0) {
          context.fillStyle = colors.band;
          context.fillRect(place.x, top + 1, CELL_W, CELL_H - 2);
        } else {
          context.strokeStyle = colors.hollow;
          context.lineWidth = 1;
          context.setLineDash([3, 3]);
          context.strokeRect(place.x + 0.5, top + 1.5, CELL_W - 1, CELL_H - 3);
          context.setLineDash([]);
        }
        if (!cell.members && pinned(field.id, cell.value >= 0 ? cell.value : -2 - cell.domain)) {
          context.strokeStyle = colors.pin;
          context.lineWidth = 2;
          context.strokeRect(place.x + 1, top + 2, CELL_W - 2, CELL_H - 4);
        }
        if (detail) {
          context.font = "11px " + MONO;
          context.fillStyle = count > 0 ? colors["band-ink"] : colors["hollow-ink"];
          const tail = tailOf(count);
          context.fillText(fit(cell.text, tail ? 15 - tail.length : 16), place.x + 4, top + CELL_H / 2);
          if (tail) {
            context.textAlign = "right";
            context.fillStyle = colors.muted;
            context.font = "10px " + SANS;
            context.fillText(tail, place.x + CELL_W - 4, top + CELL_H / 2);
            context.textAlign = "left";
          }
        }
      });
      if (detail && place.foot) {
        context.fillStyle = colors.muted;
        context.font = "10px " + SANS;
        context.fillText(place.foot, place.x, place.y + HEAD + place.cells.length * CELL_H + 7);
      }
    }
  }

  // World y of the top of a lit cell.
  const cellTop = (lit) => lit.place.y + HEAD + lit.cell * CELL_H;
  // The seam crosses a row in the gap between the headings and the first values, so it never
  // strikes through a value or a footer it does not bind.
  const channelOf = (place) => place.rowTop + HEAD - 3;

  // Paint the path canvas with the selected witness's seam through view.lit, its lit cells,
  // dashed outlines on requested values that differ, then the chosen move (drawBend). The
  // seam is "bind" pieces (a value to the next column's, full weight) and "travel" pieces
  // (thin, around skipped columns and between rows, and clipped from behind lane labels).
  // An unchecked kernel is dashed in the unchecked color. Positions are those of the
  // place objects in view.lit, i.e. of the plan as of the last light().
  function drawPath() {
    const context = path.getContext("2d");
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, path.width, path.height);
    if (!view.lit.length) return;
    camera(context);
    context.textBaseline = "middle";
    const file = view.file;
    const loose = !file.accepted[view.slot];
    const color = loose ? colors.unchecked : colors.lit;
    const right = view.plan.world.width - GUTTER + 6;
    const left = LEFT + 6;
    // Two weights. Full gold where the seam joins one value to the next column's, and a thin
    // thread where it only travels around the columns it skips and from row to row.
    const pieces = [];
    let piece = null;
    const go = (kind, point) => {
      if (!piece || piece.kind !== kind) {
        const last = piece ? piece.points[piece.points.length - 1] : null;
        piece = { kind, points: last ? [last] : [] };
        pieces.push(piece);
      }
      piece.points.push(point);
    };
    let before = null;
    for (const lit of view.lit) {
      const y = cellTop(lit) + CELL_H / 2;
      const x = lit.place.x;
      if (before) {
        const from = before.place.x + CELL_W;
        const fromY = cellTop(before) + CELL_H / 2;
        if (before.place.rowTop === lit.place.rowTop && x - before.place.x <= COLUMN) {
          go("bind", [x, y]);
        } else if (before.place.rowTop === lit.place.rowTop) {
          // The seam passes over the values of a skipped column, not through them.
          const channel = channelOf(lit.place);
          for (const point of [[from + 6, fromY], [from + 6, channel], [x - 6, channel], [x - 6, y], [x, y]]) go("travel", point);
        } else {
          // The seam leaves the row on the right, comes down the page and enters on the left.
          const turn = before.place.rowBottom + ROW_GAP / 2;
          if (before.place.x < before.place.rowEnd) {
            const channel = channelOf(before.place);
            for (const point of [[from + 6, fromY], [from + 6, channel], [right, channel]]) go("travel", point);
          } else {
            go("travel", [right, fromY]);
          }
          go("travel", [right, turn]);
          go("travel", [left, turn]);
          if (x > LEFT + GUTTER) {
            const channel = channelOf(lit.place);
            for (const point of [[left, channel], [x - 6, channel], [x - 6, y]]) go("travel", point);
          } else {
            go("travel", [left, y]);
          }
          go("travel", [x, y]);
        }
      } else {
        go("bind", [x, y]);
      }
      go("bind", [x + CELL_W, y]);
      before = lit;
    }
    const dash = loose ? [7, 5] : null;
    context.save();
    context.beginPath();
    context.rect(-COLUMN, -COLUMN, view.plan.world.width + 2 * COLUMN, view.plan.world.height + 2 * COLUMN);
    for (const lane of view.plan.lanes) if (lane.labelRight) context.rect(2, lane.y, lane.labelRight + 4, LANE_HEAD - 5);
    context.clip("evenodd");
    for (const part of pieces) if (part.kind === "travel") strokeSeam(context, part.points, color, loose ? 1 : 1.1, dash, 0.55, 0.45);
    context.restore();
    for (const part of pieces) if (part.kind === "bind") strokeSeam(context, part.points, color, loose ? 1.8 : 2.2, dash);
    // Each bound value is a dark fragment set in the seam and edged in gold. Far out, where an
    // edge is thinner than a pixel, the fragment is filled with gold so it still reads.
    const near = view.camera.k >= DOM_SCALE;
    context.lineWidth = 1;
    for (const lit of view.lit) {
      const top = cellTop(lit);
      if (near) {
        context.fillStyle = loose ? colors.bg : colors["lit-bg"];
        context.fillRect(lit.place.x, top + 1, CELL_W, CELL_H - 2);
        context.strokeStyle = loose ? color : colors["lit-edge"];
        context.setLineDash(loose ? [3, 2] : []);
        context.strokeRect(lit.place.x + 0.5, top + 1.5, CELL_W - 1, CELL_H - 3);
      } else {
        context.fillStyle = color;
        context.fillRect(lit.place.x, top + 1, CELL_W, CELL_H - 2);
      }
    }
    context.setLineDash([]);
    context.strokeStyle = colors.requested;
    context.lineWidth = 1.5;
    context.setLineDash([4, 3]);
    for (const lit of view.lit) {
      if (lit.asked >= 0) {
        context.strokeRect(lit.place.x + 1, lit.place.y + HEAD + lit.place.where[lit.asked] * CELL_H + 2, CELL_W - 2, CELL_H - 4);
      }
    }
    context.setLineDash([]);
    drawBend(context);
  }

  // A shard: a cell with two corners broken off, the shape of the value a move proposes.
  // Builds the path only; the caller fills and strokes it.
  function shard(context, x, top, width, height, cut) {
    context.beginPath();
    context.moveTo(x, top);
    context.lineTo(x + width - cut, top);
    context.lineTo(x + width, top + cut);
    context.lineTo(x + width, top + height);
    context.lineTo(x + cut, top + height);
    context.lineTo(x, top + height - cut);
    context.closePath();
  }

  // The fields a chosen move changes whose new value has no cell, so the lit cell carries it.
  // Returns a Map from the view.lit entry (keyed by object identity, so view.bend must be
  // computed from the current view.lit, see rebend) to the new value's text.
  function proposals() {
    const found = new Map();
    if (!view.bend) return found;
    for (const moved of view.bend.cells) if ((!moved.place || moved.cell < 0) && moved.from) found.set(moved.from, moved.after);
    return found;
  }

  // Draw view.bend on ``context`` (world transform set). A changed field whose new value has a
  // cell gets a seam from its lit cell to that cell, set as an opaque shard so nothing under
  // it tints the value; one without a cell gets an outline on its lit cell. Released moves
  // are violet and dashed; every other mode is the legal gold. Positions are the place and
  // lit objects of the current plan (rebend keeps them current).
  function drawBend(context) {
    const bend = view.bend;
    if (!bend) return;
    const released = bend.mode === "released";
    const tone = released ? colors.pin : colors.legal;
    const ink = released ? colors["dest-pin-ink"] : colors["dest-ink"];
    const dash = released ? [6, 3] : [];
    const near = view.camera.k >= DOM_SCALE;
    const detail = view.camera.k >= 0.42;
    for (const moved of bend.cells) {
      if ((!moved.place || moved.cell < 0) && moved.from) {
        // No separate cell shows the new value (it may be unbound, or folded). Mark the lit cell; near
        // in, its DOM cell writes the value the move reaches above everything (drawLit).
        const top = cellTop(moved.from);
        context.strokeStyle = tone;
        context.lineWidth = 2;
        context.setLineDash(dash);
        context.strokeRect(moved.from.place.x + 1, top + 1, CELL_W - 2, CELL_H - 2);
        context.setLineDash([]);
        if (!near && detail) {
          context.fillStyle = colors.bg;
          context.font = "600 11px " + MONO;
          context.textAlign = "right";
          context.fillText("→ " + fit(moved.after, 8), moved.from.place.x + CELL_W - 4, top + CELL_H / 2);
          context.textAlign = "left";
        }
        continue;
      }
      if (!moved.place || moved.cell < 0) continue;
      const x = moved.place.x;
      const top = moved.place.y + HEAD + moved.cell * CELL_H;
      if (moved.from) {
        const from = cellTop(moved.from) + CELL_H / 2;
        const joint = [
          [moved.from.place.x + CELL_W, from],
          [x + CELL_W + 6, from],
          [x + CELL_W + 6, top + CELL_H / 2],
          [x + CELL_W, top + CELL_H / 2],
        ];
        strokeSeam(context, joint, tone, 2.8, released ? [6, 3] : null);
      }
      shard(context, x + 0.75, top + 0.75, CELL_W - 1.5, CELL_H - 1.5, 5);
      context.fillStyle = colors["dest-bg"];
      context.fill();
      context.strokeStyle = tone;
      context.lineWidth = 1.5;
      context.setLineDash(released ? [4, 2] : []);
      context.stroke();
      context.setLineDash([]);
      if (detail) {
        // The shard covers the cell's band, so it repeats the cell's count.
        const tail = tailOf(countOf(moved.place, moved.place.cells[moved.cell]));
        context.fillStyle = ink;
        context.font = "700 11px " + MONO;
        context.fillText("→ " + fit(moved.after, tail ? 13 - tail.length : 14), x + 6, top + CELL_H / 2);
        if (tail) {
          context.textAlign = "right";
          context.fillStyle = colors.muted;
          context.font = "10px " + SANS;
          context.fillText(tail, x + CELL_W - 6, top + CELL_H / 2);
          context.textAlign = "left";
        }
      }
    }
    context.setLineDash([]);
  }

  // The pooled DOM cell at ``index`` of the lit layer (text, "to" and origin spans),
  // created on first use. Pool nodes are reused across draws.
  function cellNode(index) {
    let made = pool[index];
    if (!made) {
      made = node("div", "cell");
      made.appendChild(node("span", "text"));
      made.appendChild(node("span", "to"));
      made.appendChild(node("span", "origin"));
      made.tabIndex = -1;
      litLayer.appendChild(made);
      pool[index] = made;
    }
    return made;
  }

  // Place pooled DOM cells over the lit values, and over requested values that differ, when
  // zoom >= DOM_SCALE, at most DOM_CAP of them and culled to the window. The layer is
  // CSS-transformed by the camera, so cells are positioned in world pixels. A lit cell writes
  // an arrow and the value when the chosen move proposes a value with no cell (proposals());
  // its aria-label names any value the move proposes for its field, wherever that is drawn.
  // Hides unused pool nodes.
  function drawLit() {
    const { x, y, k } = view.camera;
    litLayer.style.transform = "translate(" + x + "px," + y + "px) scale(" + k + ")";
    const seen = window_();
    let used = 0;
    if (k >= DOM_SCALE) {
      const loose = !view.file.accepted[view.slot];
      const proposed = proposals();
      // The values the move proposes, by field, for the labels, drawn inline or on their own cell.
      const named = new Map(view.bend ? view.bend.cells.map((moved) => [moved.field, moved.after]) : []);
      const moving = view.bend && view.bend.mode === "released" ? " moving released" : " moving";
      for (const lit of view.lit) {
        const top = cellTop(lit);
        if (lit.place.x > seen.right || lit.place.x + CELL_W < seen.left || top > seen.bottom || top + CELL_H < seen.top) continue;
        if (used >= DOM_CAP) break;
        const made = cellNode(used++);
        made.hidden = false;
        const after = proposed.get(lit);
        made.className = (loose ? "cell lit unchecked" : "cell lit") + (after === undefined ? "" : moving);
        made.children[1].textContent = after === undefined ? "" : "→ " + after;
        made.children[1].hidden = after === undefined;
        made.dataset.field = lit.place.field.id;
        made.dataset.value = String(lit.value);
        made.style.left = lit.place.x + "px";
        made.style.top = top + 1 + "px";
        made.style.width = CELL_W + "px";
        made.style.height = CELL_H - 2 + "px";
        made.style.outline = lit.value >= 0 && pinned(lit.place.field.id, lit.value) ? "2px solid " + colors.pin : "";
        made.firstChild.textContent = lit.text;
        made.lastChild.textContent = lit.origin >= 0 ? ORIGIN_MARK[lit.origin] : "row";
        const offered = named.get(lit.place.field.id);
        made.setAttribute("aria-label", lit.place.field.id + " = " + lit.text + (offered === undefined ? "" : ", the move proposes " + offered));
        if (lit.asked >= 0 && used < DOM_CAP) {
          const mark = cellNode(used++);
          mark.hidden = false;
          mark.className = "cell requested";
          mark.children[1].textContent = "";
          mark.children[1].hidden = true;
          mark.style.outline = "";
          mark.dataset.field = lit.place.field.id;
          mark.dataset.value = String(lit.asked);
          mark.style.left = lit.place.x + "px";
          mark.style.top = lit.place.y + HEAD + lit.place.where[lit.asked] * CELL_H + 1 + "px";
          mark.style.width = CELL_W + "px";
          mark.style.height = CELL_H - 2 + "px";
          mark.firstChild.textContent = lit.place.column.text[lit.asked];
          mark.lastChild.textContent = "asked";
          mark.setAttribute("aria-label", lit.place.field.id + " requested " + lit.place.column.text[lit.asked]);
        }
      }
    }
    for (let index = used; index < pool.length; index++) pool[index].hidden = true;
  }

  // Redraw the path canvas and the DOM layer, and the base canvas too when ``everything``
  // (bands, pins, layout or camera changed).
  function draw(everything) {
    if (!view.plan) return;
    if (everything) drawBase();
    drawPath();
    drawLit();
  }

  // Coalesce redraws into one full draw on the next animation frame.
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      draw(true);
    });
  }

  // Set the camera so the world width fits the stage (scale 0.2 to 1.25); does not draw.
  function fitWidth() {
    const scale = Math.min(1.25, Math.max(0.2, (stage.clientWidth - 12) / view.plan.world.width));
    view.camera = { x: 6, y: 6, k: scale };
  }

  // Zoom by ``factor`` about stage point (cx, cy), clamped to 0.12 to 3, and schedule a redraw.
  function zoom(factor, cx, cy) {
    const { x, y, k } = view.camera;
    const next = Math.min(3, Math.max(0.12, k * factor));
    view.camera = { x: cx - ((cx - x) * next) / k, y: cy - ((cy - y) * next) / k, k: next };
    schedule();
  }

  // Bring field ``id``'s column into view (zooming in to at least 0.8) and schedule a redraw;
  // does nothing for a field not shown.
  function reveal(id) {
    const place = view.plan.byField.get(id);
    if (!place) return;
    const k = Math.max(view.camera.k, 0.8);
    view.camera = { k, x: stage.clientWidth / 2 - (place.x + CELL_W / 2) * k, y: stage.clientHeight / 3 - place.y * k };
    schedule();
  }

  // Hit testing ---------------------------------------------------------------------------

  // What is under a client point: {lane} on a lane header row, {place} on a field header or
  // footer, {place, cell} on a value cell, else null.
  function hit(clientX, clientY) {
    const box = stage.getBoundingClientRect();
    const { x, y, k } = view.camera;
    const wx = (clientX - box.left - x) / k;
    const wy = (clientY - box.top - y) / k;
    for (const lane of view.plan.lanes) {
      if (wy >= lane.y && wy < lane.y + LANE_HEAD - 4) return { lane };
    }
    for (const place of view.plan.places) {
      if (wx < place.x || wx >= place.x + CELL_W || wy < place.y || wy >= place.y + place.height) continue;
      if (wy < place.y + HEAD) return { place };
      const index = Math.floor((wy - place.y - HEAD) / CELL_H);
      return index < place.cells.length ? { place, cell: place.cells[index] } : { place };
    }
    return null;
  }

  // Tooltip text of a hit(): the lane's fold hint, the field's facts, or a cell's counts under
  // the current pins and facet, with what a click does.
  function describe(found) {
    if (found.lane) return found.lane.label + ": " + found.lane.count + " fields. Click to " + (found.lane.folded ? "open." : "fold.");
    const field = found.place.field;
    const lines = [field.id + (field.title ? "  (" + field.title + ")" : "")];
    if (!found.cell) {
      if (field.description) lines.push(field.description);
      lines.push("facets: " + field.facets.join(", "));
      const domain = field.domain;
      if (domain.size !== null && domain.size !== undefined) lines.push("domain: " + domain.size + " values (" + domain.kind + ")");
      else lines.push("domain: " + domain.kind + (domain.validators ? ", checked by " + domain.validators.join(", ") : domain.opaque ? ", opaque" : ""));
      if (domain.kind === "enum" && domain.values.length > FULL) lines.push("Click to " + (view.expanded.has(field.id) ? "show only witnessed values." : "show every registered value."));
      else if (foldable(field, found.place.column)) lines.push("Click to " + (view.expanded.has(field.id) ? "fold the least counted values." : "show every value."));
      return lines.join("\n");
    }
    const cell = found.cell;
    const counts = found.place.column ? view.counts.get(found.place.column.id) : null;
    if (cell.members) {
      const what = facetOf(found.place.column) === "requested" ? "requested by fewer permutations" : "bound by fewer kernels";
      lines.push(cell.members.length + " more values, each " + what + ". Click to show every value.");
      return lines.join("\n");
    }
    lines.push("value: " + cell.text);
    const column = found.place.column;
    if (!view.pins.length && view.file.region && column && !column.region && column.o.k !== CONTEXT && cell.value >= 0) {
      const bound = column.total[cell.value];
      lines.push("not a field this size group requests: a value the derivation binds");
      lines.push(bound > 0 ? "bound by " + bound + " accepted witnesses derived here (effective, not a region count)" : "bound by no accepted witness derived here");
      lines.push("Click to " + (pinned(field.id, cell.value) ? "unpin." : "pin the effective value."));
      return lines.join("\n");
    }
    if (!view.pins.length && column && column.region && cell.value >= 0) {
      const asked = column.region[cell.value];
      const region = view.file.region;
      if (asked > 0) lines.push("requested by " + asked + " of " + region.permutations + " permutations of this size group (" + column.regionOrigin + ")");
      else lines.push("requested by no permutation of this size group");
      if (column.regionAbsent) lines.push(column.regionAbsent + " permutations do not request this field at all");
      const bound = column.total[cell.value];
      lines.push(bound > 0 ? "bound by " + bound + " accepted witnesses derived here" : "bound by no witness derived here: unknown, not illegal");
      lines.push("A region is a set of values, not a path: no line joins them.");
      lines.push("Click to " + (pinned(field.id, cell.value) ? "unpin." : "pin."));
      return lines.join("\n");
    }
    const count = counts && cell.value >= 0 ? counts[cell.value] : 0;
    const scope = view.pins.length ? "accepted kernels that satisfy every pin" : "accepted kernels of this file";
    const verb = facetOf(column) === "requested" ? "requested by " : "bound by ";
    if (count > 0) lines.push(verb + count + " of " + supportSize() + " " + scope);
    else if (view.pins.length) lines.push("none accepted among the kernels that satisfy every pin");
    else if (cell.value >= 0 && found.place.column.declared && found.place.column.declared[cell.value] > 0) {
      lines.push("declared by " + found.place.column.declared[cell.value] + " unchecked kernels and bound by no witness: unknown, not illegal");
    } else if (cell.value >= 0) lines.push("requested or refused only, bound by no witness: unknown, not illegal");
    else lines.push("registered, with no witness in this file: unknown, not illegal");
    if (cell.outside) lines.push("outside the registered domain of this architecture");
    lines.push("Click to " + (pinned(field.id, cell.value >= 0 ? cell.value : -2 - cell.domain) ? "unpin." : "pin."));
    return lines.join("\n");
  }

  // Panels --------------------------------------------------------------------------------

  // Fill the context strip above the stage with facts of the open file or tuning config.
  function strip() {
    const file = view.file;
    const space = file.space;
    const context = space.context;
    const holder = $("strip");
    clear(holder);
    const add = (label, text) => {
      const item = node("span");
      item.appendChild(node("b", "", label));
      item.appendChild(document.createTextNode(text));
      holder.appendChild(item);
    };
    add("context", context.arch + " · ISA " + show(context.isa) + (context.cu_count ? " · " + context.cu_count + " CU" : ""));
    if (file.config) {
      add("config", space.source.config_file + " · problem " + space.source.problem + " · size group " + space.source.group);
      add("problem type", space.source.problem_type);
      add("permutations", file.region.permutations + " in the region · " + file.slots + " derived");
      add("certificate", space.profile + " · scope " + space.scope);
      add("generator", context.generator.slice(0, 12));
      add("fields", file.columns.size + " requested or bound of " + file.fields.size);
      return;
    }
    add("file", space.source.logic_file);
    add("library", space.source.library_type + " · " + space.source.layout + " layout");
    add("kernels", String(file.slots));
    add("rows", file.index.count + (!file.index.known ? " (not in this page)" : file.index.state === "accepted" ? "" : " (" + file.index.state + ")"));
    add("certificate", space.profile + " · scope " + space.scope);
    add("generator", context.generator.slice(0, 12));
    add("fields", file.columns.size + " bound of " + file.fields.size);
  }

  // Kernel-list detail of a slot: macro tile, DepthU, and row count when rows are known.
  function kernelText(slot) {
    const file = view.file;
    const read = (id) => {
      const column = file.columns.get(id);
      if (!column) return null;
      const bound = at(column.e, slot);
      return bound < 0 ? null : column.text[bound];
    };
    const parts = [];
    const m = read("derived/MacroTile0");
    const n = read("derived/MacroTile1");
    if (m !== null && n !== null) parts.push(m + "x" + n);
    const depth = read("solution/DepthU");
    if (depth !== null) parts.push("DU" + depth);
    if (file.index.known && !file.config) parts.push(file.perSlot[slot] + (file.perSlot[slot] === 1 ? " row" : " rows"));
    return parts.join(" · ");
  }

  // Slots the kernel search matches, as a 0/1 mask, or null for an empty query. A number
  // prefix-matches the slot (or permutation); AxB matches the macro tile; sizes match exact
  // row keys by prefix; ``slot:``, ``tile:`` or ``row:`` restrict the kind, else every kind
  // that applies is tried. Other text is a substring of the solution or kernel name.
  function matches(query) {
    const file = view.file;
    const text = query.trim().toLowerCase();
    if (!text) return null;
    const sizes = /^(slot:|tile:|row:)?\s*(\d+(?:\s*x\s*\d+)*)$/.exec(text);
    const found = new Uint8Array(file.slots);
    if (sizes) {
      const kind = sizes[1] || "";
      const wanted = sizes[2].split("x").map((part) => Number(part.trim()));
      if ((kind === "" || kind === "slot:") && wanted.length === 1) {
        const prefix = String(wanted[0]);
        for (let slot = 0; slot < file.slots; slot++) if (String(file.permutation(slot)).startsWith(prefix)) found[slot] = 1;
        if (kind === "slot:") return found;
      }
      if ((kind === "" || kind === "tile:") && wanted.length === 2) {
        const first = file.columns.get("derived/MacroTile0");
        const second = file.columns.get("derived/MacroTile1");
        if (first && second) {
          for (let slot = 0; slot < file.slots; slot++) {
            const a = at(first.e, slot);
            const b = at(second.e, slot);
            if (a >= 0 && b >= 0 && number(first.values[a]) === wanted[0] && number(second.values[b]) === wanted[1]) found[slot] = 1;
          }
        }
        if (kind === "tile:") return found;
      }
      if ((kind === "" || kind === "row:") && file.index.slot && wanted.length <= file.index.sizes.length) {
        for (let row = 0; row < file.index.count; row++) {
          let same = wanted.length <= file.index.widthOf(row);
          for (let place = 0; place < wanted.length && same; place++) same = file.index.sizes[place][row] === wanted[place];
          if (same) found[file.index.slot[row]] = 1;
        }
      }
      return found;
    }
    for (const id of ["record/SolutionNameMin", "record/KernelNameMin"]) {
      const column = file.columns.get(id);
      if (!column) continue;
      const hits = column.text.map((name) => name.toLowerCase().includes(text));
      for (let slot = 0; slot < file.slots; slot++) {
        const bound = at(column.e, slot);
        if (bound >= 0 && hits[bound]) found[slot] = 1;
      }
    }
    return found;
  }

  // Recompute view.kernels from the search, the filter and the pins, update the count line
  // and the virtual list height, and repaint.
  function listKernels() {
    const file = view.file;
    const found = matches($("search").value);
    const filter = $("filter").value;
    const known = file.index.known;
    const kept = [];
    for (let slot = 0; slot < file.slots; slot++) {
      if (found && !found[slot]) continue;
      if (view.pins.length && !view.members[slot]) continue;
      if ((filter === "rows" || filter === "norows") && !known) continue; // unknown is neither
      if (filter === "rows" && !file.perSlot[slot]) continue;
      if (filter === "norows" && file.perSlot[slot]) continue;
      if (filter === "accepted" && !file.accepted[slot]) continue;
      if (filter === "unchecked" && (file.accepted[slot] || !file.live[slot])) continue;
      kept.push(slot);
    }
    view.kernels = kept;
    const note = view.pins.length ? " that satisfy every pin" : "";
    const rowless = !known && (filter === "rows" || filter === "norows") ? ". The rows are not in this page" : "";
    const noun = file.config ? " derived permutations (the region has " + file.region.permutations + ")" : " kernels";
    $("kernel-count").textContent = kept.length + " of " + file.slots + noun + note + rowless;
    $("kernel-items").style.height = kept.length * ITEM + "px";
    paintKernels();
  }

  // Virtual list: rebuild only the items of ``items`` visible in ``list`` (4 spare either
  // side), each ``make(index)`` placed at index * ITEM.
  function paintItems(list, items, count, make) {
    const first = Math.max(0, Math.floor(list.scrollTop / ITEM) - 4);
    const last = Math.min(count, Math.ceil((list.scrollTop + list.clientHeight) / ITEM) + 4);
    clear(items);
    for (let index = first; index < last; index++) {
      const item = make(index);
      item.style.top = index * ITEM + "px";
      items.appendChild(item);
    }
  }

  // Repaint the visible kernel-list items with slot or permutation, state badge and kernelText.
  function paintKernels() {
    const file = view.file;
    paintItems($("kernel-list"), $("kernel-items"), view.kernels.length, (index) => {
      const slot = view.kernels[index];
      const item = node("div", "item");
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", String(slot === view.slot));
      item.dataset.slot = String(slot);
      item.appendChild(node("span", "slot", file.config ? "perm " + file.permutation(slot) : "slot " + slot));
      const state = STATES[at(file.states, slot)];
      if (state === "refused") item.appendChild(node("span", "badge refused", "refused"));
      else if (!file.live[slot]) item.appendChild(node("span", "badge indeterminate", "indeterminate"));
      else if (!file.accepted[slot]) {
        const unchecked = (file.space.unchecked || {})[String(slot)];
        item.appendChild(node("span", "badge unchecked", unchecked ? "unchecked" : "indeterminate"));
      }
      item.appendChild(node("span", "more", kernelText(slot)));
      return item;
    });
  }

  function rowText(row) {
    return view.file.index.key(row).join(" x ");
  }

  // Repaint the row header and the visible exact rows of the selected slot.
  function paintRows() {
    const file = view.file;
    const rows = view.slot >= 0 ? file.rowsOf(view.slot) : [];
    const head = $("row-head");
    if (file && file.config) head.textContent = "A tuning config selects no exact row: its sizes are benchmark problems.";
    else if (view.slot < 0) head.textContent = "Exact rows: select a kernel";
    else if (file.space.rows.omitted) head.textContent = "Exact rows: " + file.index.cause;
    else if (file.index.state !== "accepted") head.textContent = rows.length + " rows, indeterminate: " + file.index.cause;
    else head.textContent = rows.length ? rows.length + " exact rows of slot " + view.slot + " (M x N x batch x K)" : "Slot " + view.slot + " has no exact row. It is lit like any other.";
    $("row-items").style.height = rows.length * ITEM + "px";
    paintItems($("row-list"), $("row-items"), rows.length, (index) => {
      const row = rows[index];
      const item = node("div", "item");
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", String(row === view.row));
      item.dataset.row = String(row);
      item.appendChild(node("span", "slot", "row " + row));
      item.appendChild(node("span", "more", rowText(row)));
      return item;
    });
  }

  // Field id -> inspector row nodes and their last rendered state (see fillInspector).
  let inspectorRows = new Map();

  // Build one inspector row per launch size and per bound column, under lane heads (the
  // context lane last). Rebuilt per file; fillInspector updates the rows in place.
  function buildInspector() {
    const file = view.file;
    const list = $("field-list");
    clear(list);
    inspectorRows = new Map();
    const lanes = new Map(file.catalog.lanes.map((lane) => [lane.id, lane.label]));
    const late = (field) => (field.lane === "context" ? 1 : 0);
    const ordered = Array.from(file.columns.keys())
      .map((id) => file.fields.get(id))
      .sort((a, b) => late(a) - late(b) || a.at[0] - b.at[0] || (a.block === b.block ? 0 : a.block === "input" ? -1 : 1) || a.at[1] - b.at[1] || a.at[2] - b.at[2]);
    let lane = null;
    let head = null;
    for (const field of [...SIZES.map((id) => file.fields.get(id)).filter(Boolean), ...ordered]) {
      if (field.lane !== lane) {
        lane = field.lane;
        head = node("div", "lane-head", lanes.get(lane) || lane);
        list.appendChild(head);
      }
      const row = node("div", "field");
      row.setAttribute("role", "listitem");
      row.dataset.field = field.id;
      row.title = field.id + (field.description ? "\n" + field.description : "");
      const label = node("span", "label", field.name);
      const value = node("span", "value");
      const origin = node("span", "origin");
      const asked = node("span", "asked");
      asked.hidden = true;
      row.append(label, value, origin, asked);
      list.appendChild(row);
      inspectorRows.set(field.id, { row, label, value, origin, asked, head, field, shown: null });
    }
  }

  // Update every inspector row for the selected slot (or the file summary when none) with its
  // value, origin, requested-versus-effective note, model-read and consumed marks. Then apply the
  // field search and filter, hiding lane heads left empty. Writes a row's text only when its
  // state changed.
  function fillInspector() {
    const file = view.file;
    const slot = view.slot;
    const filter = $("field-filter").value;
    const text = $("field-search").value.trim().toLowerCase();
    const heads = new Map();
    const model = file.evidence.model ? file.evidence.model.reads : {};
    const mine = slotEvidence(slot);
    const consumed = new Set(mine && mine.reads ? mine.reads.consumed : []);
    for (const [id, entry] of inspectorRows) {
      const marks = (model[id] ? "M" : "") + (consumed.has(id) ? "C" : "");
      if (entry.marks !== marks) {
        entry.marks = marks;
        entry.label.classList.toggle("model-read", Boolean(model[id]));
        entry.label.classList.toggle("consumed", consumed.has(id));
        entry.label.title = [model[id] ? "read by the model" : "", consumed.has(id) ? "consumed by the returned state copy" : ""].filter(Boolean).join("; ");
      }
      const column = file.columns.get(id);
      let bound = false;
      let value = "";
      let asked = "";
      let origin = -1;
      let differs = false;
      // A refused or raised request is inspectable. Its request and whatever the generator
      // held for it are listed, though nothing of it is drawn. The facts of the context
      // belong to a witness, so a slot without one shows none.
      const fact = column && column.o.k === CONTEXT && !column.o.a;
      if (column && slot >= 0 && (file.live[slot] || !fact)) {
        const effective = at(column.e, slot);
        const requested = at(column.r, slot);
        origin = at(column.o, slot);
        bound = effective >= 0 || requested >= 0;
        value = effective >= 0 ? column.text[effective] : file.live[slot] ? "(not in the derived state)" : "(no derived state)";
        differs = requested >= 0 && requested !== effective && ORIGINS[origin] !== "derived" && !column.same.has(requested + ">" + effective);
        if (requested >= 0 && requested !== effective && !differs && ORIGINS[origin] !== "derived") asked = "written as " + column.text[requested];
        if (differs) {
          const automatic = entry.field.facets.includes("automatic") && column.values[requested] === -1;
          asked = "requested " + column.text[requested] + (automatic ? " (automatic), resolved by the generator" : ", overwritten by the derivation");
        }
      } else if (!column && slot >= 0) {
        const size = SIZES.indexOf(id);
        if (view.row >= 0 && file.index.state === "accepted" && file.index.widthOf(view.row) >= SIZES.length) {
          bound = true;
          value = String(file.index.sizes[size][view.row]);
        }
      } else if (column && slot < 0) {
        value = column.values.length === 1 ? column.text[0] : column.values.length + (file.config ? " values requested or bound" : " values in this file");
      }
      const state = bound + "|" + value + "|" + asked + "|" + origin;
      if (entry.shown !== state) {
        entry.shown = state;
        entry.value.textContent = value;
        entry.origin.textContent = origin >= 0 ? ORIGINS[origin] : !column && bound ? "row" : "";
        entry.origin.hidden = origin < 0 && !(!column && bound);
        entry.asked.textContent = asked;
        entry.asked.hidden = !asked;
        entry.row.classList.toggle("unbound", !bound);
      }
      let keep = slot < 0 ? Boolean(column) : bound;
      if (keep && text) keep = id.toLowerCase().includes(text) || value.toLowerCase().includes(text);
      if (keep && filter === "differs") keep = differs;
      else if (keep && filter === "stored") keep = ORIGINS[origin] === "stored";
      else if (keep && filter === "derived") keep = ORIGINS[origin] === "derived";
      else if (keep && filter === "nondefault") {
        const standard = entry.field.default;
        const effective = column ? at(column.e, slot < 0 ? 0 : slot) : -1;
        keep = standard !== undefined && effective >= 0 && JSON.stringify(column.values[effective]) !== JSON.stringify(standard);
      }
      entry.row.hidden = !keep;
      if (keep) heads.set(entry.head, true);
      else if (!heads.has(entry.head)) heads.set(entry.head, false);
    }
    for (const [head, any] of heads) head.hidden = !any;
  }

  // Rebuild the witness panel with the selected slot's state, certificate, identity, rows, move
  // counts and chosen move; with none selected, the file summary or the region panel.
  function witnessPanel() {
    const file = view.file;
    const holder = $("witness");
    clear(holder);
    const slot = view.slot;
    const title = node("h2");
    const facts = node("dl");
    const fact = (label, text, className) => {
      facts.appendChild(node("dt", "", label));
      facts.appendChild(node("dd", className || "", text));
    };
    if (slot < 0 && file.config) {
      regionPanel(holder, title, facts, fact);
      return;
    }
    if (slot < 0) {
      title.textContent = "No kernel selected";
      holder.appendChild(title);
      holder.appendChild(
        node("p", "note", "Every field shows the band of values the kernels of this file bind, with counts and no strokes. Select a kernel to light the one value it binds in every field."),
      );
      fact("kernels", String(file.slots));
      fact("support", supportSize() + (view.pins.length ? " accepted kernels satisfy every pin" : " accepted witnesses form the band"));
      if (file.census.unchecked) fact("unchecked", file.census.unchecked + " declarations, counted in no band");
      if (file.census.refused) fact("refused", String(file.census.refused));
      holder.appendChild(facts);
      return;
    }
    const state = STATES[at(file.states, slot)];
    const unchecked = (file.space.unchecked || {})[String(slot)];
    const refused = (file.space.refused || {})[String(slot)];
    const raised = (file.space.indeterminate || {})[String(slot)];
    title.appendChild(document.createTextNode(file.config ? "Permutation " + file.permutation(slot) : "Slot " + slot));
    title.appendChild(node("span", "pill " + state, unchecked ? "unchecked" : state));
    holder.appendChild(title);
    if (state === "accepted") fact("certificate", "derives · " + file.space.profile + " · scope " + file.space.scope + " · checked by the generator");
    else if (unchecked) fact("certificate", "none: an unchecked declaration. " + unchecked + ".");
    else if (raised) fact("certificate", "none: indeterminate, not refused. " + raised);
    else fact("certificate", "none: " + (refused || state));
    if (file.config) {
      fact("witness", file.space.ids[slot], "mono");
      fact("context", file.space.context.id, "mono");
      const taken = file.space.permutations[slot].groups;
      const replaced = overridden(file.region.groups, taken);
      file.region.groups.forEach((group, place) => {
        const entry = group.entries[taken[place]];
        const lost = replaced.filter(([owner]) => owner === place).map(([, id]) => id.split("/")[1]);
        fact("group " + place, entryText(entry) + " (one joint entry" + (lost.length ? "; " + lost.join(", ") + " replaced by a later group" : "") + ")");
      });
      fact("requested", requestedCount(slot) + " fields requested, listed in the inspector");
      if (file.live[slot]) fact("bound", view.lit.filter((cell) => cell.value >= 0).length + " fields on the canvas, one value each");
      else fact("drawn", "nothing: a " + (state === "refused" ? "refused" : "raised") + " request has no witness and no line");
      fact("moves", "none asked in this page");
      holder.appendChild(facts);
      return;
    }
    fact("witness", file.space.ids[slot], "mono");
    fact("context", file.space.context.id, "mono");
    const name = file.columns.get("record/SolutionNameMin");
    if (name && at(name.e, slot) >= 0) fact("name", name.text[at(name.e, slot)], "mono name");
    fact("bound", view.lit.filter((cell) => cell.value >= 0).length + " fields on the canvas, one value each");
    fact("rows", file.index.known ? String(file.perSlot[slot]) : "unknown: the row index is not in this page");
    if (view.row >= 0) {
      fact("row " + view.row, file.index.state === "accepted" ? rowText(view.row) + " (M x N x batch x K)" : rowText(view.row) + " · indeterminate: " + file.index.cause);
    }
    const moves = moveItems(slot);
    const tally = (style) => moves.filter((item) => moveStyle(item) === style).length;
    if (state !== "accepted") fact("moves", "none: an unchecked kernel has no moves");
    else if (!moves.length) fact("moves", "none asked in this page");
    else {
      const parts = MOVE_STYLES.map((style) => [style, tally(style)]).filter(([, count]) => count).map(([style, count]) => count + " " + MOVE_TEXT[style]);
      fact("moves", parts.join(", ") + " (below)");
    }
    const bend = view.bend;
    if (bend) {
      fact("chosen move", bend.mode + (bend.result ? " → witness " + bend.result : " → a kernel not stored in this file"), "mono");
      const drawn = bend.cells.map((moved) => nameOf(moved.field) + " " + (moved.before === null ? "?" : moved.before) + " → " + moved.after + (moved.place && moved.cell >= 0 ? "" : moved.from ? " (on the current cell)" : " (not drawn)"));
      fact("changes", drawn.length ? drawn.join(", ") : "none reported");
    }
    holder.appendChild(facts);
  }

  // The values of chosen group entries that a later chosen entry sets again. The generator
  // merges the entries in order, so the last one wins. Each is [group, field].
  function overridden(groups, taken) {
    const found = [];
    groups.forEach((group, place) => {
      const entry = group.entries[taken[place]];
      for (const id of Object.keys(entry.values)) {
        for (let later = place + 1; later < groups.length; later++) {
          if (Object.prototype.hasOwnProperty.call(groups[later].entries[taken[later]].values, id)) {
            found.push([place, id]);
            break;
          }
        }
      }
    });
    return found;
  }

  // How many fields one slot requests, counting what the config or its defaults asked for.
  function requestedCount(slot) {
    let count = 0;
    for (const column of view.file.columns.values()) {
      const origin = at(column.o, slot);
      if (origin >= 0 && origin !== CONTEXT && ORIGINS[origin] !== "derived" && at(column.r, slot) >= 0) count++;
    }
    return count;
  }

  // One group entry as ``name=value`` pairs.
  function entryText(entry) {
    return Object.entries(entry.values).map(([id, value]) => id.split("/")[1] + "=" + show(value)).join(", ");
  }

  // What an unexpanded tuning config lights: counts per value, joint group entries, no line.
  function regionPanel(holder, title, facts, fact) {
    const file = view.file;
    const region = file.region;
    title.appendChild(document.createTextNode("Unexpanded config"));
    title.appendChild(node("span", "pill region", "region"));
    holder.appendChild(title);
    holder.appendChild(
      node("p", "note", "Every field shows the values this size group requests, with how many of its permutations request each. A region is a set, not a path: no line joins its values. Select a permutation to light the one witness it derives."),
    );
    if (!region.forks) fact("permutations", "none: ForkParameters is empty, so the benchmark generates no fork permutation");
    else fact("permutations", String(region.permutations));
    fact("free fields", region.free.length + " fork parameters vary independently");
    region.groups.forEach((group, place) => {
      fact("group " + place, group.entries.length + " joint entries; no combination outside them is a permutation");
      for (const entry of group.entries) fact("", entryText(entry) + " · " + entry.permutations + " permutations", "entry");
    });
    if (region.customKernels) fact("custom kernels", region.customKernels + ", not part of this region");
    const derived = [file.census.accepted + " accepted", file.census.refused + " refused", file.census.indeterminate + " indeterminate"];
    if (file.census.unchecked) derived.push(file.census.unchecked + " unchecked");
    fact("derived", file.slots + " permutations as witnesses: " + derived.join(", "));
    if (view.pins.length) fact("support", supportSize() + " accepted witnesses satisfy every pin");
    holder.appendChild(facts);
  }

  // Rebuild the pin buttons; clicking one removes that pin and calls repin().
  function pinsPanel() {
    const holder = $("pins");
    clear(holder);
    view.pins.forEach((pin, index) => {
      const button = node("button", "pin", pin.field.split("/")[1] + " = " + pin.text + "  ✕");
      button.type = "button";
      button.title = "Unpin " + pin.field;
      button.addEventListener("click", () => {
        view.pins.splice(index, 1);
        repin();
      });
      holder.appendChild(button);
    });
  }

  // Write the status line with pin support, the selection, and a kernel a pin dropped.
  function status() {
    const file = view.file;
    const parts = [];
    if (view.pins.length) parts.push(supportSize() + " of " + file.slots + " kernels satisfy every pin");
    if (file.config) parts.push(view.slot < 0 ? "region: " + file.region.permutations + " permutations, no line" : "permutation " + file.permutation(view.slot));
    else parts.push(view.slot < 0 ? "no kernel selected" : "slot " + view.slot + (view.row >= 0 ? ", row " + view.row : ""));
    if (view.dropped >= 0) parts.push("slot " + view.dropped + " does not satisfy every pin and is not lit");
    $("status").textContent = parts.join(" · ");
  }

  // Evidence ------------------------------------------------------------------------------
  // What saved reports, plans, receipts, oracle queries and the model say about the witnesses
  // of a file. Evidence is about witnesses; it never adds one. A fact that matched no witness
  // is listed as unbound and lights nothing.

  const BLIND = "model cannot see this change";
  const REASONS = {
    "launch-changed": "The comparison changes the kernel and its launch; the model scores one at a time.",
    "split-not-read": "The stock backend does not read GlobalSplitU.",
    "mapping-not-read": "The stock backend does not read WorkGroupMapping here.",
    "no-hardware-profile": "The model has no hardware profile for this architecture.",
    "cu-mismatch": "The file's CU count is not the one the hardware profile models.",
    "grid-limits": "The model scores only a dense, unclustered grid kernel.",
    "missing-input": "An input the model reads is not bound by both witnesses.",
    "invalid-input": "The model rejects an input value of one of the kernels.",
    scorer: "The scorer could not score this comparison.",
  };
  const MOVE_STYLES = ["accepted", "refused", "normalized", "indeterminate", "unprobed", "released"];
  const MOVE_TEXT = {
    accepted: "legal",
    refused: "refused",
    normalized: "normalized",
    indeterminate: "indeterminate",
    unprobed: "unprobed",
    released: "released companion",
  };
  // Why an item has no recipe. Only a certified, applicable move has one.
  const NO_RECIPE = {
    refused: "No recipe: a refused request applies nothing.",
    normalized: "No recipe: the generator normalized this request to another value; the requested value is never applied.",
    indeterminate: "No recipe: the oracle reached no decision for this request.",
    unprobed: "No recipe: a requested value is outside its field's registered domain, so the generator was never asked.",
    slice: "No recipe: this view shows slice verdicts only. See the slice JSON for the patch, or run space why with these values.",
    unpatched: "No recipe: the oracle accepted this request but recorded no patch for it.",
    unrealizable: "No recipe: no realization applies this move (it is not expressible as a runtime override and changes no compile key that a rebuild would apply).",
  };

  const plainNumber = (value) => (value && typeof value === "object" && "f" in value ? Number(value.f) : value);
  const micro = (value) => (typeof plainNumber(value) === "number" ? plainNumber(value).toFixed(1) + " µs" : "?");
  const nameOf = (field) => (field.includes("/") ? field.split("/")[1] : field);

  // Strip the typed-value encoding (see show) to plain JSON values, for patch arguments.
  function untypedValue(value) {
    if (value === null || typeof value !== "object") return value;
    if (Array.isArray(value)) return value.map(untypedValue);
    if ("f" in value) return Number(value.f);
    if ("i" in value) return value.i;
    if ("v" in value) return value.v.map(untypedValue);
    if ("s" in value) return value.s.map(untypedValue);
    return value;
  }

  // Display text of a forecast payload. Only ``ok`` is a number, and an ``ok`` of exactly
  // zero is a tie; every other status says why there is none.
  function forecastText(payload) {
    if (payload.status === "ok") {
      const delta = plainNumber(payload.delta_pct);
      return delta === 0 ? "tie" : (delta > 0 ? "+" : "") + delta.toFixed(2) + "%";
    }
    if (payload.status === "blind") return BLIND;
    if (payload.status === "unsupported") return payload.detail || REASONS[payload.reason] || payload.reason;
    if (payload.status === "error") return "error: " + (payload.detail || "the scorer failed");
    return "not asked";
  }

  // Display text of a measurement payload: signed change, decision, preview flag.
  function measuredText(payload) {
    const delta = plainNumber(payload.delta_pct);
    const change = typeof delta === "number" ? (delta === 0 ? "tie" : (delta > 0 ? "+" : "") + delta.toFixed(2) + "%") : "no change computed";
    return change + (payload.decision ? " (" + payload.decision + ")" : "") + (payload.preview ? " · preview, not a measurement" : "");
  }

  const moveStyle = (item) => item.style;

  const pinText = (pins) =>
    Object.entries(pins)
      .map(([field, value]) => nameOf(field) + " = " + show(value))
      .join(", ");

  // The move items of one oracle request, as {asked, move, style, mode, pins, row: null}: a
  // fixed move only for an accepted request; otherwise the request in its own state, plus a
  // released move beside the refused request it answers.
  function queryItems(entry) {
    const items = [];
    const move = entry.move;
    const style = MOVE_STYLES.includes(entry.state) ? entry.state : "indeterminate";
    if (entry.state === "accepted" && move && move.mode === "fixed") {
      items.push({ asked: entry, move, style: "accepted", mode: "fixed", pins: entry.request, row: null });
      return items;
    }
    items.push({ asked: entry, move: null, style, mode: entry.kind === "slice" ? "slice cell" : "request", pins: entry.request, row: null });
    if (move && move.mode === "released") {
      items.push({ asked: entry, move, style: "released", mode: "released", pins: entry.request, row: null });
    }
    return items;
  }

  // The move item of an imported move or refusal record: {record, style, mode, pins, row}.
  function recordItem(record) {
    const subject = record.subject;
    let style;
    if (record.kind === "refusal") style = record.payload.indeterminate ? "indeterminate" : "refused";
    else if (subject.mode === "released") style = "released";
    else style = record.payload.state === "normalized" ? "normalized" : "accepted";
    const mode = record.kind === "refusal" ? "request" : subject.mode;
    // A launch move or a request of one exact row belongs to that row; a compile-time move is
    // kernel-wide.
    const row = subject.row === undefined ? null : subject.row;
    return { record, style, mode, pins: subject.pins, row };
  }

  // Index a section's evidence for the panels, as records by id and per slot (moves,
  // forecasts, measurements, runtime runs, reads, aliases; a comparison under both its
  // slots), unbound facts, the model's reads, the oracle's request items, the rule inventory
  // (decoded from its positional RULE_KEYS rows, by id and by field name) and influence
  // edges.
  function prepareEvidence(space, catalog) {
    const records = space.evidence || [];
    const bySlot = new Map();
    const entry = (slot) => {
      if (!bySlot.has(slot)) bySlot.set(slot, { moves: [], forecasts: [], measurements: [], runtime: [], reads: null, aliases: [] });
      return bySlot.get(slot);
    };
    const unbound = [];
    let model = null;
    const byId = new Map();
    for (const record of records) {
      byId.set(record.id, record);
      const subject = record.subject;
      if (record.kind === "unbound") unbound.push(record);
      else if (record.kind === "model-reads") model = record.payload;
      else if (record.kind === "reads") entry(subject.slot).reads = record.payload;
      else if (record.kind === "move" || record.kind === "refusal") entry(subject.slot).moves.push(recordItem(record));
      else if (record.kind === "alias") entry(subject.slot).aliases.push(record);
      else if (record.kind === "runtime") entry(subject.slot).runtime.push(record);
      else if (record.kind === "forecast" || record.kind === "measurement") {
        for (const slot of new Set([subject.base.slot, subject.trial.slot])) {
          entry(slot)[record.kind === "forecast" ? "forecasts" : "measurements"].push(record);
        }
      }
    }
    // The requests the oracle's queries asked, whether or not any evidence names them.
    for (const asked of space.requests || []) {
      if (asked.base !== space.ids[asked.slot]) continue;
      entry(asked.slot).moves.push(...queryItems(asked));
    }
    const rules = new Map();
    const byName = new Map();
    for (const row of catalog.inventory || []) {
      const rule = { id: row[0], kind: row[1], module: row[2], function: row[3], line: row[4], message: row[5], fields: row[6] || [] };
      rules.set(rule.id, rule);
      for (const name of rule.fields) {
        if (!byName.has(name)) byName.set(name, []);
        byName.get(name).push(rule);
      }
    }
    // Influence edges are what accepting a pin of one field changed, as the generator reported,
    // namely the stored values it rewrote, the companions it re-derived and the kernel quantities.
    const influence = new Map();
    const influenced = new Map();
    const edges = (pins, found) => {
      const changed = new Set([...Object.keys(found.changes || {}), ...Object.keys(found.closure || {}), ...Object.keys(found.quantities || {})].map(nameOf));
      for (const pinned of Object.keys(pins)) {
        const name = nameOf(pinned);
        for (const other of changed) {
          if (other === name) continue;
          if (!influence.has(name)) influence.set(name, new Set());
          influence.get(name).add(other);
          if (!influenced.has(other)) influenced.set(other, new Set());
          influenced.get(other).add(name);
        }
      }
    };
    for (const record of records) if (record.kind === "move") edges(record.subject.pins, record.payload);
    for (const asked of space.requests || []) if (asked.move) edges(asked.move.request, asked.move);
    return { records, byId, bySlot, unbound, model, rules, byName, influence, influenced, explain: space.explain || {} };
  }

  const slotEvidence = (slot) => (slot >= 0 && view.file.evidence.bySlot.get(slot)) || null;

  // The moves and requests of a kernel. With a row selected, what belongs to another row is
  // left out; kernel-wide moves stay.
  function moveItems(slot) {
    const mine = slotEvidence(slot);
    if (!mine) return [];
    return mine.moves.filter((item) => view.row < 0 || item.row === null || item.row === view.row);
  }

  // A certified move the page can draw: an oracle move, or an imported compile-time move with
  // its changes. Both carry the result's changes; nothing else is assumed about the result.
  function certified(item) {
    if (item.move) return item.move;
    if (item.record && item.record.kind === "move" && item.record.subject.mode !== "launch" && item.record.payload.changes) {
      const payload = item.record.payload;
      return { mode: item.record.subject.mode, result: item.record.subject.result, changes: payload.changes, closure: payload.closure || {}, quantities: payload.quantities || {}, kernel_changed: payload.kernel_changed, patch: null };
    }
    return null;
  }

  // The recipe of a move item: {none: reason}, or {arguments, operations, removed, commands,
  // realization}. An imported move carries its recipe; an oracle move's is built from its
  // patch (--solution and --set lines) and kernel_changed.
  function recipeOf(item) {
    if (item.style !== "accepted" && item.style !== "released") return { none: NO_RECIPE[item.style] || NO_RECIPE.indeterminate };
    if (item.record) {
      if (item.record.kind !== "move") return { none: NO_RECIPE.refused };
      const recipe = item.record.payload.recipe;
      return recipe && (recipe.realization || []).length ? recipe : { none: NO_RECIPE.unrealizable };
    }
    const move = item.move;
    if (!move && item.mode === "slice cell") return { none: NO_RECIPE.slice };
    if (!move || !move.patch) return { none: NO_RECIPE.unpatched };
    const slot = item.asked.slot;
    const lines = ["--solution " + slot];
    for (const operation of move.patch) {
      if (operation.op === "set") lines.push("--set " + operation.key + "=" + JSON.stringify(untypedValue(operation.value)));
    }
    const removed = move.patch.filter((operation) => operation.op === "remove").map((operation) => operation.key);
    const realization = move.kernel_changed === true ? ["rebuild_kernel"] : move.kernel_changed === false ? ["rebuild_library"] : [];
    if (!realization.length) return { none: NO_RECIPE.unrealizable };
    return { arguments: lines, operations: move.patch, removed, commands: [], realization };
  }

  // Copy ``text`` to the clipboard. Sets view.copied and view.copyState ("pending", then
  // "copied" or "failed") and updates #copy-state.
  function copyText(text) {
    view.copied = text;
    view.copyState = "pending";
    const done = (state) => {
      view.copyState = state;
      const note = $("copy-state");
      if (note) note.textContent = state === "copied" ? "Copied." : "Copy failed: select the text below and copy it.";
    };
    try {
      if (!navigator.clipboard || !navigator.clipboard.writeText) return done("failed");
      navigator.clipboard.writeText(text).then(() => done("copied"), () => done("failed"));
    } catch (error) {
      done("failed");
    }
  }

  // The recipe block of a move item (id "recipe"): realization chips, a copy status line and
  // copyable patch arguments and commands, or the reason it has none.
  function recipeBlock(item) {
    const recipe = recipeOf(item);
    const holder = node("div", "recipe");
    holder.id = "recipe";
    if (recipe.none) {
      holder.appendChild(node("p", "note", recipe.none));
      return holder;
    }
    const chips = node("div", "chips");
    for (const option of recipe.realization) chips.appendChild(node("span", "chip", option.replace(/_/g, " ")));
    holder.appendChild(chips);
    const state = node("p", "note", "");
    state.id = "copy-state";
    state.setAttribute("role", "status");
    holder.appendChild(state);
    const block = (label, text) => {
      const head = node("div", "recipe-head");
      head.appendChild(node("span", "", label));
      const button = node("button", "copy", "Copy");
      button.type = "button";
      button.addEventListener("click", () => copyText(text));
      head.appendChild(button);
      holder.appendChild(head);
      holder.appendChild(node("pre", "mono", text));
    };
    if (recipe.arguments && recipe.arguments.length) block("patch arguments", recipe.arguments.join("\n"));
    if (recipe.removed && recipe.removed.length) holder.appendChild(node("p", "note", "The move also removes: " + recipe.removed.join(", ")));
    for (const command of recipe.commands || []) block(command.title + (command.requires_gpu ? " (GPU)" : ""), command.shell);
    return holder;
  }

  // Rebuild the evidence panel of the selected slot with its move items (click to choose), the
  // chosen move's recipe, runtime runs, forecasts and measurements grouped by comparison,
  // and reads. With a row selected, what belongs to another row is left out.
  function evidencePanel() {
    const holder = $("evidence");
    clear(holder);
    const file = view.file;
    const slot = view.slot;
    const facts = file.evidence;
    holder.hidden = slot < 0 && !facts.records.length;
    if (slot < 0) {
      if (facts.records.length) holder.appendChild(node("p", "note", facts.records.length + " evidence records in this file. Select a kernel to see its moves, forecasts and measurements."));
      return;
    }
    const mine = slotEvidence(slot);
    holder.appendChild(node("h3", "", "Moves"));
    const items = moveItems(slot);
    if (!items.length) holder.appendChild(node("p", "note", "none asked in this page"));
    const list = node("div", "moves");
    items.forEach((item, index) => {
      const style = moveStyle(item);
      const row = node("div", "move " + style);
      row.dataset.index = String(index);
      row.tabIndex = 0;
      row.setAttribute("role", "button");
      row.setAttribute("aria-pressed", view.move === index ? "true" : "false");
      row.appendChild(node("span", "pill " + style, MOVE_TEXT[style]));
      row.appendChild(node("span", "mono", pinText(item.pins)));
      row.appendChild(node("span", "mode", item.mode + (item.row !== null ? " · row " + item.row : "") + (item.asked ? " · oracle" : "")));
      const reasons = item.record ? item.record.payload.reasons : item.style !== "released" && item.asked ? item.asked.reasons : null;
      if (reasons && reasons.length && item.style !== "accepted") row.appendChild(node("div", "reason", reasons.join(" · ")));
      if (item.style === "released") {
        const closure = (certified(item) || {}).closure || {};
        row.appendChild(node("div", "reason closure", "with companions: " + Object.entries(closure).map(([field, pair]) => nameOf(field) + " " + show(pair[0]) + " → " + show(pair[1])).join(", ")));
      }
      if (view.move === index) row.classList.add("chosen");
      row.addEventListener("click", () => chooseMove(index));
      row.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          chooseMove(index);
        }
      });
      list.appendChild(row);
    });
    holder.appendChild(list);
    if (view.move >= 0 && items[view.move]) holder.appendChild(recipeBlock(items[view.move]));

    holder.appendChild(node("h3", "", "Evidence & prediction"));
    if (!mine || !(mine.forecasts.length || mine.measurements.length || mine.runtime.length || mine.reads)) {
      holder.appendChild(node("p", "note", "No forecast or measurement names this kernel."));
    }
    const atRow = (subject) => view.row < 0 || subject.row === null || subject.row === view.row;
    if (mine) {
      for (const record of mine.runtime) {
        if (!atRow(record.subject)) continue;
        const subject = record.subject;
        const launch = Object.keys(subject.launch).length ? pinText(subject.launch) : "stored launch";
        const line = node("div", "fact runtime");
        const accepted = record.payload.accepted;
        line.appendChild(node("span", "what", "run · row " + subject.row + " · " + launch + (subject.device ? " · " + subject.device : "")));
        const verdict = accepted === true ? "accepted" : accepted === false ? "refused at run time" : "undecided";
        line.appendChild(node("span", "mono", (record.payload.median_us ? micro(record.payload.median_us) + " · " : "") + verdict));
        holder.appendChild(line);
      }
      const groups = new Map();
      for (const record of [...mine.forecasts, ...mine.measurements]) {
        if (!atRow(record.subject.base)) continue;
        if (!groups.has(record.subject.id)) groups.set(record.subject.id, []);
        groups.get(record.subject.id).push(record);
      }
      for (const group of groups.values()) {
        const subject = group[0].subject;
        const launch = Object.keys(subject.trial.launch).length ? " · " + pinText(subject.base.launch) + " → " + pinText(subject.trial.launch) : "";
        const trial = subject.trial.witness === null ? "its move's result" : "slot " + subject.trial.slot;
        const title = "slot " + subject.base.slot + " → " + trial + (subject.base.row === null ? "" : " · row " + subject.base.row) + launch + (subject.base.device ? " · " + subject.base.device : "");
        const box = node("div", "comparison");
        box.appendChild(node("div", "what", title));
        for (const record of group) {
          const payload = record.payload;
          const line = node("div", "fact " + (record.kind === "forecast" ? "forecast " + payload.status : payload.preview ? "measurement preview" : "measurement"));
          if (record.kind === "forecast") {
            line.appendChild(node("span", "status", payload.status.replace("_", " ")));
            line.appendChild(node("span", "model", payload.model));
            line.appendChild(node("span", "mono", forecastText(payload)));
            if (payload.status === "ok") line.appendChild(node("span", "abs", micro(payload.base_us) + " → " + micro(payload.trial_us)));
            if (payload.precomputed) line.appendChild(node("span", "tag", "precomputed"));
          } else {
            line.appendChild(node("span", "status", payload.preview ? "preview" : "measured"));
            line.appendChild(node("span", "model", payload.verifier || "bench"));
            line.appendChild(node("span", "mono", measuredText(payload)));
            if (payload.base_us) line.appendChild(node("span", "abs", micro(payload.base_us) + " → " + micro(payload.trial_us)));
          }
          box.appendChild(line);
        }
        holder.appendChild(box);
      }
      if (mine.reads) {
        const reads = mine.reads;
        const text = reads.identified
          ? reads.consumed.length + " fields consumed by the returned state copy" + (reads.discarded.length ? ", " + reads.discarded.length + " read only by discarded copies" : "")
          : "the returned state copy could not be identified: no read is called consumed";
        holder.appendChild(node("div", "fact reads", "derivation · " + text));
      }
    }
    if (facts.model) {
      const values = Object.values(facts.model.reads);
      const read = values.filter((value) => value === true).length;
      const unknown = values.filter((value) => value === null).length;
      holder.appendChild(node("div", "fact model", facts.model.model + " reads " + read + " of " + values.length + " fields it was asked about" + (unknown ? ", " + unknown + " unknown" : "") + " (marked in the list)"));
    }
  }

  // Where a value sits among a field's drawn cells, or -1 when no cell shows it.
  function cellOf(place, value) {
    const text = show(value);
    return place.cells.findIndex((cell) => !cell.members && cell.text === text);
  }

  // The result of a certified move, as the move states it. Each field it changes moves from
  // the lit cell to the cell of its new value. Every other field stays the base's; the page
  // never assembles a path from other witnesses. Returns {result, mode, kernelChanged,
  // cells}, each cell {field, before, after, place, cell, from}. ``place`` and ``cell``
  // locate the new value in view.plan (cell -1 if no cell shows it), and ``from`` is the
  // field's view.lit entry. Both belong to the current plan, so call rebend() after layout()
  // or light(). ``before`` does not. A quantity the move gives without its old value reads
  // that value from the slot's effective column, so a filter or fold that hides the field
  // keeps it.
  function bendOf(item) {
    const move = item ? certified(item) : null;
    if (!move) return null;
    // The oracle names fields by identifier; a saved plan by parameter name.
    const fieldOf = (name, order) => (name.includes("/") ? name : order.map((prefix) => prefix + "/" + name).find((id) => view.file.fields.has(id)) || name);
    const stored = ["solution", "mi", "derived"];
    const changed = new Map();
    for (const [field, pair] of Object.entries(move.changes || {})) changed.set(fieldOf(field, stored), pair);
    for (const [field, pair] of Object.entries(move.closure || {})) changed.set(fieldOf(field, stored), pair);
    for (const [name, value] of Object.entries(move.quantities || {})) {
      const field = fieldOf(name, ["derived", "solution", "mi"]);
      if (view.file.fields.has(field) && !changed.has(field)) changed.set(field, [null, value]);
    }
    const bound = (field) => {
      const column = view.file.columns.get(field);
      const effective = column && view.slot >= 0 ? at(column.e, view.slot) : -1;
      return effective >= 0 ? column.text[effective] : null;
    };
    const cells = [];
    for (const [field, pair] of changed) {
      const place = view.plan.byField.get(field) || null;
      const from = view.lit.find((lit) => lit.place.field.id === field) || null;
      const before = pair[0] !== null ? show(pair[0]) : bound(field) !== null ? bound(field) : from ? from.text : null;
      cells.push({ field, before, after: show(pair[1]), place, cell: place ? cellOf(place, pair[1]) : -1, from });
    }
    return { result: move.result || null, mode: move.mode, kernelChanged: move.kernel_changed, cells };
  }

  // Recompute view.bend from the chosen move against the current plan and lit cells. Every
  // change that rebuilds them (Show, fold, expand, pins) calls this, so a proposal is never
  // drawn, labelled or clicked at a cell of the previous layout.
  function rebend() {
    view.bend = view.move >= 0 ? bendOf(moveItems(view.slot)[view.move]) : null;
  }

  // Choose move ``index`` of the selected slot, or unchoose it if chosen. Sets the rule
  // overlay's focus and view.bend, redraws the path, rebuilds the panels and refocuses the row.
  function chooseMove(index) {
    view.move = view.move === index ? -1 : index;
    const item = moveItems(view.slot)[view.move];
    view.focusItem = item || null;
    view.focusRecord = item && item.record ? item.record.id : null;
    if (item) view.focusField = Object.keys(item.pins)[0];
    view.bend = bendOf(item);
    draw(false);
    witnessPanel();
    evidencePanel();
    rulesPanel();
    const chosen = $("evidence").querySelector(".move.chosen");
    if (chosen) chosen.focus();
  }

  // Fill the list of evidence that matched no witness, each with a label and its reason.
  function unboundPanel() {
    const facts = view.file.evidence.unbound;
    const holder = $("unbound");
    holder.hidden = !facts.length;
    $("unbound-head").textContent = facts.length + " unbound fact" + (facts.length === 1 ? "" : "s") + ": matched no witness";
    const list = $("unbound-list");
    clear(list);
    for (const record of facts) {
      const fact = record.payload.fact;
      const change = fact.change || fact.structural || (fact.measurement ? { measured: fact.measurement.edit_id } : null) || fact;
      let what;
      if (change.param) what = change.param + " " + (change.from !== undefined ? change.from + " → " : "") + change.to;
      else if (fact.edit_id) what = "receipt " + String(fact.edit_id).slice(0, 12);
      else if (change.measured) what = "measurement of " + String(change.measured).slice(0, 12);
      else if (fact.unresolved) what = "unresolved exact row " + fact.unresolved.exact_index;
      else what = record.producer.name;
      const item = node("div", "fact unbound-fact");
      item.appendChild(node("span", "what", what));
      item.appendChild(node("span", "note", record.payload.reason));
      list.appendChild(item);
    }
  }

  // The focused rule overlay, off by default. For the focused field or refusal it lists the
  // inventory entries that name it and the influence edges accepted moves reported. A refusal's
  // rules are the call site the oracle recorded, or a labelled match of the message text.
  // Also marks related inspector rows. Lists at most 40 rules.
  function rulesPanel() {
    const holder = $("rules");
    const on = $("overlay").checked;
    holder.hidden = !on;
    for (const entry of inspectorRows.values()) entry.row.classList.remove("related");
    if (!on) return;
    clear(holder);
    const facts = view.file.evidence;
    const item = view.focusItem && ["refused", "indeterminate", "unprobed"].includes(view.focusItem.style) ? view.focusItem : null;
    const record = view.focusRecord ? facts.byId.get(view.focusRecord) : null;
    const refusal = item || (record && record.kind === "refusal" ? recordItem(record) : null);
    const fieldId = view.focusField;
    if (!refusal && !fieldId) {
      holder.appendChild(node("p", "note", "Focus a field in the list, or a move, to see the rules that name it."));
      return;
    }
    let rules = [];
    let title;
    if (refusal) {
      title = "Why " + (refusal.style === "refused" ? "refused" : refusal.style) + ": " + pinText(refusal.pins);
      let ids = [];
      let how = "call-site";
      if (refusal.record) {
        const found = facts.explain[refusal.record.id] || { rules: [], how: "message" };
        ids = found.rules;
        how = found.how;
      } else {
        ids = refusal.asked.rules || [];
      }
      rules = ids.map((id) => facts.rules.get(id)).filter(Boolean);
      holder.appendChild(node("h3", "", title));
      const reasons = refusal.record ? refusal.record.payload.reasons : refusal.asked.reasons;
      for (const reason of reasons || []) holder.appendChild(node("div", "message", reason));
      if (!rules.length) holder.appendChild(node("p", "note", how === "message" ? "No inventory message matches this refusal's text." : "The oracle recorded no rule for this refusal."));
      else holder.appendChild(node("p", "note how", how === "message" ? "Matched by message text: a hint. A saved report keeps only the text, not the rule that refused." : "The rule at the generator's recorded reject() call site."));
    } else {
      title = "Rules naming " + nameOf(fieldId);
      rules = facts.byName.get(nameOf(fieldId)) || [];
      holder.appendChild(node("h3", "", title));
    }
    for (const rule of rules.slice(0, 40)) {
      const line = node("div", "rule " + rule.kind);
      line.appendChild(node("span", "pill", rule.kind));
      line.appendChild(node("span", "mono", rule.module + ":" + rule.line + " " + rule.function));
      line.appendChild(node("div", "message", rule.message));
      holder.appendChild(line);
    }
    if (rules.length > 40) holder.appendChild(node("p", "note", rules.length - 40 + " more rules name it"));
    const name = fieldId ? nameOf(fieldId) : null;
    const out = name ? Array.from(facts.influence.get(name) || []).sort() : [];
    const into = name ? Array.from(facts.influenced.get(name) || []).sort() : [];
    if (out.length) holder.appendChild(node("div", "edge", "changing " + name + " changed: " + out.join(", ")));
    if (into.length) holder.appendChild(node("div", "edge", name + " changed when pinning: " + into.join(", ")));
    if (name && !out.length && !into.length) holder.appendChild(node("p", "note", "No accepted move in this page reports an influence edge of " + name + "."));
    const related = new Set([...out, ...into, ...rules.flatMap((rule) => rule.fields)]);
    for (const entry of inspectorRows.values()) {
      if (related.has(entry.field.name)) entry.row.classList.add("related");
    }
  }

  // Actions -------------------------------------------------------------------------------

  // Selecting a kernel reads the embedded witness table and nothing else.
  // A kernel that does not bind every pin is not selected, so nothing of it stays lit.
  // Clears the chosen move, relights, redraws the path, repaints every panel and appends
  // the time taken to view.timings.
  function select(slot, row) {
    const started = performance.now();
    const kept = slot < 0 || satisfies(slot);
    view.dropped = kept ? -1 : slot;
    view.slot = kept ? slot : -1;
    view.row = row === undefined || !kept ? -1 : row;
    view.move = -1;
    view.focusRecord = null;
    view.focusItem = null;
    view.bend = null;
    light();
    draw(false);
    fillInspector();
    witnessPanel();
    evidencePanel();
    rulesPanel();
    paintKernels();
    paintRows();
    status();
    void stage.offsetHeight;
    view.timings.push(performance.now() - started);
  }

  // Select the slot that owns exact row ``row``; ignored without a row index or out of range.
  function selectRow(row) {
    const file = view.file;
    if (!file.index.slot || row < 0 || row >= file.index.count) return;
    select(file.index.slot[row], row);
  }

  // A change of pins changes the support. A selected kernel outside the new support is
  // deselected with its chosen move, and the lit cells, strokes and chosen move are computed
  // again from what is left. The rule overlay keeps its focus unless that kernel was dropped;
  // then a field the move focused gives way to the one focused from the list, if any.
  function repin() {
    recount();
    view.dropped = view.slot >= 0 && !satisfies(view.slot) ? view.slot : -1;
    if (view.dropped >= 0) {
      view.slot = -1;
      view.row = -1;
      view.focusField = view.ownField;
      view.move = -1;
      view.focusItem = null;
      view.focusRecord = null;
    }
    light();
    rebend();
    pinsPanel();
    listKernels();
    draw(true);
    fillInspector();
    witnessPanel();
    evidencePanel();
    paintRows();
    status();
    if (view.dropped >= 0) rulesPanel();
  }

  // Toggle a pin on (field, value). A field holds at most one pin, so pinning another value
  // replaces it. The pin compares the column's current facet.
  function togglePin(field, value, text) {
    const index = view.pins.findIndex((pin) => pin.field === field && pin.value === value);
    if (index >= 0) view.pins.splice(index, 1);
    else {
      const same = view.pins.findIndex((pin) => pin.field === field);
      if (same >= 0) view.pins.splice(same, 1);
      const column = view.file.columns.get(field);
      const key = column && value >= 0 ? JSON.stringify(column.values[value]) : null;
      view.pins.push({ field, value, text, facet: facetOf(column), key });
    }
    repin();
  }

  // Recompute the plan, the lit cells and the chosen move, then redraw everything. The
  // inspector is rebuilt only when a move is chosen, since what it says is drawn may have changed.
  function relayout() {
    layout();
    light();
    rebend();
    draw(true);
    if (view.bend) witnessPanel();
  }

  // Open file ``index``. Resets the selection, pins, folds and focus, rebuilds the plan, strip,
  // inspector and lists, fits the width and draws.
  function open(index) {
    view.file = view.files[index];
    $("file").value = String(index);
    view.slot = -1;
    view.row = -1;
    view.pins = [];
    for (const option of $("filter").options) {
      option.disabled = !view.file.index.known && (option.value === "rows" || option.value === "norows");
      if (option.disabled && option.selected) $("filter").value = "all";
    }
    view.expanded = new Set();
    view.collapsed = new Set(["context"]);
    view.focusField = null;
    view.ownField = null;
    view.focusRecord = null;
    view.focusItem = null;
    view.bend = null;
    view.move = -1;
    unboundPanel();
    recount();
    layout();
    strip();
    pinsPanel();
    buildInspector();
    resize();
    fitWidth();
    listKernels();
    $("kernel-list").scrollTop = 0;
    select(-1);
    view.timings = [];
    draw(true);
  }

  function legend() {
    const holder = $("legend");
    const add = (className, text) => {
      const item = node("span");
      if (className) item.appendChild(node("i", "swatch " + className));
      item.appendChild(document.createTextNode(text));
      holder.appendChild(item);
    };
    add("lit", "gold seam: the values the selected kernel binds, one per field, joined by its one line");
    add("requested", "requested value that differs from the effective one");
    add("band", "bound by accepted kernels of the file (count); in a tuning config, requested by permutations of its region (count, never a line)");
    add("hollow", "registered, no witness here: unknown, not illegal");
    add("unchecked", "unchecked declaration (dashed line), counted in no band");
    add("pin", "pinned");
    add("move-legal", "proposed kernel changes of a legal move · gold branch to the new value's cell, else → value on the lit cell");
    add("move-break", "refused: a break, explained in gold under Rules");
    add("", "normalized · indeterminate · unprobed · released companion (violet)");
    add("model-read", "field the model reads");
    add("", "origin: " + ORIGIN_MARK.map((mark, index) => mark + " " + ORIGIN_TEXT[index]).join(" · "));
  }

  // Fill the selects and attach every handler, for the toolbar, lists, inspector, the "/" key, and
  // on the stage drag to pan, hover tooltip, click (fold a lane, expand, pin) and wheel
  // (pan; zoom with Ctrl or Cmd).
  function wire() {
    options($("view"), VIEWS);
    options($("filter"), KERNEL_FILTERS);
    options($("field-filter"), FIELD_FILTERS);
    $("file").addEventListener("change", (event) => open(Number(event.target.value)));
    $("view").addEventListener("change", (event) => {
      view.show = event.target.value;
      relayout();
    });
    $("fit").addEventListener("click", () => {
      fitWidth();
      schedule();
    });
    $("zoom-in").addEventListener("click", () => zoom(1.25, stage.clientWidth / 2, stage.clientHeight / 2));
    $("zoom-out").addEventListener("click", () => zoom(0.8, stage.clientWidth / 2, stage.clientHeight / 2));
    $("search").addEventListener("input", listKernels);
    $("filter").addEventListener("change", listKernels);
    $("field-search").addEventListener("input", fillInspector);
    $("field-filter").addEventListener("change", fillInspector);
    $("overlay").addEventListener("change", rulesPanel);
    $("kernel-list").addEventListener("scroll", paintKernels);
    $("row-list").addEventListener("scroll", paintRows);
    $("kernel-items").addEventListener("click", (event) => {
      const item = event.target.closest(".item");
      if (item) select(Number(item.dataset.slot));
    });
    $("row-items").addEventListener("click", (event) => {
      const item = event.target.closest(".item");
      if (item) select(view.slot, Number(item.dataset.row));
    });
    $("kernel-list").addEventListener("keydown", (event) => {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      event.preventDefault();
      const here = view.kernels.indexOf(view.slot);
      const next = Math.min(view.kernels.length - 1, Math.max(0, here + (event.key === "ArrowDown" ? 1 : -1)));
      if (!view.kernels.length) return;
      const list = $("kernel-list");
      if (next * ITEM < list.scrollTop) list.scrollTop = next * ITEM;
      else if ((next + 1) * ITEM > list.scrollTop + list.clientHeight) list.scrollTop = (next + 1) * ITEM - list.clientHeight;
      select(view.kernels[next]);
    });
    // The exact rows step the same way, within the selected kernel; the first key press
    // selects its first row.
    $("row-list").addEventListener("keydown", (event) => {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      event.preventDefault();
      const rows = view.slot >= 0 ? view.file.rowsOf(view.slot) : [];
      if (!rows.length) return;
      const here = rows.indexOf(view.row);
      const next = here < 0 ? 0 : Math.min(rows.length - 1, Math.max(0, here + (event.key === "ArrowDown" ? 1 : -1)));
      const list = $("row-list");
      if (next * ITEM < list.scrollTop) list.scrollTop = next * ITEM;
      else if ((next + 1) * ITEM > list.scrollTop + list.clientHeight) list.scrollTop = (next + 1) * ITEM - list.clientHeight;
      select(view.slot, rows[next]);
    });
    $("field-list").addEventListener("click", (event) => {
      const row = event.target.closest(".field");
      if (!row) return;
      if (view.focus) view.focus.classList.remove("focus");
      view.focus = row;
      row.classList.add("focus");
      view.focusField = row.dataset.field;
      view.ownField = view.focusField;
      view.focusRecord = null;
      view.focusItem = null;
      rulesPanel();
      const field = view.file.fields.get(row.dataset.field);
      if (field && view.collapsed.has(field.lane)) {
        view.collapsed.delete(field.lane);
        relayout();
      }
      reveal(row.dataset.field);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "/" && !/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName)) {
        event.preventDefault();
        $("search").focus();
      }
    });

    let drag = null;
    stage.addEventListener("pointerdown", (event) => {
      drag = { x: event.clientX, y: event.clientY, cx: view.camera.x, cy: view.camera.y, moved: false };
      stage.setPointerCapture(event.pointerId);
    });
    stage.addEventListener("pointermove", (event) => {
      const tip = $("tip");
      if (drag) {
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
        if (drag.moved) {
          stage.classList.add("dragging");
          tip.hidden = true;
          view.camera = { x: drag.cx + dx, y: drag.cy + dy, k: view.camera.k };
          schedule();
        }
        return;
      }
      const found = hit(event.clientX, event.clientY);
      if (!found) {
        tip.hidden = true;
        return;
      }
      const box = stage.getBoundingClientRect();
      tip.textContent = describe(found);
      tip.hidden = false;
      tip.style.left = Math.min(event.clientX - box.left + 14, box.width - 300) + "px";
      tip.style.top = Math.min(event.clientY - box.top + 16, box.height - 80) + "px";
    });
    stage.addEventListener("pointerleave", () => {
      $("tip").hidden = true;
    });
    stage.addEventListener("pointerup", (event) => {
      const moved = drag && drag.moved;
      drag = null;
      stage.classList.remove("dragging");
      if (moved) return;
      const found = hit(event.clientX, event.clientY);
      if (!found) return;
      if (found.lane) {
        if (view.collapsed.has(found.lane.id)) view.collapsed.delete(found.lane.id);
        else view.collapsed.add(found.lane.id);
        relayout();
      } else if (found.cell && found.cell.members) {
        toggleExpanded(found.place.field.id); // the folded values, one cell each
      } else if (found.cell) {
        const cell = found.cell;
        togglePin(found.place.field.id, cell.value >= 0 ? cell.value : -2 - cell.domain, cell.text);
      } else if (found.place && foldable(found.place.field, found.place.column)) {
        toggleExpanded(found.place.field.id);
      }
    });
    stage.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        const box = stage.getBoundingClientRect();
        if (event.ctrlKey || event.metaKey) {
          zoom(Math.exp(-event.deltaY * 0.0022), event.clientX - box.left, event.clientY - box.top);
        } else {
          view.camera = { x: view.camera.x - event.deltaX, y: view.camera.y - event.deltaY, k: view.camera.k };
          schedule();
        }
      },
      { passive: false },
    );
    // The stage changes size when the window does and when a panel around it fills.
    new ResizeObserver(() => {
      resize();
      draw(true);
      paintKernels();
      paintRows();
    }).observe(stage);
  }

  // What a script or a test can ask the page: the same content the canvas shows. Published
  // as window.kintsugiSpace once the page is ready.
  function api() {
    const bound = () => view.lit.filter((cell) => cell.value >= 0);
    return {
      ready: true,
      files: () => view.files.map((file) => sourceName(file.space.source)),
      open,
      select,
      selectRow,
      slots: () => view.file.slots,
      state: () => ({
        slot: view.slot,
        row: view.row,
        profile: view.file.space.profile,
        permutation: view.file.config && view.slot >= 0 ? view.file.permutation(view.slot) : null,
        region: view.file.region ? view.file.region.permutations : null,
        pins: view.pins.map((pin) => ({ field: pin.field, text: pin.text, facet: pin.facet })),
        support: supportSize(),
        accepted: view.file.census.accepted,
        unchecked: view.file.census.unchecked,
        indeterminate: view.file.census.indeterminate,
        refused: view.file.census.refused,
        rows: view.slot < 0 || !view.file.index.known ? null : view.file.perSlot[view.slot],
        rowsKnown: view.file.index.known,
        dropped: view.dropped,
        kernels: view.kernels.length,
        scale: view.camera.k,
        lanes: view.plan.lanes.map((lane) => ({ id: lane.id, folded: lane.folded, fields: lane.count })),
      }),
      order: () => view.plan.places.filter((place) => place.column).map((place) => place.field.id),
      lit: () => bound().map((cell) => ({ field: cell.place.field.id, value: cell.place.column.values[cell.value], text: cell.text, origin: ORIGINS[cell.origin], dimmed: false })),
      launch: () => view.lit.filter((cell) => cell.value < 0).map((cell) => ({ field: cell.place.field.id, text: cell.text })),
      strokes,
      // What the canvas draws: the lit cells, the segments between them and the DOM cells.
      drawn: () => ({ lit: view.lit.length, segments: Math.max(0, view.lit.length - 1), cells: pool.filter((cell) => !cell.hidden).length }),
      foot: (field) => {
        const place = view.plan.byField.get(field);
        return place ? place.foot : null;
      },
      values: (field) => {
        const column = view.file.columns.get(field);
        return column ? { listed: column.values.length, witnessed: witnessedValues(column) } : null;
      },
      // Every value of a field, folded on the canvas or not, with the count of each:
      // in a tuning config the permutations that request it, else the witnesses that bind it.
      entries: (field) => {
        const column = view.file.columns.get(field);
        if (!column) return null;
        const counts = view.counts.get(field);
        const place = view.plan.byField.get(field);
        return column.values.map((value, index) => ({
          value,
          text: column.text[index],
          count: counts ? counts[index] : 0,
          requested: column.region ? column.region[index] : null,
          witnessed: column.total[index],
          folded: Boolean(place && place.where && place.where[index] >= 0 && place.cells[place.where[index]].members),
        }));
      },
      expand: (field, on) => {
        if (on === undefined || on !== view.expanded.has(field)) toggleExpanded(field);
      },
      rowKey: (row) => view.file.index.key(row),
      // The cells the canvas fills as a band, with the count it prints in each.
      band: () => {
        const found = [];
        for (const place of view.plan.places) {
          const counts = place.column ? view.counts.get(place.column.id) : null;
          if (!counts) continue;
          for (const cell of place.cells) {
            if (cell.members || cell.value < 0 || !(counts[cell.value] > 0)) continue;
            found.push({ field: place.field.id, text: cell.text, count: counts[cell.value] });
          }
        }
        return found;
      },
      region: () => (view.file.region ? { permutations: view.file.region.permutations, free: view.file.region.free.slice(), groups: view.file.region.groups } : null),
      // How many pixels of the stroke layer are painted: zero when nothing is selected.
      ink: () => {
        // Read a copy, so the drawing canvas is never put into its slower read-back mode.
        const copy = document.createElement("canvas");
        copy.width = path.width;
        copy.height = path.height;
        const reading = copy.getContext("2d", { willReadFrequently: true });
        reading.drawImage(path, 0, 0);
        const data = reading.getImageData(0, 0, copy.width, copy.height).data;
        let painted = 0;
        for (let index = 3; index < data.length; index += 4) if (data[index]) painted++;
        return painted;
      },
      unpack: (text, count) => Array.from(unpack(text, count)),
      pin: (field, text) => {
        const column = view.file.columns.get(field);
        const value = column ? column.text.indexOf(text) : -1;
        togglePin(field, value >= 0 ? value : -2, text);
      },
      unpin: () => {
        view.pins = [];
        repin();
      },
      search: (text) => {
        $("search").value = text;
        listKernels();
        return view.kernels.slice();
      },
      show: (name) => {
        $("view").value = name;
        view.show = name;
        relayout();
      },
      fold: (lane, folded) => {
        if (folded) view.collapsed.add(lane);
        else view.collapsed.delete(lane);
        relayout();
      },
      zoomTo: (scale) => {
        view.camera = { x: 6, y: 6, k: scale };
        draw(true);
      },
      reveal,
      timings: () => view.timings.slice(),
      evidence: () => {
        const facts = view.file.evidence;
        const mine = slotEvidence(view.slot);
        const plain = (record) => ({ id: record.id, kind: record.kind, payload: record.payload, subject: record.subject });
        return {
          records: facts.records.length,
          unbound: facts.unbound.length,
          moves: moveItems(view.slot).map((item) => ({
            id: item.record ? item.record.id : item.move ? item.move.id : null,
            style: moveStyle(item),
            mode: item.mode,
            row: item.row,
            pins: item.pins,
            query: !item.record,
            reasons: item.record ? item.record.payload.reasons || [] : item.style === "released" ? [] : item.asked.reasons || [],
            recipe: !recipeOf(item).none,
          })),
          forecasts: mine ? mine.forecasts.map((record) => ({ ...plain(record), text: forecastText(record.payload) })) : [],
          measurements: mine ? mine.measurements.map((record) => ({ ...plain(record), text: measuredText(record.payload) })) : [],
          runtime: mine ? mine.runtime.map(plain) : [],
          reads: mine ? mine.reads : null,
          model: facts.model,
        };
      },
      chooseMove: (index) => {
        chooseMove(index);
        const recipe = $("recipe");
        return recipe ? recipe.innerText : null;
      },
      copied: () => view.copied,
      copyState: () => view.copyState,
      bend: () =>
        view.bend && {
          mode: view.bend.mode,
          result: view.bend.result,
          // ``drawn``: the new value's own cell is outlined; ``marked``: the lit cell is.
          cells: view.bend.cells.map((moved) => ({ field: moved.field, before: moved.before, after: moved.after, drawn: Boolean(moved.place && moved.cell >= 0), marked: Boolean(moved.from) })),
        },
      // The cells drawn for a field, in order: the text each shows and its band count (0 for
      // a hollow cell); a folded cell has ``folded`` set.
      cells: (field) => {
        const place = view.plan.byField.get(field);
        return place ? place.cells.map((cell) => ({ text: cell.text, count: countOf(place, cell), folded: Boolean(cell.members) })) : null;
      },
      // The stage box (CSS pixels) of the cell that shows ``text`` in ``field``'s column, or
      // null: where a value is drawn in the current plan, independent of any chosen move.
      cellBox: (field, text) => {
        const place = view.plan.byField.get(field);
        const index = place ? place.cells.findIndex((cell) => !cell.members && cell.text === text) : -1;
        if (index < 0) return null;
        const { x, y, k } = view.camera;
        return { left: x + place.x * k, top: y + (place.y + HEAD + index * CELL_H) * k, width: CELL_W * k, height: CELL_H * k };
      },
      // Where each value a chosen move proposes is drawn, in CSS pixels of the stage.
      destinations: () => {
        if (!view.bend) return [];
        const { x, y, k } = view.camera;
        return view.bend.cells
          .filter((moved) => moved.place && moved.cell >= 0)
          .map((moved) => ({
            field: moved.field,
            after: moved.after,
            left: x + moved.place.x * k,
            top: y + (moved.place.y + HEAD + moved.cell * CELL_H) * k,
            width: CELL_W * k,
            height: CELL_H * k,
          }));
      },
      overlay: (on) => {
        $("overlay").checked = Boolean(on);
        rulesPanel();
        return $("rules").hidden ? null : $("rules").innerText;
      },
      focusField: (field) => {
        view.focusField = field;
        view.ownField = field;
        view.focusRecord = null;
        view.focusItem = null;
        rulesPanel();
        return $("rules").hidden ? null : $("rules").innerText;
      },
      focusRecord: (id) => {
        view.focusRecord = id;
        view.focusItem = null;
        rulesPanel();
        return $("rules").hidden ? null : $("rules").innerText;
      },
      related: () => Array.from(inspectorRows.values()).filter((entry) => entry.row.classList.contains("related")).map((entry) => entry.field.id),
      marks: () => Array.from(inspectorRows.entries()).filter(([, entry]) => entry.marks).map(([id, entry]) => [id, entry.marks]),
      forecastText,
      calls: () => ({ planner: 0, scorer: 0, bench: 0, network: 0 }),
    };
  }

  // Boot: read the colors, fill the legend, wire the handlers, decode the payload, prepare
  // every section, open the first file (and select the payload's slot), then publish the
  // API and set data-ready to "1" ("error" if any step throws).
  async function start() {
    const began = performance.now();
    palette();
    legend();
    wire();
    resize();
    const data = await payload();
    view.data = data;
    view.files = data.spaces.map((space) => prepare(space, data.catalogs[space.catalog]));
    const picker = $("file");
    view.files.forEach((file, index) => {
      const count = file.config ? file.slots + " of " + file.region.permutations + " permutations" : file.slots + " kernels";
      const option = node("option", "", sourceName(file.space.source) + "  (" + count + ")");
      option.value = String(index);
      picker.appendChild(option);
    });
    open(0);
    if (data.select !== undefined) select(data.select);
    window.kintsugiSpace = api();
    window.kintsugiSpace.loaded = performance.now() - began;
    document.documentElement.dataset.ready = "1";
  }

  start().catch((error) => {
    $("status").textContent = "The page could not read its data: " + error.message;
    document.documentElement.dataset.ready = "error";
  });
})();
