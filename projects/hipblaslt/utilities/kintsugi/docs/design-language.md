# Design language

The parameter-space viewer is the reference implementation for Kintsugi's design language. Use
its palette, marks, and drawing rules when you change the viewer, build a new view, or add a
page. [`viewer/space.css`](../viewer/space.css) defines the palette, and
[`viewer/space.js`](../viewer/space.js) draws the marks. The graph viewer has its own style in
[`viewer/graph.css`](../viewer/graph.css) and does not follow this language.

Kintsugi is the craft of mending broken pottery with gold so that the repair stays visible. In
the viewer, a gold seam traces a kernel's settings across a black background. A new fragment on
the seam marks an accepted change, while a visible break, with the generator's reason next to it,
marks a refusal.

## Principles

1. Make every mark legible at 1x zoom before you refine its appearance.
2. In the data, gold marks only what the generator establishes. Reserve it for the values that a
   kernel binds, the moves that the generator accepts, and the generator's explanations of
   refusals. Outside the data, gold appears only in the page mark, the focus ring, and the
   deep-gold brackets and hover edges.
3. A refusal is a valid result from the generator. Keep the red break visible and show the reason
   in gold.
4. Draw only what was witnessed, and never connect two cells merely because both are lit. For
   each region in a tuning config, show counts without drawing a path. Use a dashed outline to
   distinguish an unwitnessed value, whose legality is unknown, from an illegal one.
5. Use a plain black background with hairline rules and white text. Reserve color for the data
   and the exceptions in principle 2.
6. The viewer has no theme toggle and uses the same dark theme even on pages that request a light
   color scheme.

## Palette

The custom properties in the `:root` rule of `viewer/space.css` are the source of truth. The
canvas reads those properties through `palette()`, so editing a color in `:root` updates both the
canvas and the DOM.

| Role | Token | Value | Contrast | Use |
| --- | --- | --- | --- | --- |
| Ground | `--bg`, `--panel` | `#000000` | | Page, panels, and stage |
| Raised | `--raised` | `#111111` | | Inputs, buttons, and hovered items in the kernel and row lists |
| Hairline | `--line`, `--band` | `#262626` | | Panel borders and band fill |
| Rule | `--rule` | `#363636` | | Lane rules and control borders |
| Title | `--title` | `#ffffff` | 21:1 | Headings and bound values in lists |
| Text | `--ink` | `#ececec` | 17.8:1 | Body text |
| Secondary | `--secondary`, `--band-ink` | `#d6d6dd` | 14.5:1 | Labels and values in a band |
| Muted | `--muted` | `#9d9fa2` | 7.9:1 | Counts, notes, and legend |
| Hollow edge | `--hollow` | `#6f6f6f` | 4.2:1 | Dashed outline of an unwitnessed cell |
| Hollow text | `--hollow-ink` | `#8c8c8c` | 6.2:1 | The value inside that outline |
| Gold | `--lit`, `--lit-ink`, `--legal` | `#f8c762` | 13.3:1 | Seam, bound value, and accepted move |
| Pale gold | `--gold-pale`, `--dest-ink` | `#fde7b0` | 17.2:1 | Proposed value |
| Deep gold | `--gold-deep` | `#8a6420` | 3.9:1 | Brackets and hover edges |
| Fragment | `--lit-bg` | `#2b2317` | | Fill of a bound cell |
| Shard | `--dest-bg` | `#1c160d` | | Fill of a proposed value |
| Shu | `--refused` | `#e06c58` | 6.5:1 | Refusal break |
| Persimmon | `--requested`, `--normalized` | `#ee9a5f` | 9.4:1 | Requested value and normalized request |
| Bisque | `--unchecked` | `#cdb894` | 10.9:1 | Unchecked declaration |
| Violet | `--pin` | `#b9a0f2` | 9.4:1 | Pin and released companion |
| Celadon | `--model` | `#72c6b2` | 10.4:1 | Field that a cost model reads |

The table lists WCAG contrast ratios against `#000000`. The ratio is 9.8:1 for gold text on the
fragment fill and 14.7:1 for pale gold text on the shard fill. Reserve deep gold for decoration.
Celadon, violet, and persimmon separate categories, so limit each one to its use in the table.

## Typography

- Prose and names use the sans stack (`--sans`, starting with Helvetica Neue), while values,
  identifiers, commands, and section labels use the mono stack (`--mono`, starting with
  ui-monospace).
- Body text uses a 13 px font with a line height of 1.45.
- Set the 15 px title and the 17 px inspector heading in semibold. Follow the title with an
  italic subtitle in the secondary color.
- Use 11 to 12 px monospace for values, with semibold for bound values. Notes and counts use 10
  to 11.5 px type. At 1x zoom, keep everything that conveys information at 10 px or larger.
- Section labels are 11 px mono with 0.06 em tracking, set between square brackets in deep gold.
- Use an ellipsis when you shorten a label to fit the measured width, and leave a gap between
  adjacent labels.

## Marks

Every mark differs from the others in both shape and color, so the marks stay distinguishable in
grayscale and for readers who cannot tell gold from persimmon.

| Mark | Meaning | Appearance |
| --- | --- | --- |
| Seam | The values that one kernel binds, in field order | The viewer draws a 2.2 px gold line on a darker bed and varies its path slightly to mimic a stroke of lacquer. It uses the seam's position as the seed for that variation so every redraw follows the same path. Where the seam only travels between rows or past a skipped column, it narrows to 1.1 px at 55% opacity and follows the channel above the values without ever crossing a value. |
| Fragment | A bound value | A fragment is gold text on `--lit-bg` with a 1 px gold edge. When zoomed far out, it becomes a solid gold block. |
| Band | The number of accepted kernels that bind a value | A band is a `--band` fill with a count on the right. In a tuning config, the band shows how many permutations in the region request the value. The viewer draws no line through the region, but each accepted permutation is a witness with its own seam. |
| Unwitnessed | A registered value that no kernel in the current data binds | The dashed `--hollow` outline indicates that the value's legality is unknown. The cell has no fill and displays the value in `--hollow-ink`. |
| Requested | The file's requested value when it differs from the effective value | The cell has a dashed persimmon outline and the label `asked`. |
| Unchecked | A declaration that the generator has not checked | The seam and cell outline use dashed bisque lines in place of gold. Band counts exclude unchecked declarations. |
| Proposal | The value that a chosen move sets | The viewer draws a proposal as a shard, which is a cell with two clipped corners, a `--dest-bg` fill, and a gold edge. The shard displays an arrow and the proposed value in pale gold. If no cell shows the new value, the viewer displays both in the lit cell and draws a 2 px gold ring around it. |
| Destination | The cell for the value set by an accepted move | The viewer draws the destination cell as a shard and connects it to the lit cell with a 2.8 px gold seam. |
| Released | An accepted move whose companion fields the generator derives again | The viewer draws the proposal and the destination in violet, with a dashed seam from the lit cell to the destination. In the move list, a double violet rule marks the move. |
| Refusal | A request that the generator refuses | The move row shows the reason in plain text, with a red zigzag break along its left edge. Under Rules, the explanation hangs from a broken gold spine. |
| Undecided (indeterminate) | A request that the oracle probes without reaching a verdict | The move row displays the state label and has a dashed bisque rule along its left edge. |
| Undecided (unprobed) | A request for a value that lies outside the field's registered domain and that the oracle never probes | The move row displays the state label and has a dotted muted rule along its left edge. |
| Pin | A value that the user holds constant | A pinned value has a 2 px violet ring. |

The surface draws only the kernel changes that a legal move proposes. Launch moves leave all
kernel fields unchanged, so the viewer lists them without drawing them. For a slice, the page
keeps only the verdicts and lists each accepted cell as legal, with no drawing and no recipe. The
slice JSON contains each cell's patch.

## Layout and density

- The provenance strip sits between the header bar and the three columns. Below the columns, the
  legend wraps when it cannot fit on one line.
- The surface fills the space between the 270 px kernel list and the inspector, whose width is
  `clamp(336px, 25vw, 410px)`. As the window narrows, the inspector shrinks first.
- Separate panels with 1 px hairlines and keep their backgrounds the same color.
- The surface groups fields into lanes, and each lane is a grid of 124 px columns. A cell is 112
  by 19 px, rows are 30 px apart, and lanes are 16 px apart.
- For a field with an enumerated domain of 12 values or fewer, the column shows every registered
  value followed by any bound values outside the domain. For other fields, the viewer shows only
  values from the file, either bound by witnesses or requested in a tuning config. If there are
  more than 8 such values, the column shows the 7 with the highest counts and folds the rest into
  a single `+N more` cell. Click the field's heading to expand or fold the column.
- A band shows how many accepted kernels bind a value or, in a tuning config, how many
  permutations in the region request it. In either case, once you set a pin, the band counts
  only accepted kernels or permutations that bind every pin.
- Below 0.55x zoom, the viewer draws bound values only on the canvas. It hides field names and
  values below 0.42x so that only the structure remains visible. The minimum zoom for Fit is
  0.2x.

## Interaction states

| State | Treatment |
| --- | --- |
| Hover | Control borders turn deep gold. Items in the kernel and row lists use `--raised`, while inspector fields and move rows use `--accent-bg` (`#221d16`). Hover never adds a gold selection rule or ring. |
| Focus | The 1 px gold focus outline is always visible. Its offset is 2 px except on move rows, where it is 1 px. |
| Selected kernel | The selected row uses `--accent-bg`, with a 2 px gold rule along the left edge to extend the seam into the list. |
| Chosen move | An inset gold ring at 22% opacity marks the chosen move against its `--accent-bg` background. The surface shows the move's proposals. |
| Pinned | A violet ring marks the pinned cell, and a violet chip appears in the header. |
| Dragging | The cursor changes from `grab` to `grabbing`, and nothing else moves. |

Whenever the view changes, the viewer recomputes the chosen move using the visible cells.
Applying a filter, folding a column, pinning a value, and changing the layout all change the
view, so a proposal never stays at a stale position. If a pin excludes the selected kernel, the
viewer clears the selection and its move.

## Motion

The viewer applies state changes immediately without animation and combines redraw requests into
one redraw per animation frame. For a given position, the seam follows the same path on every
redraw. Switching kernels must stay under 50 ms at the 95th percentile, and a browser test
enforces that limit.

## Accessibility

### Targets

- The minimum contrast ratio is 4.5:1 for text against its background and 3:1 for non-text marks.
  Measure text contrast on pixels rendered at 1x zoom because the nominal colors can overstate
  it.
- Use dashes, shards, breaks, double rules, and labels so that every distinction remains clear
  without color.
- Every value that the selected kernel binds or the chosen move proposes can be read as text at
  any zoom level.

### Implementation

- Browser tests sample the rendered digits of a proposed value and of an unwitnessed value at 1x
  zoom, separately from the marks next to them.
- At 0.55x zoom and above, each lit cell on screen is a DOM cell whose `aria-label` names the
  field, the value, and any value that the chosen move proposes for that field.
- Below 0.55x zoom, the viewer has no DOM cells. At 1240 by 800, for example, Fit sets the zoom
  to about 0.48x. At these zoom levels, the inspector is where you read the text, which is every
  bound value and the chosen move's changes. When you zoom far out, a bound cell becomes a solid
  gold block, and a proposal can obscure the value beneath it.
- Moves are buttons that report `aria-pressed`. The up and down arrow keys step through the
  kernel and exact-row listboxes, and `/` focuses the search field.
- Origin marks are 10 px.
- The page declares `color-scheme: only dark` and has no media query for the color scheme.

## Restrictions

- Do not add a gradient, texture, grain, glow, vignette, or tint to a ground or a panel. The
  ground stays plain black. Only the page mark and the gold spine under Rules use gradients for
  shading. Hard-edged gradient stops form the pattern of the refusal zigzag.
- Do not add a light theme, a theme toggle, or a `prefers-color-scheme` branch.
- Use gold for emphasis or decoration only where principle 2 permits it, and reserve red for
  refusals.
- Do not draw a line that the data did not witness or a path through a region.
- Do not add KPI tiles, gauges, charts, or logos. Show how the parameter space is organized and
  let users test an edit.
- Do not use starfields, glowing nodes, or constellations.
- Do not animate the viewer.
- In JavaScript, read every color from the palette.

## Related pages

- [Parameter space](parameter-space.md)
- [Optimization graph](optimization-graph.md)
- [Testing](testing.md)
