# RFC 0027: Runtime Generation of Engine Integration Test Cases

- Contributors: (unassigned — draft for comment)
- **Status**: Planned
- **Status notes**: Proposed. No generated-cases mode, model format, generator, envelope, or
  ledger exists yet. Section 16 summarizes early, prototype experiments that informed this
  proposal; it describes no shipped code.
- **Last verified**: 2026-12-02 against `develop` (`75e2b9479ce4`)

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Scope](#3-scope)
4. [Design Overview](#4-design-overview)
5. [Models, Axes, and Pins](#5-models-axes-and-pins)
6. [Generators](#6-generators)
7. [Tiers and Streaming Execution](#7-tiers-and-streaming-execution)
8. [Envelopes, Narrowing, and Late Declines](#8-envelopes-narrowing-and-late-declines)
9. [Support Claims and the Ledger](#9-support-claims-and-the-ledger)
10. [Known Gaps and Drift Checks](#10-known-gaps-and-drift-checks)
11. [Tolerances](#11-tolerances)
12. [Fuzzing](#12-fuzzing)
13. [Reporting](#13-reporting)
14. [Feature Inventory: Bundles Compared to the Proposed Mode](#14-feature-inventory-bundles-compared-to-the-proposed-mode)
15. [Migration Path](#15-migration-path)
16. [Feasibility Evidence](#16-feasibility-evidence)
17. [Alternatives Considered](#17-alternatives-considered)
18. [Risks](#18-risks)
19. [Open Questions and Future Work](#19-open-questions-and-future-work)
20. [Glossary](#20-glossary)
21. [References and Prior Art](#21-references-and-prior-art)

Appendix A: [Proposed Agent-Assisted Workflows](#appendix-a-proposed-agent-assisted-workflows)

Appendix B: [Worked Example (SDPA Forward)](#appendix-b-worked-example-sdpa-forward)

## 1. Executive Summary

hipDNN tests one operation (say, attention, or convolution) with a **case**: one exact set of
settings and sizes. Today every case is a **bundle**, a file read by the test runner
`hipdnn_integration_tests` ([RFC 0011](0011_BundleTestFramework.md)). This RFC proposes a second
way to get a case: a **generated-cases run mode**. A short **model** would describe an operation
once, and a **generator** would build cases from it at test time, instead of a person writing one
file per case. Aside from a small set of hand-written **pins** (§5), no single case would be
stored; only the model would.

This RFC proposes merging the new mode into `hipdnn_integration_tests` as a second, optional set of
CTest targets beside the unchanged bundle mode. §16 gives the early experiments behind the numbers
used throughout.

## 2. Problem Statement

### 2.1 Bundle storage only grows

A bundle is a small file: a graph, some facts about it, and a record of which engine accepted it.
New scenarios add more bundle files, and a bundle is rarely reworked once stored. The folder can only grow.

The scale is already real: on `develop`, all bundles together total 158.9 MB across 3,757 files.
SDPA forward (attention) alone holds 84.8 MB across 2,445 files for 27,132 cases — about 3.1 KB per
case. At that rate, 500,000 cases would cost roughly 1.6 GB. A model describes an operation once,
independent of how many cases are later generated from it, so this problem would not recur.

### 2.2 A fixed file set cannot cover everything, and serves narrow engines badly

Even setting storage aside, a fixed file set cannot explore everything worth testing. SDPA forward's
settings alone hold on the order of 10^37 meaningful combinations — far past any practical budget —
and even every *pair* of settings, a common affordable target, is a few hundred base combinations
before engine declines are counted.

A fixed, shared case list also serves a narrow engine badly: today, only 15% of SDPA forward bundle
cases pass on any engine, because most were written for one engine and the rest decline them.
Reworking the set to fix this typically takes some days of engineering. A model-based approach
would let a developer narrow a case list to one engine's own supported area at run time (once the
engine's envelope is in place), with no new files to write (§8).

### 2.3 Settings, shapes, and data values each catch different bugs

Published studies of GPU kernels, compilers, and deep-learning frameworks commonly attribute
roughly 12–20% of root causes each to data **type** and tensor **shape**, with GPU kernel bugs
often triggered by a shape value near a tile or resource limit, paired with a setting. An internal
review of about 140 recent hipDNN tickets found a similar pattern: 89% needed only one or two
factors together; settings alone could in principle have caught about 48% of them, shapes bring
that to 75%, and unusual data values to 85%. Varying settings, shapes, and data values from one
description is expected to close much of this gap (§16 has a direct early comparison).

## 3. Scope

**Goals**

- Give `hipdnn_integration_tests` a second mode that generates cases from a small model at run
  time, covering the same kinds of settings, shapes, and data values bundles cover today, with no
  per-case files stored on disk.
- Match what the bundles cover, not the bundles' exact case list — with one exception: shapes taken
  from real, popular models should be kept as fixed cases (**pins**), since a generator cannot be
  relied on to land on one exact shape by chance.
- Let any case count, at any focus (settings, shapes, random, or a mix), come from one model file.
- Give each engine its own view (base settings, so a narrow engine is tested mostly on cases it can
  actually run), with an option to generate cases exclusively within the subset of features the
  engine supports (its **envelope**).
- No case that a layer cannot check or generate is silently dropped; each is a recorded gap (§10).

**Non-goals**

- This RFC does not propose removing the bundles at this time. Both modes would run side by side until the new
  mode is proven out operation by operation.
- This RFC does not include cases built to be refused on purpose ("must-refuse" cases). A future RFC
  could add this as an additional mode with incremental effort, based on the models and generators
  developed for this RFC. In the interim, the small number of existing bundle rejection cases could
  be kept as fixed pins (§15).
- This RFC does not propose a time-based test budget as this could silently change which tier cases
  are run in. Instead, every tier would keep one fixed case count, so cases only change tiers when
  the model, generator, or per-tier case counts are changed.

## 4. Design Overview

Per operation, the generated-cases mode would add one **model**: a file describing every setting,
legal combination, shape, and fixed case count, plus a graph template the generator fills in at run
time (building on the approach used for the bundle runner's graph templates, with a few additions).
A **generator** (§6) would read it and produce a stream of cases, organized into **tiers** of fixed
size (§7) and run one at a time with no per-case file stored. An **envelope** per engine, with
envelope rules tagged by GPU, would describe which cases that engine is expected to accept and is
expected to replace the bundles' support claims (§8); pins can also claim support for named
engines, with a **ledger** as a fallback (§9). Tolerances (§11) decide how much numerical
error is allowed, and **fuzzing** (§12) would add randomly generated cases on top.

The graph template would be an ordinary hipDNN graph file with blanks. A blank would be a whole
string such as `"${case.Q.dims}"`, filled in for each case. It could name a setting's value, or a
tensor's size, strides, type, or id. If a case has no such tensor (say, no bias), a blank using its
size, strides, type, or `ref` would be removed, and one using its id would become `null`. A blank
could list tensors, and the first one present would win. A case could also carry its own fill
values. Appendix B shows an example.

## 5. Models, Axes, and Pins

A **model** would be a small set of files under `models/<op>/`:

- `model.yaml`: every setting ("axis"), every value each can take, which combinations are legal, the
  tensor shapes, each tier's case count, and an optional cost per case with a cost limit per tier.
- **Exclusions**: each field and value of the schema is set by the model or listed under
  `exclusions` with a reason and category:
  - `not_applicable`: not part of the operation.
  - `blocked_by_framework`: the runner cannot generate it yet.
  - `reference_unsupported`: the GPU reference cannot check it (§10.4).

  The schema check (no GPU, runs in CI; §10.2) fails when a field is neither set nor listed, or when
  a field-only exclusion (no `forbid:`) names a field or value the model already binds. An entry may
  name a combination of values to keep out; it is always `reference_unsupported`. A value the GPU
  reference cannot check can stay in its axis: its entry names the field and forbids that value, so
  no tier's list uses it, and the `model-reference-gaps` run (§7) can still probe a case with it.
- `model.graph-template.json`: the operation's graph in hipDNN's serialized-graph JSON format, with
  placeholders the generator fills in; a filled template is an ordinary binary hipDNN graph.
- A fingerprint the runner checks: a hash of the model, its pins, its graph template, and the
  generator version, with line endings made the same, kept in a committed `fingerprint.txt` file. If
  it does not match, the run stops before any case. CI also checks a digest of each model's
  quick-tier generated list, to catch generator changes.
- `pins.yaml` (optional): the model's pins.

Initial scope would likely cover a handful of operations to prove the approach — SDPA forward and
backward, pointwise, and convolution forward — before expanding (§14).

- **Axis**: one setting — "data type" is one, with values like `fp16` and `bf16`.
- **Model rule**: removes combinations that no hipDNN graph can hold, such as two settings that
  cannot be set together. A combination that is legal but that the GPU reference cannot check is
  not a model rule. It is a model-reference gap, recorded as an exclusion (§10.4).
- **Pin**: a hand-written, fixed case that always runs; it can also claim support for named engines
  (§9).
  - A pin is one case a generator cannot make or must never lose; a family of similar cases is
    model work.
  - Pins stay in the model: a pin uses the model's settings and values and follows its rules and
    exclusions. A pin that breaks a rule or an `exclusions` entry fails to load, naming the pin and
    the rule or entry.
  - Planned exceptions, where a pin goes beyond the model:
    - an exact size the model does not list;
    - a ported must-refuse case, which may break a rule or exclusion;
    - its own input ranges (a fill profile).
  - Exact real-model shapes would be pins too, generated from a census into a separate pins file so
    hand-written pins stay maintainable (planned; §14).
- **Fill profile**: a group of input ranges, one per tensor (for example query and key from −3 to
  3), used together as one value for case generation. A model lists profiles as the values of a setting;
  a pin names one from the model or gives its own.
- **Base**: the starting case generators vary from. Each axis has a base value; all of them together
  make the **plain base**, which always exists. A model can also define **named bases**: the plain
  base with a few axes changed. A base must be a valid case. An engine's settings file (§8) can name
  one when the engine favours a particular layout (for example, a convolution engine that only
  accepts channels-last fp16 or bf16); without a name, the plain base is used.

## 6. Generators

A **generator** would walk a model and produce a stream of cases, with an initial set of proposed kinds:

- **Settings-focused** (the default): starts from the base case and changes a few settings at a
  time, so a failure points at one change.
- **Shapes-focused**: holds every other setting at the base and varies only sizes (batch, sequence
  length, head count, head size) and shape-related axes (data type, sequence-length kind, dimension
  order, memory stride), first visiting every individual value once, then covering pairs of shape
  values.
- **Balanced** (planned): combines shape changes with setting changes in the same
  cases.
- **Random**: picks every setting defined in the model at random, avoiding recorded gaps' cases and
  forbidden values; also the basis of fuzzing (§12).

A new generator over an existing model should need little new code, since most of the logic —
covering pairs of values, repairing a case to stay legal after a change — can be shared across
operations and kinds (§16).

Every generator would read the model's **seed** and be deterministic: the same seed reproduces the
same cases, and a new seed gives new cases with no new files — a new combination set for the random
kind or, for the settings-focused and shapes-focused kinds, other cases that cover the same pairs
(the seed only breaks ties between equal choices). A seed changes which cases fill a tier, not which
pairs the full tier reaches, so more seeds test more pairs. So every generator is a reproducible
fuzzer over the model's combinations; fuzzing (§12) extends the idea to data values and
boundaries a generator does not reach.

**Choosing cases** would match identically across Linux and Windows. A generator would use its own
random-number code and ordered containers (never `std::unordered_set` or `std::unordered_map`), so
the same model, version, and seed yield the same list; logic changes bump the version. A case's
`key` would hash only its sorted active settings (plus any pin inline fill), never seed, generator,
position, engine, or GPU — so for a given model fingerprint (§13), `op` + `key` identifies the same
case across runs and GPUs.

**Filling tensor data**, by contrast, may differ across OSes and host vs. device fills while staying
repeatable per run. Data would be seeded from `key` and a data seed in fixed tensor order via the
shared harness fill — including op defaults and derived inputs (like running SDPA forward on `Q`,
`K`, and `V` for `SdpaBackward`'s `O` and `Stats`). Per-op hooks would build interdependent index
tensors (`seq_len_q`/`seq_len_kv`, `ragged_offset`, `page_table`) and `live_rows` output masks.

## 7. Tiers and Streaming Execution

A **tier** — quick, standard, comprehensive, or full — would be a fixed case count, not a time
budget (§3), changed only by deliberate update, such as after a timing analysis (§18). Each tier
would contain the cases below it.

A tier is a range of positions in one ordered list, cut at its count. For the settings-focused kind,
the list holds pairs of common values first, then rare and fringe values, then one-change cases,
small sizes before large. A large model's quick tier holds only the first common-value pairs; a
small model's can reach rare values. A tier guarantees order and count, not coverage. A model or
generator change is reviewed with the value pairs each tier covers before and after.

In the generated-cases mode, a run takes one **case kind**, set by the required option `--cases` (no
default, no `all`). That option also enters the mode: a run with `--cases` runs no bundles, since
the bundle runner does not take it. The case kinds are:
- `generated`: the generator's list for the tier.
- `pins`: the pins of the tier and the tiers below it.
- `model-reference-gaps`: the cases the model leaves out for modeled `reference_unsupported`
  exclusions (entries with `forbid:`, §10.4), run probe-only (§8) on each engine; no tier needed.

A `model-reference-gaps` run tests what the model leaves out. An engine that accepts such a case
fails (an engine-reference gap, §10.5), and a claimed case fails either way (an engine-claims gap,
§10.6). With `GPU_REF` as the engine, acceptance means the model excludes more than the GPU
reference needs (§10.4) and fails the run. Unmodeled `exclusions` entries (a `field` with no axis or
template slot) are tracked by the schema check (§5), while noticing later `GPU_REF` support stays
manual. Probe-only `GPU_REF` checks would rely on the GPU reference's `isApplicable()` check
enforcing every graph-level limit guarded by exclusions; for limits involving runtime tensor data, a
reference defect skip (§8) would silence the probe, or a permanent tag on input-value settings would
trigger `GPU_REF` execution on rules naming those settings.

`--start` and `--count` pick positions in one case kind. `--increment` (cases a lower tier does not
cover) applies to `generated` and `pins`. `--generator` (choose the generator), `--shapes` (keep
only real-model cases or only the others), and `--narrow` (§8) apply to `generated` only. `--fuzz`
(§12) refuses `--cases`. `--list` (print cases without running them) needs a case kind and no GPU or
engine; `--list --narrow` with an engine and target GPU name would preview narrowed lists and
shortfalls offline.

The flow below summarizes how committed inputs and run options connect:

```text
Committed inputs (models/<op>/: model, template, pins, envelopes, fingerprint.txt)
  │
  ▼
1. Fingerprint check: hash(model, template, pins, generator version) vs. fingerprint.txt
   ── mismatch ──▶ abort before any case runs
  │ match
  ▼
2. Case source (one per run):
   • --cases generated: optional --narrow (engine + GPU envelope applied to model BEFORE
     generation) ──▶ generator (seed, --generator, engine base) ──▶ tier prefix & slice/shard
   • --cases pins: pins.yaml up to tier ──▶ slice/shard
   • --cases model-reference-gaps: modeled forbid: exclusions (always probe-only)
   • --fuzz: unbounded (model, seed, i) stream (machine split & resume; no --cases)
  │
  ├── --list (--cases only) ──▶ print cases & stop (no GPU/engine; --list --narrow takes
  │                             an engine and target GPU name to preview offline)
  ▼
3. Per-case streaming loop (GPU + engine):
   fill template ──▶ check engine acceptance (--probe stops here, grades & records)
   ──▶ fill inputs (key + data seed, op-specific/derived/hook fills) ──▶ run engine & oracle
   ──▶ compare ──▶ append to records.jsonl (starts with one run-header line, §13)
```

A run uses one generator; all generators share the model's tier counts (pins excluded). A generator
can end a tier early when its cost limit (below) or the model's space leaves no case; the runner
reports the shortfall and the next tier starts at the next position. A balanced generator would
follow the same rules. A real-model shape group may name its first tier. Fuzzing, and the generator
going on past the full tier, are outside the tiers.

A model can give each case a cost (for SDPA backward, the number of attention scores times the
summed head sizes) and a largest cost per tier, the tier's **cost limit**. Every generator that has
tiers keeps every case within its tier's cost limit; fuzzing has no tiers (§12) and is outside the
cost limits. Like the tier's case count, the cost limit is model data set from timing campaigns
(§18), not a time budget (§3). No memory ceiling is defined.

A case too large for its position's tier is left out of that tier; its setting pair stays open until
a case that fits is given, so a later tier with a larger limit covers it. A tier run is a prefix of
one list, so order never depends on the tier asked for. The random generator draws a too-large
position again from the same seeded stream.

CTest registers a generated and a pins target per operation, engine and tier (each labelled with its
own tier only and running all cases from quick up to that tier), one model-reference-gaps target per
operation and engine, and one schema check per operation (§5), the last two labelled for the
standard tier and above.

A CI job can split a run into N shards (`GTEST_TOTAL_SHARDS`, `GTEST_SHARD_INDEX`). Shard k runs
every Nth position of the selected case kind, so shards never overlap and differ by at most one
case; neighbouring positions are different cases, so work spreads by chance, not design. Each shard
has its own report directory and gives one summary line per case, in `records.jsonl` and in the exit
code. Fuzz runs split with their own option (§12). A small script checks that each position is in
exactly one shard. With `--narrow` the list is the engine's own, so two engines' shards do not line
up.

The runner would build one case, run it, record the result, and discard it, so memory stays low even
at 500,000 cases or more (fuzz runs, runs reaching far positions with `--start`; §16). With a report
directory, each result goes to `records.jsonl` (§13) as soon as its case finishes, so a CI run keeps
a record of what ran, passed and failed even if it stops. As the order is deterministic, a crashed
run continues with `--start` at the position after the last recorded case; fuzz runs also have a
resume option (§12). Per-case gtest XML records are out of initial scope.

## 8. Envelopes, Narrowing, and Late Declines

An **envelope** would be a committed file per engine (`models/<op>/envelopes/<engine>.yaml`),
stating in model terms, per GPU, which generated cases that engine is expected to accept. With
`--narrow`, the generator would produce only cases inside the matching envelope, so a narrow
engine is tested mostly on cases it can run (§16). Writing an envelope would be checked with a
**probe-only mode**: asking an engine whether it would accept a case, building the graph but never
running a kernel or reference, at much lower cost than a full run (§16). A probe sample is a helpful
check, not a complete proof, so a narrowed set of real runs should still confirm an envelope before
it is trusted (§16).

An envelope rule can forbid values, allow only some, or cap a number. A `limit` rule has a formula
over variables (`H_q` is the number of query heads) and a maximum; a case is outside when the
formula gives more. See Appendix B.

Sometimes an engine looks likely to accept a case, then refuses it only once the test tries to
build or run it — a **late decline**. The design's pass/fail rule: a late decline inside an
envelope (a case the engine claims to support) is a failure; a decline outside an envelope passes.

A normal tier run is not narrowed (`--narrow` is a choice), and a narrowed run alone never validates
an envelope. A normal run classifies every case as inside or outside the envelope. A decline outside
passes. A correct accept outside, for a case the GPU reference can check, passes and counts as
unclaimed support, for review. A wrong accept outside fails, and so does a decline inside. So a
too-broad envelope shows up as failures, a
too-narrow one as unclaimed support. Which tiers run un-narrowed per pull request, and which
nightly, is left to the CI plan.

`--narrow` does not change a tier's count. The generator walks the narrowed space and fills the tier
to its count if the space allows; if not, the tier ends early with a reported shortfall and the next
tier starts at the next position. Cost limits still apply. Two engines with different envelopes get
lists of the same length, built from different cases.

To catch a late decline before it happens, a CI step would run `--probe` on the generated cases of
the model's tiers (§7), a fixed finite list up to a chosen tier, both narrowed and not, so cases
outside the envelope are probed too: plan and build each graph, never running it. A case inside the
envelope that fails the probe is an envelope error: narrow it back out of the envelope, or fix the
underlying rejection, before the envelope is trusted again. A case outside that passes signals the
envelope may be too narrow. A probe is a sample, not a proof, so real runs still confirm. The step
is not a CTest target; when it runs (whenever the model or an envelope changes) is left to the CI
plan.

### Engine settings file

Each engine already has a settings file (TOML) that the bundle runner reads; the generated-cases
mode would use the same file.

Shared with bundles: tolerance and checker overrides. Bundles pick
them by test name, but a generated case has no hand-chosen name so the generated-cases mode would
pick them by the case's settings, in the same `when` form that defect skips use (with an optional
list of GPUs and operating systems); a later entry wins.

Added for the generated-cases mode: the name
of a base from the model (§5) for the engine's tier runs (none means the plain base), defect skips
matched on case settings and naming their finding, and later §11's calibrated tolerance constants.

The settings file is separate from the envelope (above), which lives in a folder with the model.

The settings file loader rejects unknown top-level keys, so a typo fails at load time; each section
the generated-cases mode adds would need a loader change and test. A file serving several engines
would give each its own copy or scoped section; a base or tolerance constant would never sit in a
shared section.

A check fails a defect skip that matches no case of the model's full-tier list on a GPU it names. It
also prints each skip's share of the cases in each tier, grouped by cause and reference. No share is
a failure by itself.

A skip names its cause, the `engine` or the `reference`. A reference-caused skip lists the reference
it applies to (`gpu`, `cpu`, or both) and counts only when the run verifies against one of them. The
probe-only `model-reference-gaps` run counts as using the GPU reference, so a skip that names `gpu`
applies to it. A CPU-reference skip never hides a case from a GPU-reference run.

## 9. Support Claims and the Ledger

A **support claim** records that one engine, on one GPU, is expected to accept a case and get it
right. Bundles keep one support claim entry per case, per engine, per GPU, per OS — 109,827 entries
across 14,759 cases today. This proposal expects each engine's **envelope** (§8) to replace the bundles'
support claims as the primary, correct statement of support. Claims would come in three layers:

- **Envelope** (primary, §8): every case inside an engine's envelope is claimed on the GPUs it lists.
  Like bundles, claims can say which operating systems (Linux, Windows) they cover: an envelope, a
  pin's `engines` entry and a defect skip take an optional `platforms` list from the first schema;
  per-OS data and Windows runs are planned.
- **Pins**: every pin runs for every engine for the operation; its optional engine list claims it for
  named engines, even outside an envelope. That list would claim per-GPU form, since support can differ by GPU.
- **Ledger** (fallback, not expected to be needed): a per-engine, per-GPU list of case keys, used
  only for claims the first two cannot express. A key is built from setting names, so renaming or
  adding a model setting changes keys and strands old entries; using it would need a check for such
  orphaned keys.

A claimed case that is refused fails; an unclaimed refusal passes. Proposed changes to pins' engine
lists or the ledger would be reviewed and committed by hand.

A run that proposes claims writes `ledger-delta.json`. It names the engine and GPU, the keys to add
(cases the engine got right) and the keys to remove (cases it now declines). A person merges it with
`ledger.py apply`. Applying it twice changes nothing more.

## 10. Known Gaps and Drift Checks

A **gap** is a known, recorded mismatch between two neighbouring layers. A case a tier does not
reach is not a gap.

### 10.1 The kinds of gap

| Name | What it is |
|---|---|
| schema-model gap | the model does not use an API schema field or value |
| model-harness gap | the runner cannot generate a schema field or value yet |
| model-reference gap | the model leaves out a case the GPU reference cannot check |
| engine-reference gap | an engine accepts a case the GPU reference cannot check |
| engine-claims gap | an engine claims a case inside its envelope (§8) but declines it |
| bundle-model gap | bundles hold detail the model lacks |

### 10.2 Schema-model gaps

An engine accepts only what the API can express, so a model narrower than the engines is a
schema-model gap; value ranges and combinations a tier reaches are coverage, not gaps.

**Recorded**: an `exclusions` entry, category `not_applicable`, with a reason.

**Effect**: no case sets the field or value.

**Checked**: by the schema check, automatically in CI (§7). It fails on a schema field nobody
classified (the gap appearing) and when a field-only exclusion (no `forbid:`) names a field or value
the model already binds (the gap disappearing); a hybrid entry with `forbid:` for a value kept in
its axis remains valid (§5).

### 10.3 Model-harness gaps

**Recorded**: an `exclusions` entry, category `blocked_by_framework`, saying what the runner lacks.

**Effect**: no case sets the field or value.

**Checked**: by the same schema check; it closes when the runner can generate the setting and the
model uses it.

### 10.4 Model-reference gaps

**Recorded**: an `exclusions` entry, category `reference_unsupported` (§5).

**Effect**: its cases are left out of every tier's list, whichever reference verifies the run,
because the list follows the GPU reference. Pins obey the exclusions (§5). A case that should have
been excluded but was not fails with the verdict `reference_unsupported` when an engine accepts it,
as does a case only the CPU reference cannot check (a defect skip, §8, can silence it).

**Checked**, automatically in CI:
- The gap is not recorded (a case the GPU reference cannot check is left in): found by the regular
  runs, but only if an engine accepts it; otherwise it stays hidden.
- The gap is too big (the model excludes more than the GPU reference needs): for modeled
  (`forbid:`) exclusions, found by the `model-reference-gaps` run with `GPU_REF` (§7), relying on
  `isApplicable()` to enforce graph-level limits; unmodeled field entries are tracked by the schema
  check (§5) and reviewed manually for `GPU_REF` support.

### 10.5 Engine-reference gaps

An engine-reference gap is the model-reference gap seen from the engine: nobody can verify its
answer.

**Recorded**: the same `exclusions` entry.

**Effect**: the model-reference-gaps run (§7) fails an engine that accepts a case of a
model-reference gap.

**Checked**: automatically in CI by the model-reference-gaps target, per operation and engine (§7).

### 10.6 Engine-claims gaps

**Recorded**: in the envelope, not in `exclusions`.

**Effect**: a claimed case the engine declines fails, a late decline included (§8). An envelope
stays out of recorded model-reference gap regions: a claimed case of a model-reference gap fails
whichever way the engine answers (§7). To end that, narrow the envelope, or silence the case with a
defect skip whose cause is `reference` (§8).

**Checked**: a too-broad envelope shows as failures in the regular runs, automatically in CI; a
too-narrow one as unclaimed support, counted in the run's summary and reviewed by a person (§8).

### 10.7 Bundle-model gaps

**Recorded**: not in `exclusions`; it is the table in §14.2.

**Effect**: none on case generation or pass and fail.

**Checked**: not automatically; a person reviews §14.2 when retiring a bundle path (§15).

## 11. Tolerances

A **tolerance** is how much numerical error a test allows before it calls a result wrong.

This proposal's tolerance is a per-element rule computed from each case's real reference output,
not fixed in advance. For convolution forward, the generated-cases mode reuses the bundles'
per-output formula (PR #15481), from the problem's real input values; the open PR #16835 adds one
for convolution backward. For attention, the SDK has a tolerance for SDPA forward (PR #7032) but
none for SDPA backward. A generated case has no tolerance class, so for SDPA backward the target
is a function calculated per-tensor that scales with each output's own largest value, the direction the bundle
test plan calls HG6 (`|out − ref| ≤ c·max|ref|`). Two candidates would be measured: that rule,
and `2·eps·|ref_i| + λ·eps·max|ref_g|` plus a small floor used only where an output's largest
value is about zero (simulated in §16). Each engine keeps the constants per gradient (query, key,
value) and data type in its settings file, with optional per-GPU overrides. A dedicated GPU
measurement campaign must calibrate them for every data type, and choose between the candidates,
before either can be relied on as a replacement for the library defaults; fp32 may also need a
term for the length of the sums.

Until then, generated cases use the library's flat default per
data type (1e-2 for 16-bit, 1e-5 for 32-bit). It is a coarse check, not a substitute for the
per-class values that stored SDPA backward cases use: looser than some (50 times for fp16
short-query cases), tighter than others.

The `max|ref_g|` term is one allowance per output tensor, set by its largest element. That suits a
correct kernel, but a wrong value in a small element can hide under it; the calibration campaign
would measure how well the formula catches such defects.

A settings-matched entry (§8) can replace the tolerance for the cases it selects, or change the
rule's constants for them.

## 12. Fuzzing

**Fuzzing** pushes the same seeded, reproducible idea every generator already uses (§6) past
settings and into data values and edge-of-range inputs that a hand-written case, or an ordinary
generator, would never try — bundles cannot do this. Any fuzzed case should reproduce exactly from
a seed and a position; an interrupted run should resume with nothing skipped or repeated; a run
should split across machines with no overlap. One data mode would use ordinary random values;
another would write `NaN` or infinity into a few elements.

- A fuzz run has no end: each case comes from the seed and its position, so it can start anywhere
  instantly.
- A progress file updated after each case lets a run resume; it refuses if the seed, data settings,
  or engine changed, or the fingerprint (§5) differs.
- An option also puts `NaN` or infinity into one-element inputs such as a scale, and a separate data
  seed changes only input values, not the case (tier runs too).
- Each case's output line gives what is needed to rerun it alone.
- Fuzzed cases respect the model's `exclusions` and are graded by the tier runs' rules: envelope,
  ledger and defect skips.
- An option splits a fuzz run across machines, with no overlap between the parts.
- An output element holding the same non-finite value in the engine and the reference (both `NaN`,
  both `+inf` or both `-inf`) would count as equal. Any other mismatch fails, such as `NaN` on one
  side only, opposite infinities, or an element the engine never wrote. On formats with `NaN`
  payload bits (`fp32`, `fp64`, `fp16`, `bf16`), non-finite fuzzing would poison outputs with a
  distinct quiet-`NaN` payload so unwritten slots do not match computed `NaN`. On formats with no
  spare `NaN` payload bits (such as `fp8_e4m3_fnuz` and `fp8_e5m2_fnuz`, whose only `NaN` is
  `0x80`), unwritten detection would relax where the reference is `NaN` (unless a two-pass non-`NaN`
  poison is used). `max|ref_g|` (§11) would use finite elements only, so infinite reference values
  never make allowances unlimited.

Two follow-ups are proposed: keeping fuzzing inside an engine's supported area, and a "shrinker"
that reduces a failing case to the smallest one that still fails. Other planned ideas: more sampling
modes (by value frequency, extremes, few changes from the base, just inside each rule's limit),
fuzzing only part of a model, more data modes (tiny or huge values, negative zero, denormals), a
fuzz pair-coverage map, and defect skips that apply to one data mode only.

## 13. Reporting

Given a report directory, the runner would write `records.jsonl` (one run-header JSON line followed
by one JSON line per case) and print a summary line per case and a final outcome count. The
run-header line (on each shard too) would record `fingerprint`, `generator_version`, and run
settings (`op`, case kind, tier, generator, seed, data seed, base, engine, GPU, narrow, probe,
oracle) so tools can verify run comparability without repeating constants per case. With an option
enabled, it could also propose support claims for pins that passed (§9): an entry in the pin's
engine list, or in the ledger if one is used. These records would feed the ledger tool and any later
tool that classifies or summarizes results, including the triage workflow in Appendix A.

Each case line has these fields, left out when empty: `op`, `name`, `key` (the case's stable id),
`verdict`, `cause`, `ticket`, `engine`, `gpu`, `i` (its position), `pin`, `wall_ms`,
`validate_refused`, `decline_stage`, `probe`, `envelope` (inside or outside), `gaps` (the recorded
model-reference gaps the case breaks), `detail` (why the verdict came out so), and `values` (its
settings). Before each case runs, the runner writes a line with `started: true`, so a crash still
names the case.

Bundles have no equivalent. `hipdnn_integration_tests`' own `--gtest_output` JSON/XML records
pass or fail by test name, with a failure message on failure, but nothing else — no settings,
engine, or grading detail per case, unless that detail happens to be baked into a hand-chosen test
name, which a generated or fuzzed case does not have. `records.jsonl` would close this gap for
every case the generated-cases mode runs.

## 14. Feature Inventory: Bundles Compared to the Proposed Mode

§14.1 compares the two approaches feature by feature; §14.2 gives the status of the capabilities
where bundles hold detail the proposed mode does not yet have. "Stored cases" are bundles.

### 14.1 Feature comparison

#### Where generated cases are better

| Feature | Stored cases (today) | Generated cases |
|---|---|---|
| Disk space | Grows with every case: 159 MB now, ~1.6 GB for 500,000 attention cases | Fixed: under 200 KB for four operations, at any case count |
| Adding cases | Produce, review and commit new files | Edit the model or change a seed |
| How many cases run | Fixed by the stored files; changing it takes days | Any number, chosen at run time |
| Coverage of setting combinations | About half of attention-backward setting pairs | Every pair, within about 1,600 cases |
| Engines that support only part of an operation | One shared list; only 15% of attention cases run on any engine | Cases built inside what each engine supports: in an early experiment the narrowest went from 27 to 1,085 quick-tier cases, measured before the tier counts were fixed |
| Shapes | Fixed when the file was made | Every pair of shape values by the comprehensive tier, plus the head layouts and sizes real models use (attention backward first; other operations planned) |
| Fuzzing (random inputs and settings) | None | Random and NaN/infinity data, reproducible, resumable after a crash |
| Catching regressions | Only on the stored cases | A wrong answer or refusal anywhere an engine claims support fails |
| New settings in hipDNN | More files | A model update |
| Rerunning one case | Find its file | Rerun one case with its case kind, the same seed and its position (`--cases`, `--start i --count 1`); the record gives the position, a pin's name and the case's key |

#### Where stored cases are better

| Feature | Stored cases (today) | Generated cases |
|---|---|---|
| Reviewing a case | Every case is already a file a reviewer can read | Cases are written to a file first, then read, analysed or compared |
| Cases staying put | A case changes only when someone edits it | Editing the model or generator can change which cases run (the fingerprint and a CI digest of the quick-tier generated list flag model or generator changes; §5) |
| Graded against outside reference data (e.g. PyTorch) | 114 cases compared with stored results from another library | Not planned: these stay in the existing standalone golden-data test program, which checks the references themselves; generated cases rely on those references |
| Reference that cannot run a case | `auto` tries golden data, then the GPU reference, then the CPU reference | No GPU-to-CPU fallback: a case the reference cannot run follows the model-reference gap rules (§10.4) |

#### Where both are the same (some planned for generated cases; see §14.2)

| Feature | Both |
|---|---|
| Test tiers | Quick, standard, comprehensive and full (bundles by folder; generated cases by fixed case counts) |
| Engine support claims | Recorded per engine and GPU and checked on every run (per operating system: bundles today; generated cases: optional `platforms` list, per-OS data planned) |
| Tolerances | Chosen per case, including formulas that scale with the data (generated cases: convolution forward first, others planned, §11) |
| Cases an engine must refuse | Kept as fixed cases (generated cases: existing bundle cases ported as pins, planned) |
| Exact shapes from real models | Covered (generated cases: real head layouts first; exact shapes as generated pins planned) |
| Unusual input values | Covered by fixed cases (generated cases: per-case fills planned) |
| Windows and per-OS support | Recorded per OS (generated cases: `platforms` list; per-OS data planned) |
| CI | Runs as CTest targets (generated cases: a run mode of `hipdnn_integration_tests` is proposed) |

### 14.2 Capability status

| Capability | Bundles today | Proposed generated-cases mode |
|---|---|---|
| Exact shapes from real, popular models | 2,486 real shapes for SDPA backward alone | Kept as fixed pins (§15), since a generator cannot be relied on to land on them by chance; generated from a census into a separate pins file (planned, §5) |
| Cases that must be refused | 21 such SDPA backward cases | Out of scope by design (§3); kept as fixed pins instead |
| Per-case tolerance class | Chosen offline per case | A flat default to start, plus the shared convolution-forward formula; a per-case class at grading time is proposed as a later step |
| Grading against stored "golden" reference data | 114 cases | Not planned: stays in the existing standalone golden-data test program (§14.1) |
| Bundle template extras (`tensor_patches`, `aliases`, `start_offsets`, `rng_dump` checks) | Used by SDPA bundles | Out of scope; they stay in bundles |
| Input value ranges beyond the default | 906 special-range SDPA backward cases | Shared harness default, op-specific, derived, and structural/index fills to start; per-case custom data ranges are proposed later |
| Support claims, including by operating system | Full per-OS detail | One envelope per engine, envelope rules tagged by GPU, with an optional `platforms` list, to start; per-OS data comes later |
| Operation coverage | Every bundle folder, roughly 29 operations | A handful of operations to prove the approach first, expanding afterward |
| Maturity | Already in `develop` | New proposal |

## 15. Migration Path

Porting real-model shapes, their fills, a tolerance class, and the must-refuse markers into fixed
pins is proposed follow-up work: a rough estimate of 500–800 lines of runner code plus 600–1,000
lines for a one-time bundle-to-pin conversion tool. Folding the generated-cases mode into
`hipdnn_integration_tests` as a second set of CTest targets beside the unchanged bundle mode is
this proposal's intended end state. Benchmarks and capture tooling, which read bundle files
directly, would need an equivalent before bundles could be retired; scoping that is left for
a follow-up
(§19).

### Support pages and catalog checks

A bundle, or its support sidecar, would not be removed, regenerated away or demoted until the
support pages and catalog checks for that operation can be produced from the replacement and agree
with the bundle-based version on the graphs both cover. Until then those pages read only the bundle
sidecars, and an operation that has only a model stays outside them. When the support pages are
built from the replacement, they would have to: take OS-qualified (`linux`, `windows`) envelope
claims; map model cases, or envelope regions, to `support_features` options without a GPU, by a
route chosen at that point; count a graph that a bundle and a model both claim once; and show
declared claims as they do today, with the test runs enforcing them. The existing support-features
test keeps running unchanged for the `support_features` catalog and bundle extraction, while the
schema check (§5) checks each model against the schema; the two guard different artifacts and
coexist.

### Single-graph bundles

Loading one graph as a bundle stays supported. A pin is a case of a model, so it cannot express a
graph the model's template does not describe: a graph captured with `HIPDNN_LOG_GRAPH_DIR`, a
multi-operation fusion no model covers, or an operation or attribute with no model. Those remain
single-graph bundles, and retiring the sweep bundles, if ever proposed, would leave that path in
place.

### Relationship to RFC 0015 and RFC 0022

RFC 0022 and RFC 0015 stay in force for bundle mode and operations without a model; this RFC applies
to operations with a model. Bundle-generation plans (such as `test-plans/sdpa-fwd/`) stay tied to
bundle mode and would retire with their sweep bundles rather than parallel `models/<op>/`. The
table sections would be amended on retiring a bundle path:

| Point | RFC 0022 and RFC 0015 | This RFC |
|---|---|---|
| CI levels | Checked-in graphs, a time budget per level (0022 §8.1, §8.2) | Generated, fixed-count tiers, no time budget (§3, §7) |
| Must-refuse tests | Rejection cases per level (0022 §8.1, §9) | None generated (ported pins planned; §3, §5) |
| Exhaustive and fuzz testing | A separate tool (0022 §3.2, §14) | In the runner (§6, §12) |
| Support claims | Harvested; region matching deferred (0022 §8.3, 0015 §13.1, §15) | Hand-written envelope rules, then pins, ledger (§8, §9) |

### Build and packaging

The generated-cases mode would read models in C++ with yaml-cpp, which CMake can fetch and TheRock
already uses; models are not converted at configure time. Model files (`models/<op>/`, with
`envelopes/`) would be staged beside the bundle tree, installed with it in the `-tests` packages,
and found relative to the executable.

### Existing options

Once merged into the bundle runner, the generated-cases mode is expected to support `--validator`,
`--benchmark`, `--graph-capture`, and `--benchmark-reference`, since the harness code behind them is
shared. Engine and config selection would reuse `--te`/`--test-engine`, `--ta`/`--test-article`, and
`--tc`/`--test-config`; exact spellings of new mode-specific options (operation, tier, seed, data
seed, report directory) are set at implementation time. `--verification-mode` stays for bundles. The
generated-cases mode chooses its reference with `--oracle` (`gpu` or `cpu`, default `gpu`), with no
automatic GPU-to-CPU fallback as bundle `auto` has, and golden data stays in its own program
(§14.1). A case the chosen reference cannot run follows the model-reference gap rules (§10.4).

## 16. Feasibility Evidence

*Early, separate experiments explored these ideas before this proposal was written. This section
describes no shipped code and is not part of the design; it can be read, or skipped, on its own.*

- Four experimental models (SDPA forward and backward, pointwise, convolution forward) totaled
  under 200 KB regardless of case count — unlike the multi-megabyte bundle folders in §2.1.
- A pairwise SDPA forward case list, once engine declines were counted, reached about 27,249 cases
  in practice, from roughly 251 base combinations.
- On one engine (FlyDSL SDPA, gfx950), 4,078 bundle-style cases found zero wrong answers, while an
  independent fuzzed run found 20 (6 judged likely real); 48% of the fuzzed cases touched a size or
  feature the bundle-style cases never reached either — illustrating §2.3.
- A settings-focused generator listed 500,000 cases in about 5 seconds, using 37–58 MB regardless
  of count, supporting the streaming design in §7.
- Of the four models, two needed no dedicated generator code, and the two SDPA models shared one
  286-line generator file, supporting the low marginal cost claimed in §6.
- A trial SDPA forward model carried 31 hand-written pins.
- Narrowing one engine's quick-tier list to its envelope raised its accepted count from 27 to
  1,085 (measured before the tier counts were fixed), with zero wrong answers inside any envelope
  across every engine and GPU tried (§8). A probe-only check ran about 170 times cheaper than a
  full run (17 ms versus up to 3 seconds), though one narrowed set of real runs still caught 5
  envelope mistakes a probe sample had missed — why §8 keeps both steps.
- A ledger-style check, with support deliberately removed from twelve engine-and-GPU combinations,
  caught the loss in all twelve via the envelope approach (§9).
- Early simulation (not GPU-measured) gave starting `λ` values for §11's formula of 0.69, 0.46, and
  0.54 (query, key, value; bfloat16 only: fp16 rests on few cases and fp32 is not fitted). These
  model rounding behaviour on a computer, not real GPU measurement, and are not final — real values
  need the campaign in §11 and §19.
- A simulation (bf16, 1,710 cases, not GPU data) compared the formula with the class tolerances and
  the flat default. Typically, the biggest wrong value that still passed was about 1 rounding step
  of an output's largest number for the formula (vs. the 4 to 5 for the class tolerances and up to 15 for
  the flat default). On held-out data the formula and the class tolerances passed every correct
  output; the flat default failed 18. The class tolerance was tighter for 3% of outputs (by 25% at
  the median), mostly outputs whose largest number is 3 or more. A wrong value smaller than that
  step goes unseen. That used the floor on every output; only near zero, one-step errors at a
  middle element are caught 93% of the time, not 58%, with one more false alarm in 1,710 outputs.
- An early trial used 87–92% of one CI job's time against a 30-minute limit. A later gfx942 timing
  campaign measured every tier: the settings generator fit every tier's CI time allowance, but the
  shapes generator (SDPA backward) ran over the standard and comprehensive allowances by about 1.8x
  and 3.2x. gfx950 timing is still pending, for lack of cluster capacity. The shapes generator's
  cost limits were then recomputed from that data; the new lists have not been timed.
- Fuzzing with no awareness of an engine's supported area accepted only 0 of 2,000 cases on one
  narrow engine, motivating §12's refinement.
- A pairwise trial reached only 8 of the 2,486 real-model shapes in §14 by chance. A shapes
  generator built since then separately covers real head layouts for SDPA backward (181 groups),
  without needing the full shape list.

## 17. Alternatives Considered

- **Write more bundles, and periodically rework the set.** Today's approach. Does not solve the
  storage growth in §2.1; a rework is rare and costly — SDPA forward's took an estimated few days.
- **Build the generated-cases mode as a permanently separate program**, rather than a mode of
  `hipdnn_integration_tests`. Simpler at first, but would never let a developer get both kinds of
  cases from one "run the integration tests" command, and would not share CI wiring with the bundle
  runner. Merging the two as a mode (§15) was judged the better end state.
- **Build must-refuse cases into the design.** Left out of scope: the goal is that an engine refuses
  an unsupported case on its own, not that the suite primes it with a known-bad case in advance.
- **Drive the generator directly from hipDNN's kernel-descriptor system** ([RFC
  0017](0017_UniversalKernelDescriptor.md), [RFC 0018](0018_UniversalMatchDescriptor.md), [RFC
  0020](0020_UniversalEngineDescriptor.md)), instead of hand-written model rules and envelopes.
  Feasible as a future direction, but a bigger change than hand-written rules and envelopes, which
  are simpler to reason about and sufficient to prove out this proposal first. Left open for later.

## 18. Risks

- **CI time.** A gfx942 timing campaign found the settings generator fits every tier's CI time
  allowance, but the shapes generator (SDPA backward) overruns the standard and comprehensive
  allowances; gfx950 timing
  is still pending (§16). Tier counts will need to be adjusted (§7). The shapes generator's cost
  limits (§7) were recomputed from that data; the new lists are untimed.
- **Reproducibility.** A case list depends on the model (with its seed), pins, template, and
  generator version. The fingerprint (§5) and a CI digest of each model's quick-tier generated list
  would catch accidental changes. The list is expected to match on Linux and Windows (§6), checked
  on Windows before the proposal is done; input values may differ (§6).
- **Dependent tooling.** Support pages, catalog checks, benchmarks and capture tooling read bundle
  files directly and need an equivalent before bundles can be retired (§15).
- **Tolerance calibration.** The SDPA backward per-element formula (§11) needs real GPU measurement,
  not only simulation, before its constants can be trusted.
- **Operation coverage.** This proposal starts with a handful of operations out of roughly 29
  families; the rest would need their own models over time.
- **A shared test-path issue.** Asking for one engine by name in today's runner
  (`set_preferred_engine_id_ext`, then `create_execution_plans`) only steers the ranking, so a pass
  can be credited to another engine of the same plugin. The proposed fix is one change in the shared
  bundle harness, used by both modes: create the plan with
  `create_execution_plan_ext(engineId, {})`, so only that engine's plan exists and a failure is its
  own error. Tests written directly in C++ rather than as bundles are not covered as they are being retired.

## 19. Open Questions and Future Work

- Should the ledger (§9) be retired once every engine has an envelope, or should the two work
  together long term?
- What is the right cadence and method for the SDPA backward tolerance calibration campaign (§11,
  §16)?
- Does the shapes generator's CI time overrun on standard and comprehensive tiers (§16, §18) also
  appear on gfx950, once it is measured? gfx942 already fits the settings generator and overruns
  the shapes generator on those two tiers.
- What is the full scope of tooling that reads bundle files directly and would need an equivalent
  before any bundle retirement (§15)?
- In what order should the remaining ~25 operation families get models, and how should that work be
  staffed?

## 20. Glossary

- **Bundle**: a file on disk holding one test case, read by `hipdnn_integration_tests` today.
- **Model**: a file (plus a few companions) describing an operation for the generated-cases mode,
  replacing a whole folder of bundles.
- **Generator**: code that turns a model into a stream of cases at run time. Three kinds are
  proposed (settings-focused, shapes-focused, and random, §6); a balanced kind is planned.
- **Seed**: a number that fixes a generator's randomness, so the same seed always reproduces the
  same cases, and a new seed gives new cases with no new files.
- **Axis**: one setting in a model (for example, data type); a **value** is one choice for an axis.
- **Model rule**: a statement that some combination of axis values is not legal (§5).
- **Envelope rule**: a statement for one engine that forbids values, allows only some, or caps a
  number (§8).
- **Base**: a legal starting case that generators vary from: the plain base (every axis at its base
  value) or a named base (the plain base with some axes changed; §5).
- **Pin**: a fixed, hand-written case that always runs, regardless of what a generator would pick;
  it can claim support for named engines.
- **Tier**: a fixed-size slice of cases — quick, standard, comprehensive, or full — each containing
  every case of the tier below it.
- **Envelope**: one committed file of envelope rules deciding which cases an engine should accept on
  each GPU (§8).
- **`--narrow`**: a run-time option that generates only cases inside the matching envelope.
- **Probe-only mode**: a cheap check of whether an engine would accept a case, without running it.
- **Case kind**: what a run runs, chosen by `--cases`: `generated`, `pins` or
  `model-reference-gaps` (§7).
- **Exclusion**: an `exclusions` entry: a field, value or combination of values the model leaves
  out, with a reason and a category (§5).
- **Gap**: a known, recorded mismatch between two neighbouring layers; §10 names six kinds.
- **Late decline**: an engine accepts a case at first, then refuses it only later, while building or
  running the plan.
- **Ledger**: a fallback list, per engine and GPU, of case keys claimed as supported. A run writes
  proposed additions as `ledger-delta.json`, applied by hand.
- **Reference**: what a case's answer is checked against: the CPU reference, the GPU reference, or
  stored ("golden") data.
- **Tolerance**: how much numerical error a test allows before it is marked wrong.
- **Fuzzing**: generating cases from random data to look for inputs a hand-written case never tries.

## 21. References and Prior Art

- [RFC 0011: Bundle Test Framework](0011_BundleTestFramework.md) — the existing bundle mechanism
  this proposal complements.
- [RFC 0015: Per-Graph Engine Support Claims](0015_EngineSupportClaims.md) — the existing support
  claim mechanism discussed in §9; its §13.1 and §15 defer region matching.
- [RFC 0022: Per-Op Test Plans](0022_PerOpTestPlans.md) — the existing test plans for bundle mode;
  §15 states how this proposal relates to it.
- [RFC 0017: Universal Kernel Descriptor](0017_UniversalKernelDescriptor.md), [RFC 0018: Universal
  Match Descriptor](0018_UniversalMatchDescriptor.md), [RFC 0020: Universal Engine
  Descriptor](0020_UniversalEngineDescriptor.md) — the descriptor system considered as an
  alternative generator driver (§17).
- [PR #15481](https://github.com/ROCm/rocm-libraries/pull/15481) — dynamic tolerance for
  convolution forward outputs, the formula §11 reuses.
- [PR #16835](https://github.com/ROCm/rocm-libraries/pull/16835) — dynamic tolerance for
  convolution backward outputs (open), whose style §11's SDPA backward formula follows.
- [PR #7032](https://github.com/ROCm/rocm-libraries/pull/7032) — the SDK's SDPA forward dynamic
  tolerance, which has no backward counterpart (§11).

## Appendix A: Proposed Agent-Assisted Workflows

This appendix is a proposal, not a decision. It describes how an AI coding assistant ("agent") could
help build and run the generated-cases mode: reading specific files, producing one reviewable
piece of work, and stopping for a person to check it. No agent would commit, merge, or ship
anything on its own — each workflow ends with a human decision.

### A.1 Model creation

A "model-author" agent could help start a new operation's model (§5): reading its schema files, a
couple of existing models as style examples, and any notes on the operation, then drafting a first
`model.yaml` — its axes, legal combinations, and `exclusions` entries, each with a reason and a
category (§5).

- **Reads**: the operation's schema files, existing models as examples, prior notes on the
  operation.
- **Writes**: a draft `model.yaml`, draft `exclusions` entries with reasons and categories, and
  notes on its judgement calls.
- **Stays human**: whether the model's scope is right, whether each `exclusions` entry is right, and
  approving the model before any case built from it counts toward a real result.

### A.2 Generator creation

An agent could draft a new generator over an existing model — for example, a settings-focused or
shapes-focused list for an operation lacking one — reusing shared building blocks such as code that
finds covering pairs of values and code that repairs a case so it stays legal after a change.

- **Reads**: the model file, existing generator code and its reusable pieces, the per-tier case
  counts and cost limits (§7) the model declares.
- **Writes**: draft generator code, unit tests, and a report of the case counts and costs it
  produces per tier.
- **Stays human**: reviewing the code, confirming it respects tier counts and cost limits, and
  deciding whether its case mix actually serves the goal before it is adopted.

### A.3 Envelope and support-claim discovery

Probe-only mode (§8) would be cheap. An agent could run a broad probe sweep against one engine, look
at which cases it accepts and declines, and draft a first envelope from the pattern found — aiming
for envelope rules that exclude unsupported cases with as few settings as possible, without losing
coverage.

- **Reads**: probe-run records for one engine and GPU, and the model's axes and values.
- **Writes**: a draft envelope file, confirmed by a full run of the probed cases.
- **Stays human**: approving the envelope's precision, deciding whether a probe sample is
  trustworthy enough (a probe sample has missed real mistakes before, §16), and committing the
  envelope.

### A.4 Tolerance calibration campaigns

The SDPA backward tolerance rules (§11: the HG6 rule and the `λ` formula) would need a GPU
calibration pass across engines, GPU families, and seeds before their constants can be trusted. An
agent could plan and run that campaign, fit the constants to measured errors, and report each
rule's safety margin for a person to judge.

- **Reads**: the rules' structure, the operation's model, and the campaign's raw per-element
  error records once collected.
- **Writes**: fitted constants per engine, gradient, and data type, and a report of the safety
  margin, flagging any thin samples.
- **Also reports**: how well each rule catches defects in a few elements.
- **Stays human**: deciding whether the margin is safe enough to ship, and approving the constants
  into each engine's configuration. No constant would be trusted from simulation alone — only from
  measured GPU data.

### A.5 Triage of campaign results into findings

A large run (a full-tier campaign, a fuzz run, a calibration campaign) would produce many result
records (§13). An agent could read them, group failures and mismatches by likely cause, and draft
findings-log entries — including a proposed skip with its reason — in the project's existing style.

- **Reads**: `records.jsonl`, the run's summary counts, and the model and engine configuration the
  run used.
- **Writes**: draft findings-log entries and draft skip-rule proposals, each naming its evidence.
- **Stays human**: deciding whether a finding is real, choosing the right skip cause, and filing
  any external ticket. No agent would write to an external issue tracker on its own.

### A.6 Model-reference gap discovery

An agent could run the model-reference-gaps target (§7) on each engine, read the results, and draft
`exclusions` entries (§10.4). A person approves each entry.

- **Reads**: the model-reference-gaps target's `records.jsonl` per engine, and the model.
- **Writes**: draft `exclusions` entries, each with a reason, a category and evidence.
- **Stays human**: judging a model-reference gap against an engine defect, choosing categories, and
  approving entries.

## Appendix B: Worked Example (SDPA Forward)

This appendix shows prototype files, cut short; four (B.1, B.3, B.7 and B.8) are edited by hand to
show a format, and B.1, B.3 and B.7 say so. It is an example, not a rule. Excerpts are from SDPA
forward unless noted, and come from the prototype branch at commit `ed1daf170b7b`, under
`dnn-providers/integration-tests/`.
A comment of `…` marks left-out text; JSON excerpts just drop lines.

### B.1 The model (`models/sdpa-fwd/model.yaml`)

The model lists settings (axes) with values and a base; the bases form the plain base. An optional
feature's base is `absent`. `bases` defines named bases like `bshd`, which an engine settings file
(B.8) can name. A `parent` limits an axis to some values of another. Model rules (`forbid`,
`requires`) remove combinations hipDNN cannot hold. `tiers` sets case counts, `generation` the seed
and version. The excerpt leaves out the `exclusions` list (§5); the second excerpt, written by hand
to show that list, has one entry for a field and one for a combination of values.

```yaml
operation: SdpaFwd

axes:
  - id: batch_packing
    base: padded
    values:
      - {id: padded, usage: common}
      - {id: ragged, usage: common}
      # …
  - id: ragged_offset_dtype
    parent: {batch_packing: [ragged, ragged_q_side, ragged_shared_offsets]}
    base: int32
    values:
      - {id: int32, usage: common}
      - {id: int64, usage: rare}
  # …
  - id: dim_order_q
    base: bhsd
    values:
      - {id: bhsd, usage: common}
      - {id: bshd, usage: common}
      # …
  # …
  - id: causal_mask
    base: absent
    values:
      - {id: absent, usage: common}
      - {id: present, usage: common}
  # …

bases:
  bshd: {dim_order_q: bshd, dim_order_k: bshd, dim_order_v: bshd, dim_order_o: bshd}

rules:
  - id: F-ONE-DIAGONAL
    forbid:
      - {causal_alignment: top_left, window_alignment: bottom_right}
      - {causal_alignment: bottom_right, window_alignment: top_left}
  - id: F-PAGED-NEEDS-SEQ-LENS
    requires: {when: {paged_kv: present}, then: {sequence_lengths: variable}}
  # …

tiers:
  quick: 300
  standard: 1500
  comprehensive: 5000
  full: 12000

generation:
  seed: 0
  generator_version: 4
```

```yaml
exclusions:
  - {field: SdpaAttributes.cu_seq_len_q_tensor_uid, category: reference_unsupported,
     reason: "no reference supports cumulative sequence lengths"}
  - id: FP8-WITH-BIAS
    category: reference_unsupported
    reason: "the GPU reference cannot check fp8 inputs with a bias"
    forbid:
      - {dtype_q: fp8_e4m3, bias: present}
      - {dtype_q: fp8_e5m2, bias: present}
```

### B.2 The graph template (`models/sdpa-fwd/model.graph-template.json`)

The graph template is a hipDNN graph file with blanks. The first excerpt has blanks for a setting
and tensor ids; with no bias, `${case.Bias.uid}` becomes `null`. In the second, size, strides, and
type come from the case; `ref` is dropped if the offset tensor is absent.

```json
{
  "compute_data_type": "${case.compute_data_type}",
  "nodes": [
    {
      "type": "SdpaAttributes",
      "name": "sdpa_fwd",
      "attributes": {
        "causal_mask": false,
        "dropout_probability": "${case.dropout_probability}",
        "left_bound": "${case.left_bound}"
      },
      "inputs": {
        "q_tensor_uid": "${case.Q.uid}",
        "k_tensor_uid": "${case.K.uid}",
        "attn_mask_tensor_uid": "${case.Bias.uid}"
      }
    }
  ]
}
```

```json
{
  "data_type": "${case.Q.data_type}",
  "dims": "${case.Q.dims}",
  "name": "q",
  "strides": "${case.Q.strides}",
  "uid": "${case.Q.uid}",
  "ragged_offset_tensor_uid": "${case.OffsetQ.ref}"
}
```

### B.3 Pins (`models/sdpa-fwd/pins.yaml`)

A pin is a case a tier always runs. It lists only the values that differ from the plain base, and
why it exists. A pin can also list `engines` that must accept it, on the GPUs given; if one
declines, the run fails. The second pin shows an `engines` list.

```yaml
pins:
  - id: poc-targeted-X3b
    tier: standard
    reason: "max/sum-exp outputs may be ignored"
    values:
      max_sumexp_output: requested
  - id: poc-targeted-X6a
    tier: standard
    reason: "a scale tensor may be ignored (scale 1.0 used)"
    engines:
      ASM_SDPA_ENGINE: [gfx942]
    values:
      scale_source: by_value_constant_tensor
```

### B.4 An envelope (`models/sdpa-fwd/envelopes/ASM_SDPA_ENGINE.yaml`)

An envelope file names one engine and its GPUs. Each rule says why it exists. `forbid` lists
combinations the engine cannot run, `only` the allowed values, and `gpus` limits a rule to those
GPUs. The last rule, `limit`, is from SDPA backward.

```yaml
engine: ASM_SDPA_ENGINE
gpus: [gfx942, gfx950]
rules:
  - id: ENV-ASM-DTYPE
    reason: "fmha_fwd.csv has bf16 and fp8bf16 rows only"
    forbid: {dtype_q: [fp32, fp16, fp8_e4m3, fp8_e5m2, fp8_e5m2_fnuz]}
  - id: ENV-ASM-DTYPE-OUT
    reason: "every fmha_fwd.csv row writes a bf16 output"
    only: {dtype_o: [bf16]}
  - id: ENV-ASM-D256-GFX942
    reason: "the gfx942 fmha_fwd.csv has no d256 rows"
    gpus: [gfx942]
    forbid:
      - {head_dim_qk: d256}
      - {head_dim_v: d256}
  # …
```

```yaml
# From models/sdpa-bwd/envelopes/ASM_SDPA_ENGINE.yaml
  - id: ENV-ASMB-DQ-ACC-U32
    reason: >-
      wouldBwdByteStridesFitUint32 and sdpaBwdDqAccFitsU32: the fp32 dq_acc of one batch,
      H_q * S_q * D_qk elements of 4 bytes, must fit in 32-bit byte offsets
    limit: {expression: "H_q * S_q * D_qk", max: 1073741823}
```

### B.5 A result line (`records.jsonl`)

After the initial run-header line (§13), each result line of `records.jsonl` is one case. This one
is from SDPA backward: the engine accepted a case inside its envelope and was right. `values` (cut
short) lists every setting, so the case can be rebuilt. `wall_ms` is the time taken.

```json
{"op":"sdpa_bwd","name":"SdpaBwd.bf16_22e4c11cf9c6f03a","key":"22e4c11cf9c6f03a","verdict":"PASS","cause":"accepted","engine":"ASM_SDPA_ENGINE","gpu":"gfx942","i":0,"wall_ms":3969.041,"envelope":"inside","values":"dtype_io=bf16,sequence_lengths=uniform,batch_size=one,seq_q=many,..."}
```

### B.6 A proposed ledger change (`ledger-delta.json`)

The ledger is a fallback, needed only if the envelope and pins cannot capture a support claim. A
run that proposes claims writes this file. A person reviews and merges it. The keys are case keys,
cut short.

```json
{
  "op": "sdpa_fwd",
  "engine": "ASM_SDPA_ENGINE",
  "gpu": "gfx942",
  "add": [
    "0df14989c21d2f72",
    "1337c17cf3a87ef2"
  ],
  "remove": []
}
```

### B.7 The ledger file (`models/sdpa-fwd/ledger.support.json`)

This is the file the change above is merged into. It lists, for each engine and GPU, the case keys
claimed as supported. It is a fallback, needed only if the envelope and pins cannot capture a
support claim. Here it is after the two keys above are added.

```json
{
  "engines": {
    "ASM_SDPA_ENGINE": {
      "gfx942": [
        "0df14989c21d2f72",
        "1337c17cf3a87ef2"
      ]
    }
  }
}
```

### B.8 The engine settings file (TOML)

The engine settings file is the TOML file named by `--test-config`. The runner reads two sections
bundles do not: a base and `[[defect_skips]]` (§8). `base = "bshd"` names the base from B.1.

```toml
[model_runner.sdpa_fwd]
base = "bshd"                # a base of the model; without it the run uses the plain base

[[defect_skips]]
ticket = "ALMIOPEN-1234"
op = "sdpa_fwd"              # optional; without it the entry applies to every operation
cause = "engine"             # or "reference" (also needs reference = ["gpu"] and/or ["cpu"])
reason = "wrong output for head size 192"
archs = ["gfx942"]           # optional
platforms = ["linux"]        # optional
when = { head_dim_qk = "d192", dtype_q = ["bf16", "fp16"], bias = "!= absent" }
```
