# RFC 0027: Runtime Generation of Engine Integration Test Cases

- Contributors: (unassigned — draft for comment)
- **Status**: Planned
- **Status notes**: Proposed. No generated-cases mode, model format, generator, envelope, or
  ledger exists yet. Section 15 summarizes early, prototype experiments that informed this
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
10. [Tolerances](#10-tolerances)
11. [Fuzzing](#11-fuzzing)
12. [Reporting](#12-reporting)
13. [Feature Inventory: Bundles Compared to the Proposed Mode](#13-feature-inventory-bundles-compared-to-the-proposed-mode)
14. [Migration Path](#14-migration-path)
15. [Feasibility Evidence](#15-feasibility-evidence)
16. [Alternatives Considered](#16-alternatives-considered)
17. [Risks](#17-risks)
18. [Open Questions and Future Work](#18-open-questions-and-future-work)
19. [Glossary](#19-glossary)
20. [References and Prior Art](#20-references-and-prior-art)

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

This RFC proposes merging the new mode into `hipdnn_integration_tests` as a second, optional CTest
target beside the unchanged bundle mode. §15 gives the early experiments behind the numbers used
throughout.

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
description is expected to close much of this gap (§15 has a direct early comparison).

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
  actually run, with an option to generate cases exclusively within the subset of features the engine
  supports (its **envelope**).

**Non-goals**

- This RFC does not propose removing the bundles at this time. Both modes would run side by side until the new
  mode is proven out operation by operation.
- This RFC does not include cases built to be refused on purpose ("must-refuse" cases). A future RFC
  could add this as an additional mode with incremental effort, based on the models and generators
  developed for this RFC. In the interim, the small number of existing bundle rejection cases could
  be kept as fixed pins (§14).
- This RFC does not propose a time-based test budget as this could silently change which tier cases
  are run in. Instead, every tier would keep one fixed case count, so cases only change tiers when
  the model, generator, or per-tier case count limits are changed.

## 4. Design Overview

Per operation, the mode would add one **model**: a file describing every setting, legal
combination, shape, and fixed case count, plus a graph template the generator fills in at run time
(building on the approach used for the bundle runner's graph templates, with a few additions).
A **generator** (§6) would read it and produce a stream of cases, organized into **tiers** of fixed
size (§7) and run one at a time with no per-case file stored. An **envelope** per engine, with rules
tagged by GPU, would describe which cases that engine is expected to accept and is expected to
replace the bundles' support claims (§8); pins can also claim support for named engines, with a
**ledger** as a fallback (§9). Tolerances (§10) decide how much numerical
error is allowed, and **fuzzing** (§11) would add randomly generated cases on top.

The graph template would be an ordinary hipDNN graph file with blanks. A blank would be a whole
string such as `"${case.Q.dims}"`, filled in for each case. It could name a setting's value, or a
tensor's size, strides, type, or id. If a case has no such tensor (say, no bias), a blank using its
size, strides, type, or `ref` would be removed, and one using its id would become `null`. A blank
could list tensors, and the first one present would win. A case could also carry its own fill
values. Appendix B shows an example.

## 5. Models, Axes, and Pins

A **model** would be a small set of files under `models/<op>/`:

- `model.yaml`: every setting ("axis"), every value each can take, which combinations are legal, the
  tensor shapes, and how many cases each tier holds.
- `model.graph-template.json`: the operation's graph in hipDNN's serialized-graph JSON format, with
  placeholders the generator fills in; a filled template is an ordinary binary hipDNN graph.
- A fingerprint the runner checks: a hash of the model, its pins, its graph template, and the
  generator version, with line endings made the same, kept in a committed `fingerprint.txt` file. If
  it does not match, the run stops before any case. CI also checks a digest of each model's
  quick-tier case list, to catch generator changes.
- `pins.yaml` (optional): the model's pins.

Initial scope would likely cover a handful of operations to prove the approach — SDPA forward and
backward, pointwise, and convolution forward — before expanding (§13).

- **Axis**: one setting — "data type" is one, with values like `fp16` and `bf16`.
- **Rule**: removes combinations that make no sense, such as a type an engine's reference cannot
  check.
- **Pin**: a hand-written, fixed case that always runs; it can also claim support for named engines
  (§9).
  - Pins stay inside the model: they use its settings and values and obey its rules.
  - Planned exceptions:
    - exact sizes the model does not list;
    - ported must-refuse cases, even ones its rules forbid;
    - per-pin input ranges.
  - Exact real-model shapes would be pins too, generated from a census into a separate pins file so
    hand-written pins stay maintainable (planned; §13).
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
- **Balanced** (planned, not built): combines shape changes with setting changes in the same
  cases.
- **Random**: picks every setting defined in the model at random; also the basis of fuzzing (§11).

A new generator over an existing model should need little new code, since most of the logic —
covering pairs of values, repairing a case to stay legal after a change — can be shared across
operations and kinds (§15).

Every generator would read the model's **seed** and be deterministic: the same seed reproduces the
same cases, and a new seed gives new cases with no new files — a new combination set for the random
kind, or a new selection of which cases land inside the other kinds' fixed-size tier (the
candidate list itself is unchanged). In that sense, every generator is already a deterministic,
reproducible fuzzer over the model's combinations; fuzzing (§11) extends the same idea into data
values and boundaries a generator does not otherwise reach.

A generator would use its own code to make random numbers and turn them into choices, not a
compiler's. It would never let a C++ hash set or map (`std::unordered_set`, `std::unordered_map`)
set the case order, since their order differs between systems. A case's key would come from its
settings sorted by setting name. The same model, version, and seed give the same list on Linux and
Windows; changing shared logic needs a new version.

A case's data is seeded from its key and a data seed, with each tensor's seed derived in a fixed
order. Input values may differ between operating systems and between host and device fills (the
library's shared fill). Each run stays consistent.

## 7. Tiers and Streaming Execution

A **tier** — quick, standard, comprehensive, or full — would be a fixed case count rather than a
time budget (§3), changed only by a deliberate update, such as after a timing analysis (§17), never
silently. Each tier would contain every case below it, so a higher tier never skips a lower one; an
`--increment` option would run only the cases a lower tier doesn't already cover.

The runner would build one case, run it, record the result, and discard it, rather than
materializing a whole tier's list up front, so memory use stays low however many cases a run covers
(a fuzz run, or a run that reaches far positions with `--start`, can go to 500,000 cases or more;
§15). Given a report directory, each case's result would be written to `records.jsonl` as soon as
that case finishes (§12), so a CI run keeps a record of which cases ran, passed and failed even if
it later stops. Because the case order is deterministic, a crash points at the position after the
last recorded case, and the run can continue from there with `--start`; fuzz runs also have a
resume option (§11). Per-case records in the format other test tools expect (gtest XML) are out of
this proposal's initial scope.

## 8. Envelopes, Narrowing, and Late Declines

An **envelope** would be a committed file per engine (`models/<op>/envelopes/<engine>.yaml`),
stating in model terms, per GPU, which generated cases that engine is expected to accept. With
`--narrow`, the generator would produce only cases inside the matching envelope, so a narrow
engine is tested mostly on cases it can run (§15). Writing an envelope would be checked with a **probe-only mode**: asking an engine whether it
would accept a case, building the graph but never running a kernel or reference, at much lower cost
than a full run (§15). A probe sample is a helpful check, not a complete proof, so a narrowed set
of real runs should still confirm an envelope before it is trusted (§15).

An envelope rule can forbid values, allow only some, or limit a number. A limit rule has a formula
over variables (`H_q` is the number of query heads) and a maximum; a case is outside when the
formula gives more. See Appendix B.

Sometimes an engine looks likely to accept a case, then refuses it only once the test tries to
build or run it — a **late decline**. The design's pass/fail rule: a late decline inside an
envelope (a case the engine claims to support) is a failure; a decline outside an envelope passes.

A normal tier run is not narrowed (`--narrow` is a choice), and a narrowed run alone never validates
an envelope. A normal run classifies every case as inside or outside the envelope. A decline outside
passes. A correct accept outside passes and counts as unclaimed support, for review. A wrong accept
outside fails, and so does a decline inside. So a too-broad envelope shows up as failures, a
too-narrow one as unclaimed support. Which tiers run un-narrowed per pull request, and which
nightly, is left to the CI plan.

To catch a late decline before it happens, this proposal would also probe-build the cases of the
model's tiers (§7), a fixed finite list up to a chosen tier, both narrowed and not, so excluded
cases are probed too: plan and build each graph, never running it. A case inside the envelope that
fails the probe is an envelope error: narrow it back out of the envelope, or fix the underlying
rejection, before the envelope is trusted again. A case outside that passes signals the envelope may
be too narrow. A probe is a sample, not a proof, so real runs still confirm. The probe test should
run whenever the model or an envelope changes.

### Engine settings file

Each engine already has a settings file (TOML) that the bundle runner reads; this mode would use the
same file. Shared with bundles: tolerance and checker overrides, matched by case name. Added for
this mode: the name of a base from the model (§5) for the engine's tier runs (none means the plain
base), defect skips matched on case settings and naming their finding, and later §10's calibrated
tolerance constants. The settings file is separate from the envelope (above), which lives in a
folder with the model.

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

## 10. Tolerances

A **tolerance** is how much numerical error a test allows before it calls a result wrong.

This proposal's tolerance is a per-element formula computed from each case's real reference output,
not fixed or chosen offline ahead of time: for convolution forward, the generated-cases mode reuses
bundles' existing per-output formula (PR #15481; computed from the problem's real input values); for
operations with gradient outputs, starting with SDPA backward, the target formula is
`2·eps·|ref_i| + λ·eps·max|ref_g|`, with a small floor for near-zero outputs, where `λ` is one
constant per gradient (query, key, value) and data type. Each engine keeps its own factors in its
settings file, with optional per-GPU overrides, calibrated by a dedicated GPU measurement campaign
(early, simulation-only values are in §15) before the formula can be relied on; until calibrated,
and for every other operation, generated cases keep a flat default tolerance per data type (1e-2 for
16-bit, 1e-5 for 32-bit).

## 11. Fuzzing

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
- Fuzzed cases are graded by the tier runs' rules: envelope, ledger and defect skips.

Two follow-ups are proposed: keeping fuzzing inside an engine's supported area, and a "shrinker"
that reduces a failing case to the smallest one that still fails. Other planned ideas: more sampling
modes (by value frequency, extremes, few changes from the base, just inside each rule's limit),
fuzzing only part of a model, more data modes (tiny or huge values, negative zero, denormals), a
fuzz pair-coverage map, and defect skips that apply to one data mode only.

## 12. Reporting

Given a report directory, the runner would write one JSON line per case to `records.jsonl` and
print a summary line per case and a final outcome count. With an option enabled, it could also
propose support claims for pins that passed (§9): an entry in the pin's engine list, or in the
ledger if one is used. These records would feed the ledger tool and any
later tool that classifies or summarizes results, including the triage workflow in Appendix A.

Each case line has these fields, left out when empty: `op`, `name`, `key` (the case's stable id),
`verdict`, `cause`, `ticket`, `engine`, `gpu`, `i` (its position), `pin`, `wall_ms`,
`validate_refused`, `decline_stage`, `probe`, `envelope` (inside or outside), `detail` (why the
verdict came out so), and `values` (its settings). Before each case runs, the runner writes a line
with `started: true`, so a crash still names the case.

Bundles have no equivalent today. `hipdnn_integration_tests`' own `--gtest_output` JSON/XML records
pass or fail by test name, with a failure message on failure, but nothing else — no settings,
engine, or grading detail per case, unless that detail happens to be baked into a hand-chosen test
name, which a generated or fuzzed case does not have. `records.jsonl` would close this gap for
every case the generated-cases mode runs.

## 13. Feature Inventory: Bundles Compared to the Proposed Mode

§13.1 compares the two approaches feature by feature; §13.2 gives the status of the capabilities
where bundles hold detail the proposed mode does not yet have. "Stored cases" are bundles.

### 13.1 Feature comparison

#### Where generated cases are better

| Feature | Stored cases (today) | Generated cases |
|---|---|---|
| Disk space | Grows with every case: 159 MB now, ~1.6 GB for 500,000 attention cases | Fixed: under 200 KB for four operations, at any case count |
| Adding cases | Produce, review and commit new files | Edit the model or change a seed |
| How many cases run | Fixed by the stored files; changing it takes days | Any number, chosen at run time |
| Coverage of setting combinations | About half of attention-backward setting pairs | Every pair, within about 1,600 cases |
| Engines that support only part of an operation | One shared list; only 15% of attention cases run on any engine | Cases built inside what each engine supports: in an early experiment the narrowest went from 27 to 1,085 quick-tier cases |
| Shapes | Fixed when the file was made | Every pair of shape values, plus the head layouts and sizes real models use (attention backward first; other operations planned) |
| Fuzzing (random inputs and settings) | None | Random and NaN/infinity data, reproducible, resumable after a crash |
| Catching regressions | Only on the stored cases | A wrong answer or refusal anywhere an engine claims support fails |
| New settings in hipDNN | More files | A model update |
| Rerunning one case | Find its file | Rerun from a seed and a position |

#### Where stored cases are better

| Feature | Stored cases (today) | Generated cases |
|---|---|---|
| Reviewing a case | Every case is already a file a reviewer can read | Cases are written to a file first, then read, analysed or compared |
| Cases staying put | A case changes only when someone edits it | Editing the model or generator can change which cases run (a fingerprint flags model or version changes; a CI digest of the quick list is planned) |
| Graded against outside reference data (e.g. PyTorch) | 114 cases compared with stored results from another library | Not planned: these stay in the existing standalone golden-data test program, which checks the references themselves; generated cases rely on those references, with GPU-versus-CPU cross-checks as an extra layer |
| Reference that cannot run a case | `auto` tries golden data, then the GPU reference, then the CPU reference | No GPU-to-CPU fallback: such a case is (currently) counted as unsupported and skipped (§14) |

#### Where both are the same (some planned for generated cases; see §13.2)

| Feature | Both |
|---|---|
| Test tiers | Quick, standard, comprehensive and full (bundles by folder; generated cases by fixed case counts) |
| Engine support claims | Recorded per engine and GPU and checked on every run (per operating system: bundles today; generated cases: optional `platforms` list, per-OS data planned) |
| Tolerances | Chosen per case, including formulas that scale with the data (generated cases: convolution forward first, others planned, §10) |
| Cases an engine must refuse | Kept as fixed cases (generated cases: existing bundle cases ported as pins, planned) |
| Exact shapes from real models | Covered (generated cases: real head layouts first; exact shapes as generated pins planned) |
| Unusual input values | Covered by fixed cases (generated cases: per-case fills planned) |
| Windows and per-OS support | Recorded per OS (generated cases: `platforms` list; per-OS data planned) |
| CI | Runs as CTest targets (generated cases: a run mode of `hipdnn_integration_tests` is proposed) |

### 13.2 Capability status

| Capability | Bundles today | Proposed generated-cases mode |
|---|---|---|
| Exact shapes from real, popular models | 2,486 real shapes for SDPA backward alone | Kept as fixed pins (§14), since a generator cannot be relied on to land on them by chance; generated from a census into a separate pins file (planned, §5). Real head layouts are already covered by shape groups for SDPA backward |
| Cases that must be refused | 21 such SDPA backward cases | Out of scope by design (§3); kept as fixed pins instead |
| Per-case tolerance class | Chosen offline per case | A flat default to start, plus the shared convolution-forward formula; a per-case class at grading time is proposed as a later step |
| Grading against stored "golden" reference data | 114 cases | Not planned: stays in the existing standalone golden-data test program (§13.1) |
| Bundle template extras (`tensor_patches`, `aliases`, `start_offsets`, `rng_dump` checks) | Used by SDPA bundles | Out of scope; they stay in bundles |
| Input value ranges beyond the default | 906 special-range SDPA backward cases | Only the default fill to start; per-case fill is proposed as a later step |
| Support claims, including by operating system | Full per-OS detail | One envelope per engine, rules tagged by GPU, with an optional `platforms` list, to start; per-OS data comes later |
| Operation coverage | Every bundle folder, roughly 29 operations | A handful of operations to prove the approach first, expanding afterward |
| Maturity | Already in `develop` | New proposal |

## 14. Migration Path

Porting real-model shapes, their fills, a tolerance class, and the must-refuse markers into fixed
pins is proposed follow-up work: a rough estimate of 500–800 lines of runner code plus 600–1,000
lines for a one-time bundle-to-pin conversion tool. Folding the mode into `hipdnn_integration_tests`
as a second CTest target beside the unchanged bundle mode is this proposal's intended end state.
Other tools that read bundle files directly — support pages, catalog checks, benchmarks, capture
tooling — would need an equivalent before bundles could be retired; scoping that is left for a
follow-up (§18).

### Build and packaging

The mode would read models in C++ with yaml-cpp, which CMake can fetch and TheRock already uses;
models are not converted at configure time. Model files (`models/<op>/`, with `envelopes/`) would be
staged beside the bundle tree, installed with it in the `-tests` packages, and found relative to the
executable.

### Existing options

Once merged into the bundle runner, the mode is expected to support all the existing options:
`--verification-mode` (the reference choice, `gpu` or `cpu`; golden data stays in its own program,
§13.1), `--validator`, `--benchmark`, `--graph-capture` and `--benchmark-reference`, since the
harness code behind them is shared. One difference: it has no automatic fallback from the GPU to the
CPU reference, as bundle `auto` has (§18); a case the chosen reference cannot run is counted as
unsupported by the runner and skipped without updating support claims.

## 15. Feasibility Evidence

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
  1,085, with zero wrong answers inside any envelope across every engine and GPU tried (§8). A
  probe-only check ran about 170 times cheaper than a full run (17 ms versus up to 3 seconds),
  though one narrowed set of real runs still caught 5 envelope mistakes a probe sample had
  missed — why §8 keeps both steps.
- A ledger-style check, with support deliberately removed from twelve engine-and-GPU combinations,
  caught the loss in all twelve via the envelope approach (§9).
- Early simulation (not GPU-measured) gave starting `λ` values for §10's formula of 0.69, 0.46, and
  0.54 (query, key, value; 16-bit floats). These model rounding behaviour on a computer, not real
  GPU measurement, and are not final — real values need the campaign in §10 and §18.
- An early trial used 87–92% of one CI job's time budget against a 30-minute limit. A later
  gfx942 timing campaign measured every tier: the settings generator fit every budget, but the
  shapes generator (SDPA backward) ran over the standard and comprehensive budgets by about 1.8x
  and 3.2x. gfx950 timing is still pending, for lack of cluster capacity.
- Fuzzing with no awareness of an engine's supported area accepted only 0 of 2,000 cases on one
  narrow engine, motivating §11's refinement.
- A pairwise trial reached only 8 of the 2,486 real-model shapes in §13 by chance. A shapes generator
  built since then separately covers real head layouts for SDPA backward (181 groups), without needing
  the full shape list.

## 16. Alternatives Considered

- **Write more bundles, and periodically rework the set.** Today's approach. Does not solve the
  storage growth in §2.1; a rework is rare and costly — SDPA forward's took an estimated few days.
- **Build the generated-cases mode as a permanently separate program**, rather than a mode of
  `hipdnn_integration_tests`. Simpler at first, but would never let a developer get both kinds of
  cases from one "run the integration tests" command, and would not share CI wiring with the bundle
  runner. Merging the two as a mode (§14) was judged the better end state.
- **Build must-refuse cases into the design.** Left out of scope: the goal is that an engine refuses
  an unsupported case on its own, not that the suite primes it with a known-bad case in advance.
- **Drive the generator directly from hipDNN's kernel-descriptor system** ([RFC
  0017](0017_UniversalKernelDescriptor.md), [RFC 0018](0018_UniversalMatchDescriptor.md), [RFC
  0020](0020_UniversalEngineDescriptor.md)), instead of hand-written model rules and envelopes.
  Feasible as a future direction, but a bigger change than hand-written rules and envelopes, which
  are simpler to reason about and sufficient to prove out this proposal first. Left open for later.

## 17. Risks

- **CI time.** A gfx942 timing campaign found the settings generator fits every CI budget, but the
  shapes generator (SDPA backward) overruns the standard and comprehensive budgets; gfx950 timing
  is still pending (§15). Tier counts will need to be adjusted (§7).
- **Reproducibility.** A case list depends on the model (with its seed), pins, template, and
  generator version. The fingerprint (§5) and a CI digest of each model's quick-tier list would
  catch accidental changes. The list is expected to match on Linux and Windows (§6), checked on
  Windows before the proposal is done; input values may differ (§6).
- **Dependent tooling.** Several tools read bundle files directly today and would each need an
  equivalent before bundles could be retired (§14).
- **Tolerance calibration.** The SDPA backward per-element formula (§10) needs real GPU measurement,
  not only simulation, before its constants can be trusted.
- **Operation coverage.** This proposal starts with a handful of operations out of roughly 29
  families; the rest would need their own models over time.
- **A shared test-path issue.** Asking for one engine by name in today's runner
  (`set_preferred_engine_id_ext`, then `create_execution_plans`) only steers the ranking, so a pass
  can be credited to another engine of the same plugin. The proposed fix is one change in the shared
  bundle harness, used by both modes: create the plan with
  `create_execution_plan_ext(engineId, {})`, so only that engine's plan exists and a failure is its
  own error. Tests written directly in C++ rather than as bundles are not covered as they are being retired.

## 18. Open Questions and Future Work

- Should the ledger (§9) be retired once every engine has an envelope, or should the two work
  together long term?
- What is the right cadence and method for the SDPA backward tolerance calibration campaign (§10,
  §15)?
- Does the shapes generator's CI time overrun on standard and comprehensive tiers (§15, §17) also
  appear on gfx950, once it is measured? gfx942 already fits the settings generator and overruns
  the shapes generator on those two tiers.
- What is the full scope of tooling that reads bundle files directly and would need an equivalent
  before any bundle retirement (§14)?
- In what order should the remaining ~24 operation families get models, and how should that work be
  staffed?
- With no GPU-to-CPU reference fallback for generated cases, should `--verification-mode` apply to
  bundles only, with its own option for generated cases, or change meaning in that mode?

## 19. Glossary

- **Bundle**: a file on disk holding one test case, read by `hipdnn_integration_tests` today.
- **Model**: a file (plus a few companions) describing an operation for the generated-cases mode,
  replacing a whole folder of bundles.
- **Generator**: code that turns a model into a stream of cases at run time. Three kinds are
  proposed (settings-focused, shapes-focused, and random, §6); a balanced kind is planned.
- **Seed**: a number that fixes a generator's randomness, so the same seed always reproduces the
  same cases, and a new seed gives new cases with no new files.
- **Axis**: one setting in a model (for example, data type); a **value** is one choice for an axis.
- **Rule**: a statement that some combination of axis values is not legal.
- **Base**: a legal starting case that generators vary from: the plain base (every axis at its base
  value) or a named base (the plain base with some axes changed; §5).
- **Pin**: a fixed, hand-written case that always runs, regardless of what a generator would pick;
  it can claim support for named engines.
- **Tier**: a fixed-size slice of cases — quick, standard, comprehensive, or full — each containing
  every case of the tier below it.
- **Envelope**: one committed file of rules deciding which cases an engine should accept on each
  GPU. A rule forbids values, allows only some, or caps a numeric expression (§8).
- **`--narrow`**: a run-time option that generates only cases inside the matching envelope.
- **Probe-only mode**: a cheap check of whether an engine would accept a case, without running it.
- **Late decline**: an engine accepts a case at first, then refuses it only later, while building or
  running the plan.
- **Ledger**: a fallback list, per engine and GPU, of case keys claimed as supported. A run writes
  proposed additions as `ledger-delta.json`, applied by hand.
- **Oracle**: the reference answer a case is checked against — CPU reference, GPU reference, or
  stored ("golden") data.
- **Tolerance**: how much numerical error a test allows before it is marked wrong.
- **Fuzzing**: generating cases from random data to look for inputs a hand-written case never tries.

## 20. References and Prior Art

- [RFC 0011: Bundle Test Framework](0011_BundleTestFramework.md) — the existing bundle mechanism
  this proposal complements.
- [RFC 0015: Per-Graph Engine Support Claims](0015_EngineSupportClaims.md) — the existing support
  claim mechanism discussed in §9.
- [RFC 0017: Universal Kernel Descriptor](0017_UniversalKernelDescriptor.md), [RFC 0018: Universal
  Match Descriptor](0018_UniversalMatchDescriptor.md), [RFC 0020: Universal Engine
  Descriptor](0020_UniversalEngineDescriptor.md) — the descriptor system considered as an
  alternative generator driver (§16).
- [PR #15481](https://github.com/ROCm/rocm-libraries/pull/15481) — dynamic tolerance for
  convolution forward outputs, the formula §10 reuses.

## Appendix A: Proposed Agent-Assisted Workflows

This appendix is a proposal, not a decision. It describes how an AI coding assistant ("agent") could
help build and run the mode: reading specific files, producing one reviewable piece of work, and
stopping for a person to check it. No agent would commit, merge, or ship anything on its own — each
workflow ends with a human decision.

### A.1 Model creation

A "model-author" agent could help start a new operation's model (§5): reading its schema files, a
couple of existing models as style examples, and any notes on the operation, then drafting a first
`model.yaml` — its axes, legal combinations, and a list of schema fields it intentionally leaves out,
each with a reason.

- **Reads**: the operation's schema files, existing models as examples, prior notes on the
  operation.
- **Writes**: a draft `model.yaml`, a draft list of out-of-scope fields with reasons, and notes on
  its judgement calls.
- **Stays human**: whether the model's scope is right, whether each left-out field truly belongs out
  of scope, and approving the model before any case built from it counts toward a real result.

### A.2 Generator creation

An agent could draft a new generator over an existing model — for example, a settings-focused or
shapes-focused list for an operation lacking one — reusing shared building blocks such as code that
finds covering pairs of values and code that repairs a case so it stays legal after a change.

- **Reads**: the model file, existing generator code and its reusable pieces, the per-tier case
  counts and cost limits the model declares.
- **Writes**: draft generator code, unit tests, and a report of the case counts and costs it
  produces per tier.
- **Stays human**: reviewing the code, confirming it respects tier counts and cost limits, and
  deciding whether its case mix actually serves the goal before it is adopted.

### A.3 Envelope and support-claim discovery

Probe-only mode (§8) would be cheap. An agent could run a broad probe sweep against one engine, look
at which cases it accepts and declines, and draft a first envelope from the pattern found — aiming
for rules that exclude unsupported cases with as few settings as possible, without losing coverage.

- **Reads**: probe-run records for one engine and GPU, and the model's axes and values.
- **Writes**: a draft envelope file, confirmed by a full run of the probed cases.
- **Stays human**: approving the envelope's precision, deciding whether a probe sample is
  trustworthy enough (a probe sample has missed real mistakes before, §15), and committing the
  envelope.

### A.4 Tolerance calibration campaigns

The SDPA backward tolerance formula (§10) would need a GPU calibration pass across engines, GPU
families, and seeds before its constants can be trusted. An agent could plan and run that campaign,
fit the constants to measured errors, and report the resulting safety margin for a person to judge.

- **Reads**: the formula's structure, the operation's model, and the campaign's raw per-element
  error records once collected.
- **Writes**: fitted constants per engine, gradient, and data type, and a report of the safety
  margin, flagging any thin samples.
- **Stays human**: deciding whether the margin is safe enough to ship, and approving the constants
  into each engine's configuration. No constant would be trusted from simulation alone — only from
  measured GPU data.

### A.5 Triage of campaign results into findings

A large run (a full-tier campaign, a fuzz run, a calibration campaign) would produce many result
records (§12). An agent could read them, group failures and mismatches by likely cause, and draft
findings-log entries — including a proposed skip with its reason — in the project's existing style.

- **Reads**: `records.jsonl`, the run's summary counts, and the model and engine configuration the
  run used.
- **Writes**: draft findings-log entries and draft skip-rule proposals, each naming its evidence.
- **Stays human**: deciding whether a finding is real, choosing the right skip category, and filing
  any external ticket. No agent would write to an external issue tracker on its own.

## Appendix B: Worked Example (SDPA Forward)

This appendix shows prototype files, cut short; two (B.3 and B.7) are edited by hand to show a
format, and say so. It is an example, not a rule. Excerpts are from SDPA forward unless noted, and
come from the prototype branch at commit `ed1daf170b7b`, under `dnn-providers/integration-tests/`.
A comment of `…` marks left-out text; JSON excerpts just drop lines.

### B.1 The model (`models/sdpa-fwd/model.yaml`)

The model lists settings (axes) with values and a base; the bases form the plain base. An optional
feature's base is `absent`. `bases` defines named bases like `bshd`, which an engine settings file
(B.8) can name. A `parent` limits an axis to some values of another. Rules (`forbid`, `requires`)
remove nonsense combinations. `tiers` sets case counts, `generation` the seed and version.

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

Each line of `records.jsonl` is one case. This one is from SDPA backward: the engine accepted a case
inside its envelope and was right. `values` (cut short) lists every setting, so the case can be
rebuilt. `wall_ms` is the time taken.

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
cause = "engine"             # or "reference"
reason = "wrong output for head size 192"
archs = ["gfx942"]           # optional
platforms = ["linux"]        # optional
when = { head_dim_qk = "d192", dtype_q = ["bf16", "fp16"], bias = "!= absent" }
```
