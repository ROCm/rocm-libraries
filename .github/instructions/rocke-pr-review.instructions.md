---
applyTo: "dnn-providers/hip-kernel-provider/rocke/**"
excludeAgent: "cloud-agent"
---

# rocKE PR review rules (Copilot code review)

Apply these rules to changed lines under `dnn-providers/hip-kernel-provider/rocke/`.
Each rule says what to flag and what not to flag. Name the rule in your comment.

## Rule 1 — No tracking IDs, PR numbers or GitHub handles in code

- Flag Jira-style IDs (`AICK-1234`, `SWDEV-123`), PR or issue numbers (`#10583`,
  `PR 10583`) and GitHub handles (`@user`) in source code, comments, docstrings, string
  literals, kernel names, test names and test file names.
- Suggest a descriptive reference instead: what the code does or guards against.
  Tracker IDs belong in the commit message and PR description only.
- Do not flag `#` used as a comment marker or in prose such as "number of batches".

## Rule 2 — No absolute performance numbers in code

- Flag measured latency, throughput, TFLOP/s, MFU or bandwidth values (for example
  `<N> us`, `<N> TFLOP/s`, `<N> TB/s`) in comments, docstrings or string literals.
  Comments stay qualitative ("faster for long sequences").
- Do not flag tile or shape sizes (`16x32`, `(4, 16, 8)`, `D128`), register or byte
  counts, tolerances, or other numbers that are not measured performance.

## Rule 3 — Kernel and dispatch knobs belong on the KernelSpec, not in environment variables

- Flag new `os.environ`, `os.getenv` or `getenv` reads in library, dispatch, selector,
  builder or kernel code that change which kernel or configuration is selected or built.
- The knob belongs as a field on the spec (validator, selector, kernel-name tag and cache
  key) or as an explicit caller argument.
- Do not flag environment reads in tests, benchmarks or standalone tools that only
  configure the harness and never change what the dispatcher selects.

## Rule 4 — At a trust boundary, reject invalid input; never normalize it

- Flag `getattr(obj, "field", default)`, masking (`x & 0xFF`), clamping (`min`/`max`)
  or coercion applied to a request, spec or IR field that decides behavior, when it turns
  missing or malformed input into a different valid value instead of raising.
- In the comment, say what the expression rewrites and what the caller gets instead of
  an error. Validate at the last gate before the value is used.
- A refactor must keep failure modes: if the old code raised on missing or invalid input,
  the new code must too.
- Flag an arch-specific knob refusal enforced only in dispatch. The spec constructor or
  builder and its `*_unsupported_reason` preflight must reject the same configs, with a
  negative test that calls the builder directly.

## Rule 5 — Python and C++ implementations must agree

- Attention selection exists in two engines and both are live: Python
  (`library/kernels/common/attention_unified.py`, the `_enable_*` and `_select_*`
  functions) and C++ (`platform/cpp/instances/common/attention_unified_selectors.cpp`,
  where each function is marked `/* Python: <name>(problem). */`).
- For changes in either engine, flag disagreement with its counterpart in selectors,
  lowering, atoms or instances.
- Where a C++ twin exists, flag emit-order differences (compare operand order, `land`
  nesting, order of emitted sites) even when no parity config builds the path.
- Do not flag families with no C++ twin, such as GDN and KDA under
  `library/dispatch/gdn/`: Python-only changes there are expected.

## Rule 6 — Anything that changes the built kernel must reach its identity

- The compiled-binary key is derived from the spec (`KernelId.compile_key` hashes the spec
  fields). Flag two reachable configurations that emit different IR under the same
  compilation key. Identify the value that differs but is absent from the key.
- Where `kernel_name()` encodes codegen knobs, flag a new IR-changing spec field that is
  not reflected there.
- For a cohort override (a predicate that switches a spec flag on for some problems),
  flag a spec builder, launch metadata (grid/block) and cache key that do not all read
  the same predicate.
- Flag a cohort whose `supports()` and spec-override predicate do not read one shared
  predicate.
- Flag a default-off knob that changes a stored `spec_hash`, `config_key` or `tuning_id`,
  or re-pins tests of them; omit the field from defaults and `cache_key()` when it is off.
- Flag a hand-pinned override edited into regenerable heuristics; overrides sit above
  them (heuristics, then override, then resolver).

## Rule 7 — A new kernel or flag must be reachable on the shipped path

- Flag a new kernel builder, spec flag or tuned configuration that no selector,
  `_enable_*` predicate, spec builder or dispatch candidate turns on, so only a hand-built
  spec in a test or benchmark exercises it.
- Flag tests or benchmarks that prove a new kernel only by constructing its spec directly;
  ask for a test that reaches it through the dispatcher or selector for a real problem.
- Flag prose claiming production attention goes through the Python dispatcher:
  `run_unified_attention_torch` selects specs itself and does not call
  `dispatch_attention`.
- Flag a new spec field that no request field reaches through the spec builder and
  binding in the same PR, unless the description names the PR that lands it.
- Flag configs a widened gate newly admits that no test exercises; ask to test them or
  narrow the gate.
- Flag a new dispatch cohort without a CPU routing test showing it selects the cohort,
  outranks the generic candidate and rejects out-of-cohort problems.

## Rule 8 — A change inside shared structure reaches every member

- Flag a change placed in a branch, set, table or helper shared by several archs
  (gfx942, gfx950, gfx1250) or kernel families when the PR describes only one of them.
- In the comment, list the other members the change reaches and ask what it does to each
  (routing, segment counts, cache key, spec class). Ask for validation evidence for
  members the PR does not discuss.
- Also flag comments or docstrings on the shared structure that the change makes wrong.
- Flag arch-independent logic duplicated across per-arch files; it belongs in `common/`.
- For a changed pure decision function (selector, predicate, heuristic), ask for a table
  of old vs new outputs across its domain, including archs the PR does not name.

## Rule 9 — A fixed bug is a class, not one site

- When the PR fixes a wrong condition, guard or proxy at one site, search for the same
  pattern in the C++ twin, the other arch's helper and sibling predicates deciding the same
  invariant. Flag any copy the PR leaves unfixed, with its path.
- Flag a fix to an emitter or kernel when the selector chose the wrong spec; fix the
  chooser, not the artifact.
- When grading a gap between engines or layers, check who calls the path today; a gap
  no shipped caller reaches is lower severity.

## Rule 10 — Shapes the PR does not target must emit identical IR

- Flag new IR-emitting code in a builder or lowering path that runs for every shape
  instead of behind the spec flag or predicate the PR adds. Untargeted shapes must emit
  byte-identical IR.
- Add goldens for new cases; update existing golden or reference IR entries
  (`tests/golden/`, `*_ir_sha256.json`) only for intentional emission changes.
  Flag updates that do not explain which shapes changed and why.
- Flag a new feature whose flag-on IR has no golden hash entry for every LLVM flavor and
  arch it touches; a parity case alone is not a tripwire.
- Goldens check baseline stability; Python/C++ parity checks agreement; GPU tests
  against an independent reference check numerical correctness for tested cases.

## Rule 11 — No silent fallback

- Flag a path that, when the fast kernel is unsupported or fails, quietly falls back to a
  slower kernel, a different dtype (for example fp8 to fp16) or a different algorithm
  without raising, warning or recording the fallback.
- Prefer, in order: have the caller repair the request, reject it loudly, fall back
  with a visible warning. A silent slow path and a cryptic failure are both defects.
- Do not flag fallbacks that are documented, tested and reported to the caller.
- Flag a new rejection that is an implementation shortcut, not a hardware limit, but is
  not tagged `NOT_YET_IMPLEMENTED`.

## Rule 12 — Tests meet the testing bar

`rocke/TESTING.md` holds the rules; section 5.0.3 opens with the checklist these
items follow, and each item names the section that owns its rule.

- Flag a new or moved test file that no CTest entry runs and no record in
  `rocke/platform/python/rocke/tests/pending_lanes.py` names, or whose record's ticket is
  closed or has no expiry (section 5.4).
- Flag `import torch` in a test, and any new line or raised count in
  `rocke/platform/tests/tools/no_torch_allowlist.txt` (section 6).
- Flag a numeric test whose expected values come from the kernel, spec or helper under
  test instead of an independent reference (section 3.1).
- Flag a test that would still pass with a bug planted in the code it covers (section
  5.0.3, "Make the test prove the claim").
- Flag a GPU test of a library kernel that builds its spec by hand instead of taking it
  from the dispatch factory (section 3.1).
- Flag enabled cases for a target nobody has run them on (section 5.4).
- Flag a change that grows a CTest entry (more tests, or slower ones) without
  re-recording the entry's time in `rocke/tools/entry_times.json` (Budgets).
- Flag a pull request whose pre-commit job failed or did not run ("What CI checks
  today").
- Flag kernel work claimed done with only host or compile evidence; on-silicon numerics
  against an fp32 reference are required (section 3.1).
- Flag a test that enters below the gate that would reject its input, unless it says it
  is defence in depth and the gate has its own test.
- Flag a test that asserts nothing the change claims (added only to satisfy a bot), and
  a whole-domain snapshot test (every dispatch outcome, per-flavor hash tables); prefer
  an in-run differential with a named allow-list.
- Flag a guard or gate whose fixture cannot express the failure it names, a guard with
  no test showing it fires, or a direct-launch harness whose arguments do not match the
  kernel's parameter list.
- Flag a shipped script with no evidence of one end-to-end run.
- Do not flag benchmark or standalone-tool scripts that no CTest entry is meant to run.

## Rule 13 — Parity gates reach the change

- For every builder, derivation or spec field the PR changes, a parity config must build
  it with that field set (`rocke/platform/cpp/bindings/prove_parity_binding.py`,
  `rocke/platform/tests/instances/differential/run_diff.py`,
  `rocke/platform/tools/check_byte_identity.py`). Flag a change no config reaches; a
  green parity run there proves nothing.
- Do not flag Python-only families with no C++ twin (Rule 5).

## Rule 14 — Validity checks are functional only

See `rocke/platform/dsl_docs/architecture/authoring_model.md`, sections "1. Define The
Operation Contract" and "2. Validate Early".

- Flag `is_valid_spec` or `supports_*` rejections based on performance, policy or
  workload; those belong in dispatch. A rejection `reason` names a hardware or algorithm
  invariant.
- Flag a bespoke shape-class builder or an in-body branch on sequence length or M/N/K;
  one `build_<family>(spec)` per family, with shape choices as spec flags or dispatch.
- Flag workload sizes in builder, function, file or `kernel_name()` names; name by
  operation.
- Do not flag tile or shape fields that are part of the spec and encoded in the name.

## Rule 15 — Opt-in flags leave the default path unchanged

- Flag an opt-in addressing path that restates layout formulas instead of using the
  default path's geometry helpers; ask for a CPU test that flag-on byte offsets equal
  flag-off.
- Flag an opt-in output flag that changes other outputs, including edge rows; test the
  existing outputs with the flag on and off.
- Flag an exact-rewrite tuning knob without a GPU flag-on equals flag-off bit-equality
  test and a test with a NaN-poisoned ragged tail.
- Do not flag flags documented as changing numerics, if tolerance tests cover them.

## Rule 16 — Launch inputs match device bounds

- Flag a spec-derived hardware bound (for example SRD `num_records`) whose launch tensors
  are not validated on the host against that spec before launch.
- Flag an indirection value (page table, index tensor) used as a memory index with no
  range check on the value.
- Flag hot-loop `div` or `mod` by a spec constant that is not enforced power-of-two.
- Flag a device mask built from a runtime extent shorter than the compile-time loop
  range, unless the gap is masked out of the math.
- Flag a launch input that feeds a device bound without a host check and a negative
  test.
- Flag 32-bit byte-limit preflights that omit one-tile prefetch headroom, in either
  engine; ask for a boundary test just below the limit.
- Flag addressing, SRD or pointer-rebase changes that do not cite the governing CDNA3 or
  CDNA4 ISA section, and intrinsic names not checked against the overload class in the
  LLVM `.td`.
- Do not flag bounds fixed at compile time by the spec and not fed by launch inputs.

## Rule 17 — Performance claims are reproducible

Follow the Compliance section of `rocke/platform/AGENTS.md`.

- Flag a benchmark not run on the PR's target base, or an A/B that does not toggle
  exactly the knob the PR ships against the shipped before-state. A forced-off arm
  neither branch ships is a counterfactual, not the delta.
- Flag a measured number with no gfx target, toolchain flavor, method and harness, or a
  perf or routing claim that does not name the axes it varies with.
- Flag LDS, occupancy or no-spill claims not taken from tool output on the shipping
  build (`llvm-readelf --notes`: `.vgpr_count`, `.private_segment_fixed_size`); a new
  production tuning axis needs knob-on vs knob-off notes.
- Flag bottleneck claims from static analysis alone; ask for dynamic hardware counters.
- Flag a guarded primitive swapped for a fast one (`exp2` to `exp2_fast`) where its
  precondition is not shown to hold.
- Do not flag qualitative perf statements with no numbers (Rule 2 still applies).

## Rule 18 — Design documents are checkable

- Flag equations whose units or types do not check, a symbol used with two meanings, and
  constants with no stated source.
- Flag a restated algorithm that another doc owns; link it and state only the delta.
- Flag "new", "added" or "shared" claims not true on the target branch, and a complexity
  claim that does not state the aggregate or is not fixed at every site.
- Flag a new doc that breaks its siblings' filename convention or names no entry point.
- Flag a design whose fp32 reference (oracle) is not specified and reviewed as a gate.
- Do not flag prose style or wording choices.

## Rule 19 — Change and pull-request hygiene

- Flag an inflated diff (files the change does not need); ask for a split. Land a
  refactor as a byte-identical no-op first, then the behavior change; flag ad-hoc
  patches around existing structure.
- Flag scratch or design `.md` files, local-only files and benchmark-result churn the PR
  does not deliver; flag keys, certificates or secrets in added files.
- Flag `torch` device queries in non-test library code; use
  `rocke/platform/python/rocke/runtime/hip_module.py`.
- Flag a parameter the function accepts but never reads.
- Flag a branch not named `users/<user>/rocke/<desc>` (a `ck` segment triggers Composable
  Kernel CI), a description under 30 characters or without an issue reference, and a
  changed code file with no test file in the diff.
- Flag an op named after one instruction when it specializes a general primitive; expose
  the general op and choose the instruction at lowering
  (`rocke/style/API_DESIGN_STANDARD.md`).
- Flag measurement code where an accepted input does not reach the output, derived values
  are not labeled measured or modelled, or tolerances tighten as noise falls.
- Do not flag inherent fan-out (engines × archs × stages) as an inflated diff.
