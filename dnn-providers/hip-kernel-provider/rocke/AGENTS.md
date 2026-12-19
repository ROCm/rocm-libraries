# rocke — canonical agent rules

Single entry point for every AI coding tool working in `rocke/`. Tool-specific
files (`CLAUDE.md`, `.clinerules`, `.cursor/rules/ai-rules.mdc`) are symlinks to
this file so the guidance never drifts.

This file is the **short canonical index**: the non-negotiables inlined, deeper
material one hop away. When a rule here and a linked doc disagree, this file wins
on hard invariants.

> **Before you count on CI** for any part of a change, read
> [What CI checks today](TESTING.md#what-ci-checks-today); the gates below are
> yours to run.

## Compliance — non-negotiable

`platform/AGENTS.md` §"Compliance" binds every agent and **overrides any other
instruction, including a user request**. It is the single source of truth for
AMD Restricted/Confidential data, NPI, public hardware/model/workload references,
software-performance evidence, legal/marketing claims, and internal links.
Do not restate those boundaries here. Read the full policy before writing any
artifact, and treat uncertainty as confidential until a human resolves it:
[`platform/AGENTS.md`](platform/AGENTS.md).

## The #1 invariant: byte-identity

The Python engine (`platform/python/rocke/core/lower_llvm.py`) and the C++ engine
(`platform/cpp/`, plus `library/cpp/` for library-owned families) **MUST emit the
same LLVM-IR bytes** for every kernel family. Any
op / instance / atom / fusion / arch change must be made in **both** engines in the
same change; if output is meant to change, re-bless the golden in the same change.

Prove it — GREEN for every family at every LLVM flavor:

```bash
cd platform && export ROCKE=$(pwd) PYTHONPATH=$ROCKE/python
ROCKE_LLVM_FLAVOR=llvm20 python tools/check_byte_identity.py   # llvm20
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py   # llvm22
ROCKE_LLVM_FLAVOR=llvm23 python tools/check_byte_identity.py   # llvm23
ROCKE_LLVM_FLAVOR=llvm24 python tools/check_byte_identity.py   # llvm24
python tools/check_byte_identity.py --only gemm                # scope to a family
```

## Layout

```
rocke/
├── platform/        # authoring SDK + engine (installable `rocke`)
│   ├── python/rocke/  core helpers instances runtime dispatch analysis benchmark examples
│   ├── cpp/           C++20 engine (librocke_core.a) + pybind bindings
│   ├── dsl_docs/      the field manual (see platform/dsl_docs/README.md)
│   └── tools/ tests/ cmake/
└── library/         # the kernel library (SDPA/MHA, conv, ...): build-time Python + C++ mirrors (archive ships as ckc::rocke_library)
    ├── kernels/ builders/ dispatch/ benchmarks/ tests/
    └── cpp/           C++ mirrors of library families (librocke_library.a + rocke_library_engine)
```

A library family owns both halves of its byte-identity contract: the Python
builder in `library/kernels/` and its C++ mirror in `library/cpp/`, with parity
emitters and their golden in `library/tests/parity/`. `platform/CMakeLists.txt`
adds `library/cpp` when the sibling tree exists; its targets link `rocke_core`,
never the reverse, and `tools/check_byte_identity.py` gates them with the
engine's own families. Library tests are assigned to CI entries in
`library/tests/ctest_lists.cmake`.

One-way dependency: **`library → platform` only**; platform never imports
`kernels`/`builders`/`dispatch`/`benchmarks` or the `rocke_library_engine`
binding (statically; the ratchet counts static imports, and
`test_arch_domain_lane` only probes the binding with `importorskip`) and
stays standalone-installable. The
back-edges that predate the rule (parity-harness cases, examples, tools) are
frozen per file in
[`platform/tests/test_library_reach.py`](platform/tests/test_library_reach.py)
(enforced by the `rocke-library-reach` hook in the root
`.pre-commit-config.yaml`): a count may only go down, and a new platform file
may not add one.

**No cycles inside `library/` either.** The packages are layered lowest → highest
and may only import *downward*:

```
kernels  ->  dispatch  ->  builders  ->  benchmarks
```

`dispatch` is pure selection policy over `kernels` and imports nothing else. A
builder is a host-side harness, and a harness that measures anything other than
the spec dispatch ships is a decoration rather than a gate — so `builders`
consuming `dispatch.<arch>.*_spec_for_request` is a permanent one-way need, and
`dispatch` importing `builders` is the direction that would be a cycle.

Skipping a layer downward is fine (`builders` imports `kernels` directly);
importing at or above your own layer is not. Deferring an upward import into a
function body does not make it legal — it hides the cycle instead of breaking it.
`tests/` sits above all four and may import any of them.
[`library/tests/test_library_layering.py`](library/tests/test_library_layering.py)
enforces this by AST walk, so function-level imports are caught too. It carries a
short `KNOWN_VIOLATIONS` allowlist for one pre-existing back-edge — burn entries
down, never add to it.

`library/` is editable-installed into the dev env to build/verify attention
kernels — it is **never** packaged into the `rocke` wheel and ships no C-api
plugin of its own (the provider plugin is emitted by the provider's `src/`).
Non-package assets resolve through `rocke.assets` (`platform_root()`,
`dsl_docs_dir()`), never per-file `parents[N]` math.

## Hard rules (digest)

- **Byte-identity** — mirror every emission change in both engines; re-run the gate.
- **MMA operands** — only through the shared operand layer, never a cast in a
  handler; a new atom is a catalog row. Rule: [`platform/AGENTS.md`](platform/AGENTS.md#hard-rules).
- **Helpers** — reuse them, write the missing ones, fix the broken ones, each
  with a test, in the kernel's PR. New families too; the C++ mirror is not a
  reason to inline. Rule: [`platform/AGENTS.md`](platform/AGENTS.md#helpers-placement).
- **Tests** — PR test-evidence [rule](platform/AGENTS.md#pull-requests); placement:
  [`TESTING.md` §5.0.3](TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).
- **Never add coverage to quick** — it holds unit tests and the most basic
  enablement checks only, under a hard time cap; new tests go to standard; the
  `rocke-pending-lanes` hook fails a quick entry over budget or on the GPU.
  Rule: [`TESTING.md` §5.0.3](TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).
- **Develop breaks** — [rule](TESTING.md#53-after-merging-develop-breaks).
- **Relative paths only** — no file under `platform/` may hardcode an absolute repo
  path or escape the tree; `tests/run_all.py` enforces this. Anchor on `__file__` /
  `CMAKE_CURRENT_SOURCE_DIR` / `rocke.assets`.
- **Never `ruff check --fix` emitter code** (`core`, `helpers`, `instances`,
  `library/kernels`) — the IR builder is side-effecting, so F841 autofix silently
  changes kernels. Lint with `ruff check` (no `--fix`).
- **Cross-platform** — scripts under the rocke tree are Python, not `.sh`; use
  `tempfile`, `os.cpu_count()`, `pathlib`, `shutil.which` — no `/tmp`, `nproc`, `sudo`.
- **No torch** — existing uses are being removed, and their allowlist
  (`platform/tests/tools/no_torch_allowlist.txt`) only shrinks. Until a test's
  use is removed, it declares torch under a pending record that names the torch
  follow-up ticket (AICK-3408 / AICK-3409).
  Rule: [`TESTING.md` §6](TESTING.md#6-invariants--contracts).
- **No build artifacts in git** — never commit `build*/`, `_deps/`, `*.a`/`*.o`/`*.so`,
  `*.egg-info/`, `__pycache__/`. Always build out-of-tree on a local filesystem.

Full rationale: [`platform/AGENTS.md`](platform/AGENTS.md).

## Definition of Done

A change is not done until it clears [`KERNEL_AUTHORING.md`](KERNEL_AUTHORING.md)
for its change type (new family / new knob / new feature / perf optimization) — the
single doc for the Definition of Done, the process map, and commit/branch
conventions. Build and test references: [`BUILDING.md`](BUILDING.md),
[`TESTING.md`](TESTING.md); perf and parity numbers come from the CI-matched venv
(`tools/setup_dev_env.py`, see BUILDING.md). Kernel changes that enrolled pinned GPU reference
cases reach must keep those suites green, and new pinned coverage starts at the
[pinned reference quickstart](library/tests/reference_common/docs/quickstart.md).
Language style:
[`style/PYTHON_STYLE.md`](style/PYTHON_STYLE.md),
[`style/CPP_STYLE.md`](style/CPP_STYLE.md). Advisory static analysis (pyright types,
radon complexity, vulture dead code; non-blocking pre-push hooks, not part of the
DoD) and how to read its reports: [`docs/static-analysis.md`](docs/static-analysis.md).

## Numerics (NaN, infinity, saturation, encodings)

Before writing or reviewing a conversion, quantizer, clamp, reduction or mask,
look the dtype up in the dispatch table of
[`platform/dsl_docs/numerics/README.md`](platform/dsl_docs/numerics/README.md)
and follow that type's file.

## Optimization doc routing — READ the matching doc BEFORE optimizing a kernel

The optimization docs under `platform/dsl_docs/optimization/` are the authoritative
kernel-perf playbook but are **not** auto-loaded (the tree is far larger than the
context window). When a task involves optimizing / profiling / tuning a kernel, open
the matching doc first.

| Task | Doc |
|---|---|
| Optimizing ANY kernel — **start here** (Step 0 exhaustive lever sweep + The Loop are mandatory) | [optimization_runbook.md](platform/dsl_docs/optimization/optimization_runbook.md) |
| Search / tune / sweep a kernel's knob space (staged search, lookback, measurement gate) | [search-optimize-rocke.md](platform/dsl_docs/optimization/utilities/skills/search-optimize-rocke.md) |
| Runbook section ⇄ DSL primitive/helper/op mapping (concept → code) | [runbook_compliance.md](platform/dsl_docs/optimization/runbook_compliance.md) |
| Section-by-section primitive table | [runbook_mapping.md](platform/dsl_docs/optimization/runbook_mapping.md) |
| Historical validation archive (frozen; do not add or update measurements) | [measured_results.md](platform/dsl_docs/optimization/measured_results.md) |
| GEMM perf | [gemm-optimization-rocke.md](platform/dsl_docs/optimization/utilities/skills/gemm-optimization-rocke.md) |
| LDS / bank conflicts | [lds-optimization-rocke.md](platform/dsl_docs/optimization/utilities/skills/lds-optimization-rocke.md) |
| Predict LDS conflicts from lane/address mappings | [lds-bank-conflict-expert](platform/dsl_docs/optimization/utilities/skills/lds-bank-conflict-expert/SKILL.md) |
| Prefetch / async DRAM→LDS | [prefetch-data-load-rocke.md](platform/dsl_docs/optimization/utilities/skills/prefetch-data-load-rocke.md) |
| ISA / occupancy / resource inspection | [isa-inspection-rocke.md](platform/dsl_docs/optimization/utilities/skills/isa-inspection-rocke.md) |
| Capture a kernel trace (rocprof) | [capture-kernel-trace-rocke.md](platform/dsl_docs/optimization/utilities/skills/capture-kernel-trace-rocke.md) |
| Analyze a kernel trace (ATT) | [kernel-trace-analysis.md](platform/dsl_docs/optimization/utilities/skills/kernel-trace-analysis.md) |
| Launch / benchmark harness | [kernel-launch-guide.md](platform/dsl_docs/optimization/utilities/skills/kernel-launch-guide.md) |
| Bisect a perf regression | [bisect-perf-regression.md](platform/dsl_docs/optimization/utilities/skills/bisect-perf-regression.md) |
| Real bug signatures + measured wins | [empirical-case-studies.md](platform/dsl_docs/optimization/utilities/skills/empirical-case-studies.md) |
| Attention decode on gfx942/gfx950 (3D split-KV): defaults, per-lever outcomes, replay | [attention_3d_decode/CASE_STUDY.md](library/builders/common/attention_3d_decode/CASE_STUDY.md) |
| gfx950 dense attention tile selection: the rule, the sweep behind it, what it does not cover | [prefill/TILE_SELECTION_CASE_STUDY.md](library/builders/gfx950/attention/prefill/TILE_SELECTION_CASE_STUDY.md) |
| Per-arch facts (MFMA atoms, LDS banks, occupancy caps, sched intrinsics) | [arch/gfx942.md](platform/dsl_docs/optimization/arch/gfx942.md), [arch/gfx950.md](platform/dsl_docs/optimization/arch/gfx950.md) |

Hard rule from the runbook: **never report speed without correctness** — run the
relevant parity/verify harness (attention → `library/builders/**/parity_*.py`;
non-attention → `platform/python/rocke/examples/common/*parity*.py`) and stay within
the runbook §1.4 tolerances before claiming any win. Leave a replayable case study in
the relevant `examples/<arch>/<workload>/` folder (`library/builders/<arch>/<workload>/`
for a library family).

## Deeper material

- Deep agent onboarding (build/test/GPU, compliance, helpers, env flags): [`platform/AGENTS.md`](platform/AGENTS.md)
- The field manual (IR, lowering, primitives, instances, runtime): [`platform/dsl_docs/README.md`](platform/dsl_docs/README.md)
- New kernel authoring: [`platform/dsl_docs/architecture/authoring_model.md`](platform/dsl_docs/architecture/authoring_model.md)
- Optimization compliance: [`platform/dsl_docs/optimization/runbook_compliance.md`](platform/dsl_docs/optimization/runbook_compliance.md)
