# jitkc knowledge base: start here

Route, then read only the files listed for your task, in order. Facts live in one place; skills hold process
and point to facts. Paths are relative to `kb/`; `B` is the jitkc root (the parent of `kb/`).

**Any task that writes, ports or optimizes a kernel starts with the family's notes**: `B/kernels/<family>/NOTES.md`
(families: attention, conv, norm); one file per family covers every algorithm in it. It holds the findings, the technique catalogue and the decision journal; the session
appends journal entries as it works and promotes findings at the end (`policy/notes.md`).

## Routing table

| Task | Read, in order |
|---|---|
| Write a new kernel | `B/kernels/<family>/NOTES.md` → `skills/jitkc-author-kernel/SKILL.md` → `language/descriptor.md` → `language/kernel-file.md` → `language/modules.md` (jitkc-std: use it before re-typing helpers) → `language/pitfalls.md` → `language/reference.md` (while coding) → `language/c-api.md` (the test) → `gpu/<target>.md` (facts you rely on); for norms/softmax also `playbooks/rowwise.md` |
| Make a kernel faster | `B/kernels/<family>/NOTES.md` (and the algorithm's) → `skills/jitkc-optimize-kernel/SKILL.md` → `playbooks/optimization-loop.md` → `playbooks/{gemm-wmma,attention,conv,rowwise}.md` (the one that applies; rowwise = norms, softmax, other per-row reductions; attention: §1 for every target, then §2 CDNA or §3 RDNA) → `gpu/<target>.md` (on CDNA also `gpu/cdna-common.md`) |
| Add scheduling hints, a scheduler strategy or inline assembly to a loop; which lever on CDNA vs RDNA | `playbooks/scheduling.md` → `playbooks/gemm-wmma.md` (§Derived hot-loop schedule) → `language/modules.md` (`std.sched`) |
| Understand what the compiler built / why it spills / compare variants | `skills/jitkc-inspect/SKILL.md` → `gpu/<target>.md` |
| Port a HIP / FlyDSL kernel | `B/kernels/<family>/NOTES.md` → `skills/jitkc-port-kernel/SKILL.md` → `language/reference.md` → `language/pitfalls.md` → `gpu/<target>.md` |
| Choose or change an algorithm (local tuning has stalled far from the ceiling) | `playbooks/optimization-loop.md` (§13) → the family playbook's algorithm catalogue (e.g. `playbooks/conv.md`) → `B/kernels/<family>/NOTES.md` (techniques and journal) |
| Profile on CDNA: counters, ratios per MFMA, power and clock, the power-capped ceiling | `gpu/cdna-profiling.md` → `gpu/<target>.md` (§Power and clocks) → `playbooks/optimization-loop.md` (§3, §9) |
| Write a journal entry or finding, cite a source, promote a finding, start a family's notes | `policy/notes.md` → `templates/NOTES.md` |
| Add or debug fusion (prologue/epilogue hooks, fusion requests) | `language/fusion.md` → `language/descriptor.md` (§fusion) |
| Call a kernel from C++ (tests, hosts): compile, bind args, launch | `language/c-api.md` |
| Emit hipDNN descriptors (`jitkc hipdnn`) | `language/descriptor.md` (§hipdnn, §jitkc) |
| Use or write a module (`jitkc.import`, jitkc-std in `B/std/`) | `language/modules.md` → the module's file header |
| A compile or a `jitkc` run hit a memory cap (`stage` `memory`, `JITKC_FAILURE_MEMORY`) | `policy/memory.md` (a defect: root-cause it) |
| A jkl error you do not understand | `language/pitfalls.md` → `language/reference.md` |
| Compute a constant at generation time, or build text from a number (the same on Linux and Windows) | `policy/portability.md` |
| Which language features kernel code may use (jkl, the kernel language), or change the interpreter | `language/jkl.md` |
| Run, check or time one variant (no harness) | `policy/testing.md` → the descriptor's `op` and `B/ops/<name>.json` (add the operation if the library lacks it) |
| Pick a tolerance, or compare against another variant / an earlier object | `policy/tolerances.md` → `policy/testing.md` (a kernel's own rows, budgets and ISA rules: its `<kernel>.test.json`) |
| Will this LDS access pattern conflict? Which pad or XOR swizzle? Add a target's LDS model | `skills/jitkc-lds-banks/SKILL.md` → `tools/jitkc_lds.py` → `gpu/<target>.md` (§LDS) |
| A hardware fact (lanes, LDS, occupancy, caches, WMMA/MFMA, power and clocks) | `gpu/gfx1151.md`, `gpu/rdna-common.md` (gfx11 and gfx12: VOPD dual issue and the VALU FMA order), `gpu/gfx908.md` (CDNA1: separate AGPRs, CDNA1 bf16 MFMAs), `gpu/gfx942.md`, `gpu/gfx950.md`, `gpu/cdna-common.md` (MFMA latency and hazards, buffer limits, LLC policy, LDS swizzle rules shared by gfx942 and gfx950), `gpu/matrix-instructions.md`, `gpu/cdna-profiling.md` |
| Verify a hardware fact | `gpu/probes/README.md` |
| Change the `jitkc` builder API | `B/src/front/jkl_front.cpp`, then update `language/reference.md` and run `python3 kb/tools/check_reference.py` |
| Change jitkc's own code: C++, CMake, the interpreter, tools, tests, harnesses | `B/docs/code-organization.md` → `B/docs/building.md` (§Windows, §Writing code that also runs on Windows) |

## Tools (artifact-level; never in the compile path)

| Tool | Use |
|---|---|
| `jitkc` (in the build dir) | `compile` (`--emit bir,llvm,isa`), `check`, `enumerate`, `schema`, `key`, `hipdnn`; JSON on stdout; `bir` prints the front end's BIR |
| `tools/isa_stats.py` | instruction and resource counts per kernel and per inner loop from a `.s` (MFMA operands by register file, AGPR moves); `--diff base.s cand.s` |
| `tools/perf_record.py` | append one measurement (kernel, knobs, shape, time, TFLOP/s or GB/s, baselines, method, verdict) to a JSONL file; `show` |
| `tools/std_index.py` | regenerates the jitkc-std module table in `language/modules.md` from the module headers (`--write`; `check_std.py` checks it) and lints `pairs(` in std |
| `tools/check_reference.py` | fails if `language/reference.md` misses a `jitkc` function, method or target fact |
| `B/kernels/tools/bench_vs_torch.py` | times a jitkc convolution code object against the PyTorch op (`F.conv2d/3d` through MIOpen) in one process, interleaved, with paired ratios and contention detection; run with a ROCm PyTorch Python (`$JITKC_TORCH_PY`) under the GPU lock |
| `B/tools/jitkc-tools run` | **launch, check and time one variant with no harness**: `jitkc-tools run D.jitkcd.json --target T --knobs '{..}' --problem '{..}' [--fusion F] [--check auto\|cpu\|torch\|variant:'{..}'\|artifact:P] [--time]`; validates knobs, constraints and applicability and compiles **before** it takes the GPU lock itself; JSON record. Shapes, smoke problems and the reference come from the operation the descriptor's `op` names (`B/ops/`; `policy/testing.md`) |
| `B/tools/golden.py` | `check`: hand-written resource budgets and ISA rules (rules bound instruction counts per kernel or innermost loop, `policy/testing.md`), failed compiles that are not declines and targets that stop compiling, plus an information-only report of changed resources and instruction counts for every kernel x target at default knobs; `update` records the values the report compares against. Budgets (default `policy/budgets.json`: no scratch, no spills; a kernel's own limits, each with a why, in its `<kernel>.test.json`); no GPU |
| `B/tools/check_kernel_tree.py` | a kernel tree's layout: per-kernel files (`.golden.json`, `.test.json`, `.cases.json`, a run file) beside their descriptor, every `.jitkc` used, test files valid, `NOTES.md` sections and paths; each `op` names a library operation (or one its run file defines) and binds only its roles; no run file restates a library operation; generation-time math is exact (`policy/portability.md`) |
| `B/tools/check_determinism.py` | every kernel under the given trees compiles to the same bytes, key and metadata in four processes (another cwd, environment and job order in one); compile latency |
| `B/tools/check_isa_listing.py` | every kernel under the given trees, default knobs, six targets: `--emit isa` leaves the code object, key and metadata as they are, its `.s` is LLVM's listing checked against the code object (not the disassembly fallback), and the fallback's occupancy equals the listing's |
| `B/tools/run_cases.py` | `jitkc-tools run` over a kernel tree: GPU runs against their references (cases files, or every per-kernel `<kernel>.cases.json` under a directory), or `--dry-run` (validate, compile, bind) of every kernel that names an operation (or has a run file) on every target (a decline is n/a, any other failure fails) |
| `B/tools/check_boundaries.py` | the boundary rules of `B/docs/design.md` §3: the platform never refers to a kernel tree, std imports only std, a family imports only std and its own code, nothing imports from `B/ported/` |
| `tools/gen_tolerances.py` | regenerates the copies of the default tolerance table (`policy/tolerances.md`, `B/tests/common/tolerances.inc`) from `policy/tolerances.json`; `--check` |
| `tools/kernel_policy.py` | per-kernel test policy: looks up a kernel's tolerance rows, resource budgets and ISA rules (its `<kernel>.test.json` beside the descriptor, over the defaults in `policy/`), and validates the defaults and every kernel test file |
| `tools/jitkc_lds.py` | LDS bank-conflict model for every table target (rows in `B/std/target.lua`, ported from rocKE `analysis/lds`; each labelled VERIFIED / SOURCED / UNVERIFIED): one instruction's per-lane addresses → cycles, conflict-free cycles, depth; UNVERIFIED rows refused unless `--allow-unverified`; `--probe-bundle` / `--ingest` / `--fit` run and read the `lds_banks` probe (data in `tools/jitkc_lds_data.json`); `--self-test` gates every number (rocKE golden cases, gfx90a rocprof and gfx1151 probe corpora, probe data, std.lds's golden table) |
| `tools/check_kb.py` | KB drift checks (reference coverage, tolerance copies, policy defaults, paths, tool table); `ninja jitkc_check_kb` |
| `tools/jitkc_reuse.py` | reuse report per kernel set (hipdnn, native): code lines, private-module lines, std use and fan-in, raw intrinsics, duplicated lines; `--users [std.<module>]` lists the kernels importing each std module; `--record F` appends a dated JSON line to track reuse over time |

## Rules that apply to every task

- jitkc's own code runs on Linux and Windows (MSVC, `clang-cl`, the ROCm SDK's `clang++`). Before changing C++,
  CMake, the interpreter, a tool, a test or a harness, read `B/docs/building.md` §Writing code that also runs on
  Windows. Build and test on both, or state in the change which platform was not built or tested.
- The descriptor is the single source of truth; the kernel file never redeclares params, knobs or launch.
- Every claim is labeled by evidence: numerical (test), compiler (ISA/resources), physical (timed run). Hardware
  facts are VERIFIED / SOURCED(file) / UNVERIFIED; do not upgrade a label without a probe.
- GPU timing only under `flock /tmp/jitkc-gpu.lock`, ≤ ~20 s GPU per run, no large sweeps.
- Speedup = baseline time / jitkc time. Use gfx IDs, not product names; add the product where one gfx ID
  covers several with different CU counts or power limits (gfx942: MI300X, MI300A, MI325X).
- Journal as you go: every hypothesis tested or decided gets an entry in the family's (or algorithm's)
  `NOTES.md`, written before the change and completed after it, dropped ideas included (`policy/notes.md`).
- Cite every idea: KB page and section, kernel source (repository, path, commit), report, external paper
  (authors, title, venue and year, DOI or arXiv, section), or "model reasoning" with the argument.
- Record which KB pages drove each decision and which questions the KB could not answer (gaps).
- At the end of a task, promote findings to the most general level where they hold: algorithm → family →
  `playbooks/` → `gpu/` (labelled); reusable code to `B/std/`.
- Never record customer shapes: use shape classes. No machine-local paths, hostnames or internal study numbers.
