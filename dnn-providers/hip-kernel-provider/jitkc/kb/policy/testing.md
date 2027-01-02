# Testing strategy: what proves what

The oracle taxonomy is derived from rocKE `TESTING.md` §2 (`dnn-providers/hip-kernel-provider/rocke/` in the public
ROCm/rocm-libraries repository), applied to jitKC's artifacts. Tolerances are in
`kb/policy/tolerances.md`.

## Oracles, strongest first

| Oracle | Proves | jitKC mechanism |
|---|---|---|
| **Reference** | the math is right, on the inputs tried | GPU run compared with an independent f64 reference. The kernel tests (`B/tests/test_*.cpp`, and a kernel tree's `<family>/tests/test_*.cpp`) carry CPU references; `jitkc-tools run --check cpu` uses the operation's `reference`; `jitkc-tools run --check torch` uses its `torch_reference` (torch float64 on the CPU). Both come from the operation library (`B/ops/`, functions in `B/tools/jitkc_run/refs.py`) |
| **Oracle-free (closed form)** | the math is right on constructed inputs, with no reference to share a bug | none yet |
| **Differential (pseudo-oracle)** | two objects agree | `jitkc-tools run --check variant:'{knobs}'` (another variant, same inputs) or `--check artifact:PREFIX` (an earlier code object, e.g. before a compiler change). It certifies the tolerance only with `--baseline-bound B` (ErrorBudget, `tolerances.md`); otherwise the record says `agreement (pseudo-oracle …)`. `--exact` requires bit-identical outputs. A port's "matches the shipped object" check is this oracle |
| **Regression / characterization** | the compiled object did not change, or kept a stated property | resource budgets and ISA rules (`B/tools/golden.py`, below; the recorded statistics are a report, not a check), `B/tools/check_determinism.py` (byte-identical code objects across processes); `jitkc_jkl_semantics` against `B/tests/jkl/cases/semantics.expected`, the maintained record of jkl's semantics (a commit that changes a recorded output explains it; `kb/language/jkl.md`) |
| **Implicit** | no crash, NaN, hang or unwritten output | `jitkc-tools run` and the C++ tests pre-fill outputs with `0xff` (NaN), and `relmax1` counts non-finite elements; the worker tests (`jitkc_test_worker`) cover compiler crashes and hangs |

Agreement is not correctness: only the reference and oracle-free rows establish ground truth, and only on hardware.

## `jitkc-tools run`: one variant, no harness

```bash
export JITKC_BUILD=<build dir>
B/tools/jitkc-tools run B/tests/kernels/stencil2d/stencil2d.jitkcd.json --target gfx1151 \
    --problem '{"N": 2, "C": 64, "H": 14, "W": 14, "K": 96}'                                    # check vs CPU reference
B/tools/jitkc-tools run …/rownorm.jitkcd.json --fusion @req.json                                 # fused: the reference applies the chain
B/tools/jitkc-tools run …/rownorm.jitkcd.json --check 'variant:{"vec":2}' --time                # differential + interleaved timing
B/tools/jitkc-tools run …/stencil2d.jitkcd.json --dry-run                                        # validate + compile only, no GPU
```

- **Before the GPU lock.** In this order, every failure is caught before the lock is taken:
  1. knob names and domains, then constraints, the target, and missing params;
  2. param facts and applicability, checked with the problem values;
  3. tensor shapes, the fusion request and the oracle;
  4. compile and kernarg/launch binding, with placeholder pointers;
  5. input generation and the reference computation.

  Then it takes `/tmp/jitkc-gpu.lock` itself. If an ancestor already holds the lock (`flock … jitkc-tools run`), `jitkc-tools run`
  notices and does not deadlock. A rejected request exits 2 in about 0.2 s, whoever holds the lock.
- **Inputs.** Seeded (`--seed`), drawn from the operation's `init` ranges (default U(-1, 1)), then rounded to their dtype.
  The reference sees the rounded values.
- **Record.** JSON on stdout, schema `jitkc.run/v0`:
  - `phase`, `knobs`, `problem`, `key`, `resources`, `launch`;
  - `oracle`, and `check.outputs.<name>`: `max_err`, `worst_index`, `got`, `ref`, `nonfinite`, the tolerance `budget`, `certifies`;
  - `time`, holding the protocol, the median/min/max per side, `speedup_vs_reference` (reference time / candidate time), TFLOP/s and GB/s;
  - `gpu_lock`, holding the wait time.

  Exit codes: 0 ok, 1 check failed, 2 rejected before the GPU, 3 GPU error.
- **Timing.** Every side is warmed before it is sampled. Rounds alternate the side order. Each sample is a batch of
  launches sized to `--sample-ms`. `--time-budget-s` (default 15 s) bounds the time under the lock.
  - `--timing staged` queues each batch behind `hipStreamWaitValue32` on a host flag, so the GPU sees the batch with no
    host launch gaps.
  - On this WSL machine `hipEventElapsedTime` returns 0 ms for every span; `hipMemset` of 256 MB in plain C++ gives the
    same. The record then says `"timer": "host"`, and the time comes from host sync plus `perf_counter`.
- **Operations.** The descriptor's `op` names the operation the kernel computes and binds its params to the
  operation's roles; pointer params carry a `tensor` (`kb/language/descriptor.md`). The operation, one file
  `B/ops/<name>.json` (format: header of `B/tools/jitkc_run/ops.py`), supplies:
  - the roles and tensors, in logical axis order, with a default layout for stride params the problem leaves open;
  - derived roles (output sizes, scales);
  - input ranges, tolerance classes and reduction lengths;
  - the smoke problems: `jitkc-tools run D` with no `--problem` uses the first one the kernel computes;
  - the references.

  Fusion hook coordinates name the hook tensor's axes in memory order. A run file, `B/<kernel dir>/<kernel>.run.py`,
  is only for an operation not in the library (it defines `OPERATION` and its references; header of
  `B/tools/jitkc_run/spec.py`). `--tensors/--derive/--op` build an ad-hoc spec for a kernel without an operation; such a
  kernel can only be checked with `variant:`/`artifact:`.
- **Reproducers.** `--repro DIR` writes, on failure, the descriptor, the `.jitkc`, the operation file (or run file), `args.json` and
  `repro.sh`. `--repro-always` writes them for every run.

## CTest labels (`B/cmake/JitkcTests.cmake`)

Every `test_<name>.cpp` in jitKC's `B/tests/` and in a kernel family's `tests/` directory is built and registered by
glob (`jitkc_add_kernel_tests`, `B/cmake/JitkcTesting.cmake`) as the `gpu` test `jitkc_test_<name>`, run on the test
kernels or on its family directory. A `// jitkc-ctest:` line in the test source adjusts it (`labels=slow`, `dir=<path>`,
`link=compiler`, `linux-only(<why>)`, or `off (<why>)`); no shared list names the kernel tests. A kernel tree's tests
carry the tree's own label; the kernel tree example (`B/tests/kernel_tree`) uses `kernel_tree`.

| label | what | command |
|---|---|---|
| `nogpu` | everything that needs no GPU | `ctest --test-dir BUILD -L nogpu --output-on-failure` (the gate) |
| `gpu` | GPU tests; each takes the GPU lock (`flock`, plus `RESOURCE_LOCK gpu`) | `ctest --test-dir BUILD -L '^gpu$'` (`-L` is a regex: plain `gpu` also matches `nogpu`). Do **not** wrap ctest itself in `flock`: the tests take the lock |
| `slow` | over ~30 s | `ctest -L nogpu -LE slow` is the quick loop |
| `worker` | the compile-worker suite (`tests/worker`) | `ctest -L worker` |
| `kb` | KB drift checks | also `ninja jitkc_check_kb` |
| `kernel_tree` | the kernel tree example (`tests/kernel_tree`: the package interface and the tree tools, on the test kernels) | `ctest -L kernel_tree` |

### The GPU lock

- **Linux:** `flock JITKC_GPU_LOCK` (default `/tmp/jitkc-gpu.lock`) around each `gpu` test, the same lock every GPU job on
  the machine takes by hand (`flock /tmp/jitkc-gpu.lock <cmd>`). A `JITKC_GPU_LOCK` environment variable replaces the
  default, at configure time and for `jitkc-tools run`: jobs that each own a GPU on a shared node use one lock per job.
- **No `flock(1)` (Windows):** `B/tools/gpu_lock.py JITKC_GPU_LOCK <cmd>` takes the same exclusive lock
  (`fcntl.flock` on POSIX, a byte-range lock on Windows; default `%TEMP%\jitkc-gpu.lock`). It sets `JITKC_GPU_LOCK_HELD`
  for its command, so `jitkc-tools run` under it does not wait for its own lock.
- `jitkc-tools run` takes the lock itself (`B/tools/jitkc_run/lock.py`): `flock(2)` on Linux, the byte-range lock on Windows.

### Windows

Every test is registered on Windows. A test that needs Linux is registered there as a stub that prints
`skipped: Linux-only (<reason>)`, and ctest counts it as skipped, not failed (`jitkc_linux_only_test` in
`B/cmake/JitkcTests.cmake`, or `linux-only(<why>)` on a kernel test's `// jitkc-ctest:` line). Today that is
`jitkc_robust_regressions` and `jitkc_intrinsic_matrix` (the fuzz harness relies on `RLIMIT_AS` and `select()` on
pipes). Two sub-checks inside otherwise portable tests print `SKIP ... Linux-only` instead of running: the
`/proc/locks` ancestor check and `repro.sh` in `jitkc_run_unit`, and the symlinked `jitkc` in `jitkc_check_lang`.
Everything else runs, including the worker suite (`B/tests/worker/test_platform.h`: process spawn, kill,
children and handle inheritance on both platforms). Python tests run with `PYTHONUTF8=1` there.

## Resource budgets, ISA rules and the codegen change report (`B/tools/golden.py`)

`golden.py check BUILD ROOT...` (ctest `jitkc_resource_budgets` for the test kernels, and a kernel tree's own budgets
test for its kernels, `golden.py budgets` in `jitkc_std_budgets` for the std self-tests; all
`nogpu`) does three things: budgets and ISA rules (gates) and a change report (information only). None needs a GPU.

- **What else fails.** A compile is either measured or a decline: the CLI's status `unsupported`, from the
  descriptor's constraints or the generator's `jitkc.require`. Any other failed compile (a worker crash, an internal
  or LLVM error, no JIT) fails, and so do: a kernel x target the recorded statistics show compiling that now
  declines (record an intended change with `golden.py update`); a kernel that compiles on none of its checked
  targets; a run that checks no kernel x target; a `--kernels` name no descriptor has; a compile record without a
  resource key, or a budget on a value it does not have; an ISA listing with no kernel body; and a
  `<kernel>.test.json` that `kb/tools/kernel_policy.py` rejects. With `--vectors`, a `jitkc enumerate` failure and a
  kernel x target whose every checked vector declines fail too. `--exclude <dir name>` skips a negative suite
  (`jitkc_std_budgets` skips `tests/std/negative`).
- **Targets.** The default targets (gfx1151, gfx11-generic, gfx942, gfx950), plus every target a kernel's
  `<kernel>.test.json` names exactly in a budget or rule, so a rule for another target (valu_gemm's gfx1201 rules)
  runs. `--targets` replaces the list.

- **Budgets: the gate.** Budgets are hand-written statements of what a kernel must keep.
  - The default for every kernel × target is `scratch_bytes <= 0`, `vgpr_spill <= 0`, `sgpr_spill_lanes <= 0` and
    `sgpr_spill_memory <= 0` (`B/kb/policy/budgets.json`, which holds only the default).
  - SGPR spills are split by destination. `sgpr_spill_lanes` go to VGPR lanes (`v_writelane`, no memory traffic,
    common in kernels with many wave-uniform arguments). `sgpr_spill_memory` go through scratch. A kernel that
    allows lane spills can still forbid memory spills. The code object counts both together, so in a kernel with
    any scratch all its SGPR spills count as memory spills. A kernel's `sgpr_spill` limit (the total) also bounds
    its lane spills.
  - A kernel that needs other limits lists them in its own `<kernel>.test.json`, beside its descriptor:
    `"budgets": [{"target": "<target or glob>", "limits": {...}, "why": "..."}]`. An entry overrides the default for
    the targets it matches, and must say `why`.
  - Any key under `resources` can carry a limit: `{"vgpr": {"max": 128}}`, `{"occupancy": {"min": 8}}`.
  - `golden.py check` gates the descriptor-default knobs. `golden.py budgets BUILD ROOT --vectors all|sample:N`
    applies the same budgets to the knob vectors `jitkc enumerate` lists per target. The `sample:N` form takes N
    per kernel and target: every value of every knob at least once, then a seeded random fill (`--seed`). Use it
    on a catalog before shipping it, since a spilling vector away from the defaults passes `check`. ctest
    `jitkc_catalog_budgets` runs a sample over the test kernels.
  - `kb/tools/kernel_policy.py` validates the default and every kernel test file under `B/tests` and the kernel
    trees (part of `jitkc_check_kb`), and `golden.py` validates each test file it reads.
  - A budget failure names the kernel, the target, the value, the limit and the toolchain.
  - **SGPR cap guard** (`check`, against the recorded statistics). A kernel x target within `--sgpr-cap-margin`
    (default 8) of the SGPR cap (106) in its recorded or new statistics fails when its `sgpr_spill_lanes` grow, or
    when an innermost loop's lane reads (`readlane`, v_readlane_b32) grow. At the cap the SGPR count cannot move,
    so a change that lengthens SGPR live ranges shows only as lane spills read back in the loops. A kernel whose
    budget allows lane spills is still held to its recorded count. Record an intended growth with `update`.
  - Budgets hold on every supported LLVM (23 and 24). A pinned value is the largest value among them, and its `why`
    gives each LLVM's value. An overrun on a newer LLVM needs a root cause before any limit moves: a legitimate
    allocation change moves the pin with its reason; a codegen regression keeps failing and is reported to LLVM.
- **ISA rules: the gate on instructions.** A rule bounds a count in the kernel's instructions, read from the code
  object's ISA listing (`jitkc compile --emit isa`, a side output of the same compile, `check_isa_listing.py`)
  through `kb/tools/isa_stats.py`, at descriptor-default knobs. Rules live in the kernel's `<kernel>.test.json`:
  ```json
  "isa": [{"target": "gfx9*", "where": "each_loop", "count": "matrix", "min": 4, "why": "..."},
          {"target": "gfx9*", "where": "each_loop", "count": "accvgpr_*", "max": 0, "why": "..."}]
  ```
  - `target`: a name or glob, as for budgets.
  - `where`: `kernel` (default, the whole kernel), `each_loop` (every innermost loop isa_stats finds; none found is a
    failure, so a rule cannot pass because the loop changed shape) or `loop[N]` (the N-th innermost loop).
  - One selector: `count` (an isa_stats counter, or a glob summing several: `matrix`, `lds.load.b64`,
    `s_waitcnt.vmcnt(0)`, `scratch_ops`, `accvgpr_*`, `matrix.dst.agpr`), `mnemonic` (a regex the mnemonic matches
    in full: `ds_read2?_b32`), or `match` (a regex searched in "mnemonic operands": `s_waitcnt .*vmcnt\(0\)`).
  - `min` and/or `max`; presence is `min: 1`, absence `max: 0`. `why` is required.
  - Counters for register files: `matrix.dst.agpr` / `.vgpr`, `matrix.srcc.agpr` / `.vgpr` / `.const`,
    `matrix.srcab.agpr` / `.vgpr` (MFMA and SMFMAC operands) and `accvgpr_read` / `accvgpr_write` / `accvgpr_mov`.
    Counter names differ by generation where the ISA does (gfx12 waits are `s_wait_loadcnt`, not `s_waitcnt`: use
    `match`), so write rules per target glob.
  - A failure names the kernel, target, scope, observed value, rule, `why` and toolchain:
    `ISA gemm_blocks on gfx942: loop[0] .LBB0_2: observed 2, rule each_loop count 'matrix' >= 4 (...) [toolchain ...]`.
  - Write a rule for a property a past change won and a later change could silently lose: the MFMA count per K
    loop, operands kept in AGPRs, no AGPR copies in the hot loop, wide LDS or global loads, no scratch traffic, no
    `vmcnt(0)` wait in a pipelined loop. Not exact instruction counts: an exact count is a snapshot, and
    snapshots are not gates (below). `golden.py budgets --vectors` does not apply ISA rules (other knob vectors
    have other loops).
  - `tests/unit/check_isa_rules.py` (ctest `jitkc_isa_rules`) checks the checker: every selector and scope on a
    hand-written listing, malformed rules refused, and two planted violations through `golden.py` (a rule the ISA
    breaks, and a kernel edit that breaks a real rule).
  - isa_stats finds a loop by its backward branch to an llc `Loop Header` label; a loop whose latch is laid out
    before its header (LLVM does this after some rotations) is not found, and an `each_loop` rule then fails with
    "none to check": make the rule's `where` match the kernel's real loops.
- **Change report: information only.** `B/<kernel dir>/<kernel>.golden.json` (written by `golden.py update BUILD ROOT`,
  which writes nothing when a compile fails) records, for each checked target at descriptor-default knobs:
  - the resources: VGPR/SGPR/AGPR, LDS, scratch, spills, occupancy;
  - the instruction counts (totals, plus each innermost loop) from `jitkc compile --emit isa` and `isa_stats.py`;
  - the unsupported reason, for a target the defaults do not compile for;
  - the toolchain.

  `check` prints every difference per field (`resources.vgpr: 116 -> 120 (+4)`, `loop[0].matrix: 8 -> 6 (-2)`), so a
  reviewer can see what a change did to generated code. A difference in these statistics never fails the check (a
  target that stops compiling does, above): it cannot tell an
  intended change from a regression, and failing on every change produces false alarms that teach people to
  re-record without looking. If a value matters, write it as a budget with a reason.
- **Do not add snapshot gates.** Exact-match checks of compiler output (hashes of IR or ISA, recorded instruction
  counts) are not used as pass/fail tests; ISA rules state bounds someone decided, with a reason. Correctness comes from references, performance from timed runs, and
  "this change does not alter code generation" from an explicit byte-identity comparison that the change asks for.
- **How a silent compiler regression is caught.** A compiler bump once turned an MLA kernel's 0 B of scratch into
  12 B with 2 VGPR spills, and nothing warned. Now:
  - the default budget fails with `BUDGET <kernel> on gfx942: scratch_bytes = 12 exceeds the budget scratch_bytes <= 0
    [toolchain <sdk> (llvm 6c98155189a4)]`;
  - the change report shows `resources.scratch_bytes: 0 -> 12`, `resources.vgpr_spill: 0 -> 2` and the
    instruction-count deltas;
  - the NOTE line names the toolchain change as the likely cause.

## Tolerance-free checks that exist

- `tests/robust/determinism.py`: byte-identical code objects across processes, plus key sensitivity.
- `tests/diagnostics/check_diagnostics.py`: diagnostics.
- `tests/robust/fuzz.py --regressions / --intrinsic-matrix`: every crash input found so far is now diagnosed; intrinsic
  table rows. A worker crash, timeout or start failure is a crash or hang in every mode, never "diagnosed"; a
  regressions run with no input fails; the matrix is compared with `tests/robust/intrinsic_matrix.baseline.json`
  (a cell that compiled and no longer does fails; regenerate it with `--write-baseline` for an intended change).
- `tests/cmake_aot/run.py`: the AOT CMake flow is incremental and byte-identical.
- `kb/tools/jitkc_lds.py --self-test`: the LDS models reproduce their corpora and probe data, and std.lds's cost
  agrees with the tool (`tests/std/selftest/lds_model.jitkc`, compile time, every target).
- `tests/lds_emitted/check_lds_emitted.py`: every LDS access std.lds prices is emitted with that instruction form and
  those per-lane addresses (evaluated from the ISA, no GPU) and prices the same; `--report DESC --target T` prices every
  `ds_*` instruction of any kernel against the lane-contiguous floor of its class.
