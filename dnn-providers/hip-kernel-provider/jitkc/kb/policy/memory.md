# Memory caps: a hit is a defect to root-cause

Every jitKC process that runs compiler work has a memory cap, so no kernel, descriptor or knob vector can take
the host down:

| Process | Cap | Change it | At the cap |
|---|---|---|---|
| `jitkc-worker` (every compile: front end, BIR, LLVM, comgr link) | 4 GiB (Linux: address space, `RLIMIT_AS`; Windows: private commit, Job Object) | `JITKC_WORKER_MEMORY_MB`, `jitkcContextOptions_t::workerMemoryCapBytes` | the compile fails with `JITKC_FAILURE_MEMORY`; the diagnostic names the phase, the worker's peak RSS and the size the cap measures, and the kernel, target and knob vector |
| `jitkc` (the CLI: descriptor work, `enumerate`, `hipdnn` catalogs, and `bir`, which runs the front end in its own process) | 16 GiB (Linux: address space, soft `RLIMIT_AS`; Windows: private commit, a Job Object) | `--memory-cap-mb N`, `JITKC_MEMORY_CAP_MB=N` (0: none) | the run prints one JSON result, `{"ok": false, "stage": "memory", "memory": {"phase", "cap_mib", "peak_rss_mib", "size_mib", "size_measure", "command", "descriptor", "target", "knobs"}}` (`size_measure`: `address space` or `private commit`), and exits with code 86. A cap the OS refuses (a runner that forbids nested Job Objects) is a warning on stderr; the run continues uncapped |
| a C API host (hipDNN's kernel provider) | none from jitKC: a library does not cap its application | | every compile runs in the worker, under its cap; the host itself only parses descriptors and kernel files, resolves modules, evaluates descriptor expressions and packs arguments |

Two bounds stop work before memory grows, with diagnostics of their own:

| Bound | Default | Change it | At the bound |
|---|---|---|---|
| Knob-space walk (`jitkc enumerate`, `jitkc hipdnn`): visited nodes | 2^25 | `--walk-budget N`, `JITKC_KNOB_WALK_BUDGET=N` (0: none) | `{"stage": "knob space", "visited", "space"}`, naming the descriptor and target(s). The walk materialises nothing: it prunes on constraints and catalog entries and streams the valid vectors |
| Input sizes (C API and CLI) | descriptor, kernel file, module 4 MiB; modules 64 MiB and 1,024; fusion request, knob JSON 1 MiB; hipdnn catalog file 64 MiB | `JITKC_INPUT_LIMITS`, `--input-limits` | `input limit: <input> is N bytes, more than the limit of M on <kind>`; C API failure class `JITKC_FAILURE_INPUT_LIMIT` |
| JSON nesting (C API and CLI): descriptor, fusion request, artifact metadata, knob and problem JSON, module digest lists, catalogs | 64 levels of objects and arrays | fixed | `<input>: <what> nests deeper than 64 levels`, before the JSON is parsed |

**Overrides are bounded and trusted only outside secure execution.** `JITKC_WORKER_MEMORY_MB` takes at most
1,048,576 (1 TiB), `JITKC_WORKER_DEADLINE_MS` at most 86,400,000 (a day) and `JITKC_WORKER_POOL` at most 64; a
larger value is the maximum, a malformed one is ignored. `JITKC_INPUT_LIMITS` takes at most 4 GiB for a size and
65,536 for `module_count`; a larger value is a diagnostic and the defaults stay. In secure execution (a
set-user-ID or set-group-ID process, or one that gained capabilities) none of these variables is read: the
defaults apply.

**Sanitizer builds set no memory cap.** A build with AddressSanitizer, MemorySanitizer or ThreadSanitizer
(`-fsanitize=...`, or the `ADDRESS_SANITIZER` definition of an ASan build of the kernel provider) applies neither
the worker's cap nor the CLI's (`src/core/sanitizers.h`): the sanitizer maps terabytes of shadow address space,
which `RLIMIT_AS` counts, so a cap would stop the worker from starting or make its first compile fail. The
deadline still applies, and the knob-walk budget and input limits are unchanged. A cap hit cannot be reproduced in
such a build; use a regular one.

A walk budget hit is the same kind of defect as a cap hit: a constraint that only decides late, a catalog entry
that leaves knobs unnamed (it spans their whole domains), or a knob that multiplies the space for nothing.

**Linux and Windows differ.** Linux caps virtual address space, Windows private commit, so a compile near a
cap can pass on one and fail on the other. On Windows the CLI's Job Object also holds the workers it starts, so a
worker's cap there is the smaller of the two (it shows only with `--memory-cap-mb` below the worker's 4 GiB). The
worker reports an out-of-memory by throwing `std::bad_alloc` from its new-handler; on Windows that throw crosses
LLVM (`LLVM-C.dll`) and comgr frames, which is not yet tested (the memory-cap test is Linux-only).

The phases a diagnostic names: `load descriptor and kernel file`, `check`, `enumerate`, `key`, `hipdnn
(descriptor files, catalog)`, `compile (code generation runs in jitkc-worker)` in the CLI; `resolve (knobs, modules,
fusion request, key)`, `front end (kernel code builds BIR)`, `BIR verify and checks`, `LLVM IR emission`, `LLVM
verify and bitcode round trip`, `LLVM optimization (O3)`, `LLVM code generation`,
`comgr link`, `code object metadata` in the worker (the front end and BIR phases also in `jitkc bir`).

## Policy

A cap is a fuse, not a budget. **Hitting one is a defect** in jitKC, in a std module or in the kernel, never an
expected outcome: raising the cap or skipping the knob vector is not a fix. Every hit gets a root cause and a fix,
recorded in the family's `NOTES.md` journal (kernel or std cause) or in the commit that fixes jitKC.

## Root-cause steps

1. **Take the request from the diagnostic**: descriptor, target, knob vector, phase, peak RSS. A worker hit also
   says `compiling kernel <name> for <target> with knobs <json>`.
2. **Reproduce it where a large allocation cannot hurt anything**: a Slurm job with a memory limit of its own
   (never a laptop or a shared workstation), the same descriptor, target and knobs, under the cap
   (`jitkc compile ... --memory-cap-mb N`, `JITKC_WORKER_MEMORY_MB=N`). Record the peak RSS of the `jitkc` process
   and of its worker separately.
3. **Find the phase that grows**: the diagnostic's phase; then shrink the input (lower an unroll knob, a smaller
   target-independent case) and watch where the growth starts: `jitkc bir` (front end only, `--locations` names the
   kernel lines that built each op), `JITKC_PHASE_TIMES=1` (per-phase times and the BIR op count),
   `--emit llvm` / `JITKC_LLVM_PREOPT=1` (the LLVM module before and after O3).
4. **Fix the cause**, by what it is:
   - an unroll or a jkl loop that builds far more BIR than intended: fix the kernel or module, and add a
     descriptor constraint that keeps `enumerate` from proposing the vector;
   - an enumeration or catalog explosion (a knob space scanned point by point): bound it in the tool (a limit, a
     constraint the tool can apply per knob) and say so in the diagnostic;
   - an LLVM pass that grows on a pattern jitKC emits: change what jitKC emits, or turn the pass off for that
     pattern, with a test that compiles the pattern under a small cap;
   - a host-side structure that grows with the input: give it a size limit with its own diagnostic.
   Where no cause can be removed, replace the cap hit with a **precise budget and diagnostic** at the point that
   grows (as the BIR op cap and the jkl memory budget do), so the next hit names the cause instead of a phase.
5. **Add a regression**: the reproducer as a test (a negative compile that must fail with the new diagnostic, or a
   compile that must stay under a stated peak RSS).
