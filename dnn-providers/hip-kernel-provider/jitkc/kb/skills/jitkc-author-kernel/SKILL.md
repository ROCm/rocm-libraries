---
name: jitkc-author-kernel
description: Write a new jitkc kernel - a descriptor (.jitkcd.json) with params, knobs, constraints, applicability, launch and fusion hooks, a jkl kernel file (.jitkc), and a GPU correctness test against a CPU reference. Use when asked to add, create or write a jitkc kernel or operation.
---

# Author a jitkc kernel

`B` is the jitkc root, `BUILD` its build dir (`jitkc`, `jitkc_test_*`, `libjitkc.so`).

## Read first

The family's notes, `<tree>/<family>/NOTES.md` (one file for every algorithm in the family): findings,
technique catalogue and journal. Create the file from `kb/templates/NOTES.md` if the family has none
(`kb/policy/notes.md`). Then `kb/language/descriptor.md`, `kb/language/kernel-file.md`, `kb/language/pitfalls.md`; `kb/language/reference.md`
while writing code; `kb/language/c-api.md` for the test; `kb/gpu/<target>.md` for any hardware fact the kernel
depends on; the operation's playbook if one exists (`kb/playbooks/`). The KB is sufficient on its own; existing
test kernels in `B/tests/kernels/` are optional extra examples. jitkc holds no kernel tree: write the kernel in the
kernel tree of the library that ships it (`<tree>/<family>/<algorithm>/`, `B/docs/design.md` "Kernel directory
convention"); `B/tests/kernel_tree/` shows such a tree's build.

## Process

0. **Choose the algorithm on purpose.** From the family's technique catalogue and the family playbook's
   algorithm catalogue (e.g. `kb/playbooks/conv.md`), estimate the candidates' data movement and compute for
   the target shape classes (bytes per output, on-chip traffic per matrix instruction, arithmetic, workspace)
   against the roofline floors and, on power-limited parts, the power-capped ceiling. Record the choice as a
   journal entry in the family's `NOTES.md`: hypothesis, source with citation (KB section, kernel path and
   commit, paper, or "model reasoning" with the argument), the bound it targets, the decision and why.
1. **Pin the operation.** Write down the math, layouts and strides, dtypes (fp32, fp16 and bf16 are all
   expected), which sizes are runtime params and which are baked (`bucket` knobs), index width (i32 needs an
   applicability bound), and what the output must equal (reference semantics, including NaN/inf behavior).
2. **Descriptor** `<tree>/<family>/<algorithm>/<name>.jitkcd.json`:
   - params in kernarg order, pointer types templated on `${dtype}`, `noalias/readonly/writeonly/align` only
     where they are true, `facts` for runtime assumptions, `doc` for every pointer (layout).
   - knobs with small explicit domains and defaults; `role` semantic/bucket/tuning set correctly.
   - constraints: everything knob/target-only (wave-size multiples, LDS budget, WMMA availability).
   - applicability: divisibility and limits per problem.
   - launch: `workgroup` from knobs, `grid` in workgroups (`ceil_div`).
   - fusion hooks on the main input (prologue) and output (epilogue) when the operation is a fusion target.
3. **Kernel file** `<name>.jitkc`: header comment (math, layout, decomposition, lane maps), then code following
   `kernel-file.md`'s layout. Device control flow only via `jitkc.if_`/`jitkc.for_`/`jitkc.while_` (exits: `jitkc.break_`/`jitkc.continue_`); carry values out of bodies with
   `jitkc.var`; comparisons as methods.
4. **Compile and read it** (no GPU):
   ```
   $BUILD/jitkc check  <tree>/<family>/<algorithm>/<name>.jitkcd.json --target gfx1151
   $BUILD/jitkc enumerate <tree>/<family>/<algorithm>/<name>.jitkcd.json --target gfx1151 --limit 5
   $BUILD/jitkc compile <tree>/<family>/<algorithm>/<name>.jitkcd.json --target gfx1151 --emit bir,isa -o /tmp/jitkc-<you>-k
   python3 B/kb/tools/isa_stats.py /tmp/jitkc-<you>-k.s --text
   ```
   Check: no spills, expected load/store widths, expected WMMA count, sane VGPRs. The resource budget default is
   no scratch and no spills (`kb/policy/budgets.json`); a kernel that legitimately needs more records its limits
   per target, with a `why`, in `<name>.test.json` beside the descriptor ("budgets"), never in a shared file. A
   property of the instructions the kernel relies on (wide loads, the MFMA / WMMA count per K loop, no scratch
   traffic) becomes an ISA rule in the same file ("isa"; `kb/policy/testing.md`). Compile every dtype and the
   knob extremes (`--knob`), plus `--target gfx11-generic` (and gfx942/gfx950 when the kernel claims CDNA).
5. **Test** `<tree>/<family>/tests/test_<name>.cpp` (call sequence and the reusable harness `tests/common/rowwise_test_util.h`:
   `kb/language/c-api.md`; `tests/kernel_tree/tests/test_rownorm.cpp` is a complete example): load the descriptor through the C API,
   compile per case, `jitkcArtifactCheckArgs`, pack kernargs, `jitkcArtifactLaunchDims`, `hipModuleLaunchKernel`,
   compare to a CPU reference in double. Cases:
   - every dtype; several knob vectors including the defaults and extremes;
   - shapes with tails / partial tiles and the smallest legal shape; distinct non-zero random data per tensor
     (swapped bindings must fail); output buffer pre-filled with 0xff to catch unwritten elements;
   - a fused case if the kernel has hooks, with `f(0) != 0` where padding exists;
   - one applicability rejection (a shape that must be refused) and one fact rejection;
   - optional timing on one larger shape under the GPU lock (hipEvent, warmup excluded).
   Tolerance: the default table `kb/policy/tolerances.md` (metric `|got - ref| / max(1, |ref|)`, one row per op
   class, output dtype and accumulation; C++ `jitkc_test::policy::tolerance(descriptor, class, dtype, n)` in
   `tests/common/error_budget.h`, Python `tools/jitkc_run/oracle.py`). A kernel whose derivation differs from the
   default gives its own row, with the derivation in `why`, in `<name>.test.json` beside the descriptor ("tolerances");
   the shared table is not edited for one kernel. Never tune a tolerance to pass.
   Before writing the C++ test, run the kernel once with `B/tools/jitkc-tools run` (no harness; `kb/policy/testing.md`).
   The kernel tree picks up `<family>/tests/test_<name>.cpp` by glob (`jitkc_add_kernel_tests`) and registers it as a
   `gpu` ctest run on the family directory (a `// jitkc-ctest:` line in the source adds labels such as `slow`, or other
   arguments: `kb/language/c-api.md`). Name the operation in the descriptor (`op`, binding the params to its
   roles) and give each pointer param a `tensor` (`kb/language/descriptor.md`); add the operation to `B/ops/` if the
   library lacks it (format: header of `B/tools/jitkc_run/ops.py`). Then
   `nice -n 10 ninja -C $BUILD -j1 jitkc_test_<name>`. Give the test an env-driven timing mode (sizes, knob JSON) so the
   optimize skill can reuse it as the timing harness.
6. **Run**: `flock /tmp/jitkc-gpu.lock $BUILD/jitkc_test_<name> <tree> gfx1151` (small correctness runs < 2 s may skip the lock).
7. If the language blocked you, prefer a small additive `jitkc.*` function in `src/front/jkl_front.cpp` (then update
   `kb/language/reference.md` and run `python3 B/kb/tools/check_reference.py`); one-off instructions go through
   `jitkc.intrinsic`.

8. **Update the notes.** Add the kernel to the family's members, its row (or status) to **Techniques and
   algorithms**, complete the journal entry with what was measured, list the KB pages used and the gaps hit,
   and promote any finding that holds beyond this kernel (`kb/policy/notes.md`). Shape classes only, never
   customer shapes.

## Stop conditions

- Done: every case passes for every dtype, `jitkc check` rejects what constraints should, applicability rejects
  the illegal shape, ISA has no spills, the family's `NOTES.md` is updated, `python3 B/kb/tools/check_kb.py`
  passes, files committed.
- Stop and report: the operation needs a language feature that is not a small additive change; correctness
  differs from the reference by more than the derived tolerance after checking lane maps, tails and barriers
  (write the failing case and the ISA summary in the report).
