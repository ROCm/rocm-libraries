---
name: jitkc-optimize-kernel
description: Make a jitkc kernel faster in bounded, recorded rounds - read the family's NOTES.md first, oracle first, an admission gate against an absolute target (roofline and, where power binds, the power-capped ceiling), a journal entry with a cited source before each edit, compiler evidence (ISA diff, resources) before GPU time, short locked timing runs, an explicit stop reason, and findings promoted at the end. Use for "optimize", "speed up", "beat <baseline>" or tuning a jitkc kernel.
---

# Optimize a jitkc kernel

The why behind each step is `kb/playbooks/optimization-loop.md`. Read it once, then the playbook for the
operation (`kb/playbooks/gemm-wmma.md`, `attention.md`, `conv.md`, `rowwise.md`; attention has a CDNA and an
RDNA section) and `kb/gpu/<target>.md` (on gfx942/gfx950 also `kb/gpu/cdna-common.md`).
`B` = jitkc root, `BUILD` = build dir, `W` = a scratch dir `/tmp/jitkc-<you>-opt`.

## Before round 1 (no edits yet)

0. **Read what the family knows.** `B/kernels/<family>/NOTES.md`, one file for every algorithm in the
   family (`kb/policy/notes.md`; create from `kb/templates/NOTES.md` if
   missing). Note the findings and dropped hypotheses that apply; do not repeat a dropped one without new
   evidence against its premise. Use the technique catalogue to see which algorithms the family has.
1. **Correctness gate exists**: the kernel's `jitkc_test_*` passes on the target. If not, use `jitkc-author-kernel` first.
2. **Shapes**: 2-4 production shapes plus one discriminating shape (large enough to leave the 32 MB cache for
   memory-bound ops; random data for compute-bound ones).
3. **Oracle**: the best available baseline (vendor library, a hand HIP kernel compiled with
   `hipcc -O3 --offload-arch=gfx1151 --genco`, or the reference kernel being ported). Time it on the same shapes
   with the same method, under `flock /tmp/jitkc-gpu.lock`; disassemble it when you have its source or code object
   (a PyTorch op: run it with a Python that has ROCm PyTorch, `$JITKC_TORCH_PY`; no ISA needed). For conv use
   `B/kernels/tools/bench_vs_torch.py conv`: it launches the jitkc code object and the torch op in one process on one
   stream, same tensors, burn-in, alternating order, and reports medians, mins and per-round paired ratios
   (it also drops rounds during which another process held the GPU). Two traps it handles: the first side
   timed after an idle period (e.g. after waiting for the lock) runs on boost clocks the others never see, and
   PyTorch hands channels_last convs to MIOpen as NHWC only with `PYTORCH_MIOPEN_SUGGEST_NHWC=1` (otherwise
   it converts to NCHW). Record with
   `python3 B/kb/tools/perf_record.py add $W/perf.jsonl --verdict baseline ...`.
4. **Bounds**: roofline floors (`bytes / sustained bandwidth`, `flops / sustained matrix rate`; gfx1151:
   216 GB/s, ~40 TFLOP/s f16 WMMA). On a power-limited CDNA part also the power-capped ceiling, and sample power
   and gfx clock during the timed run (`kb/gpu/cdna-profiling.md`, `kb/gpu/<target>.md` "Power and clocks").
   Write the absolute target and the gap to whichever ceiling binds.
5. **Step 0 sweep**: `jitkc enumerate` the existing knobs and time a bounded subset (≤ 20 s GPU per locked run).
   Record the best as the starting point.
6. **Baseline ISA**: `jitkc compile ... --emit isa -o $W/base`; `isa_stats.py $W/base.s --text`. Note per inner loop:
   matrix ops, LDS and global loads by width, waits, barriers, VALU; and VGPR, spills, LDS, occupancy.
7. **Classify the bound** (`kb/playbooks/optimization-loop.md` §9): static and ablations on gfx11; on CDNA also
   counter ratios per MFMA (L2 read requests, LDS instructions, VALU/SALU per MFMA, MFMA busy, waits, bank
   conflicts, L2 hit rate) from a run separate from timing. To find which jkl line a hot or stalled instruction
   came from, trace a build with line tables (`--debug-lines` or `JITKC_DEBUG_LINES=1`; the code is identical to
   the shipped one): `kb/skills/jitkc-inspect` §4-5.

## Each round (at most ~6 rounds before re-planning)

1. **Journal entry, first half** (in the family's or algorithm's `NOTES.md`, format `kb/policy/notes.md`):
   hypothesis, source with a traceable citation (KB section, kernel path and commit, paper with authors, title,
   venue, year, DOI/arXiv and section, or "model reasoning" with the argument), the bound with its numbers,
   scope as a shape class, the before evidence. Keep the full candidate record (expected ISA/resource delta,
   correctness cases, keep/stop thresholds) in `$W/rounds.md` as well.
2. **Edit** the `.jitkc` (or add a knob to the descriptor so the old path stays selectable).
3. **Compiler gate**: `jitkc compile ... --emit isa -o $W/cand`; `isa_stats.py --diff $W/base.s $W/cand.s --text`.
   If the expected delta is missing, do not time it: fix the source or write a compiler packet.
4. **Correctness**: run the kernel's test (all dtypes, tails, fused case).
5. **Pilot timing**: base and candidate interleaved in one locked run, same shapes. Record both with
   `perf_record.py add ... --hypothesis "..." --verdict keep|revert`.
6. **Decide**: keep only if it beats base by more than noise (~5% here, or repeat to confirm) on the target
   shapes and regresses no other shape. A loss is still recorded with what it falsified.
7. **Journal entry, second half**: after, decision (keep / drop / park) with the mechanism confirmed or
   falsified, follow-ups, KB pages used and gaps hit.
8. Commit kept rounds with the numbers in the message, and the journal with them. When the win rests on an ISA
   property (operands in AGPRs, no copies or `vmcnt(0)` in the hot loop, N MFMAs per loop, wide loads), add an ISA
   rule for it to the kernel's `<kernel>.test.json` (`kb/policy/testing.md`) so a later change cannot lose it
   silently; check it with `golden.py check BUILD ROOT --kernels <name>`.

## Stop conditions (write the reason and numbers in the report)

- Target met (≥ oracle, or ≥ the agreed roofline fraction).
- At the roof: ≥ 90% of sustained bandwidth, or a load-free/constant-input proxy shows the rest is issue/power.
- Three structurally different designs for the current bottleneck each within noise.
- An unexplained large gap (> 2x behind the oracle) after Step 0: stop tuning, write the structural analysis
  (oracle reuse policy vs ours) and propose the redesign instead.
- Knobs no longer move the time but the gap to the binding ceiling is large: change the algorithm
  (`kb/playbooks/optimization-loop.md` §13). Estimate each candidate's data movement and compute from the
  family's technique catalogue before building one; prefer structurally different candidates over neighbours.
- A language/compiler blocker: write the packet (minimal kernel, command, expected vs observed, ISA) and stop.
- Budget: never exceed the GPU lock rules; no sweeps of hundreds of shapes.
- The lock is shared: a locked run may wait minutes behind other agents. Start timing runs in the background and
  wait for completion instead of hitting a foreground timeout; never drop the lock to save time.

## Before handing off

- Every round has a completed journal entry; open hypotheses are left `open` with what was measured.
- Update the family's **Findings** and **Techniques and algorithms** sections with what is now known, with
  citations to the journal entries.
- Promote findings that hold more widely (algorithm → family → `kb/playbooks/` → `kb/gpu/<target>.md` with an
  evidence label) and move reusable code to `B/std/`; leave a pointer where a finding moved from.
- Check for customer shapes (use shape classes), machine-local paths and internal study numbers; run
  `python3 B/kb/tools/check_kb.py`.

## Report

Per shape: jitkc time and TFLOP/s or GB/s, oracle time, speedup (oracle time / jitkc time), % of
roofline, method; the kept changes with their mechanism; rejected ideas with numbers; the ISA summary of base and
final; remaining gap and its stop reason; the journal entries written, findings promoted, KB pages used and KB
gaps hit.
