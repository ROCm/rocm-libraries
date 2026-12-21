# The optimization loop

The doctrine is adapted from Loom's agent-driven kernel development workflow. The loop skeleton, bottleneck
classification and failure modes come from the rocKE optimization runbook
(`platform/dsl_docs/optimization/optimization_runbook.md` in rocKE; rocKE paths are relative to
`dnn-providers/hip-kernel-provider/rocke/` in the public ROCm/rocm-libraries repository). The method holds for any GPU kernel
compiler; the commands for jitKC are in the boxes headed "How to do it with jitkc". The skill
`skills/jitkc-optimize-kernel` is the step-by-step procedure; this page explains why.
The human-level description of the same process, including how expertise in a family is built over time, is
`B/docs/optimization-process.md`.

## Start from what the family already knows

Before §1, read the family's `NOTES.md` (`<tree>/<family>/NOTES.md`, one file for every algorithm in the
family; `policy/notes.md`). Its findings, technique catalogue and journal
say what was tried, what bound it, and what was dropped and why. Do not re-test a dropped hypothesis without
new evidence that changes its premise. Every round of this loop writes a journal entry there (§14).

## 1. Three kinds of evidence, never interchangeable

| Evidence | Question | jitKC producers | Does not prove |
|---|---|---|---|
| Numerical | Does it compute the operation? | the kernel's `jitkc_test_*` against a CPU reference; fused cases; tail and padding shapes | speed |
| Compiler | What was built? | `jitkc compile --emit bir,llvm,isa`, the `resources` block, `kb/tools/isa_stats.py` (also `--diff`) | latency, bandwidth, overlap |
| Physical | What did the GPU do? | hipEvent timing in the test harness under `flock /tmp/jitkc-gpu.lock`, interleaved against the baseline | correctness or intent |

A green test does not make a kernel fast. Fewer VGPRs do not make it faster: on gfx1151, `gemm_wmma_lds`
with `pad=0` uses 23 fewer VGPRs and runs at occupancy 8 instead of 6, and is 31% slower (LDS bank conflicts;
`kb/gpu/gfx1151.md`). A short time does not make it correct.

## 2. Prerequisites: an oracle before any tuning

Before the first performance edit, record all three:

1. **The oracle's instruction mix.** Disassemble the reference implementation on the same target: WMMA/MFMA
   count per loop, load widths, waits, barriers, VGPRs, LDS. For a HIP baseline:
   `hipcc -O3 --offload-arch=gfx1151 --genco -save-temps ref.hip`, then `isa_stats.py ref-*.s`.
2. **The oracle's time on this machine**, same shape, same dtype, same timing method, under the lock.
   A published number names a target; it does not replace this measurement.
3. **The data-reuse policy**: tile shape, what is staged in LDS, how many times each operand is read from
   memory, traversal order. A naive reference defines truth, not an architecture worth tuning.

Missing any of these keeps the work in baseline reproduction.

## 3. Bound the regime, then admit the work

- Compute the roofline floors for the exact shape: `bytes / sustained bandwidth` and
  `flops / sustained matrix rate`, using measured sustained rates, not peaks (gfx1151: 216 GB/s above ~64 MB
  working set and ~40 TFLOP/s for f16 WMMA on random data, not the 59 TFLOP/s peak; `gpu/<target>.md`).
- **Add the power-capped compute ceiling** on parts that run matrix-heavy kernels at their power limit. The
  classic roofline assumes the maximum clock; a power-limited part runs below it, and how far below depends on
  the kernel's energy per operation. Measure the ceiling once per device and dtype with a register-only matrix
  loop and record its rate and clock (`gpu/cdna-profiling.md`, "Power and clock"). On MI300A (gfx942) a
  register-only bf16 MFMA loop holds ~1.71 GHz at the 550 W cap while matrix-heavy convolution kernels hold
  ~1.35 GHz (`gpu/gfx942.md`, "Power and clocks"). Report the gap to this ceiling as well as to the nominal peak:
  a kernel at 95% of "peak at its own clock" can still be far from the ceiling because its data movement
  costs clock.
- Cheap proxies classify the regime before any tile search: a variant whose loads are replaced by constants
  (load-free), one where every workgroup loads the same tile (cache-resident), one without the epilogue.
  Keep the proxies out of the shipped kernel (a scratch copy). Check in the ISA that the proxy kept the
  mechanism it claims to isolate: the compiler deletes dead loads and hoists loop-invariant ones (a
  cache-resident proxy that loads tile 0 every step lost all its in-loop loads until the offset was made
  opaque, e.g. `t * BK * (K / 1048576)`, which is 0 at run time).
- **Admission gate.** State the absolute target (oracle time, or roofline fraction), the current gap, the
  share of time the proposed change can touch, and the most it can recover. Repeated 1-2% gains do not pass.
  An unexplained large gap (say 3x behind the oracle) stops local tuning: go back to the algorithm,
  reuse policy and schedule (§13).

> **How to do it with jitKC.** The proxy pattern is a `probe` knob. To add one, copy the kernel's directory to
> `/tmp`, add a `probe` knob to the copy's descriptor and branch on it in the copy's `.jitkc`; time the copy next to
> the original with `jitkc-tools run --time`, or for a convolution with the conv timing harness against PyTorch,
> naming the copy as a candidate.

## 4. Step 0: sweep what already exists

Before redesigning, sweep the kernel's existing tuning knobs on the target shapes: enumerate the valid space
and time a bounded subset. Gaps that looked structural have turned out to be one wrong knob (wave count, tile
size). Re-sweep after every structural change: optima move when other levers change (gfx1151 fused conv: going
from 4 to 16 waves was +24% only after other changes). Source: rocKE `platform/dsl_docs/optimization/optimization_runbook.md`, Step 0; the gfx1151
example is rocKE `library/builders/gfx1151/deep_conv_fusion/CASE-STUDY-optimizations.md` §F.

### Knob economy

A knob space built one factor at a time, each knob kept because it won somewhere, inflates the knob count and
the search. Most knobs turn out dead, some are rules in disguise, and a few matter only jointly.

- **Ablate jointly.** Pin each knob to one value over the whole measured corpus and record the oracle regret,
  then pin knobs cumulatively. A knob is dead only if the cumulative pin stays within the noise budget.
- **Pin dead knobs** to their best value and drop them from the space (keep the code path while it is useful
  as an experiment).
- **Derive shape-determined values in the planner.** When a shallow rule on problem features (head size,
  batch × KV heads per CU, query length) reproduces a knob's best value, compute it instead of searching it.
- **Recast correlated flags as one preset knob.** Flags that only win in specific combinations become one
  knob whose values are the combinations.
- Evidence, ported attention engines on gfx950 (one arch, 54-62 problems each): the dense prefill engine had
  4 of 19 knobs that changed the best time; pinning the other 15 cost 0.2% geomean. On the split-KV decode
  engine the segment count is a rule on log2(batch × KV heads) (regret 0.7% geomean). On the paged prefill
  engine 15 path flags could be pinned for 2% geomean, but tile size, waves per EU and warp count, each
  showing no regret alone, raised the geomean regret to 19% (tile and waves) and 27% (all three) once pinned
  together. On gfx1151 prefill the
  K/V pad amounts and the lazy-rescale switch were dead.

> **How to do it with jitKC.** `jitkc enumerate` gives the valid space; time a bounded subset within the
> 20 s GPU budget per locked run. Pinned knobs become descriptor defaults; derived values move into the
> engine's planner; a preset knob is one enumerated knob in the descriptor.

## 5. Write the candidate record before editing

```
Shape / dtype / target:   the production shape(s) and the discriminating one
Oracle:                   artifact or source, its ISA summary, its time under the lock
Target and gap:           absolute target, current time, gap
Opportunity bound:        the share this change can touch and the most it can recover
Change:                   one causal hypothesis (one edit or one coupled bundle)
Source:                   where the idea came from (KB section, kernel path+commit, paper, or model reasoning)
Bound:                    the bound it targets, with the numbers (§3, §9)
Mechanism:                what physically improves (fewer conflicts, overlap, fewer waits...)
Compiler consequence:     the ISA / resource delta that must appear first (isa_stats --diff)
Correctness gates:        test cases incl. tails, padding, fused
Success and stop:         thresholds fixed before measuring
```

"Try another tile size" is not a hypothesis until it names the mechanism the tile changes. A coupled bundle
(e.g. more waves *and* a new fragment ownership) counts as one hypothesis; test the declared bundle plus the
ablations that expose interactions.

## 6. Ask the compiler before the GPU

Compile base and candidate to assembly and diff the per-loop instruction histogram. If the expected delta
(fewer `s_waitcnt vmcnt(0)` in the loop, matrix instructions per loop, no spills, wider loads) is absent, the
candidate goes back to source, or becomes a minimal compiler reproducer. Timing cannot make a missing
mechanism appear: a change that does not move the per-iteration ISA almost certainly changed nothing (one
attention variant timed "within noise" had a byte-identical hot loop). Check spills, scratch and the
compiler's occupancy line every time.

> **How to do it with jitKC.**
> ```
> jitkc compile D.jitkcd.json --target gfx1151 --knob ... --emit isa -o base
> jitkc compile D.jitkcd.json --target gfx1151 --knob ... --emit isa -o cand
> python3 kb/tools/isa_stats.py --diff base.s cand.s --text
> ```
> Spills and scratch are `resources.vgpr_spill` and `scratch_bytes`; occupancy is the `; Occupancy:` line.

## 7. Earn the GPU measurement

- One short pilot at a shape that exercises the changed code: one GPU job at a time, warmup launches excluded,
  device-event timing around N back-to-back launches.
- **Paired rounds.** Compare interleaved: baseline, candidate, baseline in one process, several rounds; report
  the median paired ratio and its spread (a 95% interval when the claim is small). Absolute times do not carry
  across sessions.
  - gfx1151 (laptop APU): clocks follow recent load and CPU activity; differences under ~5% are noise unless
    repeated (`gpu/gfx1151.md`).
  - CDNA: MI355X under automatic clock control swings ±25-30% between sessions; only same-session paired
    ratios count (`gpu/gfx950.md`). Under a power cap, sample power and clock too (`gpu/cdna-profiling.md`).
- Random data for compute-bound kernels (power-limited parts run constant inputs faster). Working sets above
  the last-level cache for bandwidth claims. Memory-bound kernels that read a large cache in production
  (paged attention, embeddings) are timed with a cold, production-size buffer, not a small cache-resident one.
- **The full cohort before keeping a change.** A change that wins on a 4-8-shape smoke set can regress on the
  production-shape distribution; the decision is made on the whole cohort.
- **Pin and record the compiler.** Register counts, spills, occupancy and scheduling-hint effects change
  between LLVM versions: an apparent 256-VGPR wall and a +35% scheduling-fence win on one attention kernel
  were both artifacts of an older LLVM. Record the compiler build with every measurement, re-measure kept
  levers after a compiler update, and do not compare numbers across builds.
- Record every measurement: kernel, knobs, shape, time, TFLOP/s or GB/s, baseline, method, compiler,
  hypothesis, verdict. Speedup = baseline time / candidate time.

> **How to do it with jitKC.** Time under `flock /tmp/jitkc-gpu.lock`, at most ~20 s of GPU time per run,
> with the `jitkc_test_*` pattern or `B/tools/jitkc-tools run --time`. Record with `kb/tools/perf_record.py add`.

## 8. Reject attractive non-evidence

| Observation | Why it does not decide |
|---|---|
| Each round improves our baseline by 1-2% | the absolute oracle gap decides whether the shape merits tuning |
| Fewer VGPRs / higher occupancy | occupancy is a constraint; latency hiding may have dropped with pressure |
| The ISA is shorter | waits, dependencies and cache behavior decide whether the removed instructions mattered |
| The kernel has WMMA instructions | WMMA present ≠ matrix-bound; count WMMA per loop vs everything else |
| One lane loads wider | neighboring lanes may now touch distant addresses (coalescing lost) |
| Small shape is fast | a cache-resident or launch-bound shape says nothing about the production regime |
| One member of a coupled change lost | the bundle may be needed together; test the bundle and ablations |
| Fewer launches after fusion | pressure, barriers and lost overlap decide the complete span |
| The LDS bank-conflict rate rose | the counter is conflicts per LDS-active cycle: removing LDS instructions raises the rate while conflict cycles fall (`gpu/cdna-common.md`) |
| A smoke set of a few shapes improved | shape-dependent variance; only the full cohort decides (§7) |

## 9. Classify the bottleneck

Source: rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §3.1a, bottleneck decision tree. Low occupancy short-circuits the tree: check it
before reading LDS or bandwidth counters.

### gfx11 (no hardware counters in this workflow)

Static first (compiler evidence), then ablation timing:

1. **Spills or scratch**: fix first.
2. **Occupancy < 4 waves/SIMD** with long-latency loads and nothing independent to issue: latency-bound.
3. **Bandwidth-bound**: time near `bytes / sustained bandwidth` (216 GB/s); a load-free proxy is much faster.
4. **Matrix/VALU-bound**: load-free proxy ≈ full kernel; count VALU per WMMA (on gfx11 they share the SIMD).
5. **LDS-bound**: many `ds_load` per WMMA, bank conflicts (check strides against the 128-byte period),
   barriers with nothing to overlap.
6. **Launch-bound**: kernel time under ~10 µs; batch work per workgroup or fuse.

### CDNA (gfx90a, gfx942, gfx950): counters, power and clock

Static checks 1 and 2 above still come first. Then collect counters in a run separate from timing and turn them
into ratios per MFMA (`gpu/cdna-profiling.md`): L2 (TCP→TCC) read requests per MFMA, LDS instructions per
MFMA, VALU and SALU per MFMA, MFMA busy %, wait cycles, LDS bank-conflict cycles, L2 hit rate, HBM bytes.
Sample power and gfx clock during the timed run. Compare each ratio with what the tiling predicts.

| Evidence | Bound |
|---|---|
| HBM bytes / time near sustained bandwidth | memory-bandwidth |
| power at the limit, clock well below max, MFMA busy high for that clock | **power-capped**: the lever is energy per useful operation, i.e. L2 requests and LDS instructions per MFMA |
| power below the limit, clock near max, MFMA busy high | compute (instruction mix, atom choice) |
| wait cycles high, MFMA busy low, low occupancy | latency |
| bank-conflict cycles high, LDS per MFMA above the model | LDS |
| short kernel, grid below the CU count | launch |

A power-capped kernel does not get faster from issue-side tuning alone: removing VALU or reordering the loop helps
only through the energy it saves. Count what each MFMA costs in on-chip traffic and reduce that.

For stall location, an instruction-level thread trace attributes issue stalls to individual barriers and waits
(trace a `--debug-lines` build to see the jkl line of each: `kb/skills/jitkc-inspect` §5);
compare traced stall cycles between base and candidate (one gfx942 attention change cut barrier and wait
stalls 21% for a 15-18% speedup).

### ISA and counter signatures

Approximate patterns from the attention pass in rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §17.4; calibrate thresholds per
family.

| Signature | Reads as | Lever |
|---|---|---|
| MFMA busy low, VALU busy dominant, LDS bank conflicts above ~5% of LDS cycles, memory stalls < 1% | throttled by VALU/LDS plumbing, not HBM | LDS layout, register residency; not launch knobs |
| `ds_write` per outer iteration ≈ tile bytes / threads, barrier in the inner loop | an intermediate tile round-trips through LDS | keep the intermediate in registers |
| AGPR↔VGPR moves per MFMA elevated, `ds_swizzle`/`ds_bpermute` in the inner loop | the matrix atom's output layout does not match the next atom's operand layout | an atom or ownership whose output feeds the next operand directly |
| L2 misses the only outlier, compute and occupancy counters unremarkable | traffic-bound; scheduling levers will not move wall clock | cut re-reads (shared-operand folding, work order) |
| `s_waitcnt lgkmcnt(N)` counting down to 0 with one wait per MFMA or two | the k step's LDS fragment reads are issued interleaved with the MFMAs that consume them; the compiler places one wait per first use, in issue order | issue a k step's fragment reads as a group before its MFMAs (order the jkl code that way, or group them with `std.sched`) |
| one `s_waitcnt vmcnt(0)` after almost every load in an unrolled loop | serialized loads | change the trip count or keep the loop rolled |
| `s_and_saveexec` / `s_cbranch_execz` around each global load, with `s_waitcnt vmcnt(0)` inside the arm | a per-lane `jitkc.if_` returns a loaded value that its arm also post-processes (select, permute, convert): a value returned from an arm is complete at the join, so each load finishes before the next group issues (four loads under one per-lane condition: four serial round trips; VERIFIED(compiler, gfx942)) | issue every load unconditionally with a clamped offset (`buffer.masked(off, ok)` from `std.buffer`: an out-of-range offset reads 0) and apply the mask where the value is consumed (LDS store, epilogue) |
| a bandwidth-bound kernel whose operands are read once, at sizes well past the last-level cache | cache pollution may cost a little | std.buffer `policy = "stream"` on those loads / stores only, measured: a copy kernel gained 1.13x on gfx942 at 1 GiB, nothing on gfx950 or gfx1201, and lost up to 29% at cache-resident sizes on all three (`gpu/cdna-common.md` §Cache policy). Never on operands other workgroups or the next kernel reuse (rocKE's square GEMM ran 9% faster without streaming on B). Default stays "default" |
| many address `v_cndmask_b32` per load, under a condition that is the same for the whole wave (a whole row or image inside or outside) | a wave-uniform condition evaluated as a per-lane select: every lane pays for both sides | branch on it instead: `jitkc.if_` on a condition built from params, constants, `jitkc.block_id` or `jitkc.uniform` values is a scalar branch that skips the work. Selects per lane are for conditions that differ between lanes |

> **How to do it with jitKC.** Spills and scratch are the `resources` fields `vgpr_spill` and
> `scratch_bytes`; per-loop counts come from `kb/tools/isa_stats.py`.

## 10. Failure modes to check when a candidate is wrong or slow

- Correctness: fragment lane map or element order; upper half-wave not replicated (gfx11 WMMA); boundary
  values not zero before a prologue; stale LDS (missing barrier between write and read, or before overwrite);
  tail tiles; accumulator not reset; signed overflow in `i32` offsets; module cache returning an old object
  (the jitKC key covers source text, so this means a stale *binary*, not stale source).
- Performance: scalar (b16/b32) global stores where vector stores fit (the WMMA C layout stores 2-byte values
  per lane unless reshaped); `s_waitcnt vmcnt(0)` inside the loop (no overlap); a `jitkc.barrier()` that should be
  `jitkc.barrier("lds")`; bank conflicts; spills; < 4 waves with no ILP; too little work per workgroup.
- Benchmarking: timing compile or allocation; cache-resident inputs; constant inputs; overlapping GPU jobs
  (always take the lock); clock/power state after an idle period (warm up).

Error signatures: errors two orders of magnitude above the dtype tolerance mean a structural bug (wrong lane
or tile); order-1 relative error means a missing term (rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §17.3;
rocKE `platform/dsl_docs/optimization/utilities/skills/empirical-case-studies.md`).

## 11. Stop reasons

A lever is finished only with a measured reason: at the roof (≥ 90% of sustained bandwidth, ≥ 90% of the
power-capped ceiling where power binds, or a load-free proxy shows the rest is issue/power); ceiling below 1% of
the target; three structurally different designs each within noise; correctness (no exact form found, keep it
opt-in with the failing evidence). "The first design lost" is not a stop reason: ablate it and write down what
bound it.

## 12. Hand off evidence, not a transcript

The journal entries in the family's `NOTES.md` (§14) are the durable record. The hand-off holds: shape classes,
artifact keys, the ISA summary of base and best, the perf JSONL, rejected mechanisms with their numbers, the
active hypothesis, and the next gate. Compiler blockers become a standalone packet: a minimal `.jitkcd.json` +
`.jitkc`, the exact `jitkc` command, expected vs observed, and the ISA.

## 13. When to change the algorithm

Knob sweeps and local edits climb the hill the current algorithm stands on. Change the algorithm, not the knobs,
when all of these hold:

- the gap to the right ceiling (the roofline floor or the power-capped ceiling, whichever binds) is large, say
  more than 1.5x;
- the last few rounds or the Step 0 sweep moved the time by less than noise;
- the mechanism that binds is identified (§9) and is a property of the algorithm, not of a knob: for example
  input re-read per filter tap, LDS round trips per MFMA fixed by the operand layout, a workspace pass, or
  arithmetic the algorithm itself requires.

Then: estimate each candidate algorithm's data movement and compute for the shape class before building it
(bytes per output, L2 and LDS traffic per MFMA, arithmetic per output, workspace), using the family's technique
catalogue (`<tree>/<family>/NOTES.md` and the family playbook, e.g. `playbooks/conv.md` "Algorithm
catalogue"). Build the one whose estimate removes the binding mechanism. Explore structurally different
candidates, not only neighbours of the current one; "three structurally different designs within noise"
(§11) is the stop reason, not three tile sizes.

## 14. Journal every round, cite every idea, promote at the end

- **Journal.** Each candidate record (§5) becomes a journal entry in the family's `NOTES.md` in the format of `policy/notes.md`: hypothesis, source, bound with numbers, before,
  change, after, decision, follow-ups, KB used. Write the first half before editing; finish it after measuring.
  Dropped hypotheses are entries too.
- **Cite.** Every idea names its source: a KB page and section, another kernel (repository, path, commit), a
  report, an external paper (authors, title, venue and year, DOI or arXiv, section or figure), or "model
  reasoning" with the argument written out.
- **Record KB use and gaps.** List the KB pages that drove the decision and every question the KB should have
  answered and did not.
- **Promote at the end.** Before handing off, move findings to the most general level where they are known to
  hold: algorithm → family `NOTES.md` → `kb/playbooks/` → `kb/gpu/<target>.md` (hardware facts, labelled).
  Reusable code goes to `B/std/`. Leave a one-line pointer where a finding moved from.
- **No customer shapes.** Record shape classes ("3-D conv, large spatial extent, 3x3x3 filter, bf16"), never
  concrete dimensions taken from a customer workload; no machine-local paths, hostnames or internal study
  numbers.
