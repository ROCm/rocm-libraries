# Tiled 2D `use_boundary_tile_mask`: A/B result record (gfx942 adopted bodies, gfx950 negative)

This is the sweep behind `_GFX942_2D_BOUNDARY_TILE_MASK_BODIES` in
`library/kernels/common/attention_unified.py` and its native twin
`k_gfx942_2d_boundary_tile_mask_bodies`. Ratios here are measured scope of the stated
runs only; the knob reference is in `library/builders/common/README.md`. The sweep below
was decided on LLVM 22; the section "Re-check at the pinned compiler (LLVM 24)" at the end
re-measures every adopted cell and the not adopted bodies on the compiler CI pins, and
where the two disagree the LLVM 24 section is the record.

## Provenance

- Parts: gfx942 with 304 compute units (a smaller grant is not used for timing) and
  gfx950 with 256 compute units, one node per architecture, one allocation each. LLVM 22
  flavor, Python engine, torch imported first; code objects were exported on a login
  node and loaded on the measuring node.
- Code: baseline is the exp2_fast stack this branch sits on (9b6c9272b4b); the code
  objects were exported at the commit that added the knob, its selection seam, tests and
  docs. The commits between that export and the flip touch tests and the native engine
  only; the Python builders are unchanged. The harness and the raw per-attempt data are
  not in the repository.
- Step 0 (the existing mask options `use_transposed_mask_once`, `use_transposed_invariant_hoist`
  and `use_transposed_mask_limit`, enumerated per representative shape): the only
  combination that was legal, off in the default and cheaper in static KV-loop VALU
  (the invariant-hoist arm of two gfx950 D128 bodies) was timed and neutral, so no
  existing option stands in for the knob.
- Arms: each is the production factory spec of a paged unified request
  (`au._tiled_spec_from_problem(problem, arch)`). A is the default. B has
  `use_boundary_tile_mask` on and the arch's mask phase split off; the harness asserts that
  the dataclass diff of A and B is within those two fields. S has the existing mask phase
  split on where it is legal and off by default, M has it off where the default has it on
  (gfx950 bf16 D256). A' is arm A's code object loaded a second time (noise control).
- Sibling knobs: `use_exp2_fast` is on in both arms wherever the production default turns
  it on (both architectures); the knob under test is the only difference.
- Method: one fresh process per attempt (30 on gfx950, 10 on gfx942), a discarded cold
  run, then 3 mirrored rounds (A, S or M, B, A' and the reverse) per shape. Every arm
  passes an fp32-reference numeric gate before and after timing in every attempt (no gate
  failure in any attempt), and knob-on output is bitwise equal to knob-off (to the split
  arm's output only on the bf16 D256 gfx950 bodies, which compile through hipcc). Clocks
  could not be pinned (no privilege); the paired design and the A/A' control stand in
  for pinning.
- Ratio = t_default / t_knob, so above 1.0 means the knob is faster. Rule (the ticket's): a
  cohort flips only if the bootstrap 95% interval of the median of per-shape median ratios
  lies above 1.0 and no shape in it has a 95% interval wholly below 1.0, over at least
  4 shapes. (The ticket words the shape condition as "below 1.0"; the adopted bodies meet
  both readings, every shape interval there is above 1.0.) Flips are held to resolved
  bodies measured with at least 4 shapes, and a body whose knob-on code object gains
  scratch, VGPR or SGPR spill (lane spill included) is disqualified before timing.
- Counting unit: a "body" is the resolved kernel family, named without its block size
  (shapes of a body count across the block sizes it was measured at).
  The shipped table is finer than the count: it is keyed by block size and group size,
  so an adopted body is on only at the block sizes listed below. Shapes per adopted
  body and block size, in the order of the table rows below: D64 bf16 and fp16 ring
  16 -> 3, 32 -> 7 (each dtype); D128 fp16 ring 16 -> 9, 64 -> 1; D256 fp16 window
  16 -> 8 (wide 4, narrow 4).
- gfx942 gate before timing: one PMC pass per resolved body. A body was timed only if the
  knob-on `SQ_INSTS_VALU` is at most 0.98 of the default's and occupancy did not drop.

## gfx942: adopted bodies

The shapes column is the shapes of the two cohorts (`single sequence + ragged`, or `wide
window + narrow window`) measured on the body, over all block sizes; the median ratio
and interval are the two cohorts' values, in that order.

| body | mask | cohorts | shapes | median ratio | 95% CI | VALU (PMC) knob/default |
|---|---|---|---|---|---|---|
| bf16 D64 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.029 / 1.029 | [1.013, 1.033] / [1.017, 1.030] | 0.894 |
| fp16 D64 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.049 / 1.045 | [1.033, 1.051] / [1.029, 1.049] | 0.860 |
| fp16 D128 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.031 / 1.031 | [1.027, 1.038] / [1.024, 1.038] | 0.928 |
| fp16 D256 sliding-window 16x16, 1 wave, tile 32 | sliding window | wide (512 keys or more), narrow (256 keys or fewer) | 4 + 4 | 1.076 / 1.009 | [1.014, 1.152] / [1.007, 1.166] | 0.952 |

The fp16 D128 row counts one shape measured at block size 64 (single sequence, 4096
queries); that block size is not adopted (see below), so the shipped D128 cells rest on
the other nine shapes (block size 16).

The default is on at these bodies' measured block sizes (16 and 32 at head size 64, 16 at
head size 128 and 256) and group sizes (8 at head size 64; 1 and 4 at head size 128; 1 at
head size 256, see the LLVM 24 section for why group size 8 left), and, for the windowed
body, only at window widths of at most 256 or at least 512 keys. In every adopted body
each shape is above 1.0 in every attempt
(lowest per-attempt shape median 1.006); the per-attempt cohort medians are within a
few tenths of a percent of each other. The D64 ring at block size 16 rests on three
shapes per dtype, fewer than the four the per-body rule asks for at one block size; it is
on because the body as a whole has ten, and the table is keyed by block size only to
keep the single-shape D128 block-size-64 variant off.

## Resources and ISA (static probes, LLVM 22, adopted bodies)

- No scratch, VGPR spill or SGPR spill growth in any adopted body with the knob on.
- VGPR plus AGPR count, default to knob: bf16 D64 ring 219 to 167, fp16 D64 ring 181 to
  168, fp16 D128 ring 244 to 250, fp16 D256 window 208+64 to 212+64; waves per SIMD never
  drop (2 to 3 for the D64 bodies).
- Every per-element mask select sits on the boundary path of the KV loop; the interior
  path keeps the exponential and MFMA interleave of the default (its longest
  MFMA-free VALU run is shorter than the default loop's in all four bodies). The branch is
  taken around the mask only: it splits the scheduling region the `sched_group_barrier`
  groups act on, and the loop body is not duplicated. On the fp16 D128 body the interior
  path keeps four more `v_cndmask_b32` than the static allowance; the IR emit test pins
  every element mask to the boundary branch, so those are most likely not mask selects
  (the exact instructions were not disassembled).

## Not adopted

- gfx942 fp16 D128 K ring at block size 64: the body name matches an adopted body, but
  one measured shape does not show the cell, so the table holds it off.
- gfx942 D128 sliding window with sinks (both dtypes) met the timing rule at LLVM 22, but
  the knob-on code object gains SGPR spill lanes and drops a wave per SIMD, so the
  pre-registered spill gate disqualifies it. This is not a candidate list: at LLVM 24 the
  bf16 body is slower with the knob at group size 4 and the fp16 body loses a wave (see
  the LLVM 24 section), so both stay off.
- gfx942 bf16 D128 causal: a shape wholly below 1.0 inside the cohort. fp16 D256 causal:
  gated out by the PMC counters (VALU count not lower). bf16 D64 and fp16 D64 sliding
  window, bf16 D256: cohort interval not above 1.0, or served by the 4-wave builders
  (not admitted: they keep their own mask peel and refuse the knob).
- gfx950: no cohort qualifies at body granularity. The D64 bf16 sliding-window bodies
  are ahead as cohorts, but the one spill-free body has fewer than 4 shapes in either
  cohort and its interior path interleaves worse than the default; the D128 sliding-window
  fp16 cohort has a shape wholly below 1.0; D256 sliding window, causal D128 and D256
  and the varlen cohort are losses; D64 causal is neutral or a loss. The knob ships on
  gfx950 default off.
- gfx942 fp16 D256 sliding window at group size 8: the cell was adopted at LLVM 22 and
  removed after the LLVM 24 re-check, where its narrow-window shapes are slower with the
  knob and its wide-window shapes are neutral.
- Existing mask phase split (recorded, not flipped by this knob): on gfx942 bf16 D128 causal
  (single sequence and varlen) it is ahead of both the default and the knob, and on gfx942
  bf16 D64 causal it was within about half a percent of the knob at LLVM 22 (ahead on the
  point estimate); at LLVM 24 it is ahead of the knob by a few percent on bf16 D64 and about
  level on fp16 D64. On gfx950 it is ahead of both for D64 bf16 causal, D64 fp16 varlen and
  D128 causal. These are candidates for a split-default change, outside this knob.

## Re-check at the pinned compiler (LLVM 24)

compiler: AMD clang 24.0.0git, amd-staging snapshot, comgr libamd_comgr.so (LLVM 24.0.0).

- Parts and method: the same harness and decision statistic as above (per paired half
  `sqrt(tA * tA') / tB`, distribution-free 95% interval), one gfx942 part with 304 compute
  units, code objects compiled torch-free at LLVM 24 and loaded on the measuring node,
  an fp32-reference numeric gate before and after timing in every arm, knob-on output
  bitwise equal to knob-off in every attempt. A is the knob explicitly off, B the knob on
  (the production factory spec of every adopted cell). Every adopted cell was timed on
  its measured shapes (36 paired values each, 6 fresh-process attempts) and the
  highest-weight shape of each cell again with 8 attempts (48 values). Both exp2_fast
  stacks are on in both arms.
- Resources at LLVM 24 (static, all adopted bodies and the not adopted D128 sinks bodies):
  no scratch and no VGPR spill in any arm. The adopted bodies keep their LDS and gain no
  SGPR lane spills (the knob-off D128 and D256 bodies spill SGPRs to VGPR lanes; the
  knob-on ones do not). Waves per SIMD never drop in an adopted body.
- Ratio = t_default / t_knob, above 1.0 means the knob is faster. The paired median per
  cell, over its measured shapes (range of the shapes' medians), next to the LLVM 22 value:

| cell | shapes | LLVM 24 | LLVM 22 |
|---|---|---|---|
| bf16 D64 K ring, block 16 and 32, group 8 (causal, single sequence and ragged) | 10 | 1.020 to 1.039 | 1.013 to 1.035 |
| fp16 D64 K ring, block 16 and 32, group 8 (causal, single sequence and ragged) | 10 | 1.022 to 1.051 | 1.029 to 1.053 |
| fp16 D128 K ring, block 16, group 4 (single sequence and ragged) | 7 | 1.009 to 1.044 | 1.024 to 1.040 |
| fp16 D128 K ring, block 16, group 1 | 2 | 1.002 and 1.020 | 1.023 and 1.029 |
| fp16 D256 sliding window, group 1 (wide and narrow window) | 3 | 1.038 to 1.042 | 1.141 to 1.166 |
| fp16 D256 sliding window, group 8, wide window | 2 | 1.0005 and 1.002 | 1.014 and 1.015 |
| fp16 D256 sliding window, group 8, narrow window | 3 | 0.996 to 0.999, each interval below 1.0 | 1.007 to 1.011 |

  Every adopted cell is ahead with its interval above 1.0 except the fp16 D256 group 8
  cell, which is why it is no longer adopted: the default is off for it in both engines.
  Two adopted cells rest on few shapes (fp16 D128 group 1 on two, fp16 D256 group 1 on
  three), fewer than the four the per-cell rule asks for; both are ahead at LLVM 24, the
  D128 group 1 cell only by a fraction of a percent on its smaller shape.
- Not adopted, re-timed (the 16 D128 sliding-window-with-sinks shapes, 36 values each):
  the bf16 body is slower with the knob at group size 4 on all eight shapes (about 8 to
  11 percent) and ahead at group size 1 (two shapes, about 5 to 8 percent); the fp16 body
  is ahead on all eight shapes (about 3 to 9 percent) but loses a wave per SIMD (3 to 2) and
  gains SGPR lanes. The occupancy gate above keeps fp16 off, and shipping the bf16 body
  would regress its group 4 shapes, so neither body is a candidate.
- Spill rule: the exp2_fast sweep this branch sits on counts memory spills only (scratch
  and VGPR spill); SGPR lanes spilled into VGPR lanes no longer disqualify a body there.
  The D128 sinks bodies stay off at LLVM 24 under either wording of the rule (the occupancy
  gate and the bf16 timing decide), so only the pre-registered text above differs.
- Ratios t_off / t_on of the adopted cells' highest-weight shapes: bf16 D64 block 16
  q8192 1.040, fp16 D64 block 32 q8192 1.041, fp16 D128 group 4 q8192 1.035, fp16 D128
  group 1 q8192 1.019, fp16 D256 group 1 wide q8192 1.041, fp16 D256 group 1 narrow
  q4096 1.042. The knob-off arm's spread over attempts is 0.1 to 3.5 percent on these
  shapes. Absolute per-arm times stay with the raw samples, not in this record.

## Not covered

- Pure-decode batches (`max_seqlen_q == 1`): every shape timed here is a prefill shape,
  and a decode problem resolves the same bodies (the windowed fp16 D256 group 1 body
  among them) with one valid row per q-block, where the per-tile branch cost against
  the saved mask work was not measured. The knob is off for them in both engines.
- Waves-per-EU pins other than the measured value, an explicit hipcc backend, and the
  feature variants (ALiBi, softcap, QQ bias, additive bias, FP8 K/V, LSE output, a
  non-default mask, 64-bit KV addressing) were not timed and stay off.
- The gfx942 4-wave GQA builders are not touched; they refuse the knob.
- No AOTriton or FlyDSL number comes from this sweep.
