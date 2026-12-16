# Tiled 2D `use_boundary_tile_mask`: A/B result record (gfx942 adopted bodies, gfx950 negative)

This is the sweep behind `_GFX942_2D_BOUNDARY_TILE_MASK_BODIES` in
`library/kernels/common/attention_unified.py` and its native twin
`k_gfx942_2d_boundary_tile_mask_bodies`. Ratios here are measured scope of the stated
runs only; the knob reference is in `library/builders/common/README.md`.

## Provenance

- Parts: gfx942 with 304 compute units (a smaller grant is not used for timing) and
  gfx950 with 256 compute units, one node per architecture, one allocation each. LLVM 22
  flavor, Python engine, torch imported first; code objects were exported on a login
  node and loaded on the measuring node.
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
  4 shapes. Flips are held to resolved bodies measured with at least 4 shapes, and a body
  whose knob-on code object gains scratch, VGPR or SGPR spill (lane spill included) is
  disqualified before timing.
- gfx942 gate before timing: one PMC pass per resolved body. A body was timed only if the
  knob-on `SQ_INSTS_VALU` is at most 0.98 of the default's and occupancy did not drop.

## gfx942: adopted bodies

| body | mask | cohorts | shapes | median ratio | 95% CI | VALU (PMC) knob/default |
|---|---|---|---|---|---|---|
| bf16 D64 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.029 / 1.029 | [1.013, 1.033] / [1.017, 1.030] | 0.894 |
| fp16 D64 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.049 / 1.045 | [1.033, 1.051] / [1.029, 1.049] | 0.860 |
| fp16 D128 wide transposed K/V ring, 4 waves, tile 64 | causal | single sequence, ragged | 6 + 4 | 1.031 / 1.031 | [1.027, 1.038] / [1.024, 1.038] | 0.928 |
| fp16 D256 sliding-window 16x16, 1 wave, tile 32 | window of 512 keys or more / 256 keys or fewer | 4 + 4 | 8 | 1.076 / 1.009 | [1.014, 1.152] / [1.007, 1.166] | 0.952 |

The default is on at these bodies' measured block sizes (16 and 32 at head size 64, 16 at
head size 128 and 256) and group sizes (8 at head size 64; 1 and 4 at head size 128; 1 and
8 at head size 256), and, for the windowed body, only at window widths of at most 256 or at
least 512 keys. In every adopted body each shape is above 1.0 in every attempt
(lowest per-attempt shape median 1.006); the per-attempt cohort medians are within a
few tenths of a percent of each other.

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
  every element mask to the boundary branch, so those are not mask selects.

## Not adopted

- gfx942 D128 sliding window with sinks (both dtypes) meets the timing rule, but the knob-on
  code object gains SGPR spill lanes and drops a wave per SIMD, so the pre-registered spill
  gate disqualifies it. The two bodies are the first candidates if that gate is relaxed.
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
- Existing mask phase split (recorded, not flipped by this knob): on gfx942 bf16 D128 causal
  (single sequence and varlen) it is ahead of both the default and the knob. On gfx950 it
  is ahead of both for D64 bf16 causal, D64 fp16 varlen and D128 causal. These are
  candidates for a split-default change, outside this knob.

## Not covered

- Waves-per-EU pins other than the measured value, an explicit hipcc backend, and the
  feature variants (ALiBi, softcap, QQ bias, additive bias, FP8 K/V, LSE output, a
  non-default mask, 64-bit KV addressing) were not timed and stay off.
- The gfx942 4-wave GQA builders are not touched; they refuse the knob.
- No AOTriton or FlyDSL number comes from this sweep.
