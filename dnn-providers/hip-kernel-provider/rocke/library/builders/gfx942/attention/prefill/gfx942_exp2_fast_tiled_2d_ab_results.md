# gfx942 tiled 2D `use_exp2_fast`: A/B result record

This is the sweep behind `_GFX942_2D_EXP2_FAST_BODIES` in
`library/kernels/common/attention_unified.py` and its native twin
`k_gfx942_2d_exp2_fast_bodies`. `library/benchmarks/gfx942/attention/prefill/exp2_fast_2d_ab.py`
regenerates the table from measurements; its docstring has the steps and the decision
rule.

## Provenance

- Part: gfx942, 304 compute units (a 228-CU grant is not used for timing), one node and
  one allocation for every arm and attempt. LLVM 22 flavor (the COMGR of the ROCm 7.2
  PyTorch build), Python engine, torch imported first.
- Arms: both are the production factory spec of a paged unified request
  (`au._tiled_spec_from_problem(problem, "gfx942")`). Arm A has `use_exp2_fast` off, arm B
  has it on, and the harness asserts that the dataclass diff of the two specs is exactly
  that field. A' is arm A's code object loaded a second time (noise control).
- Sibling knobs: none of the lazy-rescale or boundary-tile-masking knobs exists yet, and
  the query-block-order knob is off in both arms.
- Method: one fresh process per attempt, a discarded cold run, then 3 mirrored rounds
  (`A B A'` and `A' B A`) per shape. Every arm passes an fp32-reference numeric gate
  before and after timing, and knob-on output is checked bitwise equal to knob-off.
  Ratio = t_off / t_on, so above 1.0 means knob on is faster. Clocks are not pinned:
  the paired design and the A/A' control (per body within 1%) stand in for pinning.
- Shapes: 257 shapes in 31 resolved bodies (the body is the spec's resolved geometry,
  block size included): the in-tree gfx942 bench rows, the two gpt-oss sink shape files,
  a model grid, 2D decode at block size 64, and fp16 head size 256, in three lists
  (`base`, `extra`, `extra2`; 12, 8 and 6 attempts). The epic's bench list was not
  reachable.
- Rule (the ticket's): a body flips only if the bootstrap 95% interval of the median of
  per-shape median ratios lies above 1.0 and no shape in it has a 95% interval wholly
  below 1.0. Fewer than 4 shapes is "not decided". A spill (scratch or VGPR spill
  count growth in the knob-on code object) disqualifies a body; none did at LLVM 22.
  SGPR spill lanes are not counted: an SGPR spilled to a VGPR lane costs no scratch,
  and the lane register is counted in the VGPR total, which the A/B times include
  (five adopted bodies gain some at LLVM 24, see the re-timing below). The spill rule
  is judged at the sweep's compilers only (LLVM 22, and LLVM 24 in the re-timing);
  LLVM 20 was not timed, see the resources section.
- Group sizes (query heads per KV head): a body is on at every group size only if it was
  measured at three or more of them, including the smallest and the largest, and won at
  every one. Otherwise it is on at the measured group sizes only.

## Per-body result

| body | block | groups | shapes | median ratio | 95% CI | decision |
|---|---|---|---|---|---|---|
| bf16 D128 narrow register-P, 2 waves | 16 | any | 20 | 1.014 | [1.013, 1.015] | on |
| bf16 D128 narrow register-P, 2 waves | 64 | any | 22 | 1.039 | [1.038, 1.042] | on |
| bf16 D128 narrow with sinks, 2 waves | 64 | 4, 8 | 6 | 1.038 | [1.016, 1.059] | on |
| bf16 D128 wide transposed, K single buffer | 16 | 1, 4 | 8 | 1.040 | [1.026, 1.047] | on |
| bf16 D64 narrow register-P, 1 wave | 64 | 8 | 4 | 1.516 | [1.480, 1.584] | on |
| bf16 D64 narrow register-P, 2 waves, tile 16 | 16 | 8 | 4 | 1.039 | [1.033, 1.065] | on |
| bf16 D64 narrow register-P, 2 waves, tile 32 | 32 | 8 | 4 | 1.054 | [1.042, 1.074] | on |
| bf16 D64 narrow register-P with sinks, 2 waves | 16 | 8 | 4 | 1.067 | [1.064, 1.073] | on |
| bf16 D64 narrow with sinks, 4 waves | 16 | 8 | 7 | 1.073 | [1.072, 1.077] | on |
| bf16 D64 narrow with sinks and window, 4 waves | 16 | 8 | 6 | 1.094 | [1.085, 1.101] | on |
| bf16 D64 narrow with window, 4 waves | 16 | 4 | 9 | 1.109 | [1.099, 1.127] | on |
| bf16 D64 wide transposed with K/V ring | 16 | 8 | 4 | 1.112 | [1.103, 1.117] | on |
| bf16 D64 wide transposed with K/V ring | 32 | 8 | 7 | 1.102 | [1.099, 1.112] | on |
| fp16 D128 narrow, 2 waves | 16 | 4 | 4 | 1.041 | [1.038, 1.043] | on |
| fp16 D128 narrow, 2 waves | 64 | any | 8 | 1.063 | [1.060, 1.067] | on |
| fp16 D128 narrow with sinks, 2 waves | 64 | 4, 8 | 6 | 1.055 | [1.050, 1.068] | on |
| fp16 D128 wide transposed, 4 waves | 64 | 4 | 4 | 1.019 | [1.015, 1.030] | on |
| fp16 D128 wide transposed with K/V ring | 16 | 1, 4 | 8 | 1.038 | [1.029, 1.047] | on |
| fp16 D128 wide transposed with K/V ring | 64 | any | 8 | 1.043 | [1.042, 1.046] | on |
| fp16 D256 narrow, 1 wave | 16 | 8 | 7 | 1.038 | [1.033, 1.039] | on |
| fp16 D64 narrow, 2 waves, tile 16 | 16 | 8 | 4 | 1.062 | [1.015, 1.079] | on |
| fp16 D64 narrow, 2 waves, tile 32 | 32 | 8 | 4 | 1.053 | [1.031, 1.064] | on |
| fp16 D64 narrow with sinks, 4 waves | 16 | 8 | 7 | 1.078 | [1.076, 1.086] | on |
| fp16 D64 narrow with window, 4 waves | 16 | 4 | 9 | 1.071 | [1.061, 1.078] | on |
| fp16 D64 wide transposed, 4 waves | 64 | 8 | 4 | 1.068 | [1.043, 1.097] | on |
| fp16 D64 wide transposed with K/V ring | 16 | 8 | 4 | 1.082 | [1.060, 1.085] | on |
| fp16 D64 wide transposed with K/V ring | 32 | 8 | 4 | 1.079 | [1.078, 1.084] | on |
| bf16 D128 wide transposed, K single buffer | 64 | - | 34 | 1.027 | [1.018, 1.059] | off: 6 shapes with an interval below 1.0 |
| bf16 D128 narrow register-P, 1 wave | 64 | - | 20 | 0.953 | [0.947, 1.012] | off: 14 shapes with an interval below 1.0 (every group-size-1 shape) |
| bf16 D128 narrow register-P, 1 wave | 16 | 1 | 14 | 1.031 | [1.030, 1.032] | off: ahead at LLVM 22, behind at LLVM 24 (see the re-timing below) |
| fp16 D64 narrow with sinks and window, 4 waves | 16 | - | 3 | 1.057 | [1.056, 1.057] | off: not decided (3 shapes) |

The intervals of bodies with 4 to 8 shapes are the spread of per-shape medians and carry
little weight. Every adopted body's per-attempt cohort median is above 1.0 in every
attempt.

## Resources (static probes, LLVM 22)

- No adopted body gains scratch, VGPR spill or SGPR spill with the knob on (checked on
  all 257 exported pairs).
- Occupancy from raw counts (waves per SIMD = 512 / VGPR count rounded up to 8): drops
  only for the block size 64 bf16 D64 narrow register-P 1-wave body (2 to 1, 212 to 305
  VGPRs; still the largest win). It rises for the fp16 D64 narrow 2-wave body at tile 16
  (5 to 6) and for the D64 4-wave sink bodies at group size 8 (2 to 3). VGPR count
  grows by more than 8 for the wide transposed bf16 D128 block size 64 body (280 to 370;
  the body stays off).
- KV-loop ISA per iteration: the guard instructions (`v_ldexp_f32`, the `v_cmp_gt_f32`
  range check, part of the `v_cndmask_b32` selects and the `v_add_f32` bias) are gone,
  and `v_exp_f32` and MFMA counts are unchanged.
- The fp16 D128 block size 64 K/V ring body, on at every group size, spills scratch with
  the knob on on LLVM 20 only: 64 bytes against 44 with the knob off (the LLVM 20
  allowance in `pending_lanes.py` was raised to match). The body is adopted
  nonetheless: the spill rule is judged at the compilers the sweep ran with, and LLVM 20
  was never timed, so a ROCm 7.1 (LLVM 20) JIT gets the larger-scratch kernel for this
  body at an unmeasured cost. At LLVM 24 it has no scratch with the knob on or off
  (`.vgpr_count` 248 to 253, `.private_segment_fixed_size` 0 to 0).

## Re-timing on the compiler pinned in CI (LLVM 24)

Compiler: AMD clang 24.0.0git, amd-staging snapshot, comgr `libamd_comgr.so`
(`LLVM 24.0.0`), flavor `llvm24`; the code objects were compiled torch-free and loaded
on silicon. The CI compiler is LLVM 24; the LLVM 22 sweep above is the record the table
was first decided on.

- Part and method: gfx942, 304 compute units, one node. One shape per adopted body (the
  one with the longest kernel time in the sweep), 8 fresh-process attempts of 6 paired
  values each, the same numeric gate before and after timing in every arm and the same
  A/A' control. Every output was bitwise equal knob on and off and every gate passed.
- Result: 27 of the 28 bodies then in the table stay ahead with the 95% interval above
  1.0 (smallest lower bound 1.016; the llvm24 ratios track the LLVM 22 ones closely).
  The bf16 D128 block size 16 register-P 1-wave body (group size 1) fell behind
  (median ratio 0.980, interval [0.980, 0.980]); re-timed on all 14 of its sweep shapes
  it was 0.977 to 0.982, with the interval wholly below 1.0 on 13 of them. Its LLVM 22
  figure was 1.031. It is off by default now.
- Resources at LLVM 24 (200 knob-on pairs of the sweep): no scratch and no VGPR spill
  with the knob on or off, and LDS unchanged. SGPR spill lanes grow on five adopted
  bodies (bf16 D128 block 16 and block 64 register-P 2-wave, fp16 D128 block 16 2-wave
  and K/V ring, fp16 D256 block 16 1-wave), all of which are ahead on silicon; the
  rule counts memory spills only: the lane register is counted in the VGPR total
  (for example `v_writelane_b32 v150` on the bf16 D128 block 16 2-wave register-P
  body, `.vgpr_count` 151), which the A/B times include. The bf16 D64 block size 64 1-wave
  decode body goes from 164 to 258 VGPRs; its LDS use already limits it to one wave
  per SIMD in either arm, and it is still the largest win.
- Wildcard group sizes: the four bodies that are on at every group size were also
  timed at group sizes 2, 3 and 32 (outside the measured 4 to 16, ring 1 to 16), and
  all were ahead with the interval above 1.0. Group size 64 (128 query heads over 2 KV
  heads) could not be timed: the knob-off kernel of that problem does not finish
  either, which predates this change.

## Not covered

- Waves-per-EU pins other than the measured value, an explicit hipcc backend, and the
  feature variants (ALiBi, softcap, QQ bias, additive bias, FP8 K/V, LSE output, a
  non-default mask, 64-bit KV addressing) were not timed and stay guarded.
- The 4-wave GQA builder is not touched; it chooses its own exponential.
- No FlyDSL number: no driver exists for these shapes on the measuring node.
