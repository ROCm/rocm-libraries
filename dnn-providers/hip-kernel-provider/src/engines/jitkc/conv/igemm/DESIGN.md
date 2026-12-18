<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# conv_igemm (K1): implicit GEMM, the general workhorse for forward and backward data

> Engine ids: `jitkc:conv_igemm_fwd`, `jitkc:conv_igemm_bwd`; TF32-class siblings `jitkc:conv_igemm_{fwd,bwd}_tf32`
> (three-bf16) and `jitkc:conv_igemm_{fwd,bwd}_xf32` (gfx942 xf32) · Kernel: `conv_igemm.jitkc` (one file, both
> directions; knob `dir`) and modules `modules/k1flex/{common,dma,reg}.lua` · Auxiliaries: `conv_igemm_col2im`,
> `conv_igemm_expand`, `../conv_common/{conv_transpose,conv_copy_strided,conv_split_reduce}` · Engine and planner:
> `src/engines/jitkc/conv/igemm/JitkcConvIgemm.{cpp,hpp}`, `JitkcConvIgemmPlan.hpp`,
> `JitkcConvIgemmFeatures.cpp` · Port of: the hip kernel provider's `CONV_IGEMM_FWD` / `CONV_IGEMM_BWD`
> (`ConvIgemmCore.h`, `ConvIgemmFlex*.h`, `ConvIgemmPatch.h`) · Journal: [NOTES.md](NOTES.md)

## At a glance

- **What:** implicit GEMM on matrix cores (MFMA, WMMA) or FMA micro-tiles, channels-last native, every shape a
  runtime argument; a config fixes only the atom, the tile and a few code-path knobs. One jkl kernel file serves
  forward and backward data; the descriptors `conv_igemm_fwd` / `conv_igemm_bwd` bind its `dir` knob.
- **Covers:** forward and backward data; fp32, fp16, bf16 (TF32-class forms in the `_tf32` and `_xf32` sibling
  engines); any layout (NHWC native; 1-D channels-first N C L and pointwise channels-first read in place by the
  `cfx` configs; packed channels-first output written in place by `cf`; other layouts staged by `conv_transpose`
  or `conv_copy_strided`); 1-D/2-D/3-D; any groups; any stride, dilation and padding; both convolution modes;
  patch convolutions (filter equal to the stride, no padding) as one GEMM on the patch configs.
- **Architectures:** MFMA on gfx90a, gfx942, gfx950 (gfx950's double-rate 16x16x32 / 32x32x16 atoms); WMMA on gfx11
  and gfx12; gfx1250's native WMMA (atom `wmma125`: 16x16x32 f16 / bf16, exact-fp32 16x16x4; compiled, not yet run
  on gfx1250 hardware); an FMA kernel for every type on every target. The xf32 siblings run on gfx942 only, opt-in.
- **Wins when:** at matched configs on filled grids it runs at or above the HIP original (gfx942: 1.08x forward,
  1.11x backward data). Engine-level parity with the original waits on the measurement of the split-K, flex,
  patch, col2im and group-fusion forms (see Strengths and weaknesses).
- **Precision:** fp32 accumulation, one rounding; split-K partials in fp32, summed in split order; deterministic.
  NaN and infinity propagate as PyTorch's convolutions do (see Numerical precision). The TF32-class siblings
  report `tensor_core`, as cuDNN's TF32 plans do.
- **Instances:** the catalog is the original's shipped base tiles (80 forward and 81 backward-data entries
  including the flex and patch tiles, plus the gfx1250 catalog's 15 + 15 `wmma125` tiles; 7 + 7 three-bf16 (2 + 2 of
  them gfx1250's) and 3 + 3 xf32 TF32-class entries); the variant knobs
  multiply them under their legality rules (`jitkc hipdnn` expands the UKD list per architecture). Every config is
  compiled at first use for the device in hand.

## Why it exists

- hipDNN needs one engine that serves every forward and backward-data convolution fast enough to replace MIOpen's
  GEMM-class solvers on every architecture, without CK and without per-shape compiles. The HIP original fills that
  role; this port moves it onto jitkc, where a kernel is a jkl program compiled through the LLVM C API, its config
  space is declared in a descriptor, and its applicability and launch plan live in the provider's engine spec.
- It is the floor of the fast engines: the specialized engines only need to beat it in their regime, and anything
  they decline still has K1.

## How it works

Per group, forward is the GEMM `y[m][n] = sum_k A[m][k] B[n][k]` with `m` = (image, output position), `n` =
output channel, `k` = (tap, input channel), tap outer, so a k-step of `bk` channels stays within one tap and every
row's tap offset is one add. `A` is never formed: each block gathers its A tile from x with per-row bounds, through
buffer resources whose out-of-range reads return zero, so padding needs no branch.

Backward data runs one GEMM per (group, stride phase): rows are the dx positions of one phase (`(i + pad) mod
stride` fixed), columns the input channels, the reduction (taps that reach the phase, output channels). Within a
phase the dy gather is the forward gather at stride 1 with an offset and a negative tap step, so the same kernel
serves it without zero upsampling, and every dx element is written once (zero where no tap reaches it). The phases
ride on grid z next to the groups (and the splits).

**1-D channels-first** (`cfx`): a channel's positions are contiguous in N C L. The matrix-core configs run the halo
loop on it: per channel chunk a block loads the run of input pixels its rows' taps reach, transposes each unit of
channels x pixels in registers and stores one LDS row per pixel; every tap then reads its rows at an offset, at any
stride, padding and output extent. Halo `h` stages h x `bm` pixels a block plus the taps' reach. The FMA kernel
reads N C L in place without a halo, one vector a channel where its rows' pixels are consecutive. Rows address
pixels linearly (image, d, h, w), so a pointwise unit-stride unpadded same-size channels-first 2-D or 3-D problem
is one run of each channel's pixels, as its 1-D line. Backward data takes unit width stride (its gather is dy at
unit stride with the taps reversed).

**Patch convolutions** (`patch` 1, 2): one group, filter extent equal to the stride, no padding, unit dilation,
input extents a whole number of patches.
- Forward folds the width: the input is read as W / S pixels of S C channels and the K T R S C filter as
  K T R 1 (S C), the same bytes, so each filter row's taps form one contiguous run of the reduction.
- Backward data folds every axis into one GEMM over dy's positions with T R S C columns; the epilogue scatters each
  column run of S C to its dx pixel. No stride phases; every dx element is written once.
- `patch` 2 is the dedicated patch tile (the original's `k1PatchMma`): the patch view with its own main loop, two
  LDS stages and one barrier a k-step (the next step's loads in flight under the current step's matrix-core work),
  the flat reduction over T R S C (forward), XOR-swizzled 16-byte rows at `vec` 8. 16-bit operands on
  mfma16 / mfma16x32 / wmma, every other variant knob off. Backward data reads the staged `[tap][c][k]` filter or
  the K T R S C filter in place (`wdirect`; the in-place filter keeps padded rows).

**Col2im backward data** (`patch` 3): where dy has fewer positions than dx (valid or partly padded layers, small
3-D maps), the GEMM over dy's positions with the filter's T R S C columns does less work than the GEMMs over dx
rows. It writes fp32 columns to the workspace, and the auxiliary `conv_igemm_col2im` sums, for each dx element, the
columns of the dy positions that exist, then rounds once. One group, packed unreflected filter, served only where
its multiply-adds are fewer.

```
grid = (row tiles, column tiles, groups x stride phases x splits)
block: stage A (gathered) and B (filter) tiles in LDS -> MMA / FMA over the k-steps -> fp32 epilogue
```

## Implementation design

**Kernel structure** (`conv_igemm.jitkc`):
- Matrix-core block of `wm x wn` waves, tile `bm x bn`, k-step `bk`. One LDS stage: the next k-step's global loads
  are issued into registers before the current step's multiplies (a `sched.fence` keeps LLVM from sinking them) and
  stored after a barrier. gfx950 `dma` configs load straight into a ring of 2-4 swizzled LDS stages instead (one
  barrier a k-step).
- Atoms from `std.mfma` / `std.wmma` (one `std.mma` contract): MFMA 16x16 and 32x32 (fp32 16x16x4 / 32x32x2,
  16-bit 16x16x16 / 32x32x8), gfx950 16x16x32 / 32x32x16, WMMA gfx11 and gfx12, xf32 16x16x8 / 32x32x4 on gfx942.
- xf32 operands: each k step's fragments are read from LDS first, then rounded to TF32, with a scheduling fence
  between. Rounded right after each read, LLVM waited on every read in turn (`s_waitcnt lgkmcnt(0)` before each
  fragment's rounding); the clause is waited on progressively, and the fence also lowers VGPRs on most xf32 tiles.
- FMA kernel: 256 threads, k-major LDS tiles, each thread a register tile in runs of 4x4; fp16 multiplies pairs of
  k with `llvm.amdgcn.fdot2`.
- Flex tile (`flex` 1, `modules/k1flex`): 256 flattened output positions x 128-256 channels on eight waves in two
  ping-pong groups. Its form follows the atom: `mfma16x32` is the gfx950 LDS-DMA tile (`k1flex.dma`: 64-channel
  steps by buffer-to-LDS DMA into two X and three W stages); `mfma16` is the gfx942 register-staged tile
  (`k1flex.reg`: 128-byte k-steps, 64 on the 16-bit 256-wide tile, the next step prefetched in registers, fast
  unmasked offsets on interior tiles, the loads spread over the compute phase). `k1flex.common` holds what both
  share.
- Flex step cost (`k1flex.reg`, as the original): a k-step's load offsets take one of two forms behind a uniform
  branch. A block whose rows all reach the input at every visited tap, on whole channel slices (for example an
  unpadded 3-D layer), adds the step's uniform delta to a per-row base: 6 VALU a step. Other blocks test each row's
  in-image tap bits: 22 VALU a step. The tap cursor advances by nested uniform compare-and-wrap branches, so a step
  that moves only the width tap costs an add and a compare. The gfx950 DMA tile takes the same branches at 128 and
  192 wide (28 VGPRs, within the 256 its one-a-CU blocks keep); the 256-wide tile keeps a select-based cursor: as
  branches, its two cursors spill it.
- Epilogue: each wave stages 16 or 32 rows of accumulators in an LDS strip and stores 16-byte output vectors where a
  strip row holds whole ones, element stores elsewhere. `cf` writes packed channels-first output in place through the strip
  in runs of positions of one channel: 16-byte vectors where a run is contiguous and aligned in the output
  (forward: within one image; backward data: the run's last dx offset checked, so stride phases and image
  edges fall back), elements elsewhere, as the original's channels-first epilogue. Split configs write fp32 partials
  through the output pointer, bound to the workspace. The gfx950 LDS-DMA flex tile at 256 / 128 columns, unsplit,
  stages each wave's 64 positions in the freed DMA stages (granules XOR-keyed by position) and stores whole 16-byte
  runs of a position's channels, as the original's; the 192-wide tile, split tiles and the gfx942 register-staged
  tile store four channels a lane from the accumulators.
- Addressing: 32-bit buffer offsets from a per-block 64-bit base (the block's first image); the applicability
  declines a block whose images, or a filter, span 2^31 bytes.
- Backward-data NaN fix-up: a per-thread probe and a rarely taken recompute pass (see Numerical precision); the
  phase's gather offsets wait in LDS so they are not live across the main loop. The flex tiles, whose DMA stages
  fill the LDS, park the fix-up's problem values in the lanes of one VGPR instead (read back with `readlane`): the
  256-wide backward-data tile compiles without spills to memory and joins the backward catalog.

**Knobs** (descriptor knobs; every config field is a knob, so candidates are distinguishable):

| Knob | Effect | Served where |
|---|---|---|
| `dtype`, `atom`, `bm/bn/bk`, `wm/wn`, `vec` | type, atom, tile, waves, channel vector | `vec` divides the reduction channels |
| `halo` | stage `bm` + the shift range once per channel chunk; every tap reads at an offset (with `cfx`: h x `bm` pixels) | unit stride, equal extents, shift range within 64 rows; with `cfx` any gather stride |
| `xcd` | XCD-contiguous block order; the XCD count is a launch integer (`xcds`), 8 on gfx950 | gfx942, gfx950 |
| `swz` | XOR-swizzled unpadded LDS rows read in 16-byte chunks | 16-bit, `vec` 8 |
| `dma` 2-4 | gfx950 buffer loads straight into a ring of LDS stages | gfx950 |
| `wdirect` | backward data: 1 reads the K T R S C/g filter in place (16-bit: output channels in pairs); 0 the staged `[g][tap][c][k]` copy | backward data; 1 needs a packed unreflected filter |
| `pack` 1 / 2 | 1: k-steps of whole taps (reduction channels below `bk`, dividing it); 2: the flat reduction (taps x channels end to end) | as named |
| `split` | split-K: a contiguous range of k-steps a block, fp32 partials for the fixed-order reduce; the planner sets the count (launch integer `splits`) | grids that under-fill the device |
| `flex` | the flex tile (above), its form by atom | gfx950 16-bit (`mfma16x32`), gfx942 (`mfma16`) |
| `patch` | 1: the patch view on the general loop; 2: the patch tile (16-bit; `bm` 32 and `wm` 1 tiles for it only); 3: col2im backward data | 1, 2: patch convolutions; 3: backward data where col2im does less work |
| `fuse` 2-16 | F small groups run as one block-diagonal group; `conv_igemm_expand` expands the filter in the workspace | fused groups of at most 64 channels each way |
| `cf` | packed channels-first output written in place | packed NCHW / NCDHW output |
| `cfx` | packed channels-first activations read in place: matrix-core tiles through the halo loop (`halo` 1 or 2, with `cf`), FMA tiles directly | 1-D (backward data: unit width stride), or pointwise same-size channels-first |
| `math` | `bf16x3` (three-bf16) or `xf32`; set only in the TF32-class descriptors | fp32 graphs |

**Host side** (engine spec in `JitkcConvIgemm.cpp`, planner in `JitkcConvIgemmFeatures.cpp`):
- Gates: the shared conv parse (every graph, node and tensor field), extents, padding, strides and dilations within
  32 bits; forward (`ConvolutionFwd`, `ConvolutionFwdPointwise`) and backward data only. Each config's own
  legality (vector divisibility, halo reach, patch and col2im views, LDS fit) is its descriptor applicability.
- Plan (`igemmPlan`): stages what a config does not read in place (activations to packed channels-last by the
  batched `conv_transpose` or by `conv_copy_strided`; the filter to K T R S C/g forward or `[g][tap][c][k]`
  backward data unless `wdirect`; convolution mode reflected through negative strides in the same copy), launches
  the GEMM, then the fixed-order `conv_split_reduce` for split configs and the copy-out for staged outputs. Every
  buffer comes from the plan's one workspace. A GEMM grid past one dispatch (2^32 - 1 work items along x, its row
  tiles) runs as batch slices: one launch per run of whole images, its N and the input and output pointers at the
  slice's first image, each applying the fused epilogue to its own images (the original launches row-tile ranges
  instead). Split-K and col2im plans, whose workspace spans the whole batch, and an image whose row tiles alone pass
  one dispatch are declined.
- Split-K (`igemmSplitsFor`, the original's analytic plan): split only a grid that under-fills the device (gfx9:
  under 2 blocks a CU, at least 2 k-steps a split, 8-wave blocks by their resident blocks; RDNA: under 1 block a
  WGP, 64 k-steps a split), at most 16 splits, partials within 1 GiB, grid z within 65535. A split config whose
  plan does not split is declined, so autotune times distinct plans only. Flex tiles take the tail split: the row
  tiles that fill whole rounds of the CUs run unsplit in one launch and the rest split in a second (split cost 20
  k-steps on the LDS-DMA form, 14 on the register-staged form), or every row tile splits, whichever costs fewer
  k-steps. A fused epilogue on a split plan runs on the reduce.
- Split reduce (`conv_split_reduce`, groups 1): each element adds its splits one after the other from +0, the
  original's `ConvIgemmReduce` order, so split sums are bitwise the original's. Lane groups (the grouped
  backward-weights reduce's power of two of the split count) would reassociate them, so the igemm planner never
  passes them. A packed channels-last output without a fused epilogue (every flex tail split, and plain split
  plans of NHWC graphs) is one run indexed like the partials, as the original walks it; the reduce takes it in
  rows of the widest 4 x 2^k elements (at most its 256 lanes x 4) dividing the run, so no lane idles. The rule is
  the shared host helper `splitReduceFullLaneRows` (`common/JitkcConvSplitReduce.hpp`), which conv_direct's and the
  group VALU backward-weights split reduces also call; it applies wherever y's strides are the partials' packed
  strides, the reduce runs groups 1 and no fused epilogue reads its coordinates. Rows of the
  output channels, which the walk rounds up to a power of two of lanes, leave a quarter of the lanes idle at 384
  channels and three eighths at 640 and 1280. A fused epilogue or a strided output keeps rows of the channels
  (the epilogue reads the channel coordinate).
- Fusion: the forward engine's `ConvolutionFwdPointwise` bundle applies the jitkc fused epilogue at each f32
  accumulator (coordinates n, k, z, p, q); split plans apply it on the reduce.
- Workspace: staged operands, split partials, col2im columns, the expanded filter of fused groups; nothing for an
  NHWC / K T R S C graph on an unsplit in-place config.

**Notable codegen choices:**
- Buffer resources are built from block-uniform values only (a waterfall scan over every catalog vector finds no
  per-lane resource), so loads need no `readfirstlane` loop.
- Branch-free load predicates (`buffer.masked`: an out-of-range offset reads hardware zero), a decode-once
  reduction cursor stepped by compare-and-wrap, and `std.index` magic division for the tap-packed and flat cursors.
- LDS-only barriers in the matrix-core loop.
- Integer launch values (`xcds`, `splits`) are i32 params; the SGPR budget (spills to VGPR lanes, never scratch)
  is a stated test budget per descriptor.

## Fusion

`jitkc:conv_igemm_fwd` (and the forward TF32-class siblings) apply a fused pointwise epilogue in every path that
writes y: the LDS-staged row epilogue and the channels-first epilogue at the accumulator, the FMA kernel's direct
store, and the split-K reduce (the GEMM writes its fp32 partials unchanged and the reduce applies the chain once to
each sum). Group fusion, halo, tap packing, DMA and the flex tiles alike: the channel is `g * (K / groups) +
column`. Backward data takes no epilogue. The epilogue chain is generated by jitkc's fusion layer
(`src/core/fusion.cpp`), not by the kernel; its fused cost against the bare convolution is not yet measured on
the port.

## Strengths and weaknesses

Measured on gfx942 (MI325X) with the jitkc-convs acceptance harness: real-model graphs of an internal corpus, each
side autotuned on a fresh cache, against the HIP original; speedup = original time / port time. These runs cover
the K1a core (atoms, tiles, halo, swizzle, DMA, tap packing, XCD order, the in-place backward-data filter, fusion);
the split-K, flex, patch, col2im, group-fusion, staging and channels-first forms are ported and validated for
correctness and await the same measurement.

| Direction | Graphs on both | Usage-weighted | Unweighted | Matched config (same tile on both) |
|---|---|---|---|---|
| Forward | 800 | 0.713x | 0.814x | 1.007x |
| Backward data | 576 | 0.741x | 0.870x | — |

- **The core is at parity or better:** where the original's autotuned winner has a twin in the port on a filled
  grid, the port runs 1.08x (forward) and 1.11x (backward data) faster.
- **The engine-level gap is the forms the core run lacked,** classified by the original's winning config:
  under-filled grids where the original splits K 0.73x, flex tiles about 0.75x, group fusion 0.32-0.37x, patch
  configs 0.48-0.85x (patchify layers down to 0.02x, where the original runs the patch tile), the original's staged
  transposed backward-data filter 0.92x. Each of these is a ported knob above.
- **Coverage:** the core run declined every non-NHWC graph (staging) and 16-bit backward data with an odd number
  of output channels a group (the in-place filter reads output-channel pairs); the staged forms serve both.
- **Roofline:** usage-weighted attained / attainable on MI325X, forward 34% (original 43%), backward data 28%
  (original 41%).

**Coverage-aware triage of the gap** (gfx942; every graph the port runs below 0.95x the original, joined with a
full-corpus cross-engine run of every hipDNN engine on the same GPU, autotuned, MIOpen off; another engine's time
scaled to the perf run by the original's time in both runs; real cost = min(port, other) - min(original, other),
usage-weighted, since the system runs the fastest engine; per-graph data in the lane's
`coverage/slow-shapes-gfx942.csv`):

1. **What the engine is for:** the general forward and backward-data engine, the floor every specialized engine
   only needs to beat (Why it exists).
2. **Is the gap real:** every slow graph is a layer of the internal real-model corpus; none is synthetic. 212 run
   in their model's own layout; the other 367 are the same layers forced to the other packed layout (no model
   runs them that way; they rank below every captured-layout graph).
3. **Does another engine cover it:** of the 212 captured-layout graphs, 170 are covered (an engine other than K1
   already beats the original): the direct engines (97), the explicit-GEMM providers hipBLASLt and rocBLAS (43),
   depthwise (24), stem, small-channel and narrow (6). Their K1 gap costs nothing in practice. This includes every
   slow grouped layer (group fusion) and the transposed-filter backward-data layers. 34 graphs are partial (another
   engine sits between the original and the port) and 8 are K1-best; the patchify layers (15) split 5 covered, 8
   partial, 2 K1-best; on 7 of the 8 partial ones another engine runs within 1.0-1.5x of the original.
4. **Where the real cost is:** 19.5 ms of usage-weighted model time over the 42 partial and K1-best graphs, 97% of
   it (18.9 ms) on wide-channel 3x3 and 3x3x3 16-bit layers (384-1280 channels, mid-size maps) where the
   original's winner is the register-staged flex tile; split-K accounts for 0.2 ms and the patch / col2im forms for
   0.24 ms. Ranked: the 3-D 384-channel 3x3x3 forward layers (14.1 ms, two shapes), the 640-channel 3x3 backward
   data at 64x64 (2.8 ms, K1-best), the 1280-channel 3x3 layers at 32x32 and 40x40 (1.1 ms).
5. **Decision:** the flex tile (ported, `flex` 1) is the fix to measure first; split-K and patch follow by real
   cost; the covered classes (group fusion, most patchify, transposed filter) are not optimised for K1's sake. The
   "covered" verdict assumes the jitkc ports of the covering engines run at their originals' speed; it is
   rechecked when those ports' acceptance runs land.

## gfx1250

- **Atom `wmma125`** (a knob value of its own, so gfx11 / gfx12 catalogs do not change): `std.wmma`'s gfx1250 family,
  16x16x32 for f16 / bf16 (`ka` 32, 16 elements a lane) and the exact-fp32 16x16x4 (`ka` 4, 2 a lane; fp32 graphs run
  on it natively, with no TF32 rounding and no permission needed). The kernel's matrix-core path reads the atom only
  through the `std.mma` contract, so it runs unchanged. Fragments load as one contiguous run a lane, as the original's
  `K1Wmma125` does: on 16-bit that is a K permutation the A and B fragments share, so products equal the hardware
  layout's (std.wmma header).
- **Catalog:** the original's gfx1250 KDPs reduce to 8 base tiles per 16-bit type and 7 for fp32, forward and
  backward data alike, plus 2 three-bf16 tiles on the K32 bf16 atom in the TF32 siblings. The constraint keeps
  `wmma125` on gfx1250 and off the forms the original's gfx1250 catalog never shipped (xcd, dma, flex, the dedicated
  patch tile 2; halo only with `cfx`).
- **Channels-first pointwise (the original's `cf=2`):** the original's one gfx1250 `cf=2` config (fp16 64x64x32, 2x2
  waves, vec 8: channels-first pointwise input and output, no staging) is the port's `cfx` form (channels-first input
  read in place through the halo loop) with `cf` 1 (channels-first output): `wmma125` admits `cfx` on that tile only.
- **`split_policy` (the original's `.nosplit` twins):** covered without a knob: every port split tile has its
  `split` 0 twin, which never splits.
- **Planner:** gfx1250 reports compute units, not WGPs; the split model counts them as the original's gfx1250 split
  model does (no WGP doubling). The FMA kernel's packed-half `v_dot2_f32_f16` is off on gfx1250 (it has no dot2).
- **Status:** every sampled gfx1250 config compiles with no spills (10 forward samples across dtype, `bk`, pack,
  swz and cf: 52-224 VGPRs, 15-32 KiB LDS). Not yet run on gfx1250 hardware or under the emulator.

## Numerical precision

- fp32 accumulation on every path: 16-bit products on MFMA / WMMA accumulate in fp32; fp32 runs on fp32 MFMA or
  FMA; one rounding to the output type. Split-K partials are fp32, added in split order before that rounding.
- **Split-K twins and accuracy.** The original's config with split policy 0 splits wherever the analytic plan does,
  its `.nosplit` twin (policy 1, every gfx9 matrix-core tile) never does; the port's `split` 1 is the plan and
  `split` 0 never splits. A split plan sums S shorter fp32 chains, about 1/sqrt(S) of one chain's rounding error, so
  on an under-filled fp32 grid `split` 0 is less accurate than `split` 1 in both engines alike; each port config is
  bitwise its own twin's (gfx950 pilot, plan-paired: fp32 5/5, bf16 59/59, f16 30/30 bitwise). Accuracy against the
  original has to pair `split` 0 with `.nosplit`, not with the policy-0 config that split.
- Deterministic: fixed tile order, no atomics; the device tests relaunch every config and compare bits.
- **NaN and infinity follow PyTorch.** Forward multiplies padding as zeros (PyTorch's zero-padded convolution does
  the same, so 0 x inf in a padded tap gives NaN there too). Backward data sums only the dy positions that exist:
  the stride-phase GEMM reads a tap past the dy edge as zero and multiplies it by the filter, which an infinite
  filter value turns NaN. Only a NaN output can differ from the in-range sum (0 x finite adds 0), so the epilogue
  folds each output into a per-thread probe (`probe + v x 0`, one fma), and a thread or wave whose probe is NaN
  rereads its outputs and rewrites each NaN one with the sum over in-range taps (on the staged filter, the
  channels-first dy and the split partials alike). Col2im sums existing positions by construction. Group fusion
  recomputes a NaN that the expanded filter's zero blocks make as the grouped sum. Measured cost of the backward
  fix-up on gfx942: none (per-graph geomean 0.997, graphs above 100 us 1.001, symmetric run-to-run noise).
- **Contraction:** the kernel's own float arithmetic is explicit: the FMA tile and the NaN recomputes use fused
  multiply-adds as the original's `__builtin_fmaf` / contracted HIPRTC code does, fp16 FMA uses `fdot2`, and
  matrix-core accumulation is unaffected. The fused epilogue's mul / add chains (jitkc's fusion layer) do not
  contract and use their own transcendental approximations, so fused outputs can differ from the original's in the
  last bits.
- **TF32-class siblings** (fp32 graphs only; `numerical_notes` `tensor_core`, as cuDNN states its TF32 plans, so a
  caller excludes them through cuDNN-compatible `deselect_numeric_notes`): `_tf32` runs three-bf16 (operands split hi + lo
  bf16; hi·hi, hi·lo and lo·hi accumulated in fp32; about 2^-16 a product) on the bf16 atoms of every matrix-core
  target; `_xf32` runs gfx942's xf32 MFMA on operands rounded to TF32 (nearest even; about 2^-11 relative an
  operand). The two forms are separate engines; the integration harness grades a TENSOR_CORE float output, both
  forms alike, with a TF32 term. The exact engines list no TF32-class config. Three-bf16 is the default on every
  GPU (one arithmetic on every family); `_xf32` is opt-in: it declines every graph unless
  `HIP_KERNEL_PROVIDER_JITKC_CONV_XF32` is set (`../common/JitkcConvXf32.hpp`; the conv_gemm siblings share the
  variable, and `../gemm/DESIGN.md` "What differs when xf32 is opted in" gives the precision and special-value
  differences, which hold here too: same operand rounding class, same split). Unlike the other three-bf16 engines,
  whose splits saturate (`convc.bf16` `hi_sat`), `_tf32` splits at its LDS store with the plain high part: a finite
  operand at or above bf16's overflow (3.3962e38) becomes hi = +-Inf, lo = -+Inf, and its outputs are NaN where fp32
  and PyTorch are finite. The main loop is VALU-bound (default tiles: 512 VALU against 24 MFMAs a loop on gfx942), so
  the saturation is not free there: its first form (+96 VALU a loop) ran 4-13% slower on gfx942 (execute medians,
  pointwise real-model fp32 layers: 0.885, 0.909, 0.914, 0.921, 0.955, 0.964); a one-`v_med3_f32` form (+16 VALU) is
  not measured yet.
- **Hardware effects:** gfx12's bf16 WMMA rounds C + sum(products) toward minus infinity at about fp32 precision,
  so long three-bf16 chains on gfx1201 drift slightly negative (the original is byte-identical: same instruction).
  gfx90a's f16 MFMA flushes denormal inputs. On gfx11 one near-zero bf16 forward element of a heavily cancelling
  1152-term reduction exceeds the integration harness's tolerance by 1.12x; the original engine gives the identical
  value (a tolerance-model gap, not a port difference).

## Comparison with MIOpen

The port's target is the HIP original; its standing against MIOpen is the original's (measured with autotune on a
1,998-shape subset of an internal real-model corpus, where K1 is the best hipDNN engine):

| MIOpen solver | Where | Approach | The original's measured standing |
|---|---|---|---|
| `ConvHipImplicitGemm{,3D}Group{Fwd,Bwd}Xdlops` (CK) | gfx90a+, RDNA | AOT template instances per tile | 1.2-1.6x faster on NCHW fp16 backward and forward on gfx950 / gfx942 / RDNA; 1.1-1.2x behind on some gfx90a fp16 shapes |
| `ConvHipImplicitGemmForwardV4R4/V4R5Xdlops`, `ConvAsmImplicitGemmGTCDynamic{Fwd,Bwd}Xdlops` | gfx908, gfx90a | older HIP and assembly implicit GEMMs | 1.2-1.4x behind on NCHW fp16 forward; ahead on backward data |
| `GemmFwdRest`, `GemmBwdRest` | all | im2col / col2im + rocBLAS | 1.5-5x faster where they are MIOpen's best |

K1 differs in kind: one source compiled at first use for the device in hand, runtime shapes, backward data by
stride phases rather than col2im, NCHW served without transpose solvers, and three dtypes on every architecture.

## Prior art considered

- **The hip kernel provider's K1** (`ConvIgemmCore.h`, `ConvIgemmFlex*.h`, `ConvIgemmPatch.h`): ported
  algorithm for algorithm (main loops, halo, swizzle, DMA ring, tap packing, stride phases, flex and patch tiles,
  col2im, split plan, catalog); its notable codegen choices (no waterfall descriptor, LDS-only barriers,
  branch-free predicates, magic-division cursors) carry over as jkl idioms.
- **rocKE's implicit GEMM:** the original took its dgrad techniques: decode once per tap, halo rows staged once per
  channel chunk (`halo`), XCD-contiguous block order (`xcd`), occupancy-driven 4x1 tiles.
- **hipconv:** its swizzled LDS tiles and its merging of small groups suggested `swz` and `fuse`.
- **CK:** studied by the original as the reference for tile shapes and pipelining; not linked, ported or used.
- **rocKE and FlyDSL ports of K1:** their ISA comparison identified the waterfall descriptor, the gfx12 barrier
  invalidate, branchy predicates and the stem cursor as costs; the port avoids all four. No code was copied.

## Next steps and deferred ideas

1. **Measure the full engine** (split-K, flex, patch, col2im, group fusion, staging, channels-first) against the
   original on gfx942, then gfx1201 and gfx950, with a written reason for every graph below 0.95x.
2. **Patch GEMMs at microsecond scale:** the patchify layers are the largest per-graph gap of the core run; the
   patch tile is ported and its matched A/B is next.
3. **Fused-epilogue contraction:** contract the fusion layer's mul / add chains (jitkc core) so fused outputs match
   the original's arithmetic.
4. **Group-fusion and split with channels-first output:** the original splits its `cf` and `fuse` configs; the
   port's twins run unsplit.
5. **Out-of-the-box selection and compile cost:** a per-config score from tile fit, waves, split plan and occupancy,
   and precompiled code objects for the common configs, so a grouped graph does not compile every candidate.
6. **Fragment read-ahead for `bk` 64 tiles** and the gfx90a forward pipeline (the original's open items).
7. **gfx1250, first hardware run:** the `wmma125` tiles were ported without hardware (section "gfx1250"); run the
   kernel-tree tests and the matched comparison with the original's gfx1250 engine.
8. **Split reduce time:** on gfx942 the reduce after flex and split-K tiles traced 1.1-1.3x the original's on four
   of five layer classes (rows of 384 and 640 channels among them). Full-lane rows are the planner's change; a
   matched trace of the same classes confirms or rejects them. Where it stays slower with every lane busy, the
   next suspects are the reduce's dependent split loop below its load depth (2 or 3 splits issue one load at a
   time) and its 81 VGPRs against the original's 9.

## Tests

- Kernel tree, `src/tests/engines/jitkc/conv/igemm/kernels/test_conv_igemm.cpp` (device, C API JIT vs an f64 CPU reference): every
  catalog config for the target in fp32, fp16 and bf16, forward and backward data, over 3x3 with tile edges, 1x1,
  few channels, narrow reductions, groups with stride, 1-D dilated and strided, 3x3x3, asymmetric padding with
  dilation and stride, groups of 8 and 4 channels, stride 2 to an output of extent 1, "same" layers for the halo
  and channel counts the k-steps do not divide; the written tensor poisoned first, each config relaunched for
  bitwise repeatability; backward data rerun with an infinite filter element and checked class by class (NaN,
  +inf, -inf) against the reference; images past element 2^31 per atom family.
- Kernel tree, `test_conv_igemm_k1b.cpp`: the staged, split, flex, patch, col2im, group-fusion, `cf` / `cfx` and
  TF32-class forms, with infinity-input class checks.
- Provider host tests, `TestJitkcConvIgemm.cpp`, `TestJitkcConvIgemmPlan.cpp`: the engine specs, admission per
  field, split plans, staging plans and workspace.
- Provider device tests, `TestGpuJitkcConvIgemm.cpp`, `TestGpuJitkcConvIgemmFused.cpp`,
  `TestGpuJitkcConvIgemmPlan.cpp`: match, prepare and launch through the engine against hipDNN's CPU reference,
  fused epilogues, staged and split plans, and the K1b twins of each base config (staged filter, split, patch view,
  patch tile, col2im, group fusion, `cf`, `cfx`, flex) on NCHW / NHWC / 1-D / pointwise / patch cases.
- Integration: engine-pinned external lanes (`ConvolutionFwd`, `ConvolutionFwdPointwise`, `ConvolutionBwd`
  bundles) per architecture.
- Budgets: `conv_igemm_*.test.json` (SGPR spills to VGPR lanes; no scratch, no VGPR spills) and goldens.
