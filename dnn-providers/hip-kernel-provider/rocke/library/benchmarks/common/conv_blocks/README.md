# Conv block microbenchmarks

A developer tool that measures the parts of a convolution kernel, not a whole
kernel on a shape. It is not a CTest entry and nothing it measures is
committed: times are printed and written to the output directory given on the
command line. What may be quoted elsewhere is a ratio (to a ceiling, or to a
base revision) from a run whose numeric checks passed.

## What a block is

- A **block kernel** emits one stage of a conv kernel with the shared helper
  calls the production builders make for that stage, and repeats only that
  stage in its timed loop.
- A **ceiling kernel** does the same amount of that one thing (bytes moved,
  LDS accesses, MFMAs) in the cheapest form, on the same grid with the same
  workgroup size and LDS footprint.
- The result of a block is its **ratio to ceiling**: ceiling time over block
  time per round, so 1.0 is "at the ceiling". Because both kernels run
  interleaved in one process, the ratio does not move with the device's clock
  or temperature, which is what makes two separate runs comparable.
- A block is built from a **config**: the knobs of an implicit-GEMM instance
  record (`tile`, `warps`, `warp_tile`, `vector`, `pipeline`, `epilogue`,
  `dtype`). `config.py` turns them into a real `ImplicitGemmConvSpec` and
  reads the atom, the LDS layout and the vector widths off it with the
  forward builder's own functions.

## Which helpers, and why these first

The instance lists (`dispatch/grouped_convolution_instances/`) decide. On
gfx950 `implicit_gemm` is the largest algorithm in every direction, and its
forward, dgrad and wgrad builders are the only conv builders assembled from
the shared helpers: the same loader, LDS layout, operand read, MFMA emission,
scheduling policy and epilogue classes in all three. The direct families
(`direct_nongrouped`, the depthwise and grouped variants) write their loads,
LDS traffic and stores as inline IR in each builder; the only helpers they
share with anything are `smem_load_fragment` and their own `_mfma` wrapper.
So a block built on the implicit-GEMM helpers is "measured once" for every
implicit-GEMM instance of three directions, and that is where the first
blocks go. `python -m benchmarks.common.conv_blocks configs` prints the tally
of configs behind the built-in ones.

| Block | Stage of the K loop | Helper calls it isolates | Ceiling |
|---|---|---|---|
| `tile_load` | global memory to registers to LDS, one K tile of A and B, then the publishing barrier | `CoalescedTileLoader.load` (the loop of every `mem` / `compv3` / `compv4` instance) | `load_floor`: the same bytes read 16 bytes per lane at the same addresses; no bounds select, nothing stored, no barrier |
| `lds_handoff` | registers to the LDS tiles, barrier, every operand fragment read back, barrier | `CoalescedTileLoader.store_lds`, `LdsLayout` through the spec, `_load_mma_operand`, `decode_mfma_lanes` | `lds_floor`: the same count of 16-byte LDS writes and reads and the same barriers, at addresses that cannot conflict; the fastest of its lane strides |
| `mfma_inner` | the MFMAs of one K tile on operands already in registers, accumulators carried by the loop | `_emit_mfma` (the atom's emission), `SchedulePolicy`, `decode_mfma_lanes`, `WarpGrid` | `mfma_peak`: the same MFMAs on the same operands back to back on one accumulator, loop control amortised |
| `epilogue_store` | accumulators to the output type to global memory | `CShuffleEpilogue.store` or `DirectEpilogue.store`, as the config selects | `store_floor`: the same bytes stored from a register that already holds the output type; the fastest of its store widths |

Why each ceiling is the right one:

- **`load_floor`.** A loader cannot move the tile with fewer or wider memory
  instructions, and it has to form the same addresses. What the block adds
  over the floor is exactly what the helper controls: the per-chunk
  descriptor call and its validity select, a narrower vector when the spec
  picks one, the LDS store and the barrier. The K extent is kept short so the
  operands stay cache resident; otherwise both kernels would time the
  memory's read rate and the helper's own work would disappear.
- **`lds_floor`.** Bank conflicts are a property of the addresses a wave's
  lanes use in one instruction. The floor gives every lane a private 16-byte
  slot at a fixed odd stride, which puts the lanes of every LDS phase on
  distinct address classes for a write and for a wide read; a host test
  checks that against the arch's LDS conflict model
  (`rocke.analysis.lds`). Its LDS allocation is as large as the block's, so
  both run at the same occupancy. Strides the model calls equally conflict
  free do not run equally fast on the device: on one built-in config a
  single fixed stride ran a few percent slower than the block's own layout,
  and the block read above 1.0. So `run` builds the floor at every odd
  stride up to 31 that the model admits for both tiles, races them against
  the block in a short mirrored measurement before the real one, and keeps
  the fastest as the ceiling (`ceiling_variant` in the row, the race in
  `ceiling_race`). A block whose layout is as good as the best stride reads
  1.0 within its interval.
- **`mfma_peak`.** The rate of the matrix unit for an atom depends on the
  device's clock under that load, so it is measured, not tabulated: the same
  MFMA stream with nothing between the instructions. What the block adds is
  what the K loop adds (one accumulator per atom position, a back edge per K
  tile, the pipeline's hints and priority).
- **`store_floor`.** With every workgroup storing, the store path is the
  limit; the floor is the rate that path sustains for the same bytes with no
  conversion, no LDS staging, no barrier and no bounds test. The repetitions
  rewrite one output tile so the stores stay cache resident. The widest
  store is not always the fastest: the width decides which lanes of a wave
  write one row, and on some tiles 8- or 4-byte stores write the same bytes
  faster than 16-byte ones (a direct epilogue slowed by added instructions
  then read above 1.0 against the 16-byte floor). So the floor is built at
  each width of 16, 8 and 4 bytes that gives a distinct plan, raced like the
  LDS floor, and the fastest is the ceiling.

Not covered, and why:

- **Split-K reduce** (`conv_fwd_split_k_reduce`, `conv_wgrad_workspace_reduce`).
  These are already standalone kernels of their own; a block would be the
  kernel itself against `load_floor` plus `store_floor`. Next in line.
- **The async memory-to-LDS loaders** (`AsyncTileLoader`, the `dtl` loop).
  No instance of the gfx950 lists selects them today.
- **The descriptor DAG** (`make_a_descriptor_dynamic` and the magic
  divisions). `tile_load` uses the pointwise descriptors, so the address
  arithmetic of a spatial filter is outside it. A change there is seen by the
  whole-kernel A/B below.
- **`prefetch_global_regs` and `unroll_k` loop forms.** They call the same
  loader methods the blocks cover (`load_global`, `store_lds`, `load`), in
  another order.
- **The direct families.** Their stages are not helper calls; see above.

## Numeric checks

Every arm (block, ceiling, base, control) is checked in the measuring run,
before and after its timing, on the workload it is timed on, with a
tolerance of zero at the config's element type:

- `tile_load`: the last K tile of A and B as left in LDS, bit for bit.
- `load_floor`, `lds_floor`: the per-workgroup sum of every dword read,
  against the sum computed from the inputs (random bits).
- `lds_handoff`: per thread, the sum of the dwords of every operand fragment
  its lane reads in the MFMA lane layout, so a fragment read into the wrong
  lane fails although the workgroup's sum is unchanged.
- `mfma_inner`, `mfma_peak`: the fp32 product of the operand matrices
  (integer-valued inputs, so every partial sum is exact).
- `epilogue_store`: the product in the output type; `store_floor`: every
  element written.

A row with a failed check has no ratio. A second guard times each arm at half
the repetition count: an arm whose time does not follow its loop (the
compiler folded it, or the launch dominates) is reported as `not_loop_bound`.

## Commands

From `rocke/library`, with `../platform/python` and `.` on `PYTHONPATH`:

```
python -m benchmarks.common.conv_blocks run -o OUT            # all blocks, built-in configs
python -m benchmarks.common.conv_blocks run --block lds_handoff --config '<record JSON>' -o OUT
python -m benchmarks.common.conv_blocks run --base REF -o OUT # base blocks from a git revision
python -m benchmarks.common.conv_blocks diff BASE_OUT HEAD_OUT
python -m benchmarks.common.conv_blocks export -o OUT         # no device: code objects, IR, hashes
python -m benchmarks.common.conv_blocks configs --top 10      # no device: commonest configs
```

- `run` prints one line per block and config (ratio to ceiling with its 95%
  interval, spread) and writes `conv_blocks.json`, the code objects and the
  LLVM IR of every kernel under `OUT`.
- `run --base REF` checks the revision out into a temporary worktree outside
  the repository, builds its blocks there with this package's block code
  (so the two arms differ only in the helpers), removes the worktree, and
  times head, ceiling, base and a control (the base loaded a second time) in
  one process in mirrored rounds. Verdict per block: `faster`, `slower`,
  `within noise` or `too noisy`, on the head-over-base time ratio against the
  control's noise band. `(same IR)` marks a block the change did not reach.
  `--base-tree DIR` uses an existing checkout instead.
- `diff` compares two finished runs through their ratios to ceiling. This is
  the two-worktree procedure: run once in each checkout (same device, same
  options), then diff the two output directories.
- Timing is `rocke.runtime.time_launches` ("block" protocol) in rounds of a
  mirrored order, each sample taken once the device has settled into the
  arm's load; the statistics are those of
  `benchmarks.common.attention_ab_stats`. MFMA-heavy blocks are the noisiest;
  raise `--rounds` when a row reads `too noisy`.

What a run can detect, at the default 24 rounds on a gfx950 device (planted
slowdowns of known size on the per-round noise of repeated runs of one
tree):

- `run --base`: a block that got about 2% slower reads `slower`; a change
  under 1.5% is usually not confirmed and a change of 1% never is (the
  noise band never goes below 1%). The 32x32x16 `mfma_inner` row is the
  exception: its band is about 2% wide, and it needs about 5% to read
  `slower` reliably.
- `diff` of two runs: about 3% (2% in most rows). Each run is normalised by
  its own ceiling, so the noise of two separate runs adds up.
- A change the method cannot confirm reads `too noisy`, never `within
  noise`: `within noise` means the measured change lies inside the noise
  band. Repeated runs of one tree read `within noise` or `too noisy`, never
  `faster` or `slower`.

`ab` uses the same verdict on a whole kernel; what it resolves depends on
how much that kernel's launches vary, which its control band shows.

## Whole-kernel confirmation

```
python -m benchmarks.common.conv_blocks ab --instance ID --base REF [--head REF] [--shape N,C,H,W,K] -o OUT
```

Confirmation only, for one catalog instance: that a part which got faster
made the whole kernel faster. No shape corpus and no sweep.

- `ID` is the instance id of `builders.common.conv_instances`
  (`<arch>/<direction>/<algorithm>/<dtype>/<hash>`, or the instance label).
- The launch plan of the instance is exported from the base revision and
  from the head (this tree, or `--head REF`), each in a subprocess that
  imports that tree's `rocke`, `kernels`, `dispatch` and `builders` with this
  checkout's instance harness, so a base that predates the harness works.
- Both arms and a control (the base's code objects loaded a second time) are
  checked against the float64 CPU reference before and after the timing, on
  the shape they are timed on, then timed in one process in mirrored rounds.
  Each output element must lie within its own error bound, computed from
  that arm's own launch plan (the rule of the per-instance check); for fp32
  and tf32 inputs, which have no such bound, the peak-relative bound of the
  `--verify` drivers applies. Two more rules apply. When both trees emit the same IR, the
  head's output must equal the base's and the control's bit for bit, before
  and after the timing (unless the base itself does not repeat its own bits,
  which the run reports). When the IR differs, the run prints how far the
  head's output is from the base's (largest and mean difference, relative to
  the base's largest and mean magnitude) next to the verdict, so a numeric
  change is seen beside a speed change.
- Verdict: `faster`, `slower`, `within noise` or `too noisy`, on the
  head-over-base time ratio with its 95% interval against the control's
  noise band. `[same IR as base]` marks a change that did not reach the
  instance.
- Default shape: the smallest shape the instance accepts that spans several
  workgroups (the harness's `smallest_shapes`), grown by doubling one extent
  at a time while the dispatcher still admits the instance: first the
  channels per group, until the reduction is long enough that the main loop
  outweighs a workgroup's prologue and epilogue, then outputs, image, batch
  and groups until a launch is long enough to time. `--shape` overrides the
  size on the instance's own filter geometry.

A sample is taken only after short chunks of the same launch agree with each
other: the device's clocks follow the load of the last tens of milliseconds,
so an arm that draws less power leaves the device faster for the arm timed
after it. This matters when the arms differ a lot; it is why a large change
comes with a wide control band.

## Adding a block

Add the builder and its ceiling to `block_kernels.py` with the shared ABI,
register a `BlockDef` naming the helper entry points the timed loop calls,
give `harness.py` the size of its output and its reference, and state the
ceiling's reasoning in the table above. `tests/test_conv_blocks_tooling.py`
then requires the block to call the helpers it names.
