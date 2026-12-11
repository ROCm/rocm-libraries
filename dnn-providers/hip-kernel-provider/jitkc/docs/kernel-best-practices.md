# Kernel development best practices

These practices describe what a well-designed jitkc kernel looks like. Use them when you write a new
kernel, port an existing one, or review a change. The language and tooling details are in the knowledge
base (`kb/`); this document is about design.

## Knobs

A knob is a compile-time choice that produces a different variant of a kernel: a tile size, a pipeline
depth, an algorithm option. Knobs are how one kernel source covers many problem shapes and GPUs, but every
knob has a cost. It multiplies:

- the number of variants, and therefore the size of any prebuilt catalog;
- compile time;
- the tuning data a heuristic needs before it can rank variants well;
- the number of configurations that must be tested;
- the amount of context a reader, human or automated, has to hold to understand the kernel.

**Rules:**

- **Every knob must earn its place.** Add a knob only when measurements show a meaningful gain on named
  problem shapes and GPUs, and record that evidence alongside the descriptor. A knob with no recorded
  benefit is a candidate for removal.
- **Reduce before you add.** For each candidate knob, try these first, in order:
  1. remove it;
  2. derive its value from other knobs or parameters;
  3. make it a runtime argument;
  4. split the kernel into separate algorithm families.
- **Prefer runtime arguments to compile-time values.** Problem sizes are runtime arguments. For
  convolution that means batch, channels, filters and spatial sizes; only filter geometry and stride may be
  fixed at compile time. Fix a value at compile time only when a measurement shows it pays for itself.
- **A disabled feature must cost nothing.** Prove it by comparing against a build with the feature
  compiled out, not by reading the code.
- **Give every knob a role:**
  - **semantic:** changes the result, for example data type, layout, causal masking or dropout;
  - **bucket:** limits which problems a variant accepts;
  - **tuning:** changes only performance.

  Only tuning knobs are candidates for automatic selection. A semantic knob that lowers precision belongs
  in a separate engine (see [Correctness and precision](#correctness-and-precision)).
- **Freeze the knob set before collecting tuning data.** Tuning measurements are tied to a kernel's
  identity. Changing the knobs or the variant list means a new identity and new measurements.

## Variants and catalogs

- **Provide a generic variant and specialized variants.** At least one variant accepts every legal
  problem. Specialized variants cover the shapes that matter most.
- **Keep catalogs broad.** Do not reduce a catalog to today's fastest variants; coverage matters as much as
  peak speed.
- **Select catalog contents from data.** Reduce the knobs, enumerate the variants, measure them across a
  representative set of problems, then choose a set that covers the problems, counting a variant as best
  when it is within measurement noise of the best. Remove redundant variants, and always keep the
  universal fallback.
- **Choose between prebuilt and on-demand compilation by size.** Prebuild when the variant set is small
  and stable. Compile on demand when the space is too large to prebuild, as with convolution, fused
  operations and quantization options. The same descriptor serves both, and both produce the same bytes.

## Correctness and precision

- **Support fp32, fp16 and bf16** for every kernel family.
- **Support NCHW and NHWC natively,** wherever the kernel has a layout.
- **Support tensors larger than 2 GiB,** with 64-bit indexing. Watch for 32-bit overflow in generic
  variants.
- **Give the same results on every GPU and family,** matching the semantics of cuDNN and PyTorch.
- **Never lower precision silently.** A variant that computes at lower precision is a separate engine
  that the user must enable explicitly; it is never chosen automatically.
- **Keep compute precision through fusion.** A fused epilogue computes at the precision the kernel
  declares, normally fp32.
- **Check every applicability field.** Each condition that limits the problems a kernel accepts gets a
  test proving the kernel declines when the condition fails.
- **Fail closed.** If an applicability condition cannot be evaluated, the kernel declines the problem.
- **Make fused prologues safe at padding and tile edges.** Values outside the valid region must stay
  zero after the fused operations.
- **Take tolerances from the tolerance policy,** not from constants in individual tests: the shared default
  table, or a row with its derivation in the kernel's own `<name>.test.json`.

## Performance

How an optimization is driven, recorded and turned into lasting knowledge of a kernel family is described in
[kernel optimization and expertise](optimization-process.md). In short:

- **Measure against the ceiling that binds:** memory, compute, or, on power-limited GPUs, the power-capped
  compute ceiling.
- **Journal every decision** in the family's `NOTES.md`, with the source of the idea and the evidence before
  and after, including ideas that were dropped.
- **Change the algorithm when tuning stalls** far from the ceiling, after estimating the candidates' data
  movement and compute.
- **Describe problems by shape class,** never by a customer's concrete dimensions.

- **Compare like with like.** A comparison uses the same features, problem shapes, GPU and timing
  method on both sides. A kernel that omits features is not faster just because it does less.
- **Report speedup as baseline time divided by jitkc time.**
- **Measure carefully:**
  - warm up, interleave the runs being compared, and run on an otherwise idle GPU;
  - lead with problems that do enough work to time reliably, and report absolute times alongside
    ratios;
  - time on native platforms. GPU timing through virtualization layers, such as WSL, can be unreliable;
  - when comparing with MIOpen, state its search mode, and note that some of its Winograd algorithms
    accumulate in fp16.
- **Set resource budgets.** Record each kernel's expected scratch use, spills and register counts, and
  check them on every change. The default is no scratch and no spills; a kernel that needs more records
  its limits, and why, in its own `<name>.test.json`. A compiler update can add scratch to a kernel without any source change;
  the budget catches it.
- **Treat kernels at the register limit as fragile.** A kernel that uses every available register can
  start spilling after a compiler update. Set occupancy deliberately, for example with a waves-per-EU
  limit, when it keeps the kernel stable.
- **Measure occupancy hints; do not assume them.** The same hint can speed up one kernel and slow down
  another.
- **Investigate large outliers immediately.** A result ten times worse than expected gets a root cause
  before anything else.

## Structure and source

- **Build from the standard library.** Do not re-implement reductions, random-number generation,
  conversions, buffer handling or matrix-multiply atoms inside a kernel. If a building block is missing,
  add it to the library so every kernel can use it.
- **Avoid raw hardware intrinsics in kernels.** Hardware-specific code belongs in the library's
  target-level building blocks. A kernel that needs an intrinsic directly documents why.
- **Expose fusion hooks.** Every output, and every input that can accept a prologue, offers a hook with
  full coordinates and a validity predicate. Kernels built from library blocks get these hooks
  automatically.
- **Keep the descriptor as the single source of truth.** The kernel source never restates parameters,
  knobs or launch formulas.
- **Write for the reader.** Kernels are read to debug them. Use clear structure, and comment only where a
  comment explains a reason.
- **Keep compiles deterministic.** The same inputs produce the same code object.

## Targets

- **Build RDNA kernels as generic code objects** (`gfx11-generic`, `gfx12-generic`) and CDNA kernels per
  chip.
- **Declare each kernel family's target set,** and test it on hardware for every target in that set.
- **Support GPUs without matrix cores** (for example gfx906 and gfx103x) with a vector-ALU or
  dot-product path, rather than declining them.
- **Test both wave sizes,** wave32 and wave64, on hardware.

## Delivery to hipDNN

- **Provide what heuristic training needs:** hipDNN descriptor files with matching knob fields, FLOP
  counts and correctness verdicts.
- **Ship reduced-precision variants as separate engines.**
- **Handle compile failures by declining.** When an on-demand compile fails, the engine declines the
  problem and hipDNN moves on to another engine. The host process is never affected.

## Open questions

These points are not settled yet:

- the minimum measured gain a knob must show, and how its evidence is recorded in the descriptor;
- a size budget for each engine's catalog, per GPU;
- how knobs for low-precision formats (fp8, MX scaling) fit these rules;
- when a specialized variant is worth a catalog slot compared with improving the generic kernel.
