> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Fusion design

Fusion runs pointwise work next to a core operation in one kernel: a bias and activation after a
convolution, a scale before a GEMM, a quantization after a normalization. Intermediate tensors never
make a round trip through memory. Every consumer wants this: hipDNN, tensor libraries (for example a
contraction's `α·acc + β·C` epilogue) and Python. The principles are recorded in the
[design](../design.md#10-fusion-is-available-to-every-consumer); this page describes the current model,
its limits, and the proposed direction.

The language-level details of today's model are in [`kb/language/fusion.md`](../../kb/language/fusion.md).

## The current model

**The kernel declares and calls hooks.**

- The descriptor declares hooks in `fusion.prologues` and `fusion.epilogues`. Each hook names the
  parameter it sits on, the coordinates the kernel passes, the coordinate that runs across vector lanes,
  and the compute precision.
- The kernel calls the hook at the right point, for example
  `v = jitkc.epilogue("y", v, {row = r, col = c})`. With no fusion attached, the call emits nothing.
- Kernels built from standard-library blocks call hooks for every element they produce, so they are
  fusable with no fusion-specific code.

**The consumer sends a fusion request** (`jitkc.fusion/v0`, JSON, passed with the compile options):

- for each hook, a linear chain of operations: arithmetic, minimum and maximum, and activations such as
  ReLU with clip and slope, clamp, ELU, softplus, swish, GELU (exact and tanh forms), sigmoid, exp, log
  and square root;
- for each operation, one operand at most: a constant, a runtime scalar, or a tensor indexed by the hook's
  coordinates with strides (a stride of 0 broadcasts);
- extra parameters the chain needs. They are appended to the kernel arguments, and the artifact metadata
  reports their offsets, so launchers bind them by name.

**The compiler fills the hooks.**

- One emitter fills every hook of every kernel; no kernel is written per fusion.
- Contiguous operands become vector loads; broadcast operands become one scalar load.
- A per-lane `valid` predicate keeps values outside the valid region unchanged, so padding stays zero.
- Computation happens at the hook's declared precision.
- The request is part of the content key, so each fused variant is cached separately.

A standalone `pointwise` kernel applies a request to a single 2-D tensor. It serves as the unfused
baseline when measuring a fused epilogue.

## What the current model enables, and its limits

**It enables:**

- a core operation followed by an activation, bias, scale or residual add;
- per-channel scale prologues, such as a multiply before a convolution;
- runtime scalars;
- on-demand compiles, one per distinct fusion pattern (problem shapes do not cause recompiles);
- prebuilt variants for common chains;
- one kernel identity, knob space and set of tuning data per kernel, whatever is fused into it.

**Its limits:**

| Limit | Effect |
|---|---|
| Chains only, no graphs | No fan-out or fan-in, such as `act(x) * gate(x)`; no multi-input pointwise graphs |
| No side outputs | Cannot also write the pre-activation for training, or a second result |
| No reductions | No absolute-max for low-precision scaling, no row statistics |
| No structural change | A hook cannot change tiling, add stages or insert cross-thread work |
| Partial vocabulary | No compare, logical or select operations; no backward activations; no power, modulo, trigonometric or index-generation operations |
| Fusion applicability not published | A consumer cannot ask whether a kernel accepts a request without compiling it; hipDNN engines hard-code it |
| Tuning ignores fusion | Knobs are tuned unfused; fusion adds register pressure, which can cost performance on some shapes |
| Pointwise-only graphs | Only the minimal 2-D standalone kernel exists |

## Runtime-generated and recipe kernels

### Generating kernels at run time

A consumer can already generate a descriptor and kernel source as strings and compile them with
`jitkc_kernel_load` and `jitkc_compile`. The generated source can import the standard library, compiles in
the worker, is content-keyed and binds parameters by name.

This is not yet a supportable way to fuse:

- **No stable identity.** Each generated kernel is new, so applicability, tuning data, heuristics and
  prebuilt catalogs do not carry over.
- **No correctness story.** Each generated kernel would need its own reference and tests.
- **No enforced composition contract.** Blocks must agree on how values, layouts, coordinates, `valid`,
  LDS and barriers pass between them. The standard library defines these rules, but the compiler does
  not yet check them.
- **Hard to debug.** Generated source must be captured as a reproducer.
- **Unknown cost.** Register pressure and resources of an arbitrary composition are known only after
  compiling.

### Recipe kernels

A recipe kernel is a program that assembles standard-library blocks according to a graph specification,
rather than a fixed `code:` section. Examples: a GEMM main loop, a pointwise epilogue graph and a
reduction; attention as GEMM, online softmax and GEMM; residual add, RMSNorm and quantization.

- **Strengths:** any structure (reductions, extra stages, retiling, multiple outputs), and one mechanism
  for both "fusion" and "new kernel".
- **Costs:** identity, applicability and tuning must be derived for each composition; they are
  essentially on-demand only; they are harder to validate.

## Recommended direction: one mechanism at two scales

The fusion request becomes an input to the kernel program, not only to the hook emitter. The `code:`
section is already a compile-time program that receives knobs.

1. **Hooks remain the stable contract for the common case.** Pointwise prologue and epilogue graphs,
   side outputs and terminal reductions go through declared hooks. The descriptor keeps owning
   applicability and knobs, so tuning stays per kernel.
2. **A kernel program can read the request and adapt its structure** with standard-library blocks, for
   example adding a cross-workgroup reduction when an epilogue requests one. This stays within one kernel
   identity.
3. **Recipe kernels come later.** Their identity is the recipe plus the blocks it uses, their knob space
   is derived from those blocks, and they are compiled on demand.

## What each layer needs

| Layer | Additions |
|---|---|
| Inputs | **Fusion request v1:** a consumer-neutral pointwise and reduction graph with cuDNN operation semantics, multiple inputs and outputs, per-node compute types, and a canonical form for the key. **Descriptor:** each hook's index space and vector axis, output hooks for side outputs, hook capabilities (operation set, maximum nodes, operand forms, reductions allowed), and recipe identity for composed kernels. |
| Compiler | A graph emitter (fan-out, fan-in, side outputs); reduction contributions from epilogues; access to the request from kernel code; hook introspection; an admission check that needs no compile; stable names for fusion parameters and outputs. |
| Language | Values returned from device `if` blocks, so composed control flow merges values cleanly. Loop-carried values already exist. |
| Standard library | Every block exposes hooks with coordinates and `valid`; reduction blocks usable from epilogues; the value and layout hand-off contract, enforced. |
| Tools | A reference evaluator for any pointwise and reduction graph; `jitkc-tools run --fusion` extended to graphs; resource budgets that include fused cases; reproducer bundles with generated source. |
| Consumers | hipDNN: a graph partitioner that produces requests, in place of per-engine C++. Tensor libraries: requests built from α, β and elementwise operators. Python: requests from a traced region or a user epilogue. |

How each consumer builds requests, and where the line sits between the core and consumers, is in
[consumers and the descriptor](consumers-and-descriptor.md#fusion-layering).

## Open questions

These are tracked in [open decisions](open-decisions.md):

1. How far toward recipe kernels to go, and when.
2. How a recipe kernel's identity, applicability and tuning are defined: derived from its blocks, or
   registered as its own kernel family.
3. The fusion request v1 format.
4. Tuning with fusion: a heuristic feature for the fusion, or tuning again for common patterns.
5. Prebuilt fused kernels: a fixed set of common patterns per engine, or on-demand only.
6. The β = 0 rule for scaled inputs.
