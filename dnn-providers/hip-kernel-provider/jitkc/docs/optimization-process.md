# Kernel optimization and how expertise is built

This document explains how jitkc kernels are made fast, and how the team's knowledge of a kernel family
grows from a first survey into a body of evidence that guides every later decision. It is written for
engineers, whether or not they work with automated agents. The agents follow the same process; their
step-by-step instructions are in the knowledge base ([`kb/AGENTS.md`](../kb/AGENTS.md), the
[optimization loop](../kb/playbooks/optimization-loop.md) and the `jitkc-optimize-kernel` skill).

## The loop at a glance

Optimization runs in short cycles. Each cycle tests one idea and leaves a record, whether the idea worked or not.

1. **Start from what is known.** Read the family's notes: its findings, its catalogue of techniques and its
   decision journal.
2. **Establish correctness and an oracle.** A passing test against a reference, and the best available baseline
   timed on the same GPU with the same method.
3. **Bound the regime.** Compute the ceilings the kernel cannot beat: memory traffic, arithmetic, and on some
   GPUs the power limit.
4. **Classify the bottleneck** from evidence: compiler output, timing ablations, hardware counters, power and
   clock.
5. **Form one hypothesis** that targets the bottleneck, cite where the idea came from, and write it down before
   changing anything.
6. **Check the compiler first**, then measure on the GPU, and compare with the baseline in the same session.
7. **Decide** to keep, drop or park the change, and record why.
8. **Promote** what was learned to the level where it applies.

The rest of this document explains each part and the reasoning behind it.

## Correctness and the oracle come first

No performance work starts until the kernel passes its correctness tests on the target GPU. A fast kernel that
computes the wrong result has no value, and a change that is measured before it is checked can hide a bug behind
a speedup.

The second prerequisite is an **oracle**: the best existing implementation of the same operation, such as a
vendor library or a hand-written kernel. The oracle is timed on the same GPU, with the same shapes, data types and
timing method as the jitkc kernel. Where its source or code object is available, its instruction mix is
recorded too. The oracle answers two questions: how fast is fast enough, and how the faster implementation
reuses its data. A published number for another GPU or another method does not replace this measurement.

## Bound the regime: three ceilings

Every kernel is limited by something. Before tuning, compute the limits that apply to the exact problem:

- **The memory ceiling.** The bytes the kernel must move to and from memory, divided by the sustained bandwidth
  of the GPU. No kernel can finish faster than this.
- **The compute ceiling.** The arithmetic the kernel must do, divided by the sustained rate of the units that do
  it (matrix units for matrix-heavy kernels).
- **The power-capped compute ceiling.** On some GPUs, matrix-heavy kernels draw so much power that the GPU
  reduces its clock to stay inside its power limit. The compute ceiling at the maximum clock is then out of
  reach, and the real ceiling depends on how much energy the kernel spends per useful operation.

Together, the first two form the classic roofline model (S. Williams, A. Waterman, D. Patterson, "Roofline: An
Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM 52(4), 2009). The
roofline assumes the GPU runs at its maximum clock. That assumption fails on power-limited parts.

**An example.** On the AMD Instinct MI300A (gfx942), matrix-heavy bf16 convolution kernels run at the 550 W
socket power limit with the graphics clock near 1.35 GHz; the maximum is 2.1 GHz. A loop that does nothing but
bf16 matrix instructions on data held in registers, under the same power limit, holds about 1.71 GHz and reaches
about 784 TFLOP/s, roughly 80% of the nominal peak. That loop's rate is the power-capped ceiling: the most a
matrix-heavy kernel can reach when it spends almost no energy moving data. The convolution kernels run at a
clock about 20% lower than the loop's because of the energy their data movement costs. Measured against the
nominal peak, their gap looks like a problem of issuing instructions faster; measured against the peak at their
own clock, they look nearly finished. The power-capped ceiling shows what is really there: a gap that remains, and
that closes only if the kernel moves less data on chip.

The ceiling is measured once per GPU model and data type, and recorded in the knowledge base with the method used
([`kb/gpu/gfx942.md`](../kb/gpu/gfx942.md), [`kb/gpu/cdna-profiling.md`](../kb/gpu/cdna-profiling.md)). Results
are reported against the ceiling that binds, alongside the time and the speedup over the oracle.

**The admission gate.** Before a change is attempted, its author states the target, the current gap to the
binding ceiling, the share of the time the change can affect, and the most it could recover. Changes that can
recover only a percent or two do not justify the measurement effort unless many of them are known to add up.

## Classify the bottleneck from evidence

Three kinds of evidence answer different questions, and one never stands in for another:

| Evidence | Answers | Does not prove |
|---|---|---|
| Numerical: tests against a reference | Does the kernel compute the operation? | Speed |
| Compiler: instruction listings, register and memory usage | What was built? | Latency, bandwidth or overlap |
| Physical: timing, hardware counters, power and clock | What did the GPU do? | Correctness or intent |

On RDNA GPUs used for development, hardware counters are not part of the workflow. The bottleneck is classified
from the compiler output and from **ablations**: variants with the global loads removed, with every workgroup
reading the same tile, or without the epilogue. If removing the loads barely changes the time, the kernel is not
limited by memory.

On CDNA GPUs, hardware counters add direct evidence. Counts are turned into **ratios per matrix instruction**
so that they can be compared across shapes and variants:

- L2 read requests per matrix instruction (on-chip traffic from the vector caches to L2);
- LDS instructions per matrix instruction, and the share of LDS cycles lost to bank conflicts;
- vector and scalar ALU instructions per matrix instruction;
- the share of time the matrix units are busy, and the share of wave time spent waiting;
- the L2 hit rate, and the bytes read from memory.

Each ratio is compared with what the kernel's tiling predicts. A ratio far above the prediction points at the
mechanism. Power and the graphics clock are sampled during the timed run. A per-platform profiling procedure is
[future work](design.md#future-work); the counters and ratios every optimization needs are summarized in
[`kb/gpu/cdna-profiling.md`](../kb/gpu/cdna-profiling.md).

## Levers for each bound

| Bound | Recognized by | Levers |
|---|---|---|
| Memory bandwidth | Time near bytes / bandwidth; a variant without loads is much faster | Move fewer bytes: more reuse per tile, better traversal order, fusion, narrower data types where permitted, L2-friendly placement of workgroups |
| Compute | Matrix units busy at full clock; power below the limit | Better instruction mix: wider matrix instructions, fewer non-matrix instructions in the loop, more overlap |
| Power-capped | Power at the limit, clock well below maximum, matrix units busy for that clock | Less energy per useful operation: fewer L2 requests and LDS reads per matrix instruction, operands reused from registers, algorithms that read each input fewer times |
| Latency | Long waits, low occupancy, matrix units idle | More waves or more independent work per wave, deeper prefetch, software pipelining |
| LDS | Many LDS instructions per matrix instruction, bank conflicts | Layout changes (padding, swizzle), wider LDS reads, fewer round trips through LDS |
| Launch | Very short kernels, fewer workgroups than compute units | More work per workgroup, fusion, persistent or stream-K schedules |

The power-capped row needs one more word. Moving data costs energy roughly in proportion to how far it travels: a
register access costs little, an L2 access much more, and a memory access more still (M. Horowitz, "Computing's
energy problem (and what we can do about it)", ISSCC 2014, doi:10.1109/ISSCC.2014.6757323). A kernel can
therefore be limited by compute in time while being limited by data movement in energy (J. W. Choi, D. Bedard,
R. Fowler, R. Vuduc, "A Roofline Model of Energy", IPDPS 2013, doi:10.1109/IPDPS.2013.77). Under a power limit,
energy sets the clock, and the clock sets the time.

## Avoiding local maxima

Tuning knobs (tile sizes, wave counts, pipeline depths) improves a kernel within its algorithm. When the
algorithm itself is the limit, more tuning finds nothing, and every small step looks like a stop sign. The process
guards against stopping there:

- **Measure the gap to the right ceiling.** A kernel at 95% of its compute ceiling at its own clock can still be
  far from the power-capped ceiling. Without the right ceiling, a large gap looks like none.
- **When knobs stop helping and the gap is large, find the mechanism.** If the last rounds of tuning moved the
  time by less than measurement noise while the gap remains large, identify what binds: inputs read once per
  filter tap, a fixed number of LDS round trips per matrix instruction, a workspace pass, arithmetic the
  algorithm requires. If the mechanism belongs to the algorithm, change the algorithm.
- **Keep an algorithm portfolio per family.** Each family's notes list the algorithms and techniques that
  could compute its operation, with their data-movement and compute profiles, where each applies, and where it
  is implemented. For convolution this includes direct convolution, implicit GEMM and its input-reuse
  variants, Winograd and FFT ([`kb/playbooks/conv.md`](../kb/playbooks/conv.md)).
- **Estimate before building.** For a candidate algorithm, estimate the bytes per output, on-chip traffic per
  matrix instruction, arithmetic and workspace for the shape class before writing it. Build the candidate whose
  estimate removes the binding mechanism.
- **Explore structurally different candidates.** Neighbours of the current design (another tile size, another
  unroll factor) share its limits. "Three structurally different designs, each within noise" is a reason to
  stop; three tile sizes are not.

## Recording what was learned

Knowledge is kept next to the code it describes. Each operation family has one `NOTES.md` file covering every
algorithm in it: Winograd, implicit GEMM and depthwise convolution are all in the convolution notes, because a
technique found in one algorithm often improves another ([kernel directory convention](design.md#kernel-directory-convention);
policy in [`kb/policy/notes.md`](../kb/policy/notes.md); template in
[`kb/templates/NOTES.md`](../kb/templates/NOTES.md)). Each file has four parts:

- **Scope and members**: the operation, the kernels in the family, the target GPUs and the knowledge-base pages
  it relies on.
- **Findings**: short, durable statements, each with its scope, an evidence label (verified by a stated method,
  sourced from a cited document, or unverified) and citations. Findings are revised in place as evidence
  improves.
- **Techniques and algorithms**: the family's portfolio, with each technique's data movement and compute, when
  it applies, where it is implemented, its status and its sources.
- **Decision journal**: a dated, append-only list of hypotheses. Each entry records the hypothesis, where the
  idea came from, the bound it targets with the numbers that justify it, the evidence before the change, the
  change, the evidence after, the decision (keep, drop, park or open) and why, follow-ups, the
  knowledge-base pages that informed it and the questions the knowledge base could not answer.

Ideas that failed are recorded as carefully as ideas that worked: they stop the next engineer from repeating
them, and the reason they failed is often the most useful finding.

**Sources are traceable.** Every idea names where it came from: a knowledge-base page and section, another
kernel (repository, path and commit), an internal report (title, owner and date), an external paper (authors,
title, venue and year, DOI or arXiv identifier, and the section or figure used), or reasoning from a model of the
hardware, stated as such and written out. A finding resting on reasoning alone stays unverified until a
measurement confirms it.

**No customer data.** Notes describe problems by shape class, such as "3-D convolution, large spatial extent,
3x3x3 filter, bf16", never by the concrete dimensions of a customer's workload. They contain no machine-specific
paths or host names.

**Findings move upward when they generalize.** A finding states its scope (algorithm, targets, data types, shape
class) and stays in the family notes until it proves to hold more widely. Then it moves up: to a playbook in the
knowledge base, or, for a fact about the hardware, to the GPU's page with its
evidence label. Reusable code follows the same path into the standard library.

## How expertise in a family is built

Expertise in a kernel family is built in stages. Each stage has an exit criterion, so it is clear when the next one
can start. Convolution serves as the worked example; the same stages apply to any family.

### Stage 1: survey

Start broad and shallow. Collect the existing implementations (vendor libraries, open-source kernels, earlier
internal work) and the literature, and catalogue the algorithms.

For convolution, the catalogue covers:

- **direct convolution**, computing each output from its inputs (J. Zhang, F. Franchetti, T. M. Low, "High
  Performance Zero-Memory Overhead Direct Convolutions", ICML 2018);
- **explicit lowering to a matrix product** (im2col), which copies each input once per filter tap;
- **implicit GEMM**, which forms the matrix product's operands on the fly without the copy (S. Chetlur et al.,
  "cuDNN: Efficient Primitives for Deep Learning", arXiv:1410.0759, 2014; NVIDIA CUTLASS, "Implicit GEMM
  Convolution"), and its variants: input-reuse schemes (x-halo staging, and ring buffers along y or z), tap-outer
  shifted 1x1 products, split-K and stream-K decompositions with deterministic reductions;
- **Winograd** minimal filtering, which trades multiplications for transforms (A. Lavin, S. Gray, "Fast
  Algorithms for Convolutional Neural Networks", CVPR 2016);
- **FFT** convolution, whose arithmetic does not grow with the filter size (M. Mathieu, M. Henaff, Y. LeCun,
  "Fast Training of Convolutional Networks through FFTs", ICLR 2014; N. Vasilache et al., "Fast Convolutional
  Nets With fbfft", ICLR 2015);
- **channel-blocked depthwise** convolution, which is bound by bandwidth.

Each algorithm gets a first data-movement and compute profile. The full catalogue, with references, is in
[`kb/playbooks/conv.md`](../kb/playbooks/conv.md).

*Exit criterion:* the family's techniques catalogue lists every known algorithm with its profile, where it
applies, whether it is implemented, and its sources.

### Stage 2: baselines against ceilings

Define the shape classes that matter (for convolution: 2-D and 3-D, filter size, stride, channel counts,
grouping, data type) and measure the best existing implementation for each class against its ceilings: memory,
compute and, where it applies, the power-capped ceiling.

*Exit criterion:* for every shape class, the gap to the binding ceiling is known, and the classes are ranked by
the time there is to gain.

### Stage 3: deepen per algorithm

For the algorithms that serve the largest gaps, profile in depth: counter ratios per matrix instruction, power
and clock, registers and occupancy. Each hypothesis becomes a journal entry with its source, its bound and its
evidence. Work specific to one algorithm is journaled in that algorithm's notes, for example implicit GEMM's
input-reuse schemes in the implicit GEMM notes.

*Exit criterion:* for each algorithm worked on, the binding mechanism is identified with evidence, and either a
change has closed the gap or the journal records why the algorithm cannot.

### Stage 4: distil

Review the journals and write what they established as findings at the family level: which algorithm wins in
which regime and why, which levers work on which GPU, which ideas were dropped and what bound them. Update the
techniques catalogue with measured profiles and status.

*Exit criterion:* a new engineer can choose the algorithm for a shape class, and predict roughly how close to its
ceiling it can get, from the family's notes alone.

### Stage 5: promote

Move what applies beyond the family into the knowledge base: hardware facts to the GPU pages with their evidence
labels, general practices to the playbooks. Move reusable code (input-staging schemes, reductions, epilogues)
into the standard library, so every kernel benefits from a fix in one place.

*Exit criterion:* the family's notes contain only what is specific to the family; nothing general is stranded
there.

### Measuring progress

Progress in a family is measured by:

- **the fraction of shape classes within a stated margin of their binding ceiling** (for example 80%), tracked
  over time;
- **how often the knowledge base drives decisions**: the share of journal entries whose hypothesis came from
  the knowledge base or the family's notes rather than from ad hoc reasoning, and the number of knowledge-base
  gaps that journal entries report and that are later closed;
- **repeat avoidance**: how rarely a dropped hypothesis is tried again without new evidence.

The stages repeat. A new GPU, data type or algorithm reopens the survey for that area, and the journals and
findings from earlier rounds make each new round shorter.

## Where things live

| What | Where |
|---|---|
| Family notes (findings, techniques, journal) | `kernels/<family>/NOTES.md`, e.g. [convolution](../kernels/conv/NOTES.md) |
| Notes policy and template | [`kb/policy/notes.md`](../kb/policy/notes.md), [`kb/templates/NOTES.md`](../kb/templates/NOTES.md) |
| The loop, in detail | [`kb/playbooks/optimization-loop.md`](../kb/playbooks/optimization-loop.md) |
| Family playbooks and algorithm catalogues | [`kb/playbooks/`](../kb/playbooks/) |
| GPU facts, power and clock behaviour, counters | [`kb/gpu/`](../kb/gpu/) |
| Counters and ratios for CDNA | [`kb/gpu/cdna-profiling.md`](../kb/gpu/cdna-profiling.md) |

The notes files are checked automatically: `kb/tools/check_kb.py` verifies their sections, that every
repository path they cite exists, and that they contain no machine-local paths. Shape hygiene and the quality of
citations are checked in review.

## Related documents

- [Kernel development best practices](kernel-best-practices.md): what a well-designed kernel looks like.
- [Design](design.md), [§14](design.md#14-the-knowledge-base-drives-the-optimization-loop): why the knowledge
  base drives the optimization loop.
