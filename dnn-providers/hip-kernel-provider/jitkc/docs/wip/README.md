> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Interim documents

This folder holds working documents for early reviewers of jitKC. They describe where the project
stands, what it is meant to do, and which decisions are still open, so that reviewers can comment on
direction before the design settles.

## How these documents relate to the stable ones

- **The stable documents describe decisions that have been made.** The [project README](../../README.md),
  the [design](../design.md) and the [kernel development best practices](../kernel-best-practices.md)
  are the reference. Where an interim document and a stable one disagree, the stable one wins.
- **Interim documents describe plans and open questions.** Each one says what exists today, what is
  planned, and what is still undecided, and labels each clearly.
- **Interim documents are temporary.** When a question is settled, its outcome moves into a stable
  document (usually the design) and the interim text is removed or rewritten.
- **They do not repeat the stable documents.** They link to them for anything already decided.

## Index

| Document | Read it to |
|---|---|
| [Plan](plan.md) | **Start here.** See the goal, the MVP that lands jitKC in rocm-libraries, the new convolutions that follow it, and the longer-term phases, each with its gate |
| [Status](status.md) | See what works today, and what is not yet validated |
| [Open decisions](open-decisions.md) | Find each open decision, with its options and the current recommendation |
| [Requirements](requirements.md) | Review what jitKC must and should do as it grows: platform, targets, safety, interface, fusion, coverage and authoring |
| [Testing notes](testing-strategy.md) | Review the testing plans not yet decided: what the compiler, standard library, kernels and integrations must prove, references by kernel family, keeping CI green, and the work still needed. The decided strategy is [testing strategy](../testing-strategy.md) |
| [Standard library design](std-library-design.md) | Understand the purpose, structure and rules of the standard library (`std/`), and its plan |
| [Fusion design](fusion-design.md) | Understand today's fusion model, its limits, and the proposed direction for fused kernels |
| [Consumers and the descriptor](consumers-and-descriptor.md) | Understand the entry points, what the C API covers, how hipDNN and later consumers build on it, and the options for the next descriptor format |
| [Low-precision design](low-precision-design.md) | Review the proposal for fp8 (OCP and FNUZ), MX scales, fp6, fp4 and int4: types, conversions, scaling, matrix instructions, the standard library, tests and the work plan |
| [Profiling design](profiling-design.md) | See what profiling works on each platform and GPU, the metrics kernel work needs, and the plan: a runbook first, then a thin `jitkc-tools profile` |
| [Python interface](python-interface.md) | Review the future Python layer: the API, framework operators generated from descriptors, a framework plugin path, and the fast-launch plan |

## Commenting

Comments are most useful on the open decisions and on the gates in the plan. If a plan here
conflicts with something you need, say so: plans are cheaper to change before the work starts.
