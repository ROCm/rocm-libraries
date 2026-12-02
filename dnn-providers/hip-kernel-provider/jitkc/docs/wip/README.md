> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Interim documents

This folder holds working documents for early reviewers of jitkc. They describe where the project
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
| [Plan: land jitkc as hipDNN's kernel tool](internal-hipdnn-tool-plan.md) | **Start here.** See the current goal (hipDNN first, build-time AOT instead of DVC, JIT where wanted), the changes, the trial kernels and the order of work |
| [Status and roadmap](status-and-roadmap.md) | See what works today, what is in progress, and the ordered phases ahead, each with its gate |
| [Work areas](work-areas.md) | Pick a piece of work by area (compiler, hardware facts, standard library, descriptor and C API, kernels, tests, knowledge base, integrations), with its size and how to verify it |
| [Testing strategy](testing-strategy.md) | Review how the compiler, standard library, kernels and integrations are tested, the smoke, wide and full tiers, and the testing work still needed |
| [Low-precision design](low-precision-design.md) | Review the proposal for fp8 (OCP and FNUZ), MX scales, fp6, fp4 and int4: types, conversions, scaling, matrix instructions, the standard library, tests and the work plan |
| [Profiling design](profiling-design.md) | See what profiling works on each platform and GPU, the metrics kernel work needs and how to compute them, and the plan: a runbook first, then a thin `jitkc-tools profile` |
| [Requirements](requirements.md) | Review what jitkc must and should do: platform, targets, safety, interface, fusion, coverage and authoring |
| [Open decisions](open-decisions.md) | Find every open decision with its options and the current recommendation |
| [Consumers and the descriptor](consumers-and-descriptor.md) | Understand the entry points, what the C API covers, how hipDNN, tensor libraries and Python build on it, and the options for the next descriptor format |
| [Fusion design](fusion-design.md) | Understand today's fusion model, its limits, and the proposed direction for fused kernels |
| [Standard library design](std-library-design.md) | Understand the purpose, structure and rules of the standard library (`std/`), and its plan |
| [Python interface](python-interface.md) | Review the planned Python layer: the API, framework operators generated from descriptors, a vLLM plugin, and the fast-launch plan |
| [hipTensor](hiptensor.md) | See how a tensor library would use the C API directly, how it builds fusion requests, and which of its needs are met today |

## Commenting

Comments are most useful on the open decisions and on the gates in the roadmap. If a plan here
conflicts with something you need, say so: plans are cheaper to change before the work starts.
