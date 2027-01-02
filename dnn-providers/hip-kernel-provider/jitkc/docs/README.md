# jitKC documentation

New to jitKC? Start with the [project README](../README.md), which explains what it is and how its
parts fit together.

| Document | Read it to |
|---|---|
| [Reviewer guide](reviewer-guide.md) | Review jitKC: what it is, its parts, how it plugs into hipDNN, a reading order, and the known gaps |
| [Design](design.md) | Understand the decisions that define jitKC, why they were made, and the rules they imply for anyone changing the code |
| [Kernel development best practices](kernel-best-practices.md) | Learn what a well-designed kernel looks like: knobs, catalogs, correctness, performance, structure, targets and delivery |
| [Kernel optimization and expertise](optimization-process.md) | Learn how kernels are optimized (correctness first, ceilings including the power-capped one, bottleneck classification, levers, avoiding local maxima), how decisions are journaled and traced to sources, and how expertise in a kernel family is built in stages |
| [Building and testing](building.md) | Build jitKC on Linux or Windows, run its tests, and fix common build problems |
| [Testing strategy](testing-strategy.md) | See the test rules, prerequisite tests, allowed skips, tiers and budgets, where each tier runs, and each layer's oracle |
| [Decision registry](decisions.md) | Find each decision with its rationale, date, status and what enforces it, and the open questions |
| [Code organization](code-organization.md) | Find your way around the source tree, directory by directory, and see how the libraries are layered |
| [C API](c-api.md) | Compile kernels on demand from your own library and launch them on your HIP stream; includes a complete example program |
| [Command line](cli.md) | Compile, check and enumerate kernels with `jitkc`, write hipDNN descriptor files, and build prebuilt catalogs in CMake |
| [hipDNN integration](hipdnn-integration.md) | Understand how jitKC kernels become hipDNN engines, compiled at plan build or ahead of time |
| [Interim documents](wip/README.md) | Read the [plan](wip/plan.md) (the MVP that lands jitKC, then the longer term, each item with its gate), the [status](wip/status.md), the open decisions and the designs still in progress |

The language and API references, playbooks and GPU facts are in the knowledge base. Start with
[`kb/AGENTS.md`](../kb/AGENTS.md), which routes each task to the right pages; it serves agents and people
alike.

## Reviewers

Start with the [reviewer guide](reviewer-guide.md). It explains what jitKC is, how it plugs into hipDNN, and
gives a reading order through these documents and the code. What is planned, and in which order, is in the
[plan](wip/plan.md).
