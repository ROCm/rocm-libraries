# jitkc

> **Status: hipDNN's internal JIT kernel compiler.** jitkc compiles hipDNN's kernels at run time (JIT); its
> ahead-of-time (AOT) mode is the same compile path run at build time. Its first and only consumer is hipDNN,
> through the hip kernel provider. Reviewers: start with the [reviewer guide](docs/reviewer-guide.md).

jitkc is a GPU kernel compiler for AMD GPUs. You describe a kernel with a descriptor and a kernel
source file, choose knob values and a target GPU, and jitkc produces a code object (HSACO) together
with the metadata needed to launch it. You can compile ahead of time as part of a build, or on demand
at run time.

jitkc is designed for agent-driven kernel development. Its formats, diagnostics and tools are built so
that an automated agent can write, check, test and optimize kernels, and so that people can read the
results.

## How it works

Every compile takes the same inputs:

- **a descriptor** (`.jitkcd.json`): the kernel's contract, covering its parameters, its knobs and their legal
  values, the constraints between them, the problems it accepts, its launch geometry and its fusion hooks;
- **a kernel source file** (`.jitkc`), whose `code:` section builds the kernel using the names the descriptor
  declares;
- **knob values**, which pick one variant;
- **a target** such as `gfx942` or `gfx11-generic`;
- optionally, **a fusion request**: pointwise operations to apply at one of the kernel's hooks.

It produces a code object and launch metadata: the symbol, the kernel-argument layout, the workgroup size,
launch-grid formulas, resource usage, and a content key. The same inputs always produce the same bytes.

jitkc has three parts, kept separate so that each can change without the others. Kernels are built
with them but are not part of them:

| Part | Directory | Role |
|---|---|---|
| Compiler | `src/`, `include/`, `tools/` | Turns descriptor, source, knobs and target into a code object |
| Standard library | `std/` | Reusable building blocks that kernels are built from |
| Knowledge base | `kb/` | Language reference, playbooks, GPU facts and tools |
| Kernels (not part of jitkc) | `kernels/` and `ported/`: separate kernel trees | Descriptor and source pairs built with the three parts above |

## Entry points

| Entry point | Use it to | It does not |
|---|---|---|
| `jitkc` (command line) | Compile kernels to files at build time, inspect intermediate forms, enumerate variants, and write hipDNN descriptor files | Launch kernels |
| `libjitkc` (C API) | Compile kernels on demand from your own library and launch them on your stream (`jitkc_launch`, HIP graph capture included), or pack their arguments and compute their launch geometry for your own HIP calls | Choose, rank, tune, persistently cache or chain kernels |
| hipDNN | Use jitkc kernels inside hipDNN's graph API, with its engine selection, plans, caching and heuristics | |

Every compile, on demand through the C API or ahead of time through `jitkc`, runs in a separate worker process
(`jitkc-worker`), so a failed compile never affects your application, and both paths produce the same bytes.

## Supported targets

| Family | Targets |
|---|---|
| RDNA | gfx1030–gfx1036, gfx1100–gfx1103, gfx1150–gfx1153, gfx1200–gfx1201 |
| RDNA generic | gfx11-generic, gfx12-generic |
| CDNA | gfx908, gfx90a, gfx942, gfx950, gfx9-4-generic |
| Datacenter wave32 | gfx1250 |
| GCN5 | gfx906 |

Each kernel declares which of these it supports, and declines others with a diagnostic that says why.

## Where to go next

- **People:** start with the [documentation](docs/README.md): the design, kernel development best
  practices, and guides. To optimize kernels or build up knowledge of a kernel family, read
  [kernel optimization and expertise](docs/optimization-process.md).
- **Agents:** start with [`kb/AGENTS.md`](kb/AGENTS.md). It routes each task to the pages and tools it
  needs.

## Building

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DROCM_PATH=/path/to/rocm-sdk
ninja -C build
ctest --test-dir build -L nogpu
```

The SDK must provide LLVM as a shared library with its C API headers, comgr, and nlohmann/json. See
[building and testing](docs/building.md) for the full prerequisites, the GPU tests, Windows, and fixes for
common build problems.
