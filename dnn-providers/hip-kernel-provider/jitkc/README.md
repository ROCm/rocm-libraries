# jitKC

jitKC (JIT Kernel Compiler) is an internal name; code uses `jitkc`.

> **Status: hipDNN's internal JIT kernel compiler.** jitKC compiles hipDNN's kernels at run time (JIT); its
> ahead-of-time (AOT) mode is the same compile path run at build time. Its first and only consumer is hipDNN,
> through the hip kernel provider. Reviewers: start with the [reviewer guide](docs/reviewer-guide.md).

jitKC is a GPU kernel compiler for AMD GPUs. You describe a kernel with a descriptor and a kernel
source file, choose knob values and a target GPU, and jitKC produces a code object (HSACO) together
with the metadata needed to launch it. You can compile ahead of time as part of a build, or on demand
at run time.

jitKC is designed for agent-driven kernel development. Its formats, diagnostics and tools are built so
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

jitKC is a core library: it provides the tools to create kernels and ships no production kernel and no engine.
Production kernels live with the library that ships them (in this repository, the hip kernel provider's
`jitkc:rmsnorm` engine, with convolution and further normalization engines in later pull requests). jitKC has three parts, kept
separate so that each can change without the others:

| Part | Directory | Role |
|---|---|---|
| Compiler | `src/`, `include/`, `tools/` | Turns descriptor, source, knobs and target into a code object |
| Standard library | `std/` | Reusable building blocks that kernels are built from |
| Knowledge base | `kb/` | Language reference, playbooks, GPU facts and tools |
| Test and example kernels | `tests/kernels/`, `tests/std/selftest/`, `examples/` | jitKC's own kernels, for its tests and documentation; `tests/kernel_tree/` is the kernel tree example, built through the package interface alone |

## Entry points

| Entry point | Use it to | It does not |
|---|---|---|
| `jitkc` (command line) | Compile kernels to files at build time, inspect intermediate forms, enumerate variants, and write hipDNN descriptor files | Launch kernels |
| `libjitkc` (C API) | Compile kernels on demand from your own library and launch them on your stream (`jitkcLaunch`, HIP graph capture included), or pack their arguments and compute their launch geometry for your own HIP calls | Choose, rank, tune, persistently cache or chain kernels |
| hipDNN | Use jitKC kernels inside hipDNN's graph API, with its engine selection, plans, caching and heuristics | |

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

## Using jitKC

The examples run from this directory, with jitKC built in `build/` (see [Building](#building)). They use the
example kernel in [`examples/vector_add/`](examples/vector_add/): `c = a + b`, with knobs `dtype` (`f16`, `bf16`,
`f32`) and `block` (64 to 512).

### Compile a kernel from the command line

```bash
# Check a knob vector for a target, without compiling
build/jitkc check examples/vector_add/vector_add.jitkcd.json --target gfx942 --knobs '{"dtype": "f16", "block": 256}'

# List the valid variants for a target
build/jitkc enumerate examples/vector_add/vector_add.jitkcd.json --target gfx942

# Compile one variant: writes out/vector_add.co (the code object) and out/vector_add.json (the launch metadata)
build/jitkc compile examples/vector_add/vector_add.jitkcd.json --target gfx942 \
    --knobs '{"dtype": "f16", "block": 256}' -o out/vector_add
```

Each command prints one JSON object with `"ok": true` or `false`. `enumerate` reports the size of the knob space
(12 vectors here, all valid on gfx942) and the valid vectors. A rejected vector names the reason:

```json
{
  "diagnostic": "knob 'block' = 100 is not in its domain {64, 128, 256, 512}",
  "ok": false,
  "stage": "knobs",
  "status": "unsupported"
}
```

`compile` also reports the symbol, the content key and the resource usage. The
[command-line guide](docs/cli.md) covers every command and option.

### Compile and launch from your program (C API)

Link `libjitkc` and include `jitkc/jitkc.h`. A minimal flow loads the kernel, sets knobs, compiles for the device's
target and launches on your stream:

```c
jitkcContextOptions_t options = {0};
options.structSize = sizeof(options);
jitkcContext_t* ctx = NULL;
jitkcContextCreate(&options, &ctx); /* compiles run in jitkc-worker, found beside libjitkc */

jitkcDiag_t* diag = NULL;
jitkcKernel_t* kernel = NULL;
jitkcKernelLoadFile(ctx, "examples/vector_add/vector_add.jitkcd.json", &kernel, &diag);

jitkcKnobs_t* knobs = NULL;
jitkcKnobsCreate(kernel, &knobs);
jitkcKnobsSetJson(knobs, "{\"dtype\": \"f32\", \"block\": 256}", &diag);
jitkcCheck(kernel, knobs, "gfx942", &diag); /* validates without compiling */

jitkcCompileOptions_t copts = {0};
copts.structSize = sizeof(copts);
jitkcArtifact_t* art = NULL;
jitkcCompile(ctx, kernel, knobs, "gfx942", &copts, &art, &diag);

jitkcArgs_t* args = NULL; /* runtime values, bound by the descriptor's parameter names */
jitkcArgsCreate(&args);
jitkcArgsSetPtr(args, "a", a);
jitkcArgsSetPtr(args, "b", b);
jitkcArgsSetPtr(args, "c", c);
jitkcArgsSetInt(args, "n", n);

uint32_t grid[3], block[3], lds = 0; /* the geometry, for a launch of your own */
jitkcArtifactLaunchDims(art, args, grid, block, &lds, &diag);
jitkcLaunch(art, args, stream, &diag); /* or let jitkc launch on your stream */
```

Every call returns a `jitkcStatus_t`; on failure, `diag` holds the diagnostic. The complete program,
[`examples/c_api_vecadd/main.c`](examples/c_api_vecadd/main.c) (CMake target `jitkc_example_c_api_vecadd`), adds
error handling, a fused variant, saving and reloading an artifact, and HIP graph capture. The
[C API guide](docs/c-api.md) explains each step, and [`kb/language/c-api.md`](kb/language/c-api.md) is the
call-sequence reference.

### Use jitKC kernels in hipDNN

jitKC is part of the hip kernel provider, and off by default. Configure the provider with
`-DHIPKERNELPROVIDER_ENABLE_JITKC=ON` (it needs the kernel ingestor, `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`, the
default). The provider build then:

- builds jitKC and stages its compile worker, `jitkc-worker`, beside the provider plugin (and installs it there);
- builds the generic adapter that matches, loads and launches jitKC kernels (JIT, AOT and prebuilt);
- compiles the prebuilt (AOT) catalog of each jitKC engine registered with the provider for the selected GPU
  architectures, and packs it with the provider's other kernels. Graphs the catalog covers run the prebuilt
  object; fused graphs and other knob vectors compile at plan build.

jitKC itself adds no engine: each engine lands in the provider with its kernels.

An engine's hipDNN descriptor files are generated from its jitKC descriptor, never written by hand:

```bash
build/jitkc hipdnn tests/kernels/rownorm/rownorm.jitkcd.json -o out/hipdnn --arch gfx942
```

writes the engine, knob, matcher, heuristic and dispatch descriptors, a descriptor pack with one entry per valid
variant (55 for the `rownorm` test kernel on gfx942), and the kernel sources the provider compiles from. Add `--aot` to compile the
variants into prebuilt objects. See [hipDNN integration](docs/hipdnn-integration.md) and
[`hipdnn`](docs/cli.md#hipdnn-hipdnn-descriptor-files) in the command-line guide.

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
