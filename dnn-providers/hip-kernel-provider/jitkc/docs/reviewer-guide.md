# Reviewer guide

This page is for people reviewing jitKC. It explains what jitKC is, names its parts, shows how it plugs into
hipDNN, suggests a reading order, and lists the known gaps.

## What jitKC is

jitKC is hipDNN's internal just-in-time (JIT) kernel compiler. It takes two inputs:

- a **descriptor** (`.jitkcd.json`): the kernel's contract. It declares the parameters, the knobs and their legal
  values, constraints, applicability, launch geometry and fusion hooks.
- a **kernel source file** (`.jitkc`): a `code:` section in jkl, jitKC's kernel language (a source-compatible subset of Lua 5.4)
  ([kb/language/jkl.md](../kb/language/jkl.md)), that builds the kernel at compile time.

Given knob values, a target such as `gfx942`, and optionally a fusion request, jitKC produces an AMD code object
(HSACO) and the metadata needed to launch it. The same inputs always produce the same bytes.

Ahead-of-time (AOT) compilation is the same compile, run at build time instead of at plan build.

jitKC's first and only consumer is hipDNN, through the hip kernel provider. The provider builds jitKC only when
configured with `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`, which is off by default.

jitKC is a core library: it provides the tools to create kernels and ships no production kernel. The landing pull
request also adds one engine to the provider, `jitkc:rmsnorm`, built with jitKC. Further engines arrive in separate
pull requests, each with its kernels in the provider (convolution, the rest of normalization).

## The parts

| Part | Where | What it does |
|---|---|---|
| Compiler core | `src/` | The front end and its kernel-language interpreter (`src/jkl`), BIR (jitKC's intermediate representation), fusion, code generation through the LLVM C API, the final link through comgr |
| C API | `include/jitkc/jitkc.h` | The public interface: load, check, compile, cache, pack arguments, launch. Links no LLVM |
| Compile worker | `jitkc-worker` (`tools/jitkc_worker.cpp`) | A supervised process (time and memory limits, reduced environment) that runs every compile, so a compiler crash or hang never takes down the host. It runs with the host user's privileges; it is not a security sandbox |
| Command line | `jitkc` (`tools/jitkc.cpp`) | Compiles to files, checks knobs, enumerates variants; `jitkc hipdnn` writes hipDNN descriptor files, for JIT or prebuilt (`--aot`) |
| Standard library | `std/` | Layered kernel building blocks, written in the kernel language |
| Operation library | `ops/` | One definition per operation (RMSNorm, convolution, GEMM, ...): roles, references, tolerances, smoke problems |
| Developer tools | `tools/` | `jitkc-tools` (run, check and time one variant; resource budgets; LDS conflicts), determinism and boundary checks. Never in the compile path |
| Knowledge base | `kb/` | Language reference, playbooks, GPU facts and test policy, for agents and people |
| Test kernels | `tests/kernels/`, `tests/std/selftest/`, `tests/kernel_tree/` | jitKC's own small kernels, for its tests; `tests/kernel_tree/` is the kernel tree example, built through the package interface alone. No production kernel |

The [design](design.md) explains why the parts are separate and the rules that keep them apart.

## How it plugs into the hip kernel provider

hipDNN's plugin SDK has a kernel source kind `"jitkc"` for kernel descriptors (UKDs)
(`projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/Descriptors.hpp`). A UKD of that kind has
`"kernel_source": {"kind": "jitkc", "descriptor": "<name>.jitkcd.json"}`, and its metadata is the knob vector.

The SDK gives the source no `knobs` key. On the provider side (paths under
`dnn-providers/hip-kernel-provider/src/engines/jitkc/`):

- `adapter/JitkcKernelCode.{hpp,cpp}` is the adapter. It checks a UKD against a problem without compiling, compiles it
  at plan build through the C API, and launches it.
- An engine's pack matches graphs, binds tensors to kernel parameters and translates fused pointwise operations into
  a jitKC fusion request. One engine ships, `jitkc:rmsnorm` (`norm/`).
- The adapter is tested with jitKC's test kernel `rownorm`, which no engine ships
  (the provider's `src/tests/engines/jitkc/TestJitkcPrebuilt.cpp`): host cases read its descriptor from the test-kernel directory
  the jitKC package exports; device cases run on the objects of the provider's `jitkc:rmsnorm` engine in the product root.

The [hipDNN integration](hipdnn-integration.md) page covers the details.

## Suggested reading order

1. [Project README](../README.md): inputs, outputs, parts and entry points.
2. [Design](design.md): the decisions and the rule each implies. Push back on any rule you think is wrong.
3. [Code organization](code-organization.md): where things live, and the split between the client library and
   the compiler library.
4. [`include/jitkc/jitkc.h`](../include/jitkc/jitkc.h) and the [C API guide](c-api.md), then
   [`examples/c_api_vecadd/main.c`](../examples/c_api_vecadd/main.c).
5. [hipDNN integration](hipdnn-integration.md), then the provider files listed above.
6. [Command line](cli.md): build-time compiles, `jitkc hipdnn`, and prebuilt catalogs in CMake.
7. The compile pipeline: `src/core/compiler.cpp`, then `src/core/generate.cpp`, then
   `src/codegen/llvm_emit.cpp`.
8. Worker supervision: `src/worker/client.cpp`, `src/worker/process.cpp` and `tools/jitkc_worker.cpp`.
9. A small kernel and a kernel built from standard-library blocks: the test kernels `tests/kernels/rownorm/` and
   `tests/kernels/gemm_blocks/`; then `std/reduce.lua` and `std/block/gemm.lua`.
10. [Kernel development best practices](kernel-best-practices.md) and [`kb/AGENTS.md`](../kb/AGENTS.md).

## Building and testing

[Building and testing](building.md) has the prerequisites, the Linux and Windows steps, and fixes for common
problems; the [testing strategy](testing-strategy.md) has the test rules, prerequisites, tiers and oracles. In short:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DROCM_PATH=/path/to/rocm-sdk
ninja -C build
ctest --test-dir build -L nogpu             # no GPU needed
ctest --test-dir build -L '^gpu$'           # on an AMD GPU
```

The main CTest labels:

| Label | Meaning |
|---|---|
| `nogpu` | Runs without a GPU. This is the CPU gate |
| `gpu` | Needs a HIP device. Use `-L '^gpu$'`: `-L` is a regular expression, and plain `gpu` also matches `nogpu` |
| `slow` | Takes more than about 30 seconds. `-L nogpu -LE slow` is the quick loop |
| `kernel_tree` | The kernel tree example (`tests/kernel_tree`) |
| `jitkc` | Every jitKC test, and every `jitkc_aot_verify_*` check a host registers. Selects them in a host build such as the hip kernel provider's |
| `emulated` | A `gpu` test run on the rocjitsu emulator (`-DJITKC_TEST_EMULATOR=<profile>`) instead of a GPU |

GPU tests compile for and run on `JITKC_TEST_TARGET` (default `gfx1151`). Set it to your GPU. They take the lock
file `JITKC_GPU_LOCK` names (default `/tmp/jitkc-gpu.lock`; the environment variable of that name overrides it).

## Known gaps

- **GPU validation.** A scheduled GPU run of the test kernels on each supported family, and the adapter's device
  cases, are landing gates in the [plan](wip/plan.md).
- **Bundle files and the descriptor loader.** A prebuilt catalog ships its jitKC descriptor and
  `jitkc_modules/digests.json` beside the hipDNN descriptors; hipDNN's loader logs one warning for each per catalog
  load, because neither is a hipDNN descriptor type.
- **Stale JIT entries.** A `jitkc` UKD enters hipDNN's selector revision as `{"sha256": ""}`, so a kernel change
  relies on the author's `hipdnn.revision` bump and a compiler change is not caught
  ([D72](decisions.md#open)).
- **`metadata_knobs` with artifact fields.** `jitkc hipdnn --aot --artifact-fields` rejects a descriptor with
  `hipdnn.metadata_knobs`. No engine needs the combination yet.
- **Recorded codegen statistics.** Each kernel's recorded statistics (`<kernel>.golden.json`) come from one
  toolchain, a TheRock nightly with LLVM 24. jitKC also builds against LLVM 23, whose code differs; there
  `tools/golden.py` reports the toolchain mismatch with any difference.
- **Windows.** The compile worker and the full test suite are not validated on native Windows.

What lands, what follows and in which order is in the [plan](wip/plan.md); designs beyond it are listed under
[future work](design.md#future-work).
