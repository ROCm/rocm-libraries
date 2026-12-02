# Reviewer guide

This page is for people reviewing jitkc. It explains what jitkc is, names its parts, shows how it plugs into
hipDNN, suggests a reading order, and lists the known gaps.

## What jitkc is

jitkc is hipDNN's internal just-in-time (JIT) kernel compiler. It takes two inputs:

- a **descriptor** (`.jitkcd.json`): the kernel's contract. It declares the parameters, the knobs and their legal
  values, constraints, applicability, launch geometry and fusion hooks.
- a **kernel source file** (`.jitkc`): a `code:` section in jkl, jitkc's Lua-inspired kernel language
  ([kb/language/jkl.md](../kb/language/jkl.md)), that builds the kernel at compile time.

Given knob values, a target such as `gfx942`, and optionally a fusion request, jitkc produces an AMD code object
(HSACO) and the metadata needed to launch it. The same inputs always produce the same bytes.

Ahead-of-time (AOT) compilation is the same compile, run at build time instead of at plan build.

jitkc's first and only consumer is hipDNN, through the hip kernel provider. The provider builds jitkc only when
configured with `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`, which is off by default.

## The parts

| Part | Where | What it does |
|---|---|---|
| Compiler core | `src/` | The front end and its kernel-language interpreter (`src/jkl`, or the vendored Lua with `JITKC_FRONTEND=lua`), BIR (jitkc's intermediate representation), fusion, code generation through the LLVM C API, the final link through comgr |
| C API | `include/jitkc/jitkc.h` | The public interface: load, check, compile, cache, pack arguments, launch. Links no LLVM |
| Compile worker | `jitkc-worker` (`tools/jitkc_worker.cpp`) | A sandboxed, supervised process that runs every compile, so a compiler crash or hang never takes down the host |
| Command line | `jitkc` (`tools/jitkc.cpp`) | Compiles to files, checks knobs, enumerates variants; `jitkc hipdnn` writes hipDNN descriptor files, for JIT or prebuilt (`--aot`) |
| Standard library | `std/` | Layered kernel building blocks, written in the kernel language |
| Operation library | `ops/` | One definition per operation (RMSNorm, convolution, attention, ...): roles, references, tolerances, smoke problems |
| Developer tools | `tools/` | `jitkc-tools` (run, check and time one variant; resource budgets; LDS conflicts), determinism and boundary checks. Never in the compile path |
| Knowledge base | `kb/` | Language reference, playbooks, GPU facts and test policy, for agents and people |
| Kernel trees | `kernels/`, `ported/` | Native kernels by family (RMSNorm, the CDNA attention forward derived from FlyDSL, and direct, small-group and 3-D convolution) and the hip kernel provider's convolution kernels ported to jitkc. hipDNN's jitkc engines use RMSNorm, the attention forward and the two ported convolutions. Built with jitkc, not part of it |

The [design](design.md) explains why the parts are separate and the rules that keep them apart.

## How it plugs into the hip kernel provider

hipDNN's plugin SDK has a kernel source kind `"jitkc"` for kernel descriptors (UKDs)
(`projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/Descriptors.hpp`). A UKD of that kind has
`"kernel_source": {"kind": "jitkc", "descriptor": "<name>.jitkcd.json"}`, and its metadata is the knob vector.

On the provider side (paths under `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/`):

- `JitkcKernelCode.{hpp,cpp}` is the adapter. It checks a UKD against a problem without compiling, compiles it
  at plan build through the C API, and launches it.
- `packs/Jitkc*.cpp` are the per-engine packs: RMSNorm and convolution. Each matches graphs, binds tensors to
  kernel parameters, and translates fused pointwise operations into a jitkc fusion request.
- `PrebuiltOrJitKernelCode.hpp` lets an engine whose kernels also ship prebuilt share matching and dispatch with
  its jitkc port. The FlyDSL CDNA attention forward pack uses it for `jitkc:flydsl_sdpa_cdna`.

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
9. A small kernel and a kernel built from standard-library blocks: `kernels/norm/rmsnorm/` and the test kernel
   `tests/kernels/gemm_blocks/`; then `std/reduce.lua` and `std/block/gemm.lua`.
10. [Kernel development best practices](kernel-best-practices.md) and [`kb/AGENTS.md`](../kb/AGENTS.md).

## Building and testing

[Building and testing](building.md) has the prerequisites, the Linux and Windows steps, and fixes for common
problems. In short:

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
| `jitkc` | Every jitkc test, and every `jitkc_aot_verify_*` check a host registers. Selects them in a host build such as the hip kernel provider's |

GPU tests compile for and run on `JITKC_TEST_TARGET` (default `gfx1151`). Set it to your GPU.

## Known gaps

- **GPU validation.** The branch tip has not yet been validated on gfx950, gfx942 and gfx1151 (AOT objects, JIT
  fallback, the provider's jitkc lanes). It is a landing gate in the [plan](wip/plan.md).
- **The kernel language.** Kernel sources are written in jkl, a source-compatible subset of Lua 5.4
  ([kb/language/jkl.md](../kb/language/jkl.md)). jitkc's own interpreter (`src/jkl`, `-DJITKC_FRONTEND=jkl`) and the
  vendored Lua 5.4.7 (`third_party/lua`, `-DJITKC_FRONTEND=lua`, which may need third-party approval) both run it,
  with identical output (`tools/frontend_gate.py`). Removing the vendored Lua is the remaining step of the
  [open decision](wip/open-decisions.md#the-kernel-language-and-embedded-lua).
- **Bundle files and the descriptor loader.** A prebuilt catalog ships its jitkc descriptor and
  `jitkc_modules/digests.json` beside the hipDNN descriptors; hipDNN's loader logs one warning for each per catalog
  load, because neither is a hipDNN descriptor type.
- **`metadata_knobs` with artifact fields.** `jitkc hipdnn --aot --artifact-fields` rejects a descriptor with
  `hipdnn.metadata_knobs`. No engine needs the combination yet.
- **Generic targets with artifact fields.** An artifact names one processor, so `--artifact-fields` rejects
  `-generic` targets; list the processors instead.
- **Ranking.** A jitkc engine ranks after the shipped engines it overlaps until measurements justify otherwise.
- **LLVM 24 resource budgets.** The recorded budgets and codegen statistics come from LLVM 23. A
  register-allocation regression in LLVM 24 can push a kernel past its resource budget there.
- **Windows.** The compile worker and the full test suite are not validated on native Windows.

What lands, what follows and in which order is in the [plan](wip/plan.md); designs beyond it are listed under
[future work](design.md#future-work).
