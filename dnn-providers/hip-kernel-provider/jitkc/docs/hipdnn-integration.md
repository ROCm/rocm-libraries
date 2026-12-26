# hipDNN integration

hipDNN describes work as graphs and chooses an engine for each graph. jitKC kernels become hipDNN engines
through hipDNN's kernel provider (the hip kernel provider) and its descriptor-driven kernel ingestor. This page
explains what each side does today, and what is planned. The code on the hipDNN side lives in hipDNN's plugin
SDK and in the hip kernel provider, outside this directory. jitKC itself ships no engine and no production kernel:
each engine, with its kernels, lands in the provider on its own.

## The division of work

| jitKC | hipDNN and its kernel provider |
|---|---|
| Describes each kernel once, in its descriptor | Matches graphs to engines, and binds graph tensors to kernel parameters |
| Generates hipDNN's descriptor files from it (`jitkc hipdnn`) | Loads the descriptor files, ranks variants with its heuristics, and builds plans |
| Compiles a variant, with a fusion request, at plan build (C API) or at build time (`jitkc --aot`) | Decides what to fuse, builds the fusion request, owns caching and plan serialization |
| Provides launch helpers: argument packing and launch geometry | Loads the code object and launches it on the plan's stream |

## The `jitkc` kernel source kind

hipDNN's plugin SDK knows several kinds of kernel source for a kernel descriptor (UKD). The `jitkc` kind
names a jitKC descriptor, relative to the descriptor pack (KDP) that lists the UKD:

```json
{"name": "rownorm.dtype=f16_block=64_vec=1",
 "kernel_source": {"kind": "jitkc", "descriptor": "rownorm.jitkcd.json"},
 "metadata": {"block": 64, "dtype": "f16", "vec": 1}}
```

The UKD's metadata **is** the knob vector. hipDNN's plugin SDK (1.3.0) gives a `jitkc` source no `knobs` key and
refuses one as unknown; knob choice at run time (L3) is later work. The provider compiles:

1. the full knob vector in `jitkc_artifact`, for a prebuilt UKD (below);
2. otherwise the UKD's metadata without the `jitkc_*` fields.

Every artifact knob and every metadata field outside `jitkc_*` must be a knob the descriptor declares, with a
string, integer or bool value the knob accepts. The provider declines a UKD that breaks this, at kernel match and
at plan build, with a warning that names the kernel and the field. It never compiles the descriptor's default in
the field's place.

The compile cache key uses the same vector. A `jitkc` source is a kernel's single `kernel_source`: the descriptor
loader refuses a multi-launch UKD (`sources`) with a `jitkc` launch, because the provider compiles and launches one
jitkc kernel per UKD. Give each launch a UKD of its own. The descriptor must resolve inside the descriptor tree it
was loaded from; a path that leaves the tree is refused.

## What `jitkc hipdnn` generates

From a jitKC descriptor with a `hipdnn` section, [`jitkc hipdnn`](cli.md#hipdnn-hipdnn-descriptor-files)
writes:

- the engine descriptor (UED), knob metadata (KMD), kernel matcher (UMD), heuristic (UHD) and dispatch (UDD);
- a KDP with one UKD per shipped variant: every valid knob vector that the descriptor's catalog filter keeps, or
  the variants a per-target catalog file lists;
- for on-demand compiles, copies of the descriptor, the kernel file and every imported module, so the output
  directory compiles on its own;
- a manifest of inputs and outputs, and optionally a dependency file for the build system.

No hipDNN descriptor is written by hand: the knob fields, the variants and the engine's knob list all come from
the jitKC descriptor.

## Compiling at plan build (JIT)

With JIT descriptor files, the provider compiles each variant when hipDNN builds a plan that uses it. An engine
that ships no prebuilt object still gets its descriptor files from the build, never from the repository:
`jitkc_add_aot_catalog(... AOT_SELECT none)` runs `jitkc hipdnn` without `--aot` at build time
([prebuilt catalogs in CMake](cli.md#prebuilt-catalogs-in-cmake)).

1. **Matching.** For a candidate UKD, the provider checks the knob vector's constraints, the parameters' facts
   and the descriptor's applicability for the graph's problem and the device, through the C API, without
   compiling.
2. **Prepare.** It compiles the knob vector, plus a fusion request if the engine fused pointwise operations, for
   the instance's target: the UKD's `jitkc_target` when it carries one (a generic target such as `gfx11-generic`
   that contains the device's processor), else the device's processor. An instance is never retargeted, and a
   `jitkc_target` the device cannot run declines the UKD. The compile runs in `jitkc-worker`, a supervised process beside the provider library,
   so a compiler crash or hang cannot take down the application. Compiled artifacts are kept in memory by
   descriptor, knobs, target and fusion request.
3. **Launch.** It packs the kernel arguments from the artifact's layout, evaluates the grid and workgroup size,
   and launches with `hipModuleLaunchKernel` on the plan's stream.

### Decline on compile failure

If a compile fails, for any reason (an unsupported knob, an error in the kernel code, a code-generation error, a
worker failure, or no worker available), the provider:

- logs a warning naming the kernel, the target and the diagnostic;
- declines that UKD (`NOT_APPLICABLE`), so hipDNN moves on to the next candidate rather than failing the plan;
- remembers the failure for the rest of the process, so the same knob vector is declined at matching time
  without another compile.

A malformed descriptor or kernel file is a different case: it is reported as an invalid value.

With no worker available, a UKD that needs a compile is declined at matching time, before any compile. Every jitKC
integration lane sets `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` (an engine does not repeat it in its
`LANE_ENVIRONMENT`): a missing or unrunnable worker then does not decline, so the plan build's compile fails and
the case fails instead of being skipped.

## Prebuilt kernels (AOT)

`jitkc hipdnn --aot` compiles variants for each listed target at build time
([the command line](cli.md#prebuilt-aot---aot) has the full contract). In CMake,
[`jitkc_add_aot_catalog`](cli.md#prebuilt-catalogs-in-cmake) runs it as a build step with correct dependencies.

**Prebuilt UKDs.** One KDP per target, `<kernel>.<arch>.kdp.json`, lists UKDs of the `hsaco` kind, one
content-keyed code object per variant. This is the form the hip kernel provider's descriptor packer packs: the
packer moves each object into the target's kernel pack and rewrites the UKD's source to the `kpack` kind, with
the object's SHA-256 and its argument signature. The UKD's metadata is unchanged.

**Two KMD fields link a prebuilt UKD to jitKC.** Both are strings with the default `""`, so JIT UKDs omit them:

| Field | Holds |
|---|---|
| `jitkc_artifact` | The artifact's launch metadata: argument layout, grid, workgroup, symbol, target, content key and the full knob vector the object was compiled from. Build paths are removed |
| `jitkc_descriptor` | The bundled jitKC descriptor, relative to the KDP |

**A third KMD field names a JIT UKD's generic target.** When a listed target is generic, `jitkc hipdnn` declares
`jitkc_target`, a string with the default `""` that, like the two above, is matcher-only and never a knob. A generic
target's JIT UKDs are in a KDP of their own, `<kernel>.<generic>.jit.kdp.json`, whose `arch` lists the generic
target's members, as its prebuilt KDP's does; each UKD carries `jitkc_target`, the generic target, which the
provider compiles it for on every member. A JIT UKD without it compiles for the device's processor.

| Field | Holds |
|---|---|
| `jitkc_target` | A JIT UKD's compile target, a generic target. Empty or absent: the device's processor |

With the two prebuilt fields the provider launches the prebuilt object without starting `jitkc-worker`, after checking that the
artifact's symbol and target match the UKD and the device and that its argument layout matches the object's. A
fused graph compiles the artifact's knob vector from `jitkc_descriptor` at plan build, as JIT does. Knob vectors
the build does not compile (`--aot-select defaults`) ship as `jitkc` UKDs in `<kernel>.kdp.json`, beside the
bundle. A catalog too large to carry the metadata in every UKD can use `--no-artifact-fields`; its objects then
load through a pack's own prebuilt path.

**Drift checks.** `--verify` checks the output against the descriptor and the manifest's object digests at build
time, and `jitkc_aot_verify_<NAME>` repeats the check as a CTest, so an object changed after the build fails it.
It also fails a UKD whose metadata outside `jitkc_*` is not a knob vector the descriptor accepts, so a shipped
catalog cannot carry one the provider would decline.

**Loader messages.** The bundle's `<kernel>.jitkcd.json` and `jitkc_modules/digests.json` are not hipDNN
descriptor types, so hipDNN's descriptor loader logs one warning for each when it loads the catalog. These two
warnings per engine are expected.

The same descriptor serves both modes, and both produce the same bytes.

## The generic adapter

With jitKC enabled, the provider carries the parts every jitKC engine uses and no engine of its own: the adapter
that matches, loads and launches `jitkc` and prebuilt UKDs (`JitkcKernelCode`), the discovery of `jitkc-worker`
beside the plugin, the JIT, AOT and prebuilt paths described on this page, and `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT`.
They are tested with jitKC's test kernel `rownorm` (`tests/kernels/rownorm`), which no engine ships: host cases read
its descriptor from the test-kernel directory the package exports (`JITKC_TEST_KERNELS_DIR`); device cases run on
the objects of the provider's `jitkc:rmsnorm` engine, staged into the product root.

## Adding an engine

An engine is its kernels, its descriptors and its native adapter, in the provider, in a directory of its own
(`src/engines/jitkc/<family>/.../<engine>/`). One file there, `hkp_engine.cmake`, registers it: `hkp_jitkc_engine()`
declares its descriptor, its build-time catalog and its integration lane, and `hkp_jitkc_pack()` builds its native
adapter into the plugin. Registration is gated only by `HIPKERNELPROVIDER_ENABLE_JITKC`, and adding an engine edits
no shared file. The signatures, the directory convention, instance ranking, the compile definitions its tests get,
order rules and support claims are in the provider's [jitKC engines](../../docs/jitkc-engines.md) page. Each engine declines graphs outside its kernel's scope (for
example, a data type or layout it does not serve) and logs the reason.

## How applicability works

Each engine has a small native C++ adapter in the provider (a "pack"), registered under the symbols the
descriptor's `hipdnn.symbols` names:

- **graph match:** recognizes the graph pattern (for example, a convolution followed by pointwise operations),
  checks every field of the graph, and binds graph tensors to the kernel's parameters;
- **kernel match:** for each UKD, evaluates the jitKC descriptor's constraints, facts and applicability with
  the problem's values, through the C API;
- **score:** orders the candidates until a trained heuristic model exists. The provider registers an interim
  ranking under this symbol (specific entries before generic ones); the engine's own score is its tie-break;
- **dispatch:** compiles (JIT) or loads (AOT) and launches;
- for fused graphs, the pack translates hipDNN's pointwise modes into a jitKC fusion request.

The packs use hipDNN's native escape hatch for engines whose matching is not yet declarative.

**Planned:** declarative matching generated from the descriptor. hipDNN descriptor files would carry the
applicability expressions translated into hipDNN's own expression form, and the binding of graph tensors to
parameters, so one generic adapter in the provider replaces the per-engine packs. A new kernel would then reach
hipDNN with no C++ changes. Kernel chains, such as a kernel and its merge pass, would be expressed as engine
recipes in the descriptor's hipDNN section. See [future work](design.md#future-work).

## Building it

jitKC is optional in the hip kernel provider and off by default:

| Flag | Effect |
|---|---|
| `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON` | Builds jitKC, the generic adapter and the engines registered with it. Requires `-DHIPDNN_ENABLE_KERNEL_INGESTOR=ON` |

When it is on:

- the provider links jitKC's client library, which contains no LLVM;
- `jitkc-worker` is built into, and installed into, the same directory as the provider plugin, where the client
  finds it; `JITKC_WORKER_PATH` overrides the location. On Linux the installed worker finds the SDK's `libLLVM`
  and comgr through its `RUNPATH`, relative to the plugin directory (`$ORIGIN`-based only: no path of the build
  machine). Installed outside the SDK prefix, set `LD_LIBRARY_PATH`; the supervisor forwards it to the worker,
  except under secure execution. On Windows the worker
  delay-loads comgr and `LLVM-C.dll` and loads them by absolute path from its own directory, the SDK directories
  relative to the plugin, the host's loaded HIP SDK, or the SDK's `bin` and `lib\llvm\bin` directories
  (`JITKC_ROCM_PATH`, `ROCM_PATH` or `HIP_PATH`, absolute only), in that order, never through `PATH` (see
  [Building](building.md#windows-notes-and-pitfalls));
- jitKC's own tests are built only with `-DHIPKERNELPROVIDER_JITKC_TESTS=ON`; GPU tests run on `JITKC_TEST_TARGET`.

## Using the generated descriptors

hipDNN loads extra descriptor trees from directories named in the environment. To try JIT descriptors without
installing them, write them into a directory and point `HIPDNN_DESCRIPTOR_RUNTIME_DIR` at it:

```bash
build/jitkc hipdnn <tree>/<family>/<kernel>/<kernel>.jitkcd.json -o /opt/site/jitkc-descriptors/<kernel> --arch gfx1151
export HIPDNN_DESCRIPTOR_RUNTIME_DIR=/opt/site/jitkc-descriptors
```

`HIPDNN_DESCRIPTOR_RUNTIME_DIR` adds descriptors beside the provider's shipped ones; it never replaces them.
`HIPDNN_DESCRIPTOR_PATH` adds more roots. On Linux, hipDNN ignores these variables in a secure execution
environment. The engine names in the descriptors must match engines the provider registers.
