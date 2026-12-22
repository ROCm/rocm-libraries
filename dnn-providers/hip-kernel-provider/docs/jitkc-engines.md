# jitKC engines in the hip kernel provider

jitKC ([README](../jitkc/README.md)) is a core library: it compiles kernels and ships none. Every engine whose
kernels it compiles lives in the provider, in a directory of its own, and registers itself with one file,
`hkp_engine.cmake`. Adding an engine edits no engine list and no pack table.

The whole mechanism is gated by `HIPKERNELPROVIDER_ENABLE_JITKC` alone. No option gates a family or an operation.
With the option off, the provider builds exactly as without jitKC. `src/tests/scripts/check_jitkc_isolation.py`
checks that jitKC appears only behind that gate and that the provider uses it only as a package. It runs as a
pre-commit hook and as the CTest test `hkp_jitkc_isolation`.

## Directory convention

| Path | Holds |
|---|---|
| `src/engines/jitkc/<family>/.../<engine>/` | One product engine: `hkp_engine.cmake`, its host code, `DESIGN.md`, and its kernels under `kernels/<kernel>/` (descriptor, kernel file, catalog, goldens). A family may nest deeper (`conv/<family>/<engine>/`); its shared host code sits in `<family>/common/` (see [Shared family code](#shared-family-code)). |
| `src/engines/jitkc/adapter/` | The generic adapter that matches, loads and launches jitKC kernels (`JitkcKernelCode`), and the pack interface every engine uses (`JitkcEnginePacks.hpp`, `JitkcFamilyPack.hpp`). |
| `src/engines/jitkc/tools/` | `hkp_jitkc_stage.py`, which stages each engine's catalog into the product content root. |
| `src/tests/engines/jitkc/` | The adapter's tests, the prerequisite tests and the test environment (see [Engine tests](#engine-tests)). |
| `src/tests/engines/jitkc/<family>/.../<engine>/` | That engine's unit tests: every `Test*.cpp` below `src/tests/engines/jitkc/` is built into the unit binary. |
| `src/tests/engines/jitkc/<family>/kernel_trees/` | The family's kernel-tree tests: a `CMakeLists.txt` that tests the family's `kernels/` like any external kernel tree, through the jitKC package interface only (`jitkc/tests/kernel_tree` is the pattern). Added with `HIPKERNELPROVIDER_JITKC_TESTS`. |

`cmake/HkpJitkc.cmake` holds every jitKC CMake function of the provider. The provider's `CMakeLists.txt` calls its
two entry points, each inside an `if(HIPKERNELPROVIDER_ENABLE_JITKC)` block:

- `hkp_jitkc_configure()`, before `add_subdirectory(src)`, adds the jitKC package, includes every
  `hkp_engine.cmake` below `src/engines/jitkc/` in sorted path order, compiles and stages each engine's catalog,
  adds the kernel-tree tests, and adds `hkp_jitkc_register_lanes()` to the provider's lane-registrar hook (the
  global property `HKP_LANE_REGISTRARS`, which `src/CMakeLists.txt` calls before the census is finalized). Without
  the external integration tests no lane is registered, and configure says so.
- `hkp_jitkc_attach()`, after `add_subdirectory(src)`, builds the adapter and every pack's host code into the
  plugin, links `jitkc::client`, stages `jitkc-worker` beside the plugin and installs it there
  (`jitkc_host_worker`), and adds the jitKC tests to the unit binary.

Its other functions are internal (`_hkp_jitkc_*`).

## What an engine provides

An `hkp_engine.cmake` calls `hkp_jitkc_engine()` once per engine whose descriptor it ships, and `hkp_jitkc_pack()`
for the host code it builds into the plugin. A family keeps one `hkp_jitkc_pack()` for all of its engines
([Shared family code](#shared-family-code)).

```cmake
hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
                 [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
                 [BUNDLES <bundle>... CATEGORIES <yaml>]
                 [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])

hkp_jitkc_pack(PACK <Pack> SOURCES <file>... [INCLUDE_DIRECTORIES <dir>...])
```

`hkp_jitkc_engine()` declares the engine's descriptors and catalog:

| Argument | Meaning |
|---|---|
| `NAME` | `[a-z0-9_]+`, unique. The jitKC descriptor's `hipdnn.engine` must be `jitkc:<NAME>`, or configure fails. |
| `DESCRIPTOR` | The engine's jitKC descriptor (`.jitkcd.json`): absolute, or relative to the `hkp_engine.cmake`. |
| `AOT_SELECT` | `none`: JIT descriptors only, compiled at plan build. `defaults`: an AOT catalog of the vectors whose tuning knobs are at their defaults, the rest as JIT descriptors. `all`: an AOT catalog of every shipped vector. |
| `ARTIFACT_FIELDS` | AOT catalogs only, default `ON`: the prebuilt descriptors carry `jitkc_artifact` and `jitkc_descriptor`, so the adapter can compile the same vector for a fused plan or another target. |
| `ARCHS` | The engine's own architectures; `ALL` is every architecture jitKC and the build have. The catalog is staged for the architectures in this set, in `JITKC_TARGETS` and in the build's `GPU_TARGETS`. It is compiled for their targets: an RDNA architecture that is a member of a generic target in the plugin SDK's table (`gfx11-generic`, `gfx12-generic`) is compiled for that generic target when the set admits it (`ALL`, or the set lists it), so one object serves every member. CDNA architectures, and an RDNA architecture whose generic target the set does not list, are compiled per architecture. |
| `BUNDLES`, `CATEGORIES` | The integration-test bundles the engine's engine-pinned lane runs (`ConvolutionFwd`, `RMSNorm`, ...), and the test-categories YAML that labels the lane's tiers. Each lane gets a copy of the YAML that keeps only the engine's bundles. Without `BUNDLES` the engine has no lane. |
| `LANE_TOML` | Optional TOML appended to each of the engine's lane configurations: tolerance tables and test skips, with the evidence for each in a comment. |
| `LANE_ENVIRONMENT` | Optional `VAR=value` entries added to the lanes' environment, for an engine that serves only when opted in. Every lane already sets `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` (a missing or unrunnable `jitkc-worker` fails the JIT cases instead of declining them); do not repeat it here. |

The build stages each catalog into the provider's product architecture content root, after the product pack
(`src/engines/jitkc/tools/hkp_jitkc_stage.py`). The descriptor packer packs the prebuilt objects into an archive
group of their own, `jitkc_<NAME>`; it places a generic target's objects in each member's shard. The JIT entries and
the descriptor bundle, with each auxiliary kernel's own bundle (`jitkc_aux/<name>/`), sit beside them. A JIT
descriptor pack goes to each architecture its `arch` names, narrowed to that architecture as the packer narrows a
prebuilt pack. A generic target's JIT entries are a pack of their own whose `arch` lists the members, and each
carries the generic target in its `jitkc_target` metadata, which staging leaves as it is. No pack in an
architecture's shard is stamped with a generic target's name. An architecture no prebuilt object
reaches (every architecture of an `AOT_SELECT none` catalog) gets the engine's descriptors copied as the catalog
wrote them. The staging stamp and the record of the staged files live outside the content root.

An instance compiles for exactly the target it declares, and the adapter never retargets it
(`jitkcInstanceTarget`):

1. A prebuilt object for the device (its processor's, or a generic target's that contains it) runs as shipped. A
   fused plan of a `gfx11-generic` object compiles for `gfx11-generic`.
2. Otherwise a JIT entry with `jitkc_target` compiles for that target on whichever member it runs, so the members
   share one compiled object per knob vector. An entry whose `jitkc_target` is neither the device's processor nor
   a generic target containing it is declined, never compiled.
3. Otherwise the entry compiles for the device's processor.

A processor-specific instance is a catalog entry of its own.

`hkp_jitkc_pack()` builds host code into the plugin. One of `SOURCES` (absolute, or relative to the
`hkp_engine.cmake`) defines, inside namespace `hip_kernel_provider::kernel_ingestor_engine` and on a line of its own,

```cpp
JitkcEnginePack jitkcEnginePack<Pack>()
```

returning a `JitkcEnginePack` (`src/engines/jitkc/adapter/JitkcEnginePacks.hpp`):

| Field | Meaning |
|---|---|
| `pack` | The pack's row in the pack table (`IngestorPack`): its label, the function that registers its native symbols (graph match, kernel match, score, dispatch handler, named by each descriptor's `hipdnn.symbols`) and its module-cache reset (`resetJitkcPrebuiltCaches` for a pack that loads through the jitKC adapter). |
| `dispatchSymbols` | Every dispatch symbol the pack registers, one per engine. The dispatch-handler census test probes each. |

Configure fails when no source of the pack defines that function. CMake generates `JitkcEnginePacks.inc`, one line
per pack in label order, in the build tree; `jitkcEnginePacks()` reads it, and `ingestorPacks()` adds the packs'
rows after the provider's own rows, in an `#ifdef HIPDNN_ENGINE_JITKC` block of the pack table. Every string a pack
names is a literal.

The pack's label is derived from `PACK`, never written by hand: `jitkc:<PACK lower-cased>` (`Norm` is `jitkc:norm`).
Every source of the pack gets its label as the string-literal compile definition `HKP_JITKC_PACK_LABEL`, which the
pack passes to `jitkcFamilyPack()`.

## Shared family code

A family has one pack and one `hkp_jitkc_engine()` per engine. The pack lists every engine's host `.cpp` and the
family's shared code, `<family>/common/*.cpp`, and is declared by an `hkp_engine.cmake` in the family directory;
each engine's own `hkp_engine.cmake` declares only its engine. A source belongs to one pack: configure fails when
two packs list the same file, naming both.

```cmake
# src/engines/jitkc/norm/hkp_engine.cmake: the family's pack, labelled jitkc:norm
hkp_jitkc_pack(
    PACK Norm
    SOURCES JitkcNormPack.cpp                # defines jitkcEnginePackNorm()
            rmsnorm/JitkcRmsNorm.cpp)        # a new engine adds its source; shared code adds common/*.cpp

# src/engines/jitkc/norm/rmsnorm/hkp_engine.cmake: one engine
hkp_jitkc_engine(
    NAME rmsnorm
    DESCRIPTOR kernels/rmsnorm/rmsnorm.jitkcd.json
    AOT_SELECT defaults
    ARTIFACT_FIELDS ON
    ARCHS ALL
    BUNDLES RMSNorm RMSNormPointwise
    CATEGORIES jitkc_rmsnorm_test_categories_integration.yaml)
```

Each engine's host file describes the engine with a `JitkcEngineDescription`
(`src/engines/jitkc/adapter/JitkcFamilyPack.hpp`): its name, its symbol registration, its module-cache reset, its
dispatch symbols, its score symbol and its tie-break score ([Instance ranking](#instance-ranking)). The family's pack file folds the descriptions into one pack with
`jitkcFamilyPack<...>(HKP_JITKC_PACK_LABEL)`:

```cpp
// rmsnorm/JitkcRmsNorm.cpp
namespace hip_kernel_provider::kernel_ingestor_engine
{
JitkcEngineDescription jitkcRmsNormEngine()
{
    return JitkcEngineDescription{"jitkc:rmsnorm",
                                  &registerSymbols,
                                  &resetJitkcPrebuiltCaches,
                                  {DISPATCH_SYMBOL},
                                  SCORE_SYMBOL, // the pack registers the instance ranking here
                                  &score};      // the engine's tie-break
}
}

// JitkcNormEngines.hpp: the family's engine descriptions, included by each engine's host file and the pack file
namespace hip_kernel_provider::kernel_ingestor_engine
{
JitkcEngineDescription jitkcRmsNormEngine();
}

// JitkcNormPack.cpp
#include "engines/jitkc/adapter/JitkcEnginePacks.hpp"
#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"
#include "engines/jitkc/norm/JitkcNormEngines.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
JitkcEnginePack jitkcEnginePackNorm()
{
    return jitkcFamilyPack<&jitkcRmsNormEngine>(HKP_JITKC_PACK_LABEL);
}
}
```

The pack's dispatch symbols are the engines' own, concatenated in the listed order. Its
registration registers the engines in that order, each into a symbol scope of its own: an engine whose
registration throws is rolled back alone and logged, and its siblings stay registered (the pack's registration
never throws). The failed engine's descriptors then name unregistered symbols, so it serves nothing, and the
dispatch-handler census reports its missing dispatch symbol. A symbol belongs to one engine; two engines registering
the same symbol make the second fail. The pack's module-cache reset runs each distinct reset once.

## Instance ranking

jitKC engines rank their own catalog entries by an interim rule until a trained UHD model for the engine replaces
it: **when a generic and a specific entry both serve a problem, the specific one ranks first.** The rule applies to
jitKC engines only. The jitKC family-pack helper registers it under each engine's score symbol
(`JitkcEngineDescription::scoreSymbol`, the descriptor's `hipdnn.symbols.score`); an engine's own
`registerSymbols` must not register that symbol. No other engine's ranking, and no shared catalog sort, changes.

The score orders entries by four keys, each deciding only among entries the keys before it tie:

1. **Specificity** (`jitkcSpecificity`, `src/engines/jitkc/adapter/JitkcKernelCode.hpp`): how many problems of a
   fixed lattice the entry's knob vector declines on the device. The lattice gives each integer scalar param of the
   descriptor every value 1 to 1024 once; jitKC's `jitkcKernelCheckArgs` evaluates the param facts, the
   applicability and the launch limits for the entry's knobs. A generic entry accepts every lattice problem
   (specificity 0). A divisibility requirement such as `cols % 8 == 0` declines 7/8 of it (896); a fixed extent
   declines nearly all of it. The value comes from the descriptor and the entry's knobs alone, never compiles, and
   is memoized per descriptor, knob vector and target.
2. **The engine's tie-break** (`JitkcEngineDescription::tieBreak`, higher first; none when null).
3. **Processor before generic target:** an instance for the device's processor before one for a generic target
   that contains it, shipped or not, among tie-break scores equal to a relative 3e-8.
4. **Shipped before JIT:** a prebuilt object for the device (its processor's, or its generic target's) before a JIT
   entry.

Ranking sees only entries the engine's kernel matcher accepted, so an entry that is more specific than the problem
allows is never a candidate, and a problem only a generic entry serves gets the generic entry.

For `jitkc:rmsnorm` the specificity is set by `cols % vec == 0`: the widest `vec` that divides the row leads, its
`block` picked by the engine's tie-break. On gfx942 at 4096 columns that is a vec 8 JIT entry for fp16 and bf16
(the shipped default is vec 4), and for fp32 (at most vec 4) the shipped default, block 256 vec 4.

## Engine tests

Every `Test*.cpp` below `src/tests/engines/jitkc/` is built into the unit binary, `hip_kernel_provider_tests`.
`cmake/HkpJitkc.cmake` gives that binary, for every engine an `hkp_jitkc_engine()` call registered, the engine's
paths and arches as string-literal compile definitions, so no engine's tests hand-write them. `<NAME>` is the
engine's `NAME` upper-cased.

| Definition | Value |
|---|---|
| `HKP_JITKC_ENGINES_DIR` | The product engine tree root, `src/engines/jitkc` (absolute). |
| `HKP_JITKC_ENGINE_DIR_<NAME>` | The directory of the engine's `hkp_engine.cmake` (absolute). |
| `HKP_JITKC_AOT_ARCHS_<NAME>` | The architectures the engine's catalog is staged for, comma-separated; empty when none. |
| `HKP_JITKC_TEST_DATA_RELDIR` | The test data directory, relative to the test binary: `test_kernels/<kernel>` (jitKC's `rownorm` and `vadd` test kernels, from the package's `JITKC_TEST_KERNELS_DIR`) and `engines/<engine>/kernels` (each engine's `kernels/`). It is staged into the test descriptor tree, which installs beside the binary, so the tests read the same files in the build tree and in an install. Missing data fails the test. |

Tests of the staged catalog read the product root beside the binary. They cover each arch in
`HKP_JITKC_AOT_ARCHS_<NAME>` whose shard that root carries: an install split by GPU family carries only its own
family's shards.

The binary also gets `JitkcTestEnvironment.cpp`, a GoogleTest environment. Before the first test it sets
`JITKC_WORKER_PATH` to the `jitkc-worker` staged beside the plugin, unless the caller set it.

The jitKC tests run in the provider's category suites. They also have CTest entries of their own, which carry
their prerequisites as CTest fixtures (`TestJitkcPrerequisites.cpp`):

| CTest test | Runs | Requires |
|---|---|---|
| `hkp_jitkc_prerequisite_worker` | `jitkc-worker` beside the plugin compiles a kernel (fixture `hkp_jitkc_worker`). | |
| `hkp_jitkc_prerequisite_gpu` | A GPU is usable (fixture `hkp_jitkc_gpu`). The gtest case is `DISABLED_`, so only this `gpu`-labelled entry runs it. | |
| `hkp_jitkc_host_tests` | The host cases. | `hkp_jitkc_worker` |
| `hkp_jitkc_device_tests` | The device cases, instantiated as `Standard/...` (standard tier). | `hkp_jitkc_worker`, `hkp_jitkc_gpu` |

A missing prerequisite is one failing test that names it, and the tests that need it report as not run.

The adapter's host cases (`TestJitkcPrebuilt.cpp`) cover its two descriptor shapes: a `kpack` entry that carries
`jitkc_artifact` and `jitkc_descriptor`, and a `jitkc` entry. They use
`rownorm`, a test kernel of jitKC that no engine ships, from the test-kernel directory the jitKC package exports
(`JITKC_TEST_KERNELS_DIR`), and never load code. An engine's own tests cover its registration, its descriptor and
its staged catalog, and on a GPU plan and execute graphs through the engine against a host reference (for
`jitkc:rmsnorm`: `norm/rmsnorm/TestJitkcRmsNorm.cpp`, device suite `Standard/TestJitkcRmsNormOnDevice`).

A family's kernel-tree tests live in `src/tests/engines/jitkc/<family>/kernel_trees/CMakeLists.txt`.
`cmake/HkpJitkc.cmake` adds every such file (sorted) with `add_subdirectory`, when
`HIPKERNELPROVIDER_ENABLE_JITKC` and `HIPKERNELPROVIDER_JITKC_TESTS` are on (the option that builds jitKC's own
tests), into `<build>/jitkc_kernel_trees/<family>`. The tree sees what `find_package(jitkc)` provides: the
`jitkc::` targets and functions, `JITKC_TOOLS_DIR`, `JITKC_KB_DIR` (the knowledge base, which `NOTES.md` paths
such as `kb/playbooks/rowwise.md` resolve against), `JITKC_ROOT` and `JITKC_ROCM_PATH`, plus `HKP_JITKC_ENGINES_DIR`.
Start it with `if(NOT TARGET jitkc::jitkc) find_package(jitkc REQUIRED) endif()` so it also configures on its own
against an installed jitKC.

## Order rules

A jitKC engine ranks after every shipped engine it overlaps until measurements justify otherwise. Its rows are
fallback rows of the provider's `ENGINE_ORDER_RULES` (`src/engines/kernel_ingestor_engine/IngestorPacks.hpp`), at
the start of the table under `#ifdef HIPDNN_ENGINE_JITKC`. The table starts with two: `jitkc:rmsnorm` after
`hipkernel:RmsNormFwd`, and `jitkc:rmsnorm` after `hipkernel:flydsl_rmsnorm`. They are not measurements, and a UHD
engine heuristic replaces them. They come first because a rule moves only its preferred engine: a rule that places
a jitKC engine after a shipped engine can move that shipped engine ahead of another shipped one, and the measured
rows settle those afterwards. The engine's tests check that its rows lead the table and that it ranks last in every
arrangement of the engines it overlaps.

## Support claims

An engine's lane runs the bundles it names. A case the engine is expected to serve is claimed in that bundle's
support sidecar (`integration-tests/integration-test-bundles/<tier>/<bundle>/<variant>/support.json`) under the
engine's name, `jitkc:<NAME>`, per architecture and platform. A claimed case the engine declines fails its lane;
an unclaimed case it declines is skipped, and an unclaimed case it accepts runs and is reported as unclaimed
support. Claims are added with the engine, from cases a GPU run of its lane verified.
