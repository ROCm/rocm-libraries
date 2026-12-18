# jitKC engines in the hip kernel provider

jitKC ([README](../jitkc/README.md)) is a core library: it compiles kernels and ships none. Every engine whose
kernels it compiles lives in the provider, in a directory of its own, and registers itself with one file,
`hkp_engine.cmake`. Adding an engine edits no shared file: no engine list, pack table or order-rule table.

The whole mechanism is gated by `HIPKERNELPROVIDER_ENABLE_JITKC` alone. No option gates a family or an operation.
With the option off, the provider builds exactly as without jitKC.

## Directory convention

| Path | Holds |
|---|---|
| `src/engines/jitkc/<family>/.../<engine>/` | One product engine: `hkp_engine.cmake`, its host code, `DESIGN.md`, and its kernels under `kernels/<kernel>/` (descriptor, kernel file, catalog, goldens). A family may nest deeper (`conv/<family>/<engine>/`); its shared host code sits in `<family>/common/` (see [Shared family code](#shared-family-code)). |
| `src/tests/engines/jitkc/<family>/.../<engine>/` | That engine's unit tests: every `Test*.cpp` below `src/tests/engines/jitkc/` is built into the unit binary. |
| `src/tests/engines/jitkc/<family>/kernel_trees/` | The family's kernel-tree tests: a `CMakeLists.txt` that tests the family's `kernels/` like any external kernel tree, through the jitKC package interface only (`jitkc/tests/kernel_tree` is the pattern). Added with `HIPKERNELPROVIDER_JITKC_TESTS`. |
| `src/tests/engines/jitkc/test/<engine>/` | A test-only engine: `hkp_engine.cmake`, host code and tests together. Read only with `HIPKERNELPROVIDER_ENABLE_TESTS` and `HIPKERNELPROVIDER_JITKC_TESTS`. |

`cmake/HkpJitkcAot.cmake` includes every `hkp_engine.cmake` below `src/engines/jitkc/` (and, with the test
options, below `src/tests/engines/jitkc/test/`), in sorted path order, when the provider configures.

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
| `NAME` | `[a-z0-9_]+`, unique. The jitKC descriptor's `hipdnn.engine` must be `jitkc:<NAME>` (a test-only engine: `test:<NAME>`), or configure fails. |
| `DESCRIPTOR` | The engine's jitKC descriptor (`.jitkcd.json`): absolute, or relative to the `hkp_engine.cmake`. |
| `AOT_SELECT` | `none`: JIT descriptors only, compiled at plan build. `defaults`: an AOT catalog of the vectors whose tuning knobs are at their defaults, the rest as JIT descriptors. `all`: an AOT catalog of every shipped vector. |
| `ARTIFACT_FIELDS` | AOT catalogs only, default `ON`: the prebuilt descriptors carry `jitkc_artifact` and `jitkc_descriptor`, so the adapter can compile the same vector for a fused plan or another target. |
| `ARCHS` | The engine's own architectures; `ALL` is every architecture jitKC and the build have. The catalog is compiled for the architectures in this set, in `JITKC_TARGETS` and in the build's `GPU_TARGETS`. |
| `BUNDLES`, `CATEGORIES` | Product engines only. The integration-test bundles the engine's engine-pinned lane runs (`ConvolutionFwd`, `RMSNorm`, ...), and the test-categories YAML that labels the lane's tiers. Each lane gets a copy of the YAML that keeps only the engine's bundles. Without `BUNDLES` the engine has no lane. |
| `LANE_TOML` | Optional TOML appended to each of the engine's lane configurations: tolerance tables and test skips, with the evidence for each in a comment. |
| `LANE_ENVIRONMENT` | Optional `VAR=value` entries added to the lanes' environment, for an engine that serves only when opted in. Every lane already sets `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` (a missing or unrunnable `jitkc-worker` fails the JIT cases instead of declining them); do not repeat it here. |

`hkp_jitkc_pack()` builds host code into the plugin. One of `SOURCES` (absolute, or relative to the
`hkp_engine.cmake`) defines, inside namespace `hip_kernel_provider::kernel_ingestor_engine` and on a line of its own,

```cpp
JitkcEnginePack jitkcEnginePack<Pack>()
```

returning a `JitkcEnginePack` (`src/engines/kernel_ingestor_engine/JitkcEnginePacks.hpp`):

| Field | Meaning |
|---|---|
| `pack` | The pack's row in the pack table (`IngestorPack`): its label, the function that registers its native symbols (graph match, kernel match, score, dispatch handler, named by each descriptor's `hipdnn.symbols`) and its module-cache reset (`resetJitkcPrebuiltCaches` for a pack that loads through the jitKC adapter). |
| `dispatchSymbols` | Every dispatch symbol the pack registers, one per engine. The dispatch-handler census test probes each. |
| `orderRules` | The order rules its engines state (`EngineOrderRule{preferred, other}`). |

Configure fails when no source of the pack defines that function. CMake generates `JitkcEnginePacks.inc`, one line
per pack in label order, in the build tree; `jitkcEnginePacks()` reads it, and `ingestorPacks()` appends the packs
after the provider's own rows. Every string a pack names is a literal.

The pack's label is derived from `PACK`, never written by hand: `jitkc:<PACK lower-cased>` (`Norm` is `jitkc:norm`).
A test-only pack is named `Test<Name>` and labelled `test:<name lower-cased>` (`TestRownorm` is `test:rownorm`); a
product pack's name does not start with `Test`. Every source of the pack gets its label as the string-literal
compile definition `HKP_JITKC_PACK_LABEL`, which the pack passes to `jitkcFamilyPack()`, and
`TestJitkcEngineRegistration` checks every pack's label against the rule.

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
            common/NormProblem.cpp
            rmsnorm/JitkcRmsNorm.cpp
            layernorm/JitkcLayerNorm.cpp)

# src/engines/jitkc/norm/rmsnorm/hkp_engine.cmake: one engine
hkp_jitkc_engine(
    NAME rmsnorm
    DESCRIPTOR kernels/rmsnorm/rmsnorm.jitkcd.json
    AOT_SELECT all
    ARCHS ALL
    BUNDLES RMSNorm
    CATEGORIES jitkc_rmsnorm_test_categories_integration.yaml)
```

Each engine's host file describes the engine with a `JitkcEngineDescription`
(`src/engines/kernel_ingestor_engine/JitkcFamilyPack.hpp`): its name, its symbol registration, its module-cache
reset, its dispatch symbols and its order rules. The family's pack file folds the descriptions into one pack with
`jitkcFamilyPack<...>(HKP_JITKC_PACK_LABEL)`:

```cpp
// rmsnorm/JitkcRmsNorm.cpp
namespace hip_kernel_provider::kernel_ingestor_engine
{
JitkcEngineDescription jitkcRmsNormEngine()
{
    return JitkcEngineDescription{"jitkc:rmsnorm",
                                  &registerRmsNormSymbols,
                                  &resetJitkcPrebuiltCaches,
                                  {"jitkc.rmsnorm.dispatch"},
                                  {EngineOrderRule{RMS_NORM_FWD_ENGINE_NAME, "jitkc:rmsnorm"}}};
}
}

// JitkcNormPack.cpp
#include "engines/kernel_ingestor_engine/JitkcFamilyPack.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
JitkcEngineDescription jitkcRmsNormEngine();
JitkcEngineDescription jitkcLayerNormEngine();

JitkcEnginePack jitkcEnginePackNorm()
{
    return jitkcFamilyPack<&jitkcRmsNormEngine, &jitkcLayerNormEngine>(HKP_JITKC_PACK_LABEL);
}
}
```

The pack's dispatch symbols and order rules are the engines' own, concatenated in the listed order. Its
registration registers the engines in that order, each into a symbol scope of its own: an engine whose
registration throws is rolled back alone and logged, and its siblings stay registered (the pack's registration
never throws). The failed engine's descriptors then name unregistered symbols, so it serves nothing, and the
dispatch-handler census reports its missing dispatch symbol. A symbol belongs to one engine; two engines registering
the same symbol make the second fail. The pack's module-cache reset runs each distinct reset once.

## Engine tests

Every `Test*.cpp` below `src/tests/engines/jitkc/` is built into the unit binary, `hip_kernel_provider_tests`.
`hkp_jitkc_engine_test_definitions()` (`cmake/HkpJitkcAot.cmake`) gives that binary, for every engine an
`hkp_jitkc_engine()` call registered (product and test-only), the engine's paths and arches as string-literal
compile definitions, so no engine's tests hand-write them. `<NAME>` is the engine's `NAME` upper-cased.

| Definition | Value |
|---|---|
| `HKP_JITKC_ENGINES_DIR` | The product engine tree root, `src/engines/jitkc` (absolute). |
| `HKP_JITKC_ENGINE_DIR_<NAME>` | The directory of the engine's `hkp_engine.cmake` (absolute). |
| `HKP_JITKC_AOT_ARCHS_<NAME>` | The architectures the engine's catalog compiled for, comma-separated; empty when none. |

A test-only engine's definitions exist only in a build that reads it, so its tests check them with `#ifdef`.

A family's kernel-tree tests live in `src/tests/engines/jitkc/<family>/kernel_trees/CMakeLists.txt`.
`hkp_add_jitkc_kernel_trees()` adds every such file (sorted) with `add_subdirectory`, when
`HIPKERNELPROVIDER_ENABLE_JITKC` and `HIPKERNELPROVIDER_JITKC_TESTS` are on (the option that builds jitKC's own
tests), into `<build>/jitkc_kernel_trees/<family>`. The tree sees what `find_package(jitkc)` provides: the
`jitkc::` targets and functions, `JITKC_TOOLS_DIR`, `JITKC_ROOT` and `JITKC_ROCM_PATH`, plus `HKP_JITKC_ENGINES_DIR`.
Start it with `if(NOT TARGET jitkc::jitkc) find_package(jitkc REQUIRED) endif()` so it also configures on its own
against an installed jitKC. `src/tests/engines/jitkc/test/kernel_trees/` checks jitKC's test kernels this way.

## Order rules

A jitKC engine ranks after every shipped engine it overlaps until measurements justify otherwise. The pack states
those rules in `orderRules`, and `engineOrderRules()` (`IngestorPacks.hpp`) applies them before the provider's own
`ENGINE_ORDER_RULES`: a rule moves only its preferred engine, so one that places a jitKC engine after a shipped
engine can move that shipped engine ahead of another shipped one, and the table's rules settle those afterwards.
A rule between two jitKC engines (a measured order, or a coverage floor that ranks last) is stated the same way.
`TestApplicabilityManager`'s order-rule tests run every rule `engineOrderRules()` returns.

## Support claims

An engine's lane runs the bundles it names. A case the engine is expected to serve is claimed in that bundle's
support sidecar (`integration-tests/integration-test-bundles/<tier>/<bundle>/<variant>/support.json`) under the
engine's name, `jitkc:<NAME>`, per architecture and platform. A claimed case the engine declines fails its lane;
an unclaimed case it declines is skipped, and an unclaimed case it accepts runs and is reported as unclaimed
support. Claims are added with the engine, from cases a GPU run of its lane verified.

## Test-only engines

A test-only engine proves the mechanism and the adapter without shipping anything. Its catalog is packed into the
`jitkc_fixtures` test root (`hkp_add_jitkc_test_fixtures`, packed by `HkpPackaging.cmake`), which no `Container`
loads and nothing installs; it takes no `BUNDLES` and gets no lane. Its pack is built into the plugin only in a
build with `HIPKERNELPROVIDER_JITKC_TESTS`, and no shipped descriptor names it.

`src/tests/engines/jitkc/test/rownorm/` registers `test:rownorm` from jitKC's test kernel `rownorm`
(`jitkc/tests/kernels/rownorm`): its descriptor path is relative to its `hkp_engine.cmake`, and it states one order
rule. Its pack serves one hipDNN graph through the adapter, the inference RMS-norm graph `rownorm` computes (one
RMS-norm node, no bias, packed x, y and gamma in one dtype, 16-byte aligned): the kernel matcher calls
`checkJitkcMatch`, prepare calls `loadJitkcKernel` and `applyJitkcLaunchDims`, and launch calls `launchJitkc`.
`TestJitkcEngineRegistration.cpp` checks that the pack reaches the pack table, that its rule runs before the
provider's rules, that its symbols register, that its engine test definitions name its directory, and that the
packed descriptors name the pack's engine and dispatch symbol. `TestJitkcRownormGraph.cpp` checks the graph matcher
and the catalog the engine offers on the host (`TestJitkcRownormGraph`), and on a GPU builds the engine over the
packed catalog, plans and executes the graph against a host reference, and runs the JIT path and
`compileJitkcForSignature` (`TestJitkcRownormOnDevice`). The adapter's device cases (`TestJitkcPrebuilt.cpp`) run
its packed AOT objects.
