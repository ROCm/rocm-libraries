# Plugin Development

## Table of Contents

- [Overview](#overview)
- [Plugin Types](#plugin-types)
- [SDK Libraries](#sdk-libraries)
- [Plugin API](#plugin-api)
- [Engine IDs](#engine-ids)
- [Creating a Kernel Engine Plugin](#creating-a-kernel-engine-plugin)
  - [Prerequisites](#prerequisites)
  - [Steps Overview](#steps-overview)
  - [Implementation Details & Best Practices](#implementation-details)
  - [Providing Knobs](#providing-knobs)
    - [Plugin SDK Knob Utilities](#plugin-sdk-knob-utilities)
    - [Registering Knobs with the Plugin SDK](#registering-knobs-with-the-plugin-sdk)
    - [Accessing Knob Settings in Your Plugin](#accessing-knob-settings-in-your-plugin)
  - [Reporting Numerical Notes](#reporting-numerical-notes)
  - [Tagging Ingestor Engines with Operation Families](#tagging-ingestor-engines-with-operation-families)
  - [Saving Execution Plans from Ingestor Engines](#saving-execution-plans-from-ingestor-engines)
  - [Execution contract for engines](#execution-contract-for-engines)
  - [Upgrading Kernel Ingestor Integrations](#upgrading-kernel-ingestor-integrations)
- [Plugin Architecture](#plugin-architecture)
- [Plugin Loading](#plugin-loading)
- [How to Test Plugins](#how-to-test-plugins)
- [Example: MIOpen Provider Plugin](#example-miopen-provider-plugin)
- [Troubleshooting](#troubleshooting)

---

## Overview

hipDNN supports a plugin architecture that allows for modular extensions to the framework. Plugins are designed to be separate projects that extend hipDNN's capabilities without being part of the core repository. The backend discovers and manages these plugins, leveraging them for different aspects of deep learning routines. This architecture provides flexibility in implementation choices and enables optimizations for specific hardware or use cases.

## Plugin Types

hipDNN will support three types of plugins, each serving a specific purpose:

### 1. Engine Heuristic and Selection Plugins (`hipdnn_plugins/heuristics/`)
These plugins help determine the best execution strategy for a given operation or graph. They analyze the computation requirements and available resources to select optimal implementations.

### 2. Benchmarking and Tuning Plugins (`hipdnn_plugins/benchmarking/`)
These plugins focus on performance optimization by benchmarking different implementations and tuning parameters for specific hardware configurations.

### 3. Kernel Engine Plugins (`hipdnn_plugins/engines/`)
These plugins provide the actual kernel implementations for operations. They contain the compute kernels that execute on the target hardware (GPUs, accelerators, etc.).

> [!IMPORTANT]
> 🕒 **Current Status**: Kernel engine plugins and engine heuristic/selection plugins are supported in hipDNN. Heuristic plugins implement [`HeuristicsPluginApi.h`](../plugin_sdk/include/hipdnn_plugin_sdk/HeuristicsPluginApi.h). hipDNN loads them from `hipdnn_plugins/heuristics/`. Use `HIPDNN_HEURISTIC_PLUGIN_DIR` or `hipdnnSetHeuristicPluginPaths_ext` to change this location. Support for benchmarking/tuning plugins will be added in future releases. See the [Roadmap](./Roadmap.md) for future development plans.

## SDK Libraries

hipDNN provides several C++ SDK libraries for plugin development:

### Data SDK (`data_sdk`)

The Data SDK contains shared types and utilities used across hipDNN. It includes:

- Type helpers (e.g., `half`, `bfloat16`)
- Tensor and memory utilities
- The engine name registry (`EngineNames.hpp`)

### FlatBuffers SDK (`flatbuffers_sdk`)

The FlatBuffers SDK contains the FlatBuffers schemas, generated headers, and graph wrapper classes. It includes:

- FlatBuffers schema definitions for graphs, nodes, and attributes
- Generated headers under `hipdnn_flatbuffers_sdk/data_objects/`
- Wrapper classes (`GraphWrapper`, `NodeWrapper`, `IEngineConfig`) for working with serialized graphs

For adding new operations to the FlatBuffers SDK (schemas, nodes, attributes), see the [Adding a New Operation Guide](./AddingNewOperations.md).

### Plugin SDK (`plugin_sdk`)

The Plugin SDK contains the plugin API and utilities needed to create a plugin that hipDNN can consume. It includes:

- Plugin interface definitions
- Base classes for engine implementation
- Utilities for plugin development

### Test SDK (`test_sdk`)

The Test SDK provides utilities for testing plugins. It includes:

- CPU reference implementations for validation (convolution, batchnorm, etc.)
- Test utilities (tolerances, seeds, logging)
- Mock objects for unit testing
- FlatBuffer test utilities

## Plugin API

The plugin API defines how kernel engine plugins interact with hipDNN:

- **Graph Processing**: Topologically sorted graphs are passed in a serialized format to plugins using FlatBuffers
- **Data SDK Objects**: Plugins use Data SDK objects to deserialize and process graphs
- **Capability Reporting**: Plugins analyze graphs and report whether they can execute them
- **Execution Interface**: Plugins provide execution methods for supported operations
- **Execution Plan Serialization (optional)**: A plugin that lets users save and load built execution plans exports three hooks: `hipdnnEnginePluginSerializeExecutionContext`, `hipdnnEnginePluginDestroySerializedExecutionContext` and `hipdnnEnginePluginCreateExecutionContextFromSerialized` (declared in `hipdnn_plugin_sdk/EnginePluginApi.h`). hipDNN uses them only when all three are exported. hipDNN never asks a plugin to serialize an execution context that it created from saved bytes, so a plugin need not support saving a restored context. See [RFC 0009](./rfcs/0009_CompiledPlanSerialization.md#plugin-api).

## Engine IDs

hipDNN uses a deterministic hash-based system for managing engine IDs. This system converts human-readable engine names to unique `int64_t` identifiers.

### How It Works

1. **Engine Names**: Define human-readable string names for your engines (e.g., "MIOPEN_ENGINE", "MY_CUSTOM_ENGINE")
2. **Hash Function**: The `hipdnn_data_sdk::utilities::engineNameToId()` function converts names to IDs using a FNV-1a hash algorithm
3. **Registration**: Engine names built into the hipDNN tree are registered in `data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp` for discoverability

### Using Engine IDs

```cpp
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

// Option 1: Use a registered engine ID
const int64_t engineId = hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;

// Option 2: Generate ID from custom name
const int64_t customEngineId = hipdnn_data_sdk::utilities::engineNameToId("MY_CUSTOM_ENGINE");

// In your engine implementation
class MyEngine {
    int64_t _id;
public:
    MyEngine(const char* engineName)
        : _id(hipdnn_data_sdk::utilities::engineNameToId(engineName)) {
        // Engine is now initialized with a unique ID
    }
};
```

### Registering New Engine Names

Registering an engine name is optional — a plugin can report its own names instead. See "Engine names" in [Develop plugins](./user-guides/how-to/develop-plugins.rst).

Engines built into the hipDNN tree are registered as follows:

1. **Choose a Unique Name**:
   - Use UPPER_CASE with underscores
   - Make the name match the value.

2. **Add to Registry**: Submit a PR to add your engine name to [`data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp`](../data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp):
   ```cpp
   HIPDNN_REGISTER_ENGINE(MY_NEW_ENGINE)
   ```

### Benefits

- **Deterministic**: Same name always produces same ID
- **Collision-resistant**: Hash algorithm minimizes collision risk
- **Human-Readable**: Debug logs can show meaningful engine names
- **Forward Compatible**: New engines can be used without registry updates

> [!TIP]
> 💡 You can query registered engines using `hipdnn_data_sdk::utilities::getAllEngineNames()` and check for name collisions using the provided test utilities.

## Creating a Kernel Engine Plugin

This section focuses on developing kernel engine plugins.

### Prerequisites

Before creating a plugin, ensure you have **built and installed hipDNN**. Plugins depend on the hipDNN Data SDK and Plugin SDK headers. See the [Quick Start Guide](./Building.md#quick-start-guide) for build and installation instructions.

### Steps Overview

1. **Create Plugin Structure**
   - Create a new project/repository for your plugin
   - Implement the plugin interface defined in [`plugin_sdk/include/hipdnn_plugin_sdk/EnginePluginApi.h`](../plugin_sdk/include/hipdnn_plugin_sdk/EnginePluginApi.h)
   - See [MIOpen Provider Plugin](../../../dnn-providers/miopen-provider/) as a reference implementation.
   - See the [example engine plugin](../samples/example_engine_plugin/README.md) for a self-contained template that you can copy and rename.

2. **Implement Plugin API Functions**

   The underlying implementation below the plugin API level is entirely at the developer's discretion. While the following architectural components are recommended for code organization and maintainability, the only true requirement is to implement the exported API functions defined in `EnginePluginApi.h`. However, the common architectural pattern consists of:
   - **Engine Manager**: Manages available engines and their capabilities
   - **Engine**: Implements graph execution for specific operations (each engine must have a globally unique `int64_t` ID)
   - **Execution Plans**: Define how operations are executed
   - **Engine Name & ID**: Name your engine and place it in the [EngineNames](../data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp) registry

3. **Build and Deploy Plugin**
   - Configure CMake to build the plugin as a shared library
   - Install to the appropriate plugin directory where hipDNN can discover it at runtime

### Implementation Details

The Plugin SDK provides template interfaces that simplify plugin development. While you can implement the raw C API directly, using these interfaces is recommended for code organization and maintainability.

#### Using Plugin SDK Interfaces

**Template Parameters**: All SDK interfaces are templated on three types:
- `THandle` - Your plugin's handle type (wraps backend resources)
- `TSettings` - Your plugin's settings type (stores knob values)
- `TContext` - Your plugin's context type (holds the execution plan)

The **EngineManager** ([`EngineManager.hpp`](../plugin_sdk/include/hipdnn_plugin_sdk/EngineManager.hpp)) is responsible for:
- Creating and managing `IEngine` instances
- Reporting supported operations via `getApplicableEngineIds()`
- Delegating to the appropriate engine based on engine ID
- Handling resource allocation

For **Engine Implementations** ([`IEngine.hpp`](../plugin_sdk/include/hipdnn_plugin_sdk/interfaces/IEngine.hpp)):
- Each engine must have a unique inter-plugin `int64_t` identifier
- Implement `isApplicable()` to report graph support
- Implement `getDetails()` to return engine metadata and knobs, including numerical notes (see [Reporting Numerical Notes](#reporting-numerical-notes): an explicit empty list claims determinism and must not go through `EngineDetailsT::Pack`; an absent field reads as `NONDETERMINISTIC`)
- Delegate plan building to `IPlanBuilder` implementations

For **Plan Builder Implementations** ([`IPlanBuilder.hpp`](../plugin_sdk/include/hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp)):
- Implement `getCustomKnobs()` to expose configurable parameters
- Implement `initializeExecutionSettings()` to apply knob values
- Implement `buildPlan()` to create executable plans

**Execution plans** ([`IPlan.hpp`](../plugin_sdk/include/hipdnn_plugin_sdk/interfaces/IPlan.hpp)) for kernel engines:
- Map hipDNN operations to backend-specific kernel implementations
- Define memory layouts and data transformations
- Specify kernel launch configurations
- Handle device-specific optimizations

#### Best Practices

1. Organizing kernels by operation type
2. Efficiently managing device memory allocations and transfers
3. Validating inputs and provide meaningful error messages and logs via the sdk
4. Properly managing compute streams for asynchronous execution
5. Profiling kernels and optimize for target hardware
6. Validating and documenting supported operations, hardware requirements, and limitations
7. Including unit tests and integration tests

### Providing Knobs

Knobs allow plugin developers to expose configurable runtime parameters to end-users. This enables performance tuning, feature toggles, and algorithmic choices without requiring code changes or recompilation.

#### What are Knobs?

**Knobs** are runtime-configurable parameters that:
- Control engine behavior (e.g., enable benchmarking, select algorithms)
- Tune performance parameters (e.g., tile sizes, workspace limits)
- Allow users to make trade-offs (e.g., memory vs. performance)

Each knob has:
- **Unique identifier**: String-based ID following namespace conventions
- **Type**: Integer (int64), Float (double), or String
- **Default value**: Used when not explicitly set by the user
- **Constraints**: Valid ranges or explicit allowed values
- **Description**: Human-readable explanation

#### Knob Naming Conventions

Follow a hierarchical naming scheme to avoid conflicts:

```
<plugin_name>.<category>.<knob_name>
```

**Examples**:
```
miopen.conv.tile_size
miopen.global.benchmarking
rocblas.gemm.algorithm
custom_plugin.matmul.block_size
```

> [!IMPORTANT]
> The `global.*` namespace is **reserved** for standard knobs. Custom plugins must use their own namespace prefix.

**Standard global knobs** available for all plugins:
- `global.benchmarking` - Enable kernel benchmarking
- `global.workspace_size_limit` - Maximum workspace memory (operation-specific)

These constants are defined in [`GlobalKnobDefines.hpp`](../plugin_sdk/include/hipdnn_plugin_sdk/GlobalKnobDefines.hpp):

```cpp
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>

// Use the constants instead of string literals
hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME        // "global.benchmarking"
hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME // "global.workspace_size_limit"
```

#### Plugin SDK Knob Utilities

The Plugin SDK provides helper classes that simplify knob implementation:

| Class | Purpose |
|-------|---------|
| [`KnobFactory`](../plugin_sdk/include/hipdnn_plugin_sdk/KnobFactory.hpp) | Create knob definitions with constraints |
| [`KnobSettingFactory`](../plugin_sdk/include/hipdnn_plugin_sdk/KnobSettingFactory.hpp) | Create knob settings (for testing) |
| [`GlobalKnobDefines`](../plugin_sdk/include/hipdnn_plugin_sdk/GlobalKnobDefines.hpp) | Constants for standard global knobs |

The [`IPlanBuilder`](../plugin_sdk/include/hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp) interface includes a `getCustomKnobs()` method that plan builders implement to expose their knobs.

#### Registering Knobs with the Plugin SDK

Plugins expose knobs through the `IPlanBuilder::getCustomKnobs()` method. When hipDNN queries your engine for its details, the engine collects knobs from all applicable plan builders and includes them in the response.

```cpp
#include <hipdnn_flatbuffers_sdk/data_objects/knob_value_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> MyPlanBuilder::getCustomKnobs(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> knobs;

    if(!isApplicable(handle, opGraph))
    {
        return knobs;
    }

    hipdnn_flatbuffers_sdk::data_objects::KnobT sampleKnob;
    sampleKnob.knob_id = "myplugin.myoperation.myknob";
    sampleKnob.description = "Sample Knob Description";

    hipdnn_flatbuffers_sdk::data_objects::IntValueT defaultValue;
    defaultValue.value = 1;
    sampleKnob.default_value.Set(defaultValue);

    hipdnn_flatbuffers_sdk::data_objects::IntConstraintT constraint;
    constraint.min_value = 0;
    constraint.max_value = 4;
    constraint.step = 1;
    sampleKnob.constraint.Set(constraint);

    knobs.push_back(std::move(sampleKnob));

    return knobs;
}
```

#### Accessing Knob Settings in Your Plugin

When a user creates an execution plan with knob settings, those settings are passed in the `EngineConfig` to your plan builder. Your plugin should:

1. **Extract knob settings** in `initializeExecutionSettings()` or `buildPlan()`
2. **Validate settings** against your knob constraints
3. **Store settings** in your execution settings or plan
4. **Apply settings** during plan execution

**Using the IPlanBuilder Interface**

The recommended approach is to implement the [`IPlanBuilder`](../plugin_sdk/include/hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp) interface. This interface provides a clean separation between knob definition (`getCustomKnobs()`) and knob consumption (`initializeExecutionSettings()`, `buildPlan()`):

```cpp
#include <hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>

class MyPlanBuilder : public hipdnn_plugin_sdk::IPlanBuilder<MyHandle, MySettings, MyContext>
{
public:
    // Define the knobs this plan builder supports
    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> getCustomKnobs(
        const MyHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const override
    {
        // Return knob definitions (see "Registering Knobs" section above)
        return {};
    }

    // Initialize execution settings from knob values
    void initializeExecutionSettings(
        const MyHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
        MySettings& executionSettings) const override
    {
        // Extract and apply knob settings to execution settings
        for (const auto& setting : engineConfig.knobSettingWrappers()) {
            const std::string knobId = setting->knobId();

            if (knobId == hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME) {
                executionSettings.benchmarkingEnabled =
                    (setting->valueAs<hipdnn_flatbuffers_sdk::data_objects::IntValue>().value() == 1);
            }
            else if (knobId == "myplugin.tile_size") {
                executionSettings.tileSize =
                    setting->valueAs<hipdnn_flatbuffers_sdk::data_objects::IntValue>().value();
            }
        }
    }

    // Build the plan using the configured settings
    void buildPlan(
        const MyHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
        MyContext& executionContext) const override
    {
        // Build plan using engineConfig knob settings
    }
};
```

#### Validation Best Practices

1. **Validate during finalization**: The frontend validates against constraints, but plugins should also validate logical combinations:
   ```cpp
   // Example: Knob A can only be 1 if Knob B is 0
   if (knobA == 1 && knobB != 0) {
       return error("Knob A requires Knob B to be 0");
   }
   ```

2. **Provide defaults**: Always provide sensible default values so knobs are optional.

3. **Document constraints**: Clearly document valid ranges and value combinations in your knob descriptions.

4. **Log usage**: Log when non-default knob values are used to aid debugging.

#### Custom vs. Global Knobs

**Custom Knobs** (recommended for most use cases):
- Use your plugin namespace (e.g., `miopen.*`)
- Plugin-specific behavior
- Full control over semantics

**Global Knobs** (use existing ones when applicable):
- `global.benchmarking`: Enable benchmarking for kernel selection
- `global.workspace_size_limit`: Limit workspace memory (when applicable)

#### Engine-config workspace contract

The engine-config workspace query (`getMaxWorkspaceSize` in `IEngine`, `hipdnnEnginePluginGetWorkspaceSize` in the C API) **must** return at least the workspace of any plan the engine finalizes from that config. The frontend filters by this value before it finalizes a plan (`deselect_workspace_greater_than()`), so a smaller value lets a plan through. When a workspace limit is set, the frontend rejects a plan its call finalizes over the limit; otherwise it rejects nothing and logs a WARN when WARN logging is enabled. The frontend also sizes its estimate from this value.

The workspace reaches `execute` uninitialized. An engine that needs zeros clears it on the stream inside `execute`; it does not assume them.

#### Implementing `global.benchmarking`

The generic kernel ingestor engine (`hipdnn_plugin_sdk::ingestor`) implements the global benchmarking knob: setting `global.benchmarking=1` makes it build one candidate plan per catalog entry left after the knob filter and `global.workspace_size_limit` at plan build, time each on the device on the first `execute()`, and memoize the ranking per (graph content, device). The ranking survives the plan that measured it, and persists across processes when disk caching is enabled; a record is served only when it covers every kernel applicable to the graph, so a run whose filters remove a kernel benchmarks again each time. Per-field knobs plus `add_engine_sweep()` remain the way to sweep one metadata dimension and reach every kernel a declared field distinguishes; the two mechanisms are complementary. On a cold benchmarked build a kernel's preparation cost is paid once per candidate, and preparation errors surface at plan build; [Environment Configuration](./Environment.md#hipdnn_force_benchmarking) covers when a benchmarked record skips this. A provider adopting the ingestor needs no benchmarking code of its own: carry one `hipdnn_plugin_sdk::ingestor::IngestorSettings ingestorSettings` member on its `TSettings` type and a handle exposing `hipStream_t getStream() const`, and `GenericPlanBuilder` handles advertisement, knob reading, the `HIPDNN_FORCE_BENCHMARKING` override, and the composite plan.

A handle used with the ingestor **must** expose `hipStream_t getStream() const`: benchmarking's default timer brackets each candidate with HIP events on that stream. Both `GenericPlanBuilder` and `BenchmarkPlan` `static_assert` the requirement, so a handle without it fails to compile with a message naming it rather than failing at plan-build time. The requirement sits on the ingestor templates, not on `validateHandleType()`, so a provider that never instantiates them is unaffected. `BenchmarkPlan` accepts an optional `Timer` in place of that default; it exists so tests can prove candidate selection without a device, and is not part of any stability promise.

`Graph::autotune()` in `EXHAUSTIVE` mode primes every engine advertising the knob: it compiles a *separate* plan carrying `global.benchmarking=1`, executes it once, then discards that plan and compiles and times the plan it keeps from the original knob settings. Discarding is required, because that first execute samples every candidate, and timing it would measure the sampling sweep instead of a single kernel; the ingestor's `BenchmarkPlan` resolves once for the plan's lifetime (see `TheWinnerIsResolvedOnceAcrossRepeatedExecuteCalls`), so this is specifically about the priming execute, not a claim that a benchmarking-enabled plan resamples on every call. Priming therefore only pays off if its result survives in the provider: MIOpen's search populates a find-db that outlives the throwaway plan, and the ingestor's winner cache does the same. The ingestor keeps the measured ranking in its winner cache, keyed by (graph content, device), so the ranking survives the throwaway priming plan. An `EXHAUSTIVE` run samples the candidates only when the winner cache has no record that covers them. `HIPDNN_FORCE_BENCHMARKING=0` suppresses that cost.

The frontend sizes its workspace estimate for an engine that exposes `global.benchmarking` from the engine's workspace query with that knob set on the engine config. The workspace an engine reports for that configuration must therefore cover the priming plan's workspace, or EXHAUSTIVE priming is skipped when the caller allocates from `get_estimated_max_workspace_size()`.

A provider implementing `global.benchmarking` by hand rather than through the ingestor must apply `hipdnn_plugin_sdk::benchmarkingOverrideFromEnv()` as the ingestor and MIOpen do: consulted *outside* any config-validity branch and composed as `override.value_or(knobValue)` -- **never** an OR. An OR cannot express force-off, because a `false` override term never clears a `true` knob term, so `HIPDNN_FORCE_BENCHMARKING=0` could not override a knob-enabled run.

#### Deprecating Knobs

When a knob is no longer needed, mark it as deprecated rather than removing it. All knobs have a deprecated flag on them that can be set.

2. **Update documentation** to indicate the deprecation and recommend alternatives.

3. **Remove only during major version updates** to maintain backward compatibility.

### Reporting Numerical Notes

An engine reports numerical notes through the `numerical_notes` list of its `EngineDetails` (values from `<hipdnn_plugin_sdk/NumericalNote.h>`, see [RFC 0025](./rfcs/0025_NumericalNotes.md)). A plugin that does not set the field is reported `HIPDNN_NUMERICAL_NOTE_NONDETERMINISTIC`, so deterministic selection skips its engines. A UED declares notes by the ten lowercase cuDNN names; see [RFC 0020](./rfcs/0020_UniversalEngineDescriptor.md) §9.

- **Claim determinism with an explicit empty list.** Create the details with `CreateEngineDetails` or `CreateEngineDetailsDirect` and pass an empty vector. An empty list is a claim that no numerical note applies to the engine; make it only when a test proves bitwise-reproducible results across repeated runs of the same plan and inputs. Do not build the details with `EngineDetailsT::Pack`, which drops an empty list and so turns the claim into an absent field.
- **List the notes that apply.** An engine that is not deterministic lists `HIPDNN_NUMERICAL_NOTE_NONDETERMINISTIC` and any precision note that applies.
- **Omit the field when no test proves determinism.** Every engine defaults to `NONDETERMINISTIC`: results are not guaranteed bitwise reproducible.
- **Make the claim for the engine ID and the finalized graph.** Notes describe the engine for the finalized graph passed to `GetEngineDetails`, never a plan, a configuration or a knob setting.

### Tagging Ingestor Engines with Operation Families

A kernel ingestor engine's universal engine descriptor (UED) can name the operation families the engine serves, so a provider that loads descriptors lazily asks the engine only about graphs that hold those families (see [RFC 0028](./rfcs/0028_LazyEngineLoading.md)). Two optional UED keys carry the tag:

- **`operations`**: a list of opcodes from the `OPERATION_FAMILIES` table in `<hipdnn_plugin_sdk/ingestor/OperationFamily.hpp>`, one opcode per `NodeAttributes` arm (`sdpa`, `sdpa_bwd`, `convolution`, `convolution_bwd_data`, `rmsnorm`, `pointwise`, ...). Opcodes are exact and case-sensitive. The list is non-empty and holds no repeat. There is no wildcard: `"*"` is an unknown opcode, and leaving the key out is the only way to have the engine considered for every graph. An unknown opcode, an empty list or a repeat drops the engine when its UED is loaded, with an ERROR, and `hkp_pack` refuses the descriptor.
- **`operations_match`**: `"any"` (the default when the key is absent) or `"only"`, valid only beside `operations`. With `"any"` the engine is considered for a graph that holds at least one node of a listed family. With `"only"` it is considered only for a graph that holds at least one node and whose every node belongs to a listed family. A node whose type the build cannot classify passes both tests, so the engine's own matcher decides. Any other value, or the key without `operations`, drops the engine.

A UED is version `1.2` if and only if it carries `operations`; otherwise `1.1` when it declares `slots`, otherwise `1.0`. A UED labelled below `1.2` that carries either key is refused, and a runtime that predates `1.2` skips a `1.2` UED with a WARN. KDP versions do not change. Generators stamp the lowest version a file needs: the [IngestorGenerator](../tools/IngestorGenerator/README.md) stamps both keys and the version from `engine.operations` and `engine.operations_match` in its config.

To choose the tag:

- **List every family whose graphs the engine can accept.** Read the engine's `graph_match` and applicability code. For a fused graph, list the family of the node that makes the engine worth asking: a convolution-and-bias engine is `["convolution"]`. An engine that serves two arms lists both.
- **Treat the tag as a gate, not a match.** Passing the gate only means that the engine is asked; its own `isApplicable` still decides. A family left out makes the engine unselectable for graphs that lack the listed families, and nothing reports it. A pinned engine id is a graph query, so the gate applies to it too.
- **Use `"only"` for an engine that serves only whole graphs of its families.** A single-node engine, whose matcher rejects a graph with `nodeCount() != 1`, can ship `"only"`, such as a standalone pointwise engine, a standalone normalization engine or a convolution engine that takes no fused nodes. Under `"any"` such an engine is completed by every fused graph that holds a node of its family, and then declines it.
- **Tag a helper engine with the family of the engines that use it.** An engine whose `graph_match` admits no graph, and whose kernels other engines load directly, completes with them.

`OperationFamily.hpp` also provides the gate: `engineOperationMask(engine)`, `graphOperationMask(graph)` and `considered(engineMask, match, graphMask)`. `<hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>` provides the lazy load through `LazyDescriptorCatalog`: its constructor reads only `*.ued.json` at plugin load and `records()` gives one `UedRecord` per advertised engine, and `complete(engineId)` loads one engine's other descriptors when the engine is first used. A completion that fails declines the engine for the life of the loaded plugin library and logs one ERROR line naming the cause (`engine '<name>' declined at completion: <cause>`). The provider keeps the declined engine's id advertised, so it must expose the engine as one it failed to construct: applicability omits it and a by-id call reports it as not found, as [hip-kernel-provider](../../../dnn-providers/hip-kernel-provider/README.md#kernel-ingestor-engines-lazy-loading-and-operation-tags) does. An engine listed after plugin load has therefore passed only the checks a UED can be given alone. The eager entry points, `loadDescriptorCatalog` and `loadValidatedDescriptorSets`, are unchanged and stay the entry points for tools that need every descriptor checked.

### Saving Execution Plans from Ingestor Engines

A provider that builds plans with the generic kernel ingestor can let users save and load them. The plugin SDK supplies the pieces each dispatch handler needs; the provider supplies the payload format and the three plugin hooks. To support saving:

- **Opt in per dispatch handler.** Override `saveLaunchInputs` and `restoreLaunch` in `hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler`. The defaults return no value, which means the handler does not support saving or restoring. In the same handler, override `supportsSaving` to return true.
- **Save launch inputs under a versioned name.** `saveLaunchInputs` returns the handler's named, typed launch inputs (never computed grid or argument values) with a versioned dispatch name. Register the handler under that versioned name as well as under the dispatch symbol its descriptors use, so a loaded plan finds the handler whose contract gives the values their meaning.
- **Change the version when the contract changes.** The version identifies the contract between the saved values and the launch. It is not the format version of the saved file. A saved plan can pair an older code object with the current launch. Use a new version when one of these items changes:
  - The names, types, or meanings of the values.
  - The kernel arguments that the launch passes: their order, count, kinds, sizes, or meanings.
  - How the launch calculates the grid, the block, or the dynamic LDS from the values.
  - The size or layout of the workspace the launch uses.

  Keep the handler of the old version registered while plans saved with that version must load.
- **Opt in to several launches.** A handler for a kernel with several launches (RFC 0017 §15.1), or one that launches a second kernel from the code object of a one-launch kernel, also overrides `supportsSavingAllLaunches` to return true, `restoreLaunches` to rebuild the prepared dispatch from the launch inputs and one `SavedKernelCode` for each launch, and, in the hip-kernel-provider, names each launch in `IngestorPreparedDispatch::launchedKernels()`. On restore the provider fills `SavedKernelCode::launchName` from the payload and the handler reads it (empty only for a stage that launches one kernel). The provider restores every stage of an opted-in handler through `restoreLaunches`, a stage with one kernel included (one code, empty `launchName`), and restores a plan of one launch without slots through `restoreLaunch` (kind 1). An opted-in handler provides both. The handler vouches for every launch, and for a second kernel it launches from the same code object. See [RFC 0009](./rfcs/0009_CompiledPlanSerialization.md#save-rules).
- **Save the chosen plan.** `IPlan::saveablePlan()` gives the single-kernel plan to save. A `BenchmarkPlan` returns one only after its first execute has chosen a kernel. A slot program (RFC 0021) is not reached through `saveablePlan()`: the hip-kernel-provider saves it as a multi-kernel plan, and a benchmarking slot program saves the program that its first execute served. A provider that saves slot programs reads them through `SlotProgramPlan::stages()`, `SlotProgramPlan::alignedSharedBytes()` and `SlotProgramBenchmark::servedProgram()`.
- **Export the hooks.** Export the three hooks listed under [Plugin API](#plugin-api). Tell your own plans apart from the plans of your other engines in the save hook, for example by the plan type.
- **Report the note.** Report `HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION` only for an engine that can save every plan. Every launch of every kernel must have a source kind that the save hook accepts. Every dispatch handler must return true from `supportsSaving`, and a handler for a kernel with several launches, or for a second kernel launched from the code object of a one-launch kernel, must also return true from `supportsSavingAllLaunches`.
- **Report SUPPORTS_GRAPH_CAPTURE only for a capture-safe engine.** Report `HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE` only when `execute` only enqueues work on the handle's stream, with default settings (benchmarking off), including on the first execute of a plan. `execute` must not synchronize the host, wait on an event, allocate or free memory, call a synchronous memcpy, read device memory on the host, or unload a module. For a kernel ingestor engine, declare the `supports_graph_capture` tag in `behavior_notes` of the descriptor. See [Execution contract for engines](#execution-contract-for-engines).
- **Keep the note and the hooks in agreement.** The frontend's `to_binary()` includes the plan for every engine that reports the note, and fails if that save fails, with no fallback to the graph only.

### Execution contract for engines

Engines are expected to be graph-capture capable by default: `execute` can be captured, including a plan's first execute, in the Global, ThreadLocal and Relaxed capture modes. Applications record `execute` in a HIP graph, so an engine that allocates memory or synchronizes breaks their capture.

- **Do not allocate or synchronize outside the caller's buffers.** At every stage (support queries, workspace queries, plan build, `execute`, plan serialization and deserialization, and destruction), a provider allocates no device or pinned host memory beyond the variant pack and the workspace, and does not synchronize the host with the device or a stream. Blocking copies and memsets, `hipFree` and `hipHostFree` all synchronize. Another thread may be capturing while a plan is built or destroyed, and an allocation or synchronization in plan build or destroy invalidates a Global-mode capture on that thread. Handle creation can hold persistent library state, never scratch memory or workspace. Host heap belongs to plan build; `execute` uses only small temporaries it frees before returning. The one exception is loading kernel code objects: do it at plan build or deserialization (next bullet), never in `execute`. HIP does not check a load against another thread's capture, but unloading a module at plan destroy is checked like `hipFree` and invalidates a Global-mode capture.
- **Pass plan-constant data without a host copy.** A `hipMemcpyAsync` from pageable host memory (a `std::vector`, the stack, `new`) runs synchronously, eagerly and at every launch of a captured graph, so it counts as synchronization. Pass constant data as kernel arguments, write a few words into the workspace with on-stream `hipMemsetD32Async`, or launch a kernel that writes the data into the workspace from its kernel arguments. Kernel arguments below 256 KiB are fine on HIP; CUDA's 4 KiB parameter limit does not apply.
- **Load code objects at build.** Load kernel code objects when the plan is built or deserialized, not in `execute`.
- **Time only in benchmarking paths.** The only exceptions are benchmarking and autotune timing paths (`global.benchmarking`, `Graph::autotune()`, the timed-execute and profiling APIs), which can synchronize and allocate timing memory, and the integrations described in the last bullet.
- **Report the note.** An engine that meets this contract reports `HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE` (see [Saving Execution Plans from Ingestor Engines](#saving-execution-plans-from-ingestor-engines)).
- **Document library behavior you cannot control.** Where a provider integrates a library whose behavior hipDNN cannot control (for example MIOpen), the allocation, synchronization or capture behavior that library imposes is documented in that provider's section, and its engines do not report `SUPPORTS_GRAPH_CAPTURE` unless they capture. Behavior not documented there is a violation.

### Upgrading Kernel Ingestor Integrations

A Universal Engine Descriptor (UED) fills `graph_match` with one of two arms: `native`, a C++ function the provider registers, or `nodes`, a declarative graph pattern ([RFC 0020 §4.3](./rfcs/0020_UniversalEngineDescriptor.md#43-the-nodes-pattern-normative)). Both arms are supported. This section lists what a provider that uses the generic kernel ingestor changes when it upgrades to the hipDNN that adds the `nodes` arm.

#### 1. `graph_match`: nothing to change for a native engine

A provider whose engines use the `native` arm, or no `graph_match`, needs no code change. The declarations such a provider uses already exist in hipdnn_plugin_sdk 1.1.0, and a native engine keeps its engine selector revision, so trained heuristic models keep matching it:

- `EngineDescriptor::graphMatchNativeSymbol` (`std::string`, in `hipdnn_plugin_sdk/ingestor/Descriptors.hpp`): the symbol of the `native` arm. It is empty when the UED declares no `native` arm.
- The overloads that take the symbol as a string: the `KernelIngestorSharedState` and `KernelIngestorStateManager` constructors, and `makeStateManager<THandle>(set, symbol)`. An empty string or a braced `{}` means no `graph_match`.
- `KernelIngestorSharedState::graphMatchFn()`: the function the native symbol resolved to.
- `makeEngine()`, which serves whichever arm the UED declares.

The string overloads and `graphMatchFn()` carry only the `native` arm. For an engine whose UED declares a `nodes` pattern:

- `graphMatchFn()` returns `nullptr`.
- `makeStateManager(set, symbol)` throws `std::invalid_argument`, so the pattern is never silently dropped. This includes `makeStateManager(set, {})`, because a braced `{}` selects the string overload.

##### Serving a `nodes` pattern

Code that builds a state manager itself, rather than through `makeEngine()`, uses the declarations below to serve a `nodes` pattern. They are introduced in hipdnn_plugin_sdk 1.2.0:

- `EngineDescriptor::graphMatchPattern` (`std::shared_ptr<const CompiledGraphPattern>`): the `nodes` arm, compiled when the UED is read. It is null when the UED declares no `nodes` arm. The loader sets at most one of `graphMatchNativeSymbol` and `graphMatchPattern`.
- `CompiledGraphPattern` and `compileGraphPattern()` (`hipdnn_plugin_sdk/ingestor/CompiledGraphPattern.hpp`).
- `NativeGraphMatch`, `GraphMatch` and `engineGraphMatch()` (`Descriptors.hpp`).
- The `KernelIngestorSharedState` and `KernelIngestorStateManager` constructors and the `makeStateManager<THandle>(set, graphMatch)` overload that take a `GraphMatch`.
- `KernelIngestorSharedState::graphMatch()`, which returns the engine's graph match as a `ResolvedGraphMatch`: `std::monostate`, the resolved `GraphMatchFn`, or the compiled pattern.

To serve whichever arm the UED declares, follow these steps:

1. Call `engineGraphMatch(set.engine)` before you move `set`. It returns a `GraphMatch`: `std::monostate` for no `graph_match`, `NativeGraphMatch{symbol}` for the `native` arm, or the compiled pattern for the `nodes` arm.
2. Pass the result to the overload that takes a `GraphMatch`.

```cpp
using namespace hipdnn_plugin_sdk::ingestor;

auto graphMatch = engineGraphMatch(set.engine);
auto manager = makeStateManager<MyHandle>(std::move(set), std::move(graphMatch));
```

To opt out of graph matching for an engine with a pattern, pass `GraphMatch{}` or `std::monostate{}` instead.

#### 2. Remove duplicate JSON keys

The descriptor loader rejects a JSON object that repeats a key, at any depth, in every descriptor file type except the kernel descriptor pack (KDP, `.kdp.json`). The whole file fails to load, and the loader logs an ERROR naming the key and the file (`parseDescriptorDocument()` in `DescriptorLoader.hpp`; the Universal Heuristic Descriptor (UHD) reader, `readUhdDocument()`, refuses repeated keys too). A KDP is read in a single pass that keeps the last occurrence of a repeated key. `hkp_pack` rejects a repeated key in every descriptor it reads, the KDP included.

#### 3. Expect the reference native packs to decline malformed graphs

The hip-kernel-provider's pointwise and convolution native graph matches publish their bindings through `publishTensor()` and `publishGraph()` (`hipdnn_plugin_sdk/ingestor/BindingPublication.hpp`). They decline a graph, so the engine reports no support, when any of these holds:

- A pointwise float attribute (`relu_lower_clip`, `relu_upper_clip`, `relu_lower_clip_slope`, `swish_beta`, `elu_alpha` or `softplus_beta`) is NaN or infinite.
- A stored scalar tensor value is NaN, infinite, or has a magnitude greater than `FLT_MAX` (rejected before rounding to a 32-bit float).
- An enum value has no name: an operand data type, the node's compute data type, the pointwise mode or the convolution mode.
- An operand has an extent of zero or less, or its element count overflows `int64_t`.
- A convolution operand has an extent greater than `INT_MAX`.

#### 4. Check callers of `isTensorPacked()` and of INT8 scalar reads

`isTensorPacked()` (`hipdnn_data_sdk/utilities/ShapeUtilities.hpp`) returns true only when the tensor fills a dense, non-overlapping block in some axis order. It returns false when:

- Any extent is zero or negative.
- An axis with more than one element has a zero or negative stride.
- Two elements share an offset, even when the span equals the element count (for example dims `{2, 2, 2}` with strides `{1, 1, 5}`).
- The element count overflows `int64_t`.

Strides on size-one axes are ignored, and a rank-0 tensor is packed.

An INT8 scalar's stored byte is read as a signed `int8_t`, so the stored byte `0xFF` reads as `-1`, not `255`. This applies to `extractValueFromTensorValue()` and `extractFiniteFloatFromTensorValue()` in `hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp`.

#### 5. Check your descriptors before you upgrade

Run `hkp_pack` over each authored descriptor root. It applies the duplicate-key rule above, and it resolves any `nodes` pattern against the op-schema registry. See [Op-schema registry for `graph_match.nodes`](../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md#op-schema-registry-for-graph_matchnodes) for the registry options.

```bash
cd dnn-providers/hip-kernel-provider/descriptor-packaging
python3 tools/hkp_pack.py \
    --source-root <authored root> \
    --out-root /tmp/hkp-check/out \
    --inter-root /tmp/hkp-check/inter \
    --arches gfx942 \
    --hip-compiler /opt/rocm/lib/llvm/bin/clang++ \
    --generic-targets-json ../../../projects/hipdnn/plugin_sdk/data/gpu_generic_targets.json \
    --kpack-python-dir <directory containing rocm_kpack> \
    --source-label upgrade-check
```

For a runtime descriptor tree that is already packed, run `hipdnn_validate_descriptors <root>` from a build with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`. It loads the tree with the new loader rules.

## Plugin Architecture

### Directory Structure for Kernel Engine Plugins

Your plugin should be structured as an independent project:

```
your_kernel_plugin_project/
├── CMakeLists.txt
├── YourPlugin.cpp           # Main plugin entry point
├── EngineManager.cpp        # Engine management
├── engines/
│   ├── EngineInterface.hpp  # Engine interface
│   ├── YourEngine.cpp       # Engine implementation
│   └── plans/                # Internal plans
├── tests/                    # Plugin-specific tests
└── integration_tests/        # End-to-end integration tests
```

### Build Configuration
Your plugin's CMakeLists.txt should:
- Build as a shared library
- Link against hipDNN Data SDK and Plugin SDK
- Set appropriate install paths
- Link to required compute libraries (ie. HIP)

#### Using hipDNN SDKs in External Plugins

When building an external plugin, the hipDNN Data SDK provides CMake variables to help you install your plugin in the correct location:

- **Absolute path** (`HIPDNN_FULL_INSTALL_PLUGIN_ENGINE_DIR`):
  - Computed at `find_package()` time relative to the installed hipDNN location
  - This is intended for **developer use only**

- **Relative path** (`HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR`):
  - **Recommended for installations**
  - Automatically prepends the `CMAKE_INSTALL_PREFIX` of the consumer
  - Remains correct when setting the prefix during the CMake install command

```cmake
find_package(hipdnn_data_sdk CONFIG REQUIRED) # or hipdnn_frontend which includes hipdnn_data_sdk

# Example: Configure your plugin to install to the correct location
install(
    TARGETS your_plugin_name
    LIBRARY DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}
)
```

This ensures your plugin will be installed to the same directory structure that hipDNN expects for plugin discovery.

#### Build and Install Directory Structure

The hipDNN build system maintains consistent directory structures for plugins:

**Build directory structure:**
```
build/lib/
└── hipdnn_plugins/
    └── engines/
        └── your_plugin.so
```

**Install directory structure:**
```
/opt/rocm/lib/
└── hipdnn_plugins/
    └── engines/
        └── your_plugin.so
```

External plugins should follow this same structure to ensure compatibility.

## Plugin Loading

hipDNN supports dynamic plugin loading with configurable search paths.

### Default Plugin Loading

By default, hipDNN loads plugins from:
```
./hipdnn_plugins/engines/
```

This path is relative to the backend shared library location, typically:
```
/opt/rocm/lib/
```

**Default structure example:**
```
/opt/rocm/lib/
└── hipdnn_plugins/
    └── engines/
        ├── miopen_plugin.so
        └── other_plugin.so
```

### Environment Variable Override

You can override the default plugin directory using the `HIPDNN_PLUGIN_DIR` environment variable. This is particularly useful for testing and development:

```bash
# Load plugins from a custom directory
export HIPDNN_PLUGIN_DIR=/path/to/test/plugins

# Example: Load test plugins during testing
export HIPDNN_PLUGIN_DIR=/home/user/hipDNN/build/lib/test_plugins
```

When `HIPDNN_PLUGIN_DIR` is set, hipDNN will **only** load plugins from the specified directory and supplementary custom paths, ignoring the default location. This allows complete control over which plugins are loaded, which is essential for:
- Running tests with test-specific plugins
- Development and debugging of new plugins
- Isolating production plugins from test plugins

### Custom Plugin Paths

Prior to creating a hipDNN handle, you can specify custom plugin paths using the `hipdnnSetEnginePluginPaths_ext` function:

```c
hipdnnStatus_t hipdnnSetEnginePluginPaths_ext(
    size_t num_paths,
    const char* const* plugin_paths,
    hipdnnPluginLoadingMode_ext_t loading_mode
);
```

### Plugin Symbol Resolution
All plugins are loaded with `RTLD_NOW` to ensure that all symbols are resolved at load time. This means
that all dependencies must be satisfied when the plugin is loaded. To avoid symbol conflicts, all plugins must be built with with `-fvisibility=hidden` to limit symbol exposure.

#### Path Resolution

Custom paths can be:
- **Relative paths**: Resolved from the backend shared library location
- **Absolute paths**: Used as specified

#### Loading Modes

| Mode | Description |
|------|-------------|
| `HIPDNN_PLUGIN_LOADING_ADDITIVE` | Adds new paths to the existing plugin search paths |
| `HIPDNN_PLUGIN_LOADING_ABSOLUTE` | Only loads from the specified paths |

#### Example Usage

```c
// Add custom plugin directories
const char* custom_paths[] = {
    "/home/user/my_plugins",        // Absolute path
    "./local_plugins",              // Relative to backend shared library
    "/opt/custom/hipdnn/plugins"
};

hipdnnSetEnginePluginPaths_ext(
    3,                              // Number of paths
    custom_paths,                   // Array of path strings
    HIPDNN_PLUGIN_LOADING_ADDITIVE  // Add to existing paths
);
```

Plugins are loaded according to the selected path schema during hipDNN handle creation. While a handle is live, a call succeeds only when its paths equal the full configured path set (compared as written, ignoring order and duplicates) and its loading mode equals the current one; it then changes nothing. Any other call fails with `HIPDNN_STATUS_NOT_SUPPORTED`, including an `HIPDNN_PLUGIN_LOADING_ADDITIVE` call whose paths are all configured already but are not the whole set. Destroy every handle before changing the paths.

### Querying Loaded Plugins

After creating a hipDNN handle, you can query which engine plugins were successfully loaded using the `hipdnnGetLoadedEnginePluginPaths_ext` function:

```c
hipdnnStatus_t hipdnnGetLoadedEnginePluginPaths_ext(
    hipdnnHandle_t handle,
    size_t* num_plugin_paths,
    char** plugin_paths,
    size_t* max_string_len
);
```

This function uses a two-call pattern:

1. **First call** - Query the number of plugins and required buffer size:
    ```cpp
    size_t num_plugins = 0;
    size_t max_len = 0;

    hipdnnGetLoadedEnginePluginPaths_ext(handle, &num_plugins, nullptr, &max_len);
    ```

2. **Second call** - Retrieve the actual plugin paths:
    ```cpp
    hipdnnGetLoadedEnginePluginPaths_ext(handle, &num_plugins, nullptr, &max_len);

    std::vector<std::vector<char>> buffers(num_plugins, std::vector<char>(max_len));
    std::vector<char*> ptrs;
    ptrs.reserve(num_plugins);
    for(size_t i = 0; i < num_plugins; ++i) ptrs.push_back(buffers[i].data());

    hipdnnGetLoadedEnginePluginPaths_ext(handle, &num_plugins, ptrs.data(), &max_len);

    for(size_t i = 0; i < num_plugins; ++i)
    {
        std::cout << "Loaded plugin: " << buffers[i].data() << '\n';
    }
    ```

## How to Test Plugins

> [!IMPORTANT]
> Testing is crucial for ensuring plugin reliability and correctness. Plugins should include both unit tests and integration tests to validate their functionality.

### Test Structure

Following the [Testing Strategy](./testing/TESTING_STRATEGY.md), plugins should organize tests as follows:

```
your_kernel_plugin_project/
├── tests/                    # Unit tests
│   ├── TestEngine.cpp
│   ├── TestKernels.cpp
│   └── TestUtilties.cpp
└── integration_tests/        # End-to-end integration tests
    ├── Operation1Test.cpp
    └── Operation2Test.cpp
```

### Unit Tests

Unit tests focus on the internal implementation of your plugin components:

- **Location**: `<plugin_root>/tests/`
- **Purpose**: Test individual components in isolation (engines, utilities, kernel logic)
- **Requirements**:
  - Must be fast-running
  - GPU operations must be marked with `SKIP_IF_NO_DEVICES()` macro
  - Use mocking/stubbing for dependencies where appropriate
  - Should work on both Windows and Linux

### Integration Tests

Integration tests validate end-to-end functionality of your plugin. They come in two kinds.

**Graph correctness (shared suite).** Test that a graph runs on your engine and produces correct results with bundles in the shared integration test suite, not with plugin-local C++ tests. Add your provider as an engine lane and add or extend bundles and support claims. See [Adding tests](../../../dnn-providers/integration-tests/docs/adding-tests.md#add-an-engine-lane) and [Running the integration tests](../../../dnn-providers/integration-tests/docs/running-tests.md). The shared suite's C++ graph tests are kept for special cases and build only with `-DBUILD_CPP_GRAPH_TESTS=ON`.

**Provider-specific cases.** Keep tests for behavior that only your plugin has in `<plugin_root>/integration_tests/`:

- **Location**: `<plugin_root>/integration_tests/`
- **Purpose**: Validate plugin behavior that bundles cannot express
- **Requirements**:
  - Enable tests for all supported ASICs
  - GPU typically required for meaningful validation
  - Tests are divided into two categories described by the prefix argument passed to INSTANTIATE_TEST_SUITE_P
    - **Smoke** - These tests are designed to test features using the smallest possible shape and run quickly (combined smoke test run time must be under 5 mins)
    - **Full** - These tests can contain regression shapes, large shapes, or slow shapes

Moreover, see our [general testing principles](./testing/TESTING_STRATEGY.md#methodology).

## Example: [MIOpen Provider Plugin](../../../dnn-providers/miopen-provider/)

The MIOpen Provider Plugin is a complete example of a kernel engine plugin. It demonstrates how a plugin integrates with hipDNN and delegates execution to a backend. Furthermore, it incorporates the recommended structure and best practices for kernel engine plugins.

At a high level, it:
- Initializes and manages the GPU context using MIOpen handles
- Translates hipDNN tensors into MIOpen tensor descriptors
- Dispatches MIOpen kernels to execute operations
- Coordinates streams and handles synchronization

### Structure
- **Main Plugin**: [`MiopenPluginPublic.cpp`](../../../dnn-providers/miopen-provider/MiopenPluginPublic.cpp) - Entry point and plugin registration
- **Container**: [`MiopenContainer.cpp`](../../../dnn-providers/miopen-provider/MiopenContainer.cpp) - Owns the `EngineManager` that manages MIOpen engines
- **MIOpen Engine**: [`MiopenEngine.cpp`](../../../dnn-providers/miopen-provider/engines/MiopenEngine.cpp) - Implements graph execution using MIOpen kernels

## Troubleshooting

### Plugin Loading Failures

When a plugin fails to load or initialize, hipDNN logs an error and continues loading other plugins. Common issues include:

#### Plugin Handle Creation Fails

If you see errors like "Failed to create handle for plugin 'PluginName'", this typically indicates:
- Missing dependencies that the plugin requires at runtime
- GPU initialization failures (e.g., no compatible device found)
- Plugin internal initialization errors

**Solution**: Check that all plugin dependencies are satisfied and a compatible GPU device is available.

#### Null Handle Returned

If you see "Plugin 'PluginName' returned null handle", the plugin's `hipdnnEnginePluginCreate` function returned a null pointer without throwing an exception.

**Solution**: Review the plugin's handle creation logic to ensure it either returns a valid handle or throws an exception with a meaningful error message.

### Symbol Collisions Between Plugins

#### Symptoms

When multiple plugins are loaded and one or more plugins don't properly hide their symbols, you may encounter:

- Handle collision errors: "Plugin 'PluginName' returned a handle that collides with another plugin"
- Unexpected behavior where one plugin's functions are called instead of another's
- Crashes or undefined behavior during plugin operations

This occurs because dynamically loaded shared libraries can inadvertently share symbols, causing one plugin's function to override another's.

#### Example Error Log

```
[ERROR] Plugin 'my_plugin' returned a handle that collides with another plugin.
        This may indicate a symbol collision between plugins.
        Ensure all plugins are built with -fvisibility=hidden.
```

#### Solution

All plugins **must** be built with symbol visibility hidden to prevent symbol collisions:

1. **CMake Configuration**: Add the following to your plugin's CMakeLists.txt:
   ```cmake
   set(CMAKE_CXX_VISIBILITY_PRESET hidden)
   set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
   ```

2. **Compiler Flags**: Alternatively, add `-fvisibility=hidden` to your compiler flags:
   ```cmake
   target_compile_options(your_plugin PRIVATE -fvisibility=hidden)
   ```

3. **Explicit Symbol Export**: Only export the required plugin API symbols. The plugin SDK macros handle this automatically when visibility is hidden by default.

#### Verification

To verify your plugin has proper symbol visibility:

```bash
# List exported symbols (should only show plugin API functions)
nm -gD your_plugin.so | grep " T "

# Expected output should only contain:
# hipdnnEnginePluginCreate
# hipdnnEnginePluginDestroy
# hipdnnEnginePluginGetAllEngineIds
# hipdnnEnginePluginGetEngineName
# ... (other plugin API functions)
```

If you see many internal symbols exported, your visibility settings are incorrect.
