.. meta::
  :description: Learn about common terms used in hipDNN.
  :keywords: hipDNN, ROCm, terms, definitions

.. _glossary:

***************
hipDNN glossary
***************

- **Autotune**: Runtime benchmarking of candidate engines (and optionally knob configurations) for a graph on the target GPU to find the fastest execution plan.
- **Behavior Note**: Metadata reported by an engine describing behavioral characteristics of a configuration, such as workspace requirements or runtime constraints.
- **DAG (Directed Acyclic Graph)**: A graph structure representing tensor operations where edges indicate data flow and no cycles exist.
- **Engine**: A component capable of executing one or more types of operation graphs.
- **Engine Config**: Configuration parameters that specify how an engine should execute a particular graph.
- **Engine ID**: The 64-bit integer that identifies an engine throughout hipDNN.
- **Engine Name**: The human-readable name for an engine. Unique across loaded engines. See :ref:`engine-names`.
- **Execution Context**: Runtime state and resources needed to execute a specific plan.
- **Execution Plan**: A compiled, ready-to-execute representation of an operation graph for a specific engine.
- **Heuristic / Heuristic Mode**: A policy-driven mechanism (``HeuristicMode::A``, ``HeuristicMode::B``, ``HeuristicMode::FALLBACK``, ``HeuristicMode::INSTANT``) that ranks applicable engines for a graph without running GPU benchmarks.
- **Kernel Ingestor**: A descriptor-driven engine framework used by ``hip-kernel-provider`` to register and dispatch precompiled kernels, model artifacts, and heuristics from JSON descriptors.
- **Knob**: A named, typed configuration parameter exposed by an engine (with optional constraints) to customize plan generation or execution behavior. See :ref:`knobs`.
- **KnobSetting**: A specific value assigned to a knob (via its knob ID) and passed to an engine when building an execution plan.
- **Numerical Note**: Metadata reported by an engine describing numerical properties of a configuration, such as accumulator precision, down-conversion, or determinism.
- **Pass-by-Value Tensor**: A small scalar tensor whose value is passed directly on the host rather than through a device memory pointer. See :ref:`pass-by-value-tensors`.
- **Plan Builder**: A component responsible for determining if an engine can handle a graph and constructing execution plans.
- **Plugin**: A dynamically loaded library that provides engine or heuristic implementations via the hipDNN plugin C ABI.
- **Provider**: A plugin library that supplies one or more hipDNN execution engines (for example, ``miopen-provider``, ``hipblaslt-provider``, or ``hip-kernel-provider``).
- **Ragged Tensor**: A tensor whose variable-length sequences are packed contiguously with an accompanying offset tensor to avoid padding waste.
- **Universal Descriptors (UKD / UMD / UED / UHD)**: JSON descriptor formats used by the kernel ingestor: Universal Kernel Descriptor (UKD), Universal Model Descriptor (UMD), Universal Engine Descriptor (UED), and Universal Heuristic Descriptor (UHD).
- **Variant Pack**: A runtime mapping from graph tensor UIDs to device (or host pass-by-value) memory pointers passed to ``execute()``.
- **Workspace**: Temporary memory buffer required by an engine to execute operations.
