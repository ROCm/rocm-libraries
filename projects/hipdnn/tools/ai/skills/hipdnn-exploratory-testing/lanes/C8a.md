---
id: C8a
kind: white-box
area: hip-kernel-provider core and HIP MLOps operations via the kernel ingestor engine
paths:
  - dnn-providers/hip-kernel-provider/src/core/**
  - dnn-providers/hip-kernel-provider/src/compilation/**
  - dnn-providers/hip-kernel-provider/src/device/**
  - dnn-providers/hip-kernel-provider/src/utilities/**
  - dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/**
  - dnn-providers/hip-kernel-provider/include/**
risk: 14
start:
  - dnn-providers/hip-kernel-provider/README.md
  - dnn-providers/hip-kernel-provider/src/core/ApplicabilityManager.cpp
  - dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/KernelIngestorEngine.cpp
  - dnn-providers/hip-kernel-provider/src/compilation/KpackModuleCache.hpp
checklist-source: brief
---

# C8a: hip-kernel-provider core and HIP MLOps operations

Review the provider's shared runtime and the HIP MLOps operations served through the kernel ingestor engine, then reproduce
each defect through a public surface with the engine forced. Those operations cover batchnorm, layernorm, RMSNorm and
resample; their applicability checks and descriptors must cover every property the kernels depend on. Kernel launch limits,
module caches and code-object loading are shared by every engine in the provider, so a defect there is high leverage.

## Checklist

### C8a.1 Plugin core and handle
Plugin entry points, handle and container, settings, graph schema checks, serialization of plans, the applicability manager
and pool.

### C8a.2 Compilation and kernel loading
Kernel compilation, program and module caches, code-object loading, packed-kernel archive and loader, launch limits,
digest and hashing, cache keys that must include everything the kernel depends on.

### C8a.3 Device layer
Device property providers, scoped device selection, behavior with several devices or an unknown architecture.

### C8a.4 Kernel-ingestor applicability checks
For each HIP MLOps operation served through the kernel ingestor engine, the graph properties the kernel and plan read
against the properties the applicability checks and descriptor constraints verify (data types, strides, dimensions, optional
tensors, epsilon forms).

### C8a.5 Batchnorm kernels and descriptors
Training, inference, variance-extension and backward descriptors and kernels: bounds, reductions, statistics, layout.

### C8a.6 Layernorm and RMSNorm kernels and descriptors
Forward and backward: normalized-dimension handling, dtype conversions, workspace, bias gradient flags.

### C8a.7 Resample kernels and descriptors
Forward and backward modes, window arithmetic, padding, index tensors, bounds.

### C8a.8 Kernel utilities
Common kernel types, reduction helpers, type conversions and block-size choices shared by the kernels.
