---
id: C8b
kind: white-box
area: hip-kernel-provider SDPA engines, kernel-ingestor engine and FlyDSL kernels
paths:
  - dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/**
  - dnn-providers/hip-kernel-provider/src/engines/hip_flash2_engine/**
  - dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/**
  - dnn-providers/hip-kernel-provider/flydsl/**
  - dnn-providers/hip-kernel-provider/rocke/**
  - dnn-providers/hip-kernel-provider/descriptor-packaging/**
risk: 8
start:
  - dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/AsmSdpaEngine.cpp
  - dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.cpp
  - dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/IngestorPacks.cpp
  - dnn-providers/hip-kernel-provider/flydsl/COVERAGE.md
checklist-source: brief
---

# C8b: SDPA, kernel-ingestor and FlyDSL engines

Review the assembly SDPA engine, the kernel-ingestor engine and the FlyDSL kernel set, then reproduce each defect through a
public surface with the engine forced. SDPA engines serve narrow shape, mask and data-type windows per architecture; the
risk is a window the checks admit but the kernel does not serve (a sequence past one tile, a head size, a mask or data type
the launch parameters mishandle). Each such defect needs a device on the arch that has the engine; queue it through the
runner. The FlyDSL coverage file in the provider lists what its own tests already cover.

## Checklist

### C8b.1 ASM SDPA applicability
Which mask, window, data-type, head-size, dropout, bias and ragged properties the engine's checks verify, against what the
forward and backward kernels support on each architecture.

### C8b.2 ASM SDPA forward plan
Launch-parameter and argument construction for forward: tile counts, sequence lengths at and past a tile, strides, scale and
mask arguments, stats output, workspace, module cache.

### C8b.3 ASM SDPA backward plan
The same for backward, including gradient accumulation buffers, the dK and dV paths, and the data types per architecture.

### C8b.4 Flash-style HIP SDPA engine
Dispatch, plan builder, kernel utilities and variants: checks against what the kernels support.

### C8b.5 Kernel-ingestor engine
Descriptor and pack loading, variant selection and shortlist limits, launch restoration, handle and device resolution,
serialization of plans, behavior for a descriptor that matches no variant.

### C8b.6 FlyDSL attention kernels
Forward, decode, backward (merged and split) for each architecture family: generated descriptors against kernel
preconditions, head padding, dropout mask, layout models.

### C8b.7 FlyDSL normalization kernels
RMSNorm forward and backward: descriptor preconditions, shapes and data types admitted against those served.

### C8b.8 Generators, tools and descriptor catalogs
Descriptor generators, enumerations and catalog coverage, drift guards: a generated descriptor that promises more than its
kernel does.
