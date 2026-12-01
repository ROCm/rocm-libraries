---
id: F-HKP
kind: white-box-fuzz
area: hip-kernel-provider, tensor-property fuzzing per engine
paths:
  - dnn-providers/hip-kernel-provider/**
risk: 6
start:
  - projects/hipdnn/docs/OperationSupport.md
  - dnn-providers/hip-kernel-provider/README.md
  - dnn-providers/hip-kernel-provider/flydsl/COVERAGE.md
  - dnn-providers/hip-kernel-provider/src/core/ApplicabilityManager.cpp
checklist-source: hazard-knowledge
provider: hip-kernel-provider
---

# F-HKP: property fuzzer for the hip-kernel-provider

Find tensor properties that an engine accepts but then mishandles. A property fuzzer changes one property of a legal graph
at a time and checks that the engine either declines cleanly or computes the right result. The provider hosts several engine
families (the general kernel engine, the assembly and FlyDSL SDPA engines, the kernel-ingestor engine), each with its own
checks, and most serve only some architectures: a section for an engine the arch lacks is a skip with a reason, not a pass.

## Sections

The sections come from the run's inputs, not from this brief. With `hazard-knowledge:` given, one section per property in
the property checklist and per engine in the provider's matrix; without it, one per operation family the provider's entry in
`OperationSupport.md` lists. A row of `COVERAGE.md` names one section. Hazard rows the knowledge marks as confirmed, and
ledger entries that already cover a property, are known: mark them `known:<ref>` and do not probe them. The FlyDSL coverage
file lists what the provider's own tests already cover.

## Method

1. Start from a legal graph the frontend accepts and the engine serves on the arch under test.
2. Change one property, then force the engine (filtering or knobs). Skip with a reason when the engine is absent.
3. Properties to vary: stride values and order, overlapping strides, padding pitch, size-1 and zero strides, per-tensor data
   type (statistics, mask, bias and scale operands in particular), dimension consistency across tensors, optional tensors
   present or absent, virtual flags and compile-time `value` operands, sequence lengths at and past a kernel tile.
4. The provider applies several applicability layers (plugin version, provider check, descriptor match); a property counts
   only if it reaches the engine through every layer, so read all of them before choosing the properties to vary.

## Oracle

A CPU reference computed independently of the kernel, guard bytes around every buffer, cold caches. A clean decline passes.
Wrong values, a guard-byte write, a crash or a late failure at execute fails. Host-level acceptance of a graph the engine
cannot serve is recorded together with the device run that proves its severity, not instead of it.
