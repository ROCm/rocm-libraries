---
id: F-MIOpen
kind: white-box-fuzz
area: MIOpen provider, tensor-property fuzzing per engine
paths:
  - dnn-providers/miopen-provider/**
risk: 2
start:
  - dnn-providers/miopen-provider/docs/OperationSupport.md
  - projects/hipdnn/docs/OperationSupport.md
  - dnn-providers/miopen-provider/engines/MiopenEngine.cpp
checklist-source: hazard-knowledge
provider: miopen-provider
---

# F-MIOpen: property fuzzer for the MIOpen provider

Find tensor properties that an engine accepts but then mishandles. A property fuzzer changes one property of a legal graph
at a time and checks that the engine either declines cleanly or computes the right result. This class produced the most
defects in earlier sweeps, mostly secondary tensors whose data type or strides no check reads.

## Sections

The sections come from the run's inputs, not from this brief. With `hazard-knowledge:` given, one section per property in
the property checklist and per engine in the provider's matrix; without it, one per operation family the provider's entry in
`OperationSupport.md` lists. A row of `COVERAGE.md` names one section. Hazard rows the knowledge marks as confirmed, and
ledger entries that already cover a property, are known: mark them `known:<ref>` and do not probe them.

## Method

1. Start from a legal graph the frontend accepts and the engine serves for the section's operation.
2. Change one property, then force the engine (filtering or knobs). Skip with a reason when the engine is absent on the arch.
3. Properties to vary: stride values and order, overlapping or aliased strides, padding pitch, size-1 and zero strides,
   per-tensor data type, dimension consistency across tensors, optional tensors present or absent, virtual flags and
   compile-time `value` operands.
4. Read the engine's applicability check and plan builder for the section; the check's gaps point to the properties to
   vary first.

## Oracle

A CPU reference computed independently of the kernel, guard bytes around every buffer, a cold `HIPDNN_CACHE_DIR` and cold
MIOpen caches. A clean decline passes. Wrong values, a guard-byte write, a crash or a late failure at execute fails.
Acceptance at the host level (`check_support` passes on a graph the engine cannot serve) is recorded together with the device
run that proves its severity, not instead of it.
