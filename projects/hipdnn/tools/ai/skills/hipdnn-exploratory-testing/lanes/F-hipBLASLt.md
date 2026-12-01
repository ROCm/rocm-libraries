---
id: F-hipBLASLt
kind: white-box-fuzz
area: hipBLASLt provider, tensor-property fuzzing per engine
paths:
  - dnn-providers/hipblaslt-provider/**
risk: 10
start:
  - dnn-providers/hipblaslt-provider/docs/OperationSupport.md
  - projects/hipdnn/docs/OperationSupport.md
  - dnn-providers/hipblaslt-provider/engines/HipblasltEngine.cpp
checklist-source: hazard-knowledge
provider: hipblaslt-provider
---

# F-hipBLASLt: property fuzzer for the hipBLASLt provider

Find tensor properties that an engine accepts but then mishandles. A property fuzzer changes one property of a legal graph
at a time and checks that the engine either declines cleanly or computes the right result. The provider's plain matmul
builder is the main target; the block-scale (MX) builder is off in the default product build and is fuzzed only when the
install enables it.

## Sections

The sections come from the run's inputs, not from this brief. With `hazard-knowledge:` given, one section per property in
the property checklist and per engine in the provider's matrix; without it, one per operation family the provider's entry in
`OperationSupport.md` lists. A row of `COVERAGE.md` names one section. Hazard rows the knowledge marks as confirmed, and
ledger entries that already cover a property, are known: mark them `known:<ref>` and do not probe them.

## Method

1. Start from a legal matmul graph the frontend accepts and the engine serves.
2. Change one property, then force the engine. Skip with a reason when the engine is absent on the arch.
3. Properties to vary: stride values and order, overlapping strides, padding pitch and leading dimensions, size-1 and zero
   strides, per-tensor data type (bias and scale operands in particular), dimension consistency across operands, optional
   operands present or absent, virtual flags and compile-time `value` operands, batch broadcasting.
4. Read the engine's applicability check and plan builder for the section; the check's gaps point to the properties to
   vary first.

## Oracle

A CPU reference computed independently of the kernel, guard bytes around every buffer, cold caches. A clean decline passes.
Wrong values, a guard-byte write, a crash or a late failure at execute fails. Host-level acceptance of a graph the engine
cannot serve is recorded together with the device run that proves its severity, not instead of it.
