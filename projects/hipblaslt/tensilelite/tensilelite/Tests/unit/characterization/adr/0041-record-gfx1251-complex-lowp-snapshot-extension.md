# ADR 0041: Extend snapshots for complex fp16/bf16 types and the gfx1251 ISA

Status: Accepted
Bulk-Snapshot-Update: yes

## Context

gfx1251 enablement adds two complex low-precision data types, ComplexHalf
(`CH`) and ComplexBFloat16 (`CBF`), and the gfx1251 ISA (12.5.1). These
additions change four characterization golden files, exceeding the snapshot
guard's three-file threshold. The reviewed diff contains 233 added lines and
one replaced line, all attributable to these additions.

## Decision

Accept the scoped updates to these snapshots:

- `DataType/__snapshots__/test_constructor_char.ambr`: add ComplexHalf
  (index 25) and ComplexBFloat16 (index 26), their `CH` / `CBF` aliases and
  their type representations.
- `DataType/__snapshots__/test_numeric_dunder_char.ambr`: add the numeric
  properties of the two types.
- `DataType/__snapshots__/test_predicates_char.ambr`: extend the predicate
  matrix with the two types, and record the new `isComplexHalf`,
  `isComplexBFloat16` and `isLowPrecisionComplex` predicates.
- `ValidParameters/__snapshots__/test_builders_char.ambr`: the `ISA` list
  gains gfx1251 (12.5.1), so its length increases from 25 to 26.

These changes follow the new entries in `Common/DataType.py` and the gfx1251
ISA added to the supported architectures. Existing data-type values and
existing ISA entries remain unchanged. The golden extension records the
current helper outputs; it does not assert that every emitted type spelling is
supported by a kernel path (the complex fp16/bf16 kernels are gfx1251 only).

## Consequences

The snapshot guard accepts this documented four-file extension. Its threshold
and the characterization assertions remain unchanged. Run the affected
DataType and ValidParameters tests without `--snapshot-update` to validate the
recorded outputs. Future golden changes still require their own review.
