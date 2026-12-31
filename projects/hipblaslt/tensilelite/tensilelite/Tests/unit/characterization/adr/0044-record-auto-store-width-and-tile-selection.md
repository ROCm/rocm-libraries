# ADR 0044: Record automatic store widths and tile-selection logic

Status:  Proposed
Bulk-Snapshot-Update:  yes

## Context

For SourceSwap off, the automatic store width uses the contiguous output
span up to 16 bytes of D. The width contributes to the kernel name even
when TDM stores are off. Five code generation snapshots record those names.
The affected BF16 cases on gfx950 go from four elements to eight. The FP32
cases on gfx1250 go from eight elements to four.

The logic writer also needs to omit the derived TDM store pad for both
regular and tile-selection solutions. The tile-selection path used to leave
the ISA object in the output, which prevented a real solution from being
written to YAML.

## Decision

Update the affected kernel names in the five snapshots. Use the same
three-integer ISA list for both kinds of solutions and update the
tile-selection example in the logic contract snapshot.

## Consequences

The code generation snapshots still check the kernel names and generation
status. A change to the automatic store width must account for both TDM
and ordinary stores. The logic round-trip test covers the serialized ISA
and checks that reloading a different layout recomputes its pad.
