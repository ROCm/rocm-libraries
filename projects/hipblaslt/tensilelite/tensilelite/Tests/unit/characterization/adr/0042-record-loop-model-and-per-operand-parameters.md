# ADR 0042: Record the loop-model and per-operand solution parameters

Status: Accepted
Related: [ADR 0034](0034-distinguish-code-changing-kernel-modes.md)

## Context

`UseLoopModel` adds sixteen solution parameters:

- `UseLoopModel` itself.
- Per-operand splits of controls that were one value shared by A and B:
  `PrefetchLocalReadA`, `PrefetchLocalReadB`, `ClusterLocalReadA`,
  `ClusterLocalReadB`, `TDMSplitA`, `TDMSplitB`.
- Register and WMMA-order dials that only the loop-model path reads:
  `VgprAllocA`, `VgprAllocB`, `VgprGroupA`, `VgprGroupB`, `WmmaInnerOrder`,
  `WmmaOuterOrder`, `WmmaFactorM`, `WmmaFactorN`, `WmmaFactorK`.

One existing parameter gains a value: `TDMFuse` accepts 4.

Three characterization goldens enumerate the parameter set and its value
lists: `test_logiccontract_char.ambr`, `test_builders_char.ambr` and
`test_solution_class_char.ambr`. No other golden moves.

## Decision

Record the new parameter set in those three goldens:

- Each enumeration gains the sixteen keys with their defaults: `-1` for the
  per-operand reads and the loop-model dials (follow the scalar, or let the
  loop model choose), `0` for `TDMSplitA`/`TDMSplitB`, and `False` for
  `UseLoopModel`.
- `test_builders_char.ambr` also records the longer `TDMFuse` value list, from 4
  to 5 entries.

Kernel names do not move. Per ADR 0034 a parameter is named when it changes
code, and only then:

- The loop-model tokens (`ULM`, `WIO`, `WOO`, `VGA`/`VGB`, `VAA`/`VAB`,
  `WFM`/`WFN`/`WFK`) appear only under `UseLoopModel: True`, and a WMMA factor
  of 1 is not named.
- A per-operand pair (`PLRA`/`PLRB`, `CLRA`/`CLRB`, `TDMSA`/`TDMSB`) is named
  only when it says something its scalar cannot, and then in place of the
  scalar.

A kernel that generated before keeps its name. `Naming/test_naming_char.py`
pins both rules.

## Consequences

The goldens again match the shipped parameter set. Three changed `.ambr` files
is within the threshold of `check_snapshot_diff.py`, so this ADR carries no
`Bulk-Snapshot-Update` marker. A later diff to these goldens that changes a
default, drops a key, or moves a kernel name is a behavior change and needs its
own ADR.

## Addendum: `PrefetchGL2` accepts 3 and 4

`PrefetchGL2` accepts 3 and 4 as well as 0 to 2, and `test_builders_char.ambr`
records the longer list, from 3 to 5 entries. No default, key or kernel name
moves, so this needs no ADR of its own.
