# ADR 0046: Record the PlainLaunch solution parameter

Status:  Accepted
Defect:  none — behavior is intended

## Context
A new solution parameter, `PlainLaunch` (valid `False` and `True`; default `False`), lets a
persistent DataParallel gfx950 MXFP8 subtile kernel drop the ArgType decode, the grouped gemm
entry and the batch handling that a plain one-batch launch never runs. It is required for
solution identity but enters the kernel and solution name only when it is true, so no existing
basename moves. Three goldens change, each by the key alone:

- `test_solution_class_char.ambr` (`test_solution_construction`): the sorted solution-state key
  list gains `'PlainLaunch'` between `PersistentXCCMapping` and `PostLoopStoreInNll`. No count
  is recorded there (ADR 0040).
- `test_builders_char.ambr`: `test_valid_parameters_key_roster` gains the key, and
  `test_valid_parameters_structure` gains its entry, a list of length 2 starting `False, True`.
- `test_logiccontract_char.ambr`: each of the 12 pinned solution states gains
  `'PlainLaunch': False`. These are the states of the nodes
  `test_create_library_logic_dict_arch`, `_no_exact`, `_roundtrip`, `_roundtrip_dict`,
  `_str_arch`, `_tile_selection` and `_with_metadata`, and of
  `test_parse_logic_list_arch_dict`, `_freesize`, `_matching`, `_no_perfmetric` and
  `_prediction`.

## Decision
Accept the three files together. Each diff is confined to the key, and no other node
changes. The three tests passed two consecutive runs without `--snapshot-update`.

## Consequences
The goldens pin only that the key exists, its valid values and its default. What the parameter
generates and when it is rejected is covered by `test_plain_launch.py`,
`test_internal_args_plain_launch.py` and the `subtile_mxfp8_plain_launch*.yaml` GPU tests. A
later solution parameter moves the same three goldens and needs its own record.
