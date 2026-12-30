# ADR 0043: Fix n-ary `BoolOp` short-circuit evaluation and flip ADR 0001's `--results-only` pin

Status:  Accepted
Defect:  [AIHPBLAS-4298](https://amd.atlassian.net/browse/AIHPBLAS-4298)

## Context
[ADR 0001](0001-pin-results-only-boolop-crash.md) pinned a real crash rather
than fixing it during add-only characterization: `TensileBenchmarkCluster`
constructed with `--results-only` raised
`AssertionError: Constraint evaluation failed: RunDeployStep or RunBenchmarkStep or RunResultsStep`.
`ExpressionEvaluator.evaluate`'s `BoolOp` handler (`Configuration.py`) evaluated
only `node.values[0]` and `node.values[1]`, silently dropping `node.values[2:]`.
Because Python parses `a or b or c` as a single `ast.BoolOp` with three values,
`--results-only` evaluated `False or False` and ignored `RunResultsStep=True`.
ADR 0001 recorded the exit condition: fix `BoolOp` to handle `values[2:]`, flip
the golden, and supersede ADR 0001.

Folding `node.values` through `CallableParameter.createBinaryOp` eagerly visits
unreachable operands (breaking guarded constraints like
`x == 0 or x < 0 or 10 / x > 1`), truth-tests selected values more than once,
and nests wrappers linearly in operand count. Conversely, modifying unrelated
AST handlers (`BinOp`, `Compare`, `UnaryOp`, `Call`, `IfExp`, `checkConstraints`)
is out of scope and alters deferred `Parameter` binding, callable ternary
conditions, and `BadFunc` wrapping. Separately, `Expr` and `Assign` checked
`hasattr(..., "value")` before reading `.value`, invoking
`CallableParameter.__call__` twice and swallowing `AttributeError` raised by
callable getters.

## Decision
Keep all unrelated AST handlers untouched and return a single iterative,
short-circuiting `CallableParameter` from `ExpressionEvaluator.evaluate`'s
`BoolOp` branch that resolves `node.values` lazily in order at invocation time,
unwrapping `Parameter` operands once, stopping as soon as the outcome is
determined, and returning the final operand without an extra truth check.
Update `Expr` and `Assign` to unwrap via `_unwrapValue` (direct `.value` read
for `Parameter`—invoking `CallableParameter` once and propagating
`AttributeError`—with a single `getattr` fallback for bare non-`Parameter`
objects).

Replace `test_results_only_raises_due_to_boolop_bug` with
`test_results_only_steps`, asserting `c.workflowSteps() == (False, False, True)`,
plus a companion test `test_all_workflow_steps_disabled_raises_constraint_error`
confirming the constraint still fails when all three workflow steps are `False`.

This ADR supersedes ADR 0001; ADR 0001's Context/Decision/Consequences prose is
untouched per the append-only rule.

## Consequences
- `TensileBenchmarkCluster --results-only` now constructs with
  `workflowSteps() == (False, False, True)` instead of crashing.
- N-ary `and`/`or` expressions in `ExpressionEvaluator` consider all operands in
  order, short-circuit unreachable operands without evaluating or looking them
  up, preserve selected-object identity and single truth-testing per `BoolOp`
  invocation (in `Expr`/`Assign`), avoid recursive wrapper nesting, and support
  dynamic `Parameter` re-evaluation.
- Trade-offs of lazy `BoolOp` evaluation while sibling AST nodes remain eager:
  re-invoking a saved `BoolOp` `CallableParameter` sees keys rebound in
  `namesContext`, and a `ReadWriteTransformDict` whose read transform mutates a
  sibling key inside a `BoolOp` runs after sibling `Name` lookups in an
  enclosing `BinOp`/`Compare`/`Call` (`ProjectConfig`'s read transform is pure).
  A `CallableParameter` whose callback raises `AttributeError` in `Expr`/`Assign`
  now propagates that error instead of being returned un-evaluated, and
  exceptions raised while evaluating or truth-testing a `BoolOp` operand
  propagate directly instead of being wrapped in `CallableParameter.BadFunc`.
- D12 remains in `DECISIONS.md` (marked superseded by D54) as historical record
  and D54 records the flip.
