# The kernel file (`<name>.jitkc`)

Source: `src/desc/descriptor.cpp` (`parseKernelFile`), `src/front/jkl_front.cpp`.

## Format

```
# Comment lines start with '#'. Say what the kernel computes, the data layout,
# who owns which tile, and any hardware lane map the code depends on.
kernel: vector_add
language: jkl
code:
  local i = jitkc.global_id(0)
  jitkc.if_(i:lt(n), function()
    c[i] = jitkc.epilogue("c", a[i] + b[i], {i = i}, i:lt(n))
  end)
```

- Header: `key: value` lines and `#` comments before `code:`. `language` defaults to `jkl` (the only one):
  jitkc's kernel language, a source-compatible subset of Lua 5.4 (`jkl.md`). `language: lua` is rejected.
  Other keys are kept but unused today; `kernel:` is documentation.
- `code:` must be alone on its line (`code: |` is accepted). Everything after it is code; the common
  indentation is removed, so indent the block under `code:`.
- Diagnostics use the file's real line numbers (`vector_add.jitkc:6: ...`).
- CRLF line endings read as LF (`src/core/line_endings.h`): a CRLF copy has the same key and code object.
- The file never declares params, knobs, types of params or launch geometry. They come from the descriptor.

## Layout of a good kernel file

1. Header comment: the math (`C = A * B^T`), layouts (`M x K row-major`), the work decomposition
   (one workgroup per row; each wave owns a `16*wm x 16*wn` tile), hardware facts used (fragment lane maps),
   and what each tuning knob changes.
2. Unpack knobs into short locals: `local T, BM, BN = knob.dtype, knob.bm, knob.bn`. Derive type strings
   once: `local VT = "vec<" .. T .. ",8>"`.
3. Thread coordinates (`tid`, `wave`, `lane`, tile origins).
4. Allocations, usually at the top level (allowed anywhere; the array is static): `jitkc.lds(...)`; accumulators as initial values carried through the main
   loop with `jitkc.for_`'s iter_args (or as `jitkc.var(...)`, tables of vars for tiles).
5. `jitkc.import("std.*")` for the building blocks (WMMA atoms and lane maps, LDS layouts and copies,
   buffer resources, shuffles, online softmax, epilogues, K-loop pipelining; modules.md) instead of
   re-typing intrinsics and lane formulas. Small jkl helper functions for the kernel's own repeated device code (`frag`, `gload`, `sstore`, `compute`): they are
   compile-time macros and cost nothing.
6. Main loop (`jitkc.for_`), with the pipeline structure commented.
7. Epilogue: hook call (`jitkc.epilogue`) on the f32 value, then conversion and store.

## Generator idioms

- Compile-time unrolling: a jkl `for` emits one copy per iteration (`for r = 0, 7 do ... end`).
- Knob-dependent code: plain jkl `if knob.stages == 1 then ... else ... end`; only the chosen branch is emitted.
- Tables of device values for register tiles, carried by the loop (iter_args): flatten the tile into the init
  table and rebuild it in the body, `local fin = {jitkc.for_(0, nk, 1, flat0, function(k, ...) local acc = {...}
  ... return table.unpack(acc) end)}`. The header phis follow the table's order, so the order is yours (it
  reaches register allocation). The older form, `acc[i][j] = jitkc.var("vec<f32,8>", zero)`, still works;
  SROA then picks the phi order.
- jkl integer arithmetic for compile-time sizes uses `//` (floor division); `/` on two jkl numbers gives a float.
- Index arithmetic mixes device and jkl values freely: `(base + p.r) * K + k + p.kc`.
- A constant lane-index vector (per-lane columns for a mask): build a jkl table of `jitkc.const("i32", l)` and pass it to
  `jitkc.vec(table.unpack(t))`; then `jitkc.splat(c, V) + lanes`. Vector compares give `vec<i1,V>` for `jitkc.select`.
- Bool knobs in descriptor expressions: `causal || !skip_masked` (forbid a knob that only means something with another).

See `ported/hipdnn/conv_igemm/conv_igemm.jitkc` (LDS-tiled implicit GEMM on MFMA, WMMA or FMA atoms, one forward
and one backward-data descriptor over one kernel file, epilogue hook), `kernels/norm/rmsnorm/rmsnorm.jitkc` (vector loads, LDS tree reduction, vector
epilogue hook) and `kernels/conv/direct/conv2d_fwd_nhwc.jitkc` (baked filter loops, prologue hook with a validity
predicate).
