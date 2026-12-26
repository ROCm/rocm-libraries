# Fusion: hook points and fusion requests

Source: `src/core/fusion.{h,cpp}`, `src/core/compiler.cpp` (`gc.hook`, fusion params), `tests/lang/check_lang.py`,
`tests/run/test_jitkc_run.py` (`FUSION_CASES`), `tests/kernel_tree/tests/test_rownorm.cpp`.

## Model

A kernel declares hook points in its descriptor (`fusion.prologues` / `fusion.epilogues`) and calls them in code.
A **fusion request** (JSON, schema `jitkc.fusion/v0`) is a compile input next to the knobs. It attaches a
pointwise op chain to hooks and may add params. One emitter in the compiler fills every hook of every kernel.
With no request, a hook emits nothing (zero cost).

## Calling a hook in kernel code

```lua
xv = jitkc.prologue("x", xv, {n = n, h = h, w = wq, c = c}, ok)        -- right after an input load
local v = jitkc.epilogue("c", d:extract(r), {m = row, n = col})         -- on the f32 accumulator, before cast+store
```

- `coords` must give every coordinate the descriptor lists for that hook (missing one is an error).
  jkl numbers are accepted and become `i32`.
- `valid` (optional `i1`): where false, the hook returns the **input value unchanged** (`select(valid, f(v), v)`)
  and tensor operands read element 0 instead of an unchecked address. It does not zero anything:
  make padded/out-of-tile values zero yourself before the hook (conv does `select(ok, xv, 0)`), and the hook
  keeps them zero even when `f(0) != 0`.
- Vector values: lane `l` is at `vector_axis + l`; the descriptor must declare `vector_axis` and the code must
  pass that coordinate (the base of the vector). The chain runs as vector ops. A tensor operand whose index
  moves by 1 per lane (`scale[c]` on a `c`-vector) is one vector load (element-aligned); one that does not
  depend on `vector_axis` is one scalar load + splat; any other stride is a per-lane gather. `valid` may be one
  `i1` for the whole vector (one select, one guarded vector load) or one `i1` per lane (`vec<i1,lanes>`: lane
  selects, and tensor operands are gathered per lane so each lane's address has its own guard).
- Tensor operand addresses are guarded by `valid` as a whole, so two hook calls whose `valid` differ do not
  share an operand load even when the operand index is the same (conv igemm: each A pass reloads `scale[c]`).
- The value must be float (`f16`, `bf16`, `f32` or a vector of them). It is converted to the hook's
  `compute` type, the chain runs, and the result is converted back.
- Place epilogues on the accumulator (f32) before the output conversion; place prologues after the load and
  before the value meets the other operand.

## Request format

```json
{"schema": "jitkc.fusion/v0",
 "params": [{"name": "scale", "type": "ptr<f32,global>", "readonly": true}],
 "hooks": {"c": [{"op": "mul", "rhs": {"param": "scale", "index": ["n"]}},
                 {"op": "relu"}]}}
```

| Element | Forms |
|---|---|
| unary ops | `relu`, `neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `recip`, `erf`, `sigmoid`, `tanh`, `silu`, `gelu` / `gelu_tanh` (tanh approximation, as `v sigmoid(2u)`), `gelu_erf` (exact form, as `v` times an erfc gate), `identity`. The transcendental ops are built from the hardware exp2, log2 and reciprocal with correction terms and avoid the textbook forms' cancellations (`1 + tanh`, `1 + erf` in the negative tails; `e^v - 1`, `2 sigmoid(2v) - 1` near 0; `log(1 + e)` for small `e`): each is within a few f32 ulp of the exact function (`erf` 5, `gelu_erf` 7; `gelu_tanh` of its formula). Results at the special values are PyTorch's: the gated forms (`silu`, `swish`, both GELUs) give NaN at -inf, signed zeros keep their sign. `exp`, `log` and `recip` stay correctly rounded LLVM operations. |
| ops with attributes | `relu` {`lo` = 0, `hi` = none, `slope` = 0} with hipDNN/cuDNN semantics (`v <= lo` -> `slope (v - lo) + lo`; `v >= hi` -> `hi`; else `v`); `clamp` {`lo`, `hi`} (both required, PyTorch's `min(max(v, lo), hi)`). Both compare (ordered) and select, so NaN propagates as in PyTorch and the unfused pointwise kernels; `elu` {`alpha` = 1}; `softplus` {`beta` = 1}, PyTorch's: `v` where `beta v > 20`, else `(max(bv,0) + log(1 + e^-abs(bv))) / beta` (no overflow); `swish` {`beta` = 1} (`v sigmoid(beta v)`). An attribute is a number or `{"param": s}` (a by-value fusion param, e.g. a runtime scalar). |
| binary ops | `add`, `sub`, `mul`, `div`, `min`, `max` with `rhs`; `"reverse": true` computes `rhs op v` (e.g. `bias - v`). |
| `rhs` forms | a number; `{"param": s}` (by-value scalar param); `{"param": t, "index": [c...], "strides": [...]}` (tensor param: element `sum(c_i * stride_i)` over hook coordinates). |
| tensor operands | `"index": ["k"]` = per-channel broadcast (stride 1 implied for one coordinate); `"index": []` = element 0 (a device scalar); several coordinates need `"strides"`, one per coordinate: an integer constant (0 = broadcast) or the name of an integer param, either a descriptor param (`"K"`) or a by-value fusion param bound at launch (`{"name":"rs_n","type":"i32"}`). Offsets use the coordinates' integer type (i32 in the conv kernels): the caller keeps the largest offset below 2^31. |
| `params` | extra kernel params (`name`, `type`: a scalar or pointer type, `readonly` default true, `noalias`). They follow the descriptor params in the kernarg layout and the artifact metadata. A name colliding with a descriptor param is rejected. |

Examples (conv kernels):

```json
{"op": "add", "rhs": {"param": "res", "index": ["m", "k"], "strides": ["K", 1]}}          // igemm: packed NHWC residual
{"op": "add", "rhs": {"param": "res", "index": ["n", "p", "q", "k"], "strides": ["rs_n", "rs_p", "rs_q", 1]}}  // dw: any pixel strides
{"op": "relu", "lo": -0.25, "hi": 6.0, "slope": 0.1}
{"op": "elu", "alpha": {"param": "alpha"}}
```

Rules: a hook name the kernel does not declare is rejected; a tensor operand indexed by a coordinate the hook
does not have is rejected; a request that names an undeclared param is rejected, as is a value attribute bound to a
pointer param, a tensor operand bound to a by-value param, an unknown attribute, and a multi-coordinate index without
strides. A stride naming a param the kernel does not have fails at code generation. The canonical request text is
part of the artifact key (constants baked into a request are part of the code object's identity; pass values that
change per call as by-value params instead).

F2 with tensor operands: where `valid` is false the operand offset is replaced by 0 (element 0 is read), so a
kernel must pass a `valid` that covers every coordinate a tensor operand may be indexed by (the conv kernels pass
the output-bounds predicate).

## Using it

- CLI: `jitkc compile D.jitkcd.json --fusion req.json ...`
- C API: `jitkcCompileOptions_t.fusionJson`. Bind the extra params by name with `jitkcArgsSet*`.
- Tests: `tests/run/test_jitkc_run.py` (`FUSION_CASES`: every op, attribute and operand form, and prologues, on the
  test kernel `tests/kernels/stencil2d` on the GPU against `jitkc-tools run`'s reference; dry runs of each on the CPU),
  `tests/kernel_tree/tests/test_rownorm.cpp` (an epilogue chain through the C API), `tests/lang/check_lang.py`.
- Test: compare against a CPU reference that applies the same chain in the compute precision, including a case
  with padding / partial tiles where `f(0) != 0` (e.g. `add 1.0`), which proves the `valid` handling. A prologue
  result goes back to the type of the value the kernel passed in, so the reference rounds it the same way:
  `jitkc_test::prologueRef` (`tests/common/host_dtype.h`) rounds once to f16 / bf16 when the kernel hooks its
  loaded 16-bit values (a WMMA kernel feeding the matrix unit) and not at all when it widens them to f32 first (a
  VALU kernel); a kernel test's CPU reference takes that operand type. `jitkc-tools run` rounds a prologue to the
  hook's compute type, then to the tensor's storage type.

## Adding a hook to a kernel

1. Add the hook to the descriptor (`name`, `param`, `coords`, `vector_axis` if vector, `compute`).
2. Call it at the one place in the code where the value is final (epilogue) or fresh (prologue), passing every coordinate.
3. Check the unfused ISA does not change: `isa_stats.py --diff before.s after.s` should show no delta.
4. Add a fused case to the kernel's test.
