> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# hipTensor as a direct C API consumer

hipTensor, ROCm's tensor-contraction library, is the reference case for a library that calls jitkc's
C API directly, with no hipDNN in between. It has its own public API, its own plans, selection and autotuning,
and operations that hipDNN does not model: general contractions, permutations and elementwise operations over
arbitrary modes and strides. This page describes how hipTensor would use the C API, what it needs, and which of
those needs jitkc meets today. It is a design for an integration that does not exist yet.

## How hipTensor uses the C API

```text
hipTensor API call ─► hipTensor plan creation
                        │ map modes, extents, strides onto a kernel's parameters   (hipTensor)
                        │ choose candidate knob vectors                             (hipTensor's selector)
                        │ jitkc_kernel_check_args: does this variant apply?           (jitkc, no compile)
                        │ build a fusion request from alpha, beta and the operators (hipTensor)
                        │ look up its own persistent cache by key, else jitkc_compile (jitkc, in jitkc-worker)
                        ▼
                      hipTensor plan: artifact(s) + argument slots
hipTensor execute ─► jitkc_launch on the user's stream: packs the arguments,         (jitkc)
                     evaluates the launch geometry, enqueues the kernel
```

What each side owns:

| jitkc | hipTensor |
|---|---|
| Compiling one kernel, with a fusion request, in a supervised worker | Mapping its tensor descriptors (modes, extents, strides) onto kernel parameters |
| Checking knobs and applicability without compiling | Selection: instance lists, heuristics, brute-force or learned autotuning |
| The content key; saving and loading artifacts; an in-process cache | Plan caching, and every persistent cache, keyed by the content key |
| Packing arguments and evaluating launch geometry | Module loading, launching, streams |
| | Workspace allocation, and chaining kernels (a split-K pass and its reduction, the two launches of a trinary contraction, the real-valued pieces of a complex contraction) |

jitkc replaces the kernel source, not hipTensor's systems. Compiles happen at plan creation, not at execute
time, and a failed compile is a failed candidate, not a crashed application.

Chaining already has an example in the shipped kernels: `gemm_std` can write split-K partial results to a
workspace parameter, and a separate kernel, `gemm_std_reduce`, sums them. The consumer allocates the workspace,
launches both and keeps their knobs consistent.

## Building a fusion request for a contraction epilogue

A contraction computes `D = α · opA(A) · opB(B) + β · opC(C)`. In jitkc terms, the core kernel produces the
accumulator `acc` at an epilogue hook with coordinates `m` and `n`, and hipTensor attaches the rest as a fusion
request. It builds the request directly from its own operation description, with no graph object.

**Today** (`jitkc.fusion/v0`), a request is one linear chain of operations per hook. That expresses, for
example, `D = relu(α · acc + C)` with `C` read through its own strides and `α` passed at launch:

```json
{"schema": "jitkc.fusion/v0",
 "params": [{"name": "alpha", "type": "f32"},
            {"name": "C", "type": "ptr<f16,global>", "readonly": true},
            {"name": "c_sm", "type": "i32"}, {"name": "c_sn", "type": "i32"}],
 "hooks": {"c": [{"op": "mul", "rhs": {"param": "alpha"}},
                 {"op": "add", "rhs": {"param": "C", "index": ["m", "n"], "strides": ["c_sm", "c_sn"]}},
                 {"op": "relu"}]}}
```

Stride and scalar values are launch arguments, so one code object serves every shape and every α. What v0
cannot express exactly is `β · C` with a general β, because an operand cannot itself be scaled inside a linear
chain, and unary operators applied to `C` before the add (`opC`).

**Planned** (`jitkc.fusion/v1`, see [fusion design](fusion-design.md)): a small graph per hook, so the full
epilogue is direct:

```json
{"schema": "jitkc.fusion/v1",
 "inputs": {"C":     {"param": "c", "type": "ptr<f16,global>", "index": ["m", "n"], "strides": ["c_sm", "c_sn"]},
            "alpha": {"param": "alpha", "type": "f32"},
            "beta":  {"param": "beta",  "type": "f32", "zero_skips": true}},
 "hooks": {"acc": {"in": "v", "nodes": [
   {"id": "a", "op": "MUL",      "in": ["v", "alpha"]},
   {"id": "c", "op": "RELU_FWD", "in": ["C"]},
   {"id": "b", "op": "MUL",      "in": ["c", "beta"]},
   {"id": "d", "op": "ADD",      "in": ["a", "b"]}], "out": "d"}}}
```

- `opA` and `opB` become prologue requests on the kernel's input hooks, which are zero-safe at padding.
- Elementwise binary and trinary operations, and permutations, become pointwise graphs over the output's index
  space, for a pointwise-only kernel (planned).
- hipTensor's operator enumeration maps onto the request vocabulary with a table of about 25 rows; every
  operator except complex conjugation has a counterpart in the cuDNN pointwise vocabulary the request uses.

## hipTensor's needs, met and planned

| Need | Why hipTensor needs it | Today |
|---|---|---|
| **Free strides** | Contractions and permutations are stride-driven: any mode may be the contiguous one, and strides are arbitrary | **Partly met.** A kernel can declare stride parameters as runtime arguments, and fusion tensor operands take strides that are launch arguments. The shipped GEMM kernels take packed operands only. Tensor shapes and strides as part of the descriptor's interface are **planned** (next descriptor version) |
| **Workspace** | Split-K partials, trinary intermediates, complex-contraction pieces; hipTensor reports workspace size to its users | **Planned:** each kernel reporting its workspace size and preconditions (such as "zero this output first"). Today the consumer computes it from the kernel's documentation. Allocation always stays with hipTensor |
| **Host-side admission** | Filtering candidates at plan creation without building or launching anything | **Met:** `jitkc_check` and `jitkc_kernel_check_args` evaluate knobs, constraints, facts and applicability with no compile. Today an expression naming an unbound parameter is skipped; a three-state result that fails closed is **planned**, as is checking a fusion request without compiling |
| **A structural cache key** | One compile per kernel *structure*, not per shape, and a cache that survives processes | **Met:** the content key covers the descriptor, kernel source, modules, knobs, target, fusion request and toolchain; sizes and strides passed as arguments are not in it. Saving and loading artifacts is available. Computing the key without compiling (`jitkc_compile_key`) lets hipTensor's own disk cache be checked before the worker is involved; the key includes the compiler's build identity |
| **β = 0 does not read C** | BLAS semantics: NaN or infinity in C must not leak into the result when β is 0 | **Planned** as a core rule (`zero_skips`, see [open decisions](open-decisions.md#the-β--0-rule)). Today hipTensor would compile a separate variant without the C term for β = 0 |
| **Enumeration** | Building candidate lists without the command line | **Planned** in the C API; `jitkc enumerate` today |
| **Failing closed** | No silent fallback to a different kernel | **Met:** every failure is a status and a diagnostic; what to do next is hipTensor's decision |
| **Compiling without a GPU** | Building plans and prebuilt sets on build machines | **Met:** the compiler never touches a GPU; targets are named, not queried |

## Prebuilt kernels

hipTensor ships prebuilt instances inside its library. The same descriptor and knobs give the same bytes from
`jitkc` at build time as from the C API at run time, so hipTensor can prebuild its common structures and compile
the rest on demand, keyed the same way. A neutral prebuilt bundle format (code objects, metadata and an index by
key), shared with hipDNN's packaging and Python, is an open decision.

## Open questions

- Which hipTensor operation classes come first: contractions on the GEMM family, or elementwise and permutation
  on a pointwise-only kernel?
- Does hipTensor want the fusion-request builder in the C API, or will it write requests itself?
- How should hipTensor's selector use a kernel's catalog and preference order, alongside its own tuning data?
