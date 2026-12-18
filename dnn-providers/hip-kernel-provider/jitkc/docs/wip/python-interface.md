> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Python interface (planned)

**Status: future work,** a longer-term phase of the [plan](plan.md). No supported Python package exists today.
The developer tool `tools/jitkc-tools run` calls the C API from Python for testing, and a measurement prototype
informed the design below; neither is the interface described here.

Python is a later consumer, after hipDNN, beside libraries that call the C API directly
([consumers and the descriptor](consumers-and-descriptor.md)). It sits *on top of* the C API: Python is
never in the compile path ([design §12](../design.md#12-no-python-in-the-compile-path)).

## Goal

A native-feeling Python loop for kernel authors and framework users, not thin C bindings:

- load a kernel from its descriptor and call it on framework tensors like a function;
- edit the kernel file, reload, check against a reference and time it, in one Python process, with no C++ build;
- turn the kernel into a framework operator whose schema, shape function and launch are all generated from the
  descriptor, with nothing restated by hand;
- launch with host overhead at or below a native framework operator, and zero overhead under graph replay;
- promote the same kernel into a hipDNN engine without changing its source.

Non-goals: a Python kernel language (kernels stay `.jitkc` plus descriptor); replacing hipDNN's graph-level
selection, partitioning and heuristics; making a framework compiler generate jitkc source.

## API sketch

```python
import torch
import jitkc

k = jitkc.load("tests/kernels/rownorm/rownorm.jitkcd.json")   # parses the descriptor; no compile
k.params        # name, type, role (input / output / in-place / scalar), dims, strides
k.knobs         # domains, defaults, roles (semantic / bucket / tuning)
k.variants(target="gfx942")                          # valid knob vectors, no compile

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
gamma = torch.ones(4096, device="cuda", dtype=torch.bfloat16)

y = k(x, gamma, eps=1e-6)                 # dtype knob from x; rows/cols from x's shape; y allocated
k(x, gamma, eps=1e-6, out={"y": y})       # caller-provided output
k(x, gamma, eps=1e-6, knobs={"block": 512, "vec": 8})   # explicit tuning knobs, validated

# The hot path: compile once, bind once, launch many times.
spec = k.specialize(dtype="bf16", block=256, vec=8, target="auto")   # compiles in jitkc-worker
print(spec.key, spec.resources)
print(spec.text("isa")[:400])
launch = spec.launcher(x, gamma, eps=1e-6)   # a native launch plan
for _ in range(100):
    launch()                                 # re-launch with the same tensors
launch(x2, gamma2, eps=1e-6)                 # rebind pointers and shapes; no descriptor evaluation

# Fusion from Python: an epilogue written as torch code, traced once into a fusion request.
@jitkc.epilogue
def act(v, scale: float):
    return torch.nn.functional.silu(v) * scale

k_fused = k.fuse(y=act)
y = k_fused(x, gamma, eps=1e-6, scale=0.5)

# Checking and tuning.
jitkc.testing.assert_close(k, ref_fn=lambda x, g, eps: torch.nn.functional.rms_norm(x, (x.shape[-1],), g, eps),
                         inputs=..., dtypes=["f16", "bf16"])
best = k.autotune(x, gamma, eps=1e-6, budget="30s")   # bounded variant space, compiled in parallel
```

**Errors** are a small hierarchy (`jitkc.Error` with `DescriptorError`, `KernelSourceError`, `CompileError`,
`Unsupported`, `BindError`, `FusionError`, `CaptureError`, `LaunchError`), and print in compiler format,
`rownorm.jitkc:23:5: error: ...`, so editors and agents can parse them.

**Binding** happens by descriptor name. Tensor dimensions named in the descriptor are unified across tensors, so a
mismatch is a clear `BindError` (`param 'gamma': dim 'cols' = 9 but already bound to 8`). The stream is the
framework's current stream on the first tensor's device. There is never an implicit synchronization.

**Knob choice** follows a fixed order: explicit `knobs=`, then a persistent tuning cache, then a preference order
from the descriptor, then the descriptor's defaults.

## Framework operators generated from descriptors

```python
op = jitkc.torch_op(k, "mylib::rmsnorm")   # mylib::rmsnorm(Tensor x, Tensor gamma, float eps) -> Tensor
y = torch.ops.mylib.rmsnorm(x, gamma, 1e-6)
```

- **Schema from the descriptor.** Read-only pointer parameters become inputs, write-only pointer parameters
  become outputs, pointer parameters that are neither become in-place (mutated) arguments, and the remaining
  non-shape parameters become scalars.
- **Fake (meta) functions from declared dimensions.** Outputs are allocated from the dimensions the descriptor
  declares for them, as symbolic sizes. One fake function serves every shape, so `torch.compile` with dynamic
  shapes traces once. This needs tensor dimensions in the descriptor (see below).
- **Stable-ABI registration.** Operators are registered through the LibTorch stable ABI with a small, prebuilt
  library of generic trampolines that launch from a plan. One binary then works across PyTorch versions, with no
  per-version wheels and no Python in the call. The fake function and autograd stay in Python, where they are
  generated anyway.
- **`torch.compile`.** The operator is an opaque leaf: Dynamo traces it with no graph breaks, and Inductor emits an
  external call while still generating its own kernels around it. Fusion *into* a jitkc kernel comes from a
  post-grad graph pass that rewrites "jitkc op followed by a pointwise chain" into a fused variant, using the
  same fusion request any other consumer sends. Shapes reach kernels as arguments, never as compile keys, so a
  new batch size or sequence length is a new argument value, not a compile.
- **Graph capture safety.** HIP copies kernel arguments at enqueue and at capture, so one argument buffer can be
  reused. The binding refuses to compile, load a module, allocate with `hipMalloc`, synchronize or touch the
  tuning cache while a stream is capturing, and raises `CaptureError` listing the missing specializations.
  Modules are loaded at warmup (`jitkc.precompile`, `op.warmup(...)`). Workspace comes from the framework's caching
  allocator, so it lands in the graph's private pool.

## A vLLM plugin path

A separate `vllm-jitkc` package, loaded through vLLM's `vllm.general_plugins` entry point:

1. loads the stable-ABI operator library and a kernel set (prebuilt artifacts for the shipped targets, compiled
   on demand otherwise);
2. registers operators in a `jitkc` namespace, with schema and fake functions generated from the descriptors;
3. registers out-of-tree `CustomOp` replacements (for example RMSNorm, SiLU-and-multiply, rotary embedding)
   whose ROCm forward calls the jitkc operator, keeping the native forward as the reference;
4. supplies a warmup helper that compiles every specialization a model needs **before** CUDA-graph capture,
   keyed by semantic knobs, bucket knobs and target, never by token counts or batch sizes.

Points that must hold under vLLM's compile and graph modes:

- vLLM disables custom operators under Inductor by default, so jitkc replacements are enabled explicitly.
- Attention backends for full-graph modes must read per-step metadata (sequence lengths, block tables) from
  device memory and keep the grid a function of the captured batch size. This is a descriptor-level rule (see
  "static" and "device" parameters below).
- Operators hipDNN models go through hipDNN; operators it does not model (KV-cache writes, rotary embedding,
  sampling) go direct. The same plugin registers both, so moving a kernel between them changes the binding, not
  the model.
- The plugin stays on vLLM's stable extension surfaces: plugins, out-of-tree custom operators, library
  operators and warmup hooks.

## The fast-launch plan

The C API's per-launch helpers bind arguments by name in a map, re-parse the launch-grid expressions on every
call, and pack arguments generically. That is fine for a library that launches through its own plan, but too
slow for a Python call path. The design replaces it, for Python and any other caller that wants it, with a
**launch plan** built once per specialization:

- the loaded function, per device;
- a kernel-argument template, with a slot table (source, offset, type) addressed by index, not by name;
- the grid, workgroup, dynamic-LDS and workspace formulas, and the applicability checks that depend on runtime
  values, compiled once to a small bytecode;
- one generic native launcher that fills the slots, evaluates the bytecode, reads the current stream and calls
  `hipModuleLaunchKernel`.

Host overhead per launch, **measured on one GPU** (an integrated RDNA 3.5 GPU, gfx1151, on a laptop; `vector_add`,
f32, 4,096 elements; medians of 40 bursts of 100 launches over four runs; the spread between runs is host clock
noise). These are host-side costs: absolute launch floors on other systems will differ and must be measured there.

| Strategy | Microseconds per launch |
|---|---|
| Today's C API helpers on every call, through `ctypes` | 17 – 27 |
| Generic Python packing over a cached plan, through `ctypes` | 3.9 – 6.2 |
| **Native launcher over a cached plan** (the proposed hot path) | **1.3 – 2.2** |
| Native launcher with every value precomputed (floor) | 0.8 – 1.5 |
| `torch.add(a, b, out=c)`, for reference | 2.9 – 4.0 |
| Generated stable-ABI operator, eager | 3.7 – 5.8 |
| `torch.library.custom_op` with a Python body | 10 – 16.5 |

Two further measurements shaped the design: reading the current stream through the public Python object costs
2.4–4.2 µs, against 0.04–0.08 µs through the raw getter, so the binding reads the raw stream; and eager cost for
generated operators is dominated by the framework dispatcher, not by the binding, so the launch plan matters most
for direct calls, benchmarks and agent loops, while models run under graphs.

Compile latency is hidden, not just reduced: compiles run in the worker pool, asynchronously when requested
(`precompile` returns futures); the in-process artifact cache answers repeats; and a persistent cache, owned by
the Python package, is keyed by the content key.

## What it needs from the descriptor and the C API

**Descriptor** (part of the next descriptor version; see
[open decisions](open-decisions.md#descriptor-v1)):

- tensor dimensions and strides on pointer parameters, which also give hipDNN its binding;
- marking by-value parameters as `static` (fixed at graph capture: dimensions, strides, flags) or `device` (read
  from device memory at run time: per-step lengths, token counts);
- a preference order for knob vectors, as a selection fallback;
- workspace size and preconditions;
- outputs and aliasing, where read-only and write-only flags do not say enough.

**C API:**

- the launch-plan calls: create a plan from an artifact, find a slot index by name once, set slots by index,
  launch on a stream;
- launch formulas and applicability compiled once to bytecode, in the artifact or at load;
- interface metadata as JSON, so no consumer reads the descriptor file directly;
- variant enumeration;
- structured diagnostics (stage, code, file, line, column, hint);
- asynchronous compiles with futures and cancellation;
- the content key computed without compiling, for persistent-cache lookups;
- a written thread-safety contract, a library version and an ABI policy.

None of these needs Python: each is useful to any C API consumer, and each belongs in the single-kernel scope
the [design](../design.md#7-the-c-api-works-on-single-kernels) gives the C API.

## Open questions

- Should forward and backward pairing (for autograd) be a small operator manifest file, or Python-only?
- Should the Python package also offer a hipDNN-backed operator from the start, or only after the next
  descriptor version?
- What is the tuning-record format, and how do records move into hipDNN's heuristics?
- Will vLLM accept plugin-registered fusion passes, so that fused jitkc kernels can be matched in its graphs?
- How is the worker packaged in a wheel (it loads the SDK's libLLVM / LLVM-C.dll and comgr), and who publishes it?
