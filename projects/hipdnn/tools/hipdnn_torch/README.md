# hipdnn_torch — inject hipDNN into PyTorch

> [!CAUTION]
> **This is an experimental bring-up / E2E-testing aid, not a supported product.** It
> monkeypatches PyTorch internals and depends on a hipDNN engine plugin whose kernel
> family and shape constraints are still narrow. Expect gaps. The value today is
> **correctness parity + an honest census of what still falls back to native PyTorch**,
> which is the list that drives future kernel work.

`hipdnn_torch` routes a handful of `torch.nn.functional` calls — `F.linear`,
`F.rms_norm`, `F.scaled_dot_product_attention`, `F.layer_norm`, `F.silu`, `F.gelu`,
`F.conv2d`, and `F.conv3d` — onto a hipDNN engine, and falls back to stock PyTorch
(transparently, and logged) for anything hipDNN doesn't serve. It exists so you can run
a **real** model end-to-end on hipDNN kernels, measure them, and get a ranked list of
the ops/shapes hipDNN still needs.

```python
import hipdnn_torch

hipdnn_torch.enable_logging()   # optional: print each native fallback as it happens
hipdnn_torch.install()          # patch F.linear / F.rms_norm / F.scaled_dot_product_attention /
                                #       F.layer_norm / F.silu / F.gelu / F.conv2d / F.conv3d

model(inputs)                   # your unmodified model — matched calls route to hipDNN

print(hipdnn_torch.report())    # per-shape aot/native counts + why calls fell back
hipdnn_torch.uninstall()
```

No model code changes. `install()` patches the functional entry points, so every
`nn.Linear`, `nn.RMSNorm`, `nn.LayerNorm`, `nn.SiLU`/`nn.GELU`, `nn.Conv2d`/`nn.Conv3d`,
and `F.scaled_dot_product_attention` that resolves through `torch.nn.functional` at call
time is intercepted. Anything hipDNN doesn't serve — because no loaded engine claims that
op/shape/dtype — runs on native PyTorch exactly as before; nothing breaks, it's just
counted and logged.

## Pure-passthrough design contract

The census is only honest if a fallback means **hipDNN itself could not serve the
problem** — a real coverage gap — not that the injection took a shortcut and never asked.
So each override does exactly one thing: **wrap the torch op faithfully and hand it to
hipDNN.** Concretely:

- **Build from the tensor's *actual* dims + strides, at its true rank.** No
  `.contiguous()`, no forced `channels_last`, no flatten to 2-D. Layout is expressed only
  as per-tensor strides (the graph nodes are N-D and stride-driven), so a permuted view is
  submitted with **no Python-side copy**. Outputs are allocated to preserve the input's
  layout.
- **Translate *every* torch-op parameter into the graph** — conv `groups` (via the
  weight's own channel count), `'same'`/`'valid'` padding, SDPA `attn_mask` (→ additive
  bias), `dropout_p`, `is_causal`, mixed per-tensor dtypes — rather than declining it.
- **Make no capability *or* correctness pre-judgement, with one exception.** The
  injection does not decide what an engine can do, and does not pre-validate shapes: a
  malformed or unsupported request is still built and submitted, and it is hipDNN's job
  (`check_support` / `execute`) to reject it. Every rejection becomes a clean, logged
  native fallback. The exception is a training call to
  `F.scaled_dot_product_attention` (grad mode on and q/k/v requiring grad, or any
  dropout): forward and backward must land on hipDNN together or not at all, so a
  handful of host-only checks (operand layout and self-overlap, a float `attn_mask`
  requiring grad, deterministic-algorithms mode, `torch.compile` tracing, an
  `sdpa_kernel` restriction that leaves native only the MATH backend, dropout under
  CUDA-graph stream capture) run before the graph is even built. See "Backward /
  training support" below.
- **Mechanical preconditions stop a submission outright** — the preconditions for
  reaching the FFI at all: a **non-CUDA tensor** (`execute()` needs a device pointer;
  for SDPA, also a key, value or mask that is not on the query's CUDA device) and a
  **dtype with no `DataType` enum** (nothing to describe the tensor with). Neither is a
  capability judgement. Training adds one further stop for every op except SDPA: under
  grad mode, an operand that requires grad routes the whole call native
  (`autograd: grad enabled and operand requires grad (no backward)`), since this layer
  builds no backward graph for them. SDPA's own training behavior — forward and
  backward routed together — is in "Backward / training support" below.

A corollary worth stating: when a new kernel is later added to hipDNN (say an fp8 GEMM), a
call that falls back today starts being served with **zero injection changes** — the
faithful description was already being submitted. The injection references no specific
engine or provider and is architecture-agnostic.

> [!NOTE]
> **Build dependency:** the injection builds against the frontend bindings in
> `bindings/python/hipdnn-frontend` (merged in
> [ROCm/rocm-libraries#10600](https://github.com/ROCm/rocm-libraries/pull/10600)), which
> bind the graph surface it uses (`graph.sdpa`/`layernorm`/`rmsnorm`; SDPA
> `set_attn_scale`/`set_causal_mask`/`set_bias`/`set_dropout`/`set_generate_stats`, and
> `SdpaBackwardAttributes` for the backward graph; conv `set_pre_padding`/
> `set_post_padding`; per-tensor `set_data_type`). This is a build-time dependency, not a
> runtime gate.

## Contents

```
hipdnn_torch/
├── README.md                  # this file
├── hipdnn_torch/              # the reusable package (samples import this)
│   ├── __init__.py            # public API: install / uninstall / report / reset / enable_logging
│   ├── bootstrap.py           # one-time, env-parametrized backend+frontend+provider init
│   ├── base.py                # OpOverride: patch, graph cache, execute, census + fallback logging
│   ├── linear.py              # F.linear            -> hipDNN N-D matmul (+ optional fused bias)
│   ├── rmsnorm.py             # F.rms_norm          -> hipDNN N-D RMSNorm
│   ├── sdpa.py                # F.scaled_dot_product_attention -> hipDNN fused attention
│   ├── layernorm.py           # F.layer_norm        -> hipDNN N-D LayerNorm
│   ├── activation.py          # F.silu / F.gelu     -> hipDNN pointwise activation
│   └── conv.py                # F.conv2d / F.conv3d -> hipDNN conv (fprop)
├── samples/
│   ├── minimal_block.py       # 5-minute "try it": a self-contained block, no external repo
│   ├── microbench_ab.py       # per-op A/B (hipDNN vs native) over a shape sweep
│   ├── sdpa_backends.py       # SDPA vs the real fused backends (AOTriton / fa-triton / hipDNN)
│   └── ltx_video_ab.py        # ADVANCED: a real diffusion transformer (needs ComfyUI)
└── tests/
    ├── conftest.py            # gpu marker + auto-skip when provider_ready() is False
    ├── test_gates.py          # pure-CPU: native-routing stops + the pure translation helpers
    ├── test_census.py         # pure-CPU: census rows/totals, note_aot engine names, stream binding
    ├── test_sdpa_route.py     # host-only, needs torch importable (any build), no GPU or provider: SDPA routing decisions, dropout RNG helpers, autocast cast selection, graph declarations
    ├── test_parity.py         # gpu: each op routes (aot>0) and matches native within tol
    ├── test_sdpa_bwd_parity.py # gpu: SDPA backward parity, dropout, checkpointing, streams, benchmarking, fallbacks
    ├── test_sdpa_bwd_hf.py    # gpu: SDPA backward through real Hugging Face attention layers
    ├── test_sdpa_autocast.py  # gpu: SDPA backward under torch.autocast
    ├── test_training_gate.py  # gpu: training under the default install()
    └── _sdpa_bwd_subproc.py   # subprocess helper for the SDPA backward cases that need a fresh process
```

## Quick start

The neutral, self-contained sample builds a tiny transformer block out of exactly the
functionals this layer intercepts and A/Bs it against native PyTorch — no model
download, no external checkout. With the environment set up (next section):

```bash
HIPDNN_TORCH_PROVIDER_SO=<build>/lib/hipdnn_plugins/engines/libhip_kernel_provider.so \
    python samples/minimal_block.py
```

It runs one forward on plain PyTorch, installs `hipdnn_torch`, runs the same forward,
checks the two outputs match within a bf16 tolerance, and prints the report:

```
linear intercept census (shape -> aot / native):
  K=2048,N=6144,dtype=bf16          aot=    1  native=    0
  K=2048,N=2048,dtype=bf16          aot=    1  native=    0  biased=1
  ...
  TOTAL                             aot=    4  native=    0
rms_norm intercept census (shape -> aot / native):
  N=2048,dtype=bf16                 aot=    2  native=    0
  TOTAL                             aot=    2  native=    0
scaled_dot_product_attention intercept census (shape -> aot / native):
  Sq=128,Skv=128,dtype=bf16         aot=    1  native=    0
  TOTAL                             aot=    1  native=    0
```

When something falls back, the report ends with a ranked **fallback reasons** block —
that's the actionable "what hipDNN still needs" list. To see each fallback as it
happens, call `hipdnn_torch.enable_logging()` (or configure the `hipdnn_torch` logger
yourself — the package attaches only a `NullHandler` by default).

### Public API

| Call | Purpose |
|------|---------|
| `install(ops=("linear","rmsnorm","sdpa","layernorm","silu","gelu","conv2d","conv3d"))` | Patch the selected functionals. Triggers the one-time bootstrap. |
| `uninstall(ops=None)` | Restore the real functionals (default: all installed). |
| `reset(ops=None)` | Clear the census + fallback tally. |
| `report(ops=None) -> str` | Per-op census + ranked fallback reasons. |
| `census(ops=None) -> dict` | The raw counters, for programmatic use. |
| `enable_logging(level=logging.INFO)` | Print each native fallback to stderr. |
| `provider_ready() -> bool` | True if the environment bootstraps and a GPU is present. Never raises. |
| `overrides() -> dict` | The live override instances, for advanced inspection. |

The stable surface is the calls above plus the other names in `hipdnn_torch.__all__`:
`BootstrapError`, `bootstrap()` and `is_bootstrapped()`. On the objects `overrides()`
returns, the census accessors described under **Reading the census** (`totals()`,
`bwd_totals()`, `census()`, `fallback_reasons()`) are stable too. Everything else is
internal and may change, including the `OpOverride` class, its `note_aot` method and the
`State` object `bootstrap()` returns (see the `hipdnn_torch/base.py` module docstring).

Importing the package does **not** import torch or touch the GPU — that happens lazily
on the first `install()` (or `provider_ready()`), which is also where a misconfigured
environment surfaces a clear `BootstrapError` naming the variable to set.

## Environment setup

> [!NOTE]
> This is the part that is genuinely not a drop-in. The injection code is portable, but
> the runtime it plugs into is specific: a PyTorch build whose ROCm matches the hipDNN
> backend, plus a built engine plugin. Read this section before filing a "nothing
> routed" issue.

**1. A PyTorch whose ROCm build matches the hipDNN backend it loads (the version-skew
trap).** The frontend bindings bind to a `libhipdnn_backend.so`, and mixing a
system/SDK backend with the one PyTorch ships is the single most common hard-to-debug
failure. `bootstrap.py` avoids it by `dlopen`-ing **torch's own** bundled backend with
`RTLD_GLOBAL` before importing the frontend. That only works if your torch actually
bundles a compatible ROCm SDK. Use the ROCm torch build that pairs with your hipDNN.

**2. Import order is fixed and handled for you.** The bootstrap: imports torch → warms
the HIP/HSA stack (`torch.zeros(1, device="cuda")`) → `dlopen`s torch's backend
`RTLD_GLOBAL` → imports the frontend → points it at the provider `.so` → opens a
`Handle`. Because of this, **let `hipdnn_torch` bring torch up.** In practice: set any
env vars that must precede torch's CUDA init (see the SDPA backends note below) at the
very top of your script, then `import hipdnn_torch` and call `install()`.

**3. WSL only: the `librocdxg` shim.** On WSL2 the HIP runtime needs the WSL GPU shim
library discoverable on `LD_LIBRARY_PATH` before torch initializes CUDA, or device
enumeration fails. Add the directory containing it to `LD_LIBRARY_PATH` in your shell
before launching Python. (Native Linux and Windows don't need this.)

**4. Point the layer at the provider plugin.** The only **required** variable:

| Variable | Required | Meaning |
|----------|----------|---------|
| `HIPDNN_TORCH_PROVIDER_SO` | **yes** | Path to the built engine plugin, e.g. `<build>/lib/hipdnn_plugins/engines/libhip_kernel_provider.so`. |
| `HIPDNN_TORCH_SELECT` | no | Engine-selection policy. `default` (the default): hand the graph to hipDNN and let it select across all loaded engines; the census reports the *winning* engine per shape. This selection can be pointed at a rules file (via the backend's `HIPDNN_HEUR_CONFIG_PATH`) that decides the engine per graph/shape. `force`: pin one engine for deterministic attribution (validating/benching a single engine); requires `HIPDNN_TORCH_ENGINE`. |
| `HIPDNN_TORCH_ENGINE` | only for `force` | Engine name to pin in `force` mode (no default; ignored under `default`). |
| `HIPDNN_TORCH_FRONTEND_DIR` | no | Fallback path to a raw `bindings/python/hipdnn-frontend/build` dir, used only if the `hipdnn-frontend` wheel isn't importable. |
| `HIPDNN_TORCH_BACKEND_GLOB` | no | Override the glob used to find torch's bundled `libhipdnn_backend.so` (rarely needed). |

The frontend bindings themselves are found by importing the `hipdnn-frontend` wheel
first (build and install it per `../README.md`), then falling back to
`HIPDNN_TORCH_FRONTEND_DIR`. Any engine-specific configuration (catalog directories,
tuning caches, etc.) is left to the engine's own environment variables — `hipdnn_torch`
does not set or clear them.

**Check it's wired up** without running a model:

```bash
HIPDNN_TORCH_PROVIDER_SO=<...>/libhip_kernel_provider.so \
    python -c "import hipdnn_torch; print(hipdnn_torch.provider_ready())"
```

## Getting a provider with the operations this layer needs

> [!IMPORTANT]
> hipDNN is an **early-release** library. Default builds ship a deliberately limited set
> of providers and engines, and the more experimental ones are turned **off**.
> `hipdnn_torch` only routes a call to hipDNN when a loaded engine actually serves that
> operation and shape — otherwise it falls back to native PyTorch. So `provider_ready()`
> can return `True` and your model can run correctly while **nothing routes**, simply
> because the loaded provider doesn't yet cover `F.linear` / `F.rms_norm` /
> `F.scaled_dot_product_attention`. Getting calls to route takes a **custom build** that
> re-enables the pieces the default build leaves out.

There are two independent gates, both off by default:

**1. The provider itself is not in the default build.** The engine plugin this layer
loads comes from `hip-kernel-provider`, which is **not** part of the default
(`default:release`) or the "supported providers" presets — only the `hip-kernel-provider`,
`hipdnn-providers-all`, and `hipdnn-dev-all` presets include it. Build it explicitly from
the repository root:

```bash
cmake --preset hip-kernel-provider
cmake --build build
```

(equivalently, add `hip-kernel-provider` to `ROCM_LIBS_ENABLE_COMPONENTS`). This produces
the plugin under `build/.../hipdnn_plugins/engines/libhip_kernel_provider.so` — the path
you point `HIPDNN_TORCH_PROVIDER_SO` at.

**2. The engine that provides these ops is gated inside the provider.** Which engine
serves matmul / RMSNorm / SDPA — and whether it's compiled at all — is controlled by its
own CMake option, documented alongside that engine. By default `hipdnn_torch` hands the
graph to hipDNN and lets it select across every loaded engine
(`HIPDNN_TORCH_SELECT=default`), so you don't name an engine at all. To validate or bench
one engine in isolation, set
`HIPDNN_TORCH_SELECT=force` and name it with `HIPDNN_TORCH_ENGINE` — that pins a *hipDNN
engine*, not a kernel source (e.g. `AOT_CATALOG_ENGINE` serves whatever ahead-of-time
kernels are in its catalog; those come from rocKE today but the engine is source-agnostic,
so "force the AOT engine" is not "force rocKE").

> [!NOTE]
> The `AOT_CATALOG_ENGINE` used in the examples below is **not on `develop`**. It was developed in
> [ROCm/rocm-libraries#10556](https://github.com/ROCm/rocm-libraries/pull/10556), which was
> **closed without merging**. The examples apply only if you have a `hip-kernel-provider` build
> that includes that engine, for example the PR's branch (`users/brpepers/aot-catalog-engine`)
> if it is still available. Follow that branch's `README.md` for its build option and setup,
> then point `HIPDNN_TORCH_PROVIDER_SO` at the resulting plugin. The same pattern (a new
> engine / kernel family behind a build option) is how future ops will land and become
> routable here.

## Applicability & known limitations

**This only intercepts calls that go through `torch.nn.functional`.** That covers a lot
— every `nn.Linear`, `nn.RMSNorm`, `nn.LayerNorm`, `nn.SiLU`/`nn.GELU`, `nn.Conv2d`/
`nn.Conv3d`, and most attention written against `F.scaled_dot_product_attention` — but
there are real ways a model bypasses it:

- **`torch.compile` / TorchInductor.** A compiled graph is lowered ahead of time and may
  never re-enter the Python `F.*` functions at run time. Install *before* compiling, and
  be aware that fused/traced regions can route around the patch entirely. If a
  grad-eligible SDPA call does reach the override while compiling (e.g. a graph break),
  it declines to native with reason `compile: tracing` instead of building a graph under
  trace — the census is not meaningful under compile, and `fullgraph=True` is not
  supported for a grad-eligible call.
- **Custom fused attention.** FlashAttention, xformers, Triton kernels, AITER, and
  similar call their **own** ops (`torch.ops.*` / custom CUDA/HIP), not
  `F.scaled_dot_product_attention` — they are invisible to this layer. (See the next
  section for how to make a model use `F.SDPA` so the injection can see it.)
- **Direct `torch.ops.aten.*` or C++ module calls.** Anything that reaches the ATen
  dispatcher without going through the Python functional is not patched.
- **Quantized / low-bit paths.** Any dtype with a hipDNN `DataType` counterpart is passed
  through (f16/bf16/f32/f64, the fp8 variants, the int types); a dtype with *no* enum (e.g.
  complex) is the one dtype-related native stop. Whether a *kernel* exists for a given dtype
  is hipDNN's call — an unserved-but-mappable dtype falls back today and routes the day a
  kernel lands, with no injection change.
- **Non-PyTorch frameworks** (JAX, TensorFlow, ONNX Runtime): out of scope entirely.

**Known numerical hazard: very large attention scales.** On the ASM SDPA engines, a
softmax `scale` of about 1e9 and above gives wrong forward results (measured on gfx942
and gfx950), and about 1e8 and above wrong backward results (measured on gfx942; the
gfx950 backward is unmeasured). Inference (non-grad) calls are affected too, not
only training. hipdnn_torch does not guard the `scale` argument and relies on the provider's
applicability checks. Use the default scale, or keep such calls native with
`hipdnn_torch.uninstall(ops=("sdpa",))` (or by leaving `"sdpa"` out of `install(ops=...)`).

**What each override submits to hipDNN.** Per the pure-passthrough contract above, the
override does *not* pre-judge shape, rank, layout, or param support — it builds the faithful
graph and submits; the "Falls back when" column lists the two structural stops (identical
for every op), the training-mode autograd stop for every op except SDPA, and intrinsic
materializations — never engine capability. The one exception is a grad-eligible
`F.scaled_dot_product_attention` call, whose host-only preflight checks are listed in
"Backward / training support" below, not in this table. Whether any given shape is
actually *served* is reported by the census at run time.

| Op | Submits to hipDNN | Falls back when |
|----|-------------------|-----------------|
| `F.linear` | N-D matmul at the input's true rank (`A=[batch…,M,K]`, `B` described as `[1,…,1,K,N]`), with `bias` as a fused `ADD` node when present (matmul-only + native bias-add on decline). | non-CUDA / unmappable dtype; under grad mode, input/weight/bias requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |
| `F.rms_norm` | N-D RMSNorm at true rank; scale described as `[1,…,1,*normalized_shape]`. Weightless norms synthesize a cached ones-scale; `eps=None` → `torch.finfo(dtype).eps` to match native. | non-CUDA / unmappable dtype; under grad mode, input/weight requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |
| `F.scaled_dot_product_attention` | Fused attention from Q/K/V's *actual* dims+strides (permuted views submitted with no copy); `is_causal`→`set_causal_mask`, `attn_mask`→additive `set_bias` (bool masks materialized to 0/−inf), `dropout_p`→`set_dropout(p, seed, offset)`, `scale`→`set_attn_scale`. A training call (grad mode on and q/k/v requiring grad, or any dropout) also builds a stats-generating forward (`set_generate_stats`) and the backward graph (`SdpaBackwardAttributes`) — see "Backward / training support". | non-CUDA / unmappable dtype, or k/v/`attn_mask` not on q's CUDA device; a training call additionally declines whole (fwd+bwd) for the reasons listed below. |
| `F.layer_norm` | N-D LayerNorm at true rank (multi-axis `normalized_shape` supported); scale/bias described as `[1,…,1,*normalized_shape]`. Weightless/biasless synthesize cached ones/zeros; `eps` defaults to `1e-5`. | non-CUDA / unmappable dtype; under grad mode, input/weight/bias requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |
| `F.silu` | Pointwise SiLU (Swish, β=1) at the input's actual dims/strides. | non-CUDA / unmappable dtype; under grad mode, input requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |
| `F.gelu` | Pointwise GELU — `approximate="tanh"`→`GELU_APPROX_TANH_FWD`, default exact-erf→`GELU_FWD` (both built and submitted; hipDNN decides). | non-CUDA / unmappable dtype; under grad mode, input requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |
| `F.conv2d` / `F.conv3d` | Conv fprop at the input's actual layout (no forced channels-last; output preserves input layout); `groups` inferred from the weight's own channel count; `'valid'`→0 and `'same'`→per-axis `set_pre_padding`/`set_post_padding`; `bias` added natively after the conv. | non-CUDA / unmappable dtype, or a padding string other than `'same'`/`'valid'`; under grad mode, input/weight/bias requiring grad (`autograd: grad enabled and operand requires grad (no backward)`). |

## Backward / training support (SDPA)

`F.scaled_dot_product_attention` is the one op whose override supports training: a
training call runs **either wholly on hipDNN (forward + backward) or wholly on native
PyTorch**, decided once at forward time — never a half-native step counted as served.
Every other intercepted op (`F.linear`, `F.rms_norm`, `F.layer_norm`, `F.silu`/`F.gelu`,
`F.conv2d`/`F.conv3d`) still has no hipDNN backward: under grad mode, with an operand
that requires grad, it declines to native with reason `autograd: grad enabled and
operand requires grad (no backward)` so autograd stays correct rather than silently
losing `grad_fn`. A training comparison across ops should therefore pin
`install(ops=("sdpa",))` to keep every non-attention op identical whichever arm it runs
in.

**Grad-eligible.** A call is grad-eligible — and takes the training path — when
`dropout_p > 0`, or grad mode is on and any of q/k/v requires grad. (A float
`attn_mask` requiring grad always declines, whenever grad mode is on or whenever
`dropout_p > 0` regardless of grad mode; see below.)

**Decline reasons** (whole call goes native, logged and counted, nothing breaks):

| Reason | When |
|---|---|
| `query not on cuda` | q is not a CUDA tensor (counted on the plain row, before any grad routing) |
| `dtype <dtype> not graph-mappable` | q's dtype has no hipDNN data type (same row) |
| `key not on query device` / `value not on query device` / `attn_mask not on query device` | that operand (checked in this order) is not a CUDA tensor on q's device (same row); the call goes native with the original arguments, so PyTorch raises its own device-mismatch error |
| `compile: tracing` | under `torch.compiler.is_compiling()` |
| `operand: shape unreadable` | reading q/k's `shape` for the census key raised (census row `shape=unreadable`) |
| `operand: stride` | q/k/v last-dim stride != 1, or seq stride < head dim |
| `grad: operand self-overlaps` | q, k or v has overlapping elements (a stride-0 `expand`ed axis of extent > 1, or axes whose strides overlap), or a float `attn_mask` has overlapping axes other than stride-0 broadcast axes: backward copies a saved operand back to its forward-time strides, which cannot be done into overlapping memory |
| `operand: pointer not 16-byte aligned` | q, k, v, or a float `attn_mask` not 16-byte aligned |
| `grad: attn_mask requires grad` | a float `attn_mask` requires grad, whenever grad mode is on or whenever `dropout_p > 0` regardless of grad mode |
| `grad: deterministic algorithms` | `torch.use_deterministic_algorithms(True)` (strict mode). Under `warn_only=True` a grad-eligible call is served by hipDNN and no nondeterminism warning is raised for it |
| `sdpa_kernel forces MATH` | at any `dropout_p`, `torch.nn.attention.sdpa_kernel` (or `torch.backends.cuda.sdp_kernel`) has disabled flash, memory-efficient and cuDNN attention, leaving native only the MATH backend: it supports double backward (`torch.autograd.grad(..., create_graph=True)`), the hipDNN backward does not. A call that is not grad-eligible is unaffected. Any other `sdpa_kernel` restriction matters only for mirroring the dropout RNG of the backend native would pick (see "Dropout" below) |
| `grad: fwd+stats: <reason>` / `grad: bwd: <reason>` | the forward-with-stats or backward graph itself declines (shape/dtype/engine not applicable). `<reason>` is hipDNN's text: `build_operation_graph: <msg>`, `get_ranked_engine_ids raised: <msg>`, `no engine applicable for <shapes>`, `create_execution_plans: <msg>`, `check_support: <msg>`, `build_plans: <msg>`, or under `HIPDNN_TORCH_SELECT=force` `<engine> not applicable for <shapes>` / `create_execution_plan_ext: <msg>`. A call that is not grad-eligible reports the same text without the `grad: ...:` prefix |
| `dropout: stream capturing` | `p>0` under CUDA-graph capture |
| `dropout: native math backend` | native would pick the MATH SDPA backend (its dropout consumes RNG differently) |
| `dropout: CK flash preferred` | native would pick the CK flash kernel (different RNG advance) |
| `dropout: cannot mirror native RNG advance` | `torch._fused_sdp_choice` unavailable |
| `set_stream: <msg>` | binding hipDNN's handle to torch's current stream failed |
| `execute: <msg>` | the forward execute failed (counted on the `grad ` row, or the plain row for a call that is not grad-eligible; a dropout generator offset is rewound first) |
| `exception: <Type>: <msg>` (WARNING) | any other error while building or running the call, for example a wheel without `Graph.sdpa_backward`; the call goes native |
| `bwd execute failed, recomputed natively: <msg>` (WARNING) | the backward execute faulted at `dropout_p == 0`; recomputed on native and counted native (at `p>0` this raises instead, since a native recompute would use a different dropout mask) |

**Dropout (`p > 0`).** Forward and backward share one mask. The seed/offset come from
torch's default CUDA generator for q's device, and the generator advances by exactly the
amount native SDPA would advance for the backend `torch._fused_sdp_choice` picks for the
same call — so checkpoint recompute replays the same mask and every other RNG consumer
sees the same stream in both a hipDNN run and a native run. An active `sdpa_kernel`
restriction (other than one leaving only MATH, which declines every grad-eligible call)
is read only here, through the backend `torch._fused_sdp_choice` picks under it; at
`p == 0` it does not affect routing. If anything from the draw
through the forward execute fails, the generator offset is rewound before falling back,
so a failed attempt never draws twice. An error raised after the forward executed (a
saved-tensor pack hook failing inside `save_for_backward`, such as a pinned-memory
allocation under `save_on_cpu`) propagates unchanged: the forward stays counted on its
`grad` row, and nothing is rewound or rerun natively.

**Stats and engine selection.** The training forward requests `set_generate_stats`,
which can steer it to a different engine than an inference call at the same shape would
get (e.g. on gfx950 the dense attention engine declines any stats request, so the
training forward runs on a different engine than the otherwise-identical inference
call). The forward and backward rows may also name different engines — nothing
constrains them to match (`grad` and `bwd` census rows each report their own engine).

**Autocast.** Under `torch.is_autocast_enabled("cuda")`, q, k, v, and a float
`attn_mask` are cast (via a differentiable `.to`) to the autocast dtype before the
graph is built — the override sees the same dtype native autocast SDPA would see, and
gradients come back in each tensor's original dtype. The census key carries the
autocast dtype, but every decline that needs no cast operand (device and dtype stops,
`compile: tracing`, `grad: attn_mask requires grad`, `grad: deterministic algorithms`,
`sdpa_kernel forces MATH`, `dropout: stream capturing`, and, when every operand to cast
is dense, a graph key already known to be declined (not for a grad call with dropout))
is decided first, so such a declined call makes no copy. This applies whether or not
the call is grad-eligible.

**Force mode on the grad path.** `HIPDNN_TORCH_SELECT=force` can still serve a full
training step, but only when the pinned engine has both a forward-with-stats and a
backward builder for that call (today: `ASM_SDPA_ENGINE`, MHA with no `attn_mask`,
`dropout_p=0`). Any other pin declines the grad-eligible call with a `grad: fwd+stats:`
or `grad: bwd:` reason naming the engine.

**Stream.** hipDNN work is bound to torch's current CUDA stream before every graph build
and every execute (a
side-stream `backward()` runs on hipDNN too, not silently serialized onto the default
stream).

**Benchmarking (`HIPDNN_FORCE_BENCHMARKING=1`).** Correct on the grad path: the first
execute of a graph already delegates to the benchmark's winning candidate, so sampling
candidates does not return a wrong result even on the very first forward or backward.
Only the ingestor engines (FlyDSL, the dense attention pack) honor the env var and
write winner records — `ASM_SDPA_ENGINE` ignores it, and tuning only ever picks a
kernel within an engine, never the engine itself. A tuned graph's first execute samples
several candidates (the backward's sweep happens on the first backward), and a tuned
process loads every candidate module, so don't measure memory in a benchmarking
process. Benchmarking is invalid under HIP graph capture. Winner records are read
regardless of whether benchmarking is on, so an untuned comparison needs an empty
cache root or `HIPDNN_DISABLE_CACHE=1`.

To tell a benchmark run from a record hit, set `HIPDNN_LOG_LEVEL=info` and read the
ingestor's log. For an engine with one plan: a benchmark run logs `ingestor: engine
'<name>' will benchmark N candidate(s) ...` at build and `ingestor: benchmarking selected
kernel <id> ...` on the first execute; a record hit logs `ingestor: engine '<name>' served
kernel <id> at rank R from a benchmarked record ...` and no `will benchmark` line. A
slotted engine (the gfx950 backward may be `hipkernel:flydsl_sdpa_bwd_split`) never logs
the `served kernel ... from a benchmarked record` line: a benchmark run logs `ingestor:
engine '<name>' will benchmark its slot program: K kernel(s) in uncovered slot(s)` plus
per-candidate records on the first execute, while a record hit logs only one `slot '<slot>'
selected kernel <id> at rank R ...` line per slot, and under
`HIPDNN_FORCE_BENCHMARKING=1` a fully covered program skips the `will benchmark its slot
program` line. Without benchmarking a slotted miss logs the same `selected kernel` lines,
so there the log alone cannot tell a hit from a miss.

**Census.** Rows carry the prefix `grad ` for a grad-eligible forward and `bwd ` for its
backward; `bwd_totals()` sums the `bwd ` rows and `format_report()` prints a `BWD
TOTAL` line once any exist. Extra markers: `dropout=1` when `p>0`, `recompute=1` on a
forward re-executed inside a checkpoint recompute, `bwd_restride=1` on a `bwd` row whose
saved q/k/v/bias/O/stats a saved-tensor hook (such as
`torch.autograd.graph.save_on_cpu`) returned in a different layout and backward copied
back to the forward-time strides before launch (still counted `aot`),
`bwd_restride_contig=1` on a `bwd` row whose saved gapped q/k/v/bias (a slice of a packed
QKV buffer) came back in another layout and was launched compact against a backward
graph declaring compact strides (still counted `aot`). Once any of q/k/v/bias needs that
compact launch, q/k/v are launched row-major in their logical (B, H, S, D) shape and the
bias row-major in its logical (B, H, Sq, Skv) shape, with broadcast axes kept at stride
0, each copied unless already in that layout, including operands that were dense at
forward time. `bwd_contig_declined=1` marks a
`bwd` row whose compact backward graph declined at build or execute, at any `p`: the
operands were copied back to their gapped forward-time strides and launched against the
forward-time backward graph instead, so that row also carries `bwd_restride=1` (the
decline text is logged at DEBUG on the `hipdnn_torch` logger). `bwd_recompute=1` marks
a `bwd` row that had to recompute natively after a failed backward
execute at `p == 0` (counted `native`, not `aot`, even though its matching
`grad` row stayed `aot`). To confirm a run trained **purely on hipDNN**: every
`grad`/`bwd` row has `native == 0`, no row carries `bwd_recompute`, the `bwd` row's
`aot` equals the number of attention calls, every engine is named (not hex), and
`fallback_reasons()` is empty — a run full of `bwd_recompute` rows looks served in
`aot` but fails that check because those rows also count `native`.

**Reading the census.** The package exports only `census()` (keyed by op: `{op: {census_key:
{"aot", "native", ...}}}`, so the SDPA rows are `hipdnn_torch.census()["sdpa"]`),
`report()` and `reset()`. `totals()`, `bwd_totals()` and `fallback_reasons()` are methods of
the override object, reached with `ov = hipdnn_torch.overrides()["sdpa"]`: `ov.totals()` and
`ov.bwd_totals()` return `(aot, native)` (forward/non-`bwd ` rows and `bwd ` rows),
`ov.census()` returns that op's rows and `ov.fallback_reasons()` returns `{reason: count}`.
The accessors return a snapshot copied under the shared handle lock, so a call can wait
for an in-progress graph build or execute.

**Not in scope.** A learned float `attn_mask` / dBias stays native
(`grad: attn_mask requires grad`) even though some engines could serve a bias.
`torch.compile` support beyond the graph-break fallback above (`compile: tracing`) is
not implemented. Multi-GPU is a known limitation: the graph
cache key has no device index and the process-global handle binds to whatever device
was current at `install()`.

## Per-framework notes

The patch is global — it replaces the functional symbols once, and every framework that
ultimately calls them is covered. The only thing that differs between frameworks is
*which code paths actually reach `torch.nn.functional`*:

- **ComfyUI.** `comfy.ops` layers (and the model definitions built on them) resolve to
  `F.linear` / `F.scaled_dot_product_attention` at call time, so a single `install()`
  covers them. The advanced `ltx_video_ab.py` sample drives a real ComfyUI model this
  way. Some ComfyUI attention optimizations can be toggled to use non-SDPA backends —
  those bypass the injection (see above).
- **Hugging Face Transformers.** Load models with `attn_implementation="sdpa"` so
  attention routes through `F.scaled_dot_product_attention` (intercepted).
  `attn_implementation="flash_attention_2"` (or `"eager"`'s hand-rolled softmax)
  bypasses it. Linears and norms are intercepted regardless.
- **Diffusers.** Same story: the default attention processors call `F.SDPA` (visible);
  explicitly-selected FlashAttention/xformers processors do not.

The rule of thumb: if a framework has a knob to "use PyTorch SDPA" vs "use
FlashAttention/xformers/Triton," pick the PyTorch-SDPA option to let `hipdnn_torch` see
attention. Linear and RMSNorm rarely have such a knob and are almost always visible.

## Other PyTorch attention/op backends

Attention has several backends on ROCm; knowing which one PyTorch is actually using
matters, because benchmarking against the wrong baseline is misleading. On RDNA
(gfx1151) in particular, `F.scaled_dot_product_attention` **silently drops to the
unfused O(S²) math path** unless you opt into the experimental fused kernels — and the
math path makes any fused kernel look far better than it really is.

- **AOTriton (flash / memory-efficient).** PyTorch's built-in fused SDPA backends on
  ROCm. On RDNA they are gated behind `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, which
  **must be set before torch initializes CUDA**. Select a specific backend with
  `torch.nn.attention.sdpa_kernel([...])`. This is the *real* fused baseline to compare
  against.
- **ROCm flash-attention (Triton), a.k.a. "fa-triton".** The `flash_attn` package
  built from source with the Triton AMD backend; enabled at run time with
  `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`. Takes `[B, S, H, D]` layout (the sample
  permutes for you). Availability varies by pinned commit and GPU arch.
- **AITER / Composable Kernel (CK).** AMD's kernel libraries; some frameworks call into
  them directly for attention/GEMM. These call their own ops and bypass this layer.
- **xformers / SageAttention.** Third-party fused-attention libraries; likewise their
  own ops, invisible to the injection.
- **CDNA vs RDNA.** Much of the fused-attention tooling matured on CDNA (gfx942/950)
  first; RDNA (gfx1151) support is newer and often gated/experimental. Backend
  availability and performance differ substantially between the two — always confirm
  which backend actually ran on *your* GPU.

`samples/sdpa_backends.py` sets the two env vars for you, probes which backends are
usable on this machine, and benches hipDNN against math / AOTriton-flash /
AOTriton-efficient / fa-triton on the same shapes so you get an honest comparison.

## Samples

All samples require `HIPDNN_TORCH_PROVIDER_SO` and a provider-compatible torch; each
prints a clear message and exits if `provider_ready()` is false.

| Sample | What it does | Extra requirements |
|--------|--------------|--------------------|
| `minimal_block.py` | Self-contained block; parity + report. The "try it" path. | none |
| `microbench_ab.py` | Per-op A/B over a shape sweep; parity, timing, routed-or-fell-back. `--ops`, `--dtype`. | none |
| `sdpa_backends.py` | SDPA vs the real fused backends; backend probe + per-shape table. | optional `flash_attn` for fa-triton |
| `ltx_video_ab.py` | **Advanced.** A real LTX-Video diffusion transformer, native vs injected, with a per-op device-time census. | a ComfyUI checkout via `COMFYUI_PATH` |

Because the shipped gfx1151 kernels are correctness-first references, expect **output
parity to hold and the intended ops to route** — but do not expect a blanket
full-forward speedup yet. Kernel uplift is a separate, data-driven follow-on; the point
of this layer is to make that measurable on real models.

## Package follow-up

The `hipdnn_torch/` package is deliberately structured so it can become a
pip-installable wheel with a small lift (add a `pyproject.toml`, move to a `src/`
layout): importing it is torch-free and side-effect free, all environment discovery is
centralized in `bootstrap.py`, and the public API is a stable surface. That wheel, and
catalog-metadata-driven SDPA bakes, are the documented next steps — not part of this
initial drop.

## Going further

The functional monkeypatch this package ships is the shallowest of several ways to route
a framework's operations through hipDNN. Two design references in [`reference/`](reference/)
cover the fuller landscape — the deeper integration tiers, their tradeoffs, and how they
differ from what is implemented here. They are point-in-time design notes (roadmap and
provider maturity will age), written to guide both internal integration work and third
parties integrating with hipDNN:

- [`reference/pytorch-integration-techniques.md`](reference/pytorch-integration-techniques.md)
  — the general PyTorch path. Sets the functional monkeypatch (this package) and the
  ATen-dispatch override side by side (§3.1), then covers the deeper tiers above them: a
  C++ extension, TorchInductor fusion, and a native backend.
- [`reference/vllm-integration-techniques.md`](reference/vllm-integration-techniques.md)
  — vLLM specifically. vLLM bypasses `torch.nn.functional` for its hottest operations, so
  the monkeypatch here does not cover it; this charts the vLLM-specific path from a
  `ROCM_HIPDNN` attention-backend plugin to a first-class backend.
