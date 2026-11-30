# Engines & Switching

rocke has **two engines**, each with a **front end** (the *builder*: spec → IR)
and a **back end** (the *lowerer*: IR → AMDGPU LLVM IR text). They are kept
byte-identical and are interchangeable. This page is the map: what the pieces are,
how to switch between them, and every interconnect.

| | Front end (builder: spec → IR) | Back end (lowerer: IR → `.ll`) |
|---|---|---|
| **Python** | `rocke.instances.*` (e.g. `build_universal_gemm`) via `IRBuilder` | `rocke.core.lower_llvm.lower_kernel_to_llvm` |
| **C++** | `Cpp` `rocke_build_*` | `Cpp` `rocke_lower_kernel_to_llvm` |

- **Python** is the authoring front end (the crown jewel) and the differential **oracle**.
- **C++** is a first-class runtime engine — it can build *and* lower with **no Python present** (what the hipDNN provider ships).
- Both back ends emit **byte-identical** LLVM IR for the same kernel; CI enforces it.

## Data flow & interconnects

```mermaid
flowchart LR
  spec["spec / IRBuilder"] --> pybuild["Python builder<br/>rocke.instances.*"]
  pybuild --> ir[("KernelDef IR")]

  ir -->|"backend = python"| pylow["Python lowerer<br/>core.lower_llvm"]
  ir -->|"backend = cpp:<br/>serialize()"| ser["ck.dsl.ir/v1 text"]
  ser --> parse["rocke_ir_parse (C++)"]
  parse --> cpplow["C++ lowerer<br/>rocke_lower_kernel_to_llvm"]

  cbuild["C++ builder<br/>rocke_build_* (runtime, no Python)"] --> cir[("KernelDef (C++)")]
  cir --> cpplow

  pylow --> ll[("AMDGPU LLVM IR")]
  cpplow --> ll
  ll --> comgr["comgr (libamd_comgr)"] --> hsaco[("HSACO")]

  pylow -. "byte-identical (gated)" .- cpplow
```

**The seams (interconnect points):**
1. **`ROCKE_BACKEND` / `resolve_backend()`** — picks which back end lowers a *Python-authored* kernel (`rocke/core/backend.py`).
2. **The shared engine `librocke` and the `rocke_engine` pybind module** — expose the C++ engine to Python. `rocke.core.native_engine` reaches `librocke`'s C ABI through ctypes for the generic serialized-IR lowering (`rocke_lower_serialized_ir_to_llvm`, `..._to_hip_text`); the pybind module adds the per-family `<fam>_lower_llvm` / `_serialize_ir` / `_verify` and `build_id()` / `engine_version()`.
3. **The IR seam** — `serialize(KernelDef)` (Python) → `rocke_ir_parse` (C++): a Python-built kernel reaches the C++ lowerer as serialized `ck.dsl.ir/v1` text (the C++ engine can't take a Python object directly). This is the path the `cpp` backend uses for arbitrary kernels.
4. **The byte-identity gate** — `tools/check_byte_identity.py` / `run_diff`; `both` mode asserts it at runtime. Keeps the two back ends equal (see [`engine_parity.md`](../development/engine_parity.md)).
5. **The hipDNN provider** — the pure-C++ runtime that links the C++ engine (below).

## Switching the lowering back end (Python-authored kernels)

```mermaid
flowchart TD
  call["compile_kernel(kernel) /<br/>lower_kernel_to_llvm(kernel)"] --> rb{"resolve_backend()<br/>arg &gt; ROCKE_BACKEND &gt; default (cpp)"}
  rb -->|python| py["native Python lowerer"]
  rb -->|cpp| chk{"librocke found?"}
  chk -->|yes| cpp["serialize → native_engine.lower_serialized_ir<br/>(librocke C ABI)"]
  chk -->|no| fb["fallback → Python lowerer<br/>(recorded; ROCKE_CPP_STRICT=1 to forbid)"]
  rb -->|both| dual["run python + cpp,<br/>assert byte-identical (raises on drift)"]
```

How to choose, in precedence order:
- **Per call:** `compile_kernel(kernel, backend="python"|"cpp"|"both")` (also `lower_kernel_to_llvm(..., backend=)`).
- **Per process:** `export ROCKE_BACKEND=cpp|python|both`.
- **Default:** `cpp` (the C++ engine), which **auto-falls back to the Python lowerer** if no shared `librocke` is found (`ROCKE_ONLINE_LIB`, or one installed beside the `rocke` package) — set `ROCKE_CPP_STRICT=1` to turn that fallback into an error.
- `both` runs both and raises on any divergence — the in-process differential check.
- `python` selects the native lowerer (and is the differential oracle).

> AUTO selects the **LLVM flavor** from the loaded COMGR compiler’s LLVM version. An explicit `ROCKE_LLVM_FLAVOR` supports offline emission and does not change the compiler. See [`../development/setup_guide.md`](../development/setup_guide.md) and [`../reference/env_flags.md`](../reference/env_flags.md).

## The C++ runtime path (hipDNN provider)

At runtime the provider is pure C++ — **no Python**. It serves a kernel one of four ways:

```mermaid
flowchart LR
  g["hipDNN graph"] --> prov["rocke-provider (C++)"]
  prov --> fast["Fast: load prebuilt HSACO<br/>(ROCKE_KERNEL_LIB_PATH)"]
  prov --> jit["JIT: comgr a shipped .ll"]
  prov --> irart["IR-artifact: rocke_ir_parse(shipped IR)<br/>→ C++ lower → comgr"]
  prov --> cjit["C-JIT: rocke_build_* → C++ lower → comgr<br/>(ROCKE_C_JIT=1)"]
```

- **Fast** — load a prebuilt HSACO bundle (offline-generated; any engine).
- **JIT-from-`.ll`** — `comgr`-compile a shipped `.ll`.
- **IR-artifact** — parse shipped serialized IR, then the C++ lowerer + `comgr` (no C++ builder needed).
- **C-JIT** — the C++ builder *and* lowerer at runtime (`ROCKE_C_JIT=1`); fully Python-free.

Provider flags (`ROCKE_C_JIT`, `ROCKE_KERNEL_LIB_PATH`, `HIPDNN_PLUGIN_PATH`, `ROCKE_ALLOW_ENGINE_MISMATCH`) are in [`../reference/env_flags.md`](../reference/env_flags.md); build details in `BUILD.md`.

## Python-only universal-GEMM levers

Some universal-GEMM `TraitSpec` levers are implemented by the Python builder only
(`rocke/core/backend.py` `_PYTHON_ONLY_GEMM_LEVERS`): the SIA-style slot schedule
(`sia_*`), the DTL issue-economy and instruction-economy levers `dtl_rsrc_word3`,
`dtl_base_fold` and `dtl_clamp_k`, the K start staggers (`stagger_u*`, `k_stagger*`,
`k_stagger_rc`), the hand-ordered loop (`asm_loop*`, `fr0_loop_order`), the
wave-specialized ping-pong (`pingpong`, `pp_*`), `ilv_early_free` / `ilv_ef_spread` /
`ilv_split_wait`, `sk_xcd_local` and the levers of the VGPR-staged MN-contiguous operand
loader (`mn_vec`, `vp_mn_*`). The ring, AGPR / interleave, persistent / stream-K and
early-release levers, the row-interleave LDS layout (`lds_row_interleave`, `rilv_pad`),
its slot schedule (`hb_*`: `hb_sched` and its slot, skew and delay levers), its vector
epilogue (`rilv_vec_epilogue`, `rve_store_nt`, `rve_pad`), the main-loop unroll and DTL
address levers (`kloop_unroll`, `dtl_addr_spread`, `das_anchor`, `das_late`), the MFMA
issue orders (`mfma_serpentine`, `mfma_order`), the DTL origin and bounds levers
(`dtl_soff0`, `wide_addr`, `dtl_tight_ragged_only`) and the MN-contiguous operands of the
DTL ring (layouts `RRR` / `CRR` / `CCR`, `mn_pad`, `mn_chunk`, `mn_ld_any`;
`cpp/instances/common/gemm_mn_operand.cpp`) are mirrored in the C++ builder (the
`gemm_hb` parity family covers the slot-schedule bodies).

- A kernel built with a Python-only lever is ordinary IR: it lowers through either
  engine via the IR seam (`cpp` / `both` backends, and the provider's Fast,
  JIT-from-`.ll` and IR-artifact modes), and the byte-identity gate covers that IR.
- The C++ *builder* (the C-JIT mode and the per-family `rocke_engine` builders) cannot
  build it: the spec converters (`universal_gemm_spec_to_dict` and the GEMM-wrapper
  converters) raise `NotImplementedError` instead of silently building another kernel.
- A gfx950 GEMM dispatcher body (`dispatch/gemm/common.py`) that combines a mirrored
  layout with a Python-only lever is not available to a Python-free C-JIT deployment;
  serve it as prebuilt HSACO or shipped IR. The emulated-f32 bodies of `dispatch/gemm/cf32.py`
  (`cf32_body`) are mirrored as a table (`cpp/instances/common/gemm_cf32.cpp`).

## Python-only side channels and families

Some fused kernels are built by attaching a Python object to a spec (a side channel,
not a `TraitSpec` field) or by a Python-only family. Without the attachment the
universal-GEMM / attention emission is byte-identical. The C++ engine mirrors
`spec._prologue` (`rocke_gemm_universal_spec_t._prologue`,
`cpp/instances/common/gemm_prologue.cpp`; the `gemm_cf32` and `gemm_prologue_unary`
parity families) except its `stage="vgpr"` and `epi`, which the converters refuse, and
`spec._gett` for the ring, MN-layout and K-contiguous GETT bodies (`rocke_gett_hooks`,
`cpp/instances/common/tensor_gett_*.cpp`; the `tensor_gett`, `tensor_gett_kc` and
`tensor_gett_aot` parity families) with the operand pack kernel (`tensor_pack`). It has no
mirror for the others, so the C++ builder and the C-JIT
mode cannot build those kernels; their IR lowers through either engine like any other (see
above).

| Side channel / family | Attached by | What it changes |
|---|---|---|
| `spec._prologue` | `instances/common/gemm_prologue.py` `attach_prologue` | operand prologue between the LDS read and the MFMA: f32 operands through the 16-bit DTL ring (`cvt`, and the bf16 `x3` / `x6` / `x4` / `x9` split recipes), unary opA / opB, the interleaved complex-f32 B embedding (`cplx_b`, 4M in one kernel), f32 output |
| `spec._batch2` | set on a batched universal-GEMM spec | a second batch mode (`stride_a2/b2/c2`, `L2`; grid z = the two modes) |
| `spec._mono` | `library/kernels/gfx950/gemm_rich_epilogue`; `library/kernels/gfx950/hiptensor_mono/persistent_contraction.py` | the row-interleave vector epilogue replaced by a rich epilogue (bias / activation / multi-D / fp8 output / fused reductions); or, for the persistent contraction monokernel, operand-pack producer tasks before the persistent tile loop (`pre_tasks`), a dependency wait before each tile (`wait_tile`), a permuted alpha / beta epilogue and a row-max reduction (`post_tile`); producer tasks that write A / B drop their readonly / noalias (`writes_operands`) |
| family `hiptensor_mono` (task queue) | `library/kernels/gfx950/hiptensor_mono/task_queue.py` | experimental, not dispatched: one persistent launch drains a ticket queue of every tile of every op of a plan; the ops' stand-alone kernels (universal GEMM, permutes) are inlined into it by copying their IR (`inline.py`), with an optional output-permute rewrite of the GEMM stores |
| family `tensor_network_mono` | `library/kernels/gfx950/tensor_network_mono` | experimental, not dispatched: a quantum-circuit tensor network (every gate an extent-2-mode contraction) in one persistent launch, phases of gates applied as f32 MFMA blocks on LDS tiles with a grid barrier between phases |
| `spec._gett` | `instances/common/tensor/gett.py` (family `tensor_gett`, dispatch `dispatch/families/tensor_gett.py`) | native GETT: per-mode strided operand loads, K-outer LDS stages, `ds_read_b64_tr_b16` fragments, permuted alpha / beta epilogue; on the GEMM dispatcher's MN-layout (CRR) bodies only the operand addressing and the epilogue (16-byte `v_permlane32_swap` stores), on its RCR bodies only the epilogue (the vector epilogue's hook) |
| `spec._score_identity` | `library/kernels/gfx950/attention_dense.py` | dense attention with the score map replaced by `scale * S` (back-to-back GEMM `E = scale * (Q K^T) V`) |

## Rule of thumb

- **Authoring / iterating** → Python front end, `backend=python` is easiest to debug; `both` to check the C++ engine agrees.
- **Shipping / serving** → the C++ engine (default `cpp`, or the provider's C-JIT / IR-artifact / Fast modes).
- **Adding or tuning a kernel** → change *both* engines and keep them byte-identical — see [`../development/engine_parity.md`](../development/engine_parity.md) and [`../development/engine_contributing.md`](../development/engine_contributing.md).
