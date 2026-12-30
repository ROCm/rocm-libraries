# Known gaps — Cpp engine

This is the authoritative, named-debt inventory for the C++ port of the rocke
lowering engine. It records the parts of the Python engine that are **not yet
fully ported**, grouped by subsystem. Each entry states *what* is missing, *why*
it is currently blocked, and *what would unblock it*.

## How to read this file

The C++ engine's definition-of-done is **byte-identical LLVM-IR emission**
versus the Python engine across every kernel family (see
`tools/check_byte_identity.py`). As of the latest authoritative verification:

- Full fresh `-Werror` build of `librocke_core.a`: **passes**.
- Byte-identity gate: the compiler lanes are the flavors of `LLVM_FLAVORS`
  (`llvm20`, `llvm22`, `llvm23`, `llvm24`). The last recorded result, at every
  flavor: **GREEN for every family**, `bad=0`, `canon=0`; a family whose emitter
  refuses a mode is reported as not compared in that mode.
- Random-spec differential fuzz (gemm / elementwise / reduce): **all IDENTICAL,
  0 mismatch**.

No gap below changes emitted LLVM for a covered config, with one exception: §11
(conv knobs the C++ binding refuses) covers Python-engine-only features that are
reachable from a valid config; see that section for why the gate stays green
anyway. Python-authored families such as gfx942 MLA can still be reachable
without a C++ builder; their lowerer parity is gated separately. The gaps fall
into three kinds:

1. **Faithful rejection mirrors** — a `ROCKE_ERR_NOTIMPL` (or a reject-message)
   that translates a Python `raise NotImplementedError` / `ValueError` /
   `KeyError` at the *exact same point*. These are **not gaps**: completing them
   would *diverge* from Python and break byte-identity. They are intentionally
   left as-is and are *not* listed here.
2. **Unreachable / dead branches in this codegen-only library** — code paths
   whose producers (HIP runtime, device tensors) do not exist in the C engine's
   current scope, so the branch can never be hit by a supported build. These are
   documented as named gaps below.
3. **Host-orchestration not yet ported** — the fused-MoE end-to-end forward
   path, which depends on a HIP runtime that this codegen-only engine does not
   carry. This is the **largest single gap** and is described first.

---

## 1. Fused-MoE end-to-end orchestration (LARGEST GAP)

**Subsystem:** `instances/common/fused_moe_e2e_*`, `helpers/fused_moe_e2e_*`

The fused-MoE *kernel emission* (router, gate/up GEMM, down GEMM, sorting,
gather, silu-mul, top-k weighted reduce, and the fused-mega kernels) is **fully
ported and byte-identity GREEN**. What is missing is the **host-side end-to-end
forward orchestration** that, in Python, compiles those kernels to HSACO and
drives them on device.

This is the bulk of the engine's remaining `TODO(port)` markers.

| File | What's missing | Why blocked |
|---|---|---|
| `fused_moe_e2e_launchers.cpp` (17) | Each `_ensure_*` / `_moe_*` / `_grouped_*` launcher drives its (already golden-verified) IR builder, then records a non-NULL **sentinel** where a real `KernelLauncher` belongs. | No `compile_kernel(IR) -> HSACO` and no `KernelLauncher(hsaco, signature, cache_key)` allocator exist in this codegen-only library. The opaque `rocke_kernel_launcher_t` has no constructor. |
| `fused_moe_e2e_forward_dynamic.cpp` (22 + 6 NOTIMPL) | Host-roundtrip forward path. All host *sizing arithmetic* (blocks-per-expert, num-m-blocks, total-packed, padded counts, max-padded-m, grid dims, launcher / B-tensor selection) is ported 1:1; the launch chain returns NOTIMPL. | Device-launch orchestration: HIP `launch_kernel` chain, torch `zero_/fill_/copy_`, D→H Counts/Offsets copy, `rocke_tensor_t` device pointers + slice copies. No IR-builder analogue. |
| `fused_moe_e2e_forward_static.cpp` (19 + 4 NOTIMPL) | Static no-roundtrip forward + `capture_graph` / `replay_graph`. All path-selection booleans and `sel_*` launcher/weight selections reproduced faithfully on ctx. | HIP runtime: workspace `pool.prepare/get_spec`, per-call buffer resets, `make_kernel` / `launch_kernel` dispatch, `torch.arange` static offsets, CUDA-graph capture/replay. |
| `fused_moe_e2e_host_helpers.cpp` (13) | `data_ptr`-keyed lazy weight-packing caches (`w_down` / `gu_concat` / `gu_interleaved` ± preshuffled). Cache-key arithmetic and hit/miss decision ported exactly. | `rocke_tensor_t` has no data accessor/allocator; the actual torch `cat/stack/permute/reshape/contiguous` and the host pre-shuffle element permutation are runtime concerns. A `data_ptr` surrogate uses handle identity until a real device pointer is exposed. |
| `fused_moe_e2e_ctx_init.cpp` (1) | `rocke_fmoe_build_ctx_destroy` should free runtime-owned resources. | Nothing to free yet: pool / launcher / tensor peers are opaque forward-decls with no allocator. The lifecycle hook exists so a future HIP backend fills it in. |
| `helpers/fused_moe_e2e_spec.cpp` (1) | `rocke_fmoe_resolve_launch_arch` device-arch probe. | Python probes `get_device_arch()` via `rocke.runtime.hip_module`. The codegen-only library has no HIP runtime; it takes the documented no-device `gfx950` fallback (byte-faithful to Python's except-path). |

**What unblocks all of the above:** a HIP runtime backend for the C engine
exposing (a) `compile_kernel(IR) -> HSACO`, (b) a `rocke_kernel_launcher_t`
allocator + `launch_kernel` dispatch, (c) `rocke_tensor_t` device pointers /
allocator / data accessor, and (d) a device-arch probe. Until then the IR
emission is complete and verified; only the runtime wrap is absent. **Do not
fabricate device behavior** in the codegen library.

---

## 2. gfx1250 instance builders (the ISA backend is ported; the builders are not)

**Subsystem:** `cpp/instances/`

The gfx1250 **ISA backend is ported** — `LL_BACKEND_GFX1250` in
`core/lower_llvm/core.cpp` carries the split wait counters, the async-LDS
counter, the element-typed `ds_load_tr16_b128` opcodes and the K=32 / K=64 WMMA
atoms, and the differential lane (`ROCKE_BACKEND=both`) holds every gfx1250
kernel to byte-identity. `CPP_UNPORTED_ARCHES` is empty as a result.

What remains is a different axis: there is no `cpp/instances/gfx1250/` to mirror
`python/rocke/instances/gfx1250/` (wmma_gemm, block_scaled_gemm,
fused_moe_mega_wmma, the Qwen3 day-0 kernels). So gfx1250 kernels are authored in
Python and lowered by the C++ engine, rather than being built by C++ instance
builders the way gfx1151 / gfx1201 / gfx942 / gfx950 kernels can be.

**Consequence:** gfx1250 has no *instance-builder* family in the byte-identity
gate, because those families compare a C++ builder against its Python twin and
there is no C++ builder to compare. The gfx1250 **lowerer** is in the gate
regardless: the `gfx1250_lowering` family
(`tests/instances/parity/gfx1250_lowering_emit.{c,py}`) builds the same kernel
from each language's IR builder and byte-compares the lowered `.ll`, one config
per place `Gfx1250Backend` diverges from its parent, each paired with its gfx950
twin so a lowering that ignored the backend fails on one side of the pair.

**What unblocks it:** porting the gfx1250 instance builders, then registering the
families in `cpp/bindings/prove_parity_binding.py`.

**Still inherited placeholders in the ISA backend:** the buffer SRD word3 and the
gfx11 `s_waitcnt` *layout*, exactly as in Python's `Gfx1250Backend`. The gfx1250
57-bit SRD is deferred; the waitcnt layout is unreachable because
`emits_legacy_s_waitcnt` is false. Both are faithful mirrors, not C++-side debt.
`s_buffer_prefetch_data` consumes a `buffer_rsrc` value and so carries the same
word3 placeholder; it is a hint, so a wrong word3 loses the prefetch rather
than the result. `isa_features/data_prefetch_verify.py` passes on a gfx1250
device with exact results, so `has_scalar_data_prefetch` and
`has_global_prefetch` are set for gfx1250. The run shows only that results are
unchanged; it does not show that a prefetch reached the cache.

**Workgroup clusters are device-verified through the Python runtime.** The five
`gpu.cluster_*` reads and `tile.cluster_barrier` lower identically in both
engines and `isa_features/cluster_ids_verify.py` pins their ISA. The
`cluster_dims` kernel attr lowers to `"amdgpu-cluster-dims"` in both engines and
reaches the code-object `.cluster_dims` metadata. On a gfx1250 device, both
functional checks pass through `Runtime.launch(..., cluster=)`: a plain launch
behaves as a 1x1x1 cluster (ids 0, max ids 0, `cluster_size` 1), and a 2x2x1
cluster launch reports the ids the host reference derives from the launch
shape. `has_cluster_launch` is set for gfx1250. Other limits:

- Only the Python `Runtime.launch` path has run on a device.
  `LaunchConfig.cluster` and the portable-IR plan's `cluster` are covered by
  host-side tests only. The hipDNN provider does not launch clustered kernels.
- The probe runs `cluster_barrier` and the kernel completes, but no check
  depends on its ordering.

- `hip_module.Runtime.launch` checks the cluster shape and grid divisibility,
  but not that the shape matches the kernel's `.cluster_dims`; only
  `KernelLauncher` and the portable-IR plan compare the two.
- No launch path checks uniform work-group size, LDS, or occupancy against the
  cluster; a cluster that cannot be co-scheduled is left to the driver.
- `lower_hip.py` ignores `cluster_dims`, so the HIP-source path cannot express a
  clustered kernel.
- The C JSON importer and recipe VM reject a malformed int-list kernel attr, an
  array under any tag other than `"l"`, and a `cluster_dims` without the `"l"`
  tag. Other non-array values under a list key (`agpr_alloc` as a string) keep
  their own tag, and the recipe VM still ignores non-int scalar kernel attrs.
- Only the combined `s.cluster.barrier` is exposed; split cluster arrive/wait on
  barrier id -3 is deferred, because only one wave per workgroup may signal it.

**Cluster multicast loads have no production user.** `tile.cluster_load`
(b32/b64/b128) and `tile.cluster_load_async_to_lds` (b8/b32/b64/b128) lower
identically in both engines, and `isa_features/multicast_verify.py` pins their
ISA. Its three functional runs (multicast groups of 1, 2, and 4 workgroups in a
4x1x1 cluster) pass on a gfx1250 device, which confirms the mask semantics and
the async-to-LDS delivery, so `has_multicast_load` is set for gfx1250. No
gfx1250 instance uses multicast yet. The ops check the mask type but not that
it is wave-uniform or that it selects only workgroups inside the launched
cluster; both are left to the caller.

**TDM covers rank 2 only.**
`IRBuilder.tdm_descriptor_2d` (C: `rocke_b_tdm_descriptor_2d`) packs rank-2
D# groups from a global pointer or an i64 global address (`global_addr_of`),
and `isa_features/tdm_verify.py` runs a real global -> LDS -> global round trip
with a padded row pitch, so `has_tdm` is set for gfx1250. The universal GEMM
loads A and B through it on gfx1250 (`TraitSpec.tdm`). `encode_tdm_padding`
(C: `rocke_encode_tdm_padding`) turns a row pad in bytes into the descriptor's
pad fields; the GEMM's `lds_k_pad` and the winograd GEMM's row skew both go
through it. Limits:

- Only rank 2 is covered. D# groups 2 to 4 are zero, so there is no higher
  rank, gather, or iteration.
- The multicast `workgroup_mask` is packed but never launched.
- LDS padding is one gap of up to 512 bytes after every power-of-two
  interval of 8 to 1024 bytes: the 3-bit `pad_interval` and 7-bit
  `pad_amount` fields cannot express other pads.

**The block-scaled GEMM prefetch flag is correctness-verified only.**
`BlockScaledGemmSpec(prefetch=True)` is the named user of the data-prefetch
ops. Its LLVM and flag-on/flag-off ISA are pinned by
`tests/core/test_gfx1250_prefetch_users.py` and
`isa_features/prefetch_users_verify.py`. On a gfx1250 device the flag-on
kernels match the reference and the flag-off kernels bit for bit on the
`wmma`, `wmma_scale`, and `wmma_scale16` paths, and `gemm/block_scaled_gemm_verify.py
--prefetch` passes every scale case. No run has measured the effect on
performance, so the flag stays opt-in rather than following
`has_scalar_data_prefetch`.

---

## 3. Helpers — buffer-view, epilogue staging dtypes, schedule assertion

**Subsystem:** `helpers/`

| File | What's missing | Why blocked / what unblocks it |
|---|---|---|
| `helpers/tensor_view.cpp` | The `ROCKE_ADDR_BUFFER` address-space path for `load_scalar` / `store_scalar` / `load_vec` / `store_vec` / `load_vec_at` / `store_vec_at` (6 sites). | Python's buffer branch needs `view.base` to *be* a `BufferResource` carrying `{rsrc, soffset, num_bytes}`; the shared `rocke_tensor_view_t` struct stores `base` as a bare `rocke_value_t*` with no `soffset` / `num_bytes` slots. A faithful port **requires adding buffer-resource fields to `rocke_tensor_view_t` in `include/rocke/helper_rocke.helpers.tensor_view.h`** — a header included by many TUs. The buffer builder prims already exist; only the view-struct plumbing is missing. **No producer in C scope builds a `ROCKE_ADDR_BUFFER` view through this shared path**, so the branch is unreachable dead code. *(See "Structural debt" — this is a flagged cross-TU header change, deliberately not made under the conservative byte-identity rule.)* |
| `helpers/epilogues.cpp` | `CShuffleEpilogue` with `out_dtype != f16` (bf16 / fp8e4m3 / bf8e5m2 staging element types). | Blocked on missing bf16/fp8 staging-store builder prims (bf16 `ds_write` + 1-byte `global_store_vN` fp8 stores) plus lds-view dtype plumbing. **Note:** in Python `out_dtype` is a declared field that `emit()` never reads — Python always emits f16. The C guard is strictly *more* conservative; byte-identity is unaffected because only the f16 default is ever passed. |
| `helpers/epilogues.cpp` | CShuffle publish routed via `StaticDistributedTensor` / `store_tile_cshuffle`. | **Code-organization gap with no IR effect:** the byte-identical publish IR is already emitted directly. The distribution machinery (`make_static_distributed_tensor` + `LoadStoreTraits` + `store_tile_cshuffle`) is not ported; routing through it would not change emitted IR. |
| `helpers/schedule.cpp` | `SchedulePolicy.assert_expected_ir(stats)` post-lowering assertion. | Host-side post-lowering check, not on the emission path. Blocked on the `LlvmIrStats` analysis surface (`rocke.analysis.ir`): the C engine has no ported IR-statistics type, so there is nothing to inspect. Signature documented for when it lands. |

---

## 4. Instances — GEMM / conv host-side and shared-validator gaps

**Subsystem:** `instances/common/` (GEMM + conv families)

All of these emit **no IR** (host-side enumerators / validators / reject text)
or are link-resolved-but-forward-declared; the byte-identity path is unaffected.

| File | What's missing | Why blocked / what unblocks it |
|---|---|---|
| `gemm_universal.cpp` | `all_dispatcher_configs()` host-side enumerator. | A streaming generator does not translate to a single C call; needs a callback-walker entry point added to the **public header `rocke/instance_gemm_universal.h`** (out of body-chunk edit scope). Emits no IR. |
| `gemm_epilogue.cpp` | Heterogeneous-dtype `_storage_dtype` `ValueError` text. | No public `_storage_dtype` validator exists in a shared header. Emit-path call sites only need the resolved IR type (dtypes already validated upstream by `ck_gemm_storage_dtype` in `gemm_spec.cpp`), so IR is byte-identical; only the heterogeneous-reject *message* is deferred until a shared validator lands. |
| `library/cpp/instances/common/deep_fused_conv_pool_value_types_and_spec.cpp` | Leading underlying-conv gate (`conv_spec=spec.conv_spec()`; `is_valid_conv_spec`) in `is_valid_spec`. | The per-family gate `rocke_implicit_gemm_conv_is_valid_spec` is public, but `spec.conv_spec()`'s only C port requires an `ir_builder_t*` for `kernel_name_join`; this validator is pure-compute with no builder. Needs a builder-free `conv_spec()` / validate path. |
| `library/cpp/instances/common/deep_fused_conv_pool_conv1_gemm_and_lds_staging.cpp` | `rocke_conv_apply_accumulator_epilogue` peer (called via a local extern-C forward decl). | The peer's `ConvAccumulatorEpilogue` struct in its private header collides with this TU's struct of the same name; needs the peer epilogue type exposed through a non-conflicting shared header. Currently **link-resolved (correct at runtime)**; forward-decl retained. |

---

## 5. Library attention — additive bias on the dense kernels (both arches mirrored)

**Subsystem:** `library/kernels/common/_attention_additive_bias.py`, the `attention_dense` family

The gfx950 unified tiled 2D and 3D split-KV kernels build additive bias in both
engines (`instance_attention_additive_bias_internal.h` mirrors
`_attention_additive_bias.py`), pinned by bias-on cases in
`rocke_ir_parity_harness.py` and the representative-IR goldens.

The gfx950 `attention_dense` grid body also takes `use_additive_bias` through
the same helper, in both engines: its C++ builder
(`library/cpp/instances/gfx950/attention_dense*.cpp`) is held byte-identical by
the bias-on configs of `library/tests/parity/attention_dense_gfx950_emit.{py,c}`.
Its five bias-on harness cases (`bias_sq512`,
`bias_catalog_tile_sq512`, `bias_ragged_bottom_right_sq500`,
`bias_lse_window_past_keys_sq512`, `bias_varlen_window_sq512`) are pinned in
the representative-IR golden; `bias_catalog_tile_sq512` is the tile and block
order the hipDNN catalog ships.
`library/tests/test_attention_ir_cpp_parity.py` lowers the same cases through the
C++ engine for byte-identity; it needs the `rocke_engine` binding, which the CI
lanes do not build, so run it locally with `ROCKE_CPP_STRICT=1`.

The gfx942 `attention_dense` kernel (default and persistent grids) also takes
`use_additive_bias` through the same helper, in both engines: its C++ builder
(`library/cpp/instances/gfx942/attention_dense*.cpp`) is held byte-identical by
the bias-on configs of `library/tests/parity/attention_dense_gfx942_emit.{py,c}`.
Its bias-on harness cases remain pinned in the representative-IR golden
(`attention_dense/gfx942/bias_*`).

Bias validation is not shared everywhere yet. The host checks of a bias launch
(`check_additive_bias_tensor`, `check_additive_bias_reach`) serve the unified
and dense runners, but the gfx1151 dispatch binding (`dispatch/attention/bindings.py`)
and the two hipDNN code paths that accept `attn_mask` (the shared dense matcher
`AttentionDenseNative.cpp`, enabled by both gfx942 and gfx950 dense packs, and
`Gfx1151WmmaAttentionNative.cpp`) keep their own copies of the layout rules, and
the two C++ copies already differ on a broadcast axis's stride and on bounding
bytes versus element indices. Both log the cause of each decline with the same
keys (`attn_mask`, `size_limit`). Merging them is a follow-up.

The RDNA WMMA kernels (gfx11 / gfx12) are not part of this gap: they build the
bias in their own body (`wmma_fmha_fwd_v2` and `wmma_fmha_decode`, spec field
`bias: "f32" | "q"`), on the dense, ragged and paged layouts; see
[RDNA additive bias](../instances/attention.md#rdna-additive-bias). The hipDNN
catalog that serves them has its own gaps, listed under
[RDNA hipDNN catalog gaps](../../../library/dispatch/attention/README.md#rdna-hipdnn-catalog-gaps).

---

## 6. gfx942 MLA prefill — Python-only kernel builder

**Subsystem:** `library/kernels/mla/`, `library/dispatch/mla/`

The gfx942 bf16 MLA prefill family has **no C++ twin** of its kernel builder,
spec, or dispatch selector; it is built and selected in Python only (unlike
gfx942 `attention_dense`, which now has a C++ spec and builder twin, §7).

**What is gated:** the C++ *lowerer* is family-agnostic, so its byte-identity
against the Python lowerer is checked on every MLA golden case at every
`GOLDEN_FLAVORS` flavor with `ROCKE_CPP_STRICT=1`
(`library/tests/test_attention_ir_cpp_parity.py::test_mla_prefill_ir_cpp_python_byte_identity`).
The Python IR itself is pinned by the MLA IR golden through `check_golden`
(`library/tests/test_mla_prefill_gfx942_golden.py`).

**What unblocks a C++ twin:** a decision to restore per-family C++ builder
mirrors; until then, keep emission changes gated by the two tests above.

---

## 7. Dense attention prefill on gfx942 (`attention_dense`) — C++ spec + builder mirrored (selector Python-only)

**Subsystem:** `library/kernels/common/attention_dense_spec.py`,
`library/kernels/common/attention_dense_decode.py`,
`library/kernels/gfx942/attention_dense.py`,
`library/dispatch/attention/`

Both gfx942 and gfx950 dense prefill kernels have C++ twins of their
architecture specs (`platform/cpp/instances/gfx942/attention_dense_spec.cpp`,
`platform/cpp/instances/gfx950/attention_dense_spec.cpp`, sharing
`platform/cpp/instances/common/attention_dense_spec.cpp`) and of their builders
(`library/cpp/instances/gfx942/attention_dense*.cpp`,
`library/cpp/instances/gfx950/attention_dense*.cpp`, sharing
`library/cpp/instances/common/attention_dense_{decode,output,paged,strides}.cpp`),
held byte-identical across all `LLVM_FLAVORS` by
`library/tests/parity/attention_dense_gfx942_emit.{py,c}` and
`library/tests/parity/attention_dense_gfx950_emit.{py,c}`. Neither arch has a
C++ dense selector yet.

| What's missing | Where |
|---|---|
| Opt-in gfx942 `qk_lookahead=True` C++ builder body | `library/cpp/instances/gfx942/attention_dense_body.cpp` (spec validation, LDS budget, and tuning tags are mirrored in `platform/cpp/instances/gfx942/attention_dense_spec.cpp`; the C++ builder refuses `qk_lookahead=True` with `NOT_YET_IMPLEMENTED`, guarded host-only by `rocke_gfx942_attention_dense_builder_host`, while the shared C++ lowerer gates its Python-built IR in `test_attention_ir_cpp_parity.py`) |
| A C selector / spec builder | `cpp/instances/common/attention_unified_selectors.cpp` covers the unified tiled path only; dense has no selector to mirror into |

**Why deferred (`qk_lookahead=True` C++ builder body):** the opt-in
`qk_lookahead=True` software-pipelined tile body landed on `develop` in parallel
with the gfx942 dense mirror (which covers the spec layer and every other gfx942
dense builder path, including `xcd_local` and fp8 KV). Python dispatch offers
`qk_lookahead` on `xcd_local`, so this builder gap is live until ported.

**What closes `qk_lookahead=True`:** the C++ builder emits the `_qkla` golden
cases byte-identically across all `LLVM_FLAVORS` and canonical IR (added as
`attention_dense_gfx942_emit.{py,c}` rows with `differential_config` remaps in
`attention_dense_gfx942_ir_sha256.json`), and the `NOT_YET_IMPLEMENTED` refusal
and its host/parity tests flip to byte identity.

**Owner (`qk_lookahead=True`):** rocKE attention kernel maintainers
(gfx942 `qk_lookahead` C++ builder follow-up).
**Scope recorded:** 2026-12-21.

**Why deferred (dense selector):** this change mirrors the dense specs and
builders (excluding the `qk_lookahead=True` body above), while the
request-to-candidate policy in `library/dispatch/attention/` remains Python-only.
The C++ unified selector is not a dense selector, and direct access to the native
builder does not supply request selection.

**What closes the dense selector:** a C++ dense request-to-spec selector wired to
the existing native builders, with Python/C++ decision parity and an enrolled
selector check.

**Owner (dense selector):** rocKE attention dispatch maintainers (dense-selector
follow-up).
**Scope recorded:** 2026-12-15. Selector sign-off requires the decision parity
check above; builder parity alone does not close this gap.

**Matched support-extension backlog:** gfx942 varlen and ragged partial tiles,
gfx942 bottom-right causal with a sliding window, bias with paging or KV splitting
on either architecture, gfx942 bias with the KDB/VPF pipeline, and forced CFVST on
D64 or paged KV are not implemented in either engine. Their `NOT_YET_IMPLEMENTED`
refusals are matched support limits, not missing C++ parity. Extending them requires
both builders and refusal/emitter coverage together; this mirror does not relax
their admission.

**Recorded `NOT_YET_IMPLEMENTED` scope clauses (`xcd_local` / `qk_lookahead`):**

- **`persist_decode="xcd_local"` on `gfx950`:** `PersistXcdLocal` is
  arch-neutral (same `{nqb, num_query_heads, gqa}` fast-division triple as
  `hq_minor_swz`, which gfx950 runs), but `Gfx950AttentionDenseSpec.supported_persist_decodes()`
  excludes it because it has not yet been validated or timed on gfx950.
  Unblocked by enabling it on gfx950 with gfx950 numeric, C++ spec-vector, and
  benchmark verification.
- **`qk_lookahead=True` `NOT_YET_IMPLEMENTED` backlog on `gfx942`:**
  `supports_attention_dense()` reserves `NOT_YET_IMPLEMENTED` only for the
  unimplemented scope shortcuts (`block_m=256` only, without LSE, paged KV, or
  `kv_segments > 1`). Hardware and algorithm invariants live in the single
  authoritative gate list at
  [`gfx942_dense_qk_lookahead_case_study.md#architecture-and-configuration-gating`](../../../library/builders/gfx942/attention/prefill/gfx942_dense_qk_lookahead_case_study.md#architecture-and-configuration-gating).

## 8. Tiling primitives — Python-only authoring layer

**Subsystem:** `python/rocke/helpers/tiling/` (the fragment verbs, `TileMma`, the MMA catalog
`traits/data/mma_traits.json` and the backend coverage record `traits/data/backend_coverage.json`)

The tiling package builds kernels in Python only: it has no C++ twin of its verbs, its MMA plan or
driver, and the C++ engine never reads the catalog or the coverage record.

**What is gated:** the kernels it builds are lowered by both engines. Its MMA and fragment tests
parametrize over `rocke.tests.engines.ENGINES` and lower each form the package emits with
`lower_with_engine`: the Python case runs in every lane, and the C++ case, which skips only where the
`rocke_engine` binding is not built, requires the same IR as the Python engine. They cover 8-bit
vector loads and LDS accesses, packed sub-byte words, tf32 held as i32, and one single-instruction
tile for every dense instruction the coverage record classes `issuable`, the family `TileMma`
drives (`tests/helpers/tiling/mma/test_mma_issuable_pairs.py`). The tensor_transforms tests lower
with `lower_with_both_engines`, which skips the whole case without the binding. The coverage record
itself is measured with the Python lowerer at one LLVM flavor.

**What unblocks a C++ twin:** a decision to port the authoring layer; until then, a new form the
package emits gets a lowering test parametrized over `ENGINES`.

---

## 9. gfx950 direct conv forward rowstream — Python-only kernel builder

`conv_direct_fwd_rowstream_mfma` (`library/kernels/common/`) has no C++
builder and no parity family, so the byte-identity gate does not cover it. It
is a WIP kernel of the gfx950 direct-conv AOT cache: no dispatcher list
registers it (`PYTHON_ONLY_DIRECT_VARIANTS`), so no packaged binary reaches the
C++ engine through it.

| What's missing | Where |
|---|---|
| A C builder and spec twin, with its validator (`fwd_rowstream_mfma_reason`) | `library/cpp/instances/common/` |
| Parity emitter and goldens | `library/tests/parity/` |

What unblocks it: a C++ mirror (its kernel, name, launch geometry and
validator), with parity configs, before it is registered in a dispatcher list.

---

## 10. 3-D Winograd convolution (`conv_winograd3d`) — Python-only kernel family

**Subsystem:** `library/kernels/conv/conv_winograd3d.py` (specs, validators and
kernel builders), `library/kernels/conv/conv_winograd3d_dropin.py` (the drop-in
call), `library/kernels/conv/conv_winograd3d_select.py` (the plan selector),
`library/dispatch/conv_routes.py` (the `winograd` and `padcopy_halo` routes)

The 3-D Winograd family (F(2x2,3x3) on y, x with a direct 3-tap z; bf16 NDHWC,
stride 1, 3x3x3 filter; fwd and dgrad) has **no C++ twin** of its specs,
validators, kernel builders or plan selector; it is built and selected in Python
only. `grep -r winograd3d library/cpp/` returns nothing. It has no parity
emitter pair under `library/tests/parity/` and no entry in the library golden, so
neither `run_diff` nor the golden check covers it.

**Who reaches it:** opt-in callers only. Default dispatch (`algorithm="auto"`),
the conv pin tables, the AOT jobs and the hipDNN provider never select it. The
route table `library/dispatch/conv_route_tables/gfx942_unet3d_bf16.json` routes
22 of its 60 `deterministic` cases to it (`winograd`: 10 fwd, 12 dgrad) and runs
its pad copy kernel in 4 more (`padcopy_halo`); a route table is read only when a
caller passes one to `dispatch/conv_routes.py`. The other callers are
`Winograd3dDropin`, `benchmarks/common/benchmark_winograd3d.py`,
`benchmarks/common/conv_route_check.py` and the tests.

| What's missing | Where |
|---|---|
| C twins of the specs and their validators: `Winograd3dSpec` (`is_valid_spec`), `WinogradYxSpec` (`is_valid_yx_spec`, `dropin_spec_error`), `WinogradXSpec`, and the auxiliary specs (`XToC8Spec` / `XToC8RangeSpec` / `XToC8LdsSpec`, `PadCopyKernelSpec`, `YxWeightTransformSpec` / `V2Spec` / `V3Spec`, `YxAuxSpec`, `KsReduceSpec`) | `library/cpp/include/rocke/` |
| C builders: `build_winograd_yx` and its LDS variants, `build_yx_aux`, `build_yx_frel_aux`, the weight transforms, `build_x_to_c8*`, `build_pad_copy`, `build_ks_reduce`, `build_winograd3d_fwd` | `library/cpp/instances/common/` |
| Binding entry points (`<family>_lower_llvm` / `_serialize_ir` / `_verify`) and the matching `lower_*` wrappers | `library/cpp/bindings/`, `library/kernels/conv/engine_bridge.py` |
| Parity coverage: `<family>_emit.{py,c}` pairs (one config per spec variant per arch; `run_diff` picks a pair up by name) and their library golden entries | `library/tests/parity/` |
| The plan selector (`select_winograd3d`, the `TUNED_PAD1` / `TUNED_PAD011` tables) | host-only; needed in C++ only once a C++ caller (the provider) selects Winograd |

**What is gated today:** the kernels are lowered by both engines through the
family-agnostic serialized-IR path (`rocke.core.backend.lower_kernel_via_backend`),
but nothing compares the two engines on them and no golden pins their IR. CPU:
`library/tests/test_conv_winograd3d.py` (validators, names, grids, selector,
route-table loading). GPU: `library/tests/test_conv_winograd3d_gpu.py` checks
every shipped route spec against a float32 torch `conv3d` / `conv_transpose3d`
reference, and
`library/tests/test_conv_routes_gpu.py` checks the `winograd` route against the
drop-in call and the reference.

**Why deferred:** the family is an opt-in prototype with no C++ caller; it is
reachable only from an explicit route table.

**What closes it:** the builder, spec and validator port above, its parity
emitters and golden entries. Required before the default dispatch, the AOT jobs
or the provider select a Winograd route.

**Sign-off:** pending.

---

## 11. Implicit-GEMM conv knobs the C++ binding refuses

**Subsystem:** `library/cpp/bindings/rocke_library_engine_conv.cpp`
(`conv_igemm_build_spec`, `conv_wgrad_build_spec`, `conv_dgrad_build_spec`),
`library/kernels/common/conv_implicit_gemm.py`,
`library/kernels/common/conv_implicit_gemm_dgrad.py`,
`library/kernels/common/conv_implicit_gemm_wgrad.py`

The C++ conv spec structs have no field for the spec values below. When a spec
dict sets one to a non-default value, the binding refuses it with a
`ValueError` that names the field (`refuse_unported_conv_field`,
`refuse_non_identity_acc_epilogue`) instead of building the knob-less kernel
under the spec's name. Nothing falls back: `engine_bridge.lower_conv_implicit_gemm`
raises under `backend="cpp"` (the default) and under `both`. A kernel that uses
one of them is built by the Python builder only; its IR is then lowered through
the family-agnostic serialized-IR path like any other kernel. The default value
of each knob builds the ported kernel, so every `run_diff` config and golden
entry of these families is unaffected.

| Spec value | Family | Why the C++ engine refuses it |
|---|---|---|
| `prefetch_regs`, `xh_dpp`, `a_direct`, `xh_subtile`, `pp_fetch_deep` (any non-default) | fwd (`ImplicitGemmConvSpec`) | K-loop variants added in Python only; `rocke_implicit_gemm_conv_spec_t` has no field for them |
| non-identity `acc_epilogue` | wgrad (`WgradConvSpec`) | the C++ wgrad spec has no fused accumulator epilogue |
| `lds_layout` (any explicit layout object) | wgrad, dgrad | the binding reads no dict form of an `LdsLayout` |

**Who reaches them:** the fwd K-loop knobs are swept by the opt-in AOT grid
(`library/kernels/conv/aot_jobs.py`, scoped by the `ROCKE_AOT_*` variables) and
by the conv benchmarks over that cache, and are rebuilt from a kernel label by
`rebuild_job_for_identity`. No kernel named by the conv pin or route tables uses
one of them. The wgrad and dgrad entries are spec fields that predate this
refusal; nothing in `library/` outside the tests sets them, and the AOT grid
does not sweep them, so only a caller that builds such a spec by hand reaches
them.

**What is gated today:** the refusals themselves
(`library/tests/test_conv_cpp_binding_knobs.py`,
`library/tests/test_conv_fwd_3d_lds_knobs.py::test_python_only_knobs_refused_by_cpp`);
the fwd knobs' validators, names and labels on CPU; their numerics on GPU
(`library/tests/test_conv_fwd_correctness.py`, `test_conv_fwd_3d_lds_knobs.py`).

**What closes it:** per knob, the field on the C++ spec struct, the emission in
the C++ builder, the binding read in place of the refusal, and a `run_diff`
parity config with the knob set (`library/tests/parity/conv_implicit_gemm*_emit.{py,c}`).

---

## Structural debt (not per-family gaps)

These are codebase-level risks worth tracking independently of any single
family's parity.

### Binding bulk — `rocke_engine.cpp`

The pybind/C-interface binding layer (`rocke_engine.cpp`) is a single large
translation unit that fans out across every kernel family. It is the integration
choke point: extending the C engine to a new family means another block in this
file. It compiles and is correct, but its size and breadth make it the highest
churn-and-merge-risk surface in the tree. Treat additions here with care and
prefer keeping per-family logic in the family TUs.

### Recursive CMake-glob risk

The build assembles `librocke_core.a` from a recursive glob of `src/`. This is
convenient but means: (a) a newly added `.cpp` is silently swept in (good for
velocity, bad for review visibility), and (b) a broken or half-merged TU
anywhere under `src/` breaks the whole archive link, with the failure attributed
to the archive rather than the offending file. Past staged merges have produced
exactly this symptom (unrelated `-Werror=format-truncation` / missing-member
errors blocking the archive). Consider an explicit source manifest, or at least
CI that compiles each TU independently, so breakage is localized to its file.

### Flagged cross-TU header change (deliberately deferred)

A faithful buffer-view port in `helpers/tensor_view.cpp` (gap #3) would require
adding buffer-resource fields `{rsrc, soffset, num_bytes}` to
`struct rocke_tensor_view_t` in
`include/rocke/helper_rocke.helpers.tensor_view.h`, which is included by many
TUs. This was intentionally **not** made under the conservative byte-identity
rule (the branch is unreachable dead code today). It is recorded here so the
header change is a conscious decision when a `ROCKE_ADDR_BUFFER` producer lands.

---

## 9. DSA top-k (`dsa_topk`) — Python-only builder, spec and dispatch

**Subsystem:** `library/kernels/common/dsa_topk.py`, `library/dispatch/dsa/`

The DSA top-k family has **no C++ twin** of its kernel builder, `TopkSpec`,
`is_valid_spec`, `TopkRequest`, the `DimRelation` or the candidate
registration. It is built and selected in Python only, following the gfx942
MLA prefill family (§6). The gap covers the spec and
dispatch halves as well as the builder.

**What is gated:** the C++ *lowerer* is family-agnostic, so its byte-identity
against the Python lowerer runs on every top-k golden case at every
`GOLDEN_FLAVORS` flavor under `ROCKE_CPP_STRICT=1`
(`library/tests/test_attention_ir_cpp_parity.py::test_dsa_topk_ir_cpp_python_byte_identity`).
The Python IR is pinned by the top-k golden through `check_golden`
(`library/tests/test_dsa_topk_golden.py`), whose tile table derives from
`topk_tile_space()` so a newly admitted tile has no recorded lowering until it
is re-recorded.

**What is NOT gated, and is follow-up work:**

1. **A C++ twin** of the builder, spec and dispatch, if per-family mirrors are
   restored.
2. **Indexer-side type discipline.** The reject-not-coerce rule holds across
   the top-k validators, both manifests' shape handling and the top-k dispatch
   request. The indexer's own `_validate_q_pos_base`, `_validate_offsets` and
   `IndexerRequest` coerce, so `'5'`, `1.9` and `True` are accepted there.
   `resolve_shape` is shared, so the indexer's launched dims are checked.

Until then, keep emission changes gated by the two tests above.

**Guard coverage.** A guard here needs a negative test that fails when the
guard is deleted, and a compound condition needs one per half: several guards
in this family were covered only on one side of an `or` and read as tested.
Deleting the guard and re-running the DSA tests is the check that the test is
real, and it is worth doing rather than assuming.

Three guards deliberately have no such test, each stated in place: the LDS
budget gate in `is_valid_spec`, which no admitted tile can breach and whose
unreachability is itself pinned by a test, `select`'s re-check of `admits`,
and the `isinstance` assertion in `_spec`. The last two are defensive, reached
only by a caller that bypasses the check in front of them.
The loop-headroom bound on `seqlen_k` and `k` must stay in
`validate_runtime_dims`, because only that function sees the launched dims.

---

## Verification commands

```bash
# Full fresh build (must succeed under -Werror)
cmake -S cpp -B /tmp/rocke_verify -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rocke_verify -j

# Byte-identity gate, both LLVM flavors (must be GREEN for all families)
ROCKE_LLVM_FLAVOR=llvm20 tools/check_byte_identity.py --build-root /tmp/rocke_verify
ROCKE_LLVM_FLAVOR=llvm22 tools/check_byte_identity.py --build-root /tmp/rocke_verify

# Random-spec differential fuzz (must be all IDENTICAL)
python3 tests/instances/differential/fuzz_diff.py --only gemm,elementwise,reduce \
    --cli /tmp/rocke_irart/ir_lower_cli
```
