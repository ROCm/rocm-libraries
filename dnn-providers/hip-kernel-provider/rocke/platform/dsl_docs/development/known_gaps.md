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

None of the gaps below are on the *valid-config emission path*, which is why the
gate is fully green, with one exception: the gfx942 dense prefill kernel (§7, its
additive bias included, §5) has a Python-only builder that *is* reachable from a
valid config — see §7 for why the gate stays green anyway. The MLA decode
builders (§10) are Python-only and reachable from a valid config too; their
lowered IR is gated by the golden and the C++ lowerer parity test. They
fall into three kinds:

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

## 5. Library attention — additive bias on the dense kernels (gfx942: Python engine only)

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

The gfx942 `attention_dense` kernel (default and persistent grids) takes
`use_additive_bias` through the same helper, in the Python engine only: the
gfx942 dense kernel has no C++ builder (§7), so its bias is part of that named
debt. Its bias-on harness cases are pinned in the same golden
(`attention_dense/gfx942/bias_*`), and the same parity test lowers their Python IR
through the C++ lowerer.

Bias validation is not shared everywhere yet. The host checks of a bias launch
(`check_additive_bias_tensor`, `check_additive_bias_reach`) serve the unified
and dense runners, but the gfx1151 dispatch binding (`dispatch/attention/bindings.py`)
and the two hipDNN code paths that accept `attn_mask` (the shared dense matcher
`AttentionDenseNative.cpp`, which only the gfx950 dense pack enables, and
`Gfx1151WmmaAttentionNative.cpp`) keep their own copies of the layout rules, and
the two C++ copies already differ on a broadcast axis's stride and on bounding
bytes versus element indices. Both log the cause of each decline with the same
keys (`attn_mask`, `size_limit`). Merging them is a follow-up. A gfx942 dense pack
needs no third copy: it turns the bias feature on in its arch descriptor.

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
spec, or dispatch selector; it is built and selected in Python only. This
follows the gfx942 `attention_dense` kernel, which also ships without a C++
builder mirror (§7).

**What is gated:** the C++ *lowerer* is family-agnostic, so its byte-identity
against the Python lowerer is checked on every MLA golden case at every
`GOLDEN_FLAVORS` flavor with `ROCKE_CPP_STRICT=1`
(`library/tests/test_attention_ir_cpp_parity.py::test_mla_prefill_ir_cpp_python_byte_identity`).
The Python IR itself is pinned by the MLA IR golden through `check_golden`
(`library/tests/test_mla_prefill_gfx942_golden.py`).

**What unblocks a C++ twin:** a decision to restore per-family C++ builder
mirrors; until then, keep emission changes gated by the two tests above.

---

## 7. Dense attention prefill on gfx942 (`attention_dense`) — Python-only kernel builder

**Subsystem:** `library/kernels/common/attention_dense_spec.py`,
`library/kernels/common/attention_dense_decode.py`,
`library/kernels/gfx942/attention_dense.py`,
`library/dispatch/attention/`

The gfx942 dense prefill kernel has **no C++ twin** of its builder or its arch
spec; it is built in Python only. The gfx950 one has both a C++ arch spec
(`platform/cpp/instances/gfx950/attention_dense_spec.cpp`,
`platform/cpp/include/rocke/instance_gfx950_attention_dense.h`) and a C++
builder (`library/cpp/instances/gfx950/attention_dense*.cpp`, the twelve stride
kernargs through `instance_attention_dense_strides.h`), held byte-identical by
`library/tests/parity/attention_dense_gfx950_emit.{py,c}`. Neither arch has a
C++ dense selector. The architecture-neutral base spec has a C twin
(`rocke_attention_dense_spec_t`,
`platform/cpp/include/rocke/instance_attention_dense_spec.h`).

| What's missing | Where |
|---|---|
| A C builder for the gfx942 `build_attention_dense` | `library/cpp/instances/gfx942/` |
| A C twin of `Gfx942AttentionDenseSpec`, including its Python-only gfx942 knobs (`lds_num_buffers`, `v_reg_prefetch`, `use_cfvst`, `causal_diag_split`, `qk_lookahead`, and the other gfx942-private codegen fields) and the `runtime_shape`, `fastdiv_divisors` and `runtime_kernarg_fields` properties | `rocke_attention_dense_spec_t` mirrors only the shared base `AttentionDenseSpec` (validation, decodes, kernel name, preflight) |
| A C selector / spec builder | `cpp/instances/common/attention_unified_selectors.cpp` covers the unified tiled path only; dense has no selector to mirror into |
| The gfx942 kernarg ABI (`attention_dense_signature`, `attention_dense_runtime_args`) | Python only; the hipDNN provider packs these kernargs from its own C++ pack, which restates the stride names and the host stride predicate (`AttentionDenseStrides.hpp`), both pinned to one vectors file (`platform/tests/golden/attention_dense_stride_vectors.json`) |

**What is gated:** the C++ *lowerer* is family-agnostic, so its byte-identity
against the Python lowerer is checked on every dense case with
`ROCKE_CPP_STRICT=1`, at the LLVM flavor the process selects (`ROCKE_LLVM_FLAVOR`;
run it once per flavor) — `attention_dense` is a member of `_FAMILIES` in
`library/tests/test_attention_ir_cpp_parity.py::test_attention_ir_cpp_python_byte_identity`,
which needs a built `rocke_engine` and skips without one.
The Python IR itself is pinned by
`platform/tests/golden/rocke_representative_ir_sha256/attention_dense.json`. So a change to the
dense kernel body cannot silently diverge the two engines even without a builder
twin.

**Why deferred:** the same owner decision as §6 — per-family C++ builder mirrors
are not currently maintained for the attention families that post-date the port,
and the C engine is under an open deprecation proposal.

**What closes it:** a decision to restore per-family C++ builder mirrors, or
retiring the C engine. Until then, keep dense emission changes gated by the
cross-engine parity test and the representative golden above.

**Sign-off:** rocKE attention maintainer, 2026-10-30.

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
MLA prefill family (§6) and `attention_dense` (§7). The gap covers the spec and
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

## 10. MLA decode (gfx942, gfx950) — Python-only kernel builders, spec, plan and dispatch

**Subsystem:** `library/kernels/mla/_mla_decode_common.py`,
`library/kernels/mla/mla_decode_merge.py`, `library/kernels/mla/mla_decode_gfx942.py`,
`library/kernels/mla/mla_decode_gfx950.py`, `library/dispatch/mla/decode.py`,
`library/builders/mla/mla_decode_runner.py`

The bf16 weight-absorbed MLA decode family (main kernels, merge kernel,
`MlaDecodeSpec`, the host plan and the decode dispatch candidates) has **no C++
twin**; it is built and selected in Python only, following the MLA prefill
family (§6).

**What is gated:** the C++ *lowerer* is family-agnostic, so its byte-identity
against the Python lowerer runs on every decode golden case at every
`GOLDEN_FLAVORS` flavor under `ROCKE_CPP_STRICT=1`
(`library/tests/test_attention_ir_cpp_parity.py::test_mla_decode_ir_cpp_python_byte_identity`).
The Python IR is pinned by the decode golden through `check_golden`
(`library/tests/test_mla_decode_golden.py`). The shared route arithmetic is
checked against its Python model on a device
(`library/tests/test_mla_decode_common_numeric.py`), and the whole launch
(plan, main kernel, merge) against the fp32 numpy reference
(`library/tests/test_mla_decode_runner_numeric.py`).

**What unblocks a C++ twin:** a decision to restore per-family C++ builder
mirrors; until then, keep emission changes gated by the two tests above.

**Numeric limits of the shipped specs:** the decode plan runs the main kernels with a
lazy-rescale threshold `lazy_tau` (`dispatch.mla.decode.ARCH_LAZY_TAU`): 32 on gfx942 for
both head counts, 16 on gfx950 at H = 64 and 32 at H = 128. The running maximum is only
re-based when it grows by more than 2^tau (log2 domain), so the unnormalised probabilities
are accumulated with up to 2^tau of headroom in fp32, times the tokens of a split (up to
2^15 here). That assumes the value rows stay below about 1e24 in magnitude at tau 32 (about
1e29 at tau 16) so the fp32 sums stay in range; typical bf16 activations are far inside it.
Inputs outside that range need `lazy_tau = 0` (the spec default; the spec admits at most
64). Every launch that merges stores bf16 partials (`partial_dtype`): one more bf16
rounding (relative 2^-9) of each split's normalised output, below the rounding of the bf16
output itself; a spec with `partial_dtype="f32"` stores exact partials.

**Admission contracts:**

- Dispatch admits `num_heads` of 64 and 128 only, the counts with a verified GPU layout;
  the kernels' specs are generic multiples of 16, and a caller that builds one by hand
  owns its verification.
- A decode request carries `num_kv_blocks` (the pool's row count) but no row stride, so
  request-level admission assumes dense 576-element rows. The real pool extent (gfx942
  addresses it with 32-bit buffer offsets) is checked by `dispatch.mla.decode.check_launch`,
  which the runner applies and any other launcher must apply with the real row stride, the
  `sm_scale` and the row count.
- The gfx942 layout with 32 heads per wave (the plan's choice for H = 128 with many rows)
  pins its accumulator in AGPRs, which needs a backend that honours `agpr_alloc` (LLVM 22
  or newer): the arch builder refuses it with an older loaded compiler, so every compile
  path (the runner, the dispatch candidate's `build`) refuses. Admission itself does not
  depend on the compiler.
- The gfx950 builder refuses the layouts that spill registers to scratch.
- The shape files under `benchmarks/<arch>/attention/decode/` load through
  `benchmarks/common/mla_shapes.py` (`load_mla_shapes`); the repository has no timing
  runner for them yet.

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
