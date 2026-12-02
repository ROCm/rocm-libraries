# Design: `rocke/tiling` as a Multi-Arch, Multi-Dtype Tiling Substrate

| | |
|---|---|
| **Status** | Proposed |
| **Scope** | `platform/python/rocke/tiling` (today `platform/python/rocke/helpers/tiling`) |
| **Relates to** | [`multi_arch_kernel_organization_rfc.md`](multi_arch_kernel_organization_rfc.md), [`multi_arch_data_layout.md`](multi_arch_data_layout.md), [`coordinate_address_planning.md`](coordinate_address_planning.md) |
| **Evidence** | The gfx950 f16, gfx950 f8, and gfx942 f16/f8 GEMM kernels in `helpers/tiling/kernels/` |

---

## 0. Summary

The GEMM kernels for gfx950 and gfx942 look very different. Most of the
differences fall on six axes. The tiling layer must give each axis a
first-class abstraction. Arch branches in kernel code do not solve the problem.

Today every high-performance tiling kernel uses `TileMma` only to resolve the
intrinsic. The rest of each kernel is hand-written IR. This design makes those
kernels compositions of public tiling primitives with no loss of performance.

The multi-arch RFC defines the code organization (layers, directories, lint
rules). This design defines what the tiling layer must provide. It supplies
the content of the RFC's layer 2 ("atoms").

---

## 1. Where the kernels differ

| Concern | gfx950 f16 | gfx950 f8 | gfx942 f16 / f8 |
|---|---|---|---|
| MMA atom | 16x16x32 | 16x16x128 | 16x16x16 / 16x16x32 (fnuz) |
| MMA atoms fed by one `ds_read_b128` | 1 | 1/2 (two reads, `vec_concat`) | 2 (same K permutation on A and B) |
| Global to LDS | async DMA, 16 B per lane | same as f16 ("f16 view") | 4 B async only, so stage through VGPRs with `depth` prefetch |
| LDS organization | 2 or 3 stages, 160 KB capacity | same | 1 buffer, 2 barriers per trip, 64 KB, scratch rows for partial passes |
| Swizzle | `chunk ^ (row % 8)` or `block ^ (((row >> 2) & 1) * 2)` | same as f16 | `ch ^ ((r >> 1) & 3)` |
| Schedule | `dma_waves`, `s_setprio`, stage rotation | same | phases A/B1/B2, `ld_span`, `sched_barrier(0)` fences |
| Epilogue | `permlane32_swap` wide store | same | LDS-staged transpose, then 16 B stores |
| Tile order | `group_m` and XCD remap | same | same, plus non-power-of-two tiles |

The six axes:

1. **MMA atom selection.** `TileMma` covers it.
2. **The bridge between byte movement and compute (K-pack).** Missing.
3. **Global-to-LDS movement.** Missing.
4. **LDS layout and swizzle.** Only a verb flag (`load_fragment(lds_swizzle=...)`).
5. **Pipeline and schedule.** Missing. `TilePipeline` is "planned".
6. **Epilogue.** Missing.

Tile order and tuning need parameters, not new abstractions.

---

## 2. Two core facts

### 2.1 Movement is in bytes; compute is in elements

The f8 "f16 view" works because the path global → LDS → registers depends only
on bytes. The dtype matters in two places only:

- the packing of MMA operands;
- the conversion in the epilogue.

Rules:

- **R-B1.** Memory-side descriptors work in bytes. `TensorDesc` gets
  `reinterpret(dtype)`, which rescales the lengths by the byte ratio.
- **R-B2.** The dtype enters only operand packing and the epilogue. An f8
  variant needs no dedicated kernel and no "f16 view".

### 2.2 A K permutation is a legal degree of freedom

All three kernel families use the same identity. The dot product does not
change when A and B use the same permutation of K.

- gfx942 f16: one 16 B read feeds two 8 B MMA atoms.
- gfx950 f8: two 16 B reads join into one 32 B MMA atom.
- gfx950 f16: one read feeds one MMA atom.

Each case is one **K-pack transform**. Its inputs are the read width W, the
MMA atom bytes per lane A, and a K permutation. The ratio W / A is 2, 1, or 1/2.

`mma_pair_k_aligned` already checks that A and B agree on K. Extend it to check
that A and B use the same K permutation. The K-pack transform then becomes a
public, gate-checked transform. It is no longer a technique hidden inside a
kernel.

---

## 3. Target layers

```text
L0  Hardware facts   ArchTarget (+ new bits) + DeviceProfile (CU count, XCD count) + mma_traits.json
L1  Layout algebra   TileDesc / TensorDesc (graph-backed, with swizzle, byte views) / K-pack + gate
L2  Address emit     uniform + lane + constant split from tensor_transforms; lane part hoisted
L3  Movers           G2L: async_lds{width} | reg_staged{depth}
                     L2R: ds_read{width, swizzle}  (later: ds_read_tr)
                     R2G: direct | permlane_wide | lds_staged
                     each declares supported(target, spec) and resources(VGPR, LDS, counters)
L4  Pipeline         TilePipeline: slots, op groups, placement, barriers, fences,
                     waitcnt derivation, prologue/drain generation
L5  Pipelines        GEMM = L3 movers + L4 pipeline (moves to kernels/gemm per the RFC)
L6  Tuning           one table per arch + a shared CU-utilization model
```

### 3.1 L0: hardware facts

Separate ISA facts from device facts.

- **ISA facts to add to `ArchTarget`:**
  - `ds_read_b128` lane groups (the lanes that one `ds_read_b128` phase serves);
  - the LDS bank model (bank count, bank width);
  - `has_permlane32_swap`.
- **ISA facts that exist:** `async_lds_max_dwords`, `buffer_load_max_dwords`,
  `lds_capacity_bytes`, `wave_size`, `vmcnt_bits`.
- **Device facts.** The CU count and the XCD count belong to the device, not
  the ISA. Two devices with the same gfx target can have different CU counts.
  `ArchTarget` has no such fields today. The kernels hard-code `xcds=8`, and
  the gfx942 selector hard-codes the CU count. Put these values in a separate
  `DeviceProfile`. Only tuning and tile order read it. Dispatch passes the
  `DeviceProfile` to the builder as an argument. The builder never queries the
  device and the argument has no default value.

### 3.2 L1: layout algebra

- **Swizzle in the descriptor.** `TensorDesc` holds only `lengths` and
  `strides`, so it cannot express an XOR swizzle. Back `TensorDesc` with a
  `tensor_transforms` coordinate graph. `tensor_transforms` already has
  `TransformType.XOR`. A strided layout is the special case. Keep the signature
  of `make_tensor_desc(lengths, strides, dtype)`.
- **Swizzle derivation.** The three swizzle formulas in §1 follow from three
  inputs: the row bytes, the read width, and the lane groups. Derive the XOR
  mask from these inputs. Verify it with the existing analysis in
  `lds_conflict.py`.
- **Remove `lds_swizzle=`.** The descriptor carries the swizzle. The verbs
  read it.
- **K-pack transform.** Add it as described in §2.2, with the extended gate.

### 3.3 L2: address emit

`tensor_transforms` already splits an address into `UniformTerm` and
`ElementAddress`. The hand-written `_swizzled_lds_reader` gets its performance
from the same split. It emits the lane part once and adds a compile-time
constant per register run.

Make `load_fragment`, `lds_read`, and `lds_store` use this split. This change
does two things:

- It merges the two address-generation paths into one.
- It removes the extra VALU cost of the current verbs.

### 3.4 L3: movers return op groups

A mover returns **op groups with dependencies**. It does not emit IR in call
order. L4 needs this rule.

The gfx942 gains came from op placement:

- `ld_span` spreads the global loads between MFMAs;
- `dsw_at` and `split` place the `ds_write` ops;
- `sched_barrier(0)` fences stop LLVM from moving the groups.

When a primitive emits in call order, the author must hand-write the schedule.

Each mover declares:

- **`supported(target, spec)`**: returns a `Support` with a reason. It reads
  feature bits only.
- **`resources(target, spec)`**: VGPRs, LDS bytes, and wait-counter use. The
  builder checks the total before it builds IR.

### 3.5 L4: `TilePipeline`

`TilePipeline` must express:

- **Slots.** The LDS stage count and the register prefetch `depth`.
- **Per-trip op streams.** The MFMA stream, the memory op groups, and their
  dependencies.
- **Placement policy.** Spread an op group across a fraction of the MFMA
  stream. `ld_span`, `dsw_at`, and `split` are parameters of this policy.
- **Barrier points.** The gfx942 B1/B2 barriers and the gfx950 stage rotation
  use one description.
- **Generated code.** `sched_barrier(0)` fences, `s_waitcnt` derived from
  dependencies, the producer-wave mask (`dma_waves`), and `s_setprio`.
- **Prologue and drain.** Derive both from the steady state. The prologue must
  issue `stages - 1` slabs even when K has fewer slabs. The derivation makes
  this rule structural.

### 3.6 L5: pipelines

The RFC rule applies: fork a pipeline only when the loop structure differs.
GEMM likely needs two pipelines:

- multi-stage async (the gfx950 form);
- single-buffer, split-phase (the gfx942 K64 form).

If L4 can describe both loops as data, one pipeline is enough. Decide after P4
measures it. Do not assume either answer.

---

## 4. Migration plan

Every phase uses one acceptance method. Re-express the baseline kernels with
the new primitives. Compare the hot-loop ISA statistics and the throughput.

- **Baseline kernels:** gfx950 f16 DMA, gfx950 f8, gfx942 K32, gfx942 K64.
- **ISA statistics:** counts of MFMA, DS, VMEM, and VALU instructions in the
  loop body, and their order.

| Phase | Work | Exit test |
|---|---|---|
| **P0 Baseline** | Commit the gfx942 kernel. Store hsaco, ISA, and throughput CSV for 4 kernels × 5 shapes. Write a hot-loop ISA statistics tool. | The tool reproduces the statistics of the 4 kernels. |
| **P1 Facts** | Add the §3.1 bits and `DeviceProfile`. Remove `arch="gfx9xx"` defaults in tiling. Check the LDS budget before IR construction. | An over-budget gfx942 config raises a readable Python error, not a COMGR `status=1`. |
| **P2 Layout and address** | Byte views, K-pack and its gate, swizzle in the descriptor and its derivation, the L2 address split. | Public-API versions of `_swizzled_lds_reader` and the gfx942 read path. VALU count is not more than the hand-written code. |
| **P3 Movers** | G2L, L2R, and R2G movers with `supported()` and `resources()`. | gfx942 selects `reg_staged`. gfx950 selects `async_lds`. Both are bit-exact. |
| **P4 `TilePipeline`** | All of §3.5. | Re-express gfx942 K64 (the most complex schedule). Throughput within ±2%. |
| **P5 Pipelines and tuning** | Move to `kernels/gemm` per the RFC. Convert `select_config*` to per-arch tables plus the shared CU model. | The pipelines generate all 4 baseline kernels. Delete the old files. |
| **P6 Extension proof** | Add bf16 (tuning tables only). Then add one WMMA wave32 target. | bf16 changes no pipeline. WMMA adds movers or a pipeline and changes nothing in L1 or L2. |

P4 has the highest risk. P2 and P3 come first because they remove most
hand-written index math on their own. If P4 cannot describe both loops as data,
fall back to two pipelines with shared movers. That result still satisfies the
RFC.

---

## 5. Design rules

- **D1.** Every arch difference traces to a hardware-fact bit or a tuning-table
  entry. Kernel code contains no `if arch == ...`.
- **D2.** Every abstraction has a zero-cost test. The test compares ISA
  statistics with the hand-written code. Bit-exact output alone is not enough.
- **D3.** Gates enforce correctness before IR construction: K-pack permutation,
  LDS budget, prologue depth, and scratch rows for partial passes.
- **D4.** Movers produce op groups. The pipeline decides their position.
- **D5.** No automatic search. Placement parameters are explicit.
  `dispatch/tuning` owns the search.

---

## 6. Relation to other documents

- **`multi_arch_kernel_organization_rfc.md`.** The tiling layer moves from
  `helpers/tiling/` to the top-level package `rocke/tiling/` (RFC §4.1).
  The movers in this design depend on the tiling types (`TileDesc`,
  `TensorDesc`, the pipeline), so they live in the same package:
  `rocke/tiling/atoms/` (L3), `rocke/tiling/pipeline/` (L4),
  `rocke/tiling/layout/` and `rocke/tiling/address/` (L1, L2).
  `rocke/tiling/` imports only `rocke.core` (RFC rule R8).
  `helpers/` is not a home for new atoms.
- **`coordinate_address_planning.md`.** L2 is the tiling consumer of that
  planning layer.
- **Encoding.** Tiling uses its own `WarpDistributionEncoding`
  (`tiling/encoding.py`). It has the same six fields as
  `helpers/distribution.py::TileDistributionEncoding`. Tiling does not import
  `helpers/distribution.py`. The other families keep using that module.

---

## 7. Open questions

1. Does one pipeline cover both GEMM loop forms (§3.6)? P4 answers this.
2. Which dispatch layer builds the `DeviceProfile`? P1 must name it.
3. Does the K-pack gate need a separate permutation check for the scale operands
   of MX formats?
