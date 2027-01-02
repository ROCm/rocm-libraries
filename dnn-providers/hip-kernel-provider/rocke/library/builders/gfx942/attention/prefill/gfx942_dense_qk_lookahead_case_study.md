# gfx942 bf16 D128 causal prefill: QK lookahead and the `xcd_local` decode

> **Doc map:** Entry point: [prefill README](README.md) (gfx942 dense prefill
> status, scope, and lever index). Sibling
> [CFVST / KDB / VPF case study](gfx942_dense_cfvst_kdb_vprefetch_case_study.md)
> owns those opt-ins and their pre-CFVST Step-0 sweep;
> [thread-block mapping case study](../../../../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md)
> owns the XCD round-robin dispatch model and shared block orders;
> [`library/dispatch/AGENTS.md`](../../../../dispatch/AGENTS.md) owns dispatcher
> routing and tuning-id contracts;
> [`known_gaps.md`](../../../../../platform/dsl_docs/development/known_gaps.md)
> §7 owns the C++ parity gap and `NOT_YET_IMPLEMENTED` backlog. This document is
> the single owner for `qk_lookahead` and `xcd_local` design, decode semantics,
> authoritative eligibility/gate list, post-KDB/VPF Step-0 sweep, and benchmarks.

This case study covers two opt-in levers added to the gfx942 dense prefill
kernel for bf16 D128 causal attention on the persistent grid:

- `qk_lookahead=True` turns on several changes to the tile body together. It
  double-buffers V^T as well as K, pipelines the tile loop one tile deep,
  interleaves MFMA with VALU work, swizzles K in LDS instead of padding it, and
  stages Q and O through LDS. Sections 1a–1h describe each part.
- `persist_decode="xcd_local"`, a persistent decode (accepted only on gfx942) that is causal workload and L2/XCD layout aware.

Both are off by default. No shipped default or candidate changes. `qk_lookahead` builds on K LDS double buffering and V register prefetch
from the [CFVST / KDB / VPF case study](gfx942_dense_cfvst_kdb_vprefetch_case_study.md),
and needs both on. The kernel accepts it on every gfx942 persistent decode;
dispatch offers it only on `xcd_local`, the measured configuration.
`xcd_local` is legal on its own.

Measured scope: gfx942 (304 CUs), BF16, D128, causal prefill, Hq 32, Hkv 8 and
16, B 1 and 16, S 1024 to 16384. The `qk_lookahead` pin is compared with the
`gfx942_dense` candidate's default spec and with AITER's asm FMHA v3 forward
at two bf16 output rounding modes: AITER RTNA (its default `how_v3_bf16_cvt`,
round to nearest, ties away from zero) and AITER RTNE (`how_v3_bf16_cvt=0`, round
to nearest, ties to even, the rounding both rocKE arms use). The parts of
`qk_lookahead` were measured only together, so every result applies to the whole
flag, not to any one part.

## Step-0 Lever Sweep

Compared with the sibling
[CFVST / KDB / VPF case study](gfx942_dense_cfvst_kdb_vprefetch_case_study.md#step-0-lever-sweep)
Step-0 sweep — which ran on an earlier `develop` tree
(`ceeae550e7aa95b291aff5cb75ec4d626a072bf3`) before BF16 D128 CFVST and KDB/VPF
existed, sweeping 12 knobs with a bounded multi-stage search and non-CFVST
winners (e.g. `1.10141×` at `B=1, S=4096, Hkv=8`) — this sweep runs on a later
`develop` tree (`457ccc7551db4f341f16098f9a1dabcd47ed3b68`) after CFVST became
the BF16 D128 default and KDB/VPF landed, sweeping 18 knobs (adding `use_cfvst`,
`use_v_swizzle`, `v_row_pad`, `lds_num_buffers`, `v_reg_prefetch`, and
`persist_decode`) via iterated block coordinate descent (giving `1.140×` at
`B=1, S=4096, Hkv=8` with KDB + VPF + CFVST). Every "Step-0 winner" column in
this document refers to this 18-knob sweep's winners, not the sibling
document's earlier 12-knob non-CFVST winners. Values swept and the stage each
knob is searched in are listed below.

#### Configuration

| Parameter | Value |
|---|---|
| GPU | (`gfx942`, 304 CUs) |
| Repository / branch | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries), `develop` at `457ccc7551db4f341f16098f9a1dabcd47ed3b68` (all six hashes below match `develop` from `457ccc7551db4f341f16098f9a1dabcd47ed3b68` through `a0ba4ebe5c8cb7c505a7e5812b8acae795ac2423`, before the `develop` commit that changed those sources) |
| Kernel source SHA-256 (`kernels/gfx942/attention_dense.py`) | `f61d8fa69be01f9e9b07e2a5ed88c45b528d7e9bf87ae0e35ac1cdf3cfb76afb` |
| Spec SHA-256 (`kernels/common/attention_dense_spec.py`) | `390a0ca4ff20c265c27d84b91b4a7a813bd80a7a2499d21792ddb7e9e48ddf41` |
| Decode SHA-256 (`kernels/common/attention_dense_decode.py`) | `432c6233056d5d71f020dfd3476965973c2107ba455268d34dcf16c606b92fdb` |
| Dispatch SHA-256 (`dispatch/attention/dense_rules.py`) | `72d44b128716fbca9a36ab3aa239b314d5970d6523470273dd7536a3218322a2` |
| Dispatch SHA-256 (`dispatch/attention/axes.py`) | `1288149acc96be88d97e17e6934c0697484ac90a66c399d0db4aabde75b39160` |
| Dispatch SHA-256 (`dispatch/attention/gfx942_dense.py`) | `aac4773bcc731d9acb2eb727ca16affa38cb4882f3a29b906a6bf97c4b7e38e3` |
| Candidate swept | `gfx942_dense_persist_aot` (`spec_id`; persistent grid at 304 CTAs, one KV segment, explicit `persist_decode`) |
| Baseline | `gfx942_dense` with no knobs (`tuning_id="auto"`), the production dispatch default |
| Data type | **BF16** |
| Head dimension (`D`) | **128** |
| Sequence length (`Sq = Skv = S`) | **1024, 2048, 4096, 8192, 16384** |
| Batch size (`B`) | **1, 16** |
| Query heads (`Hq`) | **32** |
| KV heads (`Hkv`) | **8, 16** |
| Attention | Dense, causal prefill (bottom-right diagonal, `mask_type=2`) |
| LLVM flavor | `llvm23`, Python lowerer |

At `Sq = Skv`, the bottom-right (`mask_type=2`) and top-left causal diagonals
coincide, so the Step-0 sweep and the top-left `qk_lookahead` scope below test
the same causal mask on all measured shapes. Nine `(B, S, Hkv)` workloads were
swept independently (table below); three were skipped.

#### Lever inventory and exclusions

| Lever | Swept? | Group | Values swept | Reason if excluded |
|---|---|---|---|---|
| `block_m` | **Yes** | T | 256, 128 | — |
| `block_n` | **Yes** | T | 64, 32 | — |
| `waves_per_eu` | **Yes** | T | 1, 2, 3 | — |
| `lds_num_buffers` (K LDS double buffering) | **Yes** | L | 1, 2 | — |
| `lds_row_pad` | **Yes** | L | 0, 4, 8, 12, 16, 24, 32 | — |
| `v_reg_prefetch` (V register prefetch) | **Yes** | L | off, on | — |
| `use_cfvst` | **Yes** | L | policy (on), off | — |
| `use_v_swizzle` | **Yes** | L | policy, off | — |
| `v_row_pad` | **Yes** | L | policy, 8, 16, 32, 64 | — |
| `iglp` / `iglp_mode` | **Yes** | S1 | off, on mode 0, on mode 1 | — |
| `pv_sched_fence_mask` | **Yes** | S1 | policy, 0, 0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x108, 0x200, 0x400 | — |
| `pv_priority` | **Yes** | SWE | 0, 1, 2, 3 | — |
| `pv_loop_order` | **Yes** | SWE | d_major, k_major | — |
| `use_exp2_fast` | **Yes** | SWE | policy, off | — |
| `persist_decode` | **Yes** | SWE | bt_hkv_minor, qb_major, hkv_major, hq_minor_swz | — |
| `causal_diag_split` | **Yes** | SWE | off, on | — |
| `o_store_width` | **Yes** | SWE | 4, 2, 1 | — |
| `persistent` | No | — | — | Fixed on by the swept candidate. |
| `num_persistent` | No | — | — | Fixed at 304 by the swept candidate (scoped out of its knob space). |
| `kv_segments` | No | — | — | Fixed at 1 by the swept candidate. |
| `nonpersist_decode` | No | — | — | Not read by the persistent body. |
| `interleave` | No | — | — | Not in the swept candidate's knob space for these requests. |
| `lds_k_group_pad` | No | — | — | D64 only; D128 uses `lds_row_pad`. |
| `window_wave_skip` | No | — | — | Sliding-window requests only. |
| `lazy_rescale` | No | — | — | Untunable on gfx942 (the kernel body does not read it). |
| `emit_lse` | No | — | — | Changes the output contract (adds an LSE output). |
| `qk_lookahead` | No | — | — | Added by this change; not on `develop`. |

**Count: 18 swept** (17 knobs + `waves_per_eu`). Combinations the knob space refuses (for example `lds_num_buffers=2`
or `v_reg_prefetch=True` outside `block_n=64` CFVST, K + V LDS over capacity, or `use_v_swizzle` with a V row that is
not a power of two ≥ 64) are recorded as refused and not timed.

#### Grouping the 18 swept knobs

| Group | Purpose | Knobs | Combinations |
|---|---|---|---|
| **T — Tile / occupancy** (outer loop) | Tile shape and waves per SIMD | `block_m`, `block_n`, `waves_per_eu` | 2 × 2 × 3 = 12 |
| **L — LDS layout** | K and V LDS buffering, layout and V prefetch | `lds_num_buffers`, `lds_row_pad`, `v_reg_prefetch`, `use_cfvst`, `use_v_swizzle`, `v_row_pad` | 2 × 7 × 2 × (1 + 2 × 5) = 308 |
| **S1 — Schedule shape** | IGLP or explicit PV fences | `iglp`, `iglp_mode`, `pv_sched_fence_mask` | 42 |
| **SWE — PV loop, work order, epilogue** | Searched jointly | `pv_priority`, `pv_loop_order`, `use_exp2_fast`, `persist_decode`, `causal_diag_split`, `o_store_width` | 384 |

In group **L**, `use_cfvst=off` keeps `use_v_swizzle` and `v_row_pad` at policy
(1 combination), while `use_cfvst=policy` crosses their 2 × 5 values (see
`block_L()` in `dense_step0_lever_sweep.py`).

#### Staged sweep methodology

The sweep is
[`benchmarks/gfx942/attention/prefill/dense_step0_lever_sweep.py`](../../../../benchmarks/gfx942/attention/prefill/dense_step0_lever_sweep.py).
Its subcommands run in order per workload: `staged` (stage 1, the search below), `ok` (the stage-1 rows that
ran, passed the FP32 check and were fully timed), `stage2` (the re-time), then `table` / `update` (the table
below). The commands are under Reproduce, in [Shape-by-shape kernel identity](#shape-by-shape-kernel-identity).

For each workload and each T value, an exhaustive block coordinate descent:

| Stage | Procedure |
|---|---|
| **Start** | Time the default inner configuration and a warm-start seed (the best inner configuration of the previously swept workload); start from the faster. |
| **L** | Time every combination of L, with S1 and SWE at the current best. |
| **S1** | Time every combination of S1, with L (just updated) and SWE at the current best. |
| **SWE** | Time every combination of SWE, with L and S1 at the current best. |
| **Repeat** | Repeat L → S1 → SWE until a full pass changes nothing (at most 4 passes). |
| **Stage 2** | Re-time the workload's 8 fastest distinct configurations (across all T) together with the baseline. |

Exceptions: B=1 S=4096 (both Hkv) and the first two T values of B=1 S=8192 Hkv=16 ran without the warm start and
without the early stop (see Reproduce).

No combination inside a block is pruned; each block is searched again with the other blocks at their current best,
so a value that only helps in combination with another block's value is found.

Every configuration is resolved through dispatch (`spec_id` + `tuning_knobs`), host-validated (build, verify, lower)
and compiled ahead of timing, then checked against an FP32 causal reference (`max|err| ≤ 0.03`; the reference of
`attention_combo_sweep`) before it is timed. A configuration already timed under the same T value (same `spec_hash`)
reuses its result instead of being timed again.

| | Stage 1 (screen) | Stage 2 (re-time) |
|---|---|---|
| Timer | `rocke.runtime.time_launches` (HIP events, no host sync inside the timed loop) | same |
| Launch path | dispatch binding (`bind_torch(...).launch()`); for B1 S1024, the dense runner's own `KernelLauncher` with arguments packed once | same |
| Per sample | 3 batches × (5 warm-up + 20 timed launches); 5 timed launches for B1 S16384 (10 of 12 T values) and B16 | 15 warm-up + 50 timed launches |
| Statistic | first batch dropped, median of the rest | 30 interleaved rounds per run (order reversed every round, rotated between runs), median per run, median of 3 runs |
| Early stop | a configuration whose first batch is > 1.2× the block's best so far keeps that batch only | none |
| Correctness | FP32 check before timing | FP32 check before timing; each arm's `spec_hash` re-checked by replaying its pin |

This is an **exhaustive search within each block, iterated to a fixed point**; it is not an exhaustive Cartesian
product of all 18 knobs.

#### Production dispatch default vs winning kernels

Stage-2 results: the winner and the baseline were timed in the same interleaved run. Speedup = baseline median /
winner median; the paired range is the min–max of baseline / winner over the three runs. Every arm passed the FP32
check (`max|err|` 1.3e-3 to 2.1e-3 across workloads; winner and baseline equal at each workload).

| B | S | Hkv | Winner vs baseline (%) | Latency reduction (%) | Winner vs baseline (×, range) | Baseline kernel | Winning kernel |
|---:|---:|---:|---:|---:|---|---|---|
| 1 | 1024 | 8 | **+27.6%** | 21.6% | 1.276× (1.274–1.278) | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe3_kdb1_vpf1_krowpad4_iglp1_prio2_dsplit` |
| 1 | 1024 | 16 | **+26.7%** | 21.1% | 1.267× (1.263–1.267) | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2_kdb1_vpf1_krowpad12_iglp1_prio1_dsplit` |
| 1 | 2048 | 8 | **+18.2%** | 15.4% | 1.182× (1.176–1.183) | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe1_kdb1_vpf1_krowpad4_vrowpad8_vswz0_pvkmaj_dsplit` |
| 1 | 2048 | 16 | **+16.3%** | 14.0% | 1.163× (1.160–1.163) | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_hqminswz_gfx942_wpe2_kdb1_vpf1_iglp1_dsplit` |
| 1 | 4096 | 8 | **+14.0%** | 12.3% | 1.140× (1.136–1.140) | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe1_kdb1_vpf1_krowpad12_pvkmaj_fence2_dsplit` |
| 1 | 4096 | 16 | **+14.0%** | 12.3% | 1.140× (1.137–1.140) | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe3_kdb1_vpf1_krowpad12_pvkmaj_fence2_dsplit` |
| 1 | 8192 | 16 | **+14.4%** | 12.6% | 1.144× (1.144–1.147) | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe3_kdb1_vpf1_krowpad4_pvkmaj_fence1_dsplit` |
| 1 | 16384 | 8 | **+13.5%** | 11.9% | 1.135× (1.134–1.136) | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_hqminswz_gfx942_wpe2_kdb1_vpf1_krowpad4_fence1_dsplit` |
| 16 | 4096 | 16 | **+17.9%** | 15.2% | 1.179× (1.179–1.180) | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_gfx942_wpe2` | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_hkvmaj_gfx942_wpe2_kdb1_vpf1_krowpad12_fence2_dsplit` |

Skipped due to compute constraints: B=1 S=8192 Hkv=8, B=16 S=4096 Hkv=8 and B=16 S=8192 Hkv=8. They have no
Step-0 winner, and the "vs Step-0 winner" column in Results is blank for them.

## Optimization 1: QK lookahead (`qk_lookahead=True`)

| Part | What it does |
|---|---|
| 1a. Two K slots and two V^T slots, one barrier per tile | one LDS barrier per tile instead of two |
| 1b. Software pipelining one tile deep | QK of the next tile runs under the current tile's softmax |
| 1c. Fenced MFMA/VALU interleave | one chunk of independent VALU/LDS work after every MFMA |
| 1d. K XOR swizzle instead of a row pad | frees LDS for the second V^T slot; 16 B K reads |
| 1e. V^T swizzle for two slots | V(j+1) `ds_write_b32` mapped from 4-way to 2-way bank conflicts by construction |
| 1f. Split row sum | the cross-half row-sum add moves out of the loop |
| 1g. Q staged through LDS | row-contiguous Q loads, transposed in LDS |
| 1h. O staged through LDS | O stored as whole 128 B lines |

### Notation

The online-softmax recurrence itself is owned by
[`ALGORITHM.md` §3](../ALGORITHM.md); `qk_lookahead` keeps the same recurrence
with four deltas: scores are pre-scaled in fp32 by
`qk_scale = softmax_scale · log2(e)` (`LOG2E` in
`library/kernels/gfx942/attention_dense.py`), exponentials use base-2 `exp2`
(`v_exp_f32` under `use_exp2_fast=True`, or `llvm.exp2`), `QK(j+1)` is
pipelined one tile ahead, and `l` is split across the two 32-lane halves until
the epilogue. In registers, the kernel holds transposed score tiles
`Sᵀ = K · Qᵀ` and output accumulators as `C[dim, query]` (logical shapes below
unchanged), so `alpha` rescales each query row while `m` and `l` reduce over
the key axis.

| Symbol | Shape / type | Domain / log base | Meaning |
|---|---|---|---|
| `D` | scalar int | — | Head dimension (`128` for `qk_lookahead`). |
| `block_m`, `block_n` | scalar ints | — | Query-tile and key-tile heights per CTA (`256`, `64` for `qk_lookahead`). |
| `Q` | `[block_m, D]` per CTA, bf16 | Linear | Query tile loaded once per work item and transposed through LDS. |
| `K(j)`, `V(j)` | `[block_n, D]` per CTA, bf16 | Linear | Tile-`j` key and value blocks (`V(j)` stored transposed as `Vᵀ` in LDS). |
| `s_raw(j)` | `[block_m, block_n]` per CTA (`[32, 64]` per wave), fp32 | Linear (unscaled) | Raw tile-`j` score block `Q · K(j)ᵀ` produced by `QK(j)` MFMAs (`qk_raw_steps`). |
| `s(j)` | `[block_m, block_n]` per CTA, fp32 | Base-2 log (`qk_scale = softmax_scale · log2(e)`) | Scaled tile-`j` scores `s_raw(j) · qk_scale` carried into step `j`; masked causal entries are set to `-1e30` (`_MASK_SENTINEL`). |
| `m` | `[block_m]` per CTA (per query row), fp32 | Base-2 log | Running row maximum of `s(j)`, seeded at `-1e30`; updated as `m_new = max(m, max_col s(j))`. |
| `alpha` | `[block_m]` per CTA (per query row), fp32 | Linear in `[0, 1]` (via `exp2`) | Online-softmax rescale factor `exp2(m − m_new)` (argument `≤ 0`; `0` on the first tile when `m` is `-1e30`). |
| `p(j)` | `[block_m, block_n]` per CTA, fp32 → bf16 packs | Linear in `[0, 1]` (via `exp2`) | Unnormalized tile-`j` weights `exp2(s(j) − m_new)` (argument `≤ 0`), rounded to bf16 for `PV(j)`. |
| `l` | `[block_m]` per CTA (per query row), fp32 | Linear | Running softmax row sum `∑ exp2(s(j) − m)`, updated as `l_new = l · alpha + ∑ p(j)`; under `qk_lookahead`, each 32-lane half holds a partial sum in the loop and adds the halves once after the loop. |
| `O_acc`, `O` | `[block_m, D]` per CTA, fp32 (`O_acc`) → bf16 (`O`) | Linear | Running output accumulator `O_acc` (rescaled by `alpha` each tile) and final normalized output `O = O_acc / l` stored through LDS in the epilogue. |
| `X` | scalar int | — | `chiplet_num_xcds` (static spec field, default 8 on gfx942). |
| `NP` | scalar int | — | `num_persistent`, persistent CTA count (`304` in measured layout; `NP / X` CTAs per XCD). |
| `NQB` | scalar int | — | Query blocks per head, `⌈Sq / block_m⌉` (`nqb` fast-division divisor). |
| `H` | scalar int | — | Query heads owned per XCD, `Hq / X` (requires `Hq % X == 0`). |
| `ratio` | scalar int | — | GQA group size `Hq / Hkv`, consecutive Q heads sharing one KV head (`gqa` fast-division divisor). |

### 1a. Two K slots and two V^T slots, one barrier per tile

`QK(j+1)` reads K slot `(j+1) % 2`, while `K(j+2)` is written into slot `j % 2`.
`PV(j)` reads V^T slot `j % 2`, while `V(j+1)` is stored into slot `(j+1) % 2`.
Every slot's last readers are past the previous barrier, so the loop needs one
LDS barrier per tile, which publishes both new tiles. The two K slots come from
`lds_num_buffers=2`. The second V^T slot is new with this flag. Together they
fill the 64 KiB LDS.

### 1b. Software pipelining one tile deep

- Pipeline step `j` enters with tile `j`'s base-2 scaled scores
  `s(j) = s_raw(j) · (softmax_scale · log2(e))` already computed. It issues
  `QK(j+1)` (accumulating unscaled raw scores `s_raw(j+1) = Q · K(j+1)ᵀ`) while
  it runs tile `j`'s softmax head in the base-2 domain: causal mask (on diagonal
  tiles), row max `m_new = max(m, max_k s(j))`, rescale factor
  `alpha = exp2(m − m_new)`, `O` rescale by `alpha`, and the first
  `p(j) = exp2(s(j) − m_new)` bf16 packs.
- `PV(j)` then carries the remaining `p(j)` packs and partial row-sum `l`
  update, scales `s_raw(j+1)` by `softmax_scale · log2(e)` into `s(j+1)`, and
  issues the `K(j+2)` DMA.
- The prologue computes `s_raw(0)` and scales it into `s(0)`. The epilogue adds
  the two lane-half partial `l` sums and runs the last tile's softmax and PV
  from the carried `s(last_j)`.

### 1c. Fenced MFMA/VALU interleave

QK and PV are emitted as generators that yield after each MFMA. After every
MFMA, the body emits one fenced chunk of independent VALU/LDS work: max, mask,
`alpha`, O rescale, exp, P pack, the V(j+1) load and store, or a K DMA row. Chunk
sizes come from per-operation issue-cycle estimates read from the compiled ISA.
Each chunk's fixed work (its K reads, V(j+1) loads and stores, K DMA rows and
their SALU) counts against the chunk's share, so its VALU gets what is left. In
the emitted IR, no two MFMAs are emitted back to back, and `sched_barrier` /
`sched_group_barrier` fences are emitted to request that the backend preserve
that interleaving (no automated disassembly test verifies the final ISA order).
The estimate decides only where work goes, not what work is done.

A deadline-first scheduler (`DeadlinePacer` in `rocke/helpers/schedule.py`) places the units:

- each `v_exp` is emitted and fenced (`sched_group_barrier`) to request
  placement right after an MFMA, at most one per chunk, in the order MFMA →
  memory → exp → VALU. Chunks whose K read needs its swizzle XOR and the
  V(j+1) store chunks take no exp; a chunk that reads V takes one only when it
  is due;
- the bf16 rounding of P (3-source VALU) goes as late as its pack allows;
- each pack's V^T read address and the next K DMA row's offset are built one
  chunk before their use;
- at tile start, row-max VALU is placed before MFMA 1, over the wait for the
  first K read.

K and V^T LDS addresses are built from byte offsets, so the per-read swizzle XOR
needs no shift of its own.

In QK, the two key subtiles alternate, so consecutive MFMAs never depend on each
other. Each still accumulates in order, so the scores match the non-pipelined
body exactly. K `ds_read`s are issued up to three ahead of the MFMA that uses
them (`QK_READ_AHEAD`).

The issue-cycle cost constants in `library/kernels/gfx942/attention_dense.py`
are an **unverified** one-time hand-read snapshot from the `llvm23`-compiled
gfx942 `qk_lookahead` ISA (the exact compiler build / HSACO snapshot and an
automated per-instruction derivation script were not recorded; re-deriving them
requires inspecting the compiled `qk_lookahead` disassembly for the target LLVM
flavor):

| Constant(s) | Value (issue cycles) | Role |
|---|---:|---|
| `C_MX`, `C_MSK`, `C_ALPHA`, `C_RS` | 2, 4, 28, 4 | Row max (per element, 2 per `v_max3`), causal mask (per element), `alpha`, O rescale (per element) |
| `C_P_SUB`, `C_P_EXP`, `C_P_ADD`, `C_P_RND`, `C_P_WORD` | 4, 16, 4, 8, 4 | Per P element / pack half (`C_EXP = 24`, `C_PACK = 40`) |
| `C_VST_B`, `C_VLD_B` | 32, 16 | Per V(j+1) store item and load item in Region B |
| `C_PV_VRD`, `C_PV_KDMA`, `C_PV_KSALU` | 8, 4, 16 | PV fixed costs: V reads, K DMA row, next DMA row SALU |
| `HEAD_PRE` | 44 | Row-max VALU budget placed before MFMA #1 |
| Inline Region B / PV fixed terms | 4 (+4 XOR), 8, 4, 4 | K `ds_read_b128` (+ swizzle XOR), V-load `soffset` SALU, next-pack `v_addr`, `s_flat` score scale |

### 1d. K XOR swizzle instead of a row pad

K rows are stored with no row pad (`lds_row_pad=0`). Instead, each row's 16 B
chunks are XORed with `row & 7`. The K DMA applies the swizzle to the global
offset it fetches, so each lane keeps one base address. QK then reads K 16 B at a
time (`ds_read_b128`), one read feeding two MFMA steps. Without the pad, two K
slots and two V^T slots fit in the 64 KiB LDS.

### 1e. V^T swizzle for two slots

The CFVST V^T swizzle key also XORs in `(dim >> 4) & 1`. With two V^T slots at
`block_n=64`, this maps the V(j+1) `ds_write_b32` from 4-way to 2-way bank
conflicts by construction (static LDS bank mapping; no dynamic counter run). PV
builds one V^T base address per tile and folds the rest into XORs and immediates.

### 1f. Split row sum

Each lane half keeps its own partial softmax row sum `l` through the loop. The
two halves are added once after the loop with one cross-half shuffle.

### 1g. Q staged through LDS

Q is loaded row-contiguous (16 rows x 64 B per load) instead of in the MFMA
layout. In the prologue it is transposed into the MFMA layout through V^T slot 1,
which is free until `V(1)` is stored in tile 0. The 16 B chunks are XORed with
`(row >> 1) & 3` so the `ds_read_b128` that reads them back hits 8 distinct
slots.

### 1h. O staged through LDS

After the loop, once all waves are past their last K/V reads, each wave writes O
into the K buffer in 8 B chunks XORed with `row & 15`. It reads O back
row-contiguous, 16 B per lane, and stores whole 128 B lines to global memory.
Because of this, `o_store_width` has no effect and is rejected.

Neither staging step allocates LDS of its own. The two K slots (2 x 64 x 128 x
2 B) and the two V^T slots (2 x 128 x 64 x 2 B, `v_row_pad=0`) fill exactly the
64 KiB per workgroup, and the compiled code object's `group_segment_fixed_size`
equals that budget (`test_qk_lookahead_lds_budget_is_what_comgr_allocates`).


## Optimization 2: the `xcd_local` persistent decode

A persistent decode decides which work item (one query block of one Q head in
one batch) each persistent CTA runs in each round; see the
[thread-block mapping case study](../../../../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md)
for the hardware XCD round-robin CTA placement model and the shared block
orders. `xcd_local` takes its layout from the spec: X = `chiplet_num_xcds` XCDs
(a static spec field defaulting to 8,
not queried from the device; a mismatch preserves correctness and weakens only
L2 locality), NP = `num_persistent` CTAs (NP / X CTAs per XCD) and Hq / X Q
heads per XCD, so it needs Hq and NP divisible by X. The measured layout is 8
XCDs, 304 CTAs (38 per XCD), Hq 32 and Hkv 8 or 16. Like the shared decodes, it
reads batch, the sequence lengths and
both head counts as kernel params, and divides by NQB (query blocks per head,
⌈Sq / `block_m`⌉), Hq / X and the GQA ratio through the `nqb`, `num_query_heads`
and `gqa` fast-division pairs.

**KV heads to XCDs.** The decode relies on the hardware placing CTAs on XCDs
round-robin. It gives every CTA only work items of its own XCD. Each XCD owns
Hq / X Q heads in every batch (4 in the measured layout): at Hkv 8 those 4 heads
share one kv head, and at Hkv 16 they read two. An XCD owns a contiguous block of
Hq / X Q heads, and the GQA ratio Hq / Hkv consecutive Q heads read one kv head.
When the GQA ratio divides Hq / X, as in both measured layouts (ratio 4 or 2, 4
heads per XCD), every Q head that reads a given kv head runs on the same XCD, and
no other XCD reads that kv head. In general, with `H = Hq / X` and
`ratio = Hq / Hkv`, kv head `h_kv`'s Q heads span
`⌈((h_kv · ratio) mod H + ratio) / H⌉` XCDs (`⌈ratio / H⌉` when aligned to an XCD
boundary, at most `⌈ratio / H⌉ + 1`, and `ratio / H` only when `H` divides
`ratio`).

**Batching.** Each XCD works through the batches in order. It hands out every
work item of one batch before any item of the next batch. A new batch can start
part-way through a round, on whichever CTAs are next.

**Causal order.** Under the causal mask, later query blocks attend to more keys.
Inside a batch, each XCD hands out its query blocks from the last (most keys) to
the first. The XCD's Q heads of one query block go out together.

**Dealing to CTAs.** Each XCD deals this ordered list to its CTAs (38 in the
measured layout) one round at a time. Odd rounds go in reverse order (a snake): a
CTA that got one of the longest items in one round gets one of the shortest in
the next. When the batch's items do not divide evenly by the CTA count, some CTAs
get one item more than the others. Those CTAs come last in each round's order before the snake reverses
it, and the leftover items go out in a final, partial round. Each work item is
handed out exactly once.


## How to reach it

There is no candidate. Pin the seven knobs on `spec_id="gfx942_dense"`:

```python
from dispatch.attention import tuning_spec_with_knobs

QKLA_KNOBS = {
    "qk_lookahead": True,
    "block_m": 256,
    "lds_num_buffers": 2,
    "v_reg_prefetch": True,
    "causal_diag_split": True,
    "lds_row_pad": 0,
    "persist_decode": "xcd_local",
}
tuned = tuning_spec_with_knobs(request, "gfx942_dense", QKLA_KNOBS)
```

The production sweep, which moves one knob at a time, does not reach this point;
the full sweep, which crosses every axis, does. Routing either the Step-0
best-existing-config gap (`1.041–1.252×` when the nine historical winners are
re-timed on this head, authoritative for this tree; `1.135–1.276×` on the
earlier `develop` tree at input scale `0.2`) or this `qk_lookahead`
configuration into a shipped default or candidate is tracked in a separate
follow-up issue.
On this head, `xcd_local` alone on the default body averaged 1.036× over
production (0.997×–1.101× across the 12 shapes; see
[Ablation chain: decode, six knobs, flag](#ablation-chain-decode-six-knobs-flag)).
The defaulted `qk_lookahead` field does not rekey existing `gfx942_dense`
`tuning_id`s while it is off; see `library/dispatch/AGENTS.md`.

## Static resources

Static counts are from the HSACOs timed in the benchmark (local
`static_resources.csv` / `provenance.json` outputs, not committed to git;
LLVM23, persistent 304). Instruction columns are static counts in
the code object, not executed counts. The `qk_lookahead` binary is the same on
every shape. The baseline row is B=1, S=4096, Hkv=8; the baseline at S≤2048 uses
`block_m=128` (256 threads/WG, 228 VGPR, 16 `ds_write` / `buffer_load`); every
other binary in the table is 512 threads/WG.

| Arm | VGPR | AGPR | SGPR | VGPR / SGPR spills | Scratch | LDS bytes | waves/SIMD | `v_mfma` | `ds_read` | `ds_write` | `buffer_load` | `s_barrier` | `s_waitcnt` | VALU | SALU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gfx942_dense default | 220 | 0 | 45 | 0 / 0 | 0 B | 33792 | 2 | 64 | 32 | 8 | 8 | 3 | 31 | 1125 | 437 |
| `qk_lookahead` | 244 | 0 | 95 | 0 / 0 | 0 B | 65536 | 2 | 192 | 120 | 48 | 24 | 6 | 102 | 1865 | 700 |

In that `llvm23` benchmark build, both arms were spill-free with 0 B scratch on
all twelve shapes. `qk_lookahead` uses the whole 64 KiB CU LDS budget (CDNA3 ISA
§2.2.1, §3.6.1): two K slots and two V^T slots (1a, 1d). Each tile loop keeps
one LDS barrier per tile, which a test asserts.

Code-object `.note` fields compiled on the current tree with this host's default
`compile_kernel` toolchain (persistent 304, BF16 causal, B1 S4096 Hq32 Hkv8;
register counts and SGPR spills differ from the earlier `llvm23` benchmark table
above because of the compiler build, with 4 SGPR spills and 0 B scratch on
`qk_lookahead`):

| Variant | `.vgpr_count` | `.sgpr_count` | VGPR / SGPR spills | `.private_segment_fixed_size` | `.group_segment_fixed_size` |
|---|---:|---:|---:|---:|---:|
| D128 default (`bt_hkv_minor`, wpe=2) | 184 | 72 | 0 / 0 | 0 B | 33,792 B |
| D128 `xcd_local` (default body, wpe=2) | 184 | 74 | 0 / 0 | 0 B | 33,792 B |
| D128 `qk_lookahead` (`xcd_local`, wpe=2) | 247 | 106 | 0 / 4 | 0 B | 65,536 B |
| D64 default (`bt_hkv_minor`, wpe=4) | 112 | 70 | 0 / 0 | 0 B | 16,896 B |
| D64 `xcd_local` (default body, wpe=4) | 112 | 72 | 0 / 0 | 0 B | 16,896 B |
## Results

All workloads are BF16, Hq=32, D=128, causal, Sq = Skv = S, on gfx942 (304 CUs).

### Arms

| Arm | How it is built | Persistent | exp2_fast | `persist_decode` |
|---|---|---|---|---|
| `production` (`gfx942_dense` default) | `attention_tuning_spec(req, "gfx942_dense", knobs={})`: the candidate's tuned default spec (spec_id pinned, no knobs) | True | `None` → policy, resolves on (persistent grid) | `auto` |
| `xcd_local` | `attention_tuning_spec(req, "gfx942_dense", knobs={"persist_decode": "xcd_local"})`: default body with `xcd_local` decode only | True | `None` → policy, resolves on (persistent grid) | `xcd_local` |
| `qkla_off` | `attention_tuning_spec(req, "gfx942_dense", knobs={**QKLA_KNOBS, "qk_lookahead": False})`: the same six knobs (`block_m=256`, `lds_num_buffers=2`, `v_reg_prefetch=True`, `causal_diag_split=True`, `lds_row_pad=0`, `persist_decode="xcd_local"`) with `qk_lookahead` off | True | `None` → policy, resolves on | `xcd_local` |
| `qk_lookahead` | `attention_tuning_spec(req, "gfx942_dense", knobs=QKLA_KNOBS)` | True | `None` → policy, resolves on | `xcd_local` |
| Step-0 winner | `dispatch_attention` with `spec_id="gfx942_dense_persist_aot"`, `tuning_id="auto"` and the shape's Step-0 winner knobs as `tuning_knobs`; the resolved kernel name must equal the shape's winning kernel in the Step-0 table, or the run aborts | True | `None` → policy, resolves on (persistent grid) | the candidate's `bt_hkv_minor`, except where the winner pins it: `hq_minor_swz` at B=1 S=2048 Hkv=16 and B=1 S=16384 Hkv=8, `hkv_major` at B=16 S=4096 Hkv=16 |
| AITER RTNA | `flash_attn_func(q, k, v, causal=True)`: AITER's default kernel selection with its default bf16 output rounding, RTNA (`how_v3_bf16_cvt` left at its default); earlier measurement only | — | — | — |
| AITER RTNE | the same with `how_v3_bf16_cvt=0`: RTNE output rounding, the rounding the rocKE kernels use; earlier measurement only | — | — | — |

AITER is pinned at commit `97452bc933e571facd206ea01348852ef0c96e97` (earlier measurement only; the AITER arms were not re-run at this head).

AITER RTNE is the equivalent-work comparison: it rounds the bf16 output the same
way as the rocKE arms (round to nearest, ties to even). AITER RTNA is AITER's
default selection, what a caller gets without setting `how_v3_bf16_cvt`; its
output rounding differs from the rocKE arms'.

### Speedup of the `qk_lookahead` configuration (earlier pre-squash measurement, with AITER)

In this section, `qk_lookahead` names the seven-knob configuration under
[How to reach it](#how-to-reach-it), not the `qk_lookahead` knob alone. The
table below is kept as an earlier three-seed measurement on pre-squash kernel
source `6b6c91ee…` with `--input-scale 0.2`, including the AITER RTNA and RTNE
arms (which were not re-run at this head). Beside the earlier headline geomean
of 1.390× (+39.0%) over the `gfx942_dense` default and +18.9% over the nine
Step-0 winners, the current-head runs (at `--input-scale 1.0`, next two
subsections) measure 1.360× (+36.0%) over the default and +19.7% over the nine
reconstructed Step-0 winners. Per-shape ratios differ between the earlier run
and the current head: short sequences are lower at head (for example `B=1,
S=1024, Hkv=8`: 1.373× earlier vs 1.269× at head; `B=1, S=1024, Hkv=16`: 1.381×
vs 1.270×; `B=1, S=2048, Hkv=8`: 1.336× vs 1.244×), while `B=1, S=4096` and
`S=8192` are slightly higher at head (`B=1, S=4096, Hkv=8`: 1.385× earlier vs
1.405× at head). The current-head ablation table also splits the 1.360× headline
into separate deltas for `xcd_local` alone, the six knobs without the flag, and
`qk_lookahead` on top.

Each cell is the median over three runs of the per-run ratio
`median(baseline time) / median(candidate time)`, with the min–max of the three
runs. The percentage is `(ratio − 1) × 100`, the throughput gain of the
candidate. The percentage columns come first, then the same ratios as × with
the min–max range. Above 1.000× (a positive percentage) means the candidate is
faster.

| dtype | B | S | Hkv | qk_lookahead vs gfx942_dense default (%) | qk_lookahead vs Step-0 winner (%) | qk_lookahead vs AITER RTNA (%) | qk_lookahead vs AITER RTNE (%) | gfx942_dense default vs AITER RTNA (%) | qk_lookahead vs gfx942_dense default (×, range) | qk_lookahead vs Step-0 winner (×, range) | qk_lookahead vs AITER RTNA (×, range) | qk_lookahead vs AITER RTNE (×, range) | gfx942_dense default vs AITER RTNA (×, range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| bf16 | 1 | 1024 | 8 | +37.3% | +9.7% | +41.0% | +47.5% | +2.7% | 1.373× (1.362–1.374) | 1.097× (1.096–1.098) | 1.410× (1.386–1.411) | 1.475× (1.460–1.489) | 1.027× (1.009–1.036) |
| bf16 | 1 | 1024 | 16 | +38.1% | +10.7% | +37.3% | +45.7% | −0.7% | 1.381× (1.377–1.396) | 1.107× (1.106–1.107) | 1.373× (1.372–1.380) | 1.457× (1.444–1.505) | 0.993× (0.984–1.002) |
| bf16 | 1 | 2048 | 8 | +33.6% | +11.0% | +12.6% | +18.2% | −15.4% | 1.336× (1.327–1.338) | 1.110× (1.109–1.115) | 1.126× (1.123–1.130) | 1.182× (1.165–1.191) | 0.846× (0.840–0.848) |
| bf16 | 1 | 2048 | 16 | +37.6% | +15.3% | +12.4% | +16.9% | −19.0% | 1.376× (1.350–1.398) | 1.153× (1.151–1.153) | 1.124× (1.093–1.132) | 1.169× (1.145–1.187) | 0.810× (0.810–0.817) |
| bf16 | 1 | 4096 | 8 | +38.5% | +26.2% | +7.0% | +11.7% | −23.4% | 1.385× (1.383–1.397) | 1.262× (1.261–1.269) | 1.070× (1.056–1.072) | 1.117× (1.114–1.118) | 0.766× (0.762–0.775) |
| bf16 | 1 | 4096 | 16 | +40.5% | +26.3% | +5.9% | +10.6% | −24.6% | 1.405× (1.394–1.413) | 1.263× (1.262–1.272) | 1.059× (1.057–1.065) | 1.106× (1.105–1.114) | 0.754× (0.753–0.758) |
| bf16 | 1 | 8192 | 8 | +39.9% | _skipped_ | +8.6% | +13.2% | −22.4% | 1.399× (1.393–1.402) | _skipped_ | 1.086× (1.085–1.087) | 1.132× (1.126–1.133) | 0.776× (0.775–0.779) |
| bf16 | 1 | 8192 | 16 | +40.5% | +22.8% | +7.4% | +11.7% | −23.6% | 1.405× (1.402–1.406) | 1.228× (1.227–1.230) | 1.074× (1.071–1.074) | 1.117× (1.115–1.118) | 0.764× (0.762–0.766) |
| bf16 | 1 | 16384 | 8 | +51.3% | +28.1% | +15.7% | +21.4% | −23.5% | 1.513× (1.507–1.520) | 1.281× (1.281–1.282) | 1.157× (1.157–1.162) | 1.214× (1.213–1.216) | 0.765× (0.765–0.768) |
| bf16 | 16 | 4096 | 8 | +34.1% | _skipped_ | +4.2% | +8.5% | −22.2% | 1.341× (1.340–1.341) | _skipped_ | 1.042× (1.042–1.043) | 1.085× (1.085–1.087) | 0.778× (0.777–0.778) |
| bf16 | 16 | 4096 | 16 | +44.0% | +21.6% | +3.6% | +7.9% | −28.0% | 1.440× (1.439–1.441) | 1.216× (1.214–1.216) | 1.036× (1.035–1.036) | 1.079× (1.079–1.079) | 0.720× (0.719–0.720) |
| bf16 | 16 | 8192 | 8 | +33.2% | _skipped_ | +1.0% | +4.9% | −24.2% | 1.332× (1.331–1.335) | _skipped_ | 1.010× (1.009–1.011) | 1.049× (1.049–1.050) | 0.758× (0.757–0.758) |
| **geomean** |  |  |  | **+39.0%** | **+18.9%** (9 shapes) | **+12.4%** | **+17.5%** | **−19.2%** | **1.390×** | **1.189×** (9 shapes) | **1.124×** | **1.175×** | **0.808×** |

At these measured configurations only:

- `qk_lookahead` is faster than the gfx942_dense default on all 12 shapes.
- It is faster than AITER RTNE, the equal-rounding comparison, on all 12 shapes.
- In this earlier AITER measurement, it is faster than AITER RTNA on all 12
  measured shapes, with the smallest margins at the three `B=16` shapes (+1.0%
  to +4.2%, lowest at `B=16, S=8192, Hkv=8` at 1.010×).
- Shapes outside this measured set (for example `B=16, S=16384` or higher batch
  counts) were not measured, so advantage over AITER RTNA outside the measured
  shapes is not established.

### Ablation chain: decode, six knobs, flag

To separate the effect of `persist_decode="xcd_local"`, the six accompanying
knobs, and `qk_lookahead=True` itself, four rocKE arms were timed together at
this head on all 12 shapes across three seeds (`942`, `943`, `944`) with
`--input-scale 1.0` (`provenance.json` `method.inputs`: `"N(0,1) -> bf16, x1.0 -> bf16"`):
`production` (`gfx942_dense` default), `xcd_local` (default body with
`persist_decode="xcd_local"`), `qkla_off` (`QKLA_KNOBS` with
`qk_lookahead=False`: `block_m=256`, `lds_num_buffers=2`, `v_reg_prefetch=True`,
`causal_diag_split=True`, `lds_row_pad=0`, `persist_decode="xcd_local"`), and
`qk_lookahead` (the seven-knob bundle). Each cell below is the per-seed ratio
median with min–max across the three seeds (above 1.000× means the candidate is
faster). The three chain factors — decode alone (`xcd_local` vs `production`,
1.036× geomean), the remaining knobs on top (`qkla_off` vs `xcd_local`, 0.508×
geomean), and the flag on top (`qk_lookahead` vs `qkla_off`, 2.586× geomean) —
multiply to the headline (`qk_lookahead` vs `production`, 1.360× geomean,
+36.0%); the subtotal column (`qkla_off` vs `production`, 0.526× geomean) is the
product of the first two factors, not a fourth factor. Because the six knobs
without `qk_lookahead` are slower than `production` (0.526× geomean), the +36.0%
(1.360×) headline is `qk_lookahead=True` turning a slower pipeline into a faster
one, and the flag's 2.586× factor is measured against that slower six-knob
bundle rather than against `production`. On its own, `xcd_local` on the default
body is a small gain (1.036× geomean, 0.997× to 1.101× across the 12 shapes).

| B | S | Hkv | decode alone: `xcd_local` vs `production` | six knobs on top: `qkla_off` vs `xcd_local` | flag on top: `qk_lookahead` vs `qkla_off` | subtotal: `qkla_off` vs `production` | headline: `qk_lookahead` vs `production` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 8 | 0.997× (0.989–0.997) | 0.363× (0.360–0.364) | 3.520× (3.502–3.556) | 0.359× (0.359–0.362) | 1.269× (1.262–1.276) |
| 1 | 1024 | 16 | 1.006× (1.000–1.012) | 0.364× (0.363–0.365) | 3.459× (3.445–3.525) | 0.367× (0.363–0.369) | 1.270× (1.256–1.295) |
| 1 | 2048 | 8 | 1.032× (1.023–1.034) | 0.414× (0.412–0.415) | 2.915× (2.911–2.938) | 0.427× (0.422–0.430) | 1.244× (1.229–1.262) |
| 1 | 2048 | 16 | 1.074× (1.070–1.074) | 0.414× (0.412–0.415) | 2.897× (2.889–2.902) | 0.444× (0.440–0.446) | 1.289× (1.273–1.291) |
| 1 | 4096 | 8 | 1.024× (1.023–1.025) | 0.577× (0.576–0.583) | 2.383× (2.337–2.394) | 0.590× (0.590–0.596) | 1.405× (1.394–1.412) |
| 1 | 4096 | 16 | 1.041× (1.029–1.046) | 0.579× (0.574–0.580) | 2.338× (2.325–2.382) | 0.604× (0.591–0.606) | 1.408× (1.407–1.412) |
| 1 | 8192 | 8 | 1.025× (1.022–1.026) | 0.577× (0.575–0.578) | 2.401× (2.399–2.401) | 0.590× (0.589–0.591) | 1.417× (1.413–1.420) |
| 1 | 8192 | 16 | 1.038× (1.036–1.039) | 0.576× (0.572–0.577) | 2.374× (2.368–2.391) | 0.598× (0.592–0.599) | 1.420× (1.416–1.421) |
| 1 | 16384 | 8 | 1.101× (1.101–1.102) | 0.580× (0.578–0.581) | 2.351× (2.348–2.361) | 0.639× (0.637–0.639) | 1.503× (1.500–1.505) |
| 16 | 4096 | 8 | 1.009× (1.008–1.009) | 0.588× (0.587–0.588) | 2.267× (2.263–2.269) | 0.593× (0.593–0.593) | 1.344× (1.341–1.345) |
| 16 | 4096 | 16 | 1.085× (1.085–1.087) | 0.591× (0.591–0.592) | 2.255× (2.249–2.255) | 0.642× (0.641–0.643) | 1.448× (1.443–1.449) |
| 16 | 8192 | 8 | 1.011× (1.010–1.011) | 0.577× (0.576–0.577) | 2.281× (2.281–2.285) | 0.583× (0.582–0.583) | 1.331× (1.328–1.331) |
| **geomean** | | | **1.036×** | **0.508×** | **2.586×** | **0.526×** | **1.360×** |

Provenance for this run: measured on gfx942 (304 CUs) via `rocke-gpu` in a
frozen non-Git workspace with `--allow-dirty` and
`--frozen-source-head fa3a4e422801c05a68a1a46e4f597d3cdadd1c32` (head asserted
by the launcher; LLVM flavor `llvm23`, input scale `1.0`). A host script
compared every recorded `source_sha256` entry across all three seed runs (9
files per seed) against `git show fa3a4e422801c05a68a1a46e4f597d3cdadd1c32:<path>`;
all matched. All 288 correctness checks per seed passed. The AITER arms were not
re-run (the earlier table above stays as measured earlier). The gate/dispatch
change after `fa3a4e422801c05a68a1a46e4f597d3cdadd1c32` does not alter emitted
IR (goldens unchanged).

### Step-0 re-timing at this head

The nine historical Step-0 winners from the Step-0 table above were
reconstructed from their published kernel names (every kernel name reproduced
exactly on this tree) and re-timed alongside the `gfx942_dense` default and
`qk_lookahead` in the same run on gfx942 (304 CUs) from a frozen `rocke-gpu`
workspace snapped from commit `bca00273ca26efc41dbe22525be757448cadc336` (3 runs
each, LLVM flavor `llvm23`, unit-scale `N(0, 1)` bf16 inputs; emitted IR is
identical to `fa3a4e422801c05a68a1a46e4f597d3cdadd1c32` and the PR head, goldens
unchanged). This is a re-timing of those nine reconstructed historical
configurations, not a re-search
of the best existing configurations on the current tree, so the result does not
rule out better existing settings. Across these nine shapes, `qk_lookahead`
averaged 19.7% faster than those nine re-timed configurations (14.2% to 26.1%
per shape).

| B | S | Hkv | Step-0 winner vs default | `qk_lookahead` vs default | `qk_lookahead` vs Step-0 winner |
|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 8 | 1.087× (1.087–1.087) | 1.286× (1.286–1.286) | 1.183× (1.183–1.184) |
| 1 | 1024 | 16 | 1.092× (1.092–1.092) | 1.284× (1.283–1.285) | 1.176× (1.175–1.177) |
| 1 | 2048 | 8 | 1.041× (1.039–1.044) | 1.225× (1.223–1.226) | 1.177× (1.173–1.178) |
| 1 | 2048 | 16 | 1.110× (1.110–1.116) | 1.268× (1.267–1.272) | 1.142× (1.140–1.143) |
| 1 | 4096 | 8 | 1.165× (1.160–1.167) | 1.465× (1.457–1.465) | 1.255× (1.251–1.263) |
| 1 | 4096 | 16 | 1.161× (1.160–1.162) | 1.464× (1.458–1.471) | 1.261× (1.255–1.269) |
| 1 | 8192 | 16 | 1.175× (1.173–1.175) | 1.415× (1.411–1.416) | 1.204× (1.203–1.205) |
| 1 | 16384 | 8 | 1.252× (1.251–1.252) | 1.493× (1.491–1.494) | 1.193× (1.192–1.193) |
| 16 | 4096 | 16 | 1.199× (1.196–1.200) | 1.427× (1.427–1.427) | 1.190× (1.189–1.193) |
| **geomean** | | | **1.141×** | **1.366×** | **1.197×** |

Inlined `winner_knobs` dictionaries pinned on `gfx942_dense_persist_aot` for the
nine re-timed shapes above (reproducing each published winner kernel name
exactly):

| B | S | Hkv | Reconstructed `winner_knobs` |
|---:|---:|---:|---|
| 1 | 1024 | 8 | `{'block_m': 128, 'causal_diag_split': True, 'iglp': True, 'lds_num_buffers': 2, 'lds_row_pad': 4, 'pv_priority': 2, 'v_reg_prefetch': True, 'waves_per_eu': 3}` |
| 1 | 1024 | 16 | `{'block_m': 128, 'causal_diag_split': True, 'iglp': True, 'lds_num_buffers': 2, 'lds_row_pad': 12, 'pv_priority': 1, 'v_reg_prefetch': True, 'waves_per_eu': 2}` |
| 1 | 2048 | 8 | `{'block_m': 128, 'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 4, 'pv_loop_order': 'k_major', 'use_v_swizzle': False, 'v_reg_prefetch': True, 'v_row_pad': 8, 'waves_per_eu': 1}` |
| 1 | 2048 | 16 | `{'block_m': 128, 'causal_diag_split': True, 'iglp': True, 'lds_num_buffers': 2, 'persist_decode': 'hq_minor_swz', 'v_reg_prefetch': True, 'waves_per_eu': 2}` |
| 1 | 4096 | 8 | `{'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 12, 'pv_loop_order': 'k_major', 'pv_sched_fence_mask': 2, 'v_reg_prefetch': True, 'waves_per_eu': 1}` |
| 1 | 4096 | 16 | `{'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 12, 'pv_loop_order': 'k_major', 'pv_sched_fence_mask': 2, 'v_reg_prefetch': True, 'waves_per_eu': 3}` |
| 1 | 8192 | 16 | `{'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 4, 'pv_loop_order': 'k_major', 'pv_sched_fence_mask': 1, 'v_reg_prefetch': True, 'waves_per_eu': 3}` |
| 1 | 16384 | 8 | `{'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 4, 'persist_decode': 'hq_minor_swz', 'pv_sched_fence_mask': 1, 'v_reg_prefetch': True, 'waves_per_eu': 2}` |
| 16 | 4096 | 16 | `{'causal_diag_split': True, 'lds_num_buffers': 2, 'lds_row_pad': 12, 'persist_decode': 'hkv_major', 'pv_sched_fence_mask': 2, 'v_reg_prefetch': True, 'waves_per_eu': 2}` |

### Correctness

In the recorded runs above, every arm, at every shape and in every run, matched
an FP32 causal GQA reference computed in NumPy from the same bf16 inputs at
`atol=rtol=1e-2` (for new runs, the harness now defaults to `--tolerance
attention`, which applies `attention_tolerance("bf16")`). Each arm was checked
once before timing (rocKE outputs filled with 0xFF first) and after each of the
five timed blocks: 864 of 864 checks passed over the three runs.

The GPU tests in `tests/test_attention_dense_gfx942_numeric.py` check
`qk_lookahead` against the float64 `rocke.numeric.sdpa_reference` oracle
(`dense_reference`) on the stored inputs using the element-wise
`attention_tolerance("bf16")` bound
`|out − ref| ≤ atol + rtol · |ref| + row_rms_rtol · rms(ref row)`
(`rtol = 2^-7 = 7.8125e-3`, `row_rms_rtol = 4 · 2^-7 = 2^-5 = 3.125e-2`,
`atol = 2^-133 · √(2^16) = 2^-125`; see `tests/_attention_tolerance.py`), with
zero-filled guard rows around `O` asserted intact: cross lengths (`Sq ≠ Skv`),
multiple grid-stride rounds, non-default softmax scales (`0.5` and `1.0`, at
the same `attention_tolerance("bf16")` bound), the free knobs
(`use_exp2_fast=False`, `pv_loop_order="k_major"`), other persistent decodes
(`qb_major`, `hkv_major`, `bt_hkv_minor`), NaN-guarded K/V tails, head layouts
beyond Hq 32 (Hq 8, 16 and 64 with Hkv 1 to 8, including GQA ratios above
Hq / X and an odd NQB), and one binary reused across B, S, Hq and Hkv.
`xcd_local` on the default body is checked against the same float64 oracle
(`attention_tolerance("fp16")` with `rtol = 2^-10`, `row_rms_rtol = 2^-8`,
`atol = 2^-16` for fp16, and `attention_tolerance("bf16")` for bf16): one
persistent binary serves six head layouts (Hq 8 to 64, MHA to MQA, work counts
below NP to above 2 × NP) in fp16 and in bf16 with a 1024-key sliding window,
and `xcd_local` is checked bit-identical (`same_bits`) to `bt_hkv_minor` on
the default body across multi-batch layouts.

## Architecture and configuration gating

QK lookahead is implemented in `library/kernels/gfx942/attention_dense.py` on
`Gfx942AttentionDenseSpec`. `xcd_local` is `PersistXcdLocal` in the shared decode
table (`library/kernels/common/attention_dense_decode.py`).

Architecture eligibility is enforced by the existing `arch != "gfx942"` checks in
`supports_attention_dense(spec, arch=...)` and `build_attention_dense(spec, arch=...)`.
The support predicate returns `(False, reason)` for other architectures, and the
builder raises `NotImplementedError`. Of the arch specs, only
`Gfx942AttentionDenseSpec.supported_persist_decodes()` lists `xcd_local`, so
gfx950 rejects it.

**C++ engine scope.** The `attention_dense` family has no gfx942 C++ spec
subclass or builder; gfx950 has both
(`platform/cpp/instances/gfx950/attention_dense_spec.cpp` and
`library/cpp/instances/gfx950/attention_dense*.cpp`), while neither architecture
has a C++ dense dispatch selector. This is the recorded exemption in
`platform/dsl_docs/development/known_gaps.md` §7, which also names what closes
it. Neither optimization adds a C++ kernel body:

- The C++ lowerer is family-agnostic. `tests/test_attention_ir_cpp_parity.py`
  lowers every `_kdb`, `_vpf`, `_xcdlocal` and `_qkla` gfx942 golden case through
  both engines with `ROCKE_CPP_STRICT=1` and requires identical IR.
- The C++ spec port (`platform/cpp/instances/common/attention_dense_spec.cpp`)
  mirrors the architecture-neutral spec and its shared decode table, which has
  `xcd_local` with its name tag and check; `attention_dense_spec_vectors.json`
  pins both engines to the same answers. Like the earlier gfx942 knobs
  (`lds_num_buffers`, `v_reg_prefetch`, `use_cfvst`, `causal_diag_split`),
  `qk_lookahead` is not a field of that port.

The optimization-specific eligibility conditions:

- **`xcd_local` (`persist_decode="xcd_local"`):** checked when the spec is built
  (`PersistXcdLocal.check`). Requires Hq and `num_persistent` divisible by
  `chiplet_num_xcds`. It is legal without `qk_lookahead`. `persist_decode="auto"`
  never resolves to it.
- **QK lookahead (`qk_lookahead=True`):** checked by `supports_attention_dense()`
  across four distinct categories (on top of the KDB/VPF pipeline's BF16 D128
  top-left causal `persistent=True`, `block_n=64` scope without additive bias
  `use_additive_bias`, sliding window, `window_wave_skip`, or attention sinks):
  - *Algorithm prerequisites:* `lds_num_buffers=2`, `v_reg_prefetch=True`,
    CFVST with its V swizzle, and `causal_diag_split=True`.
  - *64 KiB LDS hardware limit:* `lds_row_pad=0`, `v_row_pad=0` (two K and two
    V^T slots fill exactly 64 KiB), and `waves_per_eu <= 2` (8 waves in 64 KiB
    LDS cap gfx942 occupancy at 2 waves/SIMD).
  - *Algorithm-exclusive schedule:* rejects `iglp`, `pv_priority`, and
    `pv_sched_fence_mask` because `qk_lookahead` places every MFMA and VALU op
    itself.
  - *`NOT_YET_IMPLEMENTED` shortcuts:* `block_m=256` only, without LSE output,
    paged KV, or `kv_segments > 1`.
- **QK lookahead on `xcd_local` (dispatch only):** the kernel accepts
  `qk_lookahead` on every persistent decode, since each feeds the same
  work-item body. Dispatch (`_gfx942_dense_pairing` in
  `library/dispatch/attention/dense_rules.py`) refuses a `gfx942_dense` pin or
  sweep point with `qk_lookahead` on any decode but `xcd_local`, the measured
  configuration.
- **`o_store_width`:** any value other than the default 4 is rejected with
  `qk_lookahead`, because it stores O through LDS and does not read
  `o_store_width`.

The LDS allocation, including the second V^T slot under `qk_lookahead`, is
checked against the gfx942 capacity using `attention_lds_capacity_bytes(arch)` and
`_lds_bytes(spec)`. Unsupported configurations are rejected before kernel
emission.

In dispatch, `qk_lookahead` is the last axis of the `gfx942_dense` tuning space
(`library/dispatch/attention/axes.py`), and `xcd_local` is on the
`persist_decode` axis. The hipDNN kernel ingestor launches `xcd_local` like the
other runtime decodes (`AttentionDensePersistent.hpp`). Its full catalog
enumeration grows from 1500 to 1524 kernels (24 `xcd_local` persistent kernels;
decode-alone timing is in
[Ablation chain: decode, six knobs, flag](#ablation-chain-decode-six-knobs-flag)),
and the native score's persistent-decode
ranks grow from five to six; the shipped selection is unchanged. No catalog
kernel sets `qk_lookahead`: the production
sweep the catalog is drawn from does not reach it. There is no candidate for
either. The default
configuration keeps `qk_lookahead=False` and `persist_decode="auto"`, so both
remain opt-in and do not change the default kernel.


## Method

Harness:
[`benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py`](../../../../benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py).

1. For each rocKE arm, the harness resolves the spec through dispatch and records
   the replay record (`spec_id`, `tuning_id`, `config_key`, knobs, `spec_hash`).
   It replays the record before timing and aborts on a mismatch. It compiles one
   HSACO per arm and records its static resources.
2. All arms in a run share one input set: `N(0, 1)` rounded to bf16, scaled by
   `--input-scale`, and rounded to bf16 again. The earlier AITER comparison
   table used `--input-scale 0.2`; the harness default was then changed to `1.0`,
   so the current-head three-seed ablation chain (`provenance.json`
   `method.inputs`: `"N(0,1) -> bf16, x1.0 -> bf16"`) and the current-head
   Step-0 re-timing (`dense_step0_lever_sweep.py`, unit-scale `N(0, 1)` bf16)
   both ran at input scale `1.0`. The earlier AITER table and the current-head
   tables therefore used different input scales.
3. All arms in a run execute in one process on one dedicated HIP stream (four
   arms in both the earlier AITER run and the current-head rocKE ablation run).
   Each arm gets 10 round-robin warmup launches. Then come 5 rounds, with the
   arm order shuffled per round.
4. Each arm's block in a round is one HIP start event, 50 back-to-back launches
   with no host synchronization, and one HIP stop event. rocKE launchers run
   under `no_fence`, as `rocke.runtime.time_launches` times them. Per-launch time
   is elapsed time / 50.
5. Per arm, the harness takes the median of the per-round times. A run's ratio
   is the ratio of two medians. Three independent processes ran, with seeds 942,
   943 and 944, and were combined with `--combine`.

Provenance. The earlier tables (the earlier AITER comparison and the Step-0
lever sweep) were measured on a clean Git checkout (on a Git tree, the harness
refuses a dirty checkout unless `--allow-dirty` is passed). Each run records the
SHA-256 of the kernel, spec, decode, dispatch and harness sources, and all three
seed runs record the same hashes (LLVM flavor `llvm23`). The current-head
three-seed ablation chain above was measured on gfx942 (304 CUs) from a frozen
non-Git workspace run with `--allow-dirty` and
`--frozen-source-head fa3a4e422801c05a68a1a46e4f597d3cdadd1c32` (head asserted
by the launcher); a host script checked every recorded `source_sha256` entry (9
files per seed) against the git blobs of
`fa3a4e422801c05a68a1a46e4f597d3cdadd1c32`, and all matched. On the updated
harness, `--combine` refuses dirty non-frozen checkouts, requires
`--accept-frozen-provenance` for frozen-workspace runs, and supports
`--verify-against-git <repo>` to verify every `source_sha256` entry against
`git show <head_sha>:<path>`. `--combine` also refuses runs whose method
(everything but the seed) differs and runs that repeat a seed, so the runs it
merges are independent and measured the same way. The current-head Step-0
re-timing (`dense_step0_lever_sweep.py compare`) ran in a frozen `rocke-gpu` workspace
snapped from commit `bca00273ca26efc41dbe22525be757448cadc336` (the subsequent
gate/dispatch change between `fa3a4e42` and `bca00273` does not alter emitted
IR, goldens unchanged). For the earlier AITER comparison table, the recorded
hashes below are of an earlier pre-squash branch revision of the kernel and spec
sources (not preserved as a standalone commit after a squash merge; identified
by the file SHA-256 values below). In
that text the `xcd_local` layout
was fixed at 8 XCDs, 304 CTAs and Hq 32, and the kv head came from a select on
Hkv. The current text derives the layout from the spec and divides by NQB,
Hq / X and the GQA ratio through fast-division kernel params; the kernel name is
unchanged. An ad-hoc same-run comparison of the two texts (bridge harness not
committed; gfx942, `qk_lookahead` at Hq 32, Hkv 8: B 1 at S 1024, 2048, 4096 and
16384, and B 16 at S 8192; 30 interleaved rounds of 50 launches, median per
kernel) measured the current kernel from -0.5% to +0.1% against the measured
one. Both kernels were
checked against an FP32 PyTorch SDPA causal GQA reference from the same bf16
inputs and had the same maximum absolute error at every shape (8.06e-3 to
1.02e-2). The gfx942 dense numeric suite
(`library/tests/test_attention_dense_gfx942_numeric.py`) covers both levers: all
393 tests of the file passed on gfx942 at commit
`25fc07a33e632736b66e8ee43216103fd48746c9` (0 failed, 0 skipped; the earlier
353-test figure predates the `xcd_local` bit-identity, NaN-guarded K/V tail and
other-decode `qk_lookahead` tests added in review).

### Benchmark environment and provenance (earlier AITER measurement)

| Component | Configuration |
| :--- | :--- |
| Hardware target | gfx942, 304 CUs |
| Kernel source SHA-256 | `6b6c91eef0dd9c84c66f8fd07973e173aaaf3ab00cb9a0b2f023ce12feaffad2` |
| Benchmark harness SHA-256 | `0b1bdde3a98a91e8e022c2d940b2f3cf8698a22c4d5a98018ae65046d6dece05` |
| HIP | `7.15.26333` |
| Python | `3.12.3` |
| NumPy | `2.5.5` |
| Triton | `3.8.0+amd.rocm7.2.0.git7cb7b059` |
| PyTorch (AITER arms) | `2.13.0+rocm10.0.0` |
| AITER | `97452bc933e571facd206ea01348852ef0c96e97` (clean) |
| ROCKE compiler backend | Python |
| LLVM flavor | `llvm23` |

### Shape-by-shape kernel identity

`gfx942_dense` default, built by `attention_tuning_spec(req, "gfx942_dense", knobs={}).kernel_spec`:

| dtype | B | S | Hq | Hkv | D | Exact baseline kernel name | persistent | exp2_fast (resolved) | decode (resolved) | grid | block |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| bf16 | 1 | 1024 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[256, 1, 1]` |
| bf16 | 1 | 1024 | 32 | 16 | 128 | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[256, 1, 1]` |
| bf16 | 1 | 2048 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[256, 1, 1]` |
| bf16 | 1 | 2048 | 32 | 16 | 128 | `rocke_attention_dense_d128_bn64_bf16_bm128_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[256, 1, 1]` |
| bf16 | 1 | 4096 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 1 | 4096 | 32 | 16 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 1 | 8192 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 1 | 8192 | 32 | 16 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 1 | 16384 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_bthkvmin_gfx942_wpe2` | `true` | `true` | `bt_hkv_minor` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 16 | 4096 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_hkvmaj_gfx942_wpe2` | `true` | `true` | `hkv_major` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 16 | 4096 | 32 | 16 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_gfx942_wpe2` | `true` | `true` | `qb_major` | `[304, 1, 1]` | `[512, 1, 1]` |
| bf16 | 16 | 8192 | 32 | 8 | 128 | `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_hkvmaj_gfx942_wpe2` | `true` | `true` | `hkv_major` | `[304, 1, 1]` | `[512, 1, 1]` |

`qk_lookahead`, built by `attention_tuning_spec(req, "gfx942_dense", knobs=QKLA_KNOBS).kernel_spec`,
is the same kernel at all 12 shapes:

| Exact kernel name | persistent | exp2_fast (resolved) | decode (resolved) | grid | block |
|---|---|---|---|---|---|
| `rocke_attention_dense_d128_bn64_bf16_causal_lazyrs_persist304_xcdlb_gfx942_wpe2_kdb1_vpf1_krowpad0_dsplit_qkla` | `true` | `true` | `xcd_local` | `[304, 1, 1]` | `[512, 1, 1]` |

AITER arms, from AITER's `LoadKernel` log lines in each run's log. Each kernel
was loaded once per process, and no other AITER kernel was loaded, so every
shape ran these two kernels in all three runs:

| Arm | Call | Exact kernel name | Code object |
|---|---|---|---|
| AITER RTNA | `flash_attn_func(q, k, v, causal=True)` | `_ZN5aiter31fmha_fwd_hd128_bf16_causal_rtnaE` | `fwd_hd128_bf16_causal_rtna.co` (AITER `fmha_v3_fwd`, gfx942) |
| AITER RTNE | `flash_attn_func(q, k, v, causal=True, how_v3_bf16_cvt=0)` | `_ZN5aiter31fmha_fwd_hd128_bf16_causal_rtneE` | `fwd_hd128_bf16_causal_rtne.co` (AITER `fmha_v3_fwd`, gfx942) |

**Benchmark harness:** `library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py`

**Kernel source:** `library/kernels/gfx942/attention_dense.py`

Reproduce:

Set up the environment with `setup.sh` from the
[Reproducibility section of the CFVST / KDB / VPF case study](gfx942_dense_cfvst_kdb_vprefetch_case_study.md#reproducibility),
then `source` the `rocke_env.sh` it writes. `setup.sh` does not install AITER;
install AITER separately at the commit listed under Results. From the rocke
root, run the three seeds and combine them:

```
python library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py --input-scale 1.0 --seed 942 --out-dir <dir>/run1
python library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py --input-scale 1.0 --seed 943 --out-dir <dir>/run2
python library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py --input-scale 1.0 --seed 944 --out-dir <dir>/run3
python library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py --combine <dir>/run1 <dir>/run2 <dir>/run3
```

Pass `--input-scale 0.2` (and `--extra-arms-script` for the external AITER
plugin) to match the input distribution of the earlier AITER comparison table.

Step-0 lever sweep: on a `develop` checkout at
`457ccc7551db4f341f16098f9a1dabcd47ed3b68` (whose six source hashes are listed
under [Configuration](#configuration)), with `dense_step0_lever_sweep.py` from
this branch. Per workload, with
`B`, `Hkv` and `S` its shape, tag `b<B>_hq32_hkv<Hkv>_s<S>`, and `<seed>` the
`staged_<tag>_summary.jsonl` of the workload it is seeded from (table below):
```
P=library/benchmarks/gfx942/attention/prefill/dense_step0_lever_sweep.py
T="256,64,1 256,64,2 256,64,3 256,32,1 256,32,2 256,32,3 128,64,1 128,64,2 128,64,3 128,32,1 128,32,2 128,32,3"
python $P staged <dir> --batch B --heads 32 --kv-heads Hkv --seqlen S --jobs 20 --one-build \
    --cut 1.2 --seed-summary <dir>/<seed> --t $T
python $P ok <dir> --batch B --heads 32 --kv-heads Hkv --seqlen S
python $P stage2 <dir>/s2_<tag>.json <dir>/staged_<tag>_ok.jsonl --top-k 8
python $P table <dir>/s0_table.json <dir> 1,2048,8 1,2048,16 1,4096,8 1,4096,16 1,8192,16 1,16384,8 16,4096,16
python $P update <dir>/s0_table.json <dir>/s0_table_direct.json <dir_direct> 1,1024,8 1,1024,16
```

| Workload (B, S, Hkv) | Seeded from | Flags that differ from the commands above |
|---|---|---|
| 1, 4096, 8 | — | `staged` without `--cut` and `--seed-summary` |
| 1, 4096, 16 | — | `staged` without `--cut` and `--seed-summary` |
| 1, 1024, 8 | (1, 4096, 8) | the table row is a second run in `<dir_direct>` with `--direct` on `staged` and `stage2`; the first run (without `--direct`) seeds (1, 2048, 8) |
| 1, 1024, 16 | (1, 4096, 16) | as (1, 1024, 8); its first run seeds (1, 2048, 16) |
| 1, 2048, 8 | (1, 1024, 8) | — |
| 1, 2048, 16 | (1, 1024, 16) | — |
| 1, 8192, 16 | (1, 4096, 16) | first `staged ... --t 256,64,1 256,64,2` without `--cut` and `--seed-summary`, then `staged ... --resume` with them for the other 10 T values |
| 1, 16384, 8 | (1, 8192, 16) | first `staged ... --t 256,64,1 256,64,2`, then `staged ... --resume --iters 5` for the other 10 T values |
| 16, 4096, 16 | (1, 16384, 8) | `staged ... --iters 5` |

The "vs Step-0 winner" column of Results is measured on this branch with
`python $P compare <dir>/s0_table_direct.json <out>.json`.
