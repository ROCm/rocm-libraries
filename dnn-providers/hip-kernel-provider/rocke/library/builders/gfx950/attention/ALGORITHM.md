# Unified paged attention on gfx950, from the math up

This file explains *what* the CK DSL `unified_attention` kernels compute and
*why* they are shaped the way they are on CDNA (gfx950, wave64, MFMA).
The [`README.md`](README.md) is the parity + optimization history; this file is
the specification, the data layout, and the two kernel strategies (2D and 3D
split-KV) the production dispatcher chooses between. §8 additionally documents the
**dense prefill kernel** — a peak-TFLOPS sibling (persistent grid-stride + on-chip
ragged support) for the `[B, S, H, d]` prefill regime, with a paged K/V mode (§8.4). Most of its grid and persistent bodies read Q/K/V/O as strided views;
the [launch-time strides contract](../../../../platform/dsl_docs/instances/attention.md#launch-time-strides)
lists the bodies that take packed tensors only.

> The harness in this folder benchmarks against AITER's Triton
> `unified_attention`; the CK DSL kernels mirror that Triton reference 1:1 in
> semantics (`kernel_unified_attention_2d` / `_3d`), which is why every output is
> bit-identical to Triton once cast back to the working dtype.

---

## 0. Notation

| symbol | shape | meaning |
|---|---|---|
| $Q$ | $S_q \times H_q \times d$ | query, one batch slice; $H_q$ query heads |
| $K, V$ | paged blocks of $[\,b,\, H_k,\, d\,]$ | key / value cache, $H_k$ KV heads |
| $O$ | $S_q \times H_q \times d$ | output (same shape as $Q$) |
| $S_q, S_k$ | scalar | query / key sequence length (per sequence) |
| $d$ | scalar | head dimension (`head_size`, 64/128/256) |
| $\tau$ | scalar | softmax scale, a runtime argument (default $1/\sqrt{d}$) |
| $\kappa$ | scalar | `qk_scale` $= \tau \log_2 e$, the scale folded into the $\log_2$ domain |
| $\tilde s$ | per score | raw score $Q_i K_j^{\top}$, the fp32 QK-MFMA output before any scaling |
| $s_2$ | per score | $\log_2$-domain score $\kappa\,\tilde s$; the running max $m_2$ is in the same units |
| $m_2$ | per row | running max in $\log_2$ units, $m_2 = m \log_2 e$ where $m$ is §2's natural-domain max |
| $\ell$ | per row | running softmax denominator $\sum_j e^{s_j - m} = \sum_j 2^{s_{2,j} - m_2}$ (one number in both domains) |
| $b$ | scalar | paged-cache `block_size` (16, 32, or 64) |
| $n$ | index | sequence index in a packed batch (§8.4) |
| $\text{kv\_len}_n, \text{q\_len}_n$ | scalar | live key / query count of sequence $n$ (`kv_lens[n]`, from `cu_seqlens_q`) |
| $\text{block\_n}$ | scalar | keys per KV tile |
| $W$ | scalar | sliding window, dense kernels (§8.4): key $k$ is visible to query $q$ iff $0 \le q - k < W$ (§1's unified spec counts $W$ one key wider) |
| $N_{wi}$ | scalar | persistent work-item count (§8.2) |
| $g$ | scalar | GQA group size, $g = H_q / H_k$ (queries per KV head) |

Attention is **paged and varlen**: the KV cache is stored as fixed-size blocks
scattered in HBM, a per-sequence **block table** maps logical KV positions to
physical blocks, and `cu_seqlens_q` packs many sequences of different lengths
into one ragged batch. This is the vLLM / serving layout, not a dense
`[B, H, S, d]` tensor.

---

## 1. What unified attention computes (the specification)

For one query row $i$ of one $(\text{sequence}, \text{head})$, with score vector
$s = \tau\, Q_i K^{\top} \in \mathbb{R}^{S_k}$:

$$
O_i \;=\; \sum_{j=1}^{S_k} \frac{e^{\,s_j}}{\sum_{j'} e^{\,s_{j'}}}\, V_j .
$$

"Unified" means one kernel family serves the whole serving workload — decode
($S_q = 1$), prefill ($S_q = S_k$), and chunked prefill ($1 < S_q < S_k$) — plus
every bias/mask variant a real deployment needs. The reference
(`ref_paged_attn` in `parity_unified_attention.py`) and the kernels both apply,
in this exact order, before the softmax row-reduction:

1. **scale** $s \leftarrow \tau\, Q_i K^\top$;
2. **softcap** (optional): $s \leftarrow c\,\tanh(s/c)$ — bounds logits to $\pm c$;
3. **ALiBi** (optional): $s_j \mathrel{+}= \text{slope}_h \cdot (k_j - \text{ctx})$ — a linear positional bias;
4. **QQ-bias** (optional): $s_j \mathrel{+}= \text{bias}[q_{\text{local}}, k_j - \text{ctx}]$ inside the query section;
5. **causal mask** $s_j \leftarrow -\infty$ for $k_j > q_i + \text{ctx}$;
6. **sliding window** (optional): also mask $k_j < q_i + \text{ctx} - W$;
7. **attention sinks** (optional): append per-head learned logits as extra
   softmax columns (they soak up probability mass but contribute no value rows).

Each of these is a flag on `UnifiedAttentionProblem` / `UnifiedAttention2DTiledSpec`,
so the dispatcher builds exactly the kernel the shape needs.

---

## 2. The streaming-softmax core (shared by both paths)

Both kernels are flash-attention: they tile the $S_k$ keys, never materialize the
$S_q \times S_k$ score matrix, and maintain three running quantities per query row
updated tile by tile — the running max $m$, the running denominator $\ell$, and
the un-normalized output accumulator $\mathbf{o} \in \mathbb{R}^{d}$:

$$
\begin{aligned}
m' &= \max\!\big(m, \operatorname{rowmax} s^{(t)}\big), &\quad \alpha &= e^{\,m - m'} \\
p^{(t)}_j &= e^{\,s^{(t)}_j - m'}, &\quad \ell' &= \alpha\,\ell + \textstyle\sum_j p^{(t)}_j \\
\mathbf{o}' &= \alpha\,\mathbf{o} + P^{(t)} V^{(t)}, &\quad O_i &= \mathbf{o}^{(N)} / \ell^{(N)}.
\end{aligned}
$$

The rescale $\alpha$ re-bases everything accumulated under the old max to the new
max; the result is **exact**, not approximate. As in all of CK DSL, exponentials
are computed in base 2 — the GPU has a hardware $2^x$ but no $e^x$. The tiled
2D/3D kernels take the raw softmax scale $\tau$ as a runtime param and fold
$\log_2 e$ into it once per kernel on the device
(`qk_scale = scale * 1.4426950408889634`, i.e. $\tau \log_2 e$), so every
`exp2(s - m)` is one instruction. Softcap, ALiBi, and QQ-bias are likewise
applied in the $\log_2$ domain (e.g. `apply_softcap_log2`).
In symbols (§0): §1's $s$ is $\tau\,\tilde s$, and the `s` and `m` inside
`exp2(s - m)` are $s_2 = \kappa\,\tilde s$ and $m_2 = m \log_2 e$. The optional LSE
output is $m + \ln\ell = \ln 2\,(m_2 + \log_2\ell)$.

Where the two paths differ is **who owns which keys**, which is dictated entirely
by occupancy — how many CTAs the shape can keep the device busy with.

---

## 3. CDNA mapping: wave64 + MFMA

The matrix unit on gfx950 is `v_mfma_*` over wave64 (64 lanes), with native
$A \cdot B$ accumulation (no transpose, unlike RDNA's WMMA $A B^\top$). The
default (non-transposed) path runs QK/PV on the wide-K `16x16x32` atom
(`mfma_f32_16x16x32_{f16,bf16}`), falling back to `16x16x16` only for a K=16
head-dim tail step in PV. The transposed-32x32 prefill "combo" path runs
QK/PV on gfx950's wide-K `32x32x16` atom (`mfma_f32_32x32x16_{f16,bf16}`, the
gfx950-only 32x32 family). The flash-attention building
blocks ported from CK Tile's `BlockFmhaPipelineQRKSVSAsync` are:

- **Q staged in LDS once** per CTA, reused across the whole K-loop. (The
  transposed combo additionally hoists Q into VGPRs — `Q32_reg` — to drop
  Q's permanent LDS allocation.)
- **K and V streamed cache → LDS each tile**, with the global load issued early
  so the QK MFMA starts the moment the LDS write retires (async DMA, see §7.1).
- **`m`, `l` in registers**; the per-row max/sum reductions are XOR
  butterflies (CK Tile's `block_tile_reduce_xor_sync` pattern) — no LDS
  round-trip. The intra-16-lane / intra-32-lane stages lower to
  `ds_swizzle_b32` SWAP mode (not `ds_bpermute`); only a cross-half (mask 32)
  stage — e.g. the split-KV reduce's wave64 fold, or the transposed scalar
  state's alpha broadcast — uses `ds_bpermute`. (The 3D segment kernel's
  cross-half step is the exception: it uses `permlane32_swap`, §5.1.)
- **`o_acc` in MFMA-accumulator distribution** (per-lane `<4×f32>` per N-tile of
  the head dim), truncated to the output dtype through an LDS-staged shuffle
  epilogue with 16-byte stores.

---

## 4. The 2D path — one CTA owns a query block

The 2D kernel (`attention_tiled_2d.py`) assigns **one CTA per
$(\text{q-block}, \text{kv-head})$** and walks the *entire* KV sequence for that
q-block in the K-loop. `BLOCK_M = 16` packs the GQA group: with $g$ queries per
KV head, the 16 MFMA rows hold $(\text{query-position}, \text{query-head})$ pairs
so one QK MFMA serves the whole group sharing a KV head.

- **Grid:** `(num_kv_heads, total_num_q_blocks, 1)`, block = `64 · num_warps`.
- **Best for:** chunked prefill and short / sliding-window contexts, where the
  q-block × kv-head grid is already large enough to fill the device. It is the
  path the production dispatcher selects for the d64/b32 GQA-8 serving traces.

The boundary masks (causal, sliding-window) are applied per element via
`v_cndmask`. A causal early-exit clamps the K-loop so fully-future tiles are
skipped; the boundary tile straddling the diagonal is still masked elementwise.

### The transposed "combo" 2D variant (the prefill win)

The plain 2D kernel is single-warp-ish per CTA and leaves the device
under-occupied on long prefill. The **combo** rewrite — selected automatically by
`_enable_combo_2d` for the validated bf16 / fp8 d64/b32 GQA-8 family — restructures
the softmax onto a **transposed 32×32 MFMA** layout (`block_m_per_warp=32`,
`use_mfma_32x32`, `use_transposed_qk_32x32`) and layers several co-operating
optimizations, each a spec flag:

| flag | what it does |
|---|---|
| `use_transposed_scalar_state` | keep `m`/`l` in the transposed lane layout (no re-shuffle) |
| `use_transposed_mask_once` | apply the causal mask once per tile, not per MFMA (full-attn only) |
| `use_transposed_half_local_pv` | halve the PV operand staging via the transposed layout |
| `use_mfma32_skip_legacy_qreg` | drop the legacy per-MFMA Q-register reload |
| `use_transposed_mask_limit` | fold the causal row limit into the threshold (full-attn only) |
| `use_fast_paged_kv_desc` | the 64/8-head fast paged-KV descriptor (one i64 block base) |

These flags are **mutually load-bearing** — most are perf-neutral alone and only
pay off together — which is why the harness sweeps them as a bundle (`combo`) and
the dispatcher ships them as one validated policy. `mask_once` / `mask_limit` are
valid only for full attention; under a sliding window the spec validator rejects
them, so the SW combo runs with them off.

### Occupancy is the 2D lever, not instruction count

Static ISA inspection shows the combo kernel is **VALU/SALU-bound** (~800 VALU +
~650 SALU vs only ~16 MFMA per kernel), dominated by the per-element causal-mask
`v_cndmask`. But the binding constraint on this kernel is **how many workgroups
fit per CU** — it is occupancy/latency-bound, and the wins all come from raising
WG/CU, never from cutting instructions. Three levers shaped the tuning (all
detailed in the README):

1. **Raise `waves_per_eu` (the d64/b32 trace family).** That combo is VGPR-limited
   (~137 VGPR → 3 WG/CU at the default `waves_per_eu=2`); `waves_per_eu=3` reaches
   4 WG/CU (+15%), and `waves_per_eu=4` adds ~5% more on full-attention shapes.
2. **K single-buffer for single-batch d128 prefill (the LDS lever).** The
   single-batch d128 combo at `num_warps=2` is not VGPR-limited but **LDS-limited**:
   at `tile_size T = 2·block_size = 64` the K double-buffer + V single-buffer LDS
   (`K_lds[2,T,HD] + V_lds[1,T,HD] = 48 KB`) admits only **1 WG/CU**, while the
   register file already admits two. Keeping the larger `T = 64` tile (good
   long-context per-iter amortization) but **halving K_lds via K single-buffer**
   (`use_k_single_buffer`: `K_lds[1] 16 KB + V_lds[1] 16 KB = 32 KB → 2 WG/CU`,
   VGPR=215 AGPR=0) doubles occupancy and hides the per-iter latency. **V
   double-buffer is OFF on d128** — a V[i+1] prefetch is a net drag there and
   would re-inflate LDS back to 1 WG/CU. The single K slot re-issues its next-K
   prefetch *after* the PV-wait barrier (all QK reads drained) so it cannot
   WAR-race. This took the single-batch d128 prefill cohort from below flash to
   **≈1.10x over torch SDPA flash** (geomean; 1.36x at S1024, 1.02x at S2048,
   but **0.95x at the long S4096 holdout — a small honest loss to flash there**,
   re-measured on verified llvm22). The same cohort still **trails Triton's
   multi-warp 2D kernel (~0.55-0.60x)**; see README. d64 single-batch prefill
   instead keeps `num_warps=4` with a wider `tile_size = 128` to feed its KV
   loop.
3. **Lighten the prelude for sliding window.** SW prunes the K-loop to a handful
   of tiles, so the per-CTA prelude (Q→LDS, binary search, sink init) dominates.
   For **bf16** SW the combo drops to `num_warps=2` (BLOCK_M=64, half the
   prelude, 2× the CTAs) but keeps `tile_size = 2·block_size`; fp8 SW is
   dequant-bound rather than prelude-bound, so it stays at `num_warps=4` and is
   the *only* SW case that also shrinks `tile_size = block_size` (one paged-KV
   block per iter). The compute-bound no-SW combo keeps `num_warps=4` /
   `tile_size = 2·block_size` for both dtypes.

Reducing instruction count by splitting the loop into a no-mask phase + a masked
boundary phase was byte-identical but **~7% slower** (I-cache / code-size cost on
a latency-bound kernel), and was reverted — a representative "fewer instructions
≠ faster" result on this kernel.

---

## 5. The 3D split-KV path — many CTAs share a query block

When a single $(\text{q-block}, \text{kv-head})$ has so much KV that one CTA
walking it serially leaves the device idle (long-context decode), the 3D kernel
(`attention_tiled_3d.py`) **splits the KV sequence into segments** and gives each
segment its own CTA, then reduces:

- **Grid:** `(total_num_q_blocks, num_kv_heads, NUM_SEGMENTS)`. Each segment workgroup
  computes a *partial* $(m, \ell, \mathbf{o})$ over only `tile_start..tile_end` of the
  KV sequence and writes it to a workspace
  `segm_output[total_q, num_qh, num_segments, head_size]` (plus `segm_max` and
  `segm_expsum`, all fp32).
- **All-decode grid:** `total_num_q_blocks` is the prefill upper bound
  `total_q // BLOCK_Q + num_seqs`, and each workgroup binary-searches
  `query_start_len` for its sequence. When every sequence has one query token
  (`all_decode`) the dispatcher sets `use_decode_grid` instead: grid x is
  `num_seqs` and `seq_idx = block_id_x`. That removes the empty early-exit
  workgroups and the search. At `BLOCK_Q == 1` (`BLOCK_Q` is the query positions per
  q-block, $16 / g$, so 1 at 16 query heads per KV head) the upper bound also put every
  useful workgroup on an even x: it leaves a spare q-block per sequence, so sequence $n$
  sat at $x = 2n$. Workgroups are dealt round-robin to the XCDs (the accelerator complex
  dies, each with its own L2; eight on gfx950) by linear id, in which x varies fastest.
  The x extent, $2\,\text{num\_seqs}$, is even, so every useful workgroup also had an
  even linear id: only half of the XCDs received useful work, and the other half got
  the empty workgroups.
- **`reduce_segments`** then combines the per-segment partials into the final
  output. Because flash-attention's $(m, \ell, \mathbf{o})$ merge is associative
  (re-base each segment's accumulator to the global max, sum the denominators),
  the split is **exact** — the final `acc /= L` and the output-dtype cast happen
  in the reduce kernel.

The 3D path turns a serial KV walk into parallel segments + a cheap reduction,
which is the only way to saturate the device on long-context single-query decode.
How many segments a decode shape gets: [§6.1](#61-how-many-segments-the-decode-split-rule).

### 5.1 Inside the segment kernel

Each segment workgroup computes its partial $(m, \ell, \mathbf{o})$ on the
**transposed** score matrix.
The QK MFMA computes $S^{\top} = K\,Q^{\top}$ ($K$ is the A operand, $Q^{\top}$ the
B operand), so lane $l$ owns one query row — a (query-position, query-head) pair,
row $l \bmod 16$ — and holds tokens $4\lfloor l/16 \rfloor + 0..3$ of each
16-token block. This is the 3D counterpart of the transposed 2D
[combo variant](#the-transposed-combo-2d-variant-the-prefill-win), on 16-row atoms,
and most of what follows comes from that layout:

- **One $(m, \ell)$ per lane.** A row's max and sum reduce in registers over the
  lane's own tokens, then over the three other lanes that hold the row's token
  groups ($l \oplus 16$, $l \oplus 32$, $l \oplus 48$): two cross-lane steps,
  `ds_swizzle` (xor 16) and `permlane32_swap`.
- **$P$ never goes through LDS.** The scores already sit in the layout the PV MFMA
  wants as its B operand, so the kernel computes $O^{\top} = V^{\top} P^{\top}$ with
  $P^{\top}$ taken straight from registers and $V^{\top}$ read from LDS with the
  transposing read `ds_read_b64_tr_b16` (gfx950 only; gfx942 builds it from strided
  loads, [§8.1 there](../../gfx942/attention/ALGORITHM.md#81-what-differs-from-gfx950)).
  There is no $P$ tile and no LDS round trip for it, and in the epilogue each lane
  stores its four consecutive head-dimension values of its query row as one vector.
- **$Q^{\top}$ is read once.** $Q$ is staged in LDS once (§3); the kernel loads
  $Q^{\top}$ into registers before the KV loop, and every tile's QK MFMAs reuse it.
- **One V slot.** K is double-buffered but V has a single LDS slot: $V(i)$ is loaded
  after $QK(i)$ and consumed by $PV(i)$ in the same iteration, and the next
  iteration's leading wait retires $PV(i)$ before $V(i{+}1)$ is issued, so a second
  slot never held a live tile. The freed LDS raises occupancy where LDS bounds it.
- **Wide-K PV.** PV runs on `mfma_f32_16x16x32` for tiles of 32 or more tokens: two
  16-token blocks share one MFMA, with their $V^{\top}$ reads and $P^{\top}$ values
  listed in the same token order (the MFMA only sums over $k$, so the pairing is all
  that has to agree). An odd last block, and so any 16-token tile, uses `16x16x16`.
- **Native `exp2`.** The segment softmax and the reduce kernel emit `llvm.amdgcn.exp2`:
  one native `v_exp_f32` in place of the `llvm.exp2` lowering.
- **Page ids a tile ahead** (paged fp16/bf16 K/V; not a consequence of the layout;
  under revision, [case study §7](../../common/attention_3d_decode/CASE_STUDY.md#7-open-items)).
  The next tile's page id is read during the current tile. Its page base (the page id
  times the page stride in bytes, the same for the whole wave) is passed as the copy's
  `soffset`, the scalar byte-offset operand of a buffer load, or folded into a 64-bit
  buffer base for caches above 2 GiB. Before the series, the table read was issued
  behind K/V copies still in flight; those async copies count on `vmcnt` too, and
  `vmcnt` retires in issue order, so waiting for the table read also drained them.
  `use_wave_page_id_load` goes further and removes the per-tile table read altogether.

The tunable parts — K/V cache policy, K/V LDS swizzle, wave page-id window and
multi-page KV tiles — are fields of the segment spec; see the
[Knob reference](../../common/README.md#knob-reference) and the runbook's
[§12.1.K2](../../../../platform/dsl_docs/optimization/optimization_runbook.md#121k2-attention-3d-split-kv-levers-ua-3d-specific).
The always-on parts above have no field, which is why the runbook lists them there:
a lever sweep should not rediscover them. Per-lever outcomes, caveats and the replay
recipe are in the [case study](../../common/attention_3d_decode/CASE_STUDY.md).

---

## 6. The dispatcher — which path runs (`select_path`)

`UnifiedAttentionProblem.select_path()` mirrors AITER's own `use_2d_kernel`
selector so CK DSL and Triton make the same algorithmic choice. The rule, in
spirit:

- **2D** when the q-block × kv-head grid already saturates the device
  (`target = num_cus · 4`), or for short context ($S_k \le 512$), or under a
  sliding window — the split-KV segments would only add launch overhead.
- **3D split-KV** otherwise — long, full-context sequences where the 2D grid is
  too small to fill the device.

Once a shape lands on the 2D path, a second tier of routing picks the *kernel
geometry* for it, driven entirely by the occupancy (WG/CU) the shape can sustain:

- **Single-batch (`num_seqs == 1`) d128 long prefill** (bf16/fp16, GQA, no
  bias/SW, $S_q > 256$): the full transposed-32×32 combo with **`num_warps=2`,
  `tile_size T = 2·block_size = 64`, K single-buffer on, V double-buffer off**.
  The K single-buffer halves K_lds so the larger `T=64` tile still fits in the
  **32 KB → 2 WG/CU** budget (see §4 lever 2). This is the LDS-bound occupancy
  story that reversed the old d128-prefill loss vs flash; it now **wins ≈1.10x
  over torch SDPA flash** (1.36x S1024 → 0.95x at the S4096 holdout) but
  **still trails Triton's 2D kernel (~0.55-0.60x)** — see the README cohort
  section. Only same-session ratios are load-bearing (auto-clock swings widely).
- **Single-batch d64 long prefill**: same combo but **`num_warps=4`,
  `tile_size = 128`** (8·block_size) — d64 is wide-KV-loop-bound, so it wants the
  wider tile and more warps rather than the d128 LDS lever.
- **The d64/b32 GQA-8 serving traces** (multi-seq chunked prefill, sinks): the
  combo with the `waves_per_eu` lever (§4 lever 1) and the prelude-light
  `num_warps=2` SW geometry (§4 lever 3).
- **Decode / long full-context** shapes route to **3D split-KV** before the 2D
  geometry tier even runs — the segment grid is the only way to fill the device
  on single-query decode, and that lane is a clean ≈1.20x win over Triton (3D
  vs 3D, verified llvm22; see README).

This is also why the parity harness reports **three tables** (`auto`/`2d`/`3d`):
`auto` is what production launches, while forcing both backends to the *same*
path (`2d`-vs-`2d`, `3d`-vs-`3d`) is the algorithmically-fair comparison.

### 6.1 How many segments: the decode split rule

Once a shape is on the 3D path, `_num_segments`
([`attention_unified.py`](../../../kernels/common/attention_unified.py)) picks how
many KV segments each sequence gets. For **decode** the count follows the work
available — about four workgroups per CU — instead of the prefill formula's clamped
result. Four is enough because, for paged K/V, the wave page-id window
(`use_wave_page_id_load`, on in this scope) takes the page-table load off the KV loop,
so fewer workgroups per CU hide the rest of the latency.

Notation: $w = \text{num\_seqs} \cdot \text{num\_kv\_heads}$ is the number of workgroups
in one segment's slice of the grid (the launch has $w \cdot \text{segments}$ workgroups);
CUs is `problem.num_cus`: the caller's value when it passes one; otherwise the registry
dispatcher (`_resolve_num_cus` in [`common.py`](../../../dispatch/attention/common.py))
uses the device's CU count when the device is of the requested architecture (at least
120 on gfx950) and 120 when it is not, and a problem built directly keeps the dataclass
default of 120; "KV tokens" is the longest sequence in the batch (`max_seqlen_k`, with
K meaning 1024 tokens, so 8K is 8192); a page is `block_size` tokens and a tile is the
KV tokens one loop iteration stages.

The rule applies when every sequence has one query token, K/V is fp16/bf16 (paged or
strided, with `block_size` 16), the head size is 128 (256 only with enough workgroups
for page-sized tiles, $w \cdot 32 > \text{CUs}$), and there is no sliding window and no
explicit `target_ctas`:

| when | segments | KV tile |
|---|---|---|
| $w \cdot 32 > \text{CUs}$ | $\lfloor 4\,\text{CUs} / w \rfloor$, at least 2, at most 64 below 8K KV tokens and 128 from 8K | one page |
| $w \cdot 32 \le \text{CUs}$ (64 segments would give at most two workgroups per CU) | 64; 128 from 64K KV tokens when also $w \cdot 64 \le \text{CUs}$ (64 segments would give at most one workgroup per CU); at most one segment per 64-token tile, but at least 1 ($\max(1, \lfloor \text{KV tokens} / 64 \rfloor)$, so 1 below 64 KV tokens) | 64 tokens; paged K/V also turns the K/V LDS swizzle on (strided K/V does not) |

In the second row each workgroup's KV loop is latency-bound, so the tile widens to 64
tokens; the swizzle is neutral at page-sized tiles and pays at multi-page ones. The
64-token tile and the page-id loader are under revision
([case study §7](../../common/attention_3d_decode/CASE_STUDY.md#7-open-items)).
Strided K/V takes the 64-token tile without the swizzle, which measured slower there,
and under LLVM 22 that tile is slower than the previous kernel
([case study §4](../../common/attention_3d_decode/CASE_STUDY.md#4-caveats-and-honest-losses)).

Worked examples on 256 CUs, both cases that the
[split-rule test](../../../tests/test_attention_tiled_3d_decode_split.py) pins:

- 1 sequence, 8 KV heads, 32K KV tokens: $w = 8$ and $w \cdot 32 = 256 \le \text{CUs}$,
  so the second row applies: 64 segments with 64-token tiles.
- 4 sequences, 8 KV heads, 16K KV tokens: $w = 32$ and $w \cdot 32 > \text{CUs}$, so the
  first row applies: $\lfloor 4 \cdot 256 / 32 \rfloor = 32$ segments with one-page tiles.

Known issue: the first row returns non-power-of-two counts, and for some counts below
about 100 the reduce kernel unrolls its segment loop into one load wait per load, which
is markedly slower; which counts depends on the compiler and the head size. With 256 CUs
and 8K or more KV tokens, $w = 9$ to $15$ gives 113, 102, 93, 85, 78, 73 and 68 segments;
under LLVM 22, head size 256 is affected from $w = 10$ (partly) to 15 and head size 128
at $w = 10$ ([case study §4](../../common/attention_3d_decode/CASE_STUDY.md#4-caveats-and-honest-losses)).

Every other problem — fp8 K/V, sliding windows, an explicit `target_ctas`, non-decode,
head size 64, a `block_size` other than 16 — keeps the segment count and tile it had
before the series (the prefill-derived formula in `_num_segments`). Decode at head size
256 with $w \cdot 32 \le \text{CUs}$, fp16/bf16 K/V, `block_size` 16, no sliding window
and no explicit `target_ctas` starts from that same count but keeps at least two pages
per segment, so at most $\lfloor \text{KV tokens} / 32 \rfloor$ segments, and
at least 1 (the code comment's reason: one-page segments leave the segment kernel
latency-bound and double the reduce input).
[`test_attn_decode_route_3d.py`](../../../tests/test_attn_decode_route_3d.py)
pins the two-page limit at 512, 2048 and 16384 KV tokens. The
constants are tuning results. `_num_segments`, its
scope helper `_gfx950_3d_decode_ctas_per_segment` and the tile helper
`_gfx950_3d_tile_size_override`
([`attention_unified.py`](../../../kernels/common/attention_unified.py)) are the source
of truth, the test pins them, and this table follows them. To print the count and tile
a given shape gets, in the scope or not, see
[case study §2.2](../../common/attention_3d_decode/CASE_STUDY.md#22-spec-fields-and-dispatch-rules).

---

## 7. Implementation details worth the math

### 7.1 Async DMA K/V (current-V-first, next-K-second)

K and V are streamed to LDS with async DMA. The issue order is deliberately
**current-V then next-K**, so the PV matmul of the current tile only has to wait
on the V stream while next-K loads in the shadow — the QK of the next tile then
finds K already in flight. This overlap is what keeps the kernel HBM-bandwidth-
fed on the long-context, large-cache regime where it wins (§ README).

### 7.2 64-bit paged-KV addressing

A paged-KV byte offset is `physical_block · (block_size · num_kv_heads ·
head_size · dtype_bytes)`. That product overflows a 32-bit hardware buffer
voffset once the cache reaches about **2 GiB** (~65 K bf16 / ~131 K fp8 blocks at `block_size` 16, $H_k = 8$, $d = 128$) —
and production caches are far larger.
`_enable_i64_kv_addr` switches the load paths to fold `block · stride` into a
**64-bit base** (only a small within-block offset stays in the 32-bit field)
when `kv_cache_needs_i64_addr` holds: `num_kv_blocks · block_stride` bytes above
`I32_KV_BUFFER_BYTES` (`kernels/common/_attention_kv_addr_checks.py`, `0x7FFF0000`, just
under 2 GiB: the i32 path bounds its
K/V buffer resources at that many `num_records`, and a load past them returns
zero). Small caches keep the exact fast i32 path and only large caches pay the
tiny per-block-base cost. Without it, large caches silently read garbage
(measured `max_abs ≈ 1.4`, at the earlier $2^{31}$-byte cutoff).

### 7.3 fp8 KV cache (bf16-Q + fp8-KV)

The fp8 path stores K/V as fp8 e4m3 (half the HBM bytes of bf16). The
**sync-dequant** loader writes bf16 into the K/V LDS (folding `k_scale` in)
*before* the MFMA, so the transposed bf16 combo runs unchanged on fp8 inputs.
A native fp8×fp8 QK MFMA (no dequant) was implemented and measured but is
lose-lose on the compute-bound full-attention shape — slower *and* less accurate
(quantizing Q to fp8 costs ~1e-2) — because the dequant is already hidden behind
the K/V load latency. The accurate sync-dequant path is the production choice.

### 7.4 Magic division

Per-tile index arithmetic (`pos // block_size`, grid-axis decode) uses CK Tile's
mul-hi **magic division** so a compile-time constant divisor folds to a
`v_mul_hi_u32` + add + shift instead of the ~20-cycle hardware integer divider.

---

## 8. The dense prefill kernel — peak-TFLOPS sibling (`attention_dense.py`)

The 2D/3D kernels above serve the *paged, varlen* deployment layout. Dense
prefill (a `[B, S, H, d]` batch, no page table, self-attention
$S_q = S_k$) is a different regime: the shape is known up front and there is no
paging indirection to hide, so a dedicated kernel
(`kernels/gfx950/attention_dense.py`) trades generality for **peak MFMA
throughput**. It computes the exact same streaming-softmax core (§2) but bakes
the tile geometry (and, in the sub-modes below, the shape) into the kernel and
reshapes the schedule around a 256-row query tile.

- **Launch-time ABI.** `head_size / causal / dtype` are constants baked at build
  time. On the aligned path `batch / seqlen_q / seqlen_kv / num_query_heads /
  num_kv_heads` are runtime `i32` arguments (the persistent grid adds a
  fast-division pair per work-decode divisor); the sub-modes that bake the shape
  keep it as constants. Paged kernels add `block_tables`, `kv_lens` and the table
  stride, and take the cache size `num_kv_blocks` at run time wherever they take
  the shape (§8.4). Every kernel takes the `q/k/v/o` pointers, the `f32`
  softmax scale $\tau$, and, last, the twelve `i32` launch-time strides of Q/K/V/O
  ([contract](../../../../platform/dsl_docs/instances/attention.md#launch-time-strides)).
  The supported scale range is `DENSE_MIN_SCALE`..`DENSE_MAX_SCALE` in
  `kernels/common/attention_dense_spec.py`: `check_dense_scale` there makes
  `run_attention_dense_torch` raise `ValueError` for a NaN or infinite scale and
  `NotImplementedError` for a finite one outside the range (including
  $\tau \le 0$), and the hipDNN matcher declines such graphs. The range is a chosen safety margin for the default
  grid's exp2 argument (§8.1), not a hardware limit. `block_n`
  (KV tile), `waves_per_eu`, and the persistent knobs are the tuning parameters;
  every algorithmic lever below is always-on.
- **256-row query tile, `32×32×16` MFMA.** `_BLOCK_M = 256` query rows per CTA
  (8 wave64s = 512 threads) run QK/PV on gfx950's wide-K `mfma_f32_32x32x16`
  atom. QK produces $S^\top = K Q^\top$ so the key lands on the per-lane
  accumulator regs — the layout that keeps the softmax a cheap in-lane reduce +
  one `lane^32` exchange and lets PV consume $P$ with no relayout shuffle.
- **head_size 64 and 128** (bf16 / fp16), MHA and GQA including non-power-of-2
  group sizes (e.g. 40/8, 28/4).

### 8.1 The winning levers (all always-on)

| lever | what it does | measured |
|---|---|---|
| **CK-1 transposed PV** | $P$ feeds the PV MFMA in its native QK-output layout via a half-local V load (`pv32_v_load_paired`); the cross-half P-relayout shuffle is gone (~96 `ds_bpermute` removed). | +35% |
| **LDS bank-conflict pad on K** (`[NBUF, BN, D+8]`) | kills the 8-way conflict on the QK K-reads. | +80% (base win) |
| **LDS V pad** (`+32`) | the transposed PV read (`ds_read_b64_tr_b16`) has a stricter bank pattern than K; a `+32` V-row pad fully clears its conflicts. | +~5% |
| **native `exp2_fast`** (`v_exp_f32`, no overflow guard — softmax arg bounded: at most the lazy threshold, plus, in the default grid, the rounding residue of $m_2 = \mathrm{fl}(\max \tilde s \cdot \kappa)$ that the single-rounding fma exposes: at most half an ulp of $\max \tilde s \cdot \kappa$, which is ≤ 1 for scale ≤ $2^4$ and \|raw score\| ≤ $10^6$. Nothing bounds the raw score, so beyond that the residue keeps growing, and at pre-softmax logits of about $2\times10^8$ (fp16 $P$) to $1.5\times10^9$ (any dtype) the default grid's output becomes inf/NaN — a known, accepted limitation; see the scale-range note above `_EMPTY_ROW_MAX_GRID` in the kernel) | one instruction per exp. | faster |
| **depth-1 cluster** | fuses the exp2 into the PV-MFMA loop so the softmax VALU/TRANS co-executes in the MFMA shadow (`sched_group_barrier` names the DS_READ/MFMA/VALU/TRANS population per step; the VALU count is an upper bound when the compiler packs the exp-argument FMAs). The default grid computes the argument as one $\mathrm{fma}(\tilde s, \kappa, -m_2)$ on raw scores; the persistent grid as $s_2 - m_2$ on scores scaled after the MFMA. | — |
| **partial-vmcnt software prefetch** | per-tile K/V DMA drains to a *partial* `vmcnt` (keeps the freshest V prefetch in flight across the barrier) instead of a full `vmcnt(0)` serialize. | raises MfmaUtil |
| **PV-only `s_setprio`** | the PV MFMA cluster is bracketed at raised priority so it wins issue slots; paired with the prefetch. | +3.5% |
| **lazy online rescale** | keep the running max as a *lazy* max that only re-anchors when a tile exceeds it by >8 (log2); when every lane is within 8 (a `wave_all` vote) skip the O/ℓ rescale entirely (a 0/1-trip `scf.for` → a wave-uniform scalar branch), cutting the VALU between the QK and PV clusters. Numerically approximate ($P$ bounded by $2^8$, or $2^9$ in the default grid with its fma residue, under the same scale and raw-score premise) but parity-identical at bf16/fp16 tolerance. | small speedup |

**Diagonal-only causal masking.** For causal, below-diagonal KV tiles need no
mask (~94% of tiles at $S = 8192$); the KV loop is split into a mask-free body
`[1, diag)` and a masked diagonal tail `[diag, n_upper)`, and the causal row
limit clamps `n_upper` so fully-future tiles are never visited.

**Bottom-right causal** (`causal_bottom_right`, plain causal on the default grid)
shifts the diagonal by $S_k - S_q$: key $k$ is visible to query $q$ iff
$k \le q + S_k - S_q$. The shift moves the mask compare, `n_upper` (ceil), `diag`
(floor) and the LSE row mask together. With fixed lengths it is baked. With
`varlen` the spec lengths are only maxima, so each sequence's shift
$\text{kv\_len}_n - \text{q\_len}_n$ is computed at run time from its own
lengths (§8.4), and the launcher checks $\text{q\_len}_n \le \text{kv\_len}_n$:
a negative shift would hide keys the row should see.

**head_size and the DMA loader.** One `async_buffer_load_lds` instruction moves
64 lanes × 2 bf16 = 128 elements. At **D=128** that is exactly one padded K/V row
per instruction (the fast path). At **D=64** the loader packs `128//D = 2` rows
per instruction into an *unpadded* contiguous LDS tile (lane $l$ → row
$l/(D/2)$, col $2\,(l \bmod D/2)$); the padded fast path is emitted
byte-identically for D=128, so D=64 support costs the D=128 schedule nothing.

### 8.2 Two grids: default and persistent

Same tiling and MFMA/LDS schedule, different outer work assignment:

- **Default** — one CTA per $(\text{q-block}, \text{query-head}, \text{batch})$,
  laid out by `nonpersist_decode` (below). Simple; the per-CTA launch/dispatch +
  scalar setup + K/V-prime cold-start (~4.5 tile-equivalents) is paid once **per
  query block**.
- **Persistent (grid-stride)** — a 1-D grid of `num_persistent` long-lived CTAs
  (256 = exactly one 8-wave block per CU on gfx950's 256 CUs at 2 waves/SIMD).
  Each CTA grid-strides over the flattened work-item space
  $N_{wi} = ⌈S_q/256⌉ \cdot H_q \cdot B$, so the fixed per-CTA cold-start is amortized
  once **per CU** instead of once per query block. The tile pipeline (LDS
  layout, MFMA schedule, prefetch) is shared; the softmax arithmetic is not. The
  default grid takes the row max on raw scores $\tilde s$, computes
  $\mathrm{fma}(\tilde s, \kappa, -m_2)$, and masks with an exact $-2^{99}$
  sentinel ($P \le 2^9$). The persistent grid scales each score right after the
  MFMA, computes $s_2 - m_2$, and masks with $-10^{30}$ ($P \le 2^8$). Beyond that,
  the difference is the outer work loop, the work-item decode, and per-item
  state reset.

**Persistent work-item decode (`persist_decode`).** How $N_{wi}$ is unflattened to
$(\text{qb}, h_q, \text{bt})$ decides load balance *and* L2 locality:

- **`qb_major`** — `wi = qb·(H_q·B) + h_q·B + bt`. Putting the triangular causal
  cost index `qb` in the MSB spreads cheap + expensive query blocks across each
  CTA under grid-stride; under causal masking `qb` is also folded (as in
  `hkv_major` below; `interleave` is an explicit alternative). But every 256-CTA
  grid-stride phase spans *all* KV heads at once → large L2 footprint (57% L2 hit
  at GQA-8).
- **`hkv_major`** — `wi = hkv·(NQB·g·B) + blk·(g·B) + h_ql·B + bt`. Putting
  `hkv` in the MSB keeps each grid-stride phase within ~1 KV head so the shared
  GQA K/V stays L2-resident across its $g$ query heads (**L2 hit 57% → ~93%, HBM
  misses 5.9× lower**). Under causal masking with even NQB, `blk` indexes a pair
  `{p, NQB−1−p}` whose two blocks one CTA runs on consecutive grid-stride steps
  (pair fold), so every CTA gets the same cost; otherwise `blk` is folded
  (`blk < half → qb = blk`, else `qb = NQB−1−(blk−half)`).
- **`bt_hkv_minor`** — `wi = ((blk·g + h_ql)·H_{kv} + hkv)·B + bt`, `blk`
  folded under causal. Batch, then KV head, are the fastest digits; the hardware
  assigns XCDs round-robin (`xcd = wi mod 8`), so with fewer batches than XCDs
  each XCD streams few KV heads' K/V.
- **`hq_minor_swz`** — Swizzled Head-first: XCD `wi mod M` owns a band of query
  heads; under causal masking the pair fold as in `hkv_major`.
- **`gqa_pair`, `gqa_pair_2phase`** — explicit only; see the prefill README.
- **`auto`** (default) — for aligned causal attention: `hq_minor_swz` for large
  MHA, else `bt_hkv_minor` with fewer batches than XCDs; otherwise `hkv_major`
  for GQA with enough work per KV head, else `qb_major`.

**Default-grid block order (`nonpersist_decode`).** The grid shape and the
block-id → work-item map:

- **`qb_minor`** — grid `(⌈S_q/256⌉, H_q, B)`; the query block is the fastest
  digit.
- **`bt_hkv_minor`** — grid `(B, H_q, ⌈S_q/256⌉)` with the KV head as the low
  digit of the head axis; query blocks run longest-first under causal masking.
- **`hq_minor_swz`** — Swizzled Head-first (arXiv 2511.02132): grid
  `(M·⌈S_q/256⌉, H_q/M, B)`, $M$ = `chiplet_num_xcds`, so each XCD owns a
  contiguous band of query heads; longest-first under causal masking.
- **`auto`** (default) — `hq_minor_swz` for large causal MHA and for packed
  paged sequences (§8.4), `bt_hkv_minor` for other aligned causal attention, else
  `qb_minor`.

Both grids balance causal work (longest-first, fold, pair fold) only without a
sliding window shorter than the keys: such a window gives every query block
about the same work, so there the orders keep their blocks in place (`qb_major`
ascending, `hkv_major` plain fold, as before these orders were added). A window
at least as long cuts nothing off and counts as plain causal.

Measurements, L2 counters and the orders ruled out are in the
[dense attention thread-block mapping case study](../../../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md).

**Measured (gfx950, bf16, D=128, causal, $S = 8192$, 128/8 GQA, 0 spill, err
≈1.46e-3).** Absolute gfx950 TFLOPS swing **widely with auto-clock**, so only
**same-session ratios are load-bearing**; the numbers below are one representative
session, each pinned to its config (grid / decode / V-pad / lazy):

| config | grid | decode | V-pad | lazy | TFLOPS |
|---|---|---|---|---:|---:|
| default grid | one-CTA/q-block | — | 32 | on | ≈543 |
| persistent baseline | persistent NP=256 | qb-major | 0 | off | ≈877 |
| persistent + V-pad | persistent NP=256 | qb-major | 32 | off | ≈912 |
| **persistent (then default)** | persistent NP=256 | **hkv-major** | 32 | on | **≈948** |

The clock-invariant deltas are the load-bearing part: **hkv/qb ≈ 1.04×** (L2 hit
57%→~93%), **V-pad 0→32 ≈ +5%**, **lazy ≈ +2%** — and the then-shipped default
(`persistent=True`, `persist_decode="auto"`, `lazy_rescale=True`,
`lds_v_row_pad=32`, the last row) is byte-identical IR to a re-measure, so the
ratio reproduces regardless of the absolute clock. These measurements predate
the current block orders. The persistent variant measured ahead for dense
prefill, except large causal MHA, where the default grid with `hq_minor_swz`
did.

### 8.3 Ragged sequence lengths — on-chip boundary padding

The 256-row / `block_n`-key tile geometry assumes aligned lengths. Real prompts
are arbitrary, and this layout **cannot pad on the host** (no room to grow the
dense buffers). Instead a **separate kernel path** (`ragged=True`, its own
`kernel_name`) pads the boundary tiles *on-chip* — everything else is the §8.1
pipeline unchanged. Because seqlen is compile-time, the raggedness is fully known
at build time:

- **Grid ceil'd** — `⌈S_q/256⌉` query blocks (persistent: the work-item count is
  ceil'd), so the partial last query block is covered.
- **OOB query rows → register-zero pad.** Q is loaded through a bounds-checked
  `buffer_load_vN` (buffer-resource extent = the real Q buffer); rows past
  $S_q$ return 0 instead of faulting.
- **OOB keys → LDS-zero pad.** The K/V async DMA already goes through buffer
  resources, so keys past $S_k$ load as 0 into LDS.
- **Masking is nearly free for causal.** A padded key has token index
  $\ge S_k > $ every real query index, so the causal mask ($k_j \le q_i$)
  *already* drops it — causal ragged needs **no extra key mask**. Non-causal
  adds a compile-time `k_j < S_k` key mask on the partial tile.
- **Partial output rows dropped.** The epilogue store is wrapped in a per-lane
  `q_i < S_q` guard, so padded rows never write (and never clobber a neighbouring
  batch's real rows — correct for any $B$).

Self-attention only ($S_q = S_k$); not combined with varlen or the sliding
window (the validator rejects those). The aligned path is emitted
**byte-identically** when `ragged=False`, so ragged support costs the aligned
schedule nothing; the ragged kernel itself runs at **~890 TFLOPS** (≈94% of the
948 aligned headline), the delta being the bounds-checked load + guarded store.

### 8.4 Paged K/V

`paged=True` reads K and V from the serving page cache through `block_tables`
(the layout of the unified kernels, §0) instead of a contiguous `[B, S, H_k, d]`
buffer. A wave's rows of one KV tile stay inside one page, so each wave looks up
its page once per tile and the §8.1 schedule is otherwise unchanged. Every lookup
is bounded by the sequence's live page count $⌈\text{kv\_len}/b⌉$: a lookup past
it reads block 0, never an unused table column. The cache size (`num_kv_blocks`)
is a kernel argument wherever the shape is (baked only with it, as on the
single-sequence ragged body), and one buffer resource with i32 byte offsets
covers the whole cache (§7.2 for caches past that range).

- **One sequence** (`varlen=False`, $B = 1$): Q/O stay `[1, S_q, H_q, d]` and
  `kv_lens[0]` must be $S_k$. Keys must fill whole KV tiles: the padded keys of a
  partial tile would come from stale page rows (or block 0), not the zeros the
  contiguous buffer bound gives. A partial query tile takes the §8.3 ragged path.
- **Packed sequences** (`varlen=True`, any $B$): Q/O are packed
  `[total_q, H_q, d]` with `cu_seqlens_q`; each sequence's KV length is
  `kv_lens[n]` (no `cu_seqlens_kv`). Top-left takes any pair of lengths: each
  sequence's diagonal starts at its first key; under a window $W$ a row at or
  past $\text{kv\_len}_n + W - 1$, and at $\text{kv\_len}_n = 0$ every row,
  sees no key and stores zeros. Bottom-right allows $\text{q\_len}_n \le
  \text{kv\_len}_n$ (prefix caching, chunked prefill) and shifts each sequence's
  diagonal (§8.1). The spec's
  $S_q$/$S_k$ are the maxima and size the grid; query blocks past a sequence's end
  exit at once. Each sequence's tails are bounded in the kernel:
  - Q rows past the sequence load through a buffer resource bounded by the
    packed total (they read the next sequence's queries or zeros) and their
    stores are guarded off.
  - The last KV tile is visited ($⌈\text{kv\_len}/\text{block\_n}⌉$ tiles). Under
    bottom-right its keys past `kv_len` lie above every live row's diagonal (row
    $q$ sees keys up to $q + \text{kv\_len} - \text{q\_len} < \text{kv\_len}$), so
    the causal select drops their scores. Top-left rows past `kv_len` would reach
    them, so there the causal bound is clamped to $\text{kv\_len} - 1$ and that
    tile is kept out of the mask-free loop phases; K needs no other mask.
  - V rows past `kv_len` are not covered by that mask: $P = 0$ times a NaN in a
    stale page row is still NaN. Their DMA offset is pushed past the buffer bound,
    so the copy writes zeros into LDS.

  Packed sequences take `hq_minor_swz`
  (`qb_minor` when the query heads do not split evenly over the XCDs): with the
  sequence as the fastest grid digit, each sequence would run on one XCD.

That holds up to the i32 K/V buffer range that dense and unified share
(`kv_cache_needs_i64_addr`). Past it, `use_i64_kv_addr` (dispatch sets it at selection from
the smallest cache that holds the request; binding raises it if the real cache needs it, never clears it) moves the page into a 64-bit base, as §7.2 does
for the unified kernels: each wave builds one resource per K/V tile over its
page, and only the in-page offset stays 32-bit. The page id is clamped to the
last block first, because an unchecked id in a 64-bit base is an arbitrary
address: a corrupt table reads a real page instead of faulting.

---

## 9. Where the algorithm ends and tuning begins

The math above is fixed and exact: online softmax, the bias/mask order of §1, the
associative split-KV merge. Everything the README tunes — the combo flag bundle,
`waves_per_eu`, `num_warps`, `tile_size`, async-DMA issue order, i64 addressing,
fp8 dequant — changes only **how these steps are scheduled onto gfx950**, never
what is computed. Correctness is pinned by bit-exact parity against Triton and
ULP-level agreement with `ref_paged_attn` (unified paths) / torch SDPA (dense);
for the dense kernel a golden LLVM-IR SHA gate additionally pins that every
tuning change to one variant leaves the others' machine code byte-identical.
Performance is the per-CTA schedule, the 2D-vs-3D occupancy choice, and the
dense default-vs-persistent grid.

---

## 10. Where to go next

- [`README.md`](README.md) — the parity harness, the three-table methodology, the
  prefill-2D optimization history (combo, `waves_per_eu`, i64 addressing, fp8),
  and the substantiated speedups.
- `parity_unified_attention.py` — the canonical parity + benchmark harness
  (default / creative / fmha scenario sets).
- The kernels themselves live in `rocke` (not in this folder): the unified paged
  kernels are `kernels/gfx950/attention_tiled_2d.py`,
  `kernels/gfx950/attention_tiled_3d.py`, and `kernels/common/attention_unified.py`
  (the dispatcher and shared spec); the dense prefill kernel (§8) is
  `kernels/gfx950/attention_dense.py`. Its native twin lives in
  `library/cpp/instances/gfx950/attention_dense*.cpp`. The
  `attention_dense_gfx950` paired emitters compare **construction** of whole
  kernels: ordinary and persistent, including wide DMA, paging, split KV,
  FP8 KV and shape-baked ragged cases. `test_attention_ir_cpp_parity.py`
  separately checks **lowering** from Python-built IR; `rocke_golden_static`
  pins representative Python output. Neither comparison measures GPU numerics.
