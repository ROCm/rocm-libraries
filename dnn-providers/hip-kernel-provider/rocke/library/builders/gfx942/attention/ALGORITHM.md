# gfx942 unified attention, from the math up

A derivation of what the **gfx942 (CDNA3) tiled SDPA-forward** kernels
compute, and *why they are shaped the way they are* — the online-softmax
recurrence, the paged-KV layout the example feeds them, and the CDNA3-specific
matmul choice (the transposed-x8 flash regime) that the harness exercises.

This is written for a reader with a math / CS background who has **not** seen
flash attention before. We start from the definition of attention, derive the
streaming-softmax recurrence that makes it tile-able, and then map that
recurrence onto what the two shipped paths — the **narrow** `16x16x16` default
and the **transposed-x8** flash regime — actually do.

> If you just want to *run* the example, see [`README.md`](README.md). The two
> kernels themselves live in `kernels.gfx942.attention_tiled_2d`
> (prefill) and `..._tiled_3d` (the split-KV decode path); this folder is a
> torch-reference parity + latency harness over them.

---

## 0. Notation

| symbol | shape | meaning |
|---|---|---|
| $Q$ | $S_q \times d$ | query matrix, one $(\text{batch}, \text{head})$ slice |
| $K$ | $S_k \times d$ | key matrix |
| $V$ | $S_k \times d$ | value matrix |
| $O$ | $S_q \times d$ | output (same shape as $Q$) |
| $S_q, S_k$ | scalar | sequence lengths (query, key) |
| $d$ | scalar | head dimension (`head_size`, here 64, 128, or 256) |
| $\tau$ | scalar | softmax scale, $\tau = 1/\sqrt{d}$ |
| $T$ | scalar | the KV tile width (`block_size`, 64 in this example) |

A subscript like $Q_i$ denotes row $i$; $S_{i,:}$ denotes row $i$ of a score
matrix. $\exp$, $\max$ act rowwise.

---

## 1. What attention computes (the specification)

Scaled dot-product attention, for one head of one batch element, is

$$
O = \operatorname{softmax}\!\left(\tau\, Q K^{\top}\right) V,
\qquad \tau = \frac{1}{\sqrt{d}} .
$$

Written one query row $i$ at a time, with the **score vector**
$s = \tau\, Q_i K^{\top} \in \mathbb{R}^{S_k}$ (one score per key):

$$
O_i \;=\; \sum_{j=1}^{S_k} \underbrace{\frac{e^{\,s_j}}{\sum_{j'} e^{\,s_{j'}}}}_{\text{attention weight } a_j}\, V_j .
$$

So $O_i$ is a **convex combination of the value rows**, weighted by how much
query $i$ attends to key $j$. That is the entire mathematical object. The rest of
this document is about computing it **without ever materializing the
$S_q \times S_k$ score matrix** — which for long sequences (the `long_prefill`
group reaches $S=8192$) does not fit in registers or LDS.

---

## 2. The softmax stability trick

Softmax is invariant to subtracting any constant $c$ from every score:

$$
\frac{e^{\,s_j}}{\sum_{j'} e^{\,s_{j'}}}
= \frac{e^{\,s_j - c}}{\sum_{j'} e^{\,s_{j'} - c}}
\qquad\text{for any } c .
$$

In finite precision $e^{s_j}$ overflows for large $s_j$; choosing
$c = \max_j s_j$ keeps the largest exponent at $e^0 = 1$. **The whole difficulty
of flash attention is that we want this max, but we process keys in tiles and do
not know the global max until we have seen every tile.** Section 3 resolves that.

---

## 3. Online (streaming) softmax — the heart of the algorithm

Process the $S_k$ keys in **tiles** of width $T$. For a fixed query row, write
the score sub-vector of tile $t$ as $s^{(t)} \in \mathbb{R}^{T}$. Maintain three
running quantities, updated tile by tile:

- $m^{(t)}$ — the running **max** of all scores seen through tile $t$,
- $\ell^{(t)}$ — the running **denominator** $\sum e^{s - m^{(t)}}$,
- $\mathbf{o}^{(t)} \in \mathbb{R}^{d}$ — the running **un-normalized output**.

**Initial state**: $m^{(0)} = -\infty$, $\ell^{(0)} = 0$,
$\mathbf{o}^{(0)} = \mathbf{0}$.

**Update for tile $t$.** Extend the running max, then form the rescale factor

$$
m^{(t)} = \max\!\big(m^{(t-1)},\; \max_j s^{(t)}_j\big), \qquad
\boxed{\;\alpha^{(t)} = e^{\,m^{(t-1)} - m^{(t)}}\;}\quad (0 < \alpha^{(t)} \le 1),
$$

and apply it before adding this tile's contribution:

$$
\begin{aligned}
p^{(t)}_j &= e^{\,s^{(t)}_j - m^{(t)}} & &\text{(tile weights, current max)}\\[2pt]
\ell^{(t)} &= \alpha^{(t)}\,\ell^{(t-1)} + \textstyle\sum_j p^{(t)}_j & &\text{(rescale old sum, add new)}\\[2pt]
\mathbf{o}^{(t)} &= \alpha^{(t)}\,\mathbf{o}^{(t-1)} + \textstyle\sum_j p^{(t)}_j\, V^{(t)}_j & &\text{(rescale old output, add new)}
\end{aligned}
$$

**Final normalization** after the last tile: $O_i = \mathbf{o}^{(N)} / \ell^{(N)}$.

By induction over $t$, $\alpha^{(t)}$ re-bases every previously-stored term from
"$-m^{(t-1)}$" to "$-m^{(t)}$", so at $t = N$ the max is global and
$\mathbf{o}^{(N)}/\ell^{(N)}$ equals the true softmax output of Section 1. The
streaming computation is **exact**, not an approximation — it never holds more
than one $T$-wide tile of scores at a time. This is what makes attention
$O(S_k)$ memory instead of $O(S_k^2)$, and it is the recurrence both gfx942
kernels implement.

---

## 4. Causal masking and the early-exit

This example is **causal-only for prefill** (the kernel always applies a causal
mask and has no non-causal prefill mode — see `final_shapes_check.py`). Causal
attention forbids a query at position $q$ from attending to keys $k > q$: in the
tile update, $s_j \leftarrow -\infty$ whenever key $j$ is in the future of the
query row, which makes its weight $e^{-\infty} = 0$.

Naively you still compute every score and mask the upper triangle — ~2× the
matmul the math needs. The standard win is to **stop the K-loop early**: a query
tile only needs KV tiles whose lowest key index is $\le$ its largest query
position, so fully-future tiles are skipped entirely. The `final_shapes_check.py`
reference mirrors the kernel's masking with a **bottom-right-aligned** causal
mask (`torch.triu(..., diagonal = kv_len - query_len + 1)`), which is the correct
alignment when $S_q \ne S_k$ — and a known point of divergence from Torch's
`is_causal=True` (top-left aligned), called out in that script's docstring.

**Decode** (`seqlen_q == 1`) is run non-causal: a single query attends to all
keys, which is identical to causal at $q = 1$.

---

## 5. The data layout the example feeds: paged KV

The harness does **not** hand the kernel a dense $[B, H_q, S_q, d]$ tensor; it
maps each dense SDPA problem onto the **paged-KV** layout the production
dispatcher uses (`parity_unified_attention.py::make_inputs`):

- Each batch element becomes one sequence with
  $(\text{query\_len}, \text{kv\_len}) = (\text{seqlen\_q}, \text{seqlen\_k})$.
- The KV cache is `[num_blocks, block_size, kv_heads, head_size]` with
  `block_size = 64`; a per-sequence **block table** is a contiguous,
  non-overlapping run of `block_size`-token blocks, so each sequence's KV working
  set is genuinely distinct.
- Queries are packed `[total_q, heads, head_size]` with a `cu_seqlens_q` prefix
  sum; `seqused_k` carries each sequence's KV length.

`block_size = 64` is chosen to match the gfx942 flash-regime tile ($T = 64$), so
the wide / narrow geometries below apply cleanly. **Grouped-query attention
(GQA)** is expressed by `heads > kv_heads`: a group of `heads / kv_heads` query
heads shares one KV head (the reference `repeat_interleave`s K/V to match).

The launch grid is recomputed exactly as the production dispatcher does —
`grid = (kv_heads, total_num_q_blocks, 1)` (or transposed under the
`use_q_major_grid` flag), `block = (64 * num_warps, 1, 1)` — so the example
exercises the same build + launch plumbing as the provider. The
`use_qblock_reverse` flag keeps that grid and only changes which q-block a
workgroup takes: the last one first, so the heaviest causal tiles start first.
The production selector (`_enable_qblock_reverse`) turns it on for the causal
prefill cohorts whose grid is larger than one resident wave and whose query and
KV lengths match (D128 bf16 and fp16 on the main builders, D256 bf16 on the
D256-lean body); every other shape keeps the ascending order. The example's own
`_build_spec` leaves it off. A launch whose grid has more q-block rows than
`cu_seqlens_q[num_seqs] // block_q + num_seqs` (padded tokens) keeps those extra
rows at their own index, so they return early as they do in the ascending order.

---

## 6. Four matmul schedules: narrow, transposed-x8, D256-lean, GQA head-fold

The recurrence of Section 3 is fixed; the shipped gfx942 paths differ only in
**how the two matmuls ($QK^\top$ and $PV$) are mapped onto the CDNA3 matrix
unit** and how K/V reach it. The harness's `_build_spec` selects between the first
two (narrow §6.1, transposed-x8 §6.2); the third — the D256 lean natural-QK path
(§6.3) — is a *production-dispatcher* path (`_d256_gfx942_fast`), not a harness
`_build_spec` choice.

The fourth (§6.4) is a different kind of change and worth naming as such: the
**GQA head-fold** does not alter either matmul, the atom, or the recurrence. It
changes only **which query rows a workgroup owns**, so that the paged K/V a
workgroup streams is read once per KV head instead of once per query head. It is
also a *production-dispatcher* path (`gfx942_gqa_fold_eligible`), and it is
**default-ON** for its cohort.

### 6.1 The narrow default (`16x16x16`)

In **this harness's** `_build_spec`, every shape that is *not* D128 fp16 uses the
default narrow path: the `mfma_16x16x16` atom, with `num_warps` keyed on
`block_size` (D64 ships `num_warps=4` + `block_m_per_warp=32`; D128 bf16 stays
`num_warps=2`). Scores $S = \tau Q K^\top$ are produced as the MFMA accumulator,
the softmax recurrence runs over them, the probabilities $P$ are staged to LDS
(`P_lds`), and the PV matmul reads them back as the A-operand. This is the
general-purpose path and the one whose LDS footprint the `supports_tiled_2d` gate
models.

> **Note — harness vs production dispatcher.** This narrow/flash split is the
> *harness's* explicit choice (`parity_unified_attention.py::_build_spec` routes
> only D128 fp16 to the flash regime). The production dispatcher's gfx942 fp16
> flash family is broader: `_enable_gfx942_fp16_flash` now admits **D64 fp16 too**
> (`head_size in (64, 128)`), running the same gfx942-legal `32x32x8` atom plus a
> sliced-K / cfvst stack. So when `final_shapes_check.py` runs through the
> production dispatcher (Sections 8–9), a D64 fp16 prefill shape is *not* on the
> narrow path described here — it takes the dispatcher's D64 flash path. The
> bf16 fallback to narrow (Section 6.2) holds in both the harness and the
> dispatcher.

### 6.2 The transposed-x8 flash regime (D128 fp16)

For **D128 fp16**, the harness routes to the flash regime (`use_mfma_32x32x8 = True`
+ `use_transposed_qk_32x32 = True`), which is the central CDNA3 trick. Rather than
computing $S = Q K^\top$, the kernel computes the **transpose**

$$
S^{\top} = K\,Q^{\top}
$$

via the gfx942-legal `mfma_f32_32x32x8_f16` atom (a wider-M MFMA: M=32, N=32,
K-step 8, `<16 x f32>` accumulator). The payoff: the probabilities come out already in the
orientation the PV matmul needs as its B-operand, so $P^{\top}$ stays
**register-resident** and feeds the PV MFMA directly — **no `P_lds` round-trip**.
The output accumulator's LDS region (`Acc_lds`) is epilogue-only and is
backend-aliased into the loop-dead K/V LDS region. Consequences the harness and
provider account for:

- **`use_k_single_buffer`** is set to `num_warps * 32 <= block_size`: when the
  M-tile ($\text{num\_warps} \times 32$) fits the tile width $T$, K is single-buffered;
  wider tiles double-buffer K.
- **`supports_tiled_2d`'s LDS gate over-counts this path** (it assumes `P_lds`
  present + K double-buffered + a full `Acc_lds`), so the harness *skips* the
  generic gate for the flash configs and lets the spec's own `__post_init__` +
  comgr be the arbiters — mirroring the provider's accurate
  transposed-x8 LDS model. The generic gate is applied only to the narrow path.

`use_mfma_32x32x8` is **fp16-only** on this kernel path — the gfx942 spec's
`__post_init__` rejects it for bf16 ("use_mfma_32x32x8 is fp16-only"). Note this
is a *kernel-path* restriction, not a hardware one: gfx942 does have the bf16
`32x32x8` atom (`mfma_f32_32x32x8_bf16` is in the gfx942 MMA catalog and lowers
through the `..._1k` builtin), but the transposed-x8 attention path is only wired
and validated for fp16. That is why D128 **bf16** falls back to the narrow
`16x16x16` path (Section 6.1) rather than the flash regime.

### 6.3 The D256 lean natural-QK path (bf16 prefill)

`head_size = 256` gets its own dedicated body. gfx942 has **no** fast D256 route
on the two paths above: the wide-flash gate (`_enable_gfx942_bf16_flash`) excludes
`head_size == 256`, and the narrow `16x16x16` fallback overflows the 64 KB LDS at
any competitive tile. When the D256 body was folded into the shared D128
sliding-window kernel during an earlier routing consolidation it inherited that
path's heavier memory schedule (K **and** V staged + double-buffered, a 3-way
masked loop-split, a K prefetch pipeline) — machinery a D256 prefill does not
need — and regressed below the standalone kernel it replaced, losing to the
reference. The fix is a **self-contained lean builder**
(`_build_gfx942_4warp_gqa_lean`, reached from `build_gfx942_4warp_gqa` for
`head_size == 256`) that keeps only what D256 needs.

It is a **natural-QK** schedule — it computes $S = Q K^{\top}$ *directly* (the
narrow orientation of §6.1), **not** the transposed $S^{\top} = K Q^{\top}$ trick
of §6.2 — on the gfx942-legal bf16 `mfma_32x32x8` atom, laid out for the 4-wave64
/ `BLOCK_M = 128` workgroup (`block = (256, 1, 1)`). The data movement is the lean
part:

- **K and Q stream direct from global memory into registers** — no K/Q LDS
  staging, no prefetch pipeline.
- **V is the only operand in LDS.** A single-buffer `V_lds` of `[BN, HD] = [64,
  256]` is filled once per KV tile and read back as the PV A-operand. Single-buffer
  means the tile loop needs **both** barriers around the fill: a **WAR** barrier
  before the stores (the previous iteration's PV reads of `V_lds` must finish
  before this tile overwrites it) and the **RAW** barrier after (the stores must be
  visible before PV reads them).
- **One masked key-loop** over `BN = 64`-key tiles — a single bottom-right causal +
  varlen mask (§4) with the early-exit `kvend = min(causal_tile, klen_tile)`, not
  the D128 path's 3-way masked/interior/tail split. The 2-wave max/sum reductions
  go through `ds_bpermute` (lane `xor 32`).
- **Both softmax exponentials use `exp2_fast`** — the rescale $\alpha = 2^{\,(m_{t-1}-m_t)}$
  and the per-key weight $p = 2^{\,(s - m_t)}$. Both exponents are $\le 0$ **by
  construction** (running max subtracted), which is exactly the domain the
  range-reduction-free intrinsic is valid on. This is the D256-only site; the
  §6.1/§6.2 copies are untouched.

**Why it is faster.** The D256 path is latency/memory-bound, not compute-bound, so
the win is issuing fewer global-memory ops for the same matmul/softmax work: the
lean body stops paying for the D128 kernel's prefetch/scheduling overhead that
bought nothing at D256. `exp2_fast` then collapses the multi-instruction
range-reduced exponential to one VALU op and relieves register pressure enough to
drop a scratch spill the fuller exponential forced. (Ratios vs the reference /
AITER live in the gate docstring; absolute throughput is on the protected results
page per `AGENTS.md`.)

**Scope / how it is selected.** The cohort is exactly `_d256_gfx942_fast`: gfx942,
**bf16**, `head_size == 256`, **causal prefill** (`sliding_window == 0`,
`max_seqlen_q > 1`), `block_size in {16, 32}`, none of the feature flags
(fp8/softcap/sinks/alibi/qq-bias), and i32-addressable KV (caches $\le$ 2 GiB).
Anything outside that cohort falls back to the default builder. The body itself
guards `head_size == _4WGQA_LEAN_HEAD_SIZE` **and** `sliding_window == 0`, raising
`NotImplementedError` otherwise. The head-size guard is a **real limit** of the
lean body, not merely a validation gate: most head-dim extents derive from
`head_size`, but the V-staging stride is hardwired to the 256-wide row, so a
different head size would compute wrong offsets — those sizes are served instead by
the general 4-warp body (the D128 branch, whose V-fill derives the stride from
`BN·HD`) and the default tiled builder. Correctness is otherwise the same online-softmax
recurrence (§3), bottom-right causal mask (§4), and paged-KV layout (§5), gated by
the fp32 reference (§10) on real gfx942.

> The same `build_gfx942_4warp_gqa` builder also serves the **D128
> sliding-window** cohort (`_d128_gfx942_swa_fast`) through its non-lean branch;
> that branch keeps the fuller D128 schedule (K **and** V staged, double-buffered
> at `block_size ≤ 32`) and adds the windowed mask / windowed KV-skip. Only
> `head_size == 256` takes the lean body above. Part of that D128 cohort also
> takes the **head-fold** of §6.4, which changes the row ownership of that same
> body rather than the body itself.

### 6.4 The GQA head-fold (D128 sliding-window bf16)

In grouped-query attention several query heads share one KV head. The shipped
cohort here is 32 query heads over 8 KV heads, so `num_queries_per_kv = 4`.

**The problem.** Without the fold, one workgroup owns **one query head**:

```
grid = (num_query_heads, total_q // 128 + num_seqs, 1)   # block_m = 128
```

The 4 query heads that share a KV head are therefore 4 *separate* workgroups,
and each one streams the same paged K and V. The same bytes cross the HBM
(High Bandwidth Memory — the off-chip DRAM) interface up to 4 times, with reuse
only by luck of L2 residency.

**The fold.** Pack those 4 heads into one workgroup's 128-row M-tile, as 32
tokens × 4 heads instead of 128 tokens × 1 head:

```
row m  ->  token = qbase + m // FOLD_HEADS ,  head = kv_head * GQAG + m % FOLD_HEADS
grid   =  (num_kv_heads, total_q // 32 + num_seqs, 1)
```

`FOLD_HEADS = 4` and `TOKBLK = 128 // FOLD_HEADS = 32`. KV is now read **once per
KV head**. The inverse map recovers `m` at the O-store, so the output layout is
unchanged.

**Parallelism is preserved**, which is why the smaller token tile is affordable.
At `total_q = 8192`, one sequence:

| | grid.x | grid.y | workgroups |
|---|---:|---:|---:|
| unfolded | 32 | 8192/128 + 1 = 65 | 2080 |
| folded | 8 | 8192/32 + 1 = 257 | 2056 |

The 4× cut in `grid.x` is paid back by the 4× rise in `grid.y`. The occupancy is
the same; only the KV traffic changes.

**`FOLD_HEADS` is tile geometry, not the GQA ratio.** They are equal only because
the predicate pins `num_queries_per_kv == 4`. A 4:1 fold needs 4 × 32 = 128 rows,
which is exactly the tile; an 8:1 fold would need 8 × 32 = 256 rows, which the
tile cannot hold. Widening the cohort therefore requires re-deriving the row
split, not just relaxing the predicate — so `build_gfx942_4warp_gqa` **raises** on
`GQAG != FOLD_HEADS` rather than silently corrupting addresses.

**Scope / how it is selected.** One predicate,
`gfx942_gqa_fold_eligible(head_size, num_queries_per_kv, sliding_window, dtype,
block_size)`, drives **both** the builder and the launch grid — they must agree or
the kernel and its grid describe different tiles. The cohort is `head_size == 128`
**and** `num_queries_per_kv == 4` **and** `sliding_window > 0` **and** `bf16`
**and** `block_size <= 32`. Every other shape keeps the unfolded path. fp16 is
excluded as a *measurement* boundary, not a structural one: the fp16 atom has the
same `32x32x8` geometry, but only bf16 has an A/B behind it.

All five predicate inputs are already components of `_tiled_cache_key`, so the
cache key stays faithful without carrying a separate fold flag.

**Measured.** `gqa_head_fold_bench.py` in `prefill/` A/Bs the fold against the
same kernel with the predicate forced false — same builder, so the baseline arm is
the exact pre-fold kernel. bf16 D128 GQA 32/8, `sliding_window = 4096`, block sizes
16 and 32, seqlens 512-16384, ROCm 7.13, two different gfx942 parts:

| gfx942 part | range over 12 points | at seqlen >= 4096 |
|---|---|---|
| part A | +5.2% to +21.3% | ~5.3% |
| part B (different memory topology) | +0.6% to +13.1% | ~4.0-4.2% |

**No regression at any point on either part.** Quote the part with the number: the
fold removes memory traffic, so how much wall clock that buys depends on the memory
system being relieved. The headline to carry is the sustained figure — **~4-5% at
the long sequence lengths that dominate prefill** — not the short-sequence peak.

Numerically the fold is **exact** — at seqlen 16384 the folded and unfolded kernels
agree to `max_abs = 0`, as they must, since the fold only repacks rows. The case
study (`gqa_head_fold_case_study.md`) records the full per-part table, the traffic
counters, and the dead ends.

---

## 7. The wide4 default vs the L4 contrast

Within the D128-fp16 flash regime, the harness reproduces the two geometries the
provider ships and demonstrates the difference explicitly (this is the point of
`parity_unified_attention.py`, per its docstring):

| config | `num_warps` | workgroup | K buffering | when |
|---|---:|---:|---|---|
| **wide4** | 4 | 256 threads | double-buffered (`32·4 > 64`) | the provider's analytic default for qualifying D128 fp16 |
| **L4**    | 1 | 64 threads  | single-buffered (`32·1 ≤ 64`) | the `HIPDNN_GFX942_FLASH_WIDE=0` contrast |

The important subtlety the docstring records: **wide4 is the *provider's*
analytic default, not the DSL spec's default.** A spec built with no flash knobs
lands on L4 (WG=64). So `parity_unified_attention.py` sets `num_warps=4` (+
`use_mfma_32x32x8` / `use_transposed_qk_32x32` / `use_k_single_buffer=False`)
*explicitly* to reproduce the shipped peak; `HIPDNN_GFX942_FLASH_WIDE=0` selects
the L4 geometry for an A/B. `HIPDNN_GFX942_FLASH_WIDE=2` selects an intermediate
wide2 (`num_warps=2`, WG=128, `BLOCK_M = 32·2 = 64 ≤ T`, so K single-buffers).

---

## 8. The decode path (3D split-KV)

Decode (`seqlen_q == 1`) is structurally different: there is one query row but a
long KV sequence, so parallelism comes from **splitting the KV dimension** across
threadgroups (the `attention_tiled_3d` path) and combining the partial
softmax-weighted outputs. The harness routes decode through the production
dispatcher `run_unified_attention_torch(..., backend="auto")`
(`final_shapes_check.py`), which selects the 3D path and — for the
overhead-dominated decode regime — can engage an internal CUDA-graph replay
(Section 9).

The segment kernel has the same structure as on gfx950: the transposed
$S^{\top} = K\,Q^{\top}$ layout with one $(m, \ell)$ per lane, $P$ kept in registers
as the B operand of $O^{\top} = V^{\top} P^{\top}$, $Q^{\top}$ read from LDS once, a
single V LDS slot, and native `exp2` (see
[gfx950 §5.1](../../gfx950/attention/ALGORITHM.md#51-inside-the-segment-kernel)). What
differs is the ISA-level pieces and the K/V feed.

### 8.1 What differs from gfx950

- **Narrow atoms.** There is no wide-K `mfma_f32_16x16x32` f16/bf16 atom, so QK and
  PV both run on `16x16x16` with a K-step of 16, and PV takes one 16-token block per
  MFMA.
- **V without a transpose read.** gfx942 has no `ds_read_*_tr_*`, the transposing LDS
  read gfx950 uses for $V^{\top}$
  ([§5.1 there](../../gfx950/attention/ALGORITHM.md#51-inside-the-segment-kernel)), so
  the $V^{\top}$ operand of PV is built from strided LDS loads of the row-major V slot.
- **Cross-lane steps.** A row's max and sum reduce over lanes $l$, $l \oplus 16$,
  $l \oplus 32$, $l \oplus 48$ with `ds_swizzle` (xor 16) and then `ds_bpermute`
  (xor 32); there is no `permlane32_swap`.
- **Tile override.** `tile_size_override` is a divisor of the page size here
  (sub-page tiles); on gfx950 it is a multiple (multi-page tiles).

### 8.2 The K/V feed

Two loaders fill the K/V LDS tiles (fp8 K/V has its own), and they produce
bit-identical outputs:

- **Wide feed** (`use_wide_kv_load`, the default for paged fp16/bf16 K/V up to head
  size 128): each lane loads 16 bytes into registers and stores them to LDS at once.
  That is four times fewer load instructions than the 4-byte async copies, so less VMEM
  issue pressure on the memory-bound decode segment. Its copies overlap only if the
  compiler schedules the loads ahead of the stores: LLVM 22 does, but at head size 256
  (more chunks, high register pressure) LLVM 23 serializes them.
- **Async DMA** (`buffer_load … lds`, one dword per lane): used above head size 128,
  for strided K/V (which never takes the wide feed), and whenever the wide feed is
  switched off. It does not depend on the compiler's schedule.

The K/V LDS swizzle and the wave page-id window work with either loader (the wide
loader stores the permuted chunks, the async copies fetch permuted source chunks, as
on gfx950). Their default selectors, `_kv_lds_swizzle_3d` and `_wave_page_id_load_3d`
(see the [Knob reference](../../common/README.md#knob-reference)), depend on the feed:
at head size 64 and 128 the swizzle follows the wide-feed decision and the page-id
window follows the swizzle for page-sized tiles (at head size 128 with a `block_size`
of 32 or more the default tile is half a page, so by default the swizzle is on and the
window off), so `HIPDNN_GFX942_3D_WKV=0` turns all three off there; at head size 256
(async copies) the swizzle is on only together with the page-id window, because alone
it is slower under some compilers.

### 8.3 The decode split rule

Same idea as on gfx950
([§6.1 there](../../gfx950/attention/ALGORITHM.md#61-how-many-segments-the-decode-split-rule),
which also defines CUs and "KV tokens"), different constants. With
$w = \text{num\_seqs} \cdot \text{num\_kv\_heads}$ workgroups per segment, it applies
when every sequence has one query token, K/V is fp16/bf16 (paged or strided, with
`block_size` 16), the head size is 64 or 128, there is no sliding window and no
explicit `target_ctas`, and either $w \ge \text{CUs}/16$ or there are fewer than 8K KV
tokens. Then

$$
\text{segments} = \max\!\Big(2,\ \min\big(\lfloor k\,\text{CUs} / w \rfloor,\ \text{cap}\big)\Big),
\qquad k = 4\ (k = 6 \text{ at head size } 64),
$$

with $\text{cap} = 64$ below 8K KV tokens and 128 from 8K. For example, on 304 CUs, 4
sequences with 8 KV heads at head size 128 and 16K KV tokens give $w = 32$; since
$w \ge 304 / 16 = 19$ the rule applies despite the long KV, and it gives
$\lfloor 4 \cdot 304 / 32 \rfloor = 38$ segments (a row of the
[split-rule test](../../../tests/test_attention_tiled_3d_decode_split.py)).

The rule's counts above 64 occur only at head size 64 (at most 96, because
$w \ge \text{CUs}/16$ at long KV), where the reduce kernel does not serialize its loads.

Head size 256 is outside the rule but has a decode count of its own (every sequence has
one query token, K/V is fp16/bf16 with `block_size` 16, no sliding window, no explicit
`target_ctas`): about two workgroups per CU (half of head size 128's four (head size 64
uses six), because its LDS footprint halves the resident workgroups), and at least two
pages per segment:

$$
\text{segments} = \max\!\Big(2,\ \min\big(\lfloor 2\,\text{CUs} / w \rfloor,\ 128,\ \lfloor \text{KV tokens} / 32 \rfloor\big)\Big).
$$

On 304 CUs, 1 sequence with 8 KV heads gives $w = 8$ and 76 segments at 2432 KV tokens
or more (fewer KV tokens lower it to $\lfloor \text{KV tokens}/32 \rfloor$). Unlike the
rule's counts, this one reaches the range where the reduce kernel unrolls its segment
loop into one load wait per load: $w = 6$ to 9 gives 101, 86, 76 and 67 segments from
3232 KV tokens, which serialized under LLVM 22
([case study §4](../../common/attention_3d_decode/CASE_STUDY.md#4-caveats-and-honest-losses)).

Outside the scope (fp8 K/V, a sliding window, an explicit `target_ctas`, a `block_size`
other than 16, non-decode problems, and $w < \text{CUs}/16$ with 8K or more KV tokens)
the count is what `_num_segments` gave before the series: the prefill-derived formula,
clamped for some head sizes and KV lengths. For decode without a sliding window, the
clamp's ceiling counts one q-block per sequence, as the decode grid launches them,
instead of the prefill upper bound; at 16 query heads per KV head (one query row per
q-block) that doubles the ceiling, up to its cap of 128. For few
workgroups at long KV those counts measured as good. `_num_segments` and its scope helper
`_gfx942_3d_decode_ctas_per_segment`
([`attention_unified.py`](../../../kernels/common/attention_unified.py)) are the source
of truth for the constants; the split-rule test pins the rule, and
[`test_attn_decode_route_3d.py`](../../../tests/test_attn_decode_route_3d.py) pins the
head-size-256 count and the decode clamp.

The gfx942 parity harness
([`prefill/parity_unified_attention.py`](prefill/parity_unified_attention.py)) builds and
launches only the 2D tiled kernel, from an explicit spec at `block_size` 64, so it never
runs this path. The decode benchmark
([`benchmark_decode_live.py`](../../../benchmarks/gfx942/attention/decode/benchmark_decode_live.py))
with [`decode_shapes.json`](../../../benchmarks/gfx942/attention/decode/decode_shapes.json)
(`block_size` 16) reaches the rule but does not check outputs. How to print the count and
tile a shape gets, the GPU numerics, per-lever outcomes, caveats and the replay recipe are
in the [case study](../../common/attention_3d_decode/CASE_STUDY.md).

---

## 9. Host overhead and the graph heuristic

For tiny kernels (decode, short prefill) the per-launch **host** cost (Python
dispatch + kernarg pack + `hipModuleLaunchKernel`) is a large fraction of total
time, so CUDA-graph replay — which removes exactly that host cost — pays off. The
dispatcher encodes this in `_recommend_graph_replay(problem)`
(`attention_unified.py`), verified to return:

| regime | rule | graph? |
|---|---|:---:|
| decode | `max_seqlen_q == 1` | yes (3D) |
| short prefill | `max_seqlen_q <= 768` | yes (2D, or 3D if routed there) |
| long prefill | `max_seqlen_q > 768` | no (kernel-bound; overhead is noise) |

Feature-flagged problems (sinks / alibi / qq-bias / softcap / sliding-window /
fp8) are excluded. The internal graph is engaged only when the caller is **not**
already capturing (a framework that graphs the whole forward takes precedence),
and is toggled by `HIPDNN_GFX942_2D_GRAPH` / `HIPDNN_GFX942_3D_GRAPH` (both
default-on). `final_shapes_check.py` measures each shape in **two** modes — eager
(host + kernel) and graph (kernel-only, host overhead removed symmetrically) — so
a CK-vs-Torch gap can be attributed to kernel time vs launch overhead.

---

## 10. Numerical correctness gate

Both scripts gate the kernel output against an **fp32 paged reference**
(`ref_paged_attn`): gather the per-sequence K/V from the block table,
`repeat_interleave` for GQA, score in fp32, apply the bottom-right causal mask,
softmax, and weight $V$. The tolerance is `max_abs <= 2e-2` (fp16) / `4e-2`
(bf16) — wide enough to absorb the fp16/bf16 MFMA accumulation order, tight
enough to catch a real layout or masking bug. No latency number is reported for a
kernel that fails the gate.

---

## 11. Where the algorithm ends and tuning begins

The recurrence (Sections 3–4) and the paged layout (Section 5) are fixed; the
choices in Sections 6–9 — the matmul orientation, the wide4/L4 geometry, K
buffering, the grid transpose, and graphing — change only *how* the fixed
computation is mapped onto CDNA3, never *what* is computed. Correctness is pinned
by the fp32 gate (Section 10); the rest is the per-shape schedule the harness lets
you A/B through the documented `HIPDNN_GFX942_*` environment variables.
