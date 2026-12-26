# gfx942 dense flash-attention prefill (`attention_dense`)

Port of the gfx950 dense prefill kernel (PR #9480) to **gfx942 (CDNA3)**.
This folder mirrors the gfx950 layout (`builders/gfx950/attention/prefill/`): the
kernel body lives in `kernels/gfx942/attention_dense.py`; this builder owns the host
path (spec → compile → launch → SDPA parity + benchmark).

## Status

**Shipped.** `build_attention_dense(arch="gfx942")` emits the tuned body: 32×32×8 atom
+ K-loop doubling, transposed-QK, conflict-free V at D128 fp16, `exp2_fast` +
fused softmax rescale, per-config `waves_per_eu`, the D64 K-bank-conflict pad, and
both the default and persistent (grid-stride) launch variants. Validated against an
fp32 SDPA reference across the in-scope cohort on **both** gfx942 parts (228-CU and
304-CU), 0 register spill within the VGPR/LDS budget.

The tuning is **per (head_size, dtype)**, not global — see the lever table below for
which config gets which lever and why. The levers do **not** all default off, and the
split matters when you build a spec by hand:

- The D64 K-bank-conflict pad is **ON by default**. It is the shared
  `AttentionDenseSpec.lds_k_group_pad`, whose default is 8, so a directly-built D64
  spec already carries it — the `kpad8` token in the kernel name is what says so. Set
  the field to `0` to get the unpadded layout; that is also how the lever is A/B'd.
- The gfx942-private knobs (`block_m`, the two LDS pads, the `use_cfvst` /
  `use_exp2_fast` overrides, `iglp`) are flat fields on `Gfx942AttentionDenseSpec`,
  a frozen subclass of the shared `AttentionDenseSpec`. They all default to their
  shipped values, and the tri-state ones default to `None` = "ask the policy". A
  caller that passes a plain `AttentionDenseSpec` is promoted to the subclass at
  those defaults, so it emits byte-identical IR under a byte-identical kernel name.

The gfx950 golden is untouched either way: this is a separate kernel module emitting
its own symbol against its own fixture, not an arch branch in the gfx950 file.

Still rejected with a structured reason by `supports_attention_dense`: varlen and ragged.
A sliding window that leaves query rows no key (`seqlen_q - seqlen_kv >= W`, or a last
query block whose window starts past `seqlen_kv`) is supported: those rows write O = 0,
with or without sinks or the LSE output.
Q, K, V and O are logical `[B, S, H, D]` views of any storage layout the host admits,
through the twelve [launch-time stride arguments](../../../../../platform/dsl_docs/instances/attention.md#launch-time-strides) (that section
owns the contract and the admission rules). On gfx942 the default and persistent grids and
the KV-segment grid read them; the opt-in `v_reg_prefetch=1` and `lds_num_buffers=2`
pipelines, the paged body, the additive-bias bodies and the fp8 K/V-cache bodies
(`kv_storage_dtype`, whose sync-dequant loader reads a flat packed element offset and
whose K/V are 1 byte each) launch packed tensors only. The
measured cost of the strides against the baseline kernels on gfx942 and gfx950 and the
strided-layout catalog sweep are in
[the case study](../../../gfx950/attention/prefill/dense_attention_launch_time_strides_case_study.md)
in the gfx950 prefill folder (it covers both architectures).
Sliding-window and attention sinks are supported, alone or combined. Paged K/V runs on
the default grid for the shared spec's paged cohort, with the same per-wave block-table
lookup as gfx950; paged V always takes the async-DMA path, never conflict-free V. Sinks seed the
online-softmax state once per work item (`m = sink * log2(e)`, `l = 1`) before the KV
loop and add a trailing `sink_ptr` ([Hq], q dtype) kernel argument. The
deferred-findings backlog lives in the optimization plan for this port, which is kept
outside the repo.

### Gain over the unified-attention baseline

Relative gain of this kernel over the in-tree unified attention path
(`attention_tiled_2d`, the `unified_2d` / `dense_pipe` family). Same HIP-event timer,
same inputs, same fp32 paged reference for both arms, all cells `PASS` at that
reference; one run on a 304-CU gfx942 part. Every cell is a **ratio**, so per
`AGENTS.md` the absolute throughputs stay in the protected results page.

Both arms run the config that actually **ships**: dense builds its spec through the
production dispatch factory (`dispatch/attention/gfx942_dense.py::tuned_base_spec`, so the
measured binary carries the shipped `waves_per_eu` / `d64_kpad` / persistent
decision), and the baseline takes `wide4`, `narrow` or `narrow_d64` as
`attention_tiled_2d` selects for that shape.

| config | vs unified attention | sequence lengths |
|---|---|---|
| bf16 D128 | **+63 % → +244 %** | 2048 → 8192 |
| fp16 D128 | **+65 % → +146 %** | 2048 → 8192, plus MHA16 at 4096 |
| fp16 D64 | **+79 % → +144 %** | 2048 → 8192 |
| bf16 D64 | **+48 % → +112 %** | 2048 → 8192 |

Every config wins at every measured length, and the margin grows with sequence length
— the persistent grid turns on at the long end, and the causal work per tile rises
faster than the fixed overhead. (Measured before the current block orders; the default
spec now goes persistent at D128.) Two things worth knowing about how to read the table:

- **The D64 rows moved a long way, and the D64 K-bank-conflict pad is why.** An
  earlier comparison, run before the pad was adopted, measured D64 at −17 % (fp16,
  short) to +29 %. Re-running with the pad in place is what removed the regression: an
  explicit ON/OFF A/B in the same harness puts it at **1.88–2.13× (fp16)** and
  **1.72–1.86× (bf16)** on the D64 path alone, matching the independent cross-part
  figure recorded when the lever was adopted. A benchmark that hand-builds its spec
  will silently miss a lever like this; building it from the dispatch factory is what
  keeps the measured config and the shipped config the same thing.
- **fp16 D128 is now measured against a stronger baseline than before**, which is why
  its low end reads lower than an older number would suggest. `attention_tiled_2d`'s
  shipped `wide4` config used to overflow the 64 KB LDS and fail codegen at llvm22,
  forcing the comparison onto a fallback vehicle; it builds now, so the baseline got
  faster while dense did not move. The ratio fell; nothing regressed.

D64 remains the VGPR-bound regime described under *Problem category* — `waves_per_eu`
reaches 2 WG/CU for bf16-D64 but not fp16-D64 — so a `waves_per_eu` re-tune stays a
named follow-up, now as upside rather than as a fix for a deficit.

## Scope

gfx942 only · forward-inference prefill · dense causal or full, optional SWA, sinks,
LSE and fp32 additive bias (no paging)
· bf16 + fp16 Q/O · optional fp8 e4m3 K/V cache in gfx942's own FNUZ dialect, with
per-tensor `k_scale`/`v_scale` (default grid, packed operands, no persistent, paged,
ragged, varlen, sinks, bias or conflict-free transposed V). That refusal set is
shared with gfx950 apart from the transposed V, and is stated once in
[SUPPORT_MATRIX.md](../../../../../platform/python/rocke/instances/SUPPORT_MATRIX.md)
· head dims **D64 & D128** · MHA + GQA incl. non-power-of-2 (40/8, 28/4)
· default **and** persistent grids. D256 is out of scope — it is served by its own
wide-atom candidates.

`block_n` must divide the 256-row query tile, `block_n` over the 8 waves must give a
whole number of DMA row-groups, and `K_lds + V_lds` must fit the 64 KB gfx942 LDS —
all enforced by `supports_attention_dense`, so `supports(spec)[0] is True` implies
`build_attention_dense(spec)` succeeds. That equivalence is what stops dispatch from
selecting a spec it cannot build.

### Optional LSE through the direct runner

LSE (log-sum-exp — the logarithm of the softmax denominator) is a compile-time
opt-in on `Gfx942AttentionDenseSpec`, with the same contract as the gfx950 dense
kernel. The caller allocates a contiguous FP32 `[B, Hq, Sq, 1]` buffer on the
inputs' device; the runner still returns only `out`.

```python
import torch
from kernels.gfx942.attention_dense import (
    Gfx942AttentionDenseSpec,
    run_attention_dense_torch,
)

spec = Gfx942AttentionDenseSpec(
    batch=1, seqlen_q=512, seqlen_kv=512,
    num_query_heads=32, num_kv_heads=8, head_size=128,
    causal=True, dtype="fp16", emit_lse=True,
)
lse = torch.empty((1, 32, 512, 1), dtype=torch.float32, device=q.device)
run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=128**-0.5)
```

Values are natural-log FP32. A row with no allowed key (only possible with a sliding
window shorter than the distance to the last key) writes exact-zero output and
`LSE=-inf`. With the flag off such a row also writes exact-zero output, and the kernel
carries no LSE stores. The LSE buffer must not
overlap any input or the output; supplying it with the flag off is an error. The
dispatcher exposes it as `AttentionRequest(emit_lse=True)` pinned to `gfx942_dense`,
with the buffer passed as `tensors["lse"]` to `bind_torch`; hipDNN serves it through the
`emit_lse` variants of `hipkernel:Gfx942AttentionDense` (see the
`gfx942_attention_dense` descriptor README).

### Optional ALiBi

`use_alibi=True` adds the ALiBi term `slope(h) * (j - i)` to the scaled scores before
the mask (hipDNN semantics). The kernel reads a caller FP32 `[Hq]` tensor passed as
`alibi_slopes=` to `run_attention_dense_torch`, or, when none is passed (a null
`alibi_slopes_ptr`), computes hipDNN's slopes from the query head count; one binary
serves both.
`i` and `j` are the query and key token indices (top-left positions) and `h` the query
head; with `emit_lse=True` the LSE includes the term.
hipDNN defines ALiBi on the top-left diagonal only, so bottom-right causal with ALiBi
refuses `emit_lse` (its LSE would depend on that choice; O does not). With the flag off the emitted kernel is
unchanged. Sinks need a top-left causal mask; paged and packed (varlen) inputs
and an additive bias (`use_additive_bias`, below) are refused. The dispatcher
exposes it as `AttentionRequest(use_alibi=True[, use_alibi_external_slopes=True])`; the
second flag says the caller passes slopes as `tensors["alibi_slopes"]` to `bind_torch`
and selects the same kernel.
The ALiBi bodies read the launch-time Q/K/V/O strides under the same rule as the
plain ones, so strided layouts need no ALiBi-specific handling.
How the term enters the scores is the spec's `alibi_mode`: `"auto"` (the default)
takes the measured pick for the body and shape, or name a mode from `ALIBI_MODES` in
`library/kernels/common/_attention_alibi.py`. The kernel name and launcher cache key
carry the resolved mode, so `"auto"` and its pick share one kernel.

### Optional additive bias through the direct runner

The [dense additive bias](../../../../../platform/dsl_docs/instances/attention.md#dense-additive-bias) (formula, arguments, layout, size
limit, masking values, packed Q/K/V/O) is a compile-time opt-in on the gfx942 dense
spec, `use_additive_bias=True`, served by both grids (the default and the persistent one).

```python
spec = Gfx942AttentionDenseSpec(
    batch=2, seqlen_q=512, seqlen_kv=512,
    num_query_heads=32, num_kv_heads=8, head_size=128,
    causal=True, dtype="bf16", use_additive_bias=True,
)
# One bias row per (batch, query head, query): [B, Hq, Sq, Skv]. Any leading axis may
# be 1 to broadcast, e.g. a [1, 1, 1, 512] key-padding row shared by every query.
bias = torch.zeros((2, 32, 512, 512), dtype=torch.float32, device=q.device)
run_attention_dense_torch(
    spec=spec, q=q, k=k, v=v, out=out, additive_bias=bias, scale=128**-0.5,
)
```

- **Composes with** every mask the kernel serves (none, top-left and bottom-right
  causal, sliding window), sinks and LSE, fp16/bf16, D64/D128, and both grids; not
  with ALiBi (the spec refuses `use_alibi` with `use_additive_bias`).
- **Refused** by `supports_attention_dense`: the KV-segment split (`kv_segments > 1`;
  its segment store skips the bias epilogue), the opt-in K double-buffer / V
  register-prefetch pipeline (`lds_num_buffers=2`, `v_reg_prefetch=True`; the bias
  load queues behind the next tile's loads, and the prefetch variant keeps V in
  registers across it) and paged K/V. As without a bias, varlen and ragged specs are
  refused too: every row and key a bias kernel visits is inside the bias, which is why
  its loads need no mask.
- **Load width.** `use_bias_x4` picks how the bias is read: `True` reads four keys per
  16-byte load (element-aligned only; one pointer per KV tile, the offsets folded into
  the load immediates), `False` one key per load, and `None` (default) asks the policy
  (`_use_bias_x4`), which picks the 4-wide loads for every bias body; its docstring
  gives the reasons and the register-spill check behind them, with the compiler and the
  method. Both forms add the same scores bit for bit. The kernel name tags an explicit
  value only when it differs from the policy (`bx41` / `bx40` after `addb`), so a policy
  change alters the code under an unchanged `_addb` symbol.

Through the dispatcher, set `use_attn_bias=True` (fp32 only: `attn_bias_dtype="f32"`)
on an `AttentionRequest` pinned to `gfx942_dense` (a `layout="dense"` request routes
there too) and pass the bias as `tensors["attn_bias"]`. The factory keeps the KV-segment
split off a bias request. A bias request over equal lengths with a full or causal band,
no sliding window and no sinks (LSE allowed) is built on 128-row query blocks on the
non-persistent grid, with a 32-key tile at D128 and a 64-key tile at D64, the work-decode
order that follows the mask, and the waves-per-eu of the other configs at bf16 D64: the
default geometry measured slower with a bias. fp16 at D64 under a causal band is the
exception: it measured no clear gain there, so it keeps the default geometry. Every other
bias request keeps the default geometry. The geometry was measured as a paired A/B of the
bias geometry against the default one, both with 4-wide bias loads, at D64 and D128, bf16
and fp16, causal and unmasked, equal long and mid sequence lengths, on a 304-CU gfx942 at
LLVM 20, 22, 23 and 24. No in-tree harness re-measures it yet: the A/B
harness (`library/benchmarks/common/attention_dense_strided_ab.py`) has no bias mode. hipDNN serves the bias through the `_addb` variants of
`hipkernel:Gfx942AttentionDense` (see the `gfx942_attention_dense` descriptor README).

## Why a separate kernel (not an arch branch in the gfx950 file)

The gfx950 body bakes in CDNA4-only primitives; the algorithm genuinely diverges on
CDNA3, so the DSL convention (`dsl_docs/architecture/multi_arch_data_layout.md`) puts
it in a per-gfx module. This also keeps the gfx950 golden IR byte-identical by
construction. The CDNA3 deltas:

| Concern | gfx950 (CDNA4) | gfx942 (CDNA3) |
|---|---|---|
| MFMA atom | `mfma_f32_32x32x16` (K=16) | `mfma_f32_32x32x8` (K=8) → 2× per K=16 tile, A/B repack; **C-layout identical** |
| Conflict-free V | `ds_read_b64_tr_b16` (transpose read) | **no `ds_read_tr16`** → `perm_b32` store-path transpose |
| Cross-half exchange | `permlane32_swap` | **absent** → `perm_b32` / `ds_bpermute` |
| LDS / CUs | 160 KB, one CU count | 64 KB, two CU counts (228 / 304) → retune occupancy, `num_persistent` |
| Tile barrier | bare `s_barrier` is safe (NBUF=2 double buffer) | single buffer → the tile barrier **must** drain `lgkmcnt` (`sync_lds_only`) |

## Problem category (drives the optimization order)

**This kernel is occupancy-bound / MFMA-starved.** Not compute-bound, not
bandwidth-bound, and — importantly — **not** LDS-bank-conflict-bound, which is what the
inherited `attention_tiled_2d` framing assumed. rocprof PMC counters put mean occupancy
at a small fraction of the per-CU wave slots while the MFMA pipe sits far below the
compute-bound threshold, with L2 hit rate and memory-unit stall both ruling out the
memory path.

Two consequences worth stating explicitly, because both were mis-read at some point in
this port:

- The runbook's bottleneck decision tree short-circuits on low occupancy *first*, so
  the LDS-bound branch is structurally unreachable here regardless of conflict rate.
- `LDSBankConflict` counts conflicts **per LDS-active cycle**, so conflict-free V
  *raises* the rate while *lowering* the cost. Reading that rate as a bound is the trap
  that kept the LDS-bound framing alive.

The dominant remaining lever is therefore **occupancy** — getting a second workgroup
resident at D128, which needs an LDS cut and a register-floor cut *together* — plus
grid shape at small sequence lengths. Per `AGENTS.md`, measured counters, utilisation
and per-lever deltas are recorded outside the repo: see the optimization plan for this
port and the protected results page.

## Lever record (gfx950 dense → gfx942, plus gfx942-only experiments)

Every lever evaluated for this port, with its verdict. Impact is qualitative;
magnitudes live outside the repo per `AGENTS.md`.

### Adopted

| Lever | Config | Mechanism | Verdict |
|---|---|---|---|
| 32×32×8 atom + K-loop doubling | all | CDNA3 has no 32×32×16 fp16/bf16 atom; C-layout is identical so softmax/epilogue port unchanged | **shipped** — enablement |
| Conflict-free V (`perm_b32` store transpose) | **D128** fp16 and bf16 (`use_cfvst=None` resolves on; bf16 since #14367) | V stored transposed → PV A-operand read is one contiguous `ds_read_b64` instead of 4 element-wise `ds_read_u16` | **shipped** — large; identity-preserving |
| `exp2_fast` | all | softmax args are provably ≤ 0, so `llvm.exp2`'s guarded range reduction is dead work; bf16 D128 (the last holdout) re-enabled after re-measurement — 0 scratch and lower VGPR on both grids, numerically identical | **shipped** — dominant on the VALU-bound path |
| Fused softmax rescale | all | exp2 → accumulate → cast → pack in one pass instead of materializing a full f32 `p_vals` matrix | **shipped** — pure live-range relief, bit-identical |
| Per-config `waves_per_eu` | **bf16 D64** → 4 | forces the allocator low enough that a second workgroup co-resides (1 → 2 WG/CU) | **shipped** — large at long sequences |
| D64 K-bank-conflict pad | **D64 both dtypes** | 2-row-group boundary pad takes the `do_qk` K reads from 32-way to 4-way | **shipped** — large, cross-part confirmed |
| `lds_k_group_pad` default (8) confirmed | **D64 both dtypes** | gfx942 reuses the shared `AttentionDenseSpec.lds_k_group_pad` field; default 8 inherits from the gfx950 sweep (840 configs, pad ∈ {0,8,16,24,32} × bn × GQA × mode × seqlen). Whole-wave bank model and decision record: `library/builders/gfx950/attention/prefill/README.md §Tuning`. | **adopted** — default unchanged |
| Persistent grid-stride | all | `num_persistent` CTAs grid-stride over decoded work items; `persist_decode` orders them (auto: `hq_minor_swz` for large causal MHA, `bt_hkv_minor` for causal below `chiplet_num_xcds` batches) | **shipped** — default at D128 |
| Default-grid block order | causal | `nonpersist_decode`: batch, then kv head, fastest with longest-first query blocks (`bt_hkv_minor`); Swizzled Head-first (`hq_minor_swz`) for large causal MHA | **shipped** — auto; see the [case study](../../../../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md) |

### Opt-in (off by default)

Measurements, static register and ISA counts, and methodology are in the
[bf16 D128 CFVST / K double buffering / V prefetch case study](gfx942_dense_cfvst_kdb_vprefetch_case_study.md)
and the [QK lookahead / `xcd_local` case study](gfx942_dense_qk_lookahead_case_study.md).

| Lever | Config | Mechanism | Verdict |
|---|---|---|---|
| K-only LDS double buffering (`lds_num_buffers=2`) | bf16 D128 CFVST causal, `persistent=True`, `block_n=64` only | allocates two K LDS slots while keeping one V LDS slot | **opt-in** — independent of V register prefetch. Not validated at `block_n=32` |
| V register prefetch (`v_reg_prefetch=True`) | bf16 D128 CFVST causal, `persistent=True`, `block_n=64` only | loads V for the next tile into registers before the current PV; V LDS stays single-buffered | **opt-in** — independent of K LDS buffering; can also be combined with `lds_num_buffers=2` |
| QK lookahead (`qk_lookahead=True`) | bf16 D128 top-left causal persistent (`block_m=256`, `block_n=64`, KDB + VPF + CFVST + `causal_diag_split`, unpadded swizzled LDS; full gate list in the [QK lookahead case study](gfx942_dense_qk_lookahead_case_study.md#architecture-and-configuration-gating)) | software-pipelines QK of the next tile under the current tile's softmax with one LDS barrier per tile (two K and two V^T slots in 64 KiB) and O staged through LDS | **opt-in** — no candidate; reached by a seven-knob pin on `gfx942_dense` (dispatch offers it only with `xcd_local`, the measured configuration). See the [QK lookahead case study](gfx942_dense_qk_lookahead_case_study.md) |
| XCD-local persistent decode (`persist_decode="xcd_local"`) | gfx942 persistent grid; full eligibility and decode semantics in the [QK lookahead case study](gfx942_dense_qk_lookahead_case_study.md#optimization-2-the-xcd_local-persistent-decode) (XCD model in the [thread-block mapping case study](../../../../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md)) | XCD-local causal load-balanced persistent decode | **opt-in** — legal on its own; dispatch offers `qk_lookahead` only with it |

### Evaluated and rejected

| Lever | Why it lost |
|---|---|
| Conflict-free V at **D64** | D64 is VGPR-bound; the register round-trip costs more than the LDS-instruction saving |
| `exp2_fast` at **bf16 D128** (former holdout) | initially rejected on a measured spill over the `waves_per_eu=2` cap; **revisited and adopted** (see Adopted table) — re-measurement reads 0 scratch and lower VGPR on both grids, so the original reading no longer reproduces |
| `waves_per_eu=3` at **fp16 D64** | reaches 2 WG/CU but loses more ILP than the second workgroup buys |
| Drop K/V LDS pads to reach 2 WG/CU at D128 | D128 stays 1 WG/CU even unpadded (register floor co-limits), so it only reintroduces bank conflicts — **catastrophic** |
| `block_n=32` (all configs) | halving the KV tile doubles the tile/grid count; the extra loop and barrier overhead outweighs the LDS relief. Marginally positive on **bf16 D128** but **part-dependent**, so not wired — it would need a CU-count-aware policy |
| `iglp_opt` (`Gfx942AttentionDenseSpec.iglp`) | resource- and performance-neutral cross-part: the canned GEMM interleave does not match this loop, which is barrier-rendezvous-bound. Kept as a default-off knob |
| Smaller `BLOCK_M` | a *fully filled* grid at `BLOCK_M=64` measured **slower** than a one-third-filled one at 256 — 2 waves/CTA leaves half the CU's matrix cores unreachable at 1 CTA/CU. `BLOCK_M=128` is a small win on two configs only; not promoted |
| cfvst load/store chunking | does not bound register pressure: the later chunks' loads carry no dependency on the earlier ones, so LLVM hoists them above the intervening full `s_waitcnt(vmcnt=0)`, which then covers them anyway |
| PV-only `s_setprio` | **proven-negative** on gfx942 `attention_tiled_2d`. Note this is one lever in one placement — it is *not* a verdict on the scheduling-intrinsic family, and hand-written `sched_group_barrier` remains open |
| Diagonal two-phase causal peel | **proven-negative** on gfx942 `attention_tiled_2d`; gated on the bound shifting to compute, which it has not |
| partial-vmcnt software prefetch | N/A on the default build — it is a double-buffering lever and the default build is single-buffered (NBUF=1), so there is no prefetch to partially overlap. With padded K/V layouts, a full K+V NBUF=2 fits 64 KB LDS at D128 only at `block_n=32`, which the `block_n=32` row above closes by measurement (the opt-in `qk_lookahead=True` path is the exception: with `lds_row_pad=0`, `v_row_pad=0`, and XOR swizzles, two K and two V^T slots fit in exactly 64 KiB at `block_n=64`). The opt-in `lds_num_buffers=2` path doubles only K at `block_n=64`; `v_reg_prefetch=True` independently brings next-tile V into registers. Both paths wait with full `vmcnt(0)`, not a partial one |

## Bench

```
python attention_dense_prefill.py                        # parity + bench, default shapes
python attention_dense_prefill.py --dtype fp16 --d 64
python attention_dense_prefill.py --persistent --np 304  # persistent grid
python attention_dense_prefill.py --use-sinks --sw 256   # SWA + sinks
python attention_dense_prefill.py --nonpersist-decode hq_minor_swz  # pin the default-grid order
```

Full-cohort parity and perf are driven by the live harness at
`benchmarks/gfx942/attention/prefill/benchmark_dense_prefill_live.py` (`--mode all`),
which is the numeric gate for this kernel — the same role the bench plays on gfx950.

The Step-0 lever sweep for bf16 D128 causal prefill is
[`benchmarks/gfx942/attention/prefill/dense_step0_lever_sweep.py`](../../../../benchmarks/gfx942/attention/prefill/dense_step0_lever_sweep.py)
(subcommands `staged`, `ok`, `stage2`, `table` / `update`, `compare`); method and commands are in the
[QK lookahead case study](gfx942_dense_qk_lookahead_case_study.md#staged-sweep-methodology).

`_occupancy_probe.py` is the static resource guard (VGPR / AGPR / spill / LDS, comgr only,
no GPU): re-run it after any lever change to confirm 0 spill and to see which resource
is the occupancy limiter.

Per AGENTS.md, **absolute measured throughput lives only in the protected results page,
never in the repo.** The relative gains under *Status* are ratios, which is the form that
can be stated here; every TFLOP/s, counter and per-lever magnitude behind them is on the
protected page.
