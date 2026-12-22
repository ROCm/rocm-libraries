# DSA top-k selection

The top-k selection stage (gfx942 and gfx950), the second stage of DeepSeek
Sparse Attention (DSA), is provided by the arch-neutral
[`dsa_topk.py`](../../../library/kernels/common/dsa_topk.py), with the selection
body split into
[`_dsa_topk_body.py`](../../../library/kernels/common/_dsa_topk_body.py). The
host drivers are in
[`library/builders/common/dsa`](../../../library/builders/common/dsa/).

## Delta from DESIGN.md §4

The family design doc is
[`library/builders/dsa/DESIGN.md`](../../../library/builders/dsa/DESIGN.md), and
it owns the pipeline role (§2.3), the primitive (§4.1), the output contract
(§4.2) and the reduction budget (§7.2). This page is the shipped instance, and
it departs from that spec in eight ways. The design doc's own §4.1, §4.2, §7.2 and §10.1
point back here.

| Spec says (§4.1 / §7.2) | Shipped | Why |
|---|---|---|
| Fused tail on the indexer is the specified form; standalone is a gfx942-budget fallback | Standalone, a separate kernel reading the score matrix | Correctness first, and the standalone form is the one the exact-match gate can grade in isolation. The fusion seam exists (`_emit_score`) and is a later phase, so this is a sequencing decision, not a rejection of §4.1. |
| Streaming argmax-k is the working default algorithm | Counting-only radix select | The DSL has `atomic_add` and no `atomic_max`, `atomic_min` or `atomic_cas`, so the running best-set has no primitive to stand on. §4.1 lists a threshold pass as a fallback worth measuring, and that is what this is. |
| §7.2 prices the standalone form's on-chip state as algorithm-dependent, and the fused form at "tens of KB" per query, where k = 2048 entries of a 4-byte score and a 4-byte index is 16 KiB | A few KB, independent of k | The counting form holds a histogram and one scan buffer, never k entries. This removes the LDS pressure §7.4 was asked to check. |
| Sorted-ascending output "when the sort is cheap enough to be worth it", a point to measure | Always sorted, at no cost | The compaction walks positions in ascending order, so sortedness falls out of the algorithm rather than being paid for. That also fixes the tie-break to lowest-position-wins, which is what lets the gate be an exact index match instead of a tolerance. |
| §4.2 fills unused slots with "a sentinel value that the gather skips" | The sentinel is `-1` and the gather must bound by `topk_count` or mask `idx >= 0` | Nothing makes a skip automatic: a negative index neither faults nor reliably zero-fills, so the duty is the consumer's and is stated in the Output contract above |
| §10.1 leaves the tie rule at the k-th threshold open | Lowest position wins, exactly | The compaction walks positions ascending, so the rule falls out of the algorithm at no cost, and it is what lets the gate be an exact index match rather than a tolerance |
| §7.2 prices the standalone form by the score matrix written once and read back once | The row is re-read `32 / bits_per_pass + 1` times, 5x at `bits_per_pass=8` and 9x at 4 | Each radix pass streams the row and the compaction streams it once more. That multiplier is the whole traffic difference between the two digit widths, and what `model_GB/s` is computed from |
| §4.2 declares `topk_idx` as `[total_q, k]` for prefill and `[B, k]` for decode | `[seqlen_q, k]`, one sequence's query rows, no batch or varlen axis | There is no batch dimension and no cu_seqlens, so packed varlen prefill and batched decode are not supported yet. A uniform decode step maps on as `seqlen_q = 1` per sequence with `q_pos_base = seqlen_k - 1`, one launch per sequence. Lifting this is a dispatch and ABI change, not a kernel one. |

## Role in the DSA pipeline

DSA replaces one dense attention pass with three stages: the lightning indexer
scores every allowed key, top-k selection keeps the highest k (2048), and MLA
attention runs over only that subset. This instance is the second stage. It
reads the score matrix the indexer wrote and emits the per-query list of
selected key positions that the subset attention gathers against.

Selection is the barrier in the pipeline. It is a global reduction over a whole
score row, so it cannot fuse with the attention that consumes it, which is why
it is its own kernel.

This is the standalone form: it reads the scores from memory. Fusing selection
onto the indexer's score loop, so a score row never reaches memory, is a later
phase, and it is what the indexer's `_emit_score` seam exists for.

## Output contract

> **Experimental ABI.** `rocke-dsa-topk/v1-experimental`. The output layout, the sentinel and the `topk_count` contract may change until the subset gather that consumes them exists. Do not depend on them from outside this family.

`seqlen_q` is the number of query rows of **one** sequence, not a batch axis: the whole kernel reads a single score matrix against a single scalar `q_pos_base`, with `pos(q) = q_pos_base + q`. See the Delta table above for how that narrows DESIGN.md §4.2.

| Tensor | Shape | Notes |
|---|---|---|
| `topk_idx` | `[seqlen_q, k]` int32 | selected key positions, sorted ascending |
| `topk_count` | `[seqlen_q]` int32 | how many entries are real |

Slots past `topk_count` hold `TOPK_SENTINEL` (-1), deliberately not a plausible
token position, so a consumer that range-checks its indices has something to
range-check against.

The sentinel does not fault. On CDNA3 and CDNA4 a buffer gather at -1 is out of
range and silently returns zero when the voffset is a plain `index * stride`
checked against `NumRecords` (ISA §9.1.5.1), which stops holding once a
per-head base is folded into the descriptor, and a raw global gather at
`base - stride` is simply unspecified: it reads whatever precedes the
allocation, and the kernel's `inbounds` GEPs make a negative index poison
before the hardware is even reached. The
contract therefore runs the other way, and it binds the subset gather that has
yet to be written: **a consumer of `topk_idx` must bound its gather by
`topk_count`, or mask on `idx >= 0` per element.** The sentinel is a convention
that makes a missed bound detectable after the fact, not a guard that prevents
one.

Selection is per query row and causal. Row `t` sits at absolute position
`q_pos_base + t` and may select only keys at or before it, so an early row has
fewer than k candidates and reports a shorter count. The causal bound is derived
from `q_pos_base` arithmetically and never inferred from the indexer's
masked-score sentinel, because the indexer's per-head weights are signed, so a
real score can be negative.

When `seqlen_k <= k` the top k of everything is everything. The kernel computes
that correctly, so `is_valid_spec` admits it. Two other layers refuse it for
their own reasons: the dispatch candidate's `DimRelation`, because such a
request belongs on the dense path, and the manifest, because timing it would
measure an identity rather than a selection.

## Algorithm

A counting-only radix select, then an order-preserving compaction. One
workgroup owns one query row.

1. **Key.** Each f32 score maps to a uint32 whose unsigned order matches the
   float order: a negative has every bit inverted, a non-negative has only its
   sign bit set. Negative zero is normalised to positive zero first, on the
   integer bits rather than by adding `0.0`, so that equal scores produce equal
   keys and the tie falls through to the position rule below.
2. **Radix passes.** Each pass histograms the candidates matching the bits
   settled so far by the next `bits_per_pass` bits, then finds the one digit
   where the running count of larger digits crosses the number still owed. That
   digit joins the prefix and the owed count drops. After
   `32 / bits_per_pass` passes every bit is settled, so the prefix is the exact
   threshold and the remainder is the tie budget at it.
3. **Compaction.** The row is walked front to back in chunks of `block_size`.
   One exclusive scan per chunk carries two packed counters, how many
   strictly-greater and how many equal keys precede each lane, and the output
   slot falls straight out as `greater_rank + min(equal_rank, tie_budget)`.

Each score is read once per radix pass and once more by the compaction, so the row is streamed `32 / bits_per_pass + 1` times: 5 passes' worth at `bits_per_pass=8` and 9 at 4. That multiplier is the whole of the traffic difference between the two digit widths, and it is what the benchmark's `model_GB/s` column is computed from.

Walking in ascending position order is what makes the output sorted with no sort
step, and what makes the tie at the threshold resolve to the lower position,
which in turn is what lets the correctness gate be an exact index-set match.

Counting-only is forced rather than chosen: the DSL has `atomic_add` and no
`atomic_max` or `atomic_cas`, so a candidate heap or a lock-free threshold
refinement has no primitive to stand on. It also keeps the on-chip state to a
histogram plus one scan buffer, a few KB, where a streaming best-of-k set would
hold k score-and-index pairs against the 64 KB cap.

## Specs and compositions

`TopkSpec` owns the problem shape (`seqlen_q`, `seqlen_k`, `k`) and the score
dtype; `TopkTileSpec` owns `block_size` and `bits_per_pass`. There is one build
entry point, `build_dsa_topk`, plus `dsa_topk_grid` and `dsa_topk_signature`.

`seqlen_q`, `seqlen_k` and `k` are runtime kernel arguments, not baked into the
IR, so one binary per `(block_size, bits_per_pass)` serves every sequence length
and every k. Decode does not recompile as the cache grows, and a model with a
different k does not force a second binary. The radix pass count is fixed by
`bits_per_pass`, not by k, so no part of the kernel structure needs k at compile
time.

Two tile constraints are structural rather than tuning preferences.
`bits_per_pass` must divide 32 so the passes cover the key exactly, and the bin
count (`2 ** bits_per_pass`) may not exceed `block_size` because the bin scan is
single-block and no multi-pass scan exists to fall back on.

## Numerical contract

The reference is a numpy oracle in
[`hostpack.py`](../../../library/builders/common/dsa/hostpack.py)
(`ref_topk_select`). The gate is an **exact index-set match** on both
`topk_idx` and `topk_count`, not a tolerance: selection emits integer positions,
so a near-miss is a bug rather than rounding, and a selection error that
survived this stage would be absorbed into the attention tolerance downstream
and become very hard to attribute.

Scores are finite by contract, and that contract is the caller's to keep. The
kernel neither rejects nor keeps NaN, so it runs no `fcmp uno` test
(`dsl_docs/numerics/datatype_f32.md`), and it detects only half a breach:

| | key rank | oracle rank | gate |
|---|---|---|---|
| positive NaN | above every score | last | fails, visible |
| negative NaN | below every score | last | passes, silent |

The sign bit picks the branch of the key mapping, so a positive NaN keeps its
bits and sorts high while a negative one has every bit inverted and sorts low.
Only the first disagrees with the oracle. **Do not describe this stage as a NaN
detector.** Both halves are pinned in `test_dsa_topk_spec.py`.

`q_pos_base` is a runtime argument that dispatch does not carry, so nothing
validates it before launch, and the kernel clamps rather than trusting it. The
clamp goes on `q_pos_base` itself, capped at `seqlen_k - 1 - q`, before the
causal count adds `q + 1`. Flooring the sum instead would not work: the adds are
`add nsw`, so an out-of-range base makes the sum poison and a floor applied to
poison guarantees nothing. Capped first, the sum is at most `seqlen_k` on the
high side and only moves toward zero on the low side, where the floor at zero
catches it. A row whose bound falls before the start of the sequence selects
nothing and reports a count of zero. `topk_count` is read downstream as a gather
length, so a negative value there would be a memory-safety hazard rather than a
wrong answer.

The test's score matrix poisons the future-key region with large positive values
rather than the indexer's negative sentinel. A negative sentinel there is
ignored by a buggy kernel exactly as it is by a correct one, so a causality bug
would pass unnoticed; poison turns it into an immediate failure.

## Validation

- Host contract and oracle semantics: `library/tests/test_dsa_topk_spec.py`
  (validator refusals, the launch gates, the key mapping
  including negative zero, and the oracle's own causal, ordering, short-row and
  tie behaviour).
- Golden IR: `library/tests/test_dsa_topk_golden.py`, over gfx942 and gfx950
  at every LLVM flavor. The golden is library-owned and registered in the
  golden index; re-record it from the rocke directory with
  `python tools/golden.py rerecord dsa_topk`.
- Python/C++ byte-identity: `test_dsa_topk_ir_cpp_python_byte_identity` in
  `library/tests/test_attention_ir_cpp_parity.py`, which lowers the golden's
  case table through both engines.
- On-GPU numeric: `library/tests/test_dsa_topk_numeric.py`, exact match against
  the oracle across the causal-short-row, ragged, tie-heavy and both-digit-width
  cases.

## ABI

```
(scores:     ptr<f32, global>,   # [seqlen_q, seqlen_k] indexer scores
 topk_idx:   ptr<i32, global>,   # [seqlen_q, k] selected positions
 topk_count: ptr<i32, global>,   # [seqlen_q] valid entries per row
 q_pos_base: i32,                # causal base: pos(q) = q_pos_base + q
 seqlen_q:   i32,
 seqlen_k:   i32,
 k:          i32)
```

Grid is `(seqlen_q, 1, 1)`, one workgroup per query row; block is
`(block_size, 1, 1)`.

## Known limitations

These are implementation shortcuts, not hardware limits. Every refusal below
carries a `NOT_YET_IMPLEMENTED:` prefix so a caller can tell "we have not built
this yet" from "this cannot work". The last row is a scope limit rather than a
refusal: there is no fused form to ask for.

| Limit | Why | What lifting it costs |
|---|---|---|
| `seqlen_q * seqlen_k < 2^31` and `seqlen_q * k < 2^31` | The score read index `q*seqlen_k + s` and the write index `q*k + slot` are computed in i32 on device. The two are separate gates, since the validator admits `seqlen_k <= k` and so neither product bounds the other | 64-bit offsets through the index arithmetic |
| `seqlen_k` and `k` each at most `2^31 - 1 - block_size` | The radix and compaction loops walk to `seqlen_k` and the tail fill walks to `k`, stepping by `block_size` with `add nsw i32`, so the induction variable overshoots its bound by up to one block before the loop ends. Checked in `validate_runtime_dims` against the launched block size | i64 loop counters |
| `bits_per_pass` in (4, 8) | `32 % w == 0` also admits 1, 2, 16 and 32, and the kernel would lower them, but nothing records or runs those | Golden and GPU numeric cases for the new width, then widening `TOPK_BITS_PER_PASS` |
| Block size must be one of `TOPK_BLOCK_SIZES = (64, 256, 1024)` | Any multiple of wave_size clears the wave check, so 128, 512 and 192 all reach the validator, but only the three listed widths have a recorded lowering and a GPU case | A golden and a GPU numeric shape for the new width, then widening `TOPK_BLOCK_SIZES`. `test_every_admitted_tile_has_a_gpu_case` fails until the shape exists |
| `(64, 8)` is refused even though both halves are admitted | 8 bits is 256 bins and the bin scan is single-block, so `block_exclusive_scan_i32` refuses a length above `block_size` | A multi-pass scan. The five remaining tiles are the cross product minus this one |
| f32 scores only | `TOPK_SCORE_DTYPES = ("f32",)`. The selection itself is dtype-neutral beyond reading the scores | A key mapping for the new type, since the order-preserving trick is format-specific |
| Standalone only | Fusing selection onto the indexer's score loop is a later phase | The `_emit_score` seam exists for it |

## Coverage

gfx942 and gfx950, f32 scores. The body is arch-neutral: no matrix cores, only
the histogram, scan and atomic-add primitives both targets carry. RDNA wave32
parts are unsupported.

## Dispatch

`library/dispatch/dsa/topk.py` (`dispatch_dsa_topk`) in its own registry,
separate from the indexer's: they are two operators with different requests and
different eligibility, so sharing a registry would let a selection request be
answered by a scoring candidate. The dense-fallback boundary is declared as a
capability relation (`seqlen_k > k`) rather than hidden in the support
predicate, so a request can be filtered on it without building a spec.

## Host drivers

`library/builders/common/dsa/topk_manifest.py` registers the `dsa_topk`
manifest kind for the numpy `run_manifest` path: it allocates the buffers,
launches, copies the selected indices back, and grades them against the oracle.
