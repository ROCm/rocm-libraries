# DSA top-k selection

The top-k selection stage (gfx942 and gfx950), the second stage of DeepSeek
Sparse Attention (DSA), is provided by the arch-neutral
[`dsa_topk.py`](../../../library/kernels/common/dsa_topk.py), with the selection
body split into
[`_dsa_topk_body.py`](../../../library/kernels/common/_dsa_topk_body.py). The
host drivers are in
[`library/builders/common/dsa`](../../../library/builders/common/dsa/).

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

| Tensor | Shape | Notes |
|---|---|---|
| `topk_idx` | `[seqlen_q, k]` int32 | selected key positions, sorted ascending |
| `topk_count` | `[seqlen_q]` int32 | how many entries are real |

Slots past `topk_count` hold `TOPK_SENTINEL` (-1). The sentinel is deliberately
not a plausible token position: a gather that forgets to honour `topk_count`
faults on -1 instead of silently reading a real key.

Selection is per query row and causal. Row `t` sits at absolute position
`q_pos_base + t` and may select only keys at or before it, so an early row has
fewer than k candidates and reports a shorter count. The causal bound is derived
from `q_pos_base` arithmetically and never inferred from the indexer's
masked-score sentinel, because the indexer's per-head weights are signed, so a
real score can be negative.

When `seqlen_k <= k` the top k of everything is everything, so that shape takes
the dense fallback and the spec validator refuses it outright.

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

Scores are finite by contract. The kernel neither rejects nor keeps NaN, so it
runs no `fcmp uno` test (`dsl_docs/numerics/datatype_f32.md`). The key ranks a
positive NaN above every real score while the oracle sorts on the floats, where
numpy puts any NaN last, so the two deliberately disagree and a NaN fails the
exact-match gate instead of passing silently.

`q_pos_base` is a runtime argument that dispatch does not carry, so nothing
validates it before launch. The kernel floors the per-row candidate count at
zero rather than trusting it: `topk_count` is read downstream as a gather
length, and a negative length is a memory-safety hazard. A row whose bound
falls before the start of the sequence therefore selects nothing and reports a
count of zero.

The test's score matrix poisons the future-key region with large positive values
rather than the indexer's negative sentinel. A negative sentinel there is
ignored by a buggy kernel exactly as it is by a correct one, so a causality bug
would pass unnoticed; poison turns it into an immediate failure.

## Validation

- Host contract and oracle semantics: `library/tests/test_dsa_topk_spec.py`
  (validator refusals including the dense-fallback boundary, the key mapping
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
