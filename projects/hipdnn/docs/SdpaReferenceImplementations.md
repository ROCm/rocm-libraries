# SDPA Reference Implementations

The SDPA (scaled dot-product attention) references are the oracles every hipDNN attention engine is
checked against. This document says what they implement, how they are built, and how we know they are
right.

There are two references, checked against each other and against PyTorch:

| | CPU reference | GPU reference |
|---|---|---|
| Code | `projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp` (dense), `CpuFpReferenceSdpaRagged.hpp` (packed) | `dnn-providers/integration-tests/gpu-ref/include/hipdnn-gpu-ref/GpuFpReferenceSdpa.hpp`, `src/GpuFpReferenceSdpa.cpp`, kernels `gpu-ref/kernels/sdpa/` |
| Graph plans | `test_sdk/.../cpu_graph_executor/detail/SdpaFwdPlan.hpp`, `SdpaBwdPlan.hpp`, `SdpaRaggedFwdPlan.hpp` | `integration-tests/src/harness/gpu-graph-executor/detail/GpuSdpa*Plan.hpp` |
| Executes | host C++, one parallel task per query row | hipRTC kernels: dense forward and backward (`dQ`/`dK`/`dV`) use one 128-thread workgroup per output row with LDS-tiled score/probability sharing (native ragged forward and auxiliary kernels remain one thread per element/row) |
| Speed | small and medium shapes (the golden lane caps it at 4M-element Q/K, quick tier) | every shape the bundles use |

The contract is cuDNN's. Where a use case disagrees with cuDNN, the decision is recorded in
[SdpaSemanticsRegister.md](SdpaSemanticsRegister.md) (SEM-xxx entries), and the references and their
tests encode it.

## 1. Design

### 1.1 One pipeline, named options

Each reference is one forward function and one backward function, `forward`/`backward` (CPU) and
`fprop`/`bprop` (GPU). Every feature is a named field of an options struct (`SdpaFwdOptions`,
`SdpaBwdOptions`, and their GPU twins), off by default. No feature has its own copy of the softmax.
The forward computes, for each query row `(b, h, sq)`:

1. **Score** of each live key (`skv < seq_len_kv`): `s = (q · k) * scale`, then softcap, `+ bias`,
   `+ ALiBi`. A key that the diagonal band or the block mask removes is `-inf`. This step is
   `scoreRow` on the CPU and `sdpa_common::scoreFromDot` / `bandMasked` / `blockMasked` on the GPU
   (`kernels/sdpa/GpuRefSdpaCommon.hpp`). The backward uses the same code.
2. **Softmax** over the row, with an optional sink logit in the max and the denominator:
   `Max = max(max_j s_j, sink)`, `Sum_exp = Σ exp(s_j - Max) (+ exp(sink - Max))`,
   `LSE = Max + log(Sum_exp)`. A row with no live key and no sink gives `O = 0` and `LSE = -inf`.
3. **P @ V**: `P_j = exp(s_j - Max) / Sum_exp`, optionally stored as fp8 (cuDNN `sdpa_fp8`, see
   below), then times the dropout mask and scale.

Everything is computed in FP32. The softmax runs as three passes over the row (max, sum, weighted sum)
in exact sequence order without online rescaling, so no reference ever depends on a flash-attention
rescaling trick an engine might use. The dense GPU forward and backward (`dQ`/`dK`/`dV`) kernels share
key/query scores across each 128-thread row workgroup in LDS to avoid redundant `Q · K^T` recomputation
across `D`/`Dv` while preserving the exact three-pass FP32 accumulation order (native ragged forward
remains one thread per output element).

### 1.2 Features layered around the core

Features that change the inputs or outputs, rather than the math, are thin layers around the core
call:

| Layer | What it does | Where |
|---|---|---|
| fp8 dequantize | fp8 Q/K/V times their descales (scalar or `[B, H_kv, 1, 1]`) to FP32, then the float core runs | CPU `forward`, GPU `fprop` + `sdpaDequantRef` |
| fp8 output scaling | core writes FP32 `O_f`; `amax_o = max \|O_f\|`, `O = O_f * scale_o` in O's dtype | CPU `forward`, GPU `sdpaScaleOutRef` |
| Paged K/V | CPU: gather pages into dense K/V (`gatherPagedKv`). GPU: the kernel reads pages in place through the table | plans / kernel |
| Ragged (RFC 0014) | native forward for bf16 and fp8 over any layout the container accepts, with optional `seq_len_q/kv` or `cu_seq_len_q/kv` lengths; other ragged graphs (including `Max` / `Sum_exp`) are rewritten to their dense padded form, run dense, and packed back (`RaggedSdpaDensify.hpp`) when the rewrite accepts them (what it declines: RFC 0014 §4.10) | both executors |
| Philox dropout | the plan draws the mask from seed and offset, applies it with scale `1 / (1 - p)` and, with an `rng_dump`, writes it into the dump; the harness compares the engine's dump with it over the live positions | plans (`RngDumpHandoff.hpp` in the harness) |

### 1.3 What the references share

The score, softmax and gradient math is written twice, in host C++ and in HIP kernels, and shares no
code; that is what makes comparing them meaningful. Within the GPU reference, the forward and backward
kernels share `GpuRefSdpaCommon.hpp`, so a score feature is written once per reference.

Graph translation is shared: the GPU plans use the CPU executor's `PlanUtils.hpp` (band and alignment
resolution, padding and paging rules, the paged key extent, applicability gates) and both executors use
`RaggedSdpaDensify.hpp` for the ragged rewrite. CPU-vs-GPU parity cannot catch a bug there; the golden
bundles and the plan unit tests do.

## 2. What is supported

The table lists every attribute of the hipDNN SDPA graph nodes (`sdpa_attributes.fbs`,
`sdpa_backward_attributes.fbs`). Both references support everything marked Yes. The plans decline
(report "not applicable") anything else, field by field. Every attribute is implemented, declined, or
listed as an accepted hint (the last row).

### 2.1 Forward (`SdpaAttributes`)

| Feature | Support (CPU and GPU) | Semantics |
|---|---|---|
| Q/K/V/O dtypes | Q = K = V one of FP32, FP16, BF16, FP8 E4M3, E4M3 FNUZ, E5M2, E5M2 FNUZ (fp8 needs the Q/K/V descales); O any of those types, independent of Q (for example BF16 in, FP32 out, or fp8 out) | compute in FP32; one shared rule for both references: `SdpaRules.hpp` (`acceptsSdpaFwd`) |
| Layout | any positive strides: BHSD, BSHD, interleaved K/V rows | |
| GQA / MQA | `H_q` divisible by `H_k` and `H_v` (independent) | |
| `D_qk != D_v` | Yes | |
| Scale (`attn_scale_value` or scale tensor, device or pass-by-value) | Yes; absent = 1.0 | SEM-013 |
| Additive bias (`attn_mask`) | FLOAT, HALF, BF16; rank 1-4, broadcast on size-1 dims | SEM-006 |
| Diagonal band (`left_bound`, `right_bound`, `diagonal_alignment`; deprecated causal flags) | Yes; bottom-right measured from each batch's live lengths | SEM-001, 003, 004, 005 |
| Padding (`seq_len_q/kv`, `padding_mask`) | INT32 `[B, 1, 1, 1]`, both; pad rows give `O = 0`, `LSE = -inf` | SEM-008, 010 |
| Cumulative lengths (`cu_seq_len_q/kv`, forward only) | Yes: INT32 `[B + 1, 1, 1, 1]`, stride 1, requires `padding_mask = true`; mutually exclusive with `seq_len_*` per side; mixed forms supported on CPU and GPU dense and ragged references | SEM-028 |
| Paged K/V (`page_table_k/v`, `max_seq_len_kv`) | K, V or both paged, each with its own block size; table INT32 `[B, 1, ceil(max/block), 1]`; extent inferred as cuDNN does when unset; needs padding | SEM-009 |
| Ragged tensors (`ragged_offset` on any primary) | native forward for BF16 and FP8 E4M3, any container-valid layout, `seq_len_q/kv` or `cu_seq_len_q/kv` bound as lengths; everything else (other dtypes, bias, sinks, `Max` / `Sum_exp`, ragged Q over non-ragged paged K/V, backward) through the dense rewrite; the dense rewrite declines what it cannot rewrite (RFC 0014 §4.10) | RFC 0014, SEM-026 |
| Attention sink (`sink_token`) | FLOAT, or BFLOAT16 or HALF equal to Q's data type (the graph I/O data type when Q's is unset), `[1, H_q, 1, 1]`; read in either dtype | SEM-022 |
| ALiBi (`alibi_mask`) | cuDNN slopes, `+ (skv - sq) * slope(h)`; top-left causal only (as cuDNN). The frontend accepts other alignments; the references decline them | SEM-021 |
| Block-sparse mask (`block_mask`) | UINT8, one bit per 128 x 128 tile | SEM-025 |
| Dropout, explicit mask (`dropout_mask`, `dropout_scale`) | FLOAT `[B or 1, H or 1, Sq, Skv]` | SEM-015 |
| Dropout, Philox (`dropout_probability`, seed, offset) | CPU and GPU: hipDNN's Philox mask is drawn from seed and offset and, with an `rng_dump`, written into the dump | SEM-015 |
| fp8 Q/K/V descales | scalar or `[B, H_kv, 1, 1]` FLOAT (a paged side needs a scalar on the GPU) | |
| fp8 softmax / output scaling (`scale_s`, `descale_s`, `scale_o`, `amax_s`, `amax_o`) | one-element FLOAT; `scale_s` with `descale_s`; fp8 inputs only; not with dropout, except probability 0 without an rng_dump (no dropout, SEM-015) | SEM-024 |
| Outputs: `stats` (LSE), `Max`, `Sum_exp` | FLOAT `[B, H, Sq, 1]` (ragged: any container-valid layout, e.g. `[H,T]` or `[T,H]`; `Max` and `Sum_exp` served by the dense rewrite, bound by `seq_len_q`) | SEM-011, 023 |
| `generate_stats`, `mma_core_mode`, `implementation`, the node's `compute_data_type` | accepted; engine hints with no meaning for an FP32 oracle | |

### 2.2 Backward (`SdpaBackwardAttributes`)

| Feature | Support (CPU and GPU) |
|---|---|
| dtypes | each of Q, K, V, O, dO, dQ, dK, dV independently FP32, FP16 or BF16 (fp8 is out: the backward node has no descale operands); bias FLOAT/HALF/BF16 and `dbias` the bias's dtype; rule `SdpaRules.hpp` (`acceptsSdpaBwd`) |
| Q, K, V, O, dO, LSE (rank 3 or 4) to dQ, dK, dV | Yes; `D = rowsum(dO * O)`; P from the LSE (or recomputed when absent) |
| GQA / MQA, `D_qk != D_v` | Yes (dK/dV accumulate over the query heads) |
| Scale, band, padding, ALiBi | as forward |
| Bias and `dbias` | `dbias` = unscaled dS summed over every broadcast dim (SEM-014) |
| Dropout, explicit mask (`dropout_mask`, `dropout_scale`, `dropout_scale_inv`) | cuDNN's composition (SEM-015) |
| Dropout, probability 0 (`dropout_probability = 0`, no mask or scale; seed and offset given or absent) | no dropout: bit-identical to the graph without dropout fields (SEM-015) |
| Ragged | through the dense rewrite; origins and `seq_len` lengths for every role |
| Philox dropout | The CPU and GPU plans draw hipDNN's Philox mask from seed and offset and apply it with `dropout_scale = 1 / (1 - p)` and `dropout_scale_inv = 1 - p` (SEM-015); with an `rng_dump` output they also write the mask into the dump |
| Attention sink and `dsink` | `sink_token` and `dsink_token`, FLOAT, or BFLOAT16 or HALF equal to Q's data type (the graph I/O data type when Q's is unset), `[1, H_q, 1, 1]`, dSink dtype equal to the sink's; dSink = `-Σ exp(sink - LSE) * D` over live rows, fp32 accumulation, one rounding (SEM-022). `dsink` requires `sink_token`; the LSE passed in must include the sink |
| `is_deterministic_algorithm`, `max_total_seq_len_q/kv` | accepted; the references are deterministic and do not read `max_total_seq_len_q/kv` (SEM-029) |

### 2.3 Reference-only extensions

These are not expressible in the graph API. The reference functions take them so tests and adapters can use them.

- **Softcap** `c * tanh(s / c)`, forward and backward (SEM-020). A graph attribute is planned.
- **GPU `probabilityMode`** (bf16 RTNE/RTZ rounding of P before P @ V). This models specific provider kernels. The graph plans always use FP32 P (SEM-012).

### 2.4 Not supported, and why

Everything below needs a schema or frontend change first:

| Missing | cuDNN | Blocked on |
|---|---|---|
| fp8 backward | `sdpa_fp8_backward` node | a node with the fp8 descale/scale/amax fields |
| `score_mod` (FlexAttention) | `set_score_mod` | a scope decision |

## 3. How we know the references are right

### 3.1 Simple by construction

The references compute the definition directly (§1.1), with one code path per feature in the order the
register gives. A reviewer can check each step against the cuDNN reference code it cites (cudnn-frontend
`test/python/sdpa/fp16_ref.py`, `fp8_ref.py`). The fp8 layers wrap the float core instead of changing
it. When a semantics question comes up (left_bound, ALiBi sign, sink in the LSE, fp8 tiling), the
answer goes into the register first and then into the code and its tests.

### 3.2 Closed-form oracles

Inputs whose exact output is known analytically, in `TestCpuFpReferenceSdpaOracles.cpp`:
- uniform scores (O = mean of V);
- one raised score (known LSE);
- a single live key (O copies V);
- dead rows (O = 0, LSE = -inf);
- sinks on uniform and fully masked rows, forward and backward (`SinkBackwardUniformScores`);
- fp8 scaling with one key (catches a skipped P quantization);
- amax_s with and without a dominating sink.

`TestCpuFpReferenceSdpa.cpp` adds hand-computed FP64 cases for scale, masks, bands, softcap, ALiBi and dropout.

### 3.3 Properties (metamorphic checks)

Two graphs that must give the same result because one feature is defined in terms of another:
- GQA = MHA with repeated K/V heads.
- Band = `-inf` bias.
- Block mask = `-inf` bias on its cleared tiles.
- Scale = pre-scaled Q.
- Padding = truncated batches.
- Paged = dense padded.
- Sink = an extra zero-value key; in the backward the dQ, dK, dV of the sink graph equal those of the extra-key
  graph and dSink equals the gradient of the extra key's score (`SinkEqualsExtraZeroValueKeyBackward`).
- Ragged = per-batch dense, for the native ragged plan and for the dense rewrite (each checked against
  dense separately).
- The deprecated causal flags = explicit bounds.

These pin how features compose. A single closed form cannot do that.

### 3.4 Finite-difference gradient checks (backward)

`TestCpuFpReferenceSdpaGradCheck*` and `TestCpuFpReferenceSdpaScoreModGradCheck` check dQ, dK, dV,
dBias and dSink against central differences of the forward. They cover plain, GQA, band, bias, dropout, sink,
softcap and ALiBi; the padded backward is covered by the padding = truncated batches property (§3.3). The
backward is therefore checked against the forward, not just against another backward. dSink is checked with
explicit-mask dropout as well: it uses the raw `rowsum(dO * O)`, so scaling it by `dropout_scale_inv` fails
(`SinkDSinkWithExplicitMaskDropout`).

### 3.5 CPU vs GPU parity

Parity checks the math the two references implement separately (§1.3).
- **Quick:** every feature is compared at small shapes. The padding and paging tests fill unused input
  slots (padding, unused pages) with NaN, so a read of them that reaches an output fails. Files: `tests/gpu-ref/TestGpuFpReferenceSdpa*.cpp`, `TestGpuSdpa*Plan.cpp`,
  `TestGpuRaggedSdpaDensify.cpp`.
- **Standard:** medium shapes, with hundreds to over a thousand keys and several features combined
  (`Standard/TestGpuSdpaFwdSweepFp32`, `Standard/TestGpuSdpaBwdFp32`).
- **fp8 device codecs:** the device decoders and encoders are checked bit-for-bit against the host
  types, on every code and on rounding ties.

### 3.6 External oracle: PyTorch golden bundles

Golden bundles hold inputs and outputs computed by PyTorch. Each reference runs the bundle graph and
must match.

- **Generators** (`dnn-providers/integration-tests/reference-data-scripts/`):
  - `generate_sdpa_fwd_golden.py`: PyTorch MATH backend.
  - `generate_sdpa_bwd_golden.py`: explicit FP32 backward, cross-checked by FP64 autograd.
  - `generate_sdpa_fwd_paged_golden.py`: gather-then-dense, with a naive per-row loop check in its tests.
  - All share masks and helpers through `utilities/sdpa_common.py`.
- **Exactness checks against cuDNN's own reference code:**
  - The fp8-scaling mode reproduces cuDNN's `fp8_ref.compute_ref` bit for bit (checked while the mode was written).
  - The block-mask expansion and the ALiBi slopes are copied from cuDNN's `fp16_ref.py`.

What the generators cover, and the gaps:

| Feature | PyTorch oracle | How |
|---|---|---|
| dtypes FP16/BF16, GQA, bands, padding, Sq != Skv, stats | yes | `F.scaled_dot_product_attention` (MATH) + additive masks |
| bias + dBias, explicit dropout (backward) | yes | explicit FP32 backward + FP64 autograd check |
| ragged | yes | pack/unpack around dense |
| paged K/V, sinks, backward sinks and dSink | yes | gather pages; sink as an extra logit column; dSink from FP64 autograd with the sink column |
| fp8 descales, fp8 scaling (E4M3, E5M2) | yes | dequantize; cuDNN `fp8_ref` formula in torch |
| block mask, ALiBi | yes | as an additive bias (cuDNN's expansion / slopes) |
| Max / Sum_exp | no bundle; properties + CPU/GPU parity only | (simple; could be added to the forward generator) |
| softcap | no; not in the graph API | closed forms, gradcheck, parity |
| Philox dropout (forward and backward) | no oracle by design | PyTorch's stream is not hipDNN's; the CPU and GPU references draw hipDNN's Philox mask (SEM-015) and write it to the `rng_dump` if there is one |
| backward ALiBi | no bundle | gradcheck + parity; the backward generator rejects it |
| backward ragged | yes (the backward generator writes ragged bundles) | pack/unpack around dense, as forward |

### 3.7 Mutation testing

The tests are themselves checked by injecting plausible bugs into the references and confirming some
test fails. Examples:
- bottom-right offset taken from the maximum lengths instead of the live ones;
- swapped alignments;
- GQA mapped to the wrong head;
- dBias scaled;
- `dropout_scale_inv` dropped or squared;
- dS sign flipped;
- the dead-row LSE check removed.

A mutant that survives means a missing test, and a test is added. Each new feature commit also checks
that its tests fail on the code before the change.

### 3.8 Applicability: decline, never ignore

Each plan reads and gates every schema field it could be given: dtype, shape, rank, presence and
combination. Each rule has a decline test, and the CPU and GPU plans are tested with the same graphs
(`SdpaFwdTestGraphs.hpp`). A graph a reference cannot run exactly is reported "not applicable", never
run approximately. The one exception is fp8 softmax scaling over more than 128 keys, which matches
cuDNN only up to its per-tile quantization (SEM-024, section 5).

## 4. Test tiers

Tiers are GTest name prefixes, mapped to CTest labels by
`dnn-providers/integration-tests/test_categories.yaml`. Golden bundles take their tier from their
directory (`integration-test-bundles/{quick,standard,comprehensive,full}`). Labels cascade:
`ctest -L standard` runs quick and standard.

| Tier | When | SDPA reference content |
|---|---|---|
| **Quick** | every PR (pre-commit, CI) | All CPU reference tests (`hipdnn_test_sdk_tests`): closed forms, properties, gradchecks, plan applicability. All small-shape CPU-vs-GPU parity tests (`hipdnn_gpu_ref_tests`, `hipdnn_integration_tests_unit_tests`). Every `quick/` golden bundle on the GPU lane, and on the CPU lane when Q and K have at most 4M elements. Generator Python tests (their cases skip without PyTorch; only the paged generator's test then reports as
skipped in CTest). |
| **Standard** | PR / pre-check-in | Medium-shape CPU-vs-GPU sweeps (`Standard/TestGpuSdpaFwdSweepFp32`, `Standard/TestGpuSdpaBwdFp32`). `standard/` golden bundles (GPU lane). |
| **Comprehensive** | nightly | `comprehensive/` golden bundles (GPU lane): longer sequences, more head/dim combinations |
| **Full** | release / on demand | `full/` golden bundles (GPU lane) |

Why it is split this way:
- The CPU reference is too slow for long rows, so it is checked exhaustively at small sizes and against
  the GPU at medium sizes.
- The GPU reference is checked against PyTorch at every size the bundles hold.
- Correctness at large sizes therefore rests on the GPU reference plus PyTorch, with the GPU reference
  itself pinned to the CPU reference at the sizes the CPU can afford.

## 5. Limits

- The CPU reference is `O(B · H · Sq · Skv · D)` per pass, which is minutes for 4K-token GQA shapes.
  The golden lane skips such bundles on the CPU, with a recorded reason, rather than time out.
- The dense GPU forward and backward (`dQ`/`dK`/`dV`) reference kernels use one 128-thread workgroup
  per output row with LDS-tiled score/probability sharing, keeping three-pass FP32 softmax without
  online rescaling. This avoids `D`/`Dv`-way score recomputation for dense graphs (native ragged forward
  still runs one thread per output element), though very long rows (`Sq, Skv >= 4096` with large
  `B * H`) are still bounded by three full passes over the row.

- Some bundles quantize with cuDNN's fp8 scaling and have more than 128 keys. There they match cuDNN
  up to the tiling artifact described in SEM-024.

## 6. Adding a feature

1. **Contract.** Find cuDNN's definition (cudnn-frontend `include/` and `test/python/sdpa/*_ref.py`).
   Add or update a register entry when a use case differs.
2. **Code.** Add one options field and one setter on each reference. Put the computation in the shared
   score step or the layer it belongs to, never in a copy of the pipeline.
3. **Plans.** Gate every field of the new attribute in both plans, with a decline test per field
   (shared graphs in `SdpaFwdTestGraphs.hpp`).
4. **Tests.** Add a closed form or property (CPU), CPU-vs-GPU parity (quick, small), a
   generator mode plus at least one quick golden bundle, and a mutation check that the new tests fail
   without the feature.
5. **Docs.** Update the support tables here and in the operation-support documents.

## 7. Future work

Planned, not yet done. The first two are the only checks that do not depend on our own reading of
cuDNN, so they come first.

### 7.1 More independent evidence

1. **Real cuDNN as an oracle.** Run the same graphs and inputs through cuDNN on NVIDIA hardware via
   the cuDNN frontend API (hipDNN's cuDNN compatibility layer builds the same graphs) and keep the
   outputs as golden data, starting with one small bundle per feature. This is the only check
   that catches a semantic misreading the references and the generators share.
2. **cuDNN's Python reference code for every feature it covers.** The generators already reproduce
   `fp8_ref.py` bit for bit and take the block-mask expansion and ALiBi slopes from `fp16_ref.py`.
   Extend that to masks, padding, dropout and the remaining features `fp16_ref.py` implements, and
   run it directly as the oracle rather than re-deriving its semantics. It is plain PyTorch and runs
   on the CPU.
3. **Randomized differential testing.** A Python harness draws random feature combinations and shapes
   within the supported surface, computes the expected result in FP64 (PyTorch, or cuDNN's reference
   code where it applies), and compares both references. This covers feature interactions a fixed list
   of bundles misses. It belongs in a nightly or comprehensive tier.
4. **Other public reference implementations.** Cross-check FlexAttention (CPU) for softcap, ALiBi,
   sliding windows and block masks; FlashAttention's `attention_ref` for window and padding semantics;
   and vLLM's paged-attention reference. Each is written independently, and together they also check
   the register's mapping of those frameworks onto cuDNN's semantics.

### 7.2 Stronger checks of the references themselves

5. **FP64 compute mode for the CPU reference.** The pipeline computes in fp32 even for double inputs.
   A double compute type would give a high-precision oracle and turn the CPU-vs-GPU tolerances into
   measured error bounds.
6. **Systematic mutation and coverage runs.** An automated mutation-score run over
   `CpuFpReferenceSdpa.hpp`, the GPU kernels and the shared plan code (`PlanUtils.hpp`,
   `RaggedSdpaDensify.hpp`), and branch coverage of the CPU reference, to find code no test reaches.
   CPU-vs-GPU parity cannot catch a bug in the shared plan code, so it needs these checks most.
7. **More extreme-value and metamorphic tests.** A constant added to every key's bias leaves O
   unchanged; permuting the keys (with their values) leaves O unchanged when there is no mask; fp8 saturation; zero-length batches;
   very long rows (accumulation error growth); `Sq > Skv` with bottom-right alignment.
8. **A comprehensive tier.** Larger and longer cases than the standard tier, for the GPU reference,
   run outside per-PR CI.

### 7.3 Open contract questions

- **Graphs the references accept but then fail on.** A few malformed operands are not yet declined by
  the plans and throw at execute instead: a descale whose shape is neither one element nor
  `[B, H_kv, 1, 1]`, mis-shaped Max / Sum_exp / stats outputs, `max_seq_len_kv` on a fully ragged graph
  without paging, a ragged stats tensor on an otherwise dense graph, and an unknown `diagonal_alignment` value. A mis-shaped dBias passed directly to
  the CPU backward is not validated either. Each should become a decline (or an up-front check) with a
  decline test.
- **`mma_core_mode`** is accepted and ignored. If cuDNN changes P's precision under some modes (for
  example fp8), the references need either that behaviour or a decline for those values.
- **Packed page tables** are accepted by the frontend, as cuDNN 9.10.2+ does, but the references read tables
  unpacked and decline them. Reading a packed table would let the references serve those graphs.
- **fp8 softmax scaling over more than 128 keys** matches cuDNN only up to its per-tile quantization
  (SEM-024); modelling the tiling would make those rows exact.
- **Not expressible in the graph API yet:** the fp8 backward node and `score_mod` (section 2.4). Each needs
  reference support when the API adds it.
