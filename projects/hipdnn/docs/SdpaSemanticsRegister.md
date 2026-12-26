# SDPA semantics register

hipDNN's SDPA contract is **cuDNN's SDPA semantics**. This register records every semantic choice where the
use cases disagree: cuDNN, PyTorch (SDPA, AOTriton, FlexAttention), vLLM, and FlashAttention-style kernels.
For each entry it says what hipDNN does today, what the contract is, and where the gaps are.

The CPU and GPU reference implementations are the executable form of this contract. A change to an entry's
**Contract** line must land together with the reference changes and the tests that pin it.

Status values:
- **Aligned**: hipDNN matches cuDNN today.
- **Diverges**: hipDNN differs from cuDNN today. The entry gives the reason, and tracks the fix when one is planned.
- **Extension**: cuDNN does not define or does not support the behaviour, and hipDNN defines it.
- **Adapter**: the framework integration converts; no hipDNN change is needed.

A status may carry its scope in parentheses. An entry whose parts differ gives one status per part.

cudnn-frontend file and line citations refer to tag v1.22.0 unless an entry names another version. Entries are
numbered by topic; SEM-016 to SEM-019 are not used.

Notation: query row `i`, key column `j`, `off = 0` for TOP_LEFT and `off = Skv - Sq` for BOTTOM_RIGHT (per
batch when `seq_len_q/kv` are set).

## Masking and alignment

### SEM-001: Meaning of `left_bound`

- **Status:** Aligned.
- **cuDNN:** `left_bound = L` keeps `j > i + off - L`, so each row sees **L** keys including the diagonal.
  `set_sliding_window_length(L)` is the same field. `left_bound = 0` keeps only keys right of the diagonal, so a
  row is empty only when `right_bound = 0`. The accepted values are in SEM-005.
  - Sources: cudnn-frontend `include/cudnn_frontend/utils/attn_score_modifiers.h:207-247` (retain
    `col + L > row`), `test/python/sdpa/fp16_ref.py:132-147`.
- **hipDNN:** the same for every accepted value. `left_bound` must be positive or -1 (unbounded); the frontend
  nodes, the CPU/GPU graph plans and the hip-kernel-provider band resolution reject 0 and values below -1 (SEM-005).
  - References: `CpuFpReferenceSdpa.hpp` / `CpuFpReferenceSdpaRagged.hpp` `isMasked`, `GpuRefSdpa{Fwd,RaggedFwd,Bwd}.cpp`,
    golden generators' `build_bound_mask` (`utilities/sdpa_common.py`; `--left-bound` is the graph's `left_bound`,
    `--window-left` is FlashAttention's `window_size_left` and is written as `left_bound = W + 1`).
  - Most kernels count the keys left of the diagonal (FlashAttention `window_size_left`), so providers convert once at
    the boundary: `asm_sdpa_engine/plans/SdpaPlanUtils.hpp` `resolveDiagonalBand` stores `left_bound - 1` (asm forward
    and backward, hip_flash2), and `Gfx1151WmmaAttentionNative.cpp` `maskFor` passes `left_bound - 1` as
    `window_left`. The gfx942 dense pack's kernel counts the diagonal too (it keeps
    `(q - W, q]`), so `AttentionDenseNative.cpp` `maskFor`, which both dense packs share, passes
    `left_bound` itself as `sliding_window` for gfx942. The gfx950 dense pack declines windows.
  - `TestCpuFpReferenceSdpaFp64.LeftBoundKeepsLKeysIncludingDiagonalLikeCudnn` pins the count.
- **Other use cases:**
  - FlashAttention, AITER, AOTriton, TransformerEngine and FlashInfer: `window_left = L - 1`.
  - vLLM `sliding_window = W` keeps W keys including self, so it maps to `L = W`.
  - rocKE's own oracle and its `window_left` kernels use the FlashAttention convention; a rocKE kernel of that kind
    served through hipDNN gets `L - 1` from the provider. The rocKE gfx942 dense kernel's `sliding_window` counts W keys
    including self, vLLM's convention, so it gets `L` itself.
- **Contract:** cuDNN's meaning.

### SEM-002: Deprecated `causal_mask` / `causal_mask_bottom_right` combined with explicit bounds

- **Status:** Aligned (hipDNN references); Diverges (rocKE oracle).
- **cuDNN:** the setters compose. The causal setter sets `right_bound = 0` (and BOTTOM_RIGHT for
  `_bottom_right`). Later bound and alignment setters refine it.
- **hipDNN today:**
  - The CPU executor and the dense and ragged GPU references all compose this way, through `PlanUtils.hpp`
    `extractDiagonalBandParams`, as the frontend documents (`SdpaAttributes.hpp:128-135`). Pinned for the ragged
    GPU reference by `TestGpuSdpaRaggedFwdPlanDeprecatedCausalDevice`.
  - Setting both deprecated flags is rejected by `SdpaFwdNode` and `SdpaBwdNode` `pre_validate_node`
    (`validateSdpaDeprecatedCausalFlags`).
  - The rocKE `sdpa_reference.py` (hip-kernel-provider) still forces `(-1, 0)`.
- **Contract:** compose, as cuDNN does. All references use `extractDiagonalBandParams` semantics.

### SEM-003: Causal alignment

- **Status:** Adapter.
- **cuDNN:** explicit `diagonal_alignment`.
- **PyTorch:** dense `is_causal` is TOP_LEFT. The flash and AOTriton ops and `CausalBias(LOWER_RIGHT)` use
  BOTTOM_RIGHT.
- **vLLM:** always BOTTOM_RIGHT (chunked prefill, prefix caching, decode).
- **Contract:** the framework adapter sets the alignment explicitly.

### SEM-004: Window anchoring

- **Status:** Adapter.
- **cuDNN:** the window is anchored to the same diagonal as `diagonal_alignment`.
- **AOTriton:** numeric windows are top-left anchored even when `Sq != Skv`. That differs from PyTorch
  varlen and FlashAttention, which are bottom-right.
- **Contract:** cuDNN. A PyTorch-on-ROCm result that depended on AOTriton's anchoring changes. Record any
  such reports here.

### SEM-005: Band parameter domain

- **Status:** Diverges (deliberately stricter on `left_bound = 0`; `-1` is hipDNN's unbounded value).
- **cuDNN:** an unset bound is unbounded.
  - `left_bound <= 0` is rejected by the backward node always, and by the forward node only on backends before
    9.10. On 9.10 and later the forward node accepts `left_bound = 0`, which keeps only keys right of the diagonal
    (SEM-001).
  - `right_bound < 0` is rejected in both directions.
  - A left bound with `s_q > s_kv` needs padding.
  - Source: cudnn-frontend v1.24.0 `include/cudnn_frontend/node/sdpa_support_surface.h:229-232` (forward left
    bound, backend gate) and `:253-255` (right bound), `scaled_dot_product_flash_attention.h:1239-1242` (backward
    left bound).
- **hipDNN:** `left_bound` must be positive or `-1`; `right_bound` must be `>= -1`. `-1` means unbounded for
  either bound, where cuDNN leaves the bound unset. Both directions reject `left_bound = 0` and values below `-1`
  (frontend nodes, `PlanUtils.hpp` `extractDiagonalBandParams`, hip-kernel-provider `resolveDiagonalBand`).
- **Contract:** hipDNN's domain. Forward `left_bound = 0` is rejected so that forward and backward accept the same
  bands (cuDNN's backward rejects it), and because providers convert to the kernels' `window_left = L - 1`, where
  `-1` means unbounded (the gfx942 dense pack, whose kernel takes the key count `L`, is the exception). A graph that needs this mask can use an explicit bias.

### SEM-006: Bias combined with a band or bottom-right causal

- **Status:** Extension (bottom-right causal with a bias); Aligned (a band with a bias, cuDNN 9.10.2 and later).
- **cuDNN:** the support surface (cudnn-frontend `node/sdpa_support_surface.h`):
  - Bottom-right causal is only supported without bias, ALiBi or dropout (lines 112-114), on every backend.
  - Left and right bounds are only supported without dropout or bias on backends before 9.10.2 (lines 245-251).
  - With paging and `max_seq_len_kv` set, a bias whose last dim is not `max_seq_len_kv` is rejected (lines 296-300).
- **hipDNN today:** the CPU and dense GPU references apply an additive bias and then the band, in any
  combination.
- **Contract:** hipDNN accepts every combination, defined as the bias added to the scaled scores followed by the
  band mask. vLLM and PyTorch need it: chunked prefill with a bias, and windowed models
  with masks.
- **Validation gap:** real cuDNN cannot arbitrate this case, so it rests on the property tests (a band equals a
  -inf bias, so band + bias equals the sum of the two biases).

### SEM-007: Boolean attention masks

- **Status:** Adapter.
- **cuDNN:** a boolean bias is rejected ("Bias mask data type cannot be boolean",
  cudnn-frontend `node/sdpa_support_surface.h:78-80`).
- **PyTorch:** `attn_mask` may be bool (True = attend). The math backend converts it to an additive mask of
  0 / -inf before softmax.
- **Contract:** cuDNN. The PyTorch adapter converts a bool mask to a 0 / -inf additive bias (or, for pure
  causal/band patterns, to the diagonal-band attributes). The references need no bool-mask path.

### SEM-008: Padding (`seq_len_q` / `seq_len_kv`) and the `padding_mask` flag

- **Status:** Extension (the flag is optional); Aligned (padding semantics).
- **cuDNN:** `padding_mask = true` requires both seq_len tensors, and seq_len tensors without the flag are an error
  (cudnn-frontend `node/sdpa_support_surface.h:83-88`). Keys past `seq_len_kv[b]` are masked, query rows past
  `seq_len_q[b]` give O = 0 and Stats = -inf (9.14+; 0 before; `test/python/sdpa/fp16.py:591-600`), and
  bottom-right alignment uses the per-batch offset `seq_len_kv[b] - seq_len_q[b]` (`test/python/sdpa/fp16_ref.py`).
- **hipDNN today:** existing graphs (the golden generator and the checked-in `SdpaFwd/*_group` bundles) send both
  seq_len tensors with `padding_mask = false`. The CPU references and the dense GPU forward reference treat both
  tensors present as padding whatever the flag says, and decline `padding_mask = true` without them or only one
  tensor (`PlanUtils.hpp` `isSupportedSdpaPadding`). Seq_len tensors are INT32 `[B, 1, 1, 1]`, one value per batch.
  The `SdpaFwdRuntimeScale/*_group` bundles carry rank-1 `[B + 1]` seq_len tensors; the frontend rejects that shape
  and the references decline those bundles.
- **PyTorch / vLLM:** varlen and padded batches are expressed by lengths (`cu_seqlens`, `seq_lens`); the adapter
  produces seq_len tensors, so the flag question does not reach them.
- **Contract:** cuDNN semantics; the flag is not required. Padding contents are never read.
- **Open:** whether the frontend should set `padding_mask` automatically when seq_len tensors are given, which
  would make hipDNN graphs cuDNN-valid as well.

### SEM-009: Paged KV cache

- **Status:** Aligned (CPU and dense GPU forward references).
- **cuDNN:** K/V are containers `[num_blocks, H, block_size, D]` with arbitrary strides; page tables are INT32
  `[B, 1, table_size, 1]`; logical key `j` of batch `b` is `container[page_table[b, 0, j / block_size, 0], h,
  j % block_size, :]`. Paging requires padding (both seq_len tensors). `max_seq_len_kv` gives the logical key
  extent and is rejected without paging; a bias's last dim must equal it (cudnn-frontend
  `node/sdpa_support_surface.h:275-315`, `samples/cpp/sdpa/fp16_fwd_with_paged_caches.cpp`).
- **vLLM:** `key_cache` / `value_cache` per layer with one shared `block_table [B, max_blocks]` int32; NHD layout
  `[num_blocks, block_size, H, D]` (or HND); unused table entries point at the null block 0; block sizes are not
  limited to powers of two (Qwen3-Next uses 544/784/1056).
- **Conversion:** vLLM's caches map to containers by strides alone (NHD strides `{bs*H*D, D, H*D, 1}`); its block
  table becomes both page tables, reshaped `[B, 1, max_blocks, 1]`; `seq_lens` becomes `seq_len_kv`.
- **Extent and table width (cuDNN):** an unset `max_seq_len_kv` is inferred in cuDNN's order: a non-paged K's (then
  V's) sequence length, else the bias's last dim, else `rng_dump`'s last dim, else the smaller `table_size *
  block_size` of the two sides. Each table has exactly `ceil(max_seq_len_kv / block_size)` entries
  (`paged_cache_load.h`); a wider table is rejected.
- **hipDNN today:** the CPU reference gathers each paged container into a dense tensor, reading only keys below
  `seq_len_kv`, then runs the padded dense path; the GPU kernel reads pages in place. Both plans infer the extent and
  check the table width as cuDNN does (`sdpaPagedMaxSeqKv`). Pinned by `TestCpuFpReferenceSdpaPropertyPaged` (block
  sizes 1/3/4, NHD strides, shuffled blocks, NaN in the null block and unused slots), the paged applicability cases,
  and ragged Q over paged K/V through the dense rewrite (`*RaggedQOverPagedKv*`).
- **Frontend:** `SdpaFwdNode` applies cuDNN's rules: INT32 `[B, 1, M, 1]` tables, `M` = ceil(max /
  block_size) when `max_seq_len_kv` is set, both seq_len tensors, and no `max_seq_len_kv` without paging. K or V may
  be paged alone, each with its own block size. A packed table (with a ragged offset) is accepted, as cuDNN 9.10.2+
  does; the references read tables unpacked and decline it (`TestSdpaFwdPlanPagedApplicability`, `PackedPageTableK`).
  Pinned by `TestSdpaFwdNode.*Paged*`.
- **External oracle:** `generate_sdpa_fwd_paged_golden.py` (gather-then-dense PyTorch, checked against a naive
  per-row loop in its tests); its bundles cover decode, speculative decode, mixed ragged prefill/decode, windows and
  sinks.

## Softmax and statistics

### SEM-010: Fully masked or empty rows

- **Status:** Aligned (hipDNN references).
- **cuDNN:** O = 0 and Stats = -inf (padded query rows since 9.14).
- **PyTorch math, Flex, vLLM and FlashInfer:** O = 0, LSE = -inf.
- **FlashAttention and AOTriton kernels:** LSE = +inf.
- **JAX-XLA:** mean(V).
- **hipDNN today:**
  - All forward references: O = 0, LSE = -inf.
  - CPU backward: such a row contributes zero to every gradient, including a row masked entirely by an additive
    -inf bias. Pinned by `TestCpuFpReferenceSdpaClosedFormDeadRow` (LSE and recomputed-softmax paths).
  - The GPU backward reference (`GpuRefSdpaBwd.cpp`) follows the same rule; pinned by the dead-row cases of
    `TestGpuSdpaBwdFp32`.
- **Contract:** O = 0, LSE = -inf, and that row contributes 0 to dQ, dK and dV. Engines whose kernels store
  +inf normalize before returning.

### SEM-011: LSE base, dtype and layout

- **Status:** Aligned.
- **cuDNN:** natural log, fp32, `[B, H, Sq, 1]`.
- **Other use cases:** FlashInfer uses log2. vLLM uses packed `[Hq, T]` for varlen.
- **hipDNN today:** natural log, fp32, `[B, H, Sq, 1]` dense. The ragged CPU and GPU references accept a ragged
  LSE with its own offsets and lengths.
- **Contract:** cuDNN. A ragged LSE follows the ragged-offset model.

### SEM-012: Softmax probability precision in the reference

- **Status:** Aligned.
- **cuDNN Python reference:** fp32 P.
- **hipDNN today:** the CPU reference and the GPU graph plans (dense and ragged) compute P in fp32, so the GPU
  reference is an independent oracle for bf16 as well. Rounding P to bf16 before P@V (what the AITER kernel does) is
  available only as an explicit opt-in emulation mode (`GpuSdpaFwdOptions::probabilityMode` for `GpuFpReferenceSdpa::fprop`,
  `providerSdpaProbabilityMode`).
- **Contract:** fp32 P in every reference by default.
- **Watch:** provider engines checked against the GPU reference in bf16 lose the matching P rounding; the difference
  is expected to stay inside bf16 tolerances.

### SEM-013: Default scale

- **Status:** Aligned (hipDNN references); Diverges (rocKE oracle).
- **cuDNN:** no scaling unless `attn_scale` is set.
- **PyTorch and vLLM:** default to 1/sqrt(D), but the adapter always passes the scale explicitly.
  vLLM uses per-model scales (Gemma `query_pre_attn_scalar`, DeepSeek `mscale`).
- **hipDNN today:** C++ references and golden data use 1.0. rocKE `sdpa_reference.py` defaults to
  1/sqrt(D).
- **Contract:** cuDNN.

### SEM-014: Bias gradient (dBias)

- **Status:** Aligned (CPU and GPU backward references).
- **cuDNN:** dBias is a reduction (ADD) of dS into the dBias tensor, whose shape need not match the bias tensor's
  (cudnn-frontend `node/scaled_dot_product_flash_attention.h`, `red_dP_dBias`). dS is taken before the attention
  scale because the bias is added after scaling. cuDNN's own tests compare it with autograd for a
  `(1, H, Sq, Skv)` bias (`test/python/sdpa/fp16.py`).
- **PyTorch (AOTriton mem-efficient):** returns the gradient of the expanded `(B, Hq, Sq, Skv)` bias, and autograd
  sums it back to the user's broadcast shape. Same values after that reduction.
- **hipDNN today:** the CPU backward computes dBias in the bias tensor's shape and dtype, summing over broadcast
  dims. Band-masked positions and dead rows give 0. Pinned by finite differences
  (`TestCpuFpReferenceSdpaGradCheckDBias`, mutation-checked against using the scaled dS).
  `SdpaBwdNode` rejects a dBias with no bias, or whose dims or dtype differ from the bias's, and fills empty dBias
  dims and dtype from the bias.
- **Contract:** cuDNN reduction semantics (sum of unscaled dS over broadcast dims). Requiring dBias to have the bias
  tensor's shape and dtype is a stricter hipDNN rule; cuDNN does not require dBias to match Bias's shape.

### SEM-015: Dropout

- **Status:** Aligned (cuDNN's explicit-mask ("custom") dropout, CPU and GPU references; Philox dropout with
  RNG_DUMP, forward and backward; Philox dropout from seed and offset, served by the FlyDSL backward engines and
  drawn by the CPU and GPU references).
- **cuDNN:** forward `O = (P ∘ M · s) V` with mask M `[B|1, H|1, Sq, Skv]` and `dropout_scale` s; Stats are the
  pre-dropout softmax's. Backward (composite lowering, `scaled_dot_product_flash_attention.h`):
  `D = rowsum(dO ∘ O) · dropout_scale_inv` (1 when absent), `dS = s · P ∘ (M ∘ dP − D)`, `dV = (P ∘ M · s)ᵀ dO`,
  dBias reduces that dS. With `dropout_scale_inv = 1/s` this is the exact gradient; without it, only for s = 1.
  Forward and backward lower to the same Bernoulli(1−p) rng op from the same seed and offset.
- **PyTorch / AOTriton:** Philox dropout with seed/offset; the keep mask is not exposed except through test
  helpers (`_fill_mem_eff_dropout_mask_`).
- **hipDNN today:** the CPU forward and backward references implement the explicit-mask form (FLOAT mask,
  one-element FLOAT scale, optional scale_inv). Without RNG_DUMP the CPU and GPU references draw the Philox mask
  below from `dropout_probability` in (0, 1) and an INT32 or INT64 seed and offset (INT32 sign-extended to 64
  bits). Pinned by `TestCpuFpReferenceSdpaGradCheck.ExplicitMaskDropout`
  (mutation: dropping the scale_inv factor fails dQ, dK and dBias).
- **Philox dropout:** validated through RNG_DUMP. A forward graph with `dropout_probability`, seed,
  offset and an `rng_dump` output FLOAT `[B, H_q, Sq, Skv]` is accepted by the CPU and GPU forward references, which
  draw the mask below from the seed, offset and probability, write it into the dump (whatever the dump held; all
  ones at probability 0) and apply it with scale `1/(1−p)`. Forward engines that claim Philox
  dropout must support RNG_DUMP. Without RNG_DUMP the CPU and GPU
  references draw the mask below from the seed, offset and probability, forward and backward, with K and V not
  paged; an engine with another stream fails against them. The integration harness checks the engine's
  dumped mask (values in {0, 1}, keep rate within a 6-sigma binomial bound of `1−p`), then compares it with the
  reference's own dump, element by element and bit for bit, over the live positions only: the rows below
  `seq_len_q` and the keys below `seq_len_kv` of each batch, padded or packed (the entries past them are draws
  nobody uses). It names the first differing element (batch, head, row, key). `rng_dump` stays out of the
  tolerance comparison, and a golden verifier, which has no reference dump, does not compare it
  (`harness/bundle/RngDumpHandoff.hpp`).
- **Philox mask bits (hipDNN extension; cuDNN does not define them):** engines that implement Philox dropout
  draw AOTriton's mask, so a PyTorch-on-ROCm backward can regenerate it: bit for bit with AOTriton 0.14.1
  (PyTorch 2.16) and later; AOTriton 0.11.1 (PyTorch 2.10) swaps words 1 and 2 of each group of four keys, and
  the releases between are not checked. The generator is Philox4x32-10 keyed by
  the seed. Element (b, h, i, j) uses counter `offset + ((b·Hq + h)·Sq + i)·⌈Skv/4⌉ + ⌊j/4⌋` and word `j mod 4`.
  It is kept iff that word, read as int32, exceeds `int32(f32(p − 0.5)·2³²)`. Sq and Skv are the graph's declared
  extents (`dims[2]` of Q and K), and h is the query head. The plane product `(b·Hq + h)·Sq·⌈Skv/4⌉` is computed in
  64 bits, forward and backward. AOTriton's Triton kernels compute it in 32 bits, so its masks match only while
  `(B·Hq − 1)·Sq·⌈Skv/4⌉ < 2³¹`.
  - **Scope:** the contract binds every engine that serves Philox dropout, forward and backward. The FlyDSL backward
    engines regenerate the mask from seed and offset, so their gradient is correct only when the forward drew its
    mask under this contract. Seeded dropout follows this contract, not cuDNN's random stream.
  - **Padded or packed (ragged THD) storage:** `b` is the sequence's index, and `i`, `j` are positions within that
    sequence. They are not token indices in the packed buffer, and Sq and Skv stay the declared extents (the
    maxima), not the sequence's own lengths. This is AOTriton's varlen counter layout (`off_z`, `Max_seqlen_q/k`),
    which PyTorch's varlen flash path feeds with its `max_seqlen_q/k`.
  - So the dense, padded and packed forms of one problem draw the same mask, and the RNG dump of a padded or
    packed graph is the dense FLOAT `[B, H_q, Sq, Skv]` at those positions. Its entries past a sequence's lengths
    hold draws the engine discards.
  - The references run a packed graph as its dense padded rewrite, draw the padded twin's mask and, with a dump,
    write it into the dense dump
    (`TestRaggedSdpaDensify.PhiloxDropoutThroughTheRewriteWritesThePaddedTwinsMaskToTheDump`,
    `TestGpuRaggedSdpaDensifyDevice.PhiloxDropoutWithItsDumpMatchesCpu`). Without a dump the CPU and GPU
    references draw the padded twin's mask
    (`TestRaggedSdpaDensify.PhiloxDropoutWithoutDumpDrawsThePaddedTwinsMask`,
    `TestGpuRaggedSdpaDensifyDevice.PhiloxDropoutWithoutADumpMatchesCpu`).
- **Probability 0 (forward Aligned, backward Diverges; without `rng_dump`):** a forward graph with `dropout_probability = 0` and no `rng_dump`,
  explicit mask or `dropout_scale` drops nothing, so the CPU and GPU forward references compute it as no dropout
  (`isSdpaZeroProbabilityDropout`): bit-identical to the graph without dropout fields. A seed and an offset may be
  given or absent; they are not read, but a named one must be in the graph. Being no dropout, it also combines with
  cuDNN's sdpa_fp8 softmax / output scaling (SEM-024), which declines every other dropout form: O and the amax
  outputs are bit-identical to the scaled graph without dropout. The forward matches cudnn-frontend v1.24.0: a
  probability of 0 builds no dropout (`scaled_dot_product_flash_attention.h:839-842`, backend 8.9.3 and later; the
  unified node sets dropout only for a probability other than 0, `:2449`). Pinned by
  `TestSdpaFwdPlanZeroDropout` and `TestGpuSdpaFwdPlanZeroDropoutDevice`. The backward references treat the same form as no
  dropout (`isSdpaZeroProbabilityDropout` on the backward attributes, which also requires `dropout_scale_inv` absent):
  dQ, dK and dV are bit-identical to the graph without dropout fields. A seed or offset named without a probability
  is declined by every reference.
  Pinned by `TestSdpaBwdPlanZeroDropout` and `TestGpuSdpaBwdPlanZeroDropoutDevice`. The backward diverges from
  cudnn-frontend v1.24.0, whose backward builds its RNG node from seed and offset whatever the probability
  (`scaled_dot_product_flash_attention.h:1496-1512`), where hipDNN's backward reads neither at probability 0; it is
  listed in [KNOWN_DIVERGENCES.md](./KNOWN_DIVERGENCES.md#sdpa-dropout-random-stream).
- **Probability 0 with `rng_dump` (Diverges from cuDNN forward):** when `rng_dump` is attached at
  `dropout_probability = 0` with an INT32 or INT64 seed and offset, both the forward and backward CPU and GPU
  references write an all-ones keep mask (`1.0`) into `rng_dump`. In contrast, `cudnn-frontend v1.24.0` skips
  dropout completely at forward `p == 0` (leaving `rng_dump` unwritten), and FlyDSL declines `rng_dump` at `p == 0`;
  listed in [KNOWN_DIVERGENCES.md](./KNOWN_DIVERGENCES.md#sdpa-dropout-random-stream).
- **Backward RNG_DUMP:** a backward graph with `dropout_probability` in `[0, 1)`, seed, offset and an `rng_dump`
  output (set with `set_rng_dump`, FLOAT `[B, H_q, Sq, Skv]`) is accepted by the CPU and GPU backward references.
  They draw the mask (all ones at probability 0), write it into the backward dump and apply it with
  `dropout_scale = 1/(1−p)` and `dropout_scale_inv = 1−p`, as above. The harness hand-off scans the backward node
  the same way. cuDNN's frontend
  validates nothing about the dump and ignores it without a dropout probability; hipDNN's frontend also stores it
  unchecked, and a reference or engine declines a dump with no Philox dropout (cause `rng_dump`).
- **Forward and backward dumps:** the contract is that both are bitwise equal for the same `(seed, offset, p,
  shape)`. No test pins it: no engine emits a forward or backward dump yet, and a test needs one that emits both.

## Score modifiers (extensions and conventions)

### SEM-020: Softcap

- **Status:** Extension (references only; not expressible in the graph).
- **cuDNN:** no attribute; only possible through score_mod.
- **vLLM (Gemma2) and Flex:** `c * tanh(S / c)` after scaling, before the mask and bias.
- **hipDNN today:** the CPU forward/backward references and the GPU forward/backward references take an optional
  `softcap` argument (finite, > 0) with that order: scale, softcap, bias, masks. Backward: dBias takes the
  post-softcap gradient, dQ and dK also take `1 - tanh^2(s / c)`. Pinned by
  `TestCpuFpReferenceSdpaScoreModGradCheck`, `SoftcapClosedFormAndLargeCapLimit` and
  `TestGpuSdpaScoreModFp32` (mutations: missing derivative, missing forward cap).
- **Plan:** a first-class attribute will be added; the schema, frontend, backend and engine plumbing is not yet
  done, so nothing in a graph reaches it. Engines that decline from hand-written attribute lists must add it
  to those lists when it lands.

### SEM-021: ALiBi

- **Status:** Aligned (FA/TE differ by convention).
- **cuDNN:** adds `(j - i) * slope`, and requires causal.
- **FlashAttention and TransformerEngine:** `-slope * |i + Skv - Sq - j|`. Under BOTTOM_RIGHT with
  Skv > Sq the output O is the same but the LSE differs.
- **hipDNN:** the references implement cuDNN's form: `(skv - sq) * slope(h)` added after the bias, with cuDNN's
  per-query-head slopes (`get_alibi_slope`: 2^(-8 (h+1)/n) for the closest power of two n <= H, then
  2^(-4 (2j+1)/n)). The plans accept `alibi_mask` only with top-left causal masking, as cuDNN does; bottom-right or
  non-causal ALiBi is declined. The frontend accepts those graphs, so the decline is a reference choice
  that follows cuDNN, not an API limit. The backward has no extra term.
- **Contract:** cuDNN. Adapters for FA/TE-style ALiBi must convert to cuDNN's form or use an explicit bias.

### SEM-022: Attention sinks

- **Status:** Aligned (CPU and dense GPU forward references; CPU and GPU backward references with dSink).
- **Agreed semantics:** one unscaled logit per head, counted in the softmax denominator only, with no V row,
  and included in the LSE. cuDNN shape `[1, H_q, 1, 1]`, fp32 (cudnn-frontend `test/python/sdpa/fp16_ref.py`):
  `M = max(max_j s_j, sink)`, denominator `Σ exp(s_j − M) + exp(sink − M)`.
- **Consequence:** a row with no live key but a finite sink has O = 0 and **LSE = sink**, not -inf. Padded query
  rows stay O = 0, LSE = -inf.
- **dSink:** the logits of a row are `[s_1 … s_n, sink]`; the sink column has no V row, so softmax backward gives
  `dSink[h] = − Σ_b Σ_{q < seq_len_q[b]} exp(sink[h] − LSE[b,h,q]) · D[b,h,q]` with `D = rowsum(dO ∘ O)`, the
  raw rowsum before any `dropout_scale_inv` factor (the sink is never dropped). LSE is the forward Stats, which
  include the sink. dSink has shape `[1, H_q, 1, 1]` and sums over batch and query rows only (GQA: indexed by
  query head). Padded rows and rows with LSE = -inf contribute 0. With the sink in the LSE, dQ, dK and dV need
  no extra term. cuDNN's python reference negates (`fp16_ref.py:377-381`, v1.24.0); the C++ composite
  (`scaled_dot_product_flash_attention.h:1532-1551`) shows no visible negation in the frontend. hipDNN pins `-`
  by derivation, finite differences and an FP64 autograd golden.
- **Dtype:** cuDNN's frontend checks neither sink nor dSink; its tests allocate FLOAT `(1, H_q, 1, 1)`. hipDNN
  accepts FLOAT, or BFLOAT16 or HALF equal to Q's data type (the graph I/O data type when Q's is unset) set on
  the sink itself, dims exactly `[1, H_q, 1, 1]`, in the forward and the backward, and dSink must have the sink's
  data type. Any other type, an FP8 sink in an FP8 graph included, fails `validate()` with `INVALID_VALUE`
  (`TestSdpaFwdNode.PreValidateSinkDataTypeReferentIsQ`, `TestSdpaBwdNode.PreValidateFailsSinkInFp8Dtype`). An untyped
  sink or dSink, including one whose type `fill_from_context` supplied from the graph, must be FLOAT, so a FLOAT
  buffer left untyped is never read as the graph's 16-bit type. The wider range is a supported superset: every
  graph cuDNN accepts is accepted unchanged, and a model-dtype sink (vLLM, HF) needs no conversion. The FlyDSL
  forward sink objects already read a 16-bit sink (hip-kernel-provider `flydsl/COVERAGE.md`). Behavior change in
  the forward: the forward sink, previously FLOAT only, now also accepts BFLOAT16 or HALF equal to Q's data type set on the sink
  (`TestSdpaFwdNode.PreValidateSinkShapeAndType`, `GraphValidateAcceptsASinkTypedInQsDataType`); an untyped sink
  in a 16-bit graph still fails (`GraphValidateRejectsUntypedSinkInAHalfGraph`). A dSink without a sink fails
  with `ATTRIBUTE_NOT_SET`; a sink without a dSink is accepted, as in cuDNN. Ragged Q/K/V/O with a sink is
  accepted. The references read and write either data type, accumulate in fp32 and round once.
- **hipDNN today:** both references implement the forward sink and the backward dSink. Pinned by
  `SinkWithUniformScores`, `SinkOnFullyMaskedRow`, `SinkEqualsExtraZeroValueKey`, CPU/GPU parity and the paged sink
  golden bundles; backward by `SinkEqualsExtraZeroValueKeyBackward`, `SinkBackwardUniformScores`,
  `TestCpuFpReferenceSdpaGradCheck.SinkDSink` and `SinkDSinkWithExplicitMaskDropout` (mutation: scaling D by
  `dropout_scale_inv` fails).
- **vLLM:** sinks are in the model dtype and kernels upcast them.
- **Providers:** an engine whose kernels read the caller's (sink-inclusive) LSE serves a graph with `sink_token`
  and no `dsink_token` unchanged, since dQ, dK and dV depend on the sink only through Stats (cuDNN's backward reads
  the sink only for dSink, `scaled_dot_product_flash_attention.h:1322, 1532-1551`). The ASM SDPA backward engine
  and the merged FlyDSL backward engine serve such a graph; a dSink still makes them decline. FlyDSL split
  behavior is unchanged. The FlyDSL forward matchers serve a FLOAT sink and a BFLOAT16 or HALF sink equal to Q's
  data type, and decline any other sink data type.
- **Note:** AITER's test uses an LSE without the sink for dSink; do not follow it.

### SEM-023: Max and Sum_exp row statistics

- **Status:** Aligned.
- **cuDNN:** `Max` = row max of the masked scores, raised to the sink logit when there is a sink;
  `Sum_exp` = sum of exp(s - Max) over the live keys plus exp(sink - Max). Stats (LSE) = Max + log(Sum_exp).
  - Source: cudnn-frontend `test/python/sdpa/fp16_ref.py` (score_max_ref, score_sum_exp_ref).
- **hipDNN:** the same, FLOAT [B, H, Sq, 1] (the GPU reference takes rank 3 like the LSE). A row with no live key
  and no sink has Max = -inf and Sum_exp = 0, so LSE = -inf (SEM-010); with a sink, Max = sink and Sum_exp = 1.
  Rows past seq_len_q have Max = -inf and Sum_exp = 0.
- **Other use cases:** cuDNN added these for Muon-clip style score monitoring; FlashAttention and vLLM expose only
  the LSE.

### SEM-024: fp8 softmax and output scaling (cuDNN sdpa_fp8)

- **Status:** Aligned (up to 128 keys per row); Diverges (more keys, by fp8 tile rounding, below).
- **cuDNN:** with fp8 Q/K/V: S = (Q K^T) * descale_q * descale_k * scale (+ bias, masks); P is the unnormalized
  exp(S - m), stored in the input fp8 type as fp8(P * scale_s), and P @ V is multiplied by descale_s * descale_v;
  the result is divided by the sum of the *unquantized* exp (plus the sink term). O = fp8(O_f * scale_o);
  amax_o = max |O_f|. cuDNN's reference computes this online per 128-key tile, so m is the running row max of
  the tiles seen so far, not the final one.
  - Source: cudnn-frontend `test/python/sdpa/fp8_ref.py` (compute_ref), scales from `helpers.py`.
- **hipDNN:** the references quantize exp(S - Max) with the final row max (Max includes the sink). With at most
  128 keys this is exactly cuDNN's computation: the fp8 golden bundles (`generate_sdpa_fwd_golden.py
  --fp8-scaling`) reproduce cuDNN's `compute_ref` bit for bit. With more keys, earlier tiles see a smaller m and
  their P lands on different fp8 codes; the difference is a quantization artifact, not a different softmax.
  amax_s = max exp(S - Max) over live keys before scale_s (1 for any row whose max is a key; below 1 when the sink
  dominates). Encoding is round-to-nearest-even and saturating (hipdnn_data_sdk); PyTorch's cast does not
  saturate, which only matters past the fp8 range. scale_s / descale_s need fp8 inputs; scale_o and the amax
  outputs are accepted with any fp8 graph. Dropout with fp8 scaling is declined, except probability-0 dropout
  without an rng_dump, which is no dropout (SEM-015).
- **Contract:** cuDNN for <= 128 keys. A tile-faithful mode would need the tile size as an input.

### SEM-025: Block-sparse mask

- **Status:** Aligned (forward only; cuDNN's backward node takes no block mask).
- **cuDNN:** `block_mask` is UINT8 `[B, H_q, ceil(Sq / 128), ceil(ceil(Skv / 128) / 8)]`. Bit i of byte j
  enables the 128 x 128 score tile in tile row `sq / 128` and tile column `8 j + i`; a clear bit adds -inf to the
  tile's scores.
  - Source: cudnn-frontend `test/python/sdpa/fp16_ref.py` (block_mask expansion) and `fp16.py` (shape).
- **hipDNN:** the references mask the cleared tiles' keys to -inf with the band, in absolute positions; padding
  and paging do not move tiles (Skv is the paged key extent). A row whose every key is cleared behaves as
  SEM-010. The plans check the dtype and shape; the golden generator's `--block-mask` expansion is identical to
  cuDNN's code.
- **Contract:** cuDNN.

## Ragged layouts

### SEM-026: Ragged layout validation

- **Status:** Diverges (reference container; deliberately stricter).
- **cuDNN:** a ragged tensor is addressed from its per-batch offsets and strides. The frontend checks only graph
  attributes (ragged needs padding, backend and architecture gates, paged plus ragged from backend 9.7); it never
  reads offset values, so it does not validate overlapping layouts and defines no behaviour for them.
  - Source: cudnn-frontend v1.24.0 `include/cudnn_frontend/node/sdpa_support_surface.h:27-30, 90-92, 281-283`,
    `scaled_dot_product_flash_attention.h:486-507` (ragged offsets added to the node).
- **hipDNN:** the Data SDK `RaggedTensor` rejects, at construction, layouts whose non-empty batches share a token
  row, dense views that break the sorted-stride rule, negative strides, origins that are not whole tokens, and
  `seq_len` values outside `[0, S_max]`. Zero-stride broadcast axes are accepted. The frontend and the
  `isApplicable` gates see graph attributes only, so the rule applies where offset values are on the host: bundle
  loading and the CPU and GPU references (RFC 0014, Known limitations item 8). Pinned by `TestRaggedLayoutRows`
  (`AliasingRowsAreRejectedByRule`, `OverlapRuleBoundaryIsOneSharedRow`, `SortedStrideRuleExemptsSizeOneAxes`) and
  `TestRaggedLayoutRejections`.
- **Contract:** every logical element has exactly one address, so outputs are written once and the element count
  and footprint are well defined. A use case that needs aliased read-only inputs (for example a shared prefix)
  would relax the rule for inputs only.
- **Engines:** the FlyDSL packed prefill engines (RDNA prefill, aiw, CDNA generic) address each batch at its origin
  for its length, origins in any order and with gaps, and write no element outside a batch; they serve
  token-major and head-major (`sequenceStride >= headDim`) INT32 tables and lengths at batch stride 1, and decline
  INT64 tables, other batch strides, and overlapping sequence strides (`sequenceStride < headDim`)
  (hip-kernel-provider `flydsl/COVERAGE.md` §5.9, §7.10; SEM-028).
  That holds for a valid table: the caller must keep each origin plus its length inside the allocation, with no
  two batches overlapping, and must provide aligned sequence starts: each `offset[b] * multiplier` keeps the
  tensor's declared alignment (16 bytes by default), matching `cudnn-frontend` develop (`docs/operations/Attention.md`,
  after v1.33.0). The engines never read the table values on the host, so none of this is checked; a violation is
  undefined (wrong results without an error, or a fault). Both the FlyDSL SDPA backward engines and the FlyDSL SDPA
  forward prefill engines (`sdpa_cdna`, `sdpa_rdna`, `sdpa_aiw`, `sdpa_head_pad`) serve independent per-operand tables
  and any `ragged_offset_multiplier >= 1` under that precondition (`<= INT32_LIMIT` on CDNA forward; multiplier > 1 is
  a hipDNN extension). `ASM_SDPA_ENGINE` still requires Q/O and K/V to share tables with a multiplier equal to the
  sequence stride ([KNOWN_DIVERGENCES.md](./KNOWN_DIVERGENCES.md#sdpa-ragged-offsets-in-element-units)). For head-major
  packed Q/K/V/O, the caller must also keep `head_stride >= total_tokens * seq_stride` (since total tokens live on
  device, the full bound is not checked on the host, mirroring the head-major LSE precondition; when `B > 1`, `S == 1`,
  and `multiplier == seq_stride`, the host overlap check steps `SEQ_AXIS` as extent 2, so `H > 1` operands still
  require `head_stride >= D + seq_stride`, or `head_stride >= 1 + seq_stride` for packed LSE, even if runtime
  `total_tokens <= 1`). When a packed operand has no per-batch length tensor and a head dimension not divisible by 8,
  the FlyDSL head-pad copy keeps the caller's token table (or converts an element-unit table to token units) and sizes
  its workspace for `B * S` tokens; the caller must keep `ragged_offset[b] + len[b] <= B * S` (in tokens) for every
  batch `b` (out-of-range origins are undefined behavior).
  The ASM SDPA forward engine (gfx942, gfx950; AITER group mode) serves ragged Q, K, V and O whose offsets are in
  token units (multiplier equal to the sequence stride), Q and O on one INT32 `[B+1, 1, 1, 1]` table and K and V on
  another, with an optional stats tensor laid out as AITER's `[H, total_q]` LSE (ragged on the Q/O table, sequence
  stride 1, head stride at least `B * S_q` when `H > 1`), and optional `cu_seq_len_q/kv` with `padding_mask`. It writes
  only each batch's rows, so gap rows of O and the LSE between or after batches are left unwritten. It reads the
  table values only on the device, so the caller must also keep: each length at most its side's `S_max` (the kernel
  takes the raw offset difference, not `min(diff, S_max)`, when there is no `cu_seq_len`); each Q origin plus its
  length at most the stats head stride; and every O and LSE row inside its allocation, with no two batches
  overlapping (`SdpaFwdArgsBuilder.hpp`, `SdpaFwdLaunchParams.hpp`).

## vLLM forms

### SEM-027: FlashAttention / vLLM sliding windows

- **Status:** Adapter.
- **FlashAttention:** `window_size = (left, right)`, -1 unbounded; query row `i` sees keys
  `[i + Skv - Sq - left, i + Skv - Sq + right]` inclusive, always anchored at the bottom-right diagonal
  (`flash_attn_interface.py`). FA turns a non-causal `(w, 0)` into `(w, w)`.
- **vLLM:** stores sliding window `W` as `(W - 1, 0)` on decoder layers and `(W - 1, W - 1)` on encoder layers, so a
  decoder row sees W keys, the diagonal included; no window is `(-1, -1)`. Its hybrid allocator nulls the blocks a
  window has left behind in the block table.
- **Mapping** (`left_bound` counts the diagonal, SEM-001; BOTTOM_RIGHT for every row):

  | FA / vLLM | `left_bound` | `right_bound` | `diagonal_alignment` |
  |---|---|---|---|
  | decoder `(W - 1, 0)` | `W` | `0` | BOTTOM_RIGHT |
  | encoder `(W - 1, W - 1)` | `W` | `W - 1` | BOTTOM_RIGHT |
  | non-causal FA `(w, w)` | `w + 1` | `w` | BOTTOM_RIGHT |
  | causal `(-1, 0)` | unset | `0` | BOTTOM_RIGHT |
  | any `(l, r)` | `l + 1`, unset if `l = -1` | `r`, unset if `r = -1` | BOTTOM_RIGHT |
  | none `(-1, -1)` | unset | unset | either |

- **hipDNN:** no rule change; the bounds already express every FA window. The references with this mapping equal an
  oracle written in FA's terms, dense and paged, padded and ragged (`FaWindowsMapToHipdnnBounds` in
  `TestSdpaFwdPlanVllmForm` and `TestGpuSdpaFwdPlanVllmFormDevice`). Keys no row sees (outside every row's window, past
  `seq_len_kv`, in null or unreferenced blocks) are never read into the result: NaN or infinity there gives the same
  bits as zeros (`KeysNoRowSeesDoNotLeak`). The FlyDSL engines read no V at a key no row of their query block sees
  either, on every family, so NaN or infinity at a key no row sees reaches no output there too (hip-kernel-provider
  `flydsl/COVERAGE.md` §5.7; a non-finite V at a key some row of a tile sees still reaches that tile's other rows).
  The FlyDSL backward engines (merged and split) behave the same: NaN or infinity in K, V or both at keys no row sees
  (outside every row's window, past a batch's valid key length, the straddled tile included) leaves dQ, dK and dV
  finite and equal to the reference, with dK and dV exactly 0 at those keys (`TestFlydslSdpaBwdRemovedKeys`).

### SEM-028: Ragged Q with `seq_len_kv` alone, non-paged K/V

- **Status:** Existing hipDNN behaviour, documented (PyTorch / AOTriton varlen `seqused_k`, vLLM's non-paged call);
  no API change. The frontend and the references already accept the form on develop; this entry records what it
  means and which engines serve it.
- **cuDNN:** frontend 1.24 requires both seq_len tensors with `padding_mask` (SEM-008), ragged operands included
  (`node/sdpa_support_surface.h`). cuDNN 9.25 (cudnn-frontend from v1.27.0; v1.25.0 and v1.26.0 reject the mixed form) spells the same
  form `cu_seq_len_q` (cumulative query lengths) + `seq_len_kv`. The hipDNN frontend, references, and FlyDSL
  forward prefill engines (`sdpa_cdna`, `sdpa_rdna`, `sdpa_aiw`, `sdpa_head_pad`) serve `cu_seq_len_*` including this
  mixed form on dense and ragged graphs (`ASM_SDPA_ENGINE` takes `cu_seq_len_*` only on both sides).
- **PyTorch / AOTriton:** varlen attention packs Q through `cu_seqlens_q` and K/V through `cu_seqlens_k`; `seqused_k`
  gives each sequence's used keys (at most its K slot) and there is no `seqused_q`. AOTriton reads Q's lengths from
  `cu_seqlens_q` and K's from `seqused_k` (its `varlen_seqused_k` bits). vLLM's non-paged call has dense or packed
  K/V with `seq_lens` and only `query_start_loc` for Q.
- **hipDNN:** a ragged Q may come with `seq_len_kv` and no `seq_len_q`, K/V packed (`seqused_k`) or dense, with or
  without `padding_mask`: each sequence's query rows are the differences of Q's ragged offsets, its keys the first
  `seq_len_kv[b]` of its slot (or of the dense extent), and a bottom-right diagonal sits at `seq_len_kv[b] - Sq_b`.
  The forward node requires both lengths only with paged K/V (SEM-009). The CPU and GPU references derive
  `seq_len_q` from the offsets (`RaggedSdpaDensify.hpp`): bit-identical to the same graph with
  `seq_len_q = diff(offsets)`, equal to an oracle in FlashAttention's terms, and keys past `seq_len_kv` holding NaN
  or infinity are never read (`TestSdpaFwdPlanSeqLenKvOnly`, `TestGpuSdpaFwdPlanSeqLenKvOnlyDevice`). A `seq_len_kv` past
  its slot is an error, as PyTorch forbids it. The same problem with both lengths (cuDNN 1.24's form,
  `seq_len_q = diff(offsets)`) has the same meaning and result.
- **Engines:** the FlyDSL RDNA prefill (gfx11, gfx12), aiw (gfx12) and CDNA generic prefill engines serve the
  packed form, K's sequences at origins in any order (SEM-026); a dense K/V beside the ragged Q declines there
  (the references serve it). When Q/O's head dimension is not divisible by 8, Q/O has no `seq_len_q`, so the
  FlyDSL head-pad copy keeps Q's token table (or converts an element-unit table to token units) and sizes its
  workspace for `B * S` tokens; the caller must keep `ragged_offset[b] + len[b] <= B * S` (in tokens) for every
  batch `b` (out-of-range origins are undefined behavior; SEM-026).
- **Conversion:** `cu_seqlens_q` / `query_start_loc` becomes Q's (and O's, the LSE's) ragged offset; `cu_seqlens_k`
  K's and V's; `seqused_k` / `seq_lens` becomes `seq_len_kv` `[B, 1, 1, 1]`. All views, no copy.

## Backward options and operands

### SEM-029: Backward determinism and `max_total_seq_len`

- **Status:** Aligned (store and the ragged check); Extension (per-engine determinism claims).
- **cuDNN:** `set_deterministic_algorithm(bool)` and `set_max_total_seq_len_q/kv(int64_t)` are plain stores
  (cudnn-frontend v1.24.0 `graph_properties.h:2387-2394, 2475-2477`). `max_total_seq_len_q/kv` with no ragged
  offset on Q, K, V or O fails with `GRAPH_NOT_SUPPORTED` "only supported with packed layout"; one check covers
  both values and there is no positivity check (`scaled_dot_product_flash_attention.h:1221-1224`). The value only
  sizes workspace; cuDNN resets it silently on some backends and head dims (`:1333-1355`). Determinism is
  rejected per hardware (`:1275-1291`).
- **hipDNN:** `SdpaBackwardAttributes::is_deterministic_algorithm` and `max_total_seq_len_q/kv` round-trip through
  the schema, the backend attributes (`HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT`,
  `HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT`, `HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT`) and JSON.
  `validate()` accepts both determinism values. `max_total_seq_len_q/kv` without a ragged Q, K, V or O fails with
  `GRAPH_NOT_SUPPORTED`, as cuDNN does. The packer writes `HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT`
  only when it is true and the unpacker reads a missing attribute as false, so a graph that uses none of the
  six new backward fields lowers through a backend that rejects their ids
  (`TestSdpaBwdPackUnpack.GraphUsingNoNewFieldLowersThroughABackendThatRejectsThem`).
- **`max_total_seq_len_q/kv`:** the physical token span of the packed Q (K/V) buffer, at least
  `max(offset[b] + len[b])` over the batch (cudnn-frontend `docs/operations/Attention.md:761-781`). It is
  serialized so that an engine can read it to size buffers and set its sequence-length arguments. No in-tree
  engine reads it yet: the ASM SDPA engine declines grouped (ragged) backward graphs, and its grouped backward
  (ALMIOPEN-3364) is the intended reader. Engines that do not need it ignore it. As in cuDNN, `validate()` checks only
  raggedness: neither value is compared with Q's or K's `dims[2]`, which may be a padded or bucketed bound above the
  packed token count. `TestSdpaBwdNode.PreValidateSucceedsMaxTotalSeqLenBelowDims` pins it.
- **Determinism claims:** a request reaches every engine; an engine that cannot guarantee run-to-run bitwise
  equality declines it. The ASM backward engine declines (dQ accumulates with atomics). The CPU and GPU
  references serve it (sequential or fixed-order, one writer per output). The cache key separates graphs that
  differ in `is_deterministic_algorithm` or in either `max_total_seq_len`. An out-of-tree plugin that does not read the field
  ignores it.
- **Silent reset:** cuDNN resets the value on some backends and head dims; hipDNN does not.
- **Contract:** cuDNN for storage and the ragged check. Determinism is per graph through `is_deterministic_algorithm`.

## Process

- Add an entry when a reference change, provider or adapter exposes a disagreement between use cases.
- An entry stays open until the references and their tests encode the contract.
