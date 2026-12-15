# Choosing the corpus operation and facets

Shape sets come from `hipdnn_corpus_gen` (source:
`projects/hipdnn/tools/corpus_gen/CorpusGen.cpp`, `--help` for its usage). Every problem is
offered to the engine on the GPU, so the set is what the engine actually serves. It runs once
per operation the engine serves, with `--engine-name`, `--plugin-dir`, `--count`, `--seed`,
`--exclude-corpus` (every active set of the engine and device) and any `--keep` facets.

## 1. Operation

One `*.opmeta.json` per operation under `projects/hipdnn/tools/corpus_gen/operations/`:

| Family | Operations |
|---|---|
| attention | `sdpa_fwd`, `sdpa_bwd` |
| matmul | `matmul`, `matmul_epilogue`, `mx_matmul` |
| convolution | `conv_fwd`, `conv_bwd_data`, `conv_bwd_weights`, `conv_bias_activation` |
| normalization | `batchnorm_inference`, `batchnorm_fwd_training`, `batchnorm_bwd`, `batchnorm_activation_bwd`, `layernorm_fwd`, `layernorm_fwd_training`, `layernorm_bwd`, `rmsnorm_fwd`, `rmsnorm_fwd_training`, `rmsnorm_bwd` |
| elementwise / other | `pointwise`, `pointwise_unary`, `reduction`, `resample_fwd`, `resample_bwd` |

Pick the operation whose graph the engine accepts: for a descriptor engine, its UED's graph
matcher (`graph_match`, either a `native` symbol or a `nodes` pattern, plus any `scope: graph`
UMD); for an opaque engine, its plan builders. A `nodes` pattern names op-schema registry
opcodes (`convolution`, `sdpa`, `rmsnorm`), not the operation names above: pick the operation
whose graph has those nodes. The engine name is not evidence: the example
`hkp_example:tiled_attention` UED
(`dnn-providers/hip-kernel-provider/descriptor-packaging/examples/descriptors/rocKE/gfx942_tiled_attention/`)
has `graph_match` `hipkernel.pointwise.graph_match` and its UMD matches
`hipkernel.pointwise.add_match`, so it serves `pointwise` graphs (two operands, identical
rank-4 extent, `mode` ADD). `--operation` restricts generation to that one operation.

When the graph matcher names no operation (a `native` symbol for a pack that is not an
operation, e.g. `attention_dense`, or a `nodes` pattern whose opcodes fit several corpus
operations), run corpus_gen without `--operation` and a small `--count`: its first
pass offers a few problems of every operation, and the operations the engine admits are the
ones it serves.

## 2. Facets (`--keep`)

`--keep q.<p>=<v>` keeps only problems with that facet, where `p` is a key of the operation
file's `parameters` and `v` a value it takes, compared as text with the value as printed: an
enum one of its `values`, an integer in decimal, a bool `true` or `false`. Different parameters conjoin; the same
parameter repeated widens it. Examples:

- `sdpa_fwd` for a bf16, head-dim-128, non-causal engine:
  `--keep q.dtype=bf16 --keep q.head_dim=128 --keep q.is_causal=false`
  (`dtype` values are `fp16`, `bf16`, `fp32`, and on `sdpa_fwd` also the fp8 encodings
  `fp8_e4m3`, `fp8_e5m2`, `fp8_e4m3_fnuz` and `fp8_e5m2_fnuz`; `is_causal` is a bool).
- An fp8 `dtype` on `sdpa_fwd` is a different graph, not a relabelled one: Q, K and V in that
  encoding, O (and the bias, under `form=bias`) in bf16, and the three per-tensor descales
  every fp8 plan requires. An engine that serves fp8 keeps the encodings it declares, for
  gfx942's ASM SDPA `--keep q.dtype=fp8_e4m3_fnuz`; leaving `dtype` free lets the engine oracle
  drop the rest. `sdpa_bwd` has no fp8: its schema has no descale operand. The declaration's
  `// types` note under `graph_builder` is the dtype matrix and where each rule comes from.
- SDPA also varies `form` (which optional attributes and tensors the graph binds: `plain`,
  `scale_unset`, `scale_tensor`, `dropout`, `padded`, `ragged`, `bias`, `sink`, `alibi`, on
  `sdpa_fwd` `paged` (K and V in a paged cache of 16-token blocks read through block tables),
  and on `sdpa_bwd` `dbias` (a learned per-head bias and its gradient) and `dsink` (the sink
  and its gradient; `sink` there is a frozen sink, bound without one)), `layout` (the strides:
  `bshd`, `bhsd`, `kv_bhsd`, `sbhd`, and `qkv_packed`, Q, K and
  V as views of one fused projection, and on `sdpa_fwd` `batch_slice`, Q, K, V and O each every
  other batch of a buffer of twice the batch count, so the batch stride is twice one batch's),
  `scale` (`inv_sqrt_d`, `unit`, `jitter`), `window`
  (`none`, `local_128`, `local_1024`, `local_4096`, and on `sdpa_fwd` `local_512` and
  `local_2048`), `value_head_dim` (`same`, or `mla`: V
  and O 64 narrower than Q and K, at DeepSeek's 192/128 and the absorbed decode's 576/512, in
  both directions, anchored by the `deepseek_v3` and `mla_absorbed_decode` archetypes) and
  `sink_dtype` (the sink's and dSink's type under `sink` and `dsink`: `fp32`, cuDNN's FLOAT
  sink, or `fp16`/`bf16` equal to Q's, the model-dtype sink HF and vLLM keep; FlyDSL's split
  backward, the one engine that writes dSink, serves only the latter) and, on `sdpa_fwd`
  under the `bias` form, `bias_dtype` (`same` follows the query dtype, `fp32`: the dense
  attention engines read an fp32 bias only) and `bias_shape` (`plane` `[1, 1, seqlen_q,
  seqlen_k]`, `full` `[batch, heads, ...]`, `per_batch`, `per_head` and `key_row`, one row
  broadcast over the queries). An
  engine that serves only plain
  BSHD keeps `--keep q.form=plain --keep q.layout=bshd --keep q.value_head_dim=same`; otherwise
  leave them free, since a set with one form, layout or scale teaches a model nothing about the
  others. Not every pairing is declared, so a `--keep` on one facet can pin another:
  `scale_unset` and `scale_tensor` take `scale=inv_sqrt_d` only (they state no scale value, or
  pass it as a tensor, so the facet would list one graph under three scales), `ragged` takes the
  token-major `bshd` and `qkv_packed` only (it packs tokens through offset tensors), `paged`
  takes `bshd` only (a block is a run of tokens of vLLM's token-major cache), `alibi` takes a
  causal mask anchored top-left only (the only ALiBi the references define, SEM-021), a
  `sink_dtype` other than `fp32` takes a sink form and a `dtype` equal to it (every other form
  binds no sink, so it is held at `fp32` and listed once), `bias_dtype` and `bias_shape` take
  the bias form (every other form is held at `same` and `plane`), a bias axis of extent 1
  aliases another shape, so `per_batch` needs a batch above 1, `per_head` more than one query
  head, `full` both, and `key_row` more than one query (otherwise it is `plane`), `batch_slice`
  needs a batch above 1 (with one batch it is `bshd`) and is never ragged, `qkv_packed`
  needs `seqlen_q == seqlen_k` (one projection is self-attention) and so `alignment=top_left`
  (on a square mask the two anchors are one graph, and the bottom-right one is declared only
  with more keys than queries), `sbhd` needs a batch and a sequence above 1 (otherwise it
  aliases `bshd`), and `mla` takes `head_dim` 192 or 576 only, while `same`
  stays at 512 or less. A window needs seqlen_q <= seqlen_k
  whatever the form. More queries than keys (cross attention) is declared causal or not, its
  diagonal anchored top-left, and the `cross_attention` archetype anchors both masks. Every
  other pairing, dropout, sink, bias, dbias, dsink, paged and padded included with any window
  (`sdpa_fwd`'s `local_512` and `local_2048` too) and every layout they admit, is
  declared: whether an engine serves it is the engine oracle's decision, not the declaration's.
- `pointwise` for an fp16 ADD kernel: `--keep q.dtype=fp16 --keep q.mode=ADD`
  (`mode` uses the FlatBuffers enumerator names ADD, MUL, SUB, DIV, MAX_OP, MIN_OP). Two
  names of the declarations' own are forward activations, read only by the forward activation
  readers (`conv_bias_activation`, `matmul_epilogue`, the batchnorm forward activations and
  a unary pointwise node): `RELU6`, `RELU_FWD` with an upper clip of 6, and `LEAKY_RELU`,
  `RELU_FWD` with a 0.1 slope below zero; the binary and activation-backward readers refuse
  them.
- An activation-free form reads `mode` `RELU_FWD` in `matmul_epilogue`, `batchnorm_inference`
  and `batchnorm_fwd_training` but `NONE` in `conv_bias_activation`: there
  `--keep q.mode=RELU_FWD` drops `bias` and `scale_bias`, and keeping them as well takes
  `--keep q.mode=NONE`.

Keep facets to what the engine **declares** it supports (its UMD/KMD constraints), not to what
is convenient: every facet narrows the regimes the evaluation can see, and a regime missing
from the set is a regime the report cannot warn about.

An enum parameter may declare `weights` (value -> relative weight; unlisted values weigh 1): a
combination's share of the sweep scales with the product of its values' weights, raked over the
combinations that can hold a problem (the excluded pairings above do not take a share), and the
cut to `--count` keeps those shares: each combination's part of the cut is proportional to its
raked size, with every unweighted enum and bool parameter's values at equal shares. Where the
declared constraints tie an unweighted parameter's values to others' (a value that only some
values of another parameter admit), equal shares would leave some combination with almost no
rows; that parameter is kept as the first pass left it, the run says so on stderr (`the
declared constraints tie the values of ...`), and every combination keeps its place in the
cut. The ones kept are the parameters the constraints confine most whose release lets the
others reach equal shares, never the `form` axis, the stratum the cut keeps even: on SDPA
`sink_dtype`, whose `fp16` and `bf16` only the sink forms hold, and on `sdpa_fwd` `bias_dtype`
and `bias_shape`, which only the bias form reads (equal shares of them would give that one form
half of every cut), so every SDPA run prints that line for them and the forms stay even. A
declaration that weights
nothing is cut in proportion to what its first pass holds. The SDPA files weight `layout`,
`scale`, `window` and `value_head_dim`, and `sdpa_fwd` also `dtype`, keeping the common
configuration (BSHD, `1/sqrt(head_dim)`, no window, V as wide as Q) at about half of each facet
of the sweep (three quarters of `value_head_dim`) from about `--count 300` up; a shorter cut
cannot place a share that fine. `sdpa_fwd` declares one more layout and two more windows, so
there BSHD holds two sevenths of the layouts and no window three eighths of the windows. `dtype` weights fp16, bf16 and fp32 at 8 each, `fp8_e4m3_fnuz`
(the encoding gfx942 hardware and ASM SDPA use) at 2 and the other three fp8 encodings at 1, so
fp8 is 5 of 29 of the forward's sweep and the three wider types 8 of 29 each, where they had a
third each before fp8 was declared; `sdpa_bwd` has no fp8 and weights nothing in `dtype`. The weights
shape the sweep and its cut only: recorded model shapes (`--model-shapes`) and kernel-catalog
entries (`--kdp-root`) are kept as recorded. Each is a real configuration whose facets are what
they are (a pack's from its `kernel_catalog.constants`, a shape file's from its columns or the
`model_shape_defaults` below), and moving them to the declared mixture would misstate what was
recorded, so a set with a large model or kernel share holds the common configuration more often
than the declared weights say.

The SDPA files do not weight `form`, so each form is a stratum of its own and counts toward the
first pass's budget. That budget is `--per-combination` (default 50) for each
live combination of the unweighted parameters (`is_causal`, `alignment`, `form`, `sink_dtype`,
and `dtype` on `sdpa_bwd`, `generate_stats`, `bias_dtype` and `bias_shape` on `sdpa_fwd`), not of
the weighted ones: without `--count`, `sdpa_bwd` is about 6,800 problems (seed 0, measured with
the `alibi`, `dbias`, `sink` and `dsink` forms and `sink_dtype` declared). Weighted, `dtype`
splits the forward's budget instead of multiplying it, but the two bias facets are unweighted
and do multiply it: the `bias` form is ten strata (`bias_dtype` x `bias_shape`) where every
other form is one, so the forward has about 146 live combinations and a default first pass of
about 7,300 problems (50 each), where it had 74 and about 3,700 before them.
`--per-combination 150` makes the first pass three times as large.
That is the default corpus cost: an engine-backed default `sdpa_fwd` run issued about
four times the engine queries of the declaration without the SDPA facets (1.03 million against
0.26 million, 1,600 s against 470 s, for one RDNA engine at `--count 300`, measured before the
`sbhd`, `qkv_packed` and `mla` facets and before `dtype` was weighted), and a lower
`--per-combination` shortens it in proportion. The pipeline passes `--count 2000` per
operation, and `--per-combination 150` for `sdpa_fwd` and `sdpa_bwd` ([generate.md](generate.md),
step 3).

Without `--count` the forms come out in proportion to the combinations that can hold them
(seed 0): `sdpa_bwd` 551-668 each of `plain`, `dropout`, `padded` and `bias`, 851 of `dbias`,
1158-1179 of `sink` and `dsink`, 384 of `ragged`, 326 of `scale_unset`, 293 of `scale_tensor`
and 131 of `alibi`; `sdpa_fwd` holds about ten times as many `bias` graphs as `plain` ones, its
ten bias variants being strata of their own, and fewer of `scale_unset`, `scale_tensor`,
`ragged`, `paged` and `alibi` than of the other forms (the counts measured for it before the bias
facets no longer hold; the `form` column of a run's manifest has the current ones). The forms
with fewer are declared with one scale (`inv_sqrt_d`), with fewer layouts (`ragged`: two,
`paged`: `bshd` only) or with one mask (`alibi`: causal, top-left), so fewer combinations can
hold a problem; the sink forms have more, since a 16-bit graph holds them with either
`sink_dtype`. With `--count` the cut takes each form evenly, as far as the first pass holds it:
`sdpa_fwd` at `--count 2000 --per-combination 150` comes out at about a tenth each (160-219
rows, seeds 1 and 2), and `sdpa_bwd` at about an eleventh each (174-188 rows, seeds 1 and 2).
At the default 50 the backward's smaller first pass holds 147-148 of `scale_tensor` and `alibi`
at seed 1 against 172-199 of the other forms. Within the sink forms the cut keeps `sink_dtype`
as the first pass left it: a third to a half of the 16-bit sink and dSink graphs carry the sink
in Q's type (seed 1). `--form-floor` tops each form up to its count regardless.

Both SDPA declarations are past the 1024 bound (`sdpa_fwd` 3628800 combinations, 167408 of them
able to hold a problem; `sdpa_bwd` 47520, of them 11790), so each explores a sample of the
combinations that can hold a problem, every declared value present. The sample walks the product
in a pseudo-random order keyed by `--seed` (a Feistel permutation), not a stride: a stride ties
digits of the product together and starved whole forms (`scale_unset` held 1 of the 56
combinations it was due). A seed reproduces its sample and another seed samples other
combinations (`sdpa_fwd` at `--count 2000`, seeds 1 and 2 held 357 and 310 combinations and
shared none), so a set regenerated under a new seed widens what the sets together cover. A
`--keep` on an enum or bool facet narrows the combinations before that bound applies, so the
sample is of the combinations the keep admits (a keep that leaves 8 of the 3628800 explores all
8). `manifest.json` reports the combinations under
`reports.categorical_combinations.<operation>`: `total` is the product the keeps admit,
`constraint_empty` how many of them the declaration's constraints leave unable to hold a problem
(`ragged` over `bhsd`, say), and `not_explored` how many that can hold a problem the bound left
out (0 when the product fits under it). The run prints the same counts on stderr, and says so
when every combination is constraint-empty.

## 3. Pack coverage (`--kdp-root`)

`projects/hipdnn/tools/corpus_gen/operations/engines.json` lists engines whose coverage is
`pack`: they serve exactly their pack's shapes (every shape field baked into the binary), so
`--kdp-root` is required and no search is run. An engine not listed there is searched. A new
pack-coverage engine adds its entry there on its branch.

## 4. Size, identity and exits

- `--count` is the set size per operation; `--count`, `--per-combination`, `--max-bytes` and
  `--seed` are the set's identity, so changing any of them is a new set and a full
  re-collection. So is the build: the manifest's `tool_version` names the hipDNN version and
  commit corpus_gen was built at, and a build with another sampler or search makes another set
  at the same flags (so does a parameter or a value added to the product the seed samples, as
  `sdpa_fwd`'s `bias_dtype`, `bias_shape`, `batch_slice` layout and `local_512` and
  `local_2048` windows did: a seed no longer reproduces a set made before them); `--threads` is
  not part of it: any thread count makes the same set. The
  `--model-shapes` and `--kdp-root` inputs steer the set: their shapes join it and every
  combination's search starts from them, so other inputs make another sweep.
- Each set's evaluation slice ([data.md](data.md)) is held out of training through
  `uhd_gen generate --eval-benchmarks`; a closed shape set uses `--recall` instead.
- Every declaration labels its regimes (`regime_label`, the manifest's `regime` column), so
  coverage, the evaluation slice, sizing and growth read and aim per regime: SDPA by phase,
  context and grouping; convolutions by kernel (`pointwise`, `patch` where the stride equals the
  filter and the dilation is 1 on every axis, `small` up to 3, `large`), grouping (`depthwise`,
  `grouped`, `dense`) and rank (`1d`, `2d`, `3d`), as `small_depthwise_2d`; the matmuls by
  shape (`skinny` with M or N of 16 or less, `deep_k` with K four times the larger or more,
  `regular`); the layer and RMS norms by rows (`few`, 64 or fewer) and width (`narrow` to 512,
  `wide` from 8192, `mid`); batchnorm by rank and plane (`small`, 196 points or fewer); pooling
  by rank and window (`global`, `local`); pointwise by size; reductions by rows and columns. An
  unlabelled corpus is one regime, which sizing skips and a floor cannot spread.
- `--regime-quota` / `--regime-quotas` ask at least n problems in a named regime (a sizing's
  quotas use these); `--regime-floor n` asks n in every regime the operation declares and
  reports a regime the engine does not serve as short, without failing. A regime is reported
  `saturated` only when the search proved it holds no more problems; a focused search that stops
  without that proof reports the regime `not reached`, and a quota left short then exits 3.
- `--focus-queries n` (default 1000000; 0 is unlimited) bounds the engine queries an
  operation's focused searches (quotas and floors) spend together, split evenly over the
  regimes still to search, what one leaves unspent carried to the next. At 2-4 ms a query the
  default is about 35-70 minutes; each lane was bounded but not their sum, and a NAIVE conv
  engine's floors ran past 12 hours. A regime it stops is reported short, with
  `focus_queries` and `focus_query_limit_reached` in `reports.regime_quota.<operation>.<regime>`;
  a quota left short exits 3 as any other does.
- Convolution exploration proposes filters up to 11 (11 deep), strides up to 4, dilations up to
  8, padding up to "same", and a stride no longer than the dilated filter's extent except on an
  axis the filter is one tap wide. These take in the UHD pipeline's `conv-geometry` limits (v1,
  and v2's filter cap of 32, which 11 is inside), so the declarations are their one definition.
  Larger real layers -- RepLKNet's 31x31 depthwise, the 14x14 and 16x16 patch projections,
  wav2vec 2.0's stride-5 stem, DeepLab's atrous rates 12 and 18, the Conformer's 31-wide
  convolution -- come from archetypes only. Convolution `dtype` is `fp32`, `fp16` and `bf16`: no
  convolution engine serves fp8 or int8.
- A convolution problem is also drawn across the forms its graph can take beyond the geometry.
  `padding`, `conv_mode`, `compute` and `storage` (and `mode` in `conv_bias_activation`) are
  weighted toward the form every engine serves, so each splits a combination's budget rather
  than multiplying it; `padding`, `conv_mode`, `compute` and `storage` each have a
  `model_shape_defaults` entry, so a shape file without the column still loads. `spatial` `1d`
  and the `fusion` values are unweighted: each is combinations of its own.
  - `spatial` `1d`: rank-3 `[N, C, W]` tensors, the 1-D graph hipDNN takes. The same layer one
    row high (the form cuDNN and MIOpen take a 1-D convolution in) stays a `2d` problem.
  - `padding` `asymmetric`: one more pad after, on each axis whose total stays at most "same"
    (TensorFlow's SAME at stride 2 or with an even filter); at least one axis is asymmetric.
  - `conv_mode` `CONVOLUTION`: the flipped filter.
  - `compute` `half`: fp16 accumulate, fp16 operands only.
  - `storage` `channel_slice` (the activations are channel slices of buffers twice as wide)
    and `filter_other_layout` (the filter in the other layout from the activations).
  - `conv_bias_activation` `fusion` `bias` and `scale_bias` (drawn with `mode` `NONE`) and
    `scale_bias_activation` beside `bias_activation` and `activation` (scale and bias
    per-channel), and `mode` `RELU6`, `LEAKY_RELU`, `GELU_APPROX_TANH_FWD`, `SOFTPLUS_FWD` and
    `ABS` beside the six unparameterised activations.

  MIOpen and the AOT engines decline asymmetric padding, `CONVOLUTION` and `half` compute.
  MIOpen's `conv_fwd`, `conv_bwd_data` and `conv_bwd_weights` also decline
  `filter_other_layout`, and `channel_slice` in a backward graph with a channels-last
  non-packed tensor and in a forward graph with more than one group (depthwise included) or
  3-D channels-last. Its fused builder declines `channel_slice` always, every fusion but
  `bias_activation` and `activation`, and the activations `LEAKY_RELU`, `GELU_FWD`,
  `GELU_APPROX_TANH_FWD` and `SWISH_FWD`; MIOpen's fusion solvers decide the others. A corpus
  they draw files those combinations empty, as it does any combination the engine does not
  serve.
- Anchor scaling, the default, keeps the declared archetype/neighbourhood mixture at a large
  `--count`; `--no-anchor-scaling` fixes the quotas at the first pass's, and the anchored share
  then falls as exploration fills the set (`matmul` at `--count 2000`: 0.24 against 0.73, its
  median K 268 against 2048). It changes the set, so it is part of the set's identity like
  `--count` and `--seed`. `manifest.json`'s `reports.anchored_share.<operation>` (`anchored`,
  `delivered`, `share`, `anchor_scaling`) gives the share of the sweep's graphs delivered after
  the cut to `--count` that come from the archetypes and their neighbourhoods, either way.
- Every archetype is drawn until one of its points is admitted, even where the archetype share
  of a combination's points rounds to none, and the cut to `--count` keeps one graph of each
  admitted archetype (counted against `--count`, as the served edges are). Which archetype a
  combination tries first is keyed by `--seed`, not the declaration order.
  `reports.anchored_share.<operation>.archetypes.<name>` counts each one's draws (`drawn`,
  `refused_by_constraints`, `refused_by_oracle`, `admitted`, and `held`: draws the constraints
  and the engine admitted whose point `--model-shapes` or `--kdp-root` already put in the set,
  kept under that source), the draws of a point its combination had already judged
  (`repeated`, not in `drawn`) and the graphs it put in the set (`delivered`). An archetype
  neither admitted nor held is a warning with the reason: no explored combination it fits,
  every draw repeating a point its combination had already judged (another archetype holds the
  same point), a declared constraint, a graph past `--max-bytes` (GPT-3's matmul projections at
  the default 256 MiB), or the engine declining it. The warning is expected when the reason is
  `--max-bytes` ([triage.md](triage.md), "Harmless noise").
- `reports.search.<operation>` reports the sweep's search: `oracle_queries` is the number of
  engine queries (a memoized answer is not one), `pooled_shapes` the distinct shapes
  `--model-shapes` and `--kdp-root` gave every walk to start from, and over each combination's
  first search it counts the seeds checked and accepted, the random foothold draws checked and
  accepted, the walk steps, and the searches that accepted no seed (`no_seed_accepted`) with how
  many a draw rescued (`recovered_by_draws`). These checks include memoized revisits, so they are
  not a breakdown of `oracle_queries` and can exceed it (the walk alone checked about five times
  as many points as the engine was asked about in an `sdpa_fwd --count 2000 --seed 1` run).
- `--form-floor n` asks n in every optional **form** the operation declares (`form_label`):
  for `sdpa_fwd` plain, `scale_unset`, `scale_tensor`, `dropout`, `padded`, `ragged`, `bias`,
  `sink`, `alibi`, `paged`; for `sdpa_bwd` plain, `scale_unset`, `scale_tensor`, `dropout`,
  `padded`, `ragged`, `bias`, `dbias`, `sink`, `dsink`, `alibi`. Each form varies one optional
  attribute or tensor from the plain graph, so a model trains and is validated on graphs that
  leave it unbound (RFC 0019 §6.7, absent is not zero, and §6.8 rule 9). Forms are a manifest
  column of their own, not part of the regime label, and are reported as `form:<label>` in
  `reports.regime_quota`; the live engine decides which it serves. A form the engine serves
  none of is short there (`delivered` 0 of `asked`) without failing the run, so
  `--form-floor 1` against an engine is also a per-form coverage check.
- A graph's name is the operation, its regime and every parameter in alphabetical order
  (`..._seqlen_k512_seqlen_q1_sink_dtypefp32_value_head_dimsame_windownone`), with one limit: a
  name longer than 200 characters (`MAX_GRAPH_NAME`, `GraphIdentity.hpp`) keeps its leading
  parameters and ends in `_` and a 16-hex hash of the full name. Nearly every SDPA name is cut
  that way (every default `sdpa_fwd` name, 6717 of 6757 default `sdpa_bwd` names) and does not
  show its last parameters (`seqlen_q`, `sink_dtype`, `window`, ...), so read a problem's
  parameters from its `q.<parameter>` manifest columns, never from the name. The `.fb` file,
  `results/<name>.csv` and `--problem-id` follow
  the name; the `benchmark` key (the content key, `graph_key` in `hipdnn_bench`) does not: a
  `plain`-form, BSHD, `inv_sqrt_d`, no-window problem has the key of the same graph built
  without those facets. Join sets by `benchmark`, never by name.
- A `--model-shapes` CSV may leave out a column the operation file's `model_shape_defaults`
  lists; every row reads that parameter's default. SDPA defaults `form`, `layout`, `scale`,
  `window`, `value_head_dim` and `sink_dtype` to `plain`, `bshd`, `inv_sqrt_d`, `none`, `same`
  and `fp32`, and `sdpa_fwd` also `bias_dtype` and `bias_shape` to `same` and `plane`; the
  convolutions default `padding`, `conv_mode`, `compute` and `storage` to
  `symmetric`, `CROSS_CORRELATION`, `float` and `packed`, and not `layout`, so a convolution
  file needs its `layout` column. `manifest.json`'s `reports.model_shapes[].defaulted` maps each
  such parameter to the number of rows that took its default. Any other missing column,
  `alignment` or `generate_stats` included, and a listed column left empty in a row, still
  refuses the row. A recorded sink row with no `sink_dtype` column becomes a FLOAT-sink graph.
- `--include-extremes` takes the served point at each end of every numeric parameter first;
  `--ceiling` is the largest extent searched. Every manifest records `served_extent` (how far
  the search reached; a maximum near the ceiling is marked `at_search_ceiling`).
- `--exclude-corpus` keeps another set's graphs out; corpus_gen walks through the excluded
  configurations and returns new ones.
- `--model-shapes` adds recorded real-model shapes as `q.<parameter>` columns (defaults for a file
  with no column for a parameter: above).
- Exit status: 0 success; 1 bad arguments or an unregistered engine; 2 empty set (the engine
  serves none of the proposed problems); 3 fewer than `--count` without the engine being shown
  to serve no more.
