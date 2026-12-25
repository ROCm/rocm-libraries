# Attention spec: describe your attention in JSON

A user writes a small JSON spec with only the fields that define the problem.
rocKE tailors the internal request (`AttentionRequest` for forward,
`AttnBwdRequest` / `AttnBwdUnifiedRequest` for backward) from it, so the user never
has to know about mask enums, layout strings, page-size limits, CU counts or
FP8 flavours.

```json
{"schema_version": 1, "dtype": "bf16", "batch": 4, "heads": {"q": 32, "kv": 8},
 "seq_len": {"q": 1024}, "head_dim": 128, "mask": "causal",
 "fwd": {}, "bwd": {}}
```

This spec runs forward and then backward. Remove `"bwd": {}` for forward only,
or `"fwd": {}` for backward only.

```python
from dispatch.attention_spec import load_spec, spec_identity

spec = load_spec("my_attention.json")   # a path, a JSON string or a dict
spec.directions                          # ("fwd", "bwd")
spec.softmax_scale                       # 1/sqrt(128)
spec_identity(spec, "fwd")               # stable SHA-256 of the forward problem
```

| Module | Contents |
|---|---|
| `spec.py` | Form A: `AttentionSpec` and its parts, defaults, validation, `load_spec`, `load_spec_list`, `spec_identity`. Imports only the standard library and the shipped `rocke` package (for the arch canonicalizer), so it can move into `rocke` later. |
| `request_input.py` | Form B: `RequestDoc`, `load_request`, `from_request`, `request_identity`, `request_document`. Passes full rocKE requests directly without tailoring. |
| `inputs.py` | Unified `load_input` / `load_inputs` accepting Form A specs, Form B request documents, and mixed spec lists. |
| `schema_v1.json` | The Form A format as a JSON Schema (draft 2020-12), for editors and other languages. `spec.py` is the authority; a test checks that the schema's field names, required fields, enums, constants and defaults match it. |
| `target.py` | The arch (an argument, else `target`, else the device) and CU count (an argument, else `target`, else unset: dispatch resolves it). |
| `tailor.py` | `tailor(spec_or_doc)` -> `{"fwd": Tailored, "bwd": Tailored}` (request, scale, declines, filled). |
| `tailor_fwd.py` | The forward problem as an `AttentionRequest` (see [Forward](#forward)). |
| `tailor_bwd.py` | The backward problem as an `AttentionBwdRequest` (see [Backward](#backward)). |
| `explain.py` | `explain(spec_or_doc)` / `supports(spec_or_doc)` (and `_fwd` / `_bwd`, and `explain_hipdnn_fwd` / `explain_hipdnn_bwd` for a hipDNN graph): the candidate, path, kernel and kernel id each dispatcher picks, or why every candidate declines. CPU only. |
| `from_hipdnn.py` | hipDNN `SdpaAttributes` / `SdpaBackwardAttributes` nodes as specs (see [From hipDNN](#from-hipdnn)). |
| `run.py` | `run(spec_or_doc)`: launch, check against the float64 reference, time (see [Run it](#run-it)). GPU. |
| `cli.py` | `rocke-attention-spec validate \| explain \| tailor \| run`. |
| `features.py` | Generates [`FEATURES.md`](FEATURES.md) from Form A specs, showing what each arch serves. |
| `examples/` | Form A and Form B (`request_*.json`) example files; every one is loaded by the tests, and every one except `softcap_sinks` (no gfx942 / gfx950 forward kernel serves softcap) is run by the GPU tests. |
The attention benchmark harness (`rocke-attention-bench`) runs spec lists through
`run()`. Converters turn the older benchmark shape files into spec lists. See
[benchmarks/specs/](../../benchmarks/specs/README.md).

## Fields

**Required**

| Field | Meaning |
|---|---|
| `schema_version` | `1` |
| `fwd` and/or `bwd` | The directions to run. A block that is present (even `{}`) runs that direction; an absent or `null` block skips it. At least one is required. |
| `dtype` | `fp16` or `bf16`: the dtype of Q, K, V and O |
| `heads.q` | Query heads |
| `head_dim` | An int, or `{"qk": ..., "v": ...}` |
| `batch` + `seq_len.q`, **or** `varlen.seq_lens_q` | The shape: uniform lengths, or one length per sequence. The two forms are exclusive. |

**Optional** (each has one documented default)

| Field | Values | Default |
|---|---|---|
| `heads.kv` | K/V heads; `heads.q` must be a multiple of it (GQA/MQA) | `heads.q` |
| `head_dim.v` | V/O head dim | `head_dim.qk` |
| `seq_len.kv` | Key length | `seq_len.q` |
| `varlen.seq_lens_kv` | Key length per sequence, same count as `seq_lens_q` | `seq_lens_q` |
| `layout` | `bshd`, `bhsd`, `packed_qkv`, or `{"strides": {"q", "k", "v", "o"}}` with 4 element strides each, in logical (b, h, s, d) order | `bshd` |
| `scale` | Softmax scale, > 0 | 1/sqrt(`head_dim.qk`) |
| `mask` | `none`, `causal`, or an object (see [Masks](#masks)) | `none` |
| `kv_cache` | `{"paged": true, "page_size": N}`; the block table is a run-time tensor | not paged; `page_size` 16 |
| `bias` | `{"broadcast": full\|per_batch\|per_head\|shared, "dtype": fp32\|<dtype>}`: an additive bias on the scores | off; `full`, `fp32` |
| `alibi` | `true` = ALiBi slopes | `false` |
| `softcap` | Logit softcap, > 0 | off |
| `sinks` | `true` = one learned sink logit per head | `false` |
| `dropout` | `{"p": P}`, 0 <= P < 1 | off |
| `fp8` | `{"kv": true}` = K and V stored as FP8; FNUZ vs OCP follows the arch | off |
| `fwd` | `{"lse": true}` also writes the row log-sum-exp | `lse` false |
| `bwd` | `{"deterministic": bool, "dbias": bool}`; `dbias` needs a `bias` | both false |
| `target` | `{"arch": "gfx950", "num_cus": 256}`; `arch` is stored canonical, as `canonical_arch` stores it (`GFX950:sramecc+` → `gfx950`) | `arch` is detected from the device (`target.py`); `num_cus` stays unset and dispatch resolves it, each candidate family its own way: the unified candidates take the live count on a matching gfx942 / gfx950 box (gfx950's floored at 120 for partitioned devices, `dispatch.attention.common._resolve_num_cus`), else the placeholder 120; the opt-in dense candidates take their persistent-grid size (304 on gfx942, 256 on gfx950); RDNA takes 2x the WGPs on a matching box, else the 40-CU reference part. That count drives 2D / 3D routing, so give both for GPU-less `explain`, CPU tests, benchmarks and reproducible routing |
| `expert` | `{"algorithm", "spec_id", "tuning_id", "knobs"}`: kernel pins, for benchmarks only | none |
| `id`, `label` | Free text | none |
| `labels` | Free-form object (`model`, `variant`, `suite`, `priority`, `requires_arch`, ...) | none |
| `inputs` | Benchmark data hints: `seed`, `bias_key_lengths` (one per batch entry), `std` (per random input `q` / `k` / `v` / `do` / `sinks`: its standard deviation; defaults 1, 0.5, 0.5, 1, 1) | none |

Bias shapes: `full` = `[B, H, Sq, Skv]`, `per_batch` = `[B, 1, Sq, Skv]` (a padding
bias), `per_head` = `[1, H, Sq, Skv]`, `shared` = `[1, 1, Sq, Skv]`.

**Rules**

- Unknown keys are rejected, at every level. Direction-specific keys (`lse`,
  `deterministic`, `dbias`) are accepted only inside their block.
- `null` means "absent" (and so "use the default"), except for `mask.left` and
  `mask.right`, where `null` means "unbounded".
- Duplicate keys, `NaN` and `Infinity` are rejected.
- Errors name the JSON path of the field at fault, e.g. `mask.left: must be >= 1, got 0`.
- `varlen` tokens are packed token-major (`[total_tokens, heads, dim]`), so a
  varlen spec takes only `layout: bshd`.
- `packed_qkv` needs self-attention MHA: `heads.kv == heads.q`,
  `head_dim.v == head_dim.qk`, `seq_len.kv == seq_len.q`, not paged.

## Masks

```
"none"                                           every query sees every key
"causal"                                         = {"type": "causal", "align": "bottom_right"}
{"type": "causal", "align": "top_left"}
{"type": "sliding_window", "left": L}            left is required (null = unbounded); right defaults to 0
{"type": "sliding_window", "left": L, "right": R, "align": "top_left"}
```

`causal` means **bottom-right** alignment: the diagonal ends at the last key, so
the last query sees every key. It is the only meaningful choice for decode
(`seq_len.q = 1`), it is what the inference kernels and benchmarks use, and it is
the same as top-left when `seq_len.q == seq_len.kv`. Top-left must be asked for
explicitly.

Sq = 3, Skv = 5 (`x` = visible key):

```
causal, bottom_right        causal, top_left
  k: 0 1 2 3 4                k: 0 1 2 3 4
q0   x x x . .              q0   x . . . .
q1   x x x x .              q1   x x . . .
q2   x x x x x              q2   x x x . .
```

`sliding_window`: query `i` sees the `left` keys that end at its diagonal (the
diagonal key included) plus `right` keys after it. This is hipDNN's `left_bound`
/ `right_bound` and the same meaning as `AttentionRequest.sliding_window` /
`right_bound`. In JSON `left` must be written and an absent `right` is 0; `null`
leaves a side unbounded.

Sq = Skv = 6, `{"type": "sliding_window", "left": 3, "right": 1}` (`d` = diagonal):

```
  k: 0 1 2 3 4 5
q0   d x . . . .
q1   x d x . . .
q2   x x d x . .
q3   . x x d x .
q4   . . x x d x
q5   . . . x x d
```

One meaning has one spelling: a window bounded only at the diagonal
(`left: null, right: 0`) becomes `causal`, and a window with both sides unbounded
becomes `none`.

## Canonical form and identity

`spec.normalized(direction=None)` is the canonical problem: the defaults are filled
in (including `scale`), and `expert`, `id`, `label`, `labels` and `inputs` are dropped,
because they never change the computation. A feature that is off is omitted rather
than written as `false`, so adding a new optional feature to the schema does not
change existing identities.

`target` is part of the identity, because routing (and so the kernel) depends on
the arch and CU count. A spec without `target` names the problem on any device; give
`target` when results must be compared on one device. When a spec runs backward,
its forward block counts as `lse: true`, because the forward then writes the LSE
that backward reads.

`spec_identity(spec, direction=None)` is the SHA-256 of the canonical JSON of
`normalized()`. Two spellings of one problem (`"head_dim": 128` vs
`{"qk": 128, "v": 128}`, an explicit default scale, a reordered key) have the same
identity. With `direction`, only that direction's block counts, so a case keeps
its identity when the other direction is added, except that adding `bwd` turns the
forward's LSE on (above). Benchmark history keys on the per-direction identity.

## Spec-list files

Benchmarks and external harnesses read many specs from one `rocke_attention_specs/v1` file:

```json
{"schema": "rocke_attention_specs/v1",
 "meta": {"description": "..."},
 "defaults": {"schema_version": 1, "dtype": "bf16", "mask": "causal", "fwd": {}},
 "specs": [{"id": "a", "batch": 1, ...}, {"id": "b", "batch": 8, ...}]}
```

`defaults` is deep-merged under each spec: objects merge key by key, any other
value in a spec replaces the default, and `null` removes it (`"bwd": null`). Errors
name the entry (`specs[3].mask.left: ...`), and `id` values must be unique.
`meta` is free-form. See `examples/spec_list_decode.json`.

## Mapping to the internal requests

What the tailoring layer derives, so that a user does not set it:

| Internal field(s) | Tailored from |
|---|---|
| `mask_type`, `sliding_window`, `right_bound`, `diagonal_alignment` (band arches); `window_left/right/window_bottom_right` (RDNA); `left_bound`, `right_bound`, `bottom_right` (backward) | `mask` |
| `tensor_layout`, `layout`, `kv_layout`, stride dicts | `layout`, `varlen`, `kv_cache` |
| `kv_block_size`, `seqused_q`, `max_total_q/kv`, ragged offsets | `kv_cache.page_size`, `varlen` |
| `num_cus` | `target`, else unset (dispatch resolves it); `num_xcds` and `target_ctas` are not tailored |
| `use_fp8`, `fp8_fnuz` | `fp8.kv` + the arch |
| `emit_lse`, LSE dims/strides | `fwd.lse` (forced on when the spec also runs backward) |
| `use_attn_bias`, `attn_bias_dtype`, `want_dbias` | `bias`, `bwd.dbias` |
| `use_alibi`, `use_softcap`, `use_sinks` | `alibi`, `softcap`, `sinks` |
| softmax scale (1.0 in hipDNN, 1/sqrt(d) in rocKE) | `scale`, one documented default |
| `algorithm`, `spec_id`, `tuning_id`, `tuning_knobs` | `expert` (benchmarks only) |
| head-dim buckets, compile knobs | derived; never in the spec |

A spec feature that no kernel implements (today: `dropout` on forward,
`packed_qkv` on forward) is accepted by the format and declined by `supports()`
with a `field: reason` message, never silently dropped.

## Forward

```python
from dispatch.attention_spec.tailor import tailor
from dispatch.attention_spec.explain import explain

tailor(spec)["fwd"].request   # AttentionRequest
explain(spec, arch="gfx950")  # {"fwd": {"supported", "selected": {"candidate", "path", "kernel", ...}, ...}}
```

The request is the one today's callers build, so dispatch picks the same kernel:
on the band arches, for every hipDNN forward golden the spec can hold, the spec
is supported exactly when the unified gate of rocKE's Python `dispatch.sdpa`
route admits it, and then selects the same candidate and path and names the
same `auto` launch kernel. `dispatch.sdpa` registers no RDNA candidate; there
`selected` is what `dispatch_attention` picks.
That route is not the C++ ingestor packs shipped hipDNN graphs run; on the RDNA
arches those run a prebuilt catalog object, so a supported `explain_hipdnn_fwd`
result there carries a `notes` entry saying `selected.kernel` is not that engine's kernel.

`explain` reports a spec as supported only when the selected kernel keeps the
keys the spec's mask names (the check the `dispatch.sdpa` gates make). Off gfx950 the
unified kernels are bottom-right causal only, so there full attention, and any
band that keeps other keys, is a `mask:` decline; the opt-in dense kernels
(`expert` pins) serve some of them. `selected.kernel` is the kernel the launch
runs: for the generic unified route, the one `run_unified_attention_torch`'s
`auto` route picks (`auto_launch_path`), which can differ from `path` (FP8 K/V
prefill with no tiled 2D kernel runs split-KV); a pinned tuning spec names its
own.

| Spec | `AttentionRequest` |
|---|---|
| shape | `batch`, `nhead_q/k`, `seqlen_q/k` (varlen: the maxima), `hdim_q/v` |
| layout, gfx942 / gfx950 / gfx1250 | always `layout="auto"`: the production unified candidates' own ABI (packed Q, paged K/V), which dense and varlen tensors reach through the unified binding. Paged adds `kv_block_size`. An explicit layout would decline those candidates. |
| layout, RDNA | `dense` (+ `tensor_layout` `bshd` / `bhsd`), `ragged`, or `paged` |
| mask, gfx942 / gfx950 / gfx1250 | `mask_type` + `sliding_window = left` (`left: null` -> `sliding_window = 0`), `right_bound` (`right: null` -> `-1`), `diagonal_alignment`, as hipDNN's lowering does (`bind_shared.band_request_fields`). Bottom-right causal on a square problem with fixed lengths is `TOP_LEFT_CAUSAL`, as hipDNN classifies it. |
| mask, RDNA | `mask_type`, or a window as the explicit `window_left = left - 1` (FlashAttention's window; `null` -> `-1`), `window_right` (`null` -> `-1`), `window_bottom_right`. See the RDNA section of [dispatch/attention/README.md](../attention/README.md#rdna-wmma-inference-gfx11-and-gfx12) for how those kernels read a mask. |
| `fp8.kv` | `use_fp8`, `fp8_fnuz` from the arch (gfx908 / gfx90a / gfx942 FNUZ, others OCP; `arch_fp8_is_fnuz`) |
| `softcap`, `alibi`, `sinks`, `bias` | `use_softcap`, `use_alibi`, `use_sinks`, `use_attn_bias` + `attn_bias_dtype` |
| `fwd.lse`, or a `bwd` block | `emit_lse` |
| `target` | `arch`, `num_cus` (unset: 0, which dispatch resolves per candidate family; `explain` reports it as `null`) |
| `expert` | `algorithm`, `spec_id`, `tuning_id`, `tuning_knobs` |
| `dropout`, `packed_qkv` | no kernel: a `field: NOT_YET_IMPLEMENTED: reason` decline |

The production unified route on gfx942 / gfx950 / gfx1250 declares neither
softcap, ALiBi nor an additive bias, so those specs are declined there (RDNA
serves them).

## Backward

```python
from dispatch.attention_spec.tailor_bwd import tailor_bwd
from dispatch.attention_spec.explain import explain_bwd

req = tailor_bwd(spec)                    # AttentionBwdRequest; arch: arch=, else target.arch, else the device (target.py)
info = explain_bwd(spec, arch="gfx950")  # {"supported", "reason", "selected": {"candidate", "route", ...}, ...}
```

| Spec | Request |
|---|---|
| not paged | `AttnBwdRequest` (the request hipDNN's backward node also reaches); varlen is `layout="thd"` with `max_total_q/kv` = the summed lengths |
| `kv_cache.paged` | `AttnBwdUnifiedRequest` (rocKE only); `layout` must be `bshd`, `max_blocks_per_seq` is the max of `ceil(kv_len / page_size)` and `num_blocks` their sum, plus one zero page when a shorter sequence leaves table slots unused, `block_table_injective = False` |
| `mask` | `left_bound = left - 1`, `right_bound`, `bottom_right`; `-1` = unbounded. The deprecated causal booleans are never set. |
| `layout` | explicit strides for all eight tensors; a gradient takes its input's layout (`dq` as `q`, `do` as `o`). `packed_qkv` is one `[B, S, 3, H, D]` buffer for Q/K/V and one for dQ/dK/dV. |
| `bias`, `bwd.dbias`, `bwd.deterministic`, `dropout`, `alibi`, `fp8.kv` | `has_bias`, `want_dbias`, `deterministic`, `dropout`, `alibi`, `fp8` |
| `sinks`, `softcap` | unified: `sinks`, `softcap`; general: `other_features`, which the predicate declines |
| `target` | `arch`, `num_cus` (`None` = no grid-fill heuristics); `num_xcds` stays unset |
| `expert.algorithm` / `spec_id` | the request's pins (`general`, `dense`, `unified`); `tuning_id` / `knobs` are rejected |

The window conversion is the one trap: the backward requests take
FlashAttention's window, where `left_bound = W` keeps `W + 1` keys, while the spec
(like hipDNN) keeps `left` keys. The second trap is strides: an unset request
stride means BHSD, so tailoring always writes them.

## From hipDNN

Forward: `spec_from_hipdnn(node, tensors, arch)` (or `spec_from_hipdnn_graph`)
reads an `SdpaAttributes` node through `dispatch.sdpa.from_hipdnn` and returns
`(spec, unsupported)` with only a `fwd` block (`spec_from_sdpa_request` maps an
`SdpaRequest` directly). hipDNN's page tables, block masks, FP8 scale tensors,
max / sum-exp outputs and implementation hints are listed as unsupported, as are
the run-time lengths and scale tensors below.

Backward: `spec_from_hipdnn_bwd(node, tensors, arch)` (or `spec_from_hipdnn_bwd_graph(graph,
arch)`) returns `(spec, unsupported)`. The spec has only a `bwd` block and
`target.arch`, always carries `scale` (hipDNN's default is 1.0, not 1/sqrt(d)),
and takes the mask through hipDNN's own resolver. `unsupported` lists, as
`key: reason`, each node field the spec cannot hold: run-time sequence lengths
(`padding_mask`, `seq_len_*`, ragged offsets), a run-time scale tensor,
caller-provided dropout tensors, the RNG dump, V heads different from K heads,
mixed dtypes, a non-packed LSE, a bias that is not packed, a dBias in another
layout than the bias. Pass it on with `explain_bwd(spec, unsupported=...)`,
which then declines; `explain_hipdnn_bwd(graph, arch)` does both steps in one
call. A key hipDNN does not write, or a node
hipDNN's frontend would reject, raises `ValueError`.

`explain_hipdnn_fwd` accounts for the hipDNN binding's conversion of a
Q-dtype bias to fp32 on the band-arch route and reports that conversion in
its notes. A direct Form A spec retains its declared bias dtype.

## Run it

```
rocke-attention-spec validate examples/*.json                 # no GPU
rocke-attention-spec explain examples/train_step.json --arch gfx950   # no GPU
rocke-attention-spec run examples/train_step.json --check --iters 20  # GPU
```

Every command takes one spec or a spec-list file (each entry is handled) and
`--json`. Exit status: 0 = every spec validates / is served / passes, 1 = one is
declined, cannot run yet, has no block for `run --direction`, or fails
`--check`, 2 = an invalid file (including a duplicate key or a top level that
is not an object). `run` launches on the local GPU only: a `--arch` or
`target.arch` other than the device's is refused (exit 1); `explain` answers for
any arch.

```python
from dispatch.attention_spec.run import run

results = run(spec, check=True, iters=20)  # {"fwd": DirectionRun, "bwd": DirectionRun}
results["fwd"].candidate, results["fwd"].kernels, results["fwd"].us
results["fwd"].max_abs, results["fwd"].passed      # against the float64 reference
results["fwd"].outputs["out"]                      # numpy, logical layout
```

`run(spec, tensors)` takes **logical** host arrays (numpy) by name, in the
shapes the spec describes, and packs them into whatever the selected kernel
reads (token-major Q, a paged K/V cache, the backward's strided views); missing
inputs are random (`seed`, else `inputs.seed`). `tensors` takes inputs only:
`q`, `k`, `v`, `sinks` (a spec with sinks) and, on a backward run, `do`, `out`,
`lse`; a name the run does not read (a typo, `sinks` on a spec without sinks, a
backward input on a forward run, an output such as `dq`) is a `ValueError`.
Outputs come back on `DirectionRun.outputs` in the same shapes.

`directions=["fwd"]` or `["bwd"]` validates, tailors and runs only that
direction; unsupported features or pins in the unselected direction do not
block it. `tailor()` and `explain()` accept the same optional `directions`
argument. Selecting forward from a training spec still writes LSE, even when
the backward block is not run. Benchmark sweeps and `--direction` keep this
same effective forward computation.

Notation: `B` = `batch`; `Sq` / `Skv` = `seq_len.q` / `seq_len.kv`; `Hq` / `Hkv`
= `heads.q` / `heads.kv`; `Dqk` = `head_dim.qk`, `Dv` = `head_dim.v`; `Tq` /
`Tkv` = the sum of `varlen.seq_lens_q` / `seq_lens_kv`; `max_kv` = the longest
KV sequence (`Skv`, or the largest varlen KV length; not `Tkv`). The LSE is the
natural log of each query row's softmax denominator.

| Name | Dense `bshd` | Dense `bhsd` | Varlen |
|---|---|---|---|
| `q`, `dq` (output) | `[B, Sq, Hq, Dqk]` | `[B, Hq, Sq, Dqk]` | `[Tq, Hq, Dqk]` |
| `k`, `dk` (output) | `[B, Skv, Hkv, Dqk]` | `[B, Hkv, Skv, Dqk]` | `[Tkv, Hkv, Dqk]` |
| `v` | `[B, Skv, Hkv, Dv]` | `[B, Hkv, Skv, Dv]` | `[Tkv, Hkv, Dv]` |
| `dv` (output) | `[B, Skv, Hkv, Dv]` | `[B, Hkv, Skv, Dv]` | `[Tkv, Hkv, Dv]` |
| `out`, `do` | `[B, Sq, Hq, Dv]` | `[B, Hq, Sq, Dv]` | `[Tq, Hq, Dv]` |
| `lse` | `[B, Hq, Sq]` | `[B, Hq, Sq]` | `[Tq, Hq]` |
| `sinks` | `[Hq]` | `[Hq]` | `[Hq]` |

A paged spec takes the same logical K / V; `run` writes them into a cache
through a shuffled block table with a spare column (not hipDNN's identity
table), so `--check` also covers the kernel's table indirection.

For a Form B paged backward, the runner preserves `num_blocks`,
`max_blocks_per_seq` and `bt_stride`, including reserved capacity. Its generated
logical sequences use disjoint live pages, and the table's unused slots (if
any) name one more page that holds zeros, so a kernel that reads past a
sequence's last page reads zeros rather than another sequence's keys. A fixed
pool without room for the live pages, plus that zero page when some slot is
unused, is refused before launch rather than resized or silently shared. A
tailored request already has that room, so `rocke-attention-spec tailor`
output runs unedited.

`timing="events"` (the default) times `iters` launches from the host with
device events. `timing="graph"` (`--timing graph` on `rocke-attention-spec run`
and `rocke-attention-bench`) launches once on a new stream, captures `iters`
launches into one HIP graph, and times one replay per batch, leaving out host
enqueue cost; a split-KV decode prepares its execution on that stream. A launch
path that cannot be captured raises a `RuntimeError` that names it, rather than
being timed another way.

Inputs are rounded to the storage type first, so the reference sees the values
the kernel reads. A spec with both blocks runs forward, then backward on the
forward's own O and LSE. `--check` passes O and the gradients when, over the
reference's finite cells, `max|got - ref| <= atol + r * max|ref|`: the
norm-relative bound of the hipDNN backward tests, with their `atol` / `rtol`
per dtype. [`tests/sdpa/bwd_cases.py`](../../tests/sdpa/bwd_cases.py) owns the
values (`TOLERANCE_BWD`, `ROW_FLOOR_BWD`, `kv_growth`), and
`test_run_layout.py` fails if `run.py`'s copies differ. Forward, `r = rtol` (O
is a softmax-weighted average, its error does not grow with the KV length);
backward, `r = min(rtol * g, 1/2)` with that test's KV growth `g`. FP8 K/V takes the values of the spec's `dtype`: the reference reads the
same rounded K/V. An all-zero output therefore fails at any KV length unless
`max|ref| <= 2 * atol`. On top of that tensor-wide bound, as `compare_bwd` does,
each row (a query row of O / dQ, a key row of dK / dV; per head, over the head
dim) must hold `max|got - ref| <= atol + r * max(max|ref_row|, f * max|ref|)`
(`f` = `ROW_FLOOR_BWD`), which catches an error confined to one row, such as a
dropped key zeroing a dK / dV row; and a query row the mask leaves no key
(without sinks) must hold `|O|, |dQ| <= atol`. The LSE is graded per element,
as the hipDNN forward tests grade it, `|got - ref| <= atol + rtol * |ref|` in
every cell with no KV growth (`TOLERANCE_LSE` in
[`tests/sdpa/helpers.py`](../../tests/sdpa/helpers.py) owns the values); an empty row's `-inf` LSE (without sinks) must come back as
`-inf`. `DirectionRun.tolerance` holds each output's tensor-wide bound (the
LSE's worst cell's) and `DirectionRun.problems` names each failed check.

The forward takes the backward test values without a forward calibration of
its own. In the gfx950 run of `test_run_numeric.py` (the example specs and the
packing cases) on this change, the largest error is 0.15 of its tensor-wide
bound and 0.2 of its row bound, forward and backward alike: about 5x headroom,
so a false failure needs an error several times what those kernels show. The
blind spot is the other side: any error under the bounds passes, and they are
wide at long KV. An all-zero output passes when `max|ref| <= 2 * atol`. On a
random bf16 problem at KV 32K, a kernel that drops the last 1% of the keys
stays under both the O and the LSE bound, and an LSE off by 0.1 passes (the
LSE there is about 10, so its bound is about 0.11).

`run` launches the forward through the same route production uses (unified
2D / 3D with `backend="auto"`, as hipDNN's SDPA binding; dense and tuned
unified kernels when `expert` pins one; on RDNA the WMMA prefill / decode
kernels through their own binding, on dense, ragged or paged tensors as the
tailored request's `layout` says) and the general backward. An `alibi` forward
takes the standard slope schedule (`run.alibi_slopes`), or the caller's
`alibi_slopes` `[Hq]`, and the check adds `slope[h] * (key - ctx)` to the
reference scores after softcap, with `ctx = kv_len - q_len` under a
bottom-right mask and 0 otherwise, as the RDNA kernels do. A unified
launch that takes the scalar fallback reports `path="scalar"` and
`fallback=True`. On split-KV, `run` prepares the execution once and reuses its
workspace across timed launches, so its time leaves out the per-launch
workspace allocation hipDNN's SDPA binding still pays. Not run yet, with a
`NotRunnable` (a `NotImplementedError`) naming the field (`explain` still
answers): an ALiBi or bias backward (no backward kernel takes one; the
planners decline `BIAS_IN_BACKWARD`), a bias on a ragged batch (no per-sequence
row / column origin), the RDNA WMMA kernels' paged `dense_q` and `seqused_q`
tensor forms, the gfx1250 WMMA and strided-decode candidates, a dense kernel
on paged, bhsd or explicitly strided tensors (`run` builds bshd and varlen
tensors for dense kernels only), explicit strides on a forward other than the
RDNA dense kernel's (the unified and RDNA paged / ragged forwards read packed
tokens or a paged cache; the backward and the RDNA dense forward take the
strides), a varlen spec whose dense selection builds a
non-varlen kernel spec (a dispatch gap: the dense candidates admit a ragged
request, and their runner then refuses the offsets), and Form B requests with
`use_qq_bias` or `use_softcap` (the request carries no QQ bias and no cap
value to generate data from). A `packed_qkv` forward has no kernel, so
`explain` declines it; a `packed_qkv` backward runs, with Q / K / V and
dQ / dK / dV as views of two shared buffers. `run` checks every direction it
will launch for these before it launches any, so a `fwd` + `bwd` spec with a
bias fails before the forward runs. `FEATURES.md` shows what dispatch serves, not what `run` can
launch.

## Two input forms (Form A vs Form B)

Every entry point (`tailor`, `explain`, `run`, `rocke-attention-spec`, and `rocke-attention-bench`) accepts either form through `inputs.load_input` / `load_inputs`:

- **Form A (minimal spec, `spec.py`)**: describes the mathematical attention problem; rocKE tailors the internal request.
- **Form B (full request, `request_input.py`)**: supplies the full `AttentionRequest` and/or `AttnBwdRequest` / `AttnBwdUnifiedRequest` directly under `"request"`. rocKE validates and uses it as given: it fills no defaults, forces no `emit_lse`, and derives no FP8 flags. Only unset target fields (`arch` left empty, `num_cus` left at its default) are filled when resolved, and every field filled that way is listed in `filled`.

Bridge between the two forms:

```bash
rocke-attention-spec tailor examples/train_step.json --arch gfx950 --num-cus 256
```

`tailor` prints the Form B JSON document for a Form A spec (see `examples/request_train_step.json` and `examples/request_decode_paged.json`). A user can edit that JSON and feed it back into `validate`, `explain`, `run`, or `rocke-attention-bench`.

Export refuses tailoring declines such as forward dropout or `packed_qkv`:
the direct request cannot carry those features, so exporting it would change
the problem. Representable `inputs.seed` and `inputs.std` survive conversion;
`inputs.bias_key_lengths` is refused because Form B cannot represent that
padding-bias hint.

A document containing both directions must agree on the resolved softmax
scale, mask, score features and sequence lengths before backward can consume
forward O/LSE. Equivalent masks are accepted (including top-left and
bottom-right causal masks on square sequences); different physical packing
does not by itself make the mathematical problems disagree.

| Form B key | Meaning |
|---|---|
| `schema_version` | `1` |
| `request.fwd` | `{"type": "AttentionRequest", "scale": <float>, "fields": {...}, "runtime": {...}}`; `mask_type` uses enum member names (`NO_MASK`, `TOP_LEFT_CAUSAL`, `BOTTOM_RIGHT_CAUSAL`, `SLIDING_WINDOW`). |
| `request.bwd` | `{"type": "AttnBwdRequest" \| "AttnBwdUnifiedRequest", "arch": "...", "algorithm": "auto", "spec_id": "auto", "fields": {...}, "runtime": {...}}`. |
| `runtime` | Required `seq_lens_q` / `seq_lens_kv` for ragged, paged, THD, or unified requests (validated against request bounds); rejected for dense requests. Optional `layout` (`bshd`/`bhsd`/`ragged`/`paged`/`paged_varlen`) tells `run()` how to pack band-arch requests whose `AttentionRequest.layout` is `"auto"`. |
| `id`, `label`, `labels`, `inputs` | Optional metadata and data-generation hints (`inputs.seed`, `inputs.std`), allowed alongside `request`. Mixing `request` with Form A problem fields is an error. |

`request_identity(doc, direction)` hashes `{"form": "request", ...}` and is disjoint from `spec_identity()`. Form B's JSON Schema is `schema_request_v1.json` (tested against the internal request dataclasses; because Form B exposes internal request field names, treat it as expert-only and less stable than Form A). In `rocke_attention_specs/v1` lists, `defaults` apply to Form A entries only; Form B entries are accepted as-is in mixed lists. In `rocke-attention-bench --mode sweep`, sweep pins replace `algorithm`, `spec_id`, `tuning_id`, and `tuning_knobs` on the given Form B request.

## Why was my spec declined?

`explain` (or `rocke-attention-spec explain FILE --arch ARCH --json`) gives every
candidate's reason; [`FEATURES.md`](FEATURES.md) shows what each arch serves.
The usual causes:

| Reason contains | Meaning | What to do |
|---|---|---|
| `layout: NOT_YET_IMPLEMENTED: no forward kernel reads a packed QKV tensor` | No forward kernel reads `packed_qkv`. | Use `bshd` / `bhsd`, or run backward only. |
| `dropout: NOT_YET_IMPLEMENTED` (forward), `DROPOUT: NOT_YET_IMPLEMENTED` (backward) | No kernel implements dropout, in either direction. | Drop it. |
| `cannot serve features ['softcap']` (or `alibi`; `attn_bias` on gfx1250) on gfx942 / gfx950 / gfx1250 | The production unified kernels do not implement it on that arch. | RDNA serves it (and gfx950 / pinned gfx942 serve `attn_bias`); otherwise none does yet. |
| `mask: ... computes left=None right=0 bottom_right for the spec's full attention` | The arch's unified kernels are causal only (gfx942, gfx1250). | Use a causal mask, or pin the dense kernel the `opt-in` reason names (gfx942). |
| `hdim_q=... not in ...` | No kernel is built for that head size. | See the head-size rows in `FEATURES.md`. |
| `kv_block_size=... not in ...` | The page size is not one the paged kernels take. | Use a page size the kernels list (16 is the default). |
| `opt-in: pin algorithm=... and spec_id=...` | A tuning kernel that serves only when `expert` pins it. | Ignore it, or pin it in `expert` to benchmark that kernel. |
| `not representable as a spec: ...` | A hipDNN graph field the spec cannot hold (`from_hipdnn`'s `unsupported`). | The field is named; hipDNN's own route may still serve it. |

Not a decline: `target.arch: required to tailor without a device` is a
`SpecError` (no arch given and no device; pass `--arch` or set `target.arch`).
`explain` exits 2 for it, `run` exits 1 (as for a device whose
arch is not the target's).

## Changing the format

A new field needs: the dataclass field and its validation in `spec.py`, the
property in `schema_v1.json`, a row in the tables above, its tailoring, a row in
`features.py` (then regenerate `FEATURES.md`), and a test. A new field on an
internal request dataclass (`AttentionRequest`, `AttnBwdRequest`, or
`AttnBwdUnifiedRequest`) also updates `schema_request_v1.json`.
`tests/dispatch/attention_spec/test_spec.py` fails if `spec.py` and
`schema_v1.json` disagree; `test_request_input.py` fails if the internal request
dataclasses and `schema_request_v1.json` disagree; `test_features.py` fails if
`FEATURES.md` is stale; `test_readme.py` fails if a "Reason contains" cell above
stops matching what `explain` says.
