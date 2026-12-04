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
| `spec.py` | `AttentionSpec` and its parts, defaults, validation, `load_spec`, `load_spec_list`, `spec_identity`. Imports only the standard library and the shipped `rocke` package (for the arch canonicalizer), so it can move into `rocke` later. |
| `schema_v1.json` | The same format as a JSON Schema (draft 2020-12), for editors and other languages. `spec.py` is the authority; a test checks that the schema's field names, required fields, enums, constants and defaults match it. |
| `examples/` | Example specs; every one is loaded by the tests. |

Tailoring (`tailor`, `supports`, `explain`), `run`, the CLI and the attention
benchmark harness build on this package.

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
| `target` | `{"arch": "gfx950", "num_cus": 256}`; `arch` is stored canonical, as `canonical_arch` stores it (`GFX950:sramecc+` → `gfx950`) | detected by `run()`; required for GPU-less `explain`, CPU tests and benchmarks |
| `expert` | `{"algorithm", "spec_id", "tuning_id", "knobs"}`: kernel pins, for benchmarks only | none |
| `id`, `label` | Free text | none |
| `labels` | Free-form object (`model`, `variant`, `suite`, `priority`, `requires_arch`, ...) | none |
| `inputs` | Benchmark data hints: `seed`, `bias_key_lengths` (one per batch entry) | none |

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

Benchmarks and Strata read many specs from one `rocke_attention_specs/v1` file:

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
| `num_cus`, `num_xcds`, `target_ctas` | `target`, or detected from the device |
| `use_fp8`, `fp8_fnuz` | `fp8.kv` + the arch |
| `emit_lse`, LSE dims/strides | `fwd.lse` (forced on when the spec also runs backward) |
| `use_attn_bias`, `attn_bias_dtype`, `want_dbias` | `bias`, `bwd.dbias` |
| `use_alibi`, `use_softcap`, `use_sinks` | `alibi`, `softcap`, `sinks` |
| softmax scale (1.0 in hipDNN, 1/sqrt(d) in rocKE) | `scale`, one documented default |
| `algorithm`, `spec_id`, `tuning_id`, `tuning_knobs` | `expert` (benchmarks only) |
| head-dim buckets, compile knobs | derived; never in the spec |

A spec feature that no kernel implements (today: `dropout` on forward,
`packed_qkv`) is accepted by the format and declined by `supports()` with a
`field: reason` message, never silently dropped.

## Changing the format

A new field needs: the dataclass field and its validation in `spec.py`, the
property in `schema_v1.json`, a row in the tables above, its tailoring, and a test.
`tests/dispatch/attention_spec/test_spec.py` fails if `spec.py` and the schema
disagree on the field names.
