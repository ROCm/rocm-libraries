# Attention benchmark spec lists

Each file is a `rocke_attention_specs/v1` spec list
([format](../../dispatch/attention_spec/README.md)) converted from an in-tree
benchmark shape source. One harness runs any of them:

```
rocke-attention-bench benchmarks/specs/decode_gfx950.json --arch gfx950 --list-only     # no GPU
rocke-attention-bench benchmarks/specs/decode_gfx950.json --iters 20 --batches 5 --out rows.jsonl
rocke-attention-bench benchmarks/specs/bwd_census.json --direction bwd --check
rocke-attention-bench benchmarks/specs/ua_prefill_gfx950.json --mode sweep --sweep-level full --gpus 8
```

| File | Source | Converter |
|---|---|---|
| `bwd_census.json` | `common/attention_bwd_census.json` (backward only) | `census_specs` |
| `decode_gfx942.json`, `decode_gfx950.json` | `<arch>/attention/decode/*shapes*.json` (excluding `mla_*`) | `decode_specs` |
| `ua_prefill_gfx942.json`, `ua_prefill_gfx950.json` | `<arch>/attention/prefill/*.json` (UA trace records, excluding `mla_*`) | `ua_specs` |
| `dense_prefill_gfx942.json`, `dense_prefill_gfx950.json` | `benchmark_dense_prefill_live._configs`, pinned to the dense kernels that script times | `dense_prefill_specs` |
| `gfx1151_sdpa.json` | `gfx1151/attention/cases.py` | `gfx1151_specs` |

The converters are in
[`common/attention_spec_convert.py`](../common/attention_spec_convert.py). Do not
edit these files by hand. After changing a source, regenerate them:

```
python -m benchmarks.common.attention_spec_convert regenerate
```

`tests/dispatch/attention_spec/test_spec_convert.py` fails when one is stale.
Converters fail loudly on unrepresentable items by default; with `--lenient`
(`strict=False`), unrepresentable items are recorded in `meta.unconverted` with
their reason (for example the gfx1151 query-query-bias and empty-sequence cases
in `gfx1151_sdpa.json`). Both `--list-only` and the harness summary report any
`meta.unconverted` entries.

The converter also reads `attention <json>` shape-list files
(`attention_spec_convert shape-lines FILE`); `spec_to_shape_line` is its inverse.

### Not covered yet

- `mla_*` shape files: multi-head latent attention has its own spec/kernel family.
- `gfx1250` prefill benchmark script: no committed spec list or converter yet.
- `gfx942` dense `swa` / `persistent` modes: not included in `DENSE_PINS["gfx942"]`.

## The harness

[`common/attention_spec_bench.py`](../common/attention_spec_bench.py) has two modes:

- `--mode prod`: runs each entry on the kernel production selects (on pinned lists
  such as `dense_prefill_*.json`, `expert` pins force the script's dense kernel;
  Form B request entries run untouched).
- `--mode sweep`: runs every kernel configuration dispatch offers, each pinned in
  the spec's `expert` block (or replacing `algorithm`, `spec_id`, `tuning_id`,
  and `tuning_knobs` on a Form B request; `--check` defaults on in sweep mode;
  pass `--no-check` to disable). Forward-only flags (`--sweep-level`,
  `--tuning-sample`) are rejected when `--direction bwd` or `--mode prod`.
Each run gets its own child process (`--gpus` spreads them; `--gpus` and
`--timeout` require isolation). Timing uses `--batches` batches of `--iters`
launches after `--warmup`: when `--batches > 1`, the first batch is discarded
and `us` is the median of the remaining batches; `--batches 1` keeps that single
batch.

FLOP accounting counts attended query-key pairs via
`benchmarks.common.attention_flops.attended_pairs`: forward uses
`2 * Hq * (D_qk + D_v) * pairs` (two matmuls), backward uses
`2 * Hq * (3 * D_qk + 2 * D_v) * pairs` (five matmuls; `2.5x` forward when
`D_qk == D_v`).

### Output row fields (JSONL)

Spec lists may mix Form A specs and Form B request documents (`defaults` apply to
Form A entries only). History rows are uniquely keyed by
`(spec_identity | request_identity, direction, pins)`.

| Field | Unit / values | Meaning |
|---|---|---|
| `id`, `name`, `label`, `labels` | strings / dict | Entry identifiers and metadata |
| `direction`, `mode`, `checked`, `is_shipped` | `fwd`/`bwd`, `prod`/`sweep`, bool | Run mode, whether `--check` ran, whether sweep config matches production |
| `spec_identity`, `spec` | SHA-256 / dict | Form A problem identity (excludes `expert`) and normalized spec |
| `form`, `request_identity`, `request` | `"request"`, SHA-256, dict | Form B rows only: input form tag, request identity (disjoint from `spec_identity`), and normalized request |
| `target` | dict | Resolved arch & CUs |
| `pins`, `offered`, `candidate`, `kernel_name`, `path`, `tuning_id` | dict / strings | Effective pins (sweep, `expert`, or Form B request pins), offered and selected kernel |
| `us`, `samples_us`, `spread_pct` | microseconds, `%` | Median batch latency, raw batch means, `(max - min) / median * 100` over kept batches |
| `tflops`, `flops_model` | TFLOP/s, string | Achieved throughput and FLOP formula used |
| `max_abs`, `mean_err`, `rms_err`, `errors` | worst over outputs / per-output dict | Reference error statistics, per-output bounds (`tolerance`), and `problems` |
| `baselines` | dict of lane dicts | Optional external baseline lanes with `speedup = baseline.us / row.us` |

Baselines plug in with `--baseline module:attr`
([`common/attention_baselines.py`](../common/attention_baselines.py)). None ships
here, because rocKE does not use torch.
