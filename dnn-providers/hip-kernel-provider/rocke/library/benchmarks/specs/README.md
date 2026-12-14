# Attention benchmark spec lists

Each file is a `rocke_attention_specs/v1` spec list
([format](../../dispatch/attention_spec/README.md)) converted from an in-tree
benchmark shape source. One harness runs any of them:

```
rocke-attention-bench benchmarks/specs/decode_gfx950.json --list-only     # no GPU
rocke-attention-bench benchmarks/specs/decode_gfx950.json --iters 20 --batches 5 --out rows.jsonl
rocke-attention-bench benchmarks/specs/bwd_census.json --direction bwd --check
rocke-attention-bench benchmarks/specs/ua_prefill_gfx950.json --mode sweep --sweep-level full --gpus 8
```

| File | Source | Converter |
|---|---|---|
| `bwd_census.json` | `common/attention_bwd_census.json` (backward only) | `census_specs` |
| `decode_gfx942.json`, `decode_gfx950.json` | `<arch>/attention/decode/*shapes*.json` | `decode_specs` |
| `ua_prefill_gfx942.json`, `ua_prefill_gfx950.json` | `<arch>/attention/prefill/*.json` (UA trace records) | `ua_specs` |
| `dense_prefill_gfx942.json`, `dense_prefill_gfx950.json` | `benchmark_dense_prefill_live._configs`, pinned to the dense kernels that script times | `dense_prefill_specs` |
| `gfx1151_sdpa.json` | `gfx1151/attention/cases.py` | `gfx1151_specs` |

The converters are in
[`common/attention_spec_convert.py`](../common/attention_spec_convert.py). Do not
edit these files by hand. After changing a source, regenerate them:

```
python -m benchmarks.common.attention_spec_convert regenerate
```

`tests/dispatch/attention_spec/test_spec_convert.py` fails when one is stale.
Items a converter cannot represent are listed in the file's
`meta.unconverted` with the reason, never dropped silently. Today these are
the gfx1151 query-query-bias cases and the empty-sequence cases.

The converter also reads Solera's `attention <json>` lines
(`attention_spec_convert solera FILE`). `spec_to_solera` is its inverse.

## The harness

[`common/attention_spec_bench.py`](../common/attention_spec_bench.py) has two modes:

- `--mode prod` runs each spec on the kernel production selects.
- `--mode sweep` runs every kernel configuration dispatch offers, each pinned
  in the spec's `expert` block.

Each run gets its own child process (`--gpus` spreads them). Timing uses
`--batches` batches of `--iters` launches; the first batch is discarded and the
median of the rest is reported. Each JSON row carries:

- the spec `id`, `labels`, `spec_identity` and the normalized spec;
- the target;
- `candidate`, `kernel_name`, `path`, `tuning_id`;
- the lane fields named as in Solera's results schema: `status` (`ok` / `na` /
  `error`), `us`, `tflops`, `spread_pct`, `max_abs`, `mean_err`, `rms_err`.

Baselines plug in with `--baseline module:attr`
([`common/attention_baselines.py`](../common/attention_baselines.py)). None ships
here, because rocKE does not use torch.
