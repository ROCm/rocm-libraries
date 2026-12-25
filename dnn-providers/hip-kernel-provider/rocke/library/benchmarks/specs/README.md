# Attention benchmark spec lists

Each file is a `rocke_attention_specs/v1` spec list
([format](../../dispatch/attention_spec/README.md)) converted from an in-tree
benchmark shape source. One harness runs any of them:

```
rocke-attention-bench benchmarks/specs/decode_gfx950.json --arch gfx950 --list-only     # no GPU
rocke-attention-bench benchmarks/specs/decode_gfx950.json --iters 20 --batches 5 --out rows.jsonl
rocke-attention-bench benchmarks/specs/bwd_census.json --direction bwd --check
rocke-attention-bench benchmarks/specs/ua_prefill_gfx950.json --mode sweep --sweep-level full --gpus 8
rocke-attention-bench benchmarks/specs/decode_gfx950.json --num-cus 64,128,256 --group-by model --csv rows.csv
```

| File | Source | Converter |
|---|---|---|
| `bwd_census.json` | `common/attention_bwd_census.json` (backward only) | `census_specs` |
| `decode_gfx942.json`, `decode_gfx950.json` | `<arch>/attention/decode/*shapes*.json` (excluding `mla_*`) | `decode_specs` |
| `ua_prefill_gfx942.json`, `ua_prefill_gfx950.json` | `<arch>/attention/prefill/*.json` (UA trace records, excluding `mla_*`) | `ua_specs` |
| `ua_prefill_gfx1250.json` | the arch-neutral `gfx950/attention/prefill/` sets (`aiter_ua_prefill_bench.json`, `gpt_oss_sink_prefill_shapes.json`), targeted at gfx1250 | `ua_specs` |
| `dense_prefill_gfx942.json`, `dense_prefill_gfx950.json` | the dense-prefill benchmarks' configurations (`attention_spec_convert._dense_configs`; every mode, gfx942's `swa` and `persistent` included), pinned to the dense kernels that script times (`persistent` pins the persistent grid on) | `dense_prefill_specs` |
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

### The per-arch scripts

The per-arch attention benchmark scripts keep their paths and command lines as
wrappers over the harness
([`common/attention_legacy_cli.py`](../common/attention_legacy_cli.py)); without
`--shapes` each runs its arch's list here. A flag with no harness equivalent is
refused at any value other than its old default, naming the reason;
`--bench-arg ARG` passes `ARG` to the harness.

| Script | Runs | Notes |
|---|---|---|
| `<arch>/attention/decode/benchmark_decode_live.py` | `decode_<arch>.json` (or `--shapes`) with `--num-cus` = `--num-cus-sweep`, baselines `aiter_ua:UA`, `torch_sdpa:FLASH` (`--flydsl` adds FlyDSL) | `--dtype`, `--batch`, `--softcap` edit every spec; `--qq-bias`, `--alibi` and a non-default `--cap-blocks` are refused (no QQ bias in the spec; no gfx942 / gfx950 kernel takes ALiBi; the harness sizes the paged pool) |
| `<arch>/attention/prefill/benchmark_prefill2d_live.py` | `ua_prefill_<arch>.json` (or `--shapes`); each `--variants` entry is the variant's `expert` pin (`prefill2d_variant_pin`: the registered geometry, and for the `combo` variants the scripts' combo knobs over that geometry's default tuning), `sweep` is `--mode sweep` with the `--sweep-*` flags; baselines `aiter_ua:UA_2D`, `torch_sdpa:FLASH` (gfx1250: `flydsl_gfx1250:FLYDSL`, plus `UA_2D` unless `--skip-triton`) | variants `r4_t32`, `combo_sw`, `combo_earlyv` have no registered configuration and are refused (`PREFILL2D_DROPPED_VARIANTS`); `--tol` is replaced by `--bench-arg=--check` |
| `<arch>/attention/prefill/benchmark_dense_prefill_live.py` | `dense_prefill_specs` for `--mode` / `--dtype` / `--hq` / `--hkv` / `--d`, pinned as the committed list is; gfx950 `--bn`, `--waves-per-eu`, `--lds-k-group-pad`, `--num-persistent` become `--knob` pins | `--emit-shapes PATH` is `attention_spec_convert emit-shapes`; gfx942 `--mode varlen` still runs nothing (exit 3) |
| `gfx1151/attention/benchmark_sdpa.py` | `gfx1151_sdpa.json` with `--check` and `--timing graph`; `--graph-count` launches per graph, `--repeats` batches | none |

## The harness

[`common/attention_spec_bench.py`](../common/attention_spec_bench.py) has two modes:

- `--mode prod`: runs each entry on the kernel production selects (on pinned lists
  such as `dense_prefill_*.json`, `expert` pins force the script's dense kernel;
  Form B request entries run untouched).
- `--mode sweep`: runs every kernel configuration dispatch offers, each pinned in
  the spec's `expert` block (or replacing `algorithm`, `spec_id`, `tuning_id`,
  and `tuning_knobs` on a Form B request; `--check` defaults on in sweep mode;
  pass `--no-check` to disable). Forward-only flags (`--sweep-level`,
  `--tuning-sample`, default 256; `--tuning-id-prefix`) are rejected when
  `--direction bwd` or `--mode prod`; `--sweep-limit N` keeps the first N
  configurations of each spec and direction.

Selecting and reshaping: `--id` / `--label KEY=VALUE` filter, `--stride N` keeps
every Nth selected spec, `--limit N` the first N rows. `--set PATH=VALUE`
overrides a field of every Form A spec (`--set dtype=fp16`,
`--set mask.type=causal`; VALUE is JSON, else a string) and `--knob K=V` pins an
`expert` knob (`--set expert.knobs.K=V`, prod mode only); the result is
re-validated as a spec. `--num-cus` takes a comma list: each spec runs at every
value and the summary names each spec's fastest (`best_num_cus`, plus
`geomean_tflops_by_num_cus`).

Each run gets its own child process (`--gpus` spreads them; `--gpus` and
`--timeout` require isolation). Timing uses `--batches` batches of `--iters`
launches after `--warmup`: when `--batches > 1`, the first batch is discarded
and `us` is the median of the remaining batches; `--batches 1` keeps that single
batch. `--timing graph` times the rocKE lane from HIP-graph replays instead (one
graph of `--iters` launches, replayed once per batch, so host enqueue cost is
left out); each row records its `timing`, and baselines keep their own timing.

FLOP accounting counts attended query-key pairs via
`benchmarks.common.attention_flops.attended_pairs`: forward uses
`2 * Hq * (D_qk + D_v) * pairs` (two matmuls), backward uses
`2 * Hq * (3 * D_qk + 2 * D_v) * pairs` (five matmuls; `2.5x` forward when
`D_qk == D_v`).

The summary (printed, and written with `--summary`) has counts per status,
`geomean_tflops`, and per baseline lane `geomean_speedup` and `wins`
(`wins` / `losses` / `compared`, a win being speedup > 1). `--group-by KEY[,KEY]`
adds the same statistics per value of those spec labels under `groups`. `--csv`
writes one flat line per row (`label.KEY` and `LANE.status` / `LANE.us` /
`LANE.speedup` columns). Exit status: 1 when any row errored, 3 when no row was
timed, else 0.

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
([`common/attention_baselines.py`](../common/attention_baselines.py)). Each runs on
the inputs the rocKE lane ran on (`dispatch.attention_spec.run.baseline_inputs`),
is timed the same way, and with `--check` is compared to the same reference; it
runs even when the rocKE lane fails, and once per spec in a sweep. rocKE does not
use torch, so the torch / AITER / FlyDSL baselines live outside `rocke/`, in
[`hip-kernel-provider/scripts/attention_baselines`](../../../../scripts/attention_baselines/__init__.py),
which the harness puts on the import path (`--baselines-path` names another):

```
rocke-attention-bench benchmarks/specs/decode_gfx950.json \
    --baseline attention_baselines.aiter_ua:UA \
    --baseline attention_baselines.torch_sdpa:FLASH \
    --baseline attention_baselines.flydsl:FLYDSL      # FLYDSL_PATH=<ROCm/FlyDSL checkout>
```

| Baseline | What | Runs |
|---|---|---|
| `aiter_ua:UA`, `aiter_ua:UA_2D` | AITER Triton `unified_attention` (paged KV; `UA_2D` forces its 2D kernel) | forward; causal / causal window, bottom-right |
| `torch_sdpa:FLASH` | torch SDPA, flash backend | forward and backward; fixed-length, no softcap / sinks / ALiBi / window |
| `flydsl:FLYDSL` | ROCm/FlyDSL flash attention | gfx942 / gfx950 forward; D 64 / 128, causal or none |
| `flydsl_gfx1250:FLYDSL` | AITER's FlyDSL `flash_attn_varlen_d192_gfx1250` | gfx1250 forward; bf16, D 192 / 128 |
