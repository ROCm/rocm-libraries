# hipTensor benchmark scripts

`hiptensor_bench.py` runs the benchmarks and the GEMM baseline of their contractions,
and `hiptensor_plot.py` plots the results. Both use `perf_model.py`. They are installed to
`<prefix>/bin/hiptensor/bench/scripts`, next to the bench CTest entries they run.

Requirements: Python 3.8 or later. The plots need matplotlib, and a machine file needs PyYAML.

## Running the benchmarks

```bash
cd <prefix>/bin/hiptensor/bench/scripts
./hiptensor_bench.py run --output-dir results/my_gpu --freq --flush-mb 1024
```

`run` reads the entries of `<prefix>/bin/hiptensor/bench/CTestTestfile.cmake` (the `bench`
category) and runs each one with validation off. Run the benchmarks one at a time on an
otherwise idle GPU. When a client loses the GPU (its output reports a GPU hang, an `HW
Exception` or no device), `run` records that entry as `failed (GPU lost)` and the remaining
ones as `not run`, and stops with an error, rather than failing every later entry; rerun
them with `--filter` once the GPU is back. The output directory gets:

- one CSV per entry, `<binary>__<config>.csv`, with the columns the test clients print;
- `<binary>__<config>.log`, the client output;
- `manifest.json`: every entry run into the directory, with the GPU, date, options and
  `HIPTENSOR_*` environment of its run and its status (`running`, `passed`, `failed`,
  `skipped` on a GPU the entry does not support, or `not run`), written as the run goes.
  Runs into the same directory add their entries to it (an entry run again replaces its
  earlier record), and the GEMM baseline and the plots use the CSVs of these entries only;
- `plan_cache_<build>.bin`: the kernels the contractions selected (see `--plan-cache-file`);
- `gemm_baseline.csv`: the GEMM baseline (see below).

Options:

| Option | Effect |
|---|---|
| `--bench-dir DIR` | directory of the bench `CTestTestfile.cmake` (default: the parent of the script's directory, `<prefix>/bin/hiptensor/bench`; pass it when running the script from the source tree) |
| `--filter REGEX` | run the entries whose name or config matches |
| `--label LABEL` | run the entries with this CTest label: `bench-quick` (a regression subset of about 240 cases), `bench-sweep` (the size sweeps and grids of the performance curves and heatmaps, about 1,950 cases), or `all`. Without `--label` or `--filter`, `run` runs every entry but the `bench-sweep` ones |
| `--binary NAME --config FILE` | run one test client with a config instead of the bench entries (entry `NAME custom <config name>`) |
| `--hot-runs`, `--cold-runs`, `--min-bench-ms` | timed calls, untimed calls before them, and the minimum time of the timed calls (default 5, 1 and 100 ms) |
| `--flush-mb MIB` / `--flush-batch-count N` | cache flushing: the timing loop cycles through copies of the operands, a different copy on each call, so no flush is timed. Set `--flush-mb` to about twice the L2 plus memory-side cache. The copies are capped to nine tenths of the free device memory, with a warning in the log: the `OperandCopies` column gives the copies used, and a result whose `OperandCopies` × `FootprintBytes` is below the caches is not fully flushed |
| `--plan-cache-file FILE\|none` | plan cache file of the contraction clients (default `plan_cache_<build>.bin` in the output directory, where `<build>` identifies the hipTensor library the clients load, from its path, size and modification time, so a rebuilt library selects its kernels again): the bench contractions select kernels with `HIPTENSOR_ALGO_DEFAULT`, which times every candidate with the Composable Kernel backend, and the file keeps the selections, so a run into the same directory selects only new problems. A cached kernel is used whatever the algorithm of a config, so run configs of other algorithms into another directory. A file given with `--plan-cache-file` keeps a kernel selected by an earlier build as long as the build has it, even when a newer one would be faster: use one file per build. Clients that write the same file at once keep only the last one's new selections. A file written for another GPU is not read |
| `--freq` / `--freq-all` | report the clocks of each result (`HIPTENSOR_BENCH_FREQ`, `_FREQ_ALL`): `lowest-avg-freq` (the slowest XCD's engine clock) and `avg-MCLK`, or one engine clock column per XCD. The first sample is taken 5 ms into the timed calls, so keep `--min-bench-ms` at 100 or more. Needs clients built with AMD SMI: without it, configure prints `amd_smi not found: the hipTensor test clients will not report GPU clocks`, the clients write `built without amd-smi; HIPTENSOR_BENCH_FREQ is ignored` to the `.log` files only, and the CSVs have no clock columns, so the plots use the published ceilings |
| `--backend auto\|ck\|rocke` | `HIPTENSOR_BACKEND` of the runs |
| `--gemm-baseline auto\|hipblaslt\|rocblas\|hipblas\|none` | tool of the GEMM baseline (default `auto`). `run` exits with an error when no tool is found, even when every benchmark passed: use `none` on a machine without the BLAS bench clients |
| `--blas-bench-dir DIR` | directory of `rocblas-bench`, `hipblaslt-bench` or `hipblas-bench` (default: `$ROCM_PATH/bin`, `/opt/rocm/bin`, `PATH`) |
| `--gemm-timeout SECONDS` | time limit of each GEMM run (default 600) |
| `--dry-run` | print the commands only |

## GEMM baseline

A contraction is compared with the GEMM of the same M, N and K: the products of the free
extents of A, of B, and of the contracted extents. It does the same arithmetic, and a
well-implemented contraction gets close to it (TCCG, Springer and Bientinesi, "Design of a
High-Performance GEMM-like Tensor-Tensor Multiplication"); some shapes can exceed it, where
the GEMM library is less tuned. `run` ends with,
and `gemm --output-dir DIR` runs on its own, one GEMM for every distinct shape and data
type of the measured contractions:

- Tools: with `auto`, the first of `rocblas-bench`, `hipblaslt-bench` and `hipblas-bench`
  that is installed (`--blas-bench-dir`, `$ROCM_PATH/bin`, `/opt/rocm/bin`, `PATH`) and runs
  the shape. rocBLAS comes first: it runs a GEMM with hipBLASLt where hipBLASLt supports it,
  and with its own kernels elsewhere. hipblaslt-bench takes only real types. The first failure of each tool is
  printed, with the number of shapes a tool cannot run, and `gemm` (and `run`) exits
  with an error when no shape gets a baseline. `gemm_baseline.csv` is replaced only when a
  GEMM ran, so a failed or interrupted run keeps the earlier one.
- Options: each GEMM uses the timing, flushing and clock options its contraction ran with,
  as recorded in `manifest.json`, so results of several runs into one directory each get a
  GEMM timed as they were. The command line's options apply to results without a
  manifest. A shape measured with different options takes those of the latest run.
- Types: every tensor of the contraction must have the same data type. 16-bit data
  accumulates in f32 (with a 16-bit or f32 compute type), f32 in f32, f64 in f64, and
  complex in its own type. Contractions without such a GEMM (for example f64 data with an
  f32 compute type) get no baseline.
- Timing: NN transposes, `beta` 0 for a scale contraction (or a zero beta) and 1 otherwise,
  and the cold runs of the benchmarks. A first run times a call; when `--hot-runs` calls
  are shorter than `--min-bench-ms`, a second run uses enough calls to reach it (at most
  10000).
- Flushing: rocblas-bench and hipblas-bench take the same flush options as the hipTensor
  clients. hipblaslt-bench rotates through `--rotating` MB of operand copies: `--flush-mb`,
  or the size of `--flush-batch-count` copies of the GEMM's operands.
- Clocks: `--freq` sets `HIPBLASLT_BENCH_FREQ`, `ROCBLAS_BENCH_FREQ` and `HIPBLAS_BENCH_FREQ`.

## Plots

```bash
./hiptensor_plot.py report results/my_gpu --machine-file my_gpu.yaml
./hiptensor_plot.py compare results/new results/old
```

`report` writes to `results/my_gpu/plots`, every chart with a CSV of the values it shows.
`<op>` is `contraction`, `permute`, `binary`, `trinary` or `reduction`, and there is one chart
per data type `<series>`: the data type, with the compute type when it differs (`f32`, `cf32`,
`f16-compute-f32`):

| Chart | Shows |
|---|---|
| `roofline_<op>_<series>.png` | GFLOP/s against arithmetic intensity under the compute peak and the bandwidth ceiling, published and at the median clocks of the run. Elementwise operations and reductions use `vector_peak_gflops`; without it they get the bandwidth slope only |
| `perf_<op>_<series>.png` | GFLOP/s (contractions) or GB/s against the problem size: the equivalent GEMM size (M N K)^(1/3) of a contraction, the bytes moved by one call otherwise. A **line per layout** measured at 3 or more sizes with the same shape (one result file, one index string or output order, one aspect ratio), colored by problem class, with a legend entry naming its layout (`D[ab] = A[ac]·B[bc]` for a contraction: the index of each mode, first one stride-1; the output order of an elementwise operation; the kept modes of a reduction), layouts of one class differing in line style; the other results as faint points. Contractions also show the ceiling of a square GEMM (dashed) and the GEMMs of `gemm_baseline.csv` (dotted); the other operations the memory bandwidth and the cache size |
| `heatmap_<op>_<series>_<class>_ceiling.png` | % of the ceiling on a grid of two problem dimensions (log2 bins, the median of a bin): sqrt(M N) against K for contractions, the two extents of rank-2 permutes and elementwise operations, kept against reduced extent of rank-2 reductions. Drawn when there are at least 4 cells |
| `heatmap_contraction_<series>_<class>_gemm.png` | the same grid, colored by the contraction's GFLOP/s over the GEMM of the same M, N and K (needs `gemm_baseline.csv`) |
| `efficiency_<op>.png` | % of the ceiling of every result, one row per data type and problem class with its median; the 20 results furthest from their ceiling are circled |
| `worst_<op>.csv` | those 20 results (lengths, modes, kernel, % of the ceiling, GEMM ratio): where to look first |
| `summary.csv` | per operation, data type and class: results, median and lowest % of the ceiling, geometric mean of the ratio to GEMM |

The curves and heatmaps come from the `bench-sweep` entries (`run --label bench-sweep`); the
published suites of the `bench` entries add points, not lines. Result files whose name
contains `grid` (the heatmap configs) are never joined into lines.

Results are colored by problem class, with the same color and marker in every chart:

- contractions: `canonical` (A = [M, K], B = [N, K], D = [M, N]), `gemm-transposed`
  (flattens to one GEMM with transposes), `interleaved` (needs a loop over GEMMs), and
  `stride1-conflict` (no loop over GEMMs keeps unit stride in all three tensors);
- elementwise: `identity`, `stride1-kept`, `reversed` and `general` permutations;
- reductions: `full`, `fastest-kept` and `fastest-reduced`.

Hollow points and bars are cache-resident: their operands, copies included, are smaller
than twice the caches (`l2_mb` plus `mall_mb`), so they measure cache bandwidth.

`compare A B` writes `A/compare_<B>/speedup_<op>.png` and `.csv`: B's time over A's for every
problem both ran. `--per-clock` multiplies each time by the engine clock it ran at, to
compare GPUs or runs at different clocks.

## Machine description

The ceilings come from `--machine-file` (YAML), overridden by `--gbps`, `--peak-gflops`,
`--l2-mb`, `--mall-mb`, `--sclk-peak-mhz`, `--mclk-max-mhz` and `--partitions`:

```yaml
name: my_gpu
gbps: <memory bandwidth, GB/s>
peak_gflops: {f16: <GFLOP/s>, bf16: <GFLOP/s>, f32: <GFLOP/s>, f64: <GFLOP/s>}
vector_peak_gflops: {f16: <GFLOP/s>, f32: <GFLOP/s>, f64: <GFLOP/s>}
sclk_peak_mhz: <engine clock the peaks are quoted at>
mclk_max_mhz: <memory clock the bandwidth is quoted at>
l2_mb: <L2, MiB>
mall_mb: <memory-side last-level cache (Infinity Cache), MiB; 0 when there is none>
partitions: <compute partitions the GPU is split into; default 1>
```

- The peak of a contraction with 16-bit data is the peak of its data type, whatever its
  compute type (an f32 compute type accumulates in f32 on the 16-bit matrix instructions);
  otherwise it is the peak of its compute type (`HIPTENSOR_COMPUTE_DESC_*`). Complex
  contractions count 8 real FLOPs per multiply-add and use the real peak of their width.
- `vector_peak_gflops` (same keys, optional) is the compute roof of the elementwise and
  reduction rooflines.
- Without a machine file, the bandwidth of gfx90a, gfx942 and gfx950 is built in (from the
  `arch` of `manifest.json`), and the charts show no compute peak.
- With clock columns in the results and the reference clocks in the machine description,
  each result's ceiling is scaled by the clocks it ran at: the slowest XCD's average engine
  clock over `sclk_peak_mhz`, and the average memory clock over `mclk_max_mhz`.
  `--clock-scale` and `--mclk-scale` set the scales instead, and `--no-clock-scale` keeps
  the published ceilings.

## Tests

```bash
python3 -m pytest tests
```

The tests are host-only and use synthetic results.
