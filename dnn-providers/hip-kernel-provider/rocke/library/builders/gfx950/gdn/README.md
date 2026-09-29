# GDN Host Tools: Driver, Benchmark, and Tuning

This directory contains the host-side tools for the gfx950 GDN kernels. Most of
the page is about **decode**, whose emitter lives at
[`library/kernels/gfx950/gdn_decode.py`](../../../kernels/gfx950/gdn_decode.py).

**Prefill** is driven from
[`library/builders/gfx950/kda/gdn_prefill.py`](../../kda/gdn_prefill.py) and runs
the shared KDA chunkwise kernels in `gate_kind="gdn"` mode, so its tools live in
the `kda/` directory rather than here. Its commands are in [Prefill](#prefill)
below.

Start with [`ALGORITHM.md`](ALGORITHM.md) if you want to understand the equations
and GPU thread mapping. Use this page when you want to run, check, benchmark, or
retune the kernel.

## Contents

- [Files](#files)
- [Environment](#environment)
- [Check correctness](#check-correctness)
- [Benchmark registered candidates](#benchmark-registered-candidates)
- [Measure candidate tiles](#measure-candidate-tiles)
- [Run tests](#run-tests)
- [Prefill](#prefill)
- [Understand the output](#understand-the-output)
- [Exit codes](#exit-codes)
- [Common failures](#common-failures)

## Files

| File | Purpose |
|---|---|
| [`gdn_decode.py`](gdn_decode.py) | Compile a spec, build inputs, launch the kernel, compare with the fp32 reference, and optionally time it |
| [`tune.py`](tune.py) | Measure all legal registry candidates and report the fastest correct tiles |
| [`ALGORITHM.md`](ALGORITHM.md) | Explain the gated delta rule and GPU mapping |
| [`library/benchmarks/gfx950/gdn/benchmark_gdn_decode.py`](../../../benchmarks/gfx950/gdn/benchmark_gdn_decode.py) | Benchmark every legal registry candidate and the static production selection |
| [`library/dispatch/gdn/gfx950.py`](../../../dispatch/gdn/gfx950.py) | Declare the configured gfx950 candidate space and static default |
| [`library/tests/dispatch/gdn/test_gfx950_registry.py`](../../../tests/dispatch/gdn/test_gfx950_registry.py) | CPU registry count, identity, legality, and selection coverage |
| [`library/tests/test_gdn_decode_prepare.py`](../../../tests/test_gdn_decode_prepare.py) | Host-side input validation: shapes, dtypes, contiguity, pool-index range |
| [`library/tests/test_gdn_decode_gfx950_numeric.py`](../../../tests/test_gdn_decode_gfx950_numeric.py) | On-device output and state correctness |
| [`library/tests/test_gdn_decode_golden.py`](../../../tests/test_gdn_decode_golden.py) | Detect unexpected LLVM-IR changes |
| [`library/builders/gfx950/kda/gdn_prefill.py`](../../kda/gdn_prefill.py) | Drive chunkwise prefill (the KDA chunkwise kernels in `gate_kind="gdn"` mode) and hold its fp64 oracle |
| [`library/benchmarks/gfx950/gdn/sweep_prefill_value_splits.py`](../../../benchmarks/gfx950/gdn/sweep_prefill_value_splits.py) | Sweep `value_splits` for prefill at a given `batch_heads` |
| [`library/tests/dispatch/gdn/test_gfx950_prefill_wiring.py`](../../../tests/dispatch/gdn/test_gfx950_prefill_wiring.py) | Prefill dispatch: candidate selection, the two-launch guard, launch geometry |
| [`library/tests/test_gdn_prefill_decay_guard.py`](../../../tests/test_gdn_prefill_decay_guard.py) | Pin the supported envelope of the unbounded GDN decay gate |
| [`library/tests/test_kda_gdn_gfx950_numeric.py`](../../../tests/test_kda_gdn_gfx950_numeric.py) | On-device prefill correctness in `gate_kind="gdn"` mode |

## Environment

Run from `dnn-providers/hip-kernel-provider/rocke` with both the library and the
platform Python package on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/library:$PWD/platform/python${PYTHONPATH:+:$PYTHONPATH}"
```

The driver, benchmark, tuning sweep, and numeric tests require:

- ROCm torch with a visible gfx950 GPU;
- a working ROCm comgr library for compiling the emitted LLVM IR;
- the rocKE Python package from `platform/python`.

The spec, dispatch, and golden tests do not need a GPU. The golden test lowers
to LLVM IR but does not invoke comgr.

## Check correctness

Run the default warp-tiled path across several batch sizes:

```bash
python3 library/builders/gfx950/gdn/gdn_decode.py \
  --batches 1,16,64,256
```

Example output shape:

```text
kernel: <compiled kernel name>  block=<threads per workgroup>
B=1     grid=<workgroups> out_err=<error> state_err=<error> OK
B=16    grid=<workgroups> out_err=<error> state_err=<error> OK
worst=<largest error> tol=1.0e-02
```

The driver checks **two results**:

- `out_err`: maximum absolute error in this token's output;
- `state_err`: maximum absolute error in the updated recurrent state.

Both must stay below `TOL`. Checking only `out` is insufficient because a bad
state write may not affect the visible output until the next decode step.

Check the simple one-thread-per-row reference body:

```bash
python3 library/builders/gfx950/gdn/gdn_decode.py \
  --batches 1,16 --variant simple
```

Also report wall time from the driver:

```bash
python3 library/builders/gfx950/gdn/gdn_decode.py \
  --batches 1,16 --bench
```

`--no-check` skips the fp32 reference and should be used only for focused
measurement after correctness has already been established.

## Benchmark registered candidates

All evidence commands below use module invocation from
`dnn-providers/hip-kernel-provider/rocke`. They fail closed when a required
shared helper variable is unset or when an observed value differs from its
expected pin.

Set the shared paths and expected versions for the evidence run:

```bash
export IMAGE_PATH=<container-image>
export IMAGE_PROVENANCE_JSON="$EVIDENCE_ROOT/image-provenance.json"
export EVIDENCE_ROOT=<shared-evidence-directory>
export OFFLINE_WHEEL_DIR=<offline-wheel-directory>
export ROCKE_COMGR_LIB=<comgr-library>
export PYTEST_TARGET=<node-local-pytest-directory>
export EXPECTED_HIP_VERSION=<hip-version>
export EXPECTED_PYTHON_VERSION=<python-version>
export EXPECTED_GPU_ARCH=<gpu-architecture>
export EXPECTED_GPU_DEVICE=<gpu-device-name>
export AICK2294_APPROVED_IMPLEMENTATION_REVISION=<40-hex>
```

Image provenance is optional. When the run pins an image, create the provenance
record on the host where `$IMAGE_PATH` is visible:

```bash
sha256sum "$IMAGE_PATH" > "$EVIDENCE_ROOT/image.sha256"
IMAGE_PATH="$IMAGE_PATH" IMAGE_PROVENANCE_JSON="$IMAGE_PROVENANCE_JSON" \
python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

image = Path(os.environ["IMAGE_PATH"])
sha = Path(os.environ["EVIDENCE_ROOT"], "image.sha256").read_text().split()[0]
Path(os.environ["IMAGE_PROVENANCE_JSON"]).write_text(json.dumps({
    "image_path": str(image),
    "image_filename": image.name,
    "sha256": sha,
    "host_command": f"sha256sum {image}",
    "timestamp": datetime.now(timezone.utc).isoformat(),
}) + "\n")
PY
```

Inside the container, produce the environment manifest with every expected pin,
the approved source revision and repository root, offline wheels, and the
node-local pytest target. Omit `--expected-image` and `--image-provenance`
together only when image provenance is not part of the evidence:

```bash
python3 -m benchmarks.gfx950.gdn.preflight_gdn_environment \
  --expected-image $IMAGE_PATH \
  --image-provenance $IMAGE_PROVENANCE_JSON \
  --expected-hip $EXPECTED_HIP_VERSION \
  --expected-python $EXPECTED_PYTHON_VERSION \
  --expected-comgr $ROCKE_COMGR_LIB \
  --expected-arch $EXPECTED_GPU_ARCH \
  --expected-device $EXPECTED_GPU_DEVICE \
  --expected-source-revision "$AICK2294_APPROVED_IMPLEMENTATION_REVISION" \
  --source-root "$PWD" \
  --offline-wheel-dir "$OFFLINE_WHEEL_DIR" \
  --pytest-target "$PYTEST_TARGET" \
  --output "$EVIDENCE_ROOT/environment.json"
export GDN_ENVIRONMENT_JSON="$EVIDENCE_ROOT/environment.json"
```

Keep both exports in the same shell before any evidence consumer:

```bash
export AICK2294_APPROVED_IMPLEMENTATION_REVISION=<40-hex>
export GDN_ENVIRONMENT_JSON="$EVIDENCE_ROOT/environment.json"
```

Validate that manifest, capture the frozen baseline, and run the benchmark:

```bash
python3 -m benchmarks.gfx950.gdn.preflight_gdn_environment \
  --validate "$GDN_ENVIRONMENT_JSON" \
  --expected-source-revision "$AICK2294_APPROVED_IMPLEMENTATION_REVISION" &&
python3 -m benchmarks.gfx950.gdn.capture_gdn_decode_baseline \
  --source-revision 260616e02ab8fc3d89b5cbd9e363a7f04641af29 \
  --batches 1,16,64,256 \
  --output-manifest "$EVIDENCE_ROOT/prechange-auto.json" \
  --output-code-dir "$EVIDENCE_ROOT/prechange-code" &&
python3 -m benchmarks.gfx950.gdn.benchmark_gdn_decode \
  --batches 1,16,64,256 --seed 2294 \
  --warmup-replays 10 --launches-per-graph 64 --rounds 12 --runs 5 \
  --baseline-manifest "$EVIDENCE_ROOT/prechange-auto.json" \
  --output-dir "$EVIDENCE_ROOT/benchmark"
```

Each row includes the stable `spec_id`
`nw<num_warps>_wtk<warp_threads_k>_bpv<blocks_per_v_dim>`. The benchmark does
not keep a second Cartesian tile list.

## Measure candidate tiles

`tune.py` consumes the same registry results as the benchmark:

```bash
python3 library/builders/gfx950/gdn/tune.py
```

Measure selected batches or print fewer rows:

```bash
python3 library/builders/gfx950/gdn/tune.py \
  --batches 1,16 --top 5
```

The measurement:

1. obtains legal candidates from `dispatch_gdn_decode_all`;
2. computes the FP32 reference once per batch;
3. rejects numerically incorrect candidates;
4. graph-times the remaining candidates and prints them fastest first.

Production `auto` always prefers tile `(2,16,8)` when that tile is legal. It
does not change with batch or timing. Measurements are report-only.

## Run tests

CPU-only coverage:

```bash
python3 -m benchmarks.gfx950.gdn.preflight_gdn_environment \
  --validate "$GDN_ENVIRONMENT_JSON" \
  --expected-source-revision "$AICK2294_APPROVED_IMPLEMENTATION_REVISION" &&
python3 -m pytest \
  library/tests/test_gdn_decode_spec.py \
  library/tests/test_gdn_decode_golden.py \
  library/tests/dispatch/gdn/test_gfx950_wiring.py \
  library/tests/dispatch/gdn/test_gfx950_registry.py \
  -m "not gpu"
```

On-device numeric coverage uses the same validation prefix:

```bash
python3 -m benchmarks.gfx950.gdn.preflight_gdn_environment \
  --validate "$GDN_ENVIRONMENT_JSON" \
  --expected-source-revision "$AICK2294_APPROVED_IMPLEMENTATION_REVISION" &&
python3 -m pytest library/tests/test_gdn_decode_gfx950_numeric.py -m gpu
```

Golden fixtures are not campaign IR evidence. Campaign runs preserve and
compare immutable corpora with `--write-ir-dir`, `--write-manifest`,
`--compare-ir-dir`, and `--compare-manifest` after the same environment
validation prefix. Do not use `--write` to re-bless an unexplained difference.

The project-level check entry point is:

```bash
python3 tools/run_checks.py
```

## Prefill

Prefill is the KDA chunkwise pair in GDN gate mode; the driver and its fp64
oracle are in `kda/`, not this directory.

Check correctness against the oracle:

```bash
python3 library/builders/gfx950/kda/gdn_prefill.py
```

Sweep `value_splits` for a given `batch_heads` band:

```bash
python3 library/benchmarks/gfx950/gdn/sweep_prefill_value_splits.py
```

Tests:

```bash
python3 -m pytest \
  library/tests/dispatch/gdn/test_gfx950_prefill_wiring.py \
  library/tests/test_gdn_prefill_decay_guard.py \
  library/tests/test_kda_chunkwise_spec.py
```

On-device numeric coverage (needs a gfx950 GPU):

```bash
python3 -m pytest library/tests/test_kda_gdn_gfx950_numeric.py
```

## Understand the output

For the warp-tiled path:

```text
grid = batch * num_v_heads * blocks_per_v_dim
```

For the simple reference path, there is no V split:

```text
grid = batch * num_v_heads
```

Production auto always uses `blocks_per_v_dim=8`; batch changes the number of
launched `(sequence, value_head, v_split)` workgroups, not the selected tile.

`out_err` and `state_err` are maximum absolute errors against the fp32 reference.
In the current coverage, state error is larger than output error. Both remain
separate because state becomes an input to the next decode step; a correct
current output cannot prove that the next step will read correct state.

## Exit codes

Exit codes differ slightly by command:

| Command | `0` | `1` | `2` |
|---|---|---|---|
| `gdn_decode.py` | all requested checks passed, or checks were disabled | at least one checked batch exceeded tolerance | no GPU visible or the fixed spec was rejected |
| `benchmark_gdn_decode.py` | complete correctness/timing and every production verdict passed | correctness, completeness, noise, or regression failure | no GPU visible |
| `tune.py` | all 54 admitted candidates were correct and timed | any admitted candidate failed or was not timed | no GPU visible |

Scripts and CI should check the exit code instead of relying on printed text.

## Common failures

### `no HIP device visible`

The script cannot see a ROCm GPU. Check the job's GPU allocation and
`ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.

### `invalid gdn_decode spec`

The requested dimensions or tiling violate a validator rule. The error message
names the rejected rule. Do not bypass the validator; change the shape or tile.

### Graph capture is unavailable

The contract benchmark fails. Eager timing is only a diagnostic and cannot
replace the required HIP-graph measurement.

### Golden test reports IR drift

First decide whether the generated code was meant to change. If not, find the
emitter change that caused the drift. If yes, review the new IR and numeric
results, then regenerate with `--write` in the same change.

### Correct output but wrong state

Treat this as a failure. The next decode step reads that state, so checking the
visible output alone is not enough.
