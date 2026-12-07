# Testing And Debugging Guide

This page covers how to run the `rocke` test suites, how to build and validate an instance from scratch, and how to debug common failure modes.

## Repo Layout For Testing

All paths below are relative to the `rocke/platform/` root (with `PYTHONPATH=python`).

```text
tests/test_rocke.py                  # unit suite: IR/lowering/transforms (most no-GPU; ~20 harness/timer tests need a GPU)
tests/run_all.py                      # pre-merge: guard + byte identity + IR validity + arch domain + pytest + ctest
python/rocke/examples/               # Python-owned example generators
../library/builders/gfx950/attention/prefill/parity_unified_attention.py   # attention parity harness (Triton/AITER vs rocKE)
../library/builders/gfx942/attention/prefill/parity_unified_attention.py   # attention parity harness (legacy torch reference)
python/rocke/examples/common/ck_tile_parity.py               # small-op parity harness (numpy reference)
tests/instances/differential/run_diff.py    # C++ vs Python engine byte-identity (cross-engine parity)
tests/CMakeLists.txt                         # stable native-test orchestrator
tests/cmake/*.cmake                          # concern-owned native-test registrations
```

When adding or moving a native C++ test, edit its concern-owned fragment rather
than `tests/CMakeLists.txt`. The ownership rules, same-directory-scope rationale,
and before/after inventory comparison recipe are in
[`tests/README.md`](../../tests/README.md#cmake-registration-ownership).
Installed Python CTest entries remain in `platform/CMakeLists.txt`, which
includes `library/tests/ctest_lists.cmake`; that file owns the installed library
CTest entries.

> The upstream `python/test/test_rocke_examples.py` end-to-end harness and the
> `example/ck_tile/dsl/<N>_*/gen.py` generators are **not** part of rocKE (they
> drive the external composablekernel example tree); use `tests/run_all.py` and
> the example modules under `python/rocke/examples/` instead.

## Environment

Use the Python interpreter from your ROCm development environment:

```text
python
```

The host/pre-merge gates require Python 3.12 and the dependencies from
`requirements.txt`; NumPy is the only hard runtime dependency. LLVM/COMGR-backed
checks need the matching ROCm toolchain; a GPU is optional (how a test that needs
one skips: [`TESTING.md` §5.4](../../../TESTING.md#54-tests-that-do-not-run-normally-one-registry)).
This is the environment for static units, byte identity, emitted-IR validity,
arch-domain checks, and the host parts of `tests/run_all.py`.

On-device numerical and parity sections additionally require ROCm 7.x with
`libamd_comgr` and `libamdhip64` discoverable by the dynamic linker, and a GPU of
the target under test visible to HIP. Print the target HIP launches on:

```bash
PYTHONPATH=python python -c \
  "from rocke.runtime import hip_module as hip; print(hip.get_device_arch(hip.current_device()))"
```

rocKE's tests do not use torch ([`TESTING.md` §6](../../../TESTING.md#6-invariants--contracts)).
The harnesses and demos below that still import torch are legacy uses listed in
`tests/tools/no_torch_allowlist.txt`, which only shrinks; they are not how rocKE
is tested.

## Static Unit Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:../library \
  python tests/test_rocke.py
```

In-process. Tests:

- `TestCoreIR`: IR construction, LLVM lowering text shape, static_for, scf_if, optimize_kernel CSE, pointer attr metadata, s_waitcnt encoding.
- `TestTransforms`: coordinate-transform DAG, conv `(m, k) -> NHWC` offset and validity SSA generation.
- `TestAnalysis`: `analyze_llvm_ir`, `analyze_hsaco`, `parse_isa`, `parse_resources`, `compare_variant_reports`, `summarize_runs`.
- `TestHelpers`: atoms catalog, `WarpGrid`, `CoalescedTileLoader`, `AsyncTileLoader`, `LdsLayout`, `SchedulePolicy`, `SoftwarePipeline`, `make_gemm_manifest`.
- `TestInstances`: end-to-end build smoke for `build_universal_gemm`, `build_implicit_gemm_conv`, `build_direct_conv_4c`, `build_direct_conv_16c`, all attention builders.

Expected runtime: ~2 seconds. The validation pass for this doc tree had `245 tests, OK`.

These tests do not require a GPU. They prove IR builds, LLVM text shape, and helpers' static contracts.

## Byte-identity gate (cross-engine)

The rocKE-native cross-engine test is the byte-identity gate: it builds the C++
engine fresh and proves the C and Python engines emit identical `.ll` for every
kernel family, at every supported LLVM flavor.

```bash
ROCKE_LLVM_FLAVOR=llvm20 python tools/check_byte_identity.py         # llvm20
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py         # llvm22
ROCKE_LLVM_FLAVOR=llvm23 python tools/check_byte_identity.py         # llvm23
```

No GPU is required. For the complete developer pre-merge run (guard, byte
identity, emitted-IR validity, arch-domain warning checks, pytest, and CTest once
native tests are built), use `python tests/run_all.py`. This is not a fast smoke:
its unfiltered CTest phase also includes registered toolchain integration tests.
See [`tests/README.md`](../../tests/README.md#execution-categories) for selector
scope and focused routes. To keep the runner's build, corpus gates, and CTest
while limiting its two pytest passes, repeat `--pytest-target` with paths or node
IDs relative to `tests/`:

```bash
python tests/run_all.py \
  --pytest-target tools/test_run_all.py \
  --pytest-target core/test_arch_domain_lane.py::test_the_corpus_gate_is_green
```

The final line says `RESULT: FOCUSED GREEN`; this is an iteration result, not the
complete pre-merge verdict. Run `python tests/run_all.py` without selectors
before submitting a change. For a seconds-scale inner loop, invoke pytest
itself; use the focused runner when the surrounding gates are relevant.

The example generators that build HSACO + manifest and verify against a
reference live under `python/rocke/examples/` (run them as modules, e.g.
`python -m builders.common.bake_off_implicit_gemm`); see the next
section.

## Manual Build + Verify One Instance

```bash
cd <rocke/platform>

# Build the implicit-GEMM conv example.
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
PYTHONPATH=python:../library python \
    -m builders.common.bake_off_implicit_gemm --output-dir "$OUT_DIR"

# Inspect what was emitted.
ls "$OUT_DIR"
# rocke_ex08_bake_off_implicit_gemm_*.hsaco
# manifest.json
# (and .ir.txt / .ll if write_ir_text / write_llvm_text are on)

# Run + verify.
PYTHONPATH=python python \
    -m rocke.run_manifest "$OUT_DIR"/*.hsaco "$OUT_DIR"/manifest.json --verify
```

The runner prints `verify max_abs_diff=... bad=K/N` and `Perf: <ms>, <TFlops>, <GB/s>`.

## Distribution Demos

```bash
PYTHONPATH=python python \
  python/rocke/examples/common/distribution_reduce_demo.py --M 32 --N 4096

PYTHONPATH=python python \
  python/rocke/examples/common/distribution_2d_add_demo.py --H 64 --W 128
```

These exercise the distribution-driven `load_tile` / `store_tile` path end-to-end (build HSACO + launch + verify). Both demos check against a torch reference: a legacy use on the no-torch allowlist.

## Small-Op Parity

```bash
PYTHONPATH=python python \
  python/rocke/examples/common/ck_tile_parity.py --op all
```

Runs every shipped small-op against a numpy reference with per-op tolerance gates. Exit non-zero if any kernel exceeds its tolerance.

## Attention Parity

The attention parity harnesses live in the library, one per arch, and run as
modules. Both import torch (the gfx950 one for the AITER inputs and Triton
lanes, the gfx942 one for its fp32 reference): legacy uses on the no-torch
allowlist.

```bash
# gfx950: Triton (AITER) vs rocKE
export AITER_PATH=<aiter-checkout>
PYTHONPATH=python:../library \
  python -m \
  builders.gfx950.attention.prefill.parity_unified_attention \
  --attempts 10 --warmup 5 \
  --paths auto,2d,3d \
  --set default \
  --report "${OUT_DIR:-$(mktemp -d)}"/parity.json

# gfx942: rocKE vs an fp32 torch reference (no AITER)
PYTHONPATH=python:../library \
  python -m \
  builders.gfx942.attention.prefill.parity_unified_attention \
  --scenario default
```

The gfx950 harness needs AITER only for the Triton baseline lanes. Set
`AITER_PATH` to that checkout before running it (the harness adds it to
`sys.path`), or pass `--skip-triton` to run only the rocKE lanes. The gfx950
harness:

1. Builds AITER unified-attention inputs (paged KV, GQA).
2. Runs Triton with the matching kernel path.
3. Runs rocKE via `run_unified_attention_torch(..., backend=...)`.
4. Compares both to `ref_paged_attn`, the harness's copy of AITER's reference.
5. Times each lane on a single HIP queue, the same timer for both backends.

The harness writes a JSON report. Use the `--scenario` filter for targeted reruns. See `library/builders/gfx950/attention/README.md` for the canonical 5-run methodology.

## Benchmark + Sweep

Build many configs in parallel and write a sweep manifest with the
programmatic sweep API (`rocke.sweep`):

```python
from pathlib import Path
from rocke.sweep import (
    build_default_dispatcher_set, write_sweep_manifest,
)

out_dir = Path("/tmp/sweep")
records = build_default_dispatcher_set(cache_dir=out_dir, parallel=16)
write_sweep_manifest(
    records, out_dir / "sweep_manifest.json",
    shapes=[(4096, 4096, 4096), (8192, 8192, 8192)],
)
```

Benchmark each with median + spread:

```bash
PYTHONPATH=python python \
  -m rocke.sweep_bench "$OUT_DIR"/sweep_manifest.json \
  --attempts 3 --csv "$OUT_DIR"/results.csv
```

The benchmark driver writes a CSV: one row per `(kernel, shape)` with `name, M, N, K, attempts, median_tflops, min_tflops, max_tflops, spread_pct, correct`. Use `benchmark_manifest(..., attempts=5, discard_first=True, verify_first=True)` for one manifest.

## Inspecting Generated Code

```python
from rocke import (
    IRBuilder, F16, PtrType, compile_kernel,
    analyze_llvm_ir, analyze_hsaco,
)

kernel = build_universal_gemm(spec)
art = compile_kernel(kernel, capture_ir_text=True)

print("MLIR-style IR:")
print(art.ir_text)

print("\nLLVM IR text (first 200 lines):")
print("\n".join(art.llvm_text.splitlines()[:200]))

ir_stats = analyze_llvm_ir(art.llvm_text)
print(ir_stats.as_dict())

from pathlib import Path
out = Path.cwd() / "k.hsaco"
out.write_bytes(art.hsaco)
hsaco_stats = analyze_hsaco(
    str(out),
)
print(hsaco_stats.isa.as_dict())
print(hsaco_stats.resources.as_dict())
```

Inspect `art.llvm_text` for missing intrinsic declarations, wrong types, missing waitcnt, etc. Inspect `hsaco_stats.resources` for VGPR / SGPR / LDS surprises.

## Comparing Two Variants Of A Kernel

```python
from rocke import VariantReport, compare_variant_reports

baseline = VariantReport.from_artifact(art_baseline)
variant  = VariantReport.from_artifact(art_variant)

diff = compare_variant_reports(baseline, variant)
print(diff)
```

Reports MFMA delta, vector store delta, VGPR delta, LDS delta — the runbook-required evidence that a lever moved the intended primitive.

## Debugging Patterns

### "Compiles but wrong output, small max_abs"

- Suspect MFMA lane packing first (especially K-packed atoms).
- Suspect epilogue `lane_to_output` second.
- Suspect missing `s_waitcnt(vmcnt=0)` on async paths third.
- Try the same kernel with `epilogue="default"` to isolate the cshuffle path.

### "Compiles but wrong output, large max_abs"

- Likely structural: wrong tile geometry, wrong descriptor offset, accumulator not zeroed.
- Test on adversarial shapes: prime-ish M/N/K, very small batches, masks that exercise tails.
- Materialize the implicit-GEMM A via `build_img2col` and check it matches a numpy reference.

### "Hangs at launch"

- Almost always a barrier inside divergent control flow, or a missing `s_waitcnt(vmcnt=0)` followed by `b.sync()` on async paths.
- Check `kernel.attrs["max_workgroup_size"]` matches `LaunchConfig.block[0]`.

### "Faults at launch"

- Pointer arg sized wrong: `gemm_args_signature()` is `ptr (8) ptr (8) ptr (8) i32 (4) i32 (4) i32 (4)`. Mismatched pack order fails.
- Stride passed in bytes vs elements (or vice versa).
- Pointer not aligned to declared `align=N`.
- To get the *authoring line* that emitted the faulting instruction, plus the
  workgroup and lane, run it under rocgdb — see
  [`debugging_rocgdb.md`](./debugging_rocgdb.md). Turn on
  `set amdgpu precise-memory on` first or the reported location is wrong.

### "Slow but correct"

- Run `analyze_llvm_ir(art.llvm_text)` and confirm the intended MFMA shape / vector store / async LDS load appears.
- Run `analyze_hsaco(...)` and check VGPR / SGPR / LDS.
- Benchmark with `benchmark_manifest(..., attempts=5)` and check `spread_pct` — high spread means cold cache or scheduler instability, not a permanent regression.
- Compare against the empirical results in `runbook_compliance.md` if the kernel is one of the bake-offs.

### "Async kernel only fails under benchmark pressure"

- Missing `s_waitcnt(vmcnt=0)` between issue and consume.
- Workspace tensor reused across iterations without a `Runtime.wait_stream` between.
- `KernelLauncher` constructed with stale signature.

## CI-Style Smoke

A two-minute smoke for a clean clone:

```bash
cd <rocke/platform>
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=python:../library
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"

python tests/test_rocke.py                             # unit (most no-GPU; ~20 need a GPU)
python -m builders.common.bake_off_implicit_gemm \
    --output-dir "$OUT_DIR"
python -m rocke.run_manifest \
    "$OUT_DIR"/*.hsaco "$OUT_DIR"/manifest.json --verify
python python/rocke/examples/common/ck_tile_parity.py --op elementwise
```

If all four pass, the build, COMGR, HIP module, launcher, manifest, and at least one production instance work end-to-end.
