# hipBLASLt scripts

For full build prerequisites and installation, see the [project README](../README.md) and [Building and installing hipBLASLt](../docs/install/building-installing-hipblaslt.rst).

## run_tensile_logic_check.py

Runs **TensileLogic --check-all** on the library logic YAMLs (same check as the pre-build gate). This file is cross-platform (Windows and Unix).

### How to run

From the **hipblaslt project root** (where `library/` and `tensilelite/` live):

```bash
python scripts/run_tensile_logic_check.py
```

**Windows**: `python scripts\run_tensile_logic_check.py` (or use `py` if you have the launcher).

That’s it. Use whatever type of Python you have (system, store, or a venv). If that Python is missing dependencies (e.g. joblib) and the project has a **`.venv`** in the repo root, the script will re-run itself with `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Unix), so you don’t have to remember to activate.

### One-time setup

1. **Build once** so rocisa is present under `build/tensilelite/rocisa/` (nanobind `_rocisa` next to the `rocisa` package) or the legacy `build/tensilelite/rocisa/lib` layout.
2. **Python deps** – either:
   - Use the project **.venv**: `python -m venv .venv` then `.venv\Scripts\pip install -r tensilelite/requirements.txt` (Windows) or `.venv/bin/pip install -r tensilelite/requirements.txt` (Unix), or  
   - Install into your current Python: `pip install -r tensilelite/requirements.txt`.

### Optional: check a single directory

```bash
python scripts/run_tensile_logic_check.py library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi33/GridBased
```

### Known-bugs list (ROCM-7144 / validation exceptions)

This script and the CMake pre-build gate explicitly enable TensileLogic's bundled known-bugs list, loaded through package resources, so specific `(logic file path, solution_name)` pairs are skipped. `solution_name` is a solution's `SolutionNameMin`, a content-derived name that stays stable when the library is re-tuned (the positional `SolutionIndex` is not stable, so it is no longer used as the key). Paths in the `known_bugs.yaml` are relative to the library logic root (`library/`), with optional `#` comments and an optional `ticket:` field for Jira keys. Override the list by passing your own `--known-bugs` file; pass an empty YAML file to disable all bundled entries. A direct `TensileLogic --check-all` invocation applies no known-bug skips unless it is given `--known-bugs FILE` or `--use-bundled-known-bugs`.

Documented known bugs are still re-validated on every run instead of being blindly skipped. If a listed solution **now passes** validation (the underlying bug was fixed), the run prints a `Stale known-bugs` warning naming the entry to remove. Pass **`--strict-known-bugs`** to make the run exit non-zero on any stale entry; use that in CI or in the PR that lands the fix, so the fixing PR also removes the listing.

### In CI

`Component CI: hipBLASLt Logic Corpus` ([`component-ci-logic-corpus.yml`](../../../.github/workflows/component-ci-logic-corpus.yml)) runs this script with `--strict-known-bugs` on every pull request that touches the library logic, `known_bugs.yaml` or the other `TensileLogic` sources, the code outside `logic/` that they decide with (the `hipblaslt_logic_corpus` paths in [`component_ci.py`](../../../.github/scripts/component_ci.py)), or this script. A failure blocks the merge through the required `Component CI Summary`. The lane also runs daily on `develop` over the whole tree; that run gates no merge. It runs through `tox -e logic-corpus` in `tensilelite/`, which pip-installs rocisa instead of building hipBLASLt; the script accepts an installed rocisa when no build tree is present.

On a pull request the lane passes `--changed-files=FILE`, the paths the pull request changed, one per line. The script then checks only the architectures that the changed logic YAMLs declare, which keeps the lane to minutes; the whole tree takes about half an hour on four workers. A change to the `TensileLogic` validators, the code they decide with, `known_bugs.yaml`, the YAML loader or this script can affect every architecture, so it checks the whole tree, as does an empty value (`--changed-files=`), which is what a manual or daily run of the workflow uses. A change list with none of those in it checks nothing.

### Exit code

- **0** – All solutions passed (Reject = 0).
- **1** – One or more failed; errors are printed.

The full tree (~2246 files) can take several minutes, so passing a subdirectory is useful for quick checks. To tune parallelism: `python scripts/run_tensile_logic_check.py -j 16` (default is 48 workers, capped by CPU count).

### run_tensile_logic_check.sh (Unix only)

Thin wrapper that runs the script with `.venv/bin/python`, if it's present, and with `python3` otherwise. Use the `.py` script directly on Windows.

## compare_mx_a32x32.py

Compares, on identical inputs, the gfx950 fp8 (E4M3) MX GEMM with the 1x32 A scale mode (`HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT`, A scales replicated over 32 rows and pre-swizzled) against the 32x32 A scale mode (`HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT`, `ceil(M/32) x Kbp` scales with the K blocks of every 8-byte group interleaved as `S0,S4,S1,S5,S2,S6,S3,S7` (byte `2*(kb%4) + (kb%8)/4` of its group), `Kbp = roundUp(ceil(K/32), 8)`). B always uses the 1x32 mode. It reports bitwise equality of D, the selected kernels (for information), timings and the error of both runs against a numpy fp32 reference. It uses ctypes against the build tree's `libhipblaslt.so`, needs only numpy, and needs a gfx950 GPU.

```bash
python3 scripts/compare_mx_a32x32.py                              # default sizes
python3 scripts/compare_mx_a32x32.py --sizes 96x256x288,33x64x256 # chosen sizes
python3 scripts/compare_mx_a32x32.py --self-test                  # no GPU; layouts, golden tables, verdict logic
```

Override the libraries with `--hipblaslt-lib`/`HIPBLASLT_LIB` and `--hip-lib`/`HIP_LIB`. M may be any value of at least 1 (the last 32-row group may be partial); K must be a multiple of 32 (for example K=100 finds no algorithm, which fails that size).

- **Verdict.** Each size, and the run, is `PASS` (exit 0), `FAIL` (exit 1) or `UNVERIFIED` (exit 2); the run is `FAIL` if any size fails, else `UNVERIFIED` if any size is unverified. The reference runs for every size within `--ref-max-flops` (default 1e11 flops, 2*M*N*K; 0 skips it), so there is no flag to request it. A size `FAIL`s when a run raises an error, when D of either run is all zero or not finite, when the reference error is above `--tolerance` (default 1e-2 of the largest reference value), or when D is not bitwise equal although both modes selected the same kernel. A size is `UNVERIFIED` when nothing failed but the reference was skipped and the kernels differ (or a name is unavailable): the summation order may then legitimately differ, so the bitwise comparison proves nothing. Otherwise it `PASS`es, on the reference or on the same kernel with a bitwise equal D; a different kernel with a bitwise mismatch passes on the reference. The kernel names are informational only. The `--check-ref` flag was removed.
- **Timing** mirrors `hipblaslt-bench --rotating 512`: one hipEvent pair brackets `--batch` (default 20) back-to-back launches and the time per launch is reported. The launches cycle through independent buffer sets (A, B, D and the scales) with a total footprint of `--rotating-mb` (default 512, 0 for one set, at most 512 sets), so the data caches (L2 and MALL) are missed; the sets are carved from one device allocation that is reused across sizes. The bench's `--flush` only flushes the instruction cache. The workspace limit (128 MB) and the single requested heuristic result match the bench defaults, so the selected kernels match the bench's. The order is before, after, after, before; the table shows the median and minimum per launch. D is compared on set 0; the other sets are copies. **Small sizes are bound by the host cost of issuing a launch** (the ctypes call and the hipBLASLt dispatch, roughly 5 to 8 us per launch), not by the kernel, so the times and TFLOPS of sizes below roughly 20 us per launch say little about the kernels; compare the large sizes. The script does not use hipGraph, to stay a plain ctypes script.
- **Kernel names** come from `hipblaslt_ext::getKernelNameFromAlgo` through ctypes (the C API has no such query), reading the returned `std::string` with the x86-64 calling convention. The lookup is best effort: a missing symbol, another architecture, an implausible string or `--no-kernel-names` give the name `unavailable`, which only matters to the verdict as described above.
- **`--self-test`** needs no GPU or compiler. It checks the 1020 interleave against its documented byte order, the 1001 swizzle as a size-correct permutation, both scale buffer sizes against the literal cases of `clients/tests/src/scale_buffer_size_gtest.cpp`, two golden tables (the swizzled position of K blocks 0 to 23, and the packed bytes for M=33, K=416) that `HostUnitMXA32x32.smoke_GoldenSwizzleMatchesThePythonScript` in `clients/tests/unit/mxdatagen_a32x32_gtest.cpp` pins to the C++ `mxScale32x32SwizzledKb`, and every verdict path (different kernels with the reference skipped, all-zero and NaN D, a bitwise mismatch with the same kernel, a reference error beyond the tolerance, a run error). The 1001 byte order itself is checked by the GPU run.
