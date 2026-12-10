# hipBLASLt Python bindings

Low-level Python bindings for the hipBLASLt GEMM API, built with [nanobind](https://github.com/wjakob/nanobind).

The bindings are a development and testing tool for hipBLASLt and its consumers, not a ROCm deliverable. They're opt-in and source-build only: you build them from a rocm-libraries checkout against an installed ROCm, and hipBLASLt's own build never builds or installs them.

## Enums

`hipblaslt._core` binds every public enum as a Python `IntEnum`, with the C prefix dropped: `HIPBLASLT_EPILOGUE_RELU` is `Epilogue.RELU`, `HIP_R_16F` is `DataType.R_16F`, and `hipblaslt_ext::GemmType::HIPBLASLT_GEMM` is `GemmType.GEMM`. The few values left out on purpose, sentinels and values the header marks "Not supported yet", are listed with a reason in `src/hipblaslt/_coverage.py`.

## Building

You need CMake 3.25 or later and Ninja, plus a ROCm install with hipBLASLt's development files.

```bash
pip install cmake ninja
```

Point `ROCM_PATH` at the ROCm to build against, then install into the active Python environment:

```bash
# A ROCm install, for example /opt/rocm:
ROCM_PATH=/opt/rocm pip install projects/hipblaslt/python

# TheRock's rocm-sdk wheels (rocm[libraries,devel]):
ROCM_PATH="$(rocm-sdk path --root)" pip install projects/hipblaslt/python
```

On Windows, hipBLASLt's headers need clang, so build with ROCm's `amdclang++` and Ninja from a Visual Studio developer prompt:

```bat
for /f "delims=" %i in ('rocm-sdk path --root') do set ROCM_PATH=%i
set CXX=%ROCM_PATH%\lib\llvm\bin\amdclang++.exe
set CC=%ROCM_PATH%\lib\llvm\bin\amdclang.exe
set CMAKE_GENERATOR=Ninja
pip install projects\hipblaslt\python
```

To build hipBLASLt and the bindings together, use `invoke build --python` from `projects/hipblaslt`. It installs the bindings into the Python environment that runs `invoke`.

## Handles and descriptors

`Handle`, `MatmulDesc`, `MatrixLayout` and `Preference` wrap hipBLASLt's objects and release them when Python drops them. `Handle()` needs a visible HIP device and raises `HipblasLtError` without one; descriptors work without a GPU.

Every descriptor attribute goes through one call, `set_attribute(attr, value)`, and comes back through `get_attribute(attr)`:

```python
from hipblaslt import _core as hb

desc = hb.MatmulDesc(hb.ComputeType.COMPUTE_32F, hb.DataType.R_32F)
desc.set_attribute(hb.MatmulDescAttr.TRANSA, hb.Operation.T)
desc.set_attribute(hb.MatmulDescAttr.EPILOGUE, hb.Epilogue.RELU)
assert desc.get_attribute(hb.MatmulDescAttr.EPILOGUE) is hb.Epilogue.RELU
```

The bindings know each attribute's C storage type, and its enum if it has one, and write exactly that many bytes. A value that doesn't fit, or isn't a member of the attribute's enum, raises `ValueError` or `TypeError` before hipBLASLt sees it. That matters because hipBLASLt itself accepts most wrong values without complaint.

## Device memory

`DeviceArray` holds one hipBLASLt data type on the device. `hipblaslt.from_numpy()` copies a C-contiguous NumPy or `ml_dtypes` array to it, and `to_numpy()` copies it back. Every copy checks the host array's type and shape, and a strided array is refused rather than copied silently.

```python
import ml_dtypes
import numpy as np
import hipblaslt

host = np.arange(6, dtype=np.float32).reshape(2, 3)
dev = hipblaslt.from_numpy(host)  # a DataType.R_32F DeviceArray of shape (2, 3)
np.testing.assert_array_equal(dev.to_numpy(), host)
dev.copy_from_host(host * 2)  # reuses the device buffer
bf16 = hipblaslt.from_numpy(host.astype(ml_dtypes.bfloat16))
with bf16:
    pass  # freed on exit; free() does the same
```

`DeviceArray.empty(shape, dtype)` allocates an uninitialized one, for outputs and workspaces.

## Multiplying matrices

`hipblaslt.gemm(a, b)` returns `a @ b` for float32, float16, bfloat16 or float64 arrays, using the heuristic's top pick. To choose the solution yourself, ask the heuristic for its ranked candidates and run one:

```python
import numpy as np
import hipblaslt
from hipblaslt import _core as hb

m, n, k = 64, 48, 32
a = np.random.default_rng(0).uniform(-1, 1, (m, k)).astype(np.float32)
b = np.random.default_rng(1).uniform(-1, 1, (k, n)).astype(np.float32)

# hipBLASLt is column-major: the row-major array a is the column-major matrix a^T, so
# computing d^T = b^T @ a^T writes d in row-major.
t = hb.DataType.R_32F
lb, la, ld = hb.MatrixLayout(t, n, k, n), hb.MatrixLayout(t, k, m, k), hb.MatrixLayout(t, n, m, n)
desc = hb.MatmulDesc(hb.ComputeType.COMPUTE_32F, t)
pref = hb.Preference()
pref.set_attribute(hb.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)

with hb.Handle() as handle:
    results = hb.heuristic(handle, desc, lb, la, ld, ld, pref, max_results=8)
    pick = results[2]  # the heuristic's third choice, pinned
    workspace = hb.DeviceArray.empty([pick.workspace_size], hb.DataType.R_8I) if pick.workspace_size else None
    d = hb.DeviceArray.empty([m, n], t)
    hb.matmul(handle, desc, 1.0, hipblaslt.from_numpy(b), lb, hipblaslt.from_numpy(a), la,
              0.0, d, ld, d, ld, pick, workspace)
    np.testing.assert_allclose(d.to_numpy(), a @ b, rtol=1e-5, atol=1e-5)
```

`matmul()` passes alpha and beta in the descriptor's scale type (`float`, `double` or `int32`), and refuses a descriptor whose scale type isn't the one its compute type reads them as. It refuses a workspace smaller than the solution needs, and checks that each operand matches its layout's type and is big enough for it. Pointer attributes, such as the bias pointer, aren't checked. `Algo.heuristic_rank` is the solution's position in the heuristic's results, not hipBLASLt's catalog index.

## Every solution, and finding one again

The heuristic offers a short list. `hipblaslt.all_algos_for()` lists every solution hipBLASLt has for the problem type, and `hipblaslt._core.ext` has the underlying calls one-for-one. `ext.matmul_is_algo_supported()` says whether a solution fits a problem and what workspace it needs, and `matmul()` checks the same thing before it runs one. Save a solution by its `solution_uid`, not its `solution_index`: the index is a position in the library's catalog and moves when kernels are retuned.

```python
import numpy as np
import hipblaslt
from hipblaslt import _core as hb

m, n, k = 256, 256, 256
a = np.random.default_rng(0).uniform(-1, 1, (m, k)).astype(np.float16)
b = np.random.default_rng(1).uniform(-1, 1, (k, n)).astype(np.float16)
t = hb.DataType.R_16F
lb, la, ld = hb.MatrixLayout(t, n, k, n), hb.MatrixLayout(t, k, m, k), hb.MatrixLayout(t, n, m, n)
desc = hb.MatmulDesc(hb.ComputeType.COMPUTE_32F, hb.DataType.R_32F)
pref = hb.Preference()
pref.set_attribute(hb.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)

with hb.Handle() as handle:
    offered = {r.algo.solution_index for r in hb.heuristic(handle, desc, lb, la, ld, ld, pref)}
    listed = hipblaslt.all_algos_for(handle, desc, lb, la, ld, ld)
    for pick in listed:
        if pick.algo.solution_index in offered:
            continue
        workspace = hb.ext.matmul_is_algo_supported(handle, desc, 1.0, lb, la, 0.0, ld, ld, pick.algo)
        if workspace is not None:
            break
    print(len(listed), "solutions; running", pick.algo)

    saved = hipblaslt.format_uid(pick.algo.solution_uid)  # for example "0uR2wCMAxx2r"
    again = hipblaslt.find_algo_by_uid(handle, saved, desc, lb, la, ld, ld)
    ws = again.algo.checked_workspace
    d = hb.DeviceArray.empty([m, n], t)
    hb.matmul(handle, desc, 1.0, hipblaslt.from_numpy(b), lb, hipblaslt.from_numpy(a), la, 0.0,
              d, ld, d, ld, again, hb.DeviceArray.empty([ws], hb.DataType.R_8I) if ws else None)
    np.testing.assert_allclose(d.to_numpy(), a.astype(np.float32) @ b, rtol=2e-2, atol=2e-2)
```

`matmul()` refuses a solution that doesn't support its problem, and holds it to the workspace hipBLASLt reports for that problem. A kernel registered at runtime has no UID (its `solution_uid` is 0), so it can't be found this way; register it again to use it.

## Which libhipblaslt gets loaded

`import hipblaslt` picks one library and loads it by full path before anything else, in this order:

1. `HIPBLASLT_PY_LIBRARY`, a full path to `libhipblaslt.so.1` or `libhipblaslt.dll`;
2. TheRock's rocm-sdk wheels, if they're installed;
3. the hipBLASLt the bindings were built against;
4. `$ROCM_PATH`, then `$ROCM_HOME`, if that one is gone.

It warns (`HipblasLtLoadWarning`) when it doesn't end up on the hipBLASLt the bindings were built against and `HIPBLASLT_PY_LIBRARY` isn't set.

If torch (or anything else) already loaded hipBLASLt, the bindings use that copy instead. The import raises `HipblasLtLoadError` when `HIPBLASLT_PY_LIBRARY` can't take effect because a different hipBLASLt is already loaded, or when hipBLASLt's companion libraries come from another build. The first `Handle()` in a process warns (`HipblasLtLoadWarning`) when the loaded hipBLASLt isn't the build the bindings were compiled against. The check needs a handle, so it doesn't run at import.

## Testing

```bash
pip install pytest
pytest projects/hipblaslt/python/tests
```

Tests marked `gpu` skip when no device is visible. Set `HIPBLASLT_PY_REQUIRE_GPU=1` to make them fail instead, as the GPU CI lanes do.

Component CI runs these tests through [`scripts/ci_lane.sh`](scripts/ci_lane.sh), which installs a pinned TheRock nightly into a fresh venv, builds the bindings and runs pytest. CI runs those as separate steps; with no step named, the script runs them all, so it works the same way locally:

```bash
HIPBLASLT_PY_ROCM_VERSION=10.4.0a20261207 HIPBLASLT_PY_DEVICE=gfx942 \
  bash projects/hipblaslt/python/scripts/ci_lane.sh
```

The gfx950 lane runs when a PR has the `ci:run-gfx950` label, and on a manual Component CI run. See [TESTING.md](../TESTING.md#supported-configurations) for every lane.

## Design

The decisions behind the bindings, and why, are in [`DESIGN.md`](DESIGN.md).
