# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""OCP fp8 GEMMs (float8_e4m3fn and float8_e5m2) through heuristic() and matmul().

hipBLASLt has OCP fp8 kernels on gfx950 and gfx1250 (MI455), and none on most other GPUs, where
these tests skip. On a gfx950 or gfx1250 lane (HIPBLASLT_PY_DEVICE) the core case must find a
solution, so the tests can't pass by skipping there.
"""

import os
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

import hipblaslt
from test_matmul import _assert_within_bound

c = hipblaslt._core
T = c.DataType

pytestmark = pytest.mark.gpu

_OCP_FP8_DEVICES = {"gfx950", "gfx1250"}
_DEVICE = os.environ.get("HIPBLASLT_PY_DEVICE", "")

_FP8 = {
    T.R_8F_E4M3: ml_dtypes.float8_e4m3fn,
    T.R_8F_E5M2: ml_dtypes.float8_e5m2,
}
_OUT = {T.R_16BF: ml_dtypes.bfloat16, T.R_32F: np.float32}


@pytest.fixture
def handle():
    with c.Handle() as h:
        yield h


def _heuristic(handle, desc, la, lb, ld, required):
    pref = c.Preference()
    pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
    try:
        results = c.heuristic(handle, desc, la, lb, ld, ld, pref, 8)
    except hipblaslt.HipblasLtError as e:
        results, why = [], str(e)
    else:
        why = "no solutions"
    if not results:
        if required and _DEVICE in _OCP_FP8_DEVICES:
            pytest.fail(
                f"{_DEVICE} has OCP fp8 kernels, but the heuristic found none: {why}"
            )
        pytest.skip(
            f"hipBLASLt offers no OCP fp8 solution for this problem here ({why})"
        )
    return results


def _run_fp8(handle, ta, tb, td, scales=None, alpha=1.0, m=128, n=96, k=256, seed=0):
    """D = alpha * scale_a * scale_b * A^T @ B, with A stored k x m and B k x n (the TN form
    hipBLASLt's fp8 kernels take). Returns D and the float64 reference, computed from the fp8
    values themselves, and the magnitudes for the error bound."""
    rng = np.random.default_rng(seed)
    # Values a few units wide, so the fp8 grid isn't just 0 and 1.
    a = rng.uniform(-4, 4, (m, k)).astype(_FP8[ta])
    b = rng.uniform(-4, 4, (k, n)).astype(_FP8[tb])
    la = c.MatrixLayout(ta, k, m, k)  # op(A) = A^T, so A is stored k x m
    lb = c.MatrixLayout(tb, k, n, k)
    ld = c.MatrixLayout(td, m, n, m)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, T.R_32F)
    desc.set_attribute(c.MatmulDescAttr.TRANSA, c.Operation.T)
    keep = []  # the scale arrays must outlive the GEMM
    scale = 1.0
    if scales:
        for attr, value in zip(
            (c.MatmulDescAttr.A_SCALE_POINTER, c.MatmulDescAttr.B_SCALE_POINTER), scales
        ):
            dev = hipblaslt.from_numpy(np.array([value], np.float32))
            keep.append(dev)
            desc.set_attribute(attr, dev.ptr)
            scale *= value
    required = ta == tb == T.R_8F_E4M3
    results = _heuristic(handle, desc, la, lb, ld, required)
    # Column-major A (k x m) has the bytes of row-major a (m x k); B's are b.T's.
    da = hipblaslt.from_numpy(np.ascontiguousarray(a))
    db = hipblaslt.from_numpy(np.ascontiguousarray(b.T))
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    ref = alpha * scale * (a64 @ b64)
    outs = []
    for r in results[:3]:
        dd = c.DeviceArray.empty([n, m], td)
        n_ws = r.workspace_size
        ws = c.DeviceArray.empty([n_ws], T.R_8I) if n_ws else None
        c.matmul(handle, desc, alpha, da, la, db, lb, 0.0, dd, ld, dd, ld, r, ws)
        outs.append(dd.to_numpy().T)
    mag_a = abs(alpha * scale) * np.abs(a64)
    return outs, ref, mag_a, np.abs(b64), k


@pytest.mark.parametrize("td", [T.R_16BF, T.R_32F], ids=["bf16-out", "f32-out"])
@pytest.mark.parametrize(
    "ta,tb",
    [
        (T.R_8F_E4M3, T.R_8F_E4M3),
        (T.R_8F_E4M3, T.R_8F_E5M2),
        (T.R_8F_E5M2, T.R_8F_E4M3),
    ],
    ids=["e4m3xe4m3", "e4m3xe5m2", "e5m2xe4m3"],
)
def test_ocp_fp8_gemm_matches_numpy(handle, ta, tb, td):
    # Inputs are exactly fp8 values, so the reference has no quantization error: what's left
    # is fp32 accumulation and the rounding of D.
    outs, ref, mag_a, mag_b, k = _run_fp8(handle, ta, tb, td)
    for out in outs:
        _assert_within_bound(out, mag_a, mag_b, ref, _OUT[td], np.float32, k)


@pytest.mark.parametrize("td", [T.R_16BF, T.R_32F], ids=["bf16-out", "f32-out"])
def test_ocp_fp8_gemm_applies_per_tensor_scales(handle, td):
    # A_SCALE_POINTER and B_SCALE_POINTER each point at one float32 on the device; D gets
    # alpha * scale_a * scale_b * A @ B. Scales that aren't powers of two would show if one were
    # dropped or applied twice.
    outs, ref, mag_a, mag_b, k = _run_fp8(
        handle, T.R_8F_E4M3, T.R_8F_E4M3, td, scales=(0.375, 1.75), alpha=0.5, seed=1
    )
    for out in outs:
        _assert_within_bound(out, mag_a, mag_b, ref, _OUT[td], np.float32, k)


def test_the_readme_fp8_example_runs():
    # The example users copy has to work as written, so run it.
    readme = Path(__file__).resolve().parents[1] / "README.md"
    blocks = re.findall(
        r"<!-- fp8-example -->\s*```python\n(.*?)```", readme.read_text(), re.S
    )
    assert (
        len(blocks) == 1
    ), "README.md should have one block marked <!-- fp8-example -->"
    with c.Handle() as h:
        pref = c.Preference()
        pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
        desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, T.R_32F)
        desc.set_attribute(c.MatmulDescAttr.TRANSA, c.Operation.T)
        la = c.MatrixLayout(T.R_8F_E4M3, 256, 128, 256)
        lb = c.MatrixLayout(T.R_8F_E4M3, 256, 96, 256)
        ld = c.MatrixLayout(T.R_16BF, 128, 96, 128)
        _heuristic(h, desc, la, lb, ld, required=True)  # skips where there's no fp8
    exec(compile(blocks[0], "README.md fp8 example", "exec"), {})
