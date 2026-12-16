#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Smoke check for the hipDNN Python bindings: import, then build and execute a tiny conv fprop
graph and compare it against a numpy reference.

Run it through pytest (the harness `run-tests.sh` does) with the install's bindings on the path:

    PYTHONPATH=<install>/python LD_LIBRARY_PATH=<install>/lib python3 -m pytest test_smoke_python.py

With no HIP device the execute test is skipped; `HARNESS_REQUIRE_DEVICE=1` turns that skip into
a failure so a run that lost its GPU cannot pass silently.
"""

import os
import sys

import numpy as np
import pytest

import hipdnn_frontend as hipdnn

N, C, H, W = 2, 3, 8, 8
K, R, S = 4, 3, 3
PAD, STRIDE, DIL = 1, 1, 1


def conv_fprop_numpy(x, w):
    oh = (H + 2 * PAD - DIL * (R - 1) - 1) // STRIDE + 1
    ow = (W + 2 * PAD - DIL * (S - 1) - 1) // STRIDE + 1
    xp = np.pad(x, ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD)))
    y = np.zeros((N, K, oh, ow), dtype=np.float32)
    for r in range(R):
        for s in range(S):
            patch = xp[
                :,
                :,
                r * DIL : r * DIL + oh * STRIDE : STRIDE,
                s * DIL : s * DIL + ow * STRIDE : STRIDE,
            ]
            y += np.einsum("nchw,kc->nkhw", patch, w[:, :, r, s])
    return y


def check(result, what):
    if not result.is_good():
        raise RuntimeError(f"{what} failed: {result.get_message()}")


def main():
    try:
        device_count = hipdnn.hip_get_device_count()
    except RuntimeError as exc:
        if os.environ.get("HARNESS_REQUIRE_DEVICE") == "1":
            print(f"FAIL: no HIP device visible ({exc}) but HARNESS_REQUIRE_DEVICE=1")
            return 1
        print(f"SKIP: no HIP device visible ({exc})")
        return 77
    if device_count == 0:
        if os.environ.get("HARNESS_REQUIRE_DEVICE") == "1":
            print("FAIL: no HIP device visible but HARNESS_REQUIRE_DEVICE=1")
            return 1
        print("SKIP: no HIP device visible")
        return 77

    rng = np.random.default_rng(1)
    x_data = rng.uniform(-1, 1, (N, C, H, W)).astype(np.float32)
    w_data = rng.uniform(-1, 1, (K, C, R, S)).astype(np.float32)

    handle = hipdnn.create_handle()
    graph = hipdnn.Graph()
    graph.set_name("smoke_python_conv_fprop")
    graph.set_io_data_type(hipdnn.DataType.FLOAT)
    graph.set_intermediate_data_type(hipdnn.DataType.FLOAT)
    graph.set_compute_data_type(hipdnn.DataType.FLOAT)

    x = hipdnn.Tensor.create([N, C, H, W], hipdnn.DataType.FLOAT)
    w = hipdnn.Tensor.create([K, C, R, S], hipdnn.DataType.FLOAT)
    attrs = hipdnn.ConvFpropAttributes()
    attrs.set_padding([PAD, PAD])
    attrs.set_stride([STRIDE, STRIDE])
    attrs.set_dilation([DIL, DIL])
    y = graph.conv_fprop(x, w, attrs)
    y.set_output(True)

    check(graph.validate(), "validate")
    check(graph.build_operation_graph(handle), "build_operation_graph")
    check(graph.create_execution_plans(), "create_execution_plans")
    check(graph.check_support(), "check_support")
    check(graph.build_plans(), "build_plans")

    expected = conv_fprop_numpy(x_data, w_data)
    x_buf = hipdnn.DeviceBuffer(x_data.nbytes)
    w_buf = hipdnn.DeviceBuffer(w_data.nbytes)
    y_buf = hipdnn.DeviceBuffer(expected.nbytes)
    x_buf.copy_from_host(x_data.tobytes())
    w_buf.copy_from_host(w_data.tobytes())

    ws_size = graph.get_workspace_size()
    ws = hipdnn.DeviceBuffer(ws_size) if ws_size > 0 else None
    check(
        graph.execute(
            handle,
            {
                x.get_uid(): x_buf.ptr(),
                w.get_uid(): w_buf.ptr(),
                y.get_uid(): y_buf.ptr(),
            },
            ws.ptr() if ws else 0,
        ),
        "execute",
    )
    hipdnn.hip_device_synchronize()

    got = np.frombuffer(y_buf.copy_to_host(), dtype=np.float32).reshape(expected.shape)
    if not np.allclose(got, expected, rtol=1e-4, atol=1e-4):
        print(f"FAIL: max abs error {np.max(np.abs(got - expected))}")
        return 1
    print("PASS: python conv fprop matches numpy")
    return 0


def test_python_import():
    assert hasattr(hipdnn, "Graph")


def test_device_conv_fprop_matches_numpy():
    rc = main()
    if rc == 77:
        pytest.skip("GPU unavailable")
    assert rc == 0


if __name__ == "__main__":
    sys.exit(main())
