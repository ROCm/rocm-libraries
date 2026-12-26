# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kernel run spec of letarg: y = x * (n % 7 + 1) + (n * 3000000007) % 1000 (the kernel's lets, in Python ints)."""
OP = "elementwise"
PROBLEM = {"n": 1003}
TENSORS = {"x": "n", "y": "n"}
OUTPUTS = {"y": "elementwise"}


def reference(t, p, k):
    n = p["n"]
    return {"y": t["x"] * (n % 7 + 1) + (n * 3000000007) % 1000}
