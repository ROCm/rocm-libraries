# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Register and map local kernels through the hipBLASLt C API.

Run by geko.deploy as a separate process:

    python _deploy_worker.py PLAN.json RESULT.json

It is a separate process because hipBLASLt reads
HIPBLASLT_LOCAL_KERNEL_LIBRARY once, when it first initializes, and because
the HIP runtime must not be loaded into the geko process, which forks workers.
The caller sets that variable in this process's environment; the calls below
then save every registration and mapping to the directory it names.

This file imports nothing from geko, so it runs without the package's
dependencies.

PLAN.json:
    library   Path to libhipblaslt.so.
    device    HIP device index to register through.
    payloads  List of {name, dat, co, n_solutions, mappings}, where mappings
              is a list of [position, m, n, batch, k] and position counts the
              payload's solutions in ascending order of their index in the
              shard, the order hipblasLtLocalKernelRegister returns them in.

RESULT.json:
    error       Set when nothing could be done (library not loaded, feature
                not built, device not usable); the keys below are then absent.
    payloads    List of {name, status, registered, mapped, failures}, in plan
                order. status is the hipblasStatus_t name registration
                returned, or COUNT_MISMATCH.
    registered  hipblasLtLocalKernelGetCounts, or null if that call failed.
    selectable

Exit status is 0 when RESULT.json was written without "error", even if some
payloads or mappings failed; the caller reads those from the result.
"""

from __future__ import annotations

import ctypes
import json
import sys

STATUS_NAMES = {
    0: "SUCCESS",
    1: "NOT_INITIALIZED",
    2: "ALLOC_FAILED",
    3: "INVALID_VALUE",
    4: "MAPPING_ERROR",
    5: "EXECUTION_FAILED",
    6: "INTERNAL_ERROR",
    7: "NOT_SUPPORTED",
    8: "ARCH_MISMATCH",
    9: "HANDLE_IS_NULLPTR",
    10: "INVALID_ENUM",
    11: "UNKNOWN",
}

LOCAL_KERNEL_SYMBOLS = (
    "hipblasLtLocalKernelRegister",
    "hipblasLtLocalKernelSetExactMatch",
    "hipblasLtLocalKernelGetCounts",
)


class WorkerError(RuntimeError):
    """Nothing could be registered; the message is reported as the result's error."""


def status_name(status: int) -> str:
    return STATUS_NAMES.get(status, f"STATUS_{status}")


def load_library(path: str):
    """Load libhipblaslt.so and declare the functions used here.

    hipSetDevice is resolved through libhipblaslt.so's own dependencies, so it
    is the HIP runtime hipBLASLt itself uses.
    """
    try:
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    except OSError as e:
        raise WorkerError(f"cannot load '{path}': {e}") from e

    missing = [name for name in LOCAL_KERNEL_SYMBOLS if not hasattr(lib, name)]
    if missing:
        raise WorkerError(
            f"'{path}' has no local kernel API ({', '.join(missing)} not found). "
            "Build hipBLASLt with -DHIPBLASLT_ENABLE_LOCAL_KERNELS=ON."
        )
    if not hasattr(lib, "hipSetDevice"):
        raise WorkerError(f"hipSetDevice not found through '{path}'")

    lib.hipSetDevice.argtypes = [ctypes.c_int]
    lib.hipSetDevice.restype = ctypes.c_int
    lib.hipblasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.hipblasLtCreate.restype = ctypes.c_int
    lib.hipblasLtDestroy.argtypes = [ctypes.c_void_p]
    lib.hipblasLtDestroy.restype = ctypes.c_int
    lib.hipblasLtLocalKernelRegister.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.hipblasLtLocalKernelRegister.restype = ctypes.c_int
    lib.hipblasLtLocalKernelSetExactMatch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.hipblasLtLocalKernelSetExactMatch.restype = ctypes.c_int
    lib.hipblasLtLocalKernelGetCounts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.hipblasLtLocalKernelGetCounts.restype = ctypes.c_int
    return lib


def register_payload(lib, handle, payload: dict) -> dict:
    """Register one payload and apply its mappings."""
    expected = int(payload["n_solutions"])
    out = {
        "name": payload["name"],
        "status": "SUCCESS",
        "registered": 0,
        "mapped": 0,
        "failures": [],
    }

    indices = (ctypes.c_int * max(expected, 1))()
    count = ctypes.c_int(0)
    status = lib.hipblasLtLocalKernelRegister(
        handle,
        payload["dat"].encode(),
        payload["co"].encode(),
        indices,
        len(indices),
        ctypes.byref(count),
    )
    if status != 0:
        out["status"] = status_name(status)
        return out

    out["registered"] = count.value
    # Positions in the plan are only meaningful if hipBLASLt registered exactly
    # the solutions the plan was made from.
    if count.value != expected:
        out["status"] = "COUNT_MISMATCH"
        return out

    for position, m, n, batch, k in payload["mappings"]:
        status = lib.hipblasLtLocalKernelSetExactMatch(handle, indices[position], m, n, batch, k)
        if status == 0:
            out["mapped"] += 1
        else:
            out["failures"].append({"size": [m, n, batch, k], "status": status_name(status)})
    return out


def run(plan: dict) -> dict:
    lib = load_library(plan["library"])

    # The handle created next is bound to the device that is current.
    device = int(plan["device"])
    error = lib.hipSetDevice(device)
    if error != 0:
        raise WorkerError(f"hipSetDevice({device}) failed with hipError_t {error}")

    handle = ctypes.c_void_p()
    status = lib.hipblasLtCreate(ctypes.byref(handle))
    if status != 0:
        raise WorkerError(f"hipblasLtCreate failed with {status_name(status)}")

    try:
        payloads = [register_payload(lib, handle, payload) for payload in plan["payloads"]]

        registered = ctypes.c_size_t(0)
        selectable = ctypes.c_size_t(0)
        counted = (
            lib.hipblasLtLocalKernelGetCounts(
                handle, ctypes.byref(registered), ctypes.byref(selectable)
            )
            == 0
        )
        return {
            "payloads": payloads,
            "registered": registered.value if counted else None,
            "selectable": selectable.value if counted else None,
        }
    finally:
        lib.hipblasLtDestroy(handle)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} PLAN.json RESULT.json", file=sys.stderr)
        return 2

    with open(argv[1]) as f:
        plan = json.load(f)

    try:
        result = run(plan)
    except WorkerError as e:
        result = {"error": str(e)}
    except Exception as e:
        result = {"error": f"unexpected error: {e}"}

    with open(argv[2], "w") as f:
        json.dump(result, f, indent=2)
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
