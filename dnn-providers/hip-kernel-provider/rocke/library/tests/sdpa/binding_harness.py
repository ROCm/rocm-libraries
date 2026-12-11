# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Map ``cases.py`` harness arrays onto the SDPA bindings' tensor contract.

Shared by the data-movement tests (a stand-in kernel) and the numeric tests
(the real kernels). The arrays are rocKE
:class:`~rocke.runtime.device_array.DeviceArray` s on the current GPU, and torch
GPU tensors for a few numeric cases, the kind the production torch callers
pass (those cases declare torch; it is imported lazily).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from rocke.numeric.storage import decode, encode
from rocke.runtime.device_array import (
    DeviceArray,
    array_info,
    copy_elements,
    device_values,
    host_values,
)
from rocke.runtime.hip_module import Runtime
from rocke.tests.lanes import TICKET, skip_until

from tests.sdpa import helpers as H

__all__ = [
    "bind_and_check",
    "bind_tensors",
    "created_stream",
    "host_float64",
    "outputs",
    "strided_array",
    "torch_caller_cases",
    "write_values",
]


def strided_array(desc, *, misaligned: bool = False, values=None) -> DeviceArray:
    """An FP16 device array with ``desc``'s dims and strides over a buffer that
    holds random values, or ``values`` (one value, or a host array of the
    buffer's elements from the array's first).

    ``misaligned`` starts it one element (2 bytes) into its allocation, so a
    contiguous view of it is not 16-byte aligned.
    """
    total = 1 + sum((n - 1) * s for n, s in zip(desc.dims, desc.strides))
    if values is None:
        values = np.random.default_rng(total).standard_normal(total)
    buffer = np.zeros(total + int(misaligned), np.float16)
    buffer[int(misaligned) :] = values
    array = DeviceArray(buffer).view(desc.dims, desc.strides, offset=int(misaligned))
    assert (array.data_ptr() % 16 != 0) is misaligned
    return array


def write_values(array, values) -> None:
    """Store the host float ``values`` (``array``'s shape) in the elements
    ``array`` describes, encoded as its element type, and wait for the copy."""
    info = array_info(array)
    source = DeviceArray(encode(np.asarray(values), info.dtype), info.dtype)
    copy_elements(info, array_info(source))
    Runtime().sync()


@contextmanager
def created_stream() -> Iterator[int]:
    """A new HIP stream for the block, destroyed (after its work drains) on
    exit."""
    runtime = Runtime()
    stream = runtime.create_stream()
    try:
        yield stream
    finally:
        runtime.destroy_stream(stream)


def bind_tensors(case, dev, req):
    """The binding's ``tensors`` for ``case``, from ``helpers.to_device_arrays``
    output.

    A ragged operand is its packed ``[T, H, D]`` buffer with token offsets
    (``request_from_case`` sets ``ragged_offset_multiplier = H * D``). Stats
    are allocated, zeroed, in the request's ``(B, H_q, S_q, 1)`` shape, of
    the same kind as Q.
    """
    tensors = {n: dev[n] for n in ("q", "k", "v", "o")}
    if dev["bias"] is not None:
        tensors["bias"] = dev["bias"]
    for key, src in (
        ("seq_len_q", "seq_len_q"),
        ("seq_len_kv", "seq_len_kv"),
        ("ragged_offset_q", "q_offsets"),
        ("ragged_offset_k", "kv_offsets"),
    ):
        if dev[src] is not None:
            tensors[key] = dev[src]
    if req.stats is not None:
        tensors["stats"] = device_values(
            np.zeros(req.stats.dims, np.float32), like=dev["q"]
        )
    return tensors


def host_float64(array) -> np.ndarray:
    """``array``'s elements on the host as float64 (raw bf16 bits decoded)."""
    return decode(host_values(array), array_info(array).dtype).astype(np.float64)


def outputs(case, tensors, req):
    """O and LSE as host arrays shaped like the case oracle's."""
    o = host_float64(tensors["o"])
    if req.stats is None:
        return o, None
    stats = host_float64(tensors["stats"])[..., 0]
    if case.length_mode != "ragged":
        return o, stats
    q_lens, _ = case.lens()
    return o, np.concatenate([stats[b, :, :n].T for b, n in enumerate(q_lens)])


def torch_caller_cases(cases):
    """The cases the GPU numeric tests also run with torch callers: the first
    of each length mode, and the first that emits LSE."""
    picked = {}
    for case in cases:
        picked.setdefault(case.length_mode, case)
        if case.emit_lse:
            picked.setdefault("lse", case)
    return sorted(
        {case.id: case for case in picked.values()}.values(), key=lambda c: c.id
    )


def bind_and_check(bind, case, req, *, torch_tensors: bool = False) -> list:
    """Bind ``case``'s arrays with ``bind`` as rocKE ``DeviceArray`` s, or, with
    ``torch_tensors``, as torch GPU tensors (the caller has declared torch),
    launch twice (the second launch reuses the bound buffers, as graph replay
    does) and return ``helpers.compare``'s mismatches with the numpy oracle."""
    inputs = H.materialize(case)
    if torch_tensors:
        import torch

        if not torch.cuda.is_available():
            skip_until(TICKET, reason="the installed torch has no GPU")
        arrays = H.to_torch(inputs, device="cuda")
    else:
        arrays = H.to_device_arrays(inputs)
    tensors = bind_tensors(case, arrays, req)
    binding = bind(req, tensors)
    binding.launch()
    binding.launch()
    if torch_tensors:
        torch.cuda.synchronize()
    else:
        Runtime().sync()
    o, lse = outputs(case, tensors, req)
    return H.compare(case, o, lse, H.evaluate(inputs))
