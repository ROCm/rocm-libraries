# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the structured-logit check adds to the directory's subject adapter for
the shipped gfx942 dense kernel.

The adapter is ``_dense_subject.py``: it resolves the spec dispatch ships for a
case, refuses a case outside its lane's scope and a resolved spec the lanes do
not cover, and checks the raw-bit host arrays and the device buffers. This
module holds what only this check needs: the fingerprint of a resolved spec,
which its calibration is keyed on, a launch whose softmax scale can be
overridden, for the wrong-scale mutation, and the code object that launch ran.

Torch-free end to end, as the adapter is: the runner and the HIP runtime are
imported only inside the functions that use them, so CPU collection and the
analytical contracts need neither a GPU nor ROCm.
"""

from __future__ import annotations

import numpy as np

from ._dense_subject import (
    _NAN_BITS,
    DenseCase,
    ResolvedDenseSubject,
    _validate_device_buffers,
    _validate_host_bits,
    _validate_supported_case,
    _verify_resolved_spec,
    resolve_dense_subject,
    softmax_scale,
)
from ._structured_shapes import SpecFingerprint

# The one architecture the check's predictions are derived for.
_ARCH = "gfx942"


def spec_fingerprint(tuning_spec) -> SpecFingerprint:
    """The proof-relevant fields of a dispatch-resolved spec.

    The adapter leaves tile, persistence, runtime shape and fast exp2 free, and
    this check's prediction depends on them. They are not refused at
    resolution: ``require_structured_calibration`` compares the fingerprint
    with the calibrated one, so a drift still launches, writes calibration
    records, and fails with the re-ratification remedy."""
    spec = tuning_spec.kernel_spec
    return SpecFingerprint(
        path=tuning_spec.path,
        persistent=bool(spec.persistent),
        runtime_shape=bool(spec.runtime_shape),
        head_dim=int(spec.head_size),
        block_m=int(spec.block_m),
        block_n=int(spec.block_n),
        use_exp2_fast=bool(spec.resolved_use_exp2_fast()),
        use_sinks=bool(spec.use_sinks),
        emit_lse=bool(spec.emit_lse),
    )


def run_dense_case(
    case: DenseCase,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    subject: ResolvedDenseSubject | None = None,
    scale_override: float | None = None,
) -> np.ndarray:
    """Launch one validated subject on raw input bits and return raw output bits.

    The adapter's ``run_dense_case`` with one more argument: ``scale_override``
    replaces the softmax scale ``1/sqrt(D)``. It exists only for the
    subject-side wrong-scale mutation, whose output must be rejected. The
    checks before the launch are the adapter's own.

    ``q``/``k``/``v`` are ``uint16`` FP16/BF16 bit arrays in the runner layout
    (``[B, Sq, Hq, D]`` and ``[B, Sk, Hkv, D]``). The output is NaN-prefilled and
    read back without any float conversion, so the analyzer judges exactly the
    stored bits. Numerical judgment is left to the analyzer."""
    from kernels.gfx942 import attention_dense as runner
    from rocke.runtime import DeviceMem, Runtime
    from rocke.runtime.host_buffers import as_u8_buffer

    _validate_supported_case(_ARCH, case)
    _validate_host_bits(case, q, k, v)
    resolved = resolve_dense_subject(_ARCH, case) if subject is None else subject
    if (resolved.arch, resolved.case_id) != (_ARCH, case.case_id):
        raise ValueError(
            f"resolved subject {resolved.arch}/{resolved.case_id} != "
            f"{_ARCH}/{case.case_id}"
        )
    _verify_resolved_spec(_ARCH, case, resolved.tuning_spec)

    # Private writable copies: ``as_u8_buffer`` views storage via ``from_buffer``,
    # which refuses read-only arrays.
    host = {
        "q": q.copy(),
        "k": k.copy(),
        "v": v.copy(),
        "out": np.full(case.output_shape, _NAN_BITS[case.dtype], dtype=np.uint16),
    }
    runtime = Runtime()
    device = {name: DeviceMem(array.nbytes) for name, array in host.items()}
    _validate_device_buffers(
        device, {name: int(array.nbytes) for name, array in host.items()}
    )
    for name, array in host.items():
        runtime.memcpy_h2d(device[name].ptr(), as_u8_buffer(array), array.nbytes)
    # Fenced launch (LaunchConfig default): the output is complete on return.
    runner.run_attention_dense_torch(
        spec=resolved.tuning_spec.kernel_spec,
        q=device["q"],
        k=device["k"],
        v=device["v"],
        out=device["out"],
        scale=(
            softmax_scale(case) if scale_override is None else float(scale_override)
        ),
    )
    out = host["out"]
    runtime.memcpy_d2h(as_u8_buffer(out), device["out"].ptr(), out.nbytes)
    return out


def launched_code_object(subject: ResolvedDenseSubject) -> tuple[str, bytes]:
    """The kernel name and HSACO of the launcher that ran ``subject``.

    ``run_attention_dense_torch`` keeps its compiled launcher in the kernel
    module's cache and exposes no accessor, so this reads that cache through
    the production key function, as the pinned SDPA lane does. Raises
    ``KeyError`` when the subject has not been launched in this process."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942 import attention_dense as runner

    launcher = runner._DENSE_LAUNCHER_CACHE[
        attention_dense_cache_key(subject.tuning_spec.kernel_spec, arch=_ARCH)
    ]
    return str(launcher.kernel_name), bytes(launcher._hsaco)
