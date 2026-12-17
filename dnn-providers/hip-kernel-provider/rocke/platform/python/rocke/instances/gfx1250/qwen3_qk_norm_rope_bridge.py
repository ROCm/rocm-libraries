# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the gfx1250 fused QK-norm + RoPE kernel.

:func:`lower_qwen3_qk_norm_rope` runs one :class:`Qwen3QkNormRopeSpec` through
``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``qwen3_qk_norm_rope.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.qwen3_qk_norm_rope_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_qwen3_qk_norm_rope.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Domain. The spec's fields are handed to the binding as the Python objects the
dataclass holds. The binding performs, with the same CPython operations and in
the same order, what the constructor and the builder do with each value
(membership, ``<=``, ``%``, ``//``, ``format()``, ``str.join``, ``int()``,
``float()``, ``range()``), so a value Python accepts or refuses is accepted or
refused with the same exception type and text. The only builds it refuses that
Python completes are the ones a C struct cannot carry, each a
``NotImplementedError``: a count outside a C ``int`` and a kernel name that
holds a NUL or is not UTF-8 encodable. The binding's header lists them.
"""

from __future__ import annotations

from typing import Tuple

from .qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
)

__all__ = [
    "lower_qwen3_qk_norm_rope",
    "qwen3_qk_norm_rope_spec_to_dict",
]


def qwen3_qk_norm_rope_spec_to_dict(spec: Qwen3QkNormRopeSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name, as the
    object the spec holds."""
    return {
        "num_heads": spec.num_heads,
        "head_dim": spec.head_dim,
        "dtype": spec.dtype,
        "eps": spec.eps,
        "rope_layout": spec.rope_layout,
        "block_size": spec.block_size,
        "name": spec.name,
    }


def lower_qwen3_qk_norm_rope(
    spec: Qwen3QkNormRopeSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3QkNormRopeSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_qwen3_qk_norm_rope(spec, arch=arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        engine = import_engine()
        return getattr(engine, f"qwen3_qk_norm_rope_{entry}")(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        )

    return lower_family(
        family="qwen3_qk_norm_rope",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
