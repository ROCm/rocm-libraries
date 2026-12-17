# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the gfx1250 Qwen3 KV-cache kernels.

:func:`lower_qwen3_kv_dequant_smoke` and :func:`lower_qwen3_kv_append_rope` run
one :class:`Qwen3KvDequantSpec` / :class:`Qwen3KvAppendRopeSpec` through
``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit ``backend=``,
which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``qwen3_kv_cache.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.qwen3_kv_{dequant,append_rope}_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_qwen3_kv_cache.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

The two builders have separate specs, build functions and engine entries, so
each has its own router; they share everything else (the bridge module, the
binding translation unit, the field-dict convention).

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Domain. The spec's fields are handed to the binding as the Python objects the
dataclass holds. The binding performs, with the same CPython operations and in
the same order, what the constructor and the builder do with each value
(membership, ``!=``, ``==``, ``//``, ``*``, ``format()``, ``str.join``, the
truth value, ``int()``), so a value Python accepts or refuses is accepted or
refused with the same exception type and text. The only builds it refuses that
Python completes are the ones a C struct cannot carry, each a
``NotImplementedError``: an integer the build derives outside a C ``int``, and a
kernel name that holds a NUL or is not UTF-8 encodable. The binding's header
lists them.
"""

from __future__ import annotations

from typing import Tuple

from .qwen3_kv_cache import (
    Qwen3KvAppendRopeSpec,
    Qwen3KvDequantSpec,
    build_qwen3_kv_append_rope,
    build_qwen3_kv_dequant_smoke,
)

__all__ = [
    "lower_qwen3_kv_append_rope",
    "lower_qwen3_kv_dequant_smoke",
    "qwen3_kv_append_rope_spec_to_dict",
    "qwen3_kv_dequant_spec_to_dict",
]


def qwen3_kv_dequant_spec_to_dict(spec: Qwen3KvDequantSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name, as the
    object the spec holds."""
    return {
        "kv_storage_dtype": spec.kv_storage_dtype,
        "output_dtype": spec.output_dtype,
        "head_dim": spec.head_dim,
        "name": spec.name,
    }


def qwen3_kv_append_rope_spec_to_dict(spec: Qwen3KvAppendRopeSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name, as the
    object the spec holds."""
    return {
        "input_dtype": spec.input_dtype,
        "kv_storage_dtype": spec.kv_storage_dtype,
        "head_dim": spec.head_dim,
        "block_size": spec.block_size,
        "num_kv_heads": spec.num_kv_heads,
        "use_rope": spec.use_rope,
        "name": spec.name,
    }


def _lower(family, build, to_dict, entry_prefix, spec, arch, backend, want_ir):
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build(spec, arch=arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        engine = import_engine()
        return getattr(engine, f"{entry_prefix}_{entry}")(to_dict(spec), arch)

    return lower_family(
        family=family,
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )


def lower_qwen3_kv_dequant_smoke(
    spec: Qwen3KvDequantSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3KvDequantSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    return _lower(
        "qwen3_kv_dequant",
        build_qwen3_kv_dequant_smoke,
        qwen3_kv_dequant_spec_to_dict,
        "qwen3_kv_dequant",
        spec,
        arch,
        backend,
        want_ir,
    )


def lower_qwen3_kv_append_rope(
    spec: Qwen3KvAppendRopeSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3KvAppendRopeSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    return _lower(
        "qwen3_kv_append_rope",
        build_qwen3_kv_append_rope,
        qwen3_kv_append_rope_spec_to_dict,
        "qwen3_kv_append_rope",
        spec,
        arch,
        backend,
        want_ir,
    )
