# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the gfx1250 token-embedding kernel.

:func:`lower_qwen3_token_embedding` runs one :class:`Qwen3TokenEmbeddingSpec`
through ``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``qwen3_token_embedding.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.qwen3_token_embedding_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_qwen3_token_embedding.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Python conversions. The Python builder reads its spec fields by duck typing:
``__post_init__`` compares and takes ``%``, ``kernel_name`` formats and joins,
the build floor-divides, multiplies and calls ``int()`` for the i32 constants,
the vector load checks the width and the alignment, and ``block_size`` is
recorded as the kernel attribute as it is. :func:`native_inputs` runs those same
steps, in the builder's order and with the same Python operations (the real
``__post_init__`` and ``kernel_name`` run on the raw values), so every value
Python refuses is refused here with Python's own exception, and every value it
accepts is converted the way Python converts it. The C++ binding calls it first
(the direct binding and the routed one therefore agree), and receives:

* the C struct's ints (``int(hidden)``, ``vec``, ``int(block_size)``), the dtype
  string and, when a field is not a plain ``int`` / ``str``, the kernel name
  Python formats from the raw values (``h2048.0`` for ``hidden=2048.0``);
* ``block_size`` as the attribute value Python records (bool, int, float or
  str), and the ``ValueError`` Python's serializer raises for a recorded value
  it cannot encode (bytes, Decimal, an object with ``__int__``): the build,
  ``verify`` and the lowering succeed, ``serialize`` fails.

What the twin cannot carry is refused with ``NotImplementedError`` (it is a
gap of the twin, not a Python refusal), and only these cases:

* an integer converted from ``hidden`` or ``block_size`` outside a C ``int``;
* a NUL (or a lone surrogate, which has no UTF-8) in the kernel name, the
  ``block_size`` attribute string or the arch: a C string cannot hold it;
* an arch that Python's table accepts but that is not a ``str`` (an object
  whose hash and equality match a name).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Tuple

from ...core.ir import _global_vector_align
from ...core.ir_serialize import _encode_attr_value
from .qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    _dtype_ir,
    _require_supported,
    build_qwen3_token_embedding,
)

__all__ = [
    "lower_qwen3_token_embedding",
    "native_inputs",
    "qwen3_token_embedding_spec_to_dict",
]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_FIELDS = ("hidden", "dtype", "vec", "block_size", "name")


def qwen3_token_embedding_spec_to_dict(spec: Qwen3TokenEmbeddingSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name, as the spec
    holds it."""
    return {name: getattr(spec, name) for name in _FIELDS}


def _cannot_carry(what: str) -> NotImplementedError:
    return NotImplementedError(f"qwen3_token_embedding C++ twin cannot carry {what}")


def _c_string(what: str, value: str) -> str:
    """``value`` for a C string: refuse what a C string cannot hold."""
    if "\0" in value:
        raise _cannot_carry(f"{what}: it holds a NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _cannot_carry(f"{what}: it is not encodable as UTF-8") from None
    return value


def native_inputs(fields: dict, arch: object) -> dict:
    """The inputs of the C++ build for ``fields`` (a spec's fields, by name;
    an absent one keeps its default) on ``arch``, converted as the Python
    builder converts them, or Python's own exception. See the module docstring.

    Returns ``{"spec": {...C struct fields...}, "kernel_name": str | None,
    "attr_kind": "int" | "bool" | "float" | "str", "attr_value": ...,
    "attr_error": str | None, "arch": str}``."""
    unknown = set(fields) - set(_FIELDS)
    if unknown:
        raise TypeError("unexpected field in Qwen3TokenEmbeddingSpec")
    defaults = Qwen3TokenEmbeddingSpec()
    ns = SimpleNamespace(
        **{name: fields.get(name, getattr(defaults, name)) for name in _FIELDS}
    )

    # Qwen3TokenEmbeddingSpec(...) -> __post_init__, on the raw values.
    Qwen3TokenEmbeddingSpec.__post_init__(ns)

    # build_qwen3_token_embedding, in its order.
    ok, reason = _require_supported(arch)
    if not ok:
        raise NotImplementedError(reason)
    dt = _dtype_ir(ns.dtype)
    H = ns.hidden
    vec = ns.vec
    vpr = H // vec
    bs = ns.block_size
    align = vec * 2
    name = Qwen3TokenEmbeddingSpec.kernel_name(ns)  # IRBuilder(spec.kernel_name())
    const_vpr = int(vpr)  # b.const_i32(vpr)
    const_vec = int(vec)  # b.const_i32(vec)
    const_h = int(H)  # b.const_i32(H)
    const_bs = int(bs)  # b.const_i32(bs)
    if vec not in (
        2,
        4,
        6,
        8,
        16,
    ):  # b.global_load_vN(table, src, dt, vec, align=align)
        raise ValueError(f"unsupported vector width for global_load_vN: {vec}")
    _global_vector_align("memref.global_load_vN", vec, dt, align)

    # What the C struct and strings can hold.
    if not _INT32_MIN <= const_h <= _INT32_MAX:
        raise _cannot_carry(f"hidden={H!r}: int(hidden) is outside a C int")
    if not _INT32_MIN <= const_bs <= _INT32_MAX:
        raise _cannot_carry(f"block_size={bs!r}: int(block_size) is outside a C int")
    if const_vpr != const_h // const_vec:  # the twin derives hidden // vec itself
        raise _cannot_carry(f"hidden={H!r}, vec={vec!r}: int(hidden // vec) differs")
    if not isinstance(arch, str):
        raise _cannot_carry(f"arch={arch!r}: not a str")
    if not isinstance(ns.dtype, str):  # unreachable: kernel_name joined it
        raise _cannot_carry(f"dtype={ns.dtype!r}: not a str")
    _c_string("arch", arch)

    plain = (
        type(H) is int
        and type(vec) is int
        and type(ns.dtype) is str
        and (ns.name is None or type(ns.name) is str)
    )
    if plain:
        # The twin formats the name from the struct, as Python does for these.
        if ns.name is not None:
            _c_string("name", ns.name)
        kernel_name = None
        c_name = ns.name
    else:
        kernel_name = _c_string("the kernel name", name)
        c_name = None

    # The max_workgroup_size attribute is recorded as given.
    attr_error = None
    try:
        _encode_attr_value(bs)
    except ValueError as e:
        attr_error = str(e)
    if isinstance(bs, bool):
        attr_kind, attr_value = "bool", bs
    elif isinstance(bs, float):
        attr_kind, attr_value = "float", float(bs)
    elif isinstance(bs, str):
        attr_kind, attr_value = "str", _c_string("the block_size attribute", str(bs))
    else:
        attr_kind, attr_value = "int", None
    if attr_error is not None:
        attr_kind, attr_value = "int", None

    return {
        "spec": {
            "hidden": const_h,
            "dtype": str(ns.dtype),
            "vec": const_vec,
            "block_size": const_bs,
            "name": c_name,
        },
        "kernel_name": kernel_name,
        "attr_kind": attr_kind,
        "attr_value": attr_value,
        "attr_error": attr_error,
        "arch": str(arch),
    }


def lower_qwen3_token_embedding(
    spec: Qwen3TokenEmbeddingSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3TokenEmbeddingSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_qwen3_token_embedding(spec, arch=arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        engine = import_engine()
        return getattr(engine, f"qwen3_token_embedding_{entry}")(
            qwen3_token_embedding_spec_to_dict(spec), arch
        )

    return lower_family(
        family="qwen3_token_embedding",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
