# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the no-LDS in-register transpose kernel.

:func:`lower_transpose_bc` runs one :class:`TransposeBcSpec` through
``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``transpose_bc.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.transpose_bc_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_transpose_bc.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Domain. The spec is a plain dataclass and ``is_valid_spec`` only tests
membership and arithmetic, so Python builds specs the C struct cannot hold as
they are (a float tile, a falsy non-str name). :func:`transpose_bc_native_args`
keeps what Python does with each (see ``_transpose_bridge_common``): a spec in
the strict domain goes to the engine as it is; any other spec is first run
through the Python builder, which raises its exact error for a spec it refuses,
and a spec it builds is carried to the twin as the values the builder derived.
Only a value the C struct truly cannot carry is a ``NotImplementedError``.

``use_buffer_io`` is read by Python only for its truth value, so any object is
in the strict domain and the binding reads its truth value.
"""

from __future__ import annotations

from typing import Tuple

from ._transpose_bridge_common import (
    carriable,
    derived,
    is_c_int,
    to_c_int,
)
from .transpose_bc import TransposeBcSpec, build_transpose_bc

__all__ = [
    "lower_transpose_bc",
    "transpose_bc_native_args",
    "transpose_bc_spec_to_dict",
]


def transpose_bc_spec_to_dict(spec: TransposeBcSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    return {
        "tile_m": spec.tile_m,
        "tile_n": spec.tile_n,
        "vec": spec.vec,
        "dtype": spec.dtype,
        "use_buffer_io": spec.use_buffer_io,
        "name": spec.name,
    }


def _strict(spec: TransposeBcSpec, arch: object) -> bool:
    """Whether every field is in the twin's strict domain: the native readers
    take the spec dict as it is (an int that is not a bool and fits a C int, a
    str dtype and arch, a name that is None or a str a C string can carry)."""
    if not all(is_c_int(getattr(spec, k)) for k in ("tile_m", "tile_n", "vec")):
        return False
    if not isinstance(spec.dtype, str) or not isinstance(arch, str):
        return False
    return spec.name is None or (isinstance(spec.name, str) and carriable(spec.name))


def transpose_bc_native_args(
    spec: TransposeBcSpec, arch: object, *, want_ir: bool = False
) -> Tuple[dict, object]:
    """``(spec dict, arch)`` for the ``rocke_engine.transpose_bc_*`` entries,
    such that the engine's outcome is Python's.

    A spec outside the strict domain is first run through the Python builder:
    whatever Python raises for it is raised here, in Python's order (with
    ``want_ir``, for the serialized-IR entry, also whatever Python's serializer
    raises for the kernel it built). A spec Python builds is carried as the
    integers its tile fields stand for, the kernel name Python gave it and
    whether ``max_workgroup_size`` is a float (``NotImplementedError`` only for
    a value a C int / C string cannot carry)."""
    if _strict(spec, arch):
        return transpose_bc_spec_to_dict(spec), arch
    kernel = build_transpose_bc(spec, arch)  # Python's own checks
    if want_ir:
        from ...core.ir_serialize import serialize

        serialize(kernel)
    name, size_is_float = derived(kernel, arch)
    return {
        "tile_m": to_c_int("tile_m", spec.tile_m),
        "tile_n": to_c_int("tile_n", spec.tile_n),
        "vec": to_c_int("vec", spec.vec),
        "dtype": spec.dtype,
        "use_buffer_io": spec.use_buffer_io,
        "name": None,
        "kernel_name": name,
        "workgroup_size_float": size_is_float,
    }, arch


def lower_transpose_bc(
    spec: TransposeBcSpec,
    *,
    arch: str = "gfx950",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`TransposeBcSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_transpose_bc(spec, arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        args = transpose_bc_native_args(spec, arch, want_ir=entry == "serialize_ir")
        engine = import_engine()
        return getattr(engine, f"transpose_bc_{entry}")(*args)

    return lower_family(
        family="transpose_bc",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
