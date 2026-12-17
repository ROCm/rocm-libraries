# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the batched 2D transpose kernel.

:func:`lower_batched_transpose2d` runs one :class:`BatchedTranspose2DSpec`
through ``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``batched_transpose.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.batched_transpose_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_batched_transpose.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Domain. The spec is a plain dataclass and ``is_valid_spec`` only tests
membership and arithmetic, so Python builds specs the C struct cannot hold
as they are (a float tile, a bool or float ``lds_pad``, a falsy non-str
name). :func:`batched_transpose2d_native_args` keeps what Python does with
each (see ``_transpose_bridge_common``): a spec in the strict domain goes to
the engine as it is; any other spec is first run through the Python builder,
which raises its exact error for a spec it refuses, and a spec it builds is
carried to the twin as the values the builder derived. Only a value the C
struct truly cannot carry is a ``NotImplementedError``.
"""

from __future__ import annotations

from typing import Tuple

from ._transpose_bridge_common import (
    INT32_MAX,
    INT32_MIN,
    carriable,
    derived,
    is_c_int,
    to_c_int,
)
from .batched_transpose import BatchedTranspose2DSpec, build_batched_transpose2d

__all__ = [
    "batched_transpose2d_native_args",
    "batched_transpose2d_spec_to_dict",
    "lower_batched_transpose2d",
]


def batched_transpose2d_spec_to_dict(spec: BatchedTranspose2DSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    return {
        "tile_m": spec.tile_m,
        "tile_n": spec.tile_n,
        "vec": spec.vec,
        "dtype": spec.dtype,
        "lds_pad": spec.lds_pad,
        "name": spec.name,
    }


def _strict(spec: BatchedTranspose2DSpec, arch: object) -> bool:
    """Whether every field is in the twin's strict domain: the native readers
    take the spec dict as it is (an int that is not a bool and fits a C int, a
    str dtype and arch, a name that is None or a str a C string can carry)."""
    if not all(
        is_c_int(getattr(spec, k)) for k in ("tile_m", "tile_n", "vec", "lds_pad")
    ):
        return False
    if not isinstance(spec.dtype, str) or not isinstance(arch, str):
        return False
    return spec.name is None or (isinstance(spec.name, str) and carriable(spec.name))


def batched_transpose2d_native_args(
    spec: BatchedTranspose2DSpec, arch: object, *, want_ir: bool = False
) -> Tuple[dict, object]:
    """``(spec dict, arch)`` for the ``rocke_engine.batched_transpose_*``
    entries, such that the engine's outcome is Python's.

    A spec outside the strict domain is first run through the Python builder:
    whatever Python raises for it is raised here, in Python's order (with
    ``want_ir``, for the serialized-IR entry, also whatever Python's serializer
    raises for the kernel it built). A spec Python builds is carried as the
    integers its numeric fields stand for, the kernel name Python gave it and
    whether ``max_workgroup_size`` is a float (``NotImplementedError`` only for
    a value a C int / C string cannot carry).

    The LDS tile's width is ``int(tile_n + lds_pad)`` in the builder, so a
    fractional pad is carried as the integer pad that gives that width."""
    if _strict(spec, arch):
        return batched_transpose2d_spec_to_dict(spec), arch
    kernel = build_batched_transpose2d(spec, arch)  # Python's own checks
    if want_ir:
        from ...core.ir_serialize import serialize

        serialize(kernel)
    name, size_is_float = derived(kernel, arch)
    tile_n = to_c_int("tile_n", spec.tile_n)
    try:
        width = to_c_int("lds_pad", spec.tile_n + spec.lds_pad)  # int(tile_n + lds_pad)
        lds_pad = width - tile_n
        if not INT32_MIN <= lds_pad <= INT32_MAX:
            raise NotImplementedError
    except NotImplementedError:
        raise NotImplementedError(
            f"lds_pad={spec.lds_pad!r} builds in Python, but is outside a C int; "
            "use the python backend"
        ) from None
    return {
        "tile_m": to_c_int("tile_m", spec.tile_m),
        "tile_n": tile_n,
        "vec": to_c_int("vec", spec.vec),
        "dtype": spec.dtype,
        "lds_pad": lds_pad,
        "name": None,
        "kernel_name": name,
        "workgroup_size_float": size_is_float,
    }, arch


def lower_batched_transpose2d(
    spec: BatchedTranspose2DSpec,
    *,
    arch: str = "gfx950",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`BatchedTranspose2DSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_batched_transpose2d(spec, arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        args = batched_transpose2d_native_args(
            spec, arch, want_ir=entry == "serialize_ir"
        )
        engine = import_engine()
        return getattr(engine, f"batched_transpose_{entry}")(*args)

    return lower_family(
        family="batched_transpose",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
