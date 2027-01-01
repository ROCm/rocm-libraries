# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The ``ROCKE_BACKEND`` router the library lowerers share.

``lower_spec_family`` is the body of every ``lower_*`` entry of the gfx942 and
gfx950 chunkwise KDA kernels and of the gfx950 GDN/KDA decode kernel: build the
kernel with Python and lower it (the ``python`` leg), or hand the spec dict to
``rocke_library_engine``'s ``<family>_lower_llvm`` / ``<family>_serialize_ir``
(the ``cpp`` leg), with ``rocke.core.backend.lower_family`` resolving the
backend and comparing the two engines under ``both``.
"""

from __future__ import annotations

from typing import Optional, Tuple


def lower_spec_family(
    spec,
    *,
    family: str,
    builder,
    spec_to_dict,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
):
    """Lower ``spec`` of ``family`` through ``ROCKE_BACKEND`` (python|cpp|both).

    ``builder(spec, arch=arch)`` builds the Python kernel; ``spec_to_dict(spec)``
    marshals the spec for the engine's ``<family>_lower_llvm`` and
    ``<family>_serialize_ir`` entries. The python leg always lowers with the
    Python lowerer, whatever ``ROCKE_BACKEND`` says.
    """
    from rocke.core.backend import (
        BACKEND_PYTHON,
        import_engine,
        lower_family,
        name_of,
    )
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    def py_fn(wi: bool) -> Tuple[str, str]:
        k = builder(spec, arch=arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        ir = ""
        if wi:
            from rocke.core.ir_serialize import serialize

            ir = serialize(k)
        return ll, ir

    def eng():
        return import_engine("rocke_library_engine")

    sd = spec_to_dict(spec)
    return lower_family(
        family=family,
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: getattr(eng(), f"{family}_lower_llvm")(sd, arch=arch),
        cpp_ir_fn=lambda: getattr(eng(), f"{family}_serialize_ir")(sd, arch=arch),
        spec_name=name_of(spec),
    )
