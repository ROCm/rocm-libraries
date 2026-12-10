# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""In-process candidate enumeration for the norm2d / batchnorm2d families.

The conv AOT sweeps (:mod:`kernels.conv.aot_jobs` + ``kernel_sweep.compile_all``
+ ``kernel_cache.KernelCache``) enumerate a shape-independent tile/pipeline/
epilogue axis space, compile every combination once to a persistent HSACO
cache-dir, and later filter that cache by shape. The norm-shaped families
(``rocke.dispatch.families.norm`` / ``...families.batchnorm``) already carry
their own ``(block_size, vec)`` axis grid and their own validity predicate
behind ``registered_norm_combos`` / ``registered_batchnorm_combos`` --
``CandidateRegistry.combos(req)`` under the hood -- so there is nothing to
re-derive here: this module is a thin request-building wrapper around those.
It only enumerates; persisting compiled artifacts across runs is
``norm_kernel_cache.py``'s job.

Both registries hold static (shape-specialised) and dynamic (AOT-generic,
``opt_in``) candidates side by side; the static and dynamic helpers below split
one registry query on ``spec.dynamic`` so a static sweep never times a dynamic
kernel and vice versa.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from rocke.dispatch.families.batchnorm import (
    BatchNormRequest,
    registered_batchnorm_combos,
)
from rocke.dispatch.families.norm import (
    NormRequest,
    registered_norm_combos,
)

#: ``(KernelCandidate, spec)`` pairs, as returned by ``CandidateRegistry.combos``.
Combo = Tuple[object, object]


def _split(combos: Sequence[Combo], *, dynamic: bool) -> Sequence[Combo]:
    return [(c, s) for c, s in combos if bool(getattr(s, "dynamic", False)) == dynamic]


def norm_combos(
    *, rows: int, cols: int, dtype: str, arch: str, kind: str
) -> Sequence[Combo]:
    """Every static ``(candidate, spec)`` pair the norm2d family admits for this shape."""
    req = NormRequest(rows=rows, cols=cols, arch=arch, kind=kind, dtype=dtype)
    return _split(registered_norm_combos(req), dynamic=False)


def batchnorm_combos(
    *, n: int, c: int, h: int, w: int, dtype: str, arch: str, training: bool
) -> Sequence[Combo]:
    """Every static ``(candidate, spec)`` pair the batchnorm2d family admits for this shape."""
    req = BatchNormRequest(
        n=n, c=c, h=h, w=w, arch=arch, training=training, dtype=dtype
    )
    return _split(registered_batchnorm_combos(req), dynamic=False)


def norm_dynamic_combos(
    *, rows: int, cols: int, dtype: str, arch: str, kind: str
) -> Sequence[Combo]:
    """Every dynamic (AOT-generic, ``opt_in``) ``(candidate, spec)`` pair
    admitting this shape -- the counterpart of :func:`norm_combos`."""
    req = NormRequest(rows=rows, cols=cols, arch=arch, kind=kind, dtype=dtype)
    return _split(registered_norm_combos(req), dynamic=True)


def batchnorm_dynamic_combos(
    *, n: int, c: int, h: int, w: int, dtype: str, arch: str, training: bool
) -> Sequence[Combo]:
    """Every dynamic (AOT-generic, ``opt_in``) ``(candidate, spec)`` pair
    admitting this shape -- the counterpart of :func:`batchnorm_combos`."""
    req = BatchNormRequest(
        n=n, c=c, h=h, w=w, arch=arch, training=training, dtype=dtype
    )
    return _split(registered_batchnorm_combos(req), dynamic=True)
