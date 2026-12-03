# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Resource budget of a tiling kernel, checked before the code compiles.

A kernel that needs more LDS than the target offers fails in the compiler with a bare status
code. `check_budget` reads the exact LDS size the lowerer plans, compares it with the target's
capacity, and raises `ResourceError` with the numbers and the buffers that use the space.

What the check covers:

- **LDS bytes per workgroup.** Exact: it is the size of the LDS pool that the backend allocates
  (`rocke.core.lower_llvm.plan_smem`).
- **Threads per workgroup.** The kernel's workgroup size against `max_threads_per_block`.

What it does not cover: the register counts. The compiler decides them, so they are known only
after compilation (read them from the code object with `rocke.analysis.analyze_hsaco`).

Use `checked_budget` as a decorator on a builder that returns `(kernel, mma)` and takes an `arch`
argument.
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from ..core.arch import ArchTarget
from ..core.lower_llvm import plan_smem


class ResourceError(ValueError):
    """A kernel needs more of a resource than the target offers.

    `resource` names it (`"lds_bytes"` or `"threads"`), `need` and `limit` are the numbers, and
    `target` is the gfx name.
    """

    def __init__(
        self, message: str, *, resource: str, need: int, limit: int, target: str
    ):
        super().__init__(message)
        self.resource = resource
        self.need = need
        self.limit = limit
        self.target = target


@dataclass(frozen=True)
class Resources:
    """What one kernel uses. `allocations` lists `(name, bytes, offset)` of the LDS buffers."""

    lds_bytes: int
    threads: int
    allocations: Tuple[Tuple[str, int, int], ...] = ()


def kernel_resources(kernel, target: ArchTarget) -> Resources:
    """Measure `kernel` (a built `KernelDef`) for `target`."""
    plan = plan_smem(kernel, arch=target.gfx)
    return Resources(plan.pool_bytes, kernel.max_workgroup_size, plan.allocations)


def check_budget(
    resources: Resources, target: ArchTarget, *, what: str = "kernel"
) -> Resources:
    """Raise `ResourceError` when `resources` exceed `target`; return `resources` otherwise."""
    limit = target.lds_capacity_bytes
    if resources.lds_bytes > limit:
        top = (
            ", ".join(f"{n.split('.')[0]}={b}" for n, b, _ in resources.allocations[:4])
            or "none"
        )
        raise ResourceError(
            f"{what}: LDS needs {resources.lds_bytes} bytes per workgroup, {target.gfx} allows "
            f"{limit} (over by {resources.lds_bytes - limit}). Largest buffers (bytes): {top}. "
            f"Reduce the tile size, the K slab, the stage count, or the LDS padding.",
            resource="lds_bytes",
            need=resources.lds_bytes,
            limit=limit,
            target=target.gfx,
        )
    max_threads = target.limits.max_threads_per_block
    if resources.threads > max_threads:
        raise ResourceError(
            f"{what}: {resources.threads} threads per workgroup, {target.gfx} allows {max_threads}. "
            f"Reduce the wave layout.",
            resource="threads",
            need=resources.threads,
            limit=max_threads,
            target=target.gfx,
        )
    return resources


def check_kernel(kernel, arch: str, *, what: Optional[str] = None) -> Resources:
    """Measure `kernel` for the gfx target `arch` and check it."""
    target = ArchTarget.from_gfx(arch)
    return check_budget(
        kernel_resources(kernel, target), target, what=what or _name(kernel)
    )


def _name(kernel) -> str:
    return getattr(kernel, "name", "kernel")


def checked_budget(builder: Callable) -> Callable:
    """Decorator for a builder that returns `(kernel, mma)` and takes an `arch` argument.

    The wrapper builds the kernel, then checks its LDS and thread budget for `arch`. A kernel that
    does not fit raises `ResourceError` from the builder, before any compile step.
    """
    signature = inspect.signature(builder)

    @functools.wraps(builder)
    def wrapper(*args, **kwargs):
        kernel, mma = builder(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        check_kernel(kernel, bound.arguments["arch"])
        return kernel, mma

    return wrapper
