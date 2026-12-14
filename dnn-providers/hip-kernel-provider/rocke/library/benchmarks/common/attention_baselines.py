# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Baseline lanes for :mod:`benchmarks.common.attention_spec_bench`.

A baseline is any object with a ``name``, ``supports(spec, direction, arch)``
returning ``(ok, reason)``, and ``run(spec, direction, *, arch, iters, warmup,
batches, seed, check)`` returning a :class:`BaselineResult`. The harness loads
them by import path (``--baseline package.module:attr``); ``attr`` is a
baseline, a list of them, or a zero-argument callable returning either.

The harness runs a baseline in the same isolated child as the rocKE run of
that spec, after it, and reports it as a lane of the row (Solera's lane fields:
``us``, ``tflops``, ``spread_pct``, ``max_abs``, ``mean_err``, ``rms_err``,
``status``) with the rocKE speedup over it.

No baseline ships in this tree: rocKE does not use torch (TESTING.md, "No
torch"), and the AITER Triton, torch SDPA and FlyDSL runners all need it. They
live with the tool that owns those lanes (Solera's ``aiter`` / ``aotriton`` /
``flydsl`` lanes) and plug in here by import path.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = ["Baseline", "BaselineResult", "load_baselines"]


@dataclass(frozen=True)
class BaselineResult:
    """One baseline's run of one (spec, direction).

    ``status`` is ``ok`` / ``na`` (the baseline cannot run it) / ``error``.
    ``samples_us`` are per-batch means, ``us`` their median (first batch
    discarded when there are several), as the rocKE lane. Error fields are per
    output against the same float64 reference, when the baseline checks.
    """

    status: str
    us: float | None = None
    samples_us: tuple[float, ...] = ()
    kernel_name: str | None = None
    max_abs: Mapping[str, float] = field(default_factory=dict)
    mean_err: Mapping[str, float] = field(default_factory=dict)
    rms_err: Mapping[str, float] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("ok", "na", "error"):
            raise ValueError(f"status must be ok / na / error, got {self.status!r}")


@runtime_checkable
class Baseline(Protocol):
    name: str

    def supports(self, spec: Any, direction: str, arch: str) -> tuple[bool, str]: ...

    def run(
        self,
        spec: Any,
        direction: str,
        *,
        arch: str,
        iters: int,
        warmup: int,
        batches: int,
        seed: int,
        check: bool,
    ) -> BaselineResult: ...


def _as_baselines(value: Any, where: str) -> list[Baseline]:
    if callable(value) and not isinstance(value, Baseline):
        value = value()
    items = list(value) if isinstance(value, Iterable) else [value]
    for item in items:
        if not isinstance(item, Baseline):
            raise TypeError(f"{where}: {item!r} is not a baseline (name/supports/run)")
    return items


def load_baselines(paths: Iterable[str]) -> list[Baseline]:
    """The baselines named by ``module:attr`` import paths, in order; names must
    be unique."""
    out: list[Baseline] = []
    for path in paths:
        module, sep, attr = path.partition(":")
        if not sep or not module or not attr:
            raise ValueError(f"baseline {path!r}: expected 'module:attr'")
        value = importlib.import_module(module)
        for part in attr.split("."):
            value = getattr(value, part)
        out += _as_baselines(value, path)
    names = [b.name for b in out]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate baseline names {duplicates}")
    return out
