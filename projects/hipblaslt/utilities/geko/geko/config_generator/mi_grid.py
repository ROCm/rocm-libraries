# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Deterministic witness grid and compact MI lists for full source generation."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from typing import NamedTuple

from .mi_probe import GenericProbe, MI, Settings

Profiles = tuple[Settings, ...]
_worker_args: tuple[GenericProbe, Profiles, Profiles] | tuple[()] = ()

# (PrefetchGlobalRead, 1LDSBuffer, TransposeLDS), most promising schedules first.
_SCHEDULES = (
    (2, 0, -1), (1, 1, -1), (2, 0, 2), (2, 0, 0),
    (2, 1, -1), (2, 1, 0), (2, 1, 2), (1, 0, -1),
)
_FAST_MODES = (
    (2, 0, -1, 1, 1, 0), (1, 1, -1, 1, 0, 0), (2, 0, 2, 1, 1, 0), (2, 0, 0, 1, 0, 0),
)
_ROUTES = ((1, 0), (0, 0), (0, 1))  # (DirectToLds, UseSgprForGRO)


def _mode(pgr, buffer, transpose, cluster, dtl, sgpr):
    return {
        "PrefetchGlobalRead": pgr, "1LDSBuffer": buffer, "TransposeLDS": transpose,
        "ClusterLocalRead": cluster, "DirectToLds": dtl, "UseSgprForGRO": sgpr,
    }


def _reads(probe, mode, a, b, **controls):
    return probe.project(dict(mode, GlobalReadVectorWidthA=a, GlobalReadVectorWidthB=b, **controls))


def _widths(probe, nbytes):
    return tuple(max(1, int(nbytes // size)) for size in probe.operand_bytes)


def _wmma(probe, *keys):
    for values in product(*(probe.domains.get(key, (0,)) for key in keys)):
        yield probe.project(dict(zip(keys, values)))


def _tier1(probe):
    if "PrefetchGlobalRead" not in probe.fork:
        yield from _wmma(probe, "ClusterLocalRead", "HalfPLR", "SourceSwap")
        return
    for mode in _FAST_MODES:
        yield _reads(probe, _mode(*mode), -1, -1)
    yield _reads(probe, _mode(1, 0, -1, 1, 1, 0), *_widths(probe, 4))


def _tier2(probe):
    if "PrefetchGlobalRead" not in probe.fork:
        yield from _wmma(probe, "ClusterLocalRead", "SourceSwap", "HalfPLR", "TailloopInNll",
                         "VectorWidthA", "VectorWidthB")
        return
    a, b = _widths(probe, 4)
    ma, mb = _widths(probe, 8)
    wa, wb = _widths(probe, 16)
    for (pgr, buffer, transpose), cluster, (dtl, sgpr) in product(_SCHEDULES, (1, 0), _ROUTES):
        mode = _mode(pgr, buffer, transpose, cluster, dtl, sgpr)
        for ga, gb in product((-1, a), (-1, b)):
            yield _reads(probe, mode, ga, gb)
        if not sgpr:
            for ga, gb in ((ma, -1), (-1, mb), (ma, b), (a, mb), (wa, -1), (-1, wb), (wa, wb), (wa, b), (a, wb)):
                yield _reads(probe, mode, ga, gb)
        if pgr == 2 and transpose == 2:
            yield _reads(probe, mode, -1, -1, SourceSwap=True)
        if pgr == 2 and sgpr:
            for ga, gb in ((-1, -1), (a, -1), (-1, b), (wa, -1), (-1, wb), (ma, -1), (-1, mb)):
                yield _reads(probe, mode, ga, gb, TailloopInNll=True)
        if pgr == 2 and buffer and not dtl:
            yield _reads(probe, mode, -1, b, WaveSeparateGlobalReadB=2)


def _dtv(probe, mi):
    enabled = [True in probe.fork.get(f"DirectToVgpr{ab}", ()) for ab in "AB"]
    if not any(enabled):
        return
    narrow, medium, wide = (_widths(probe, size) for size in (4, 8, 16))
    sides = []
    for i, dtv in enumerate(enabled):
        choices = [(width, False) for width in (-1, narrow[i], medium[i], wide[i])]
        if dtv:
            per_lane = mi[i] * mi[2] * mi[3] // probe.wavefront
            choices.extend((width, True) for width in (-1, narrow[i], per_lane, 2 * per_lane))
        sides.append(tuple(dict.fromkeys(choices)))
    for (ga, da), (gb, db) in product(*sides):
        if not (da or db):
            continue
        for (pgr, buffer, transpose), cluster, sgpr in product(_SCHEDULES, (1, 0), (0, 1)):
            mode = dict(_mode(pgr, buffer, transpose, cluster, 0, sgpr), DirectToVgprA=da, DirectToVgprB=db)
            yield _reads(probe, mode, ga, gb)
            if buffer and not sgpr and pgr == 2:
                yield _reads(probe, mode, ga, gb, WaveSeparateGlobalReadB=2)
            if sgpr:
                yield _reads(probe, mode, ga, gb, TailloopInNll=True)


def _key_value(value):
    if isinstance(value, (list, tuple)):
        return tuple(map(_key_value, value))
    return value


def _settings_key(settings: Settings) -> tuple:
    """Hash parameter values without changing the lists passed to TensileLite."""
    return tuple((key, _key_value(value)) for key, value in sorted(settings.items()))


def _profiles(projected) -> Profiles:
    return tuple({_settings_key(p): p for p in projected if p is not None}.values())


def _classify_mi(probe: GenericProbe, mi: MI, fast: Profiles, fallback: Profiles) -> tuple[str, int, int]:
    waves = mi[7] * mi[8]
    lsus = [lsu for lsu in (1, 2, 4) if waves * lsu <= 4]
    geometry = {}
    seen = set()
    checks = validations = 0
    resource_refused = False

    def try_profiles(profiles, depth_limit):
        nonlocal checks, validations, resource_refused
        for lsu in lsus:
            depths = [d for d in probe.depths if d >= mi[2] * lsu][:depth_limit] or [None]
            for depth in depths:
                for profile in profiles:
                    setting = profile if depth is None else dict(profile, DepthU=depth)
                    key = (lsu, _settings_key(setting))
                    if key in seen:
                        continue
                    seen.add(key)
                    swap = bool(setting.get("SourceSwap", probe.constant.get("SourceSwap", False)))
                    if (lsu, swap) not in geometry:
                        geometry[lsu, swap] = probe.geometry(mi, lsu, swap)
                    geom = geometry[lsu, swap]
                    if geom is None:
                        continue
                    validations += 1
                    sol, lds_over = probe.make_solution(geom, setting)
                    if sol is None:
                        resource_refused |= lds_over
                        continue
                    checks += 1
                    fits = probe.build_full(sol)
                    if fits is True:
                        return True
                    resource_refused |= fits is False
        return False

    # The WMMA grid is small enough to try every DepthU; some one-wave tiles fit only at the largest.
    fallback_depths = 2 if "PrefetchGlobalRead" in probe.fork else None
    if try_profiles(fast, 1) or try_profiles((*fallback, *_profiles(_dtv(probe, mi))), fallback_depths):
        return "built", checks, validations
    # A refusal without resource evidence is not evidence the MI cannot fit.
    return ("excluded" if resource_refused else "uncertain"), checks, validations


class Classification(NamedTuple):
    arch: str
    gemm_name: str
    verdicts: dict[MI, str]
    checks: int
    validations: int


def _init_worker(probe, fast, fallback):
    global _worker_args
    _worker_args = probe, fast, fallback


def _worker(mi):
    probe, fast, fallback = _worker_args
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        return _classify_mi(probe, mi, fast, fallback)


def classify_candidates(arch: str, dtype: str, layout: str, hipblaslt: Path, workers: int) -> Classification:
    """Probe every generic candidate; return verdicts in GEKO enumeration order."""
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        probe = GenericProbe(arch, dtype, layout, hipblaslt)
    profiles = (_profiles(_tier1(probe)), _profiles(_tier2(probe)))
    verdicts = {}
    checks = validations = 0
    # Fork inherits the native CPU-only context. Full codegen can retain large allocations.
    with mp.get_context("fork").Pool(workers, _init_worker, (probe, *profiles), maxtasksperchild=1) as pool:
        for mi, (verdict, n_checks, n_validations) in zip(probe.mis, pool.imap(_worker, probe.mis)):
            verdicts[mi] = verdict
            checks += n_checks
            validations += n_validations
    return Classification(probe.arch, probe.gemm_name, verdicts, checks, validations)


def write_mi_list(path: Path, result: Classification, source: str) -> None:
    """Write the compact inclusion list: successful witnesses and uncertain MIs."""
    rows = (f"  - {json.dumps(mi)}\n" for mi, status in result.verdicts.items() if status != "excluded")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for header, value in (("Architecture", result.arch), ("GemmType", result.gemm_name), ("Source", source)):
            stream.write(f"{header}: {json.dumps(value)}\n")
        first = next(rows, None)
        stream.write(f"MatrixInstructions:\n{first}" if first is not None else "MatrixInstructions: []\n")
        stream.writelines(rows)
