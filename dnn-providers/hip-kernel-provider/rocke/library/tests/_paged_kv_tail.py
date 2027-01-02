# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Helpers for GPU tests that check paged attention never reads outside a sequence.

A kernel's last KV tile spans keys past the sequence. They are masked to P = 0, but 0 * NaN is NaN,
so their K/V has to come from the sequence's own blocks. ``poison`` surrounds each sequence with
hostile data: NaN in the cache slots after its last key, and block-table entries past its own
blocks (in every row, also of shorter sequences) that point to a NaN block, to a block id far
outside the cache, or to -1 or INT32_MAX (the tail values callers leave in a table, which also
address outside the cache). The modes
catch different reads. "nan" catches a read that does not fault: the NaN it reads reaches O
through P @ V. The out-of-cache ids catch a read that faults or hangs, and a non-faulting one
only if the memory it reads happens to hold a NaN: a finite value read from outside the cache is
multiplied by P = 0 and leaves O unchanged. The caches are host arrays in the kernel's storage
(raw bits for bf16 and fp8), so the NaN is written as the storage type's NaN pattern. A fault
poisons the HIP context and an out-of-bounds read can also hang, so ``spawn_results`` runs the
cases in fresh processes, a few at a time (each process holds its own HIP context), each case
with its own deadline. Cases that launch the same kernel, as the poisonings of one shape do, may
share a process, which then compiles the kernel once; they run one after another, and a fault
fails the case that caused it and every later case of its process.
"""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import importlib
import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import Mapping

import numpy as np
import pytest

TOL = 4e-2  # repo-wide bf16 attention gate
FAR_BLOCK = 100_000  # outside any cache here
# A case takes seconds; a slower one is likely hung, so its process ends.
CASE_TIMEOUT_S = 300
# The share of the run's per-test limit (pytest-timeout's --timeout; the GPU entries pass
# ROCKE_TEST_ITEM_TIMEOUT_GPU) a test waits for its case's result, so a hung case fails the
# test under its own name before that limit ends the whole session.
RESULT_WAIT_SHARE = 0.75
MAX_WORKERS = 8

# The NaN bit pattern of each storage type ``poison`` writes. OCP e4m3 has its NaN at
# 0x7F; the fnuz e4m3 variant (gfx942) has its only NaN at 0x80.
NAN_BITS = {"bf16": 0x7FC0, "fp16": 0x7E00, "fp8e4m3": 0x7F, "fp8e4m3fnuz": 0x80}


class CaseTimeout(Exception):
    """A case gave no result in time: its kernel likely hangs on an out-of-bounds read."""


@dataclasses.dataclass(frozen=True)
class CaseResults:
    """The spawned cases' futures by key, and how long :func:`result` waits for one
    (None: until it is done)."""

    futures: Mapping[str, cf.Future]
    wait_s: float | None = None


def result_wait_s(config) -> float | None:
    """How long a test of a run with pytest ``config`` waits for its case's result:
    :data:`RESULT_WAIT_SHARE` of the run's per-test limit, or None in a run without one.
    """
    limit = config.getoption("timeout", None)
    return float(limit) * RESULT_WAIT_SHARE if limit else None


def own_blocks(kv_lens, bs, num_blocks, rng):
    """Block table (int32) giving each sequence its own blocks, drawn from ``rng``; the cache's
    last block stays unused."""
    need = [(kl + bs - 1) // bs for kl in kv_lens]
    assert sum(need) < num_blocks, "the cache has too few blocks for the sequences"
    perm = rng.permutation(num_blocks - 1).astype(np.int32)
    table = np.zeros((len(kv_lens), max(need)), np.int32)
    start = 0
    for i, n in enumerate(need):
        table[i, :n] = perm[start : start + n]
        start += n
    return table


# The block id each of these poisonings pads the table with: the tail values callers leave in
# a table, which address outside the cache (-1 the block just before its base).
TAIL_BLOCK_IDS = {"negative_one": -1, "int32_max": (1 << 31) - 1}
# Every poisoning ``poison`` takes, in the order the tests run them.
POISON_MODES = ("nan", "far", *TAIL_BLOCK_IDS)


def poison(k, v, table, kv_lens, bs, mode, storage):
    """Return the block table padded with hostile entries ("nan": the NaN-filled spare block;
    "far": a block id outside the cache; "negative_one" and "int32_max": the id
    :data:`TAIL_BLOCK_IDS` names), after filling the unused slots after each sequence's last
    key with NaN ("nan" only). ``k`` and ``v`` are ``[num_blocks, bs, H, D]`` host arrays in
    ``storage`` (a key of :data:`NAN_BITS`), changed in place. The out-of-cache ids detect a
    read that faults or hangs, not one that reads a finite value (times P = 0 it leaves O
    unchanged); "nan" detects the reads that do not fault."""
    if mode not in POISON_MODES:
        raise ValueError(
            f"poison failed - mode={mode!r}, expected one of {POISON_MODES}"
        )
    spare = k.shape[0] - 1
    if mode == "nan":
        nan = NAN_BITS[storage]
        for cache in (k, v):
            bits = cache.view(np.uint16 if cache.itemsize == 2 else np.uint8)
            bits[spare] = nan
            for i, kl in enumerate(kv_lens):
                if kl % bs:
                    bits[table[i, (kl - 1) // bs], kl % bs :] = nan
    # Large pages: keep the far block's byte offset below 2**31, where i32 offsets would wrap.
    far = min(FAR_BLOCK, ((1 << 31) - 1) // k[0].nbytes)
    pad = {"nan": spare, "far": far, **TAIL_BLOCK_IDS}[mode]
    table = table.copy()
    for i, kl in enumerate(kv_lens):
        table[i, (kl + bs - 1) // bs :] = pad
    extra = np.full((table.shape[0], 8), pad, table.dtype)
    return np.ascontiguousarray(np.concatenate([table, extra], 1))


def _run_cases(conn, fn_ref, keyed_cases):
    # The case function comes by name: unpickling it would import its module, and a module
    # import can already initialize the GPU (a skip marker that queries the device).
    try:
        module, name = fn_ref
        fn = getattr(importlib.import_module(module), name)
        for key, case in keyed_cases:
            try:
                conn.send(("ok", key, fn(case)))
            except BaseException:  # noqa: BLE001 - reported to the parent
                conn.send(("error", key, traceback.format_exc()))
    except BaseException:  # noqa: BLE001 - reported to the parent
        conn.send(("error", None, traceback.format_exc()))
    finally:
        conn.close()


def spawn_results(jobs, process_of=None, wait_s=None):
    """Run ``{key: (fn, case)}`` (``fn`` a module-level function, the same for every case
    of one process) in fresh spawned processes, at most ``MAX_WORKERS`` at a time, and
    yield their :class:`CaseResults` (read them with ``result``, which waits ``wait_s`` for
    one). ``process_of(case)`` names the process of a case; the cases it puts in one
    process run there in order (by default each case gets its own). A case gets
    ``CASE_TIMEOUT_S`` from its start; then its process is killed, and the case and the
    later ones of that process fail. Use from a module-scoped fixture.
    """
    for fn, _ in jobs.values():
        assert "." not in fn.__qualname__, f"{fn.__qualname__}: not module-level"
    ctx = mp.get_context("spawn")  # fork after the parent touched the GPU is unsafe
    futures = {key: cf.Future() for key in jobs}
    groups = {}  # process name -> (fn, [(key, case)])
    for key, (fn, case) in jobs.items():
        process = key if process_of is None else process_of(case)
        fn_of_group, keyed = groups.setdefault(process, (fn, []))
        assert fn_of_group is fn, f"{key}: one process runs one case function"
        keyed.append((key, case))
    pending = list(groups.values())
    running = []  # [process, connection, keys still to report, deadline]
    stop = threading.Event()

    def fail_rest(entry, error):
        for key in entry[2]:
            futures[key].set_exception(error)
        entry[2].clear()

    def finish(entry):
        proc, conn, _, _ = entry
        running.remove(entry)
        if proc.is_alive():
            proc.join(timeout=10)
        if proc.is_alive():  # hung while exiting
            proc.kill()
        conn.close()

    def schedule():
        while (pending or running) and not stop.is_set():
            while pending and len(running) < MAX_WORKERS:
                fn, keyed = pending.pop(0)
                parent_end, child_end = ctx.Pipe(duplex=False)
                fn_ref = (fn.__module__, fn.__qualname__)
                proc = ctx.Process(target=_run_cases, args=(child_end, fn_ref, keyed))
                proc.start()
                child_end.close()
                keys = [key for key, _ in keyed]
                running.append(
                    [proc, parent_end, keys, time.monotonic() + CASE_TIMEOUT_S]
                )
            for entry in list(running):
                proc, conn, keys, deadline = entry
                try:
                    ready = conn.poll()
                except OSError:  # Windows: a pipe whose process died raises here
                    ready = True
                if ready:
                    try:
                        status, key, value = conn.recv()
                    except (EOFError, OSError):
                        # Died without a result: a fault or an abort.
                        fail_rest(
                            entry, RuntimeError(f"worker exited ({proc.exitcode})")
                        )
                        finish(entry)
                        continue
                    if key is None:  # the case function could not be loaded
                        fail_rest(entry, RuntimeError(f"worker raised:\n{value}"))
                    else:
                        keys.remove(key)
                        if status == "ok":
                            futures[key].set_result(value)
                        else:
                            futures[key].set_exception(
                                RuntimeError(f"worker raised:\n{value}")
                            )
                        entry[3] = time.monotonic() + CASE_TIMEOUT_S
                    if not keys:
                        finish(entry)
                elif not proc.is_alive():
                    fail_rest(entry, RuntimeError(f"worker exited ({proc.exitcode})"))
                    finish(entry)
                elif time.monotonic() > deadline:
                    proc.kill()
                    fail_rest(
                        entry, CaseTimeout(f"no result within {CASE_TIMEOUT_S} s")
                    )
                    finish(entry)
            time.sleep(0.05)

    thread = threading.Thread(target=schedule, daemon=True)
    thread.start()
    try:
        yield CaseResults(futures, wait_s)
    finally:
        stop.set()
        thread.join()
        for proc, conn, _, _ in running:
            proc.kill()
            conn.close()
        for future in futures.values():
            future.cancel()


def _case_parameter(params):
    return params["case"]


def spawn_selected(
    request, fn, keep=lambda case: True, case_of=_case_parameter, process_of=None
):
    """``spawn_results`` of ``fn`` over the cases of the requesting module's selected tests
    that have a ``case`` parameter: ``case_of`` of each test's parameters (by default its
    ``case``), those ``keep`` accepts, keyed by the case's ``id``, in the processes
    ``process_of`` names; a test waits the run's :func:`result_wait_s` for its case. Use
    from a module-scoped fixture.
    """
    cases = [
        case_of(item.callspec.params)
        for item in request.session.items
        if item.module is request.module
        and "case" in getattr(getattr(item, "callspec", None), "params", {})
    ]
    jobs = {case["id"]: (fn, case) for case in cases if keep(case)}
    yield from spawn_results(jobs, process_of, result_wait_s(request.config))


def result(results, key):
    """The case's return value from ``results`` (:class:`CaseResults`); a fault in its
    process re-raises here, and a case past its deadline, or not done within the wait,
    fails the test."""
    try:
        return results.futures[key].result(timeout=results.wait_s)
    except CaseTimeout as e:
        pytest.fail(f"{e}: the kernel likely read out of bounds")
    except cf.TimeoutError:
        pytest.fail(
            f"no result within {results.wait_s:g} s of waiting: the kernel likely hangs "
            "on an out-of-bounds read"
        )
